use fast_vector_similarity::{ScoreFileTiles, ScoreFileTopK, SearchOptions, SimilarityIndex, SimilarityMeasure};
use ndarray::Array2;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fvs-score-tiles-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Directory {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn data(rows: usize, dimensions: usize, salt: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions), |(i, j)| {
        ((j*j + i*(j+3) + salt*(j+i+1)) % (31 + salt)) as f64
    })
}

fn compare(tiles: &mut ScoreFileTiles, expected: &Array2<f64>) {
    let (height, width) = expected.dim();
    let (qr, cr) = (tiles.query_block_rows(), tiles.candidate_block_rows());
    assert_eq!((tiles.query_rows(), tiles.candidate_rows()), (height, width));
    assert_eq!(tiles.size_hint(), (0, None));
    for r in (0..height).step_by(qr) {
        for c in (0..width).step_by(cr) {
            let (row, col, tile) = tiles.next().unwrap().unwrap();
            assert_eq!((row, col), (r, c));
            assert_eq!(tile.dim(), ((height-r).min(qr), (width-c).min(cr)));
            for ((i, j), &score) in tile.indexed_iter() {
                let target = expected[(r+i, c+j)];
                assert!(target.is_nan() && score.is_nan() || target.to_bits() == score.to_bits(),
                    "score at ({}, {}): {score} versus {target}", r+i, c+j);
            }
            assert_eq!(tiles.is_validated(), r + tile.nrows() == height && c + tile.ncols() == width);
        }
    }
    assert!(tiles.next().is_none());
    assert!(tiles.is_closed() && tiles.is_validated());
    tiles.finish().unwrap();
}

#[test]
fn all_metrics_match_rectangular_index_scoring_across_tiles() {
    let directory = Directory::new();
    let qpath = directory.0.join("query");
    let cpath = directory.0.join("candidate");
    for metric in SimilarityMeasure::ALL {
        let dimensions = if metric == SimilarityMeasure::ApproximateDistanceCorrelation { 1031 } else { 39 };
        let mut q = data(5, dimensions, 2);
        q[(1, 3)] = f64::NAN;
        let mut c = data(7, dimensions, 13);
        c[(4, 5)] = f64::INFINITY;
        let queries = SimilarityIndex::new(q, metric);
        let candidates = SimilarityIndex::new(c, metric);
        queries.save(&qpath).unwrap();
        candidates.save(&cpath).unwrap();
        let expected = candidates.scores_index(&queries, Some(27)).unwrap();
        for (qb, cb) in [(1, 3), (3, 2), (20, 30)] {
            let mut tiles = ScoreFileTiles::open(&qpath, &cpath, Some(27), qb, cb).unwrap();
            assert_eq!(tiles.dimensions(), dimensions);
            assert_eq!(tiles.measure(), metric);
            compare(&mut tiles, &expected);
        }
    }
}

#[test]
fn same_file_uses_directed_query_scoring_and_both_handles_remain_pinned() {
    let directory = Directory::new();
    let path = directory.0.join("shared");
    let metric = SimilarityMeasure::JensenShannonDependencyMeasure;
    let index = SimilarityIndex::new(data(6, 117, 21), metric);
    index.save(&path).unwrap();
    let mut tiles = ScoreFileTiles::open(&path, &path, Some(17), 2, 4).unwrap();
    let expected = index.scores_index(&index, Some(17)).unwrap();
    SimilarityIndex::new(data(3, 4, 2), SimilarityMeasure::CosineSimilarity).save(&path).unwrap();
    compare(&mut tiles, &expected);
}

fn corrupt_footer(path: &Path) {
    let mut bytes = fs::read(path).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(path, bytes).unwrap();
}

#[test]
fn empty_axes_finish_validates_both_payloads_and_errors_fuse() {
    let directory = Directory::new();
    let query = directory.0.join("q");
    let candidate = directory.0.join("c");
    for (q, c) in [(0, 0), (0, 6), (5, 0)] {
        for corrupt in [None, Some(&query), Some(&candidate)] {
            for (file, n) in [(&query, q), (&candidate, c)] {
                SimilarityIndex::new(data(n, 4, 2), SimilarityMeasure::KendallTau).save(file).unwrap();
            }
            if let Some(path) = corrupt { corrupt_footer(path); }
            let mut tiles = ScoreFileTiles::open(&query, &candidate, None, 1, 2).unwrap();
            if corrupt.is_some() {
                assert_eq!(tiles.next().unwrap().unwrap_err().kind(), io::ErrorKind::InvalidData);
                assert!(!tiles.is_validated());
                assert_eq!(tiles.finish().unwrap_err().kind(), io::ErrorKind::InvalidInput);
            } else {
                assert!(tiles.next().is_none());
                assert!(tiles.is_validated());
            }
            assert!(tiles.is_closed() && tiles.next().is_none());
        }
    }
}

#[test]
fn candidate_changes_between_passes_withhold_the_last_tile_and_fuse() {
    let directory = Directory::new();
    let query = directory.0.join("q");
    let candidate = directory.0.join("c");
    let metric = SimilarityMeasure::PearsonCorrelation;
    SimilarityIndex::new(data(4, 8, 2), metric).save(&query).unwrap();
    SimilarityIndex::new(data(4, 8, 4), metric).save(&candidate).unwrap();
    let mut tiles = ScoreFileTiles::open(&query, &candidate, None, 2, 3).unwrap();
    tiles.next().unwrap().unwrap();
    tiles.next().unwrap().unwrap();
    let mut replacement = Vec::new();
    SimilarityIndex::new(data(4, 8, 8), metric).write_to(&mut replacement).unwrap();
    // Overwrite the pinned inode with another valid snapshot of the same schema.
    fs::write(&candidate, replacement).unwrap();
    tiles.next().unwrap().unwrap();
    let error = tiles.next().unwrap().unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert!(error.to_string().contains("changed"));
    assert!(tiles.is_closed() && !tiles.is_validated() && tiles.next().is_none());
}

#[test]
fn argument_and_early_lifecycle_validation() {
    let directory = Directory::new();
    let query = directory.0.join("q");
    let candidate = directory.0.join("c");
    for (q, c) in [(0, 2), (1, 0), (usize::MAX, 2), (1, usize::MAX)] {
        assert_eq!(ScoreFileTiles::open(&query, &candidate, None, q, c).err().unwrap().kind(),
            io::ErrorKind::InvalidInput);
    }
    let metric = SimilarityMeasure::KendallTau;
    SimilarityIndex::new(data(4, 6, 1), metric).save(&query).unwrap();
    for (m, d) in [(metric, 5), (SimilarityMeasure::SpearmanRho, 6)] {
        SimilarityIndex::new(data(0, d, 2), m).save(&candidate).unwrap();
        assert_eq!(ScoreFileTiles::open(&query, &candidate, None, 2, 2).err().unwrap().kind(),
            io::ErrorKind::InvalidInput);
    }
    SimilarityIndex::new(data(5, 6, 2), metric).save(&candidate).unwrap();
    let mut tiles = ScoreFileTiles::open(&query, &candidate, None, 2, 2).unwrap();
    let (_, _, tile) = tiles.next().unwrap().unwrap();
    tiles.finish().unwrap();
    assert!(tiles.is_validated() && tiles.is_closed() && tiles.next().is_none());
    assert_eq!(tile.dim(), (2, 2));
    corrupt_footer(&candidate);
    let mut tiles = ScoreFileTiles::open(&query, &candidate, None, 2, 2).unwrap();
    tiles.next().unwrap().unwrap();
    assert_eq!(tiles.finish().unwrap_err().kind(), io::ErrorKind::InvalidData);
    assert!(!tiles.is_validated());
    let mut closed = ScoreFileTiles::open(&query, &candidate, None, 2, 2).unwrap();
    closed.close();
    assert_eq!(closed.finish().unwrap_err().kind(), io::ErrorKind::InvalidInput);
}

#[test]
fn ranged_top_k_matches_filtered_index_for_all_metrics_and_candidate_shards() {
    let directory = Directory::new();
    let qpath = directory.0.join("query");
    let cpath = directory.0.join("candidate");
    for metric in SimilarityMeasure::ALL {
        let d = if metric == SimilarityMeasure::ApproximateDistanceCorrelation { 1041 } else { 23 };
        let mut q = data(7, d, 2);
        q[(2, 0)] = f64::NAN;
        let mut c = data(9, d, 5);
        let duplicate = c.row(1).to_owned();
        c.row_mut(7).assign(&duplicate);
        c[(3, 1)] = f64::INFINITY;
        let queries = SimilarityIndex::new(q, metric);
        let candidates = SimilarityIndex::new(c, metric);
        queries.save(&qpath).unwrap();
        candidates.save(&cpath).unwrap();
        for (qr, cr, k, minimum) in [(3, 2, 3, Some(0.0)), (1, 4, usize::MAX, None)] {
            let mut ranked = ScoreFileTopK::open_range(
                &qpath, &cpath, k, Some(91), qr, cr, minimum, 1..=5,
            ).unwrap();
            assert_eq!((ranked.row_start(), ranked.row_stop()), (1, 6));
            let options = SearchOptions { min_score: minimum, ..Default::default() };
            let expected = candidates.top_k_index_filtered(&queries, k, Some(91), options, None).unwrap();
            let mut first = 1;
            while let Some(batch) = ranked.next() {
                let (offset, matches) = batch.unwrap();
                assert_eq!(offset, first);
                first += qr.min(6 - offset);
                assert_eq!(matches, expected[offset..first], "{metric:?}");
                assert_eq!(ranked.is_validated(), first == 6);
            }
            assert_eq!(first, 6);
            assert!(ranked.is_closed() && ranked.is_validated());
            ranked.finish().unwrap();
        }
    }
}

#[test]
fn top_k_retains_self_for_identical_paths_and_orders_threshold_ties_by_global_id() {
    let dir = Directory::new();
    let path = dir.0.join("same");
    let index = SimilarityIndex::new(Array2::from_elem((5, 1), 1.), SimilarityMeasure::CosineSimilarity);
    index.save(&path).unwrap();
    let mut ranked = ScoreFileTopK::open_range(&path, &path, 2, None, 3, 1, Some(1.0), 1..).unwrap();
    let seed = ranked.seed();
    // Atomic path replacement must not redirect the initial readers or rescans.
    SimilarityIndex::new(data(2, 6, 3), SimilarityMeasure::KendallTau).save(&path).unwrap();
    let mut count = 0;
    for batch in ranked.by_ref() {
        for matches in batch.unwrap().1 {
            assert_eq!(matches.iter().map(|entry| (entry.index, entry.score)).collect::<Vec<_>>(),
                [(0, 1.), (1, 1.)]);
            count += 1;
        }
    }
    assert_eq!(count, 4);
    assert!(ranked.is_validated());
    assert_eq!(ranked.seed(), seed);
}

#[test]
fn top_k_empty_rows_and_unscored_ranges_validate_both_files() {
    let dir = Directory::new();
    let query = dir.0.join("query");
    let candidate = dir.0.join("candidate");
    let m = SimilarityMeasure::KendallTau;
    for (q, c, d, start, end, k) in [
        (0, 4, 3, 0, 0, 2), (9, 0, 2, 1, 6, 4), (5, 6, 0, 1, 5, 3),
        (5, 6, 8, 0, 2, 0), (5, 6, 8, 3, 3, 2),
    ] {
        for corrupt in [None, Some(&query), Some(&candidate)] {
            SimilarityIndex::new(data(q, d, 1), m).save(&query).unwrap();
            SimilarityIndex::new(data(c, d, 3), m).save(&candidate).unwrap();
            if let Some(path) = corrupt { corrupt_footer(path); }
            let mut ranked = ScoreFileTopK::open_range(
                &query, &candidate, k, None, 2, usize::MAX, None, start..end,
            ).unwrap();
            let mut returned = 0;
            let mut errors = 0;
            for item in ranked.by_ref() {
                match item {
                    Ok((offset, batch)) => {
                        assert_eq!(offset, start + returned);
                        assert!(batch.iter().all(Vec::is_empty));
                        returned += batch.len();
                    }
                    Err(err) => {
                        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
                        errors += 1;
                    }
                }
            }
            assert_eq!(errors, usize::from(corrupt.is_some()));
            if corrupt.is_none() { assert_eq!(returned, end - start); }
            assert!(ranked.is_closed());
            assert_eq!(ranked.is_validated(), corrupt.is_none());
        }
    }
}

#[test]
fn top_k_validates_arguments_and_withholds_a_batch_if_candidates_change() {
    let dir = Directory::new();
    let query = dir.0.join("query");
    let candidate = dir.0.join("candidate");
    for (qr, cr, minimum) in [(1, 0, None), (0, 1, None), (2, 1, Some(f64::NAN))] {
        assert_eq!(ScoreFileTopK::open(&query, &candidate, 0, None, qr, cr, minimum)
            .err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
    let m = SimilarityMeasure::KendallTau;
    SimilarityIndex::new(data(4, 8, 1), m).save(&query).unwrap();
    SimilarityIndex::new(data(5, 8, 3), m).save(&candidate).unwrap();
    for (start, stop) in [(3, 1), (0, 5), (5, 5)] {
        assert_eq!(ScoreFileTopK::open_range(&query, &candidate, 1, None, 1, 2, None, start..stop)
            .err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
    let mut early = ScoreFileTopK::open(&query, &candidate, 2, Some(2), 2, 1, None).unwrap();
    early.next().unwrap().unwrap();
    early.finish().unwrap();
    assert!(early.next().is_none() && early.is_validated());
    let mut ranked = ScoreFileTopK::open(&query, &candidate, 2, Some(2), 2, 1, None).unwrap();
    ranked.next().unwrap().unwrap();
    let mut bytes = Vec::new();
    SimilarityIndex::new(data(5, 8, 7), m).write_to(&mut bytes).unwrap();
    fs::write(&candidate, bytes).unwrap();
    assert_eq!(ranked.next().unwrap().unwrap_err().kind(), io::ErrorKind::InvalidData);
    assert!(ranked.next().is_none() && !ranked.is_validated());
}
