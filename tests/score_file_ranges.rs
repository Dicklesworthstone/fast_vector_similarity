use fast_vector_similarity::{ScoreFileTiles, SimilarityIndex, SimilarityMeasure};
use ndarray::Array2;
use std::fs;
use std::io;
use std::ops::{Bound, Range};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

type Tile = (usize, usize, Array2<f64>);

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fvs-score-ranges-{}-{}", std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn path(&self, name: &str) -> PathBuf { self.0.join(name) }
}

impl Drop for Directory {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn fixture(rows: usize, dimensions: usize, shift: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions), |(r, c)| {
        if r == 1 { 3.0 } else if r == 2 { 0.0 }
        else { ((c * c + (r + 3 + shift) * c + r * 11 + shift) % 29) as f64 - 14.0 }
    })
}

fn same_value(actual: f64, expected: f64) {
    assert!(actual.is_nan() && expected.is_nan() || actual.to_bits() == expected.to_bits(),
            "{actual:?} != {expected:?}");
}

fn same_tile(actual: &Tile, expected: &Tile) {
    assert_eq!((actual.0, actual.1, actual.2.dim()), (expected.0, expected.1, expected.2.dim()));
    for ((i, j), &value) in actual.2.indexed_iter() {
        same_value(value, expected.2[(i, j)]);
    }
}

fn check_scores(tiles: &[Tile], scores: &Array2<f64>) {
    for (row, column, tile) in tiles {
        for ((i, j), &score) in tile.indexed_iter() {
            same_value(score, scores[(*row + i, *column + j)]);
        }
    }
}

fn collect_range(
    queries: &Path, candidates: &Path, seed: u64,
    query_rows: usize, candidate_rows: usize, range: Range<u128>,
) -> Vec<Tile> {
    let mut tiles = ScoreFileTiles::open_range(
        queries, candidates, Some(seed), query_rows, candidate_rows, range.clone(),
    ).unwrap();
    assert_eq!((tiles.start_tile(), tiles.stop_tile(), tiles.tile_offset()),
               (range.start, range.end, range.start));
    assert_eq!(tiles.seed(), seed);
    assert_eq!(tiles.size_hint(), (0, None));
    assert!(!tiles.is_validated() && !tiles.is_closed());
    let mut result = Vec::new();
    for position in range.clone() {
        result.push(tiles.next().expect("missing selected tile").unwrap());
        assert_eq!(tiles.tile_offset(), position + 1);
        assert_eq!(tiles.is_validated(), position + 1 == range.end);
        assert_eq!(tiles.is_closed(), position + 1 == range.end);
    }
    assert!(tiles.next().is_none() && tiles.next().is_none());
    assert!(tiles.is_validated() && tiles.is_closed());
    assert_eq!(tiles.tile_offset(), range.end);
    tiles.finish().unwrap();
    result
}

#[test]
fn arbitrary_rectangular_partitions_preserve_every_metric_and_partial_edge_block() {
    let directory = Directory::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    let queries = fixture(5, 37, 3);
    let mut candidates = fixture(7, 37, 0);
    candidates[(5, 31)] = f64::NAN;
    for measure in SimilarityMeasure::ALL {
        let source = SimilarityIndex::new(queries.clone(), measure);
        let target = SimilarityIndex::new(candidates.clone(), measure);
        source.save(&query_path).unwrap();
        target.save(&candidate_path).unwrap();
        let expected = target.scores_index(&source, Some(41)).unwrap();
        for (query_rows, candidate_rows) in [(2, 3), (3, 2), (1, 1), (20, 20)] {
            let mut full = ScoreFileTiles::open(
                &query_path, &candidate_path, Some(41), query_rows, candidate_rows,
            ).unwrap();
            let total = full.total_tiles();
            let all: Vec<Tile> = full.by_ref().collect::<io::Result<_>>().unwrap();
            assert_eq!(all.len() as u128, total);
            assert_eq!(full.tile_offset(), total);
            assert_eq!((full.start_tile(), full.stop_tile()), (0, total));
            check_scores(&all, &expected);
            let mut boundaries = vec![0, 1, total / 2, total - 1, total];
            boundaries.sort_unstable();
            boundaries.dedup();
            let mut joined = Vec::new();
            for pair in boundaries.windows(2) {
                joined.extend(collect_range(
                    &query_path, &candidate_path, 41, query_rows, candidate_rows, pair[0]..pair[1],
                ));
            }
            assert_eq!(joined.len(), all.len());
            for (actual, reference) in joined.iter().zip(&all) { same_tile(actual, reference); }
        }
    }
}

#[test]
fn resuming_inside_a_query_block_replays_global_candidate_streams_and_the_chosen_seed() {
    let directory = Directory::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    for measure in [SimilarityMeasure::ApproximateDistanceCorrelation, SimilarityMeasure::JensenShannonDependencyMeasure] {
        let source = SimilarityIndex::new(fixture(4, 1031, 5), measure);
        let target = SimilarityIndex::new(fixture(5, 1031, 0), measure);
        source.save(&query_path).unwrap();
        target.save(&candidate_path).unwrap();
        for seed in [0, u64::MAX] {
            let selected = collect_range(&query_path, &candidate_path, seed, 2, 2, 1..5);
            assert_eq!((selected[0].0, selected[0].1), (0, 2));
            assert_eq!((selected[3].0, selected[3].1), (2, 2));
            check_scores(&selected, &target.scores_index(&source, Some(seed)).unwrap());
        }
        let mut original = ScoreFileTiles::open(&query_path, &candidate_path, None, 2, 2).unwrap();
        let seed = original.seed();
        let total = original.total_tiles();
        let mut joined = vec![original.next().unwrap().unwrap(), original.next().unwrap().unwrap()];
        let resume = original.tile_offset();
        assert_eq!(resume, 2);
        original.close();
        assert!(!original.is_validated());
        joined.extend(collect_range(&query_path, &candidate_path, seed, 2, 2, resume..total));
        check_scores(&joined, &target.scores_index(&source, Some(seed)).unwrap());
        let mut early = ScoreFileTiles::open_range(
            &query_path, &candidate_path, Some(seed), 2, 2, 1..5,
        ).unwrap();
        early.next().unwrap().unwrap();
        early.finish().unwrap();
        assert_eq!(early.tile_offset(), 2); // Validation does not claim omitted calculations.
        assert!(early.is_validated() && early.is_closed());
    }
}

fn checksum(bytes: &mut [u8]) {
    let end = bytes.len() - 8;
    let hash = bytes[..end].iter().fold(0xcbf29ce484222325u64, |hash, &byte| {
        (hash ^ byte as u64).wrapping_mul(0x100000001b3)
    });
    bytes[end..].copy_from_slice(&hash.to_le_bytes());
}

#[test]
fn prefixes_suffixes_and_empty_ranges_validate_both_complete_inputs_before_success() {
    let directory = Directory::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    let measure = SimilarityMeasure::HoeffdingD;
    SimilarityIndex::new(fixture(5, 11, 3), measure).save(&query_path).unwrap();
    SimilarityIndex::new(fixture(7, 11, 0), measure).save(&candidate_path).unwrap();
    let queries = fs::read(&query_path).unwrap();
    let candidates = fs::read(&candidate_path).unwrap();
    for bad_query in [false, true] {
        for corruption in 0..4 {
            fs::write(&query_path, &queries).unwrap();
            fs::write(&candidate_path, &candidates).unwrap();
            let path = if bad_query { &query_path } else { &candidate_path };
            let mut bad = fs::read(path).unwrap();
            match corruption {
                0 => *bad.last_mut().unwrap() ^= 1,
                1 => { bad.pop(); },
                2 => bad.push(1),
                _ => {
                    // A checksummed but invalid rank in the unscored prefix.
                    bad[41..49].copy_from_slice(&0.0_f64.to_le_bytes());
                    checksum(&mut bad);
                }
            }
            fs::write(path, bad).unwrap();
            for range in [1..2, 7..8, 4..4] {
                let mut selected = ScoreFileTiles::open_range(
                    &query_path, &candidate_path, Some(3), 2, 3, range.clone(),
                ).unwrap();
                assert!(selected.next().unwrap().is_err());
                assert_eq!(selected.tile_offset(), range.start);
                assert!(selected.is_closed() && !selected.is_validated());
                assert!(selected.next().is_none());
                assert_eq!(selected.finish().unwrap_err().kind(), io::ErrorKind::InvalidInput);
            }
        }
    }
}

#[test]
fn range_bounds_empty_axes_and_pinned_paths_keep_the_existing_contract() {
    let directory = Directory::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    for bounds in [
        (Bound::Included(2), Bound::Excluded(1)),
        (Bound::Excluded(u128::MAX), Bound::Unbounded),
        (Bound::Unbounded, Bound::Included(u128::MAX)),
    ] {
        assert_eq!(ScoreFileTiles::open_range(&query_path, &candidate_path, None, 2, 3, bounds)
                   .err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
    let measure = SimilarityMeasure::PearsonCorrelation;
    let source = SimilarityIndex::new(fixture(5, 17, 3), measure);
    let target = SimilarityIndex::new(fixture(7, 17, 0), measure);
    source.save(&query_path).unwrap();
    target.save(&candidate_path).unwrap();
    for range in [10..10, 0..10] {
        assert_eq!(ScoreFileTiles::open_range(&query_path, &candidate_path, None, 2, 3, range)
                   .err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
    for offset in [0, 4, 9] {
        assert!(collect_range(&query_path, &candidate_path, 19, 2, 3, offset..offset).is_empty());
    }
    for bounds in [
        (Bound::Included(2), Bound::Included(3)),
        (Bound::Excluded(1), Bound::Excluded(4)),
    ] {
        let mut selected = ScoreFileTiles::open_range(
            &query_path, &candidate_path, Some(19), 2, 3, bounds,
        ).unwrap();
        assert_eq!((selected.start_tile(), selected.stop_tile()), (2, 4));
        let actual: Vec<Tile> = selected.by_ref().collect::<io::Result<_>>().unwrap();
        check_scores(&actual, &target.scores_index(&source, Some(19)).unwrap());
    }
    let mut selected = ScoreFileTiles::open_range(
        &query_path, &candidate_path, Some(19), 2, 3, 1..5,
    ).unwrap();
    SimilarityIndex::new(fixture(1, 3, 8), SimilarityMeasure::KendallTau).save(&query_path).unwrap();
    SimilarityIndex::new(fixture(2, 5, 8), SimilarityMeasure::SpearmanRho).save(&candidate_path).unwrap();
    let actual: Vec<Tile> = selected.by_ref().collect::<io::Result<_>>().unwrap();
    check_scores(&actual, &target.scores_index(&source, Some(19)).unwrap());
    assert!(selected.is_validated());

    for (query_rows, candidate_rows) in [(0, 0), (0, 7), (5, 0)] {
        SimilarityIndex::new(fixture(query_rows, 7, 0), measure).save(&query_path).unwrap();
        SimilarityIndex::new(fixture(candidate_rows, 7, 0), measure).save(&candidate_path).unwrap();
        let mut empty = ScoreFileTiles::open_range(&query_path, &candidate_path, None, 2, 3, 0..0).unwrap();
        assert_eq!(empty.total_tiles(), 0);
        assert!(empty.next().is_none());
        assert!(empty.is_closed() && empty.is_validated());
    }
}

#[test]
fn tile_ordinals_larger_than_usize_are_exact_without_loops_over_payload_free_rows() {
    let directory = Directory::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    let query_rows = isize::MAX as usize;
    let candidate_rows = query_rows - 2;
    let query_blocks = query_rows / 2 + query_rows % 2;
    let candidate_blocks = candidate_rows / 3 + usize::from(candidate_rows % 3 != 0);
    let total = query_blocks as u128 * candidate_blocks as u128;
    assert!(total > usize::MAX as u128);
    for measure in [SimilarityMeasure::KendallTau, SimilarityMeasure::HoeffdingD] {
        for (path, rows) in [(&query_path, query_rows), (&candidate_path, candidate_rows)] {
            let index = SimilarityIndex::new(Array2::zeros((1, 0)), measure);
            let mut bytes = Vec::new();
            index.write_to(&mut bytes).unwrap();
            bytes[16..24].copy_from_slice(&(rows as u64).to_le_bytes());
            checksum(&mut bytes);
            fs::write(path, bytes).unwrap();
        }
        let inner_query = query_blocks / 2;
        let inner_candidate = candidate_blocks / 2;
        let middle = inner_query as u128 * candidate_blocks as u128 + inner_candidate as u128;
        for (position, row, column) in [
            (total - 1, (query_blocks - 1) * 2, (candidate_blocks - 1) * 3),
            (middle, inner_query * 2, inner_candidate * 3),
        ] {
            let mut selected = ScoreFileTiles::open_range(
                &query_path, &candidate_path, Some(3), 2, 3, position..position + 1,
            ).unwrap();
            assert_eq!(selected.total_tiles(), total);
            let (actual_row, actual_column, values) = selected.next().unwrap().unwrap();
            assert_eq!((actual_row, actual_column), (row, column));
            assert_eq!(values.dim(), ((query_rows - row).min(2), (candidate_rows - column).min(3)));
            assert!(values.iter().all(|value| value.is_nan()));
            assert_eq!(selected.tile_offset(), position + 1);
            assert!(selected.is_closed() && selected.is_validated());
        }
        let mut empty = ScoreFileTiles::open_range(
            &query_path, &candidate_path, None, 2, 3, total..,
        ).unwrap();
        assert!(empty.next().is_none());
        assert_eq!(empty.tile_offset(), total);
        assert!(empty.is_validated());
    }
}
