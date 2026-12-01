use fast_vector_similarity::{ScoreFileEdges, SimilarityEdge, SimilarityIndex, SimilarityMeasure};
use ndarray::{array, s, Array2};
use rayon::ThreadPoolBuilder;
use std::fs;
use std::io;
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fvs-score-edges-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed),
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
    Array2::from_shape_fn((rows, dimensions), |(row, column)| {
        ((column * column + (row + shift + 3) * column + row * 7 + shift) % 43) as f64 - 21.0
    })
}

fn expected(scores: &Array2<f64>, minimum: f64) -> Vec<SimilarityEdge> {
    scores.indexed_iter().filter(|(_, &score)| score.is_finite() && score >= minimum)
        .map(|((row, column), &score)| SimilarityEdge { row, column, score }).collect()
}

fn same(actual: &[SimilarityEdge], wanted: &[SimilarityEdge]) {
    assert_eq!(actual.len(), wanted.len());
    for (actual, wanted) in actual.iter().zip(wanted) {
        assert_eq!((actual.row, actual.column), (wanted.row, wanted.column));
        assert_eq!(actual.score.to_bits(), wanted.score.to_bits());
    }
}

fn sorted(mut edges: Vec<SimilarityEdge>) -> Vec<SimilarityEdge> {
    edges.sort_by_key(|edge| (edge.row, edge.column));
    edges
}

fn collect(mut stream: ScoreFileEdges) -> Vec<SimilarityEdge> {
    assert_eq!(stream.size_hint(), (0, None));
    let mut result = Vec::new();
    while let Some(chunk) = stream.next() {
        let chunk = chunk.unwrap();
        assert!(!chunk.is_empty() && chunk.len() <= stream.chunk_size());
        assert!(chunk.iter().all(|edge| edge.row < stream.query_rows()
            && edge.column < stream.candidate_rows() && edge.score.is_finite()
            && edge.score >= stream.min_score()));
        result.extend(chunk);
    }
    assert!(stream.is_closed() && stream.is_validated());
    assert!(stream.next().is_none());
    stream.finish().unwrap();
    result
}

fn checksum(bytes: &mut [u8]) {
    let end = bytes.len() - 8;
    let hash = bytes[..end].iter().fold(0xcbf29ce484222325u64, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    });
    bytes[end..].copy_from_slice(&hash.to_le_bytes());
}

#[test]
fn all_measures_match_complete_rectangular_scores_with_unequal_blocks_and_owned_chunks() {
    let directory = Directory::new();
    let queries = directory.path("queries.fvs");
    let candidates = directory.path("candidates.fvs");
    let mut query_rows = fixture(5, 29, 7).slice_move(s![..;-1, ..;-1]);
    let mut candidate_rows = fixture(7, 29, 0).slice_move(s![..;-1, ..;-1]);
    query_rows.row_mut(1).fill(0.0);
    query_rows[(3, 7)] = f64::NAN;
    candidate_rows.row_mut(2).fill(3.0);
    candidate_rows[(5, 9)] = f64::INFINITY;
    for measure in SimilarityMeasure::ALL {
        let query_index = SimilarityIndex::new(query_rows.clone(), measure);
        let candidate_index = SimilarityIndex::new(candidate_rows.clone(), measure);
        query_index.save(&queries).unwrap();
        candidate_index.save(&candidates).unwrap();
        let scores = candidate_index.scores_index(&query_index, Some(71)).unwrap();
        for (query_block, candidate_block) in [(1, 3), (2, 2), (3, 2), (20, 20)] {
            for minimum in [-1.0, 0.3] {
                let wanted = expected(&scores, minimum);
                for chunk_size in [1, 4, usize::MAX] {
                    let stream = ScoreFileEdges::open(
                        &queries, &candidates, minimum, Some(71), query_block, candidate_block, chunk_size,
                    ).unwrap();
                    assert_eq!((stream.query_rows(), stream.candidate_rows(), stream.dimensions()), (5, 7, 29));
                    assert_eq!((stream.query_block_rows(), stream.candidate_block_rows()), (query_block, candidate_block));
                    assert_eq!((stream.measure(), stream.seed(), stream.chunk_size()), (measure, 71, chunk_size));
                    assert_eq!((stream.start_tile(), stream.stop_tile()), (0, stream.total_tiles()));
                    same(&sorted(collect(stream)), &wanted);
                }
            }
        }
    }
}

#[test]
fn same_file_join_keeps_both_directions_and_equal_ids_without_top_k_truncation() {
    let directory = Directory::new();
    let path = directory.path("same.fvs");
    SimilarityIndex::new(axis_rows(4), SimilarityMeasure::CosineSimilarity)
        .save(&path).unwrap();
    let wanted = vec![
        (0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2),
        (0, 3), (1, 3), (2, 0), (2, 1), (2, 2), (3, 0),
        (3, 1), (3, 2), (2, 3), (3, 3),
    ];
    let actual = collect(ScoreFileEdges::open(&path, &path, 1.0, Some(0), 2, 3, 2).unwrap());
    assert_eq!(actual.iter().map(|edge| (edge.row, edge.column)).collect::<Vec<_>>(), wanted);
    assert!(actual.iter().all(|edge| edge.score == 1.0));
    // A validated one-tile source must keep yielding its remaining chunks.
    let mut stream = ScoreFileEdges::open(&path, &path, 1.0, None, 20, 20, 1).unwrap();
    for position in 0..16 {
        assert_eq!(stream.next().unwrap().unwrap().len(), 1);
        assert_eq!(stream.is_validated(), position == 15);
        assert_eq!(stream.is_closed(), position == 15);
    }
    assert!(stream.next().is_none());
}

#[test]
fn sampled_directed_streams_and_adjacent_partitions_preserve_global_candidate_ids() {
    let directory = Directory::new();
    let queries = directory.path("queries.fvs");
    let candidates = directory.path("candidates.fvs");
    for measure in [SimilarityMeasure::ApproximateDistanceCorrelation, SimilarityMeasure::JensenShannonDependencyMeasure] {
        let query_index = SimilarityIndex::new(fixture(5, 1019, 13), measure);
        let candidate_index = SimilarityIndex::new(fixture(7, 1019, 0), measure);
        query_index.save(&queries).unwrap();
        candidate_index.save(&candidates).unwrap();
        for seed in [0, u64::MAX] {
            let wanted = expected(&candidate_index.scores_index(&query_index, Some(seed)).unwrap(), -1.0);
            for workers in [1, 3] {
                ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
                    for (query_block, candidate_block) in [(2, 3), (3, 2), (20, 20)] {
                        let full = ScoreFileEdges::open(
                            &queries, &candidates, -1.0, Some(seed), query_block, candidate_block, 3,
                        ).unwrap();
                        let total = full.total_tiles();
                        let all = collect(full);
                        same(&sorted(all.clone()), &wanted);
                        let mut boundaries = vec![0, 1, total / 2, total - 1, total];
                        boundaries.sort_unstable();
                        boundaries.dedup();
                        let mut joined = Vec::new();
                        for pair in boundaries.windows(2) {
                            let range = pair[0]..pair[1];
                            let part = ScoreFileEdges::open_range(
                                &queries, &candidates, -1.0, Some(seed), query_block, candidate_block, 2, range.clone(),
                            ).unwrap();
                            assert_eq!((part.start_tile(), part.stop_tile()), (range.start, range.end));
                            joined.extend(collect(part));
                        }
                        same(&joined, &all);
                    }
                });
            }
        }
        let first = ScoreFileEdges::open(&queries, &candidates, -1.0, None, 2, 3, 2).unwrap();
        let seed = first.seed();
        let wanted = collect(first);
        same(&collect(ScoreFileEdges::open(&queries, &candidates, -1.0, Some(seed), 2, 3, 4).unwrap()), &wanted);
    }
}

fn write_rows(path: &Path, rows: Array2<f64>) {
    SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity).save(path).unwrap();
}

fn axis_rows(rows: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, 2), |(_, column)| if column == 0 { 1.0 } else { 0.0 })
}

#[test]
fn a_single_query_and_single_candidate_still_emit_their_matching_cell() {
    let directory = Directory::new();
    let queries = directory.path("queries.fvs");
    let candidates = directory.path("candidates.fvs");
    write_rows(&queries, axis_rows(1));
    write_rows(&candidates, axis_rows(1));
    let stream = ScoreFileEdges::open(&queries, &candidates, 1.0, Some(9), 2, 3, 1).unwrap();
    assert_eq!(stream.total_tiles(), 1);
    assert_eq!(collect(stream), [SimilarityEdge { row: 0, column: 0, score: 1.0 }]);
}

#[test]
fn final_chunk_waits_for_both_complete_inputs_even_when_trailing_tiles_do_not_match() {
    let directory = Directory::new();
    let queries = directory.path("queries.fvs");
    let candidates = directory.path("candidates.fvs");
    write_rows(&queries, array![[1.0, 0.0], [0.0, -1.0]]);
    write_rows(&candidates, array![[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]);
    let query_bytes = fs::read(&queries).unwrap();
    let candidate_bytes = fs::read(&candidates).unwrap();
    let mut valid = ScoreFileEdges::open(&queries, &candidates, 1.0, None, 1, 1, 1).unwrap();
    assert_eq!(valid.next().unwrap().unwrap(), [SimilarityEdge { row: 0, column: 0, score: 1.0 }]);
    assert!(valid.is_validated() && valid.is_closed());
    for bad_query in [false, true] {
        for corruption in 0..3 {
            fs::write(&queries, &query_bytes).unwrap();
            fs::write(&candidates, &candidate_bytes).unwrap();
            let path = if bad_query { &queries } else { &candidates };
            let mut bad = fs::read(path).unwrap();
            match corruption {
                0 => *bad.last_mut().unwrap() ^= 1,
                1 => { bad.pop(); },
                _ => bad.push(1),
            }
            fs::write(path, bad).unwrap();
            for chunk_size in [1, 2, usize::MAX] {
                for minimum in [1.0, 2.0] {
                    let mut stream = ScoreFileEdges::open(&queries, &candidates, minimum, None, 1, 1, chunk_size).unwrap();
                    assert!(stream.next().unwrap().is_err());
                    assert!(stream.is_closed() && !stream.is_validated());
                    assert!(stream.next().is_none() && stream.next().is_none());
                    assert_eq!(stream.finish().unwrap_err().kind(), io::ErrorKind::InvalidInput);
                }
            }
            for range in [0..0, 0..1, 2..3] {
                let mut stream = ScoreFileEdges::open_range(&queries, &candidates, 1.0, None, 1, 1, 1, range).unwrap();
                assert!(stream.next().unwrap().is_err());
                assert!(!stream.is_validated());
            }
        }
    }
}

#[test]
fn emitted_chunks_are_provisional_and_finish_and_close_keep_distinct_contracts() {
    let directory = Directory::new();
    let queries = directory.path("queries.fvs");
    let candidates = directory.path("candidates.fvs");
    write_rows(&queries, axis_rows(5));
    write_rows(&candidates, axis_rows(7));
    let original = fs::read(&queries).unwrap();
    let mut bad = original.clone();
    *bad.last_mut().unwrap() ^= 1;
    fs::write(&queries, &bad).unwrap();
    let mut stream = ScoreFileEdges::open(&queries, &candidates, 0.0, None, 1, 1, 1).unwrap();
    let held = stream.next().unwrap().unwrap();
    assert!(!stream.is_validated());
    let errors = stream.by_ref().filter(Result::is_err).count();
    assert_eq!(errors, 1);
    assert!(stream.is_closed() && !stream.is_validated());
    assert_eq!(held, [SimilarityEdge { row: 0, column: 0, score: 1.0 }]);
    fs::write(&queries, original).unwrap();
    for finish in [false, true] {
        let mut stream = ScoreFileEdges::open(&queries, &candidates, 0.0, None, 20, 20, 1).unwrap();
        let retained = stream.next().unwrap().unwrap();
        assert!(!stream.is_closed() && !stream.is_validated());
        if finish { stream.finish().unwrap(); stream.finish().unwrap(); }
        stream.close();
        stream.close();
        assert_eq!(stream.is_validated(), finish);
        assert!(stream.is_closed() && stream.next().is_none());
        assert_eq!(retained.len(), 1);
        if !finish { assert!(stream.finish().is_err()); }
    }
}

#[test]
fn empty_axes_and_huge_zero_width_headers_validate_without_scoring_or_header_sized_allocations() {
    let directory = Directory::new();
    let queries = directory.path("queries.fvs");
    let candidates = directory.path("candidates.fvs");
    for (query_rows, candidate_rows, dimensions) in [(0, 0, 7), (0, 7, 7), (5, 0, 7), (5, 7, 0)] {
        for measure in [SimilarityMeasure::KendallTau, SimilarityMeasure::CosineSimilarity] {
            SimilarityIndex::new(fixture(query_rows, dimensions, 3), measure).save(&queries).unwrap();
            SimilarityIndex::new(fixture(candidate_rows, dimensions, 0), measure).save(&candidates).unwrap();
            assert!(collect(ScoreFileEdges::open(&queries, &candidates, -1.0, None, 2, 3, usize::MAX).unwrap()).is_empty());
            for path in [&queries, &candidates] {
                let original = fs::read(path).unwrap();
                let mut bad = original.clone();
                *bad.last_mut().unwrap() ^= 1;
                fs::write(path, bad).unwrap();
                let mut stream = ScoreFileEdges::open(&queries, &candidates, -1.0, None, 2, 3, usize::MAX).unwrap();
                assert!(stream.next().unwrap().is_err());
                fs::write(path, original).unwrap();
            }
        }
    }
    for path in [&queries, &candidates] {
        SimilarityIndex::new(Array2::zeros((0, 0)), SimilarityMeasure::KendallTau).save(path).unwrap();
        let mut bytes = fs::read(path).unwrap();
        bytes[16..24].copy_from_slice(&(isize::MAX as u64).to_le_bytes());
        checksum(&mut bytes);
        fs::write(path, bytes).unwrap();
    }
    let full = ScoreFileEdges::open(&queries, &candidates, -1.0, None, 1, 1, usize::MAX).unwrap();
    let total = full.total_tiles();
    assert!(total > usize::MAX as u128);
    assert!(collect(full).is_empty());
    assert!(collect(ScoreFileEdges::open_range(&queries, &candidates, -1.0, None, 1, 1, 1, total - 1..total).unwrap()).is_empty());
}

#[test]
fn pinned_inputs_keep_their_contents_after_both_pathnames_are_replaced() {
    let directory = Directory::new();
    let queries = directory.path("queries.fvs");
    let candidates = directory.path("candidates.fvs");
    let query_index = SimilarityIndex::new(fixture(5, 29, 13), SimilarityMeasure::SpearmanRho);
    let candidate_index = SimilarityIndex::new(fixture(7, 29, 0), SimilarityMeasure::SpearmanRho);
    query_index.save(&queries).unwrap();
    candidate_index.save(&candidates).unwrap();
    let wanted = expected(&candidate_index.scores_index(&query_index, Some(13)).unwrap(), -1.0);
    let stream = ScoreFileEdges::open(&queries, &candidates, -1.0, Some(13), 2, 3, 1).unwrap();
    write_rows(&queries, Array2::zeros((1, 2)));
    write_rows(&candidates, Array2::zeros((0, 3)));
    same(&sorted(collect(stream)), &wanted);
}

#[test]
fn invalid_parameters_and_mismatched_schemas_fail_before_traversal() {
    let directory = Directory::new();
    let queries = directory.path("queries.fvs");
    let candidates = directory.path("candidates.fvs");
    for minimum in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        assert_eq!(ScoreFileEdges::open(&queries, &candidates, minimum, None, 2, 3, 1).err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
    for (q, c, chunk) in [(0, 2, 1), (2, 0, 1), (2, 2, 0), (usize::MAX, 2, 1)] {
        assert_eq!(ScoreFileEdges::open(&queries, &candidates, 0.0, None, q, c, chunk).err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
    assert_eq!(ScoreFileEdges::open_range(&queries, &candidates, 0.0, None, 2, 3, 1,
        (Bound::Excluded(u128::MAX), Bound::Unbounded)).err().unwrap().kind(), io::ErrorKind::InvalidInput);
    write_rows(&queries, fixture(5, 7, 3));
    write_rows(&candidates, fixture(7, 7, 0));
    for range in [2..1, 0..10] {
        assert_eq!(ScoreFileEdges::open_range(&queries, &candidates, 0.0, None, 2, 3, 1, range).err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
    write_rows(&candidates, fixture(7, 8, 0));
    assert!(ScoreFileEdges::open(&queries, &candidates, 0.0, None, 2, 3, 1).is_err());
    SimilarityIndex::new(fixture(7, 7, 0), SimilarityMeasure::KendallTau).save(&candidates).unwrap();
    assert!(ScoreFileEdges::open(&queries, &candidates, 0.0, None, 2, 3, 1).is_err());
}
