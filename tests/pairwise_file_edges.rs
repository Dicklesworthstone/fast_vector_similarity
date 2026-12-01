use fast_vector_similarity::{PairwiseFileEdges, SimilarityEdge, SimilarityIndex, SimilarityMeasure};
use ndarray::{array, Array2};
use rayon::ThreadPoolBuilder;
use std::fs;
use std::io;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fvs-pairwise-file-edges-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> PathBuf { self.0.join("corpus.fvs") }
}

impl Drop for TestDir {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn fixture(rows: usize, width: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, width), |(r, c)| {
        ((c * c + (r + 7) * c + 13 * r) % 43) as f64 - 21.0
    })
}

fn bytes(index: &SimilarityIndex) -> Vec<u8> {
    let mut output = Vec::new();
    index.write_to(&mut output).unwrap();
    output
}

fn checksum(bytes: &mut [u8]) {
    let end = bytes.len() - 8;
    let hash = bytes[..end].iter().fold(0xcbf29ce484222325u64, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    });
    bytes[end..].copy_from_slice(&hash.to_le_bytes());
}

fn oracle(scores: &Array2<f64>, block: usize, minimum: f64, range: Range<u128>) -> Vec<SimilarityEdge> {
    let mut result = Vec::new();
    let mut ordinal = 0;
    for row in (0..scores.nrows()).step_by(block) {
        for column in (row..scores.nrows()).step_by(block) {
            if range.contains(&ordinal) {
                for i in row..scores.nrows().min(row + block) {
                    for j in column..scores.nrows().min(column + block) {
                        let score = scores[(i, j)];
                        if i < j && score.is_finite() && score >= minimum {
                            result.push(SimilarityEdge { row: i, column: j, score });
                        }
                    }
                }
            }
            ordinal += 1;
        }
    }
    result
}

fn same(actual: &[SimilarityEdge], expected: &[SimilarityEdge]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!((actual.row, actual.column), (expected.row, expected.column));
        assert_eq!(actual.score.to_bits(), expected.score.to_bits());
    }
}

fn collect(mut edges: PairwiseFileEdges) -> Vec<SimilarityEdge> {
    let mut output = Vec::new();
    assert_eq!(edges.size_hint(), (0, None));
    while let Some(chunk) = edges.next() {
        let chunk = chunk.unwrap();
        assert!(!chunk.is_empty() && chunk.len() <= edges.chunk_size());
        assert!(chunk.iter().all(|edge| edge.row < edge.column && edge.score.is_finite()
            && edge.score >= edges.min_score()));
        output.extend(chunk);
    }
    assert!(edges.is_closed() && edges.is_validated());
    assert!(edges.next().is_none());
    edges.finish().unwrap();
    output
}

#[test]
fn every_measure_matches_thresholded_dense_pairs_and_preserves_tile_major_order() {
    let directory = TestDir::new();
    let path = directory.path();
    let mut rows = fixture(7, 29);
    rows.row_mut(1).fill(0.0);
    rows[(4, 7)] = f64::NAN;
    rows[(5, 9)] = f64::INFINITY;
    let duplicate = rows.row(0).to_owned();
    rows.row_mut(6).assign(&duplicate);
    for measure in SimilarityMeasure::ALL {
        let index = SimilarityIndex::new(rows.clone(), measure);
        index.save(&path).unwrap();
        let saved = fs::read(&path).unwrap();
        let scores = index.pairwise_similarity(Some(71));
        for block_rows in [1, 3, 20] {
            for minimum in [-1.0, 0.3] {
                let expected = oracle(&scores, block_rows, minimum, 0..u128::MAX);
                for chunk_size in [1, 3, usize::MAX] {
                    let edges = PairwiseFileEdges::open(&path, minimum, Some(71), block_rows, chunk_size).unwrap();
                    assert_eq!((edges.total_rows(), edges.dimensions(), edges.measure()), (7, 29, measure));
                    assert_eq!((edges.block_rows(), edges.chunk_size(), edges.seed()), (block_rows, chunk_size, 71));
                    assert_eq!(edges.start_tile(), 0);
                    assert_eq!(edges.stop_tile(), edges.total_tiles());
                    same(&collect(edges), &expected);
                }
            }
        }
        assert_eq!(fs::read(&path).unwrap(), saved);
    }
}

#[test]
fn final_validated_tile_remains_available_across_many_output_chunks() {
    let directory = TestDir::new();
    let path = directory.path();
    let index = SimilarityIndex::new(Array2::from_elem((5, 2), 1.0), SimilarityMeasure::CosineSimilarity);
    index.save(&path).unwrap();
    let expected = oracle(&index.pairwise_similarity(Some(8)), 20, -1.0, 0..1);
    assert_eq!(expected.len(), 10);
    for chunk_size in [1, 2, 3] {
        let mut edges = PairwiseFileEdges::open(&path, -1.0, Some(8), 20, chunk_size).unwrap();
        assert_eq!(edges.total_tiles(), 1);
        let mut actual = Vec::new();
        while let Some(chunk) = edges.next() {
            let chunk = chunk.unwrap();
            assert_eq!(chunk.len(), chunk_size.min(10 - actual.len()));
            actual.extend(chunk);
            assert_eq!(edges.is_closed(), actual.len() == 10);
            assert_eq!(edges.is_validated(), actual.len() == 10);
        }
        same(&actual, &expected);
    }
}

#[test]
fn inclusive_ties_return_all_edges_without_self_loops_or_top_k_truncation() {
    let directory = TestDir::new();
    let path = directory.path();
    let rows = array![[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity).save(&path).unwrap();
    let actual = collect(PairwiseFileEdges::open(&path, 1.0, None, 3, 2).unwrap());
    assert_eq!(actual, vec![
        SimilarityEdge { row: 0, column: 1, score: 1.0 },
        SimilarityEdge { row: 0, column: 4, score: 1.0 },
        SimilarityEdge { row: 1, column: 4, score: 1.0 },
        SimilarityEdge { row: 2, column: 5, score: 1.0 },
    ]);
}

#[test]
fn sampled_pairs_and_adjacent_tile_partitions_preserve_global_seeds() {
    let directory = TestDir::new();
    let path = directory.path();
    let pools: Vec<_> = [1, 3].into_iter().map(|workers| {
        ThreadPoolBuilder::new().num_threads(workers).build().unwrap()
    }).collect();
    for measure in [SimilarityMeasure::ApproximateDistanceCorrelation, SimilarityMeasure::JensenShannonDependencyMeasure] {
        let index = SimilarityIndex::new(fixture(5, 1019), measure);
        index.save(&path).unwrap();
        for seed in [0, u64::MAX] {
            let scores = index.pairwise_similarity(Some(seed));
            for pool in &pools {
                pool.install(|| {
                    for block_rows in [1, 2, 8] {
                        let expected = oracle(&scores, block_rows, 0.0, 0..u128::MAX);
                        let full = PairwiseFileEdges::open(&path, 0.0, Some(seed), block_rows, 2).unwrap();
                        let total = full.total_tiles();
                        same(&collect(full), &expected);
                        let mut joined = Vec::new();
                        for range in [0..0, 0..1, 1..total / 2 + 1, total / 2 + 1..total] {
                            let part = PairwiseFileEdges::open_range(
                                &path, 0.0, Some(seed), block_rows, 3, range.clone(),
                            ).unwrap();
                            assert_eq!((part.start_tile(), part.stop_tile()), (range.start, range.end));
                            let actual = collect(part);
                            same(&actual, &oracle(&scores, block_rows, 0.0, range));
                            joined.extend(actual);
                        }
                        same(&joined, &expected);
                    }
                });
            }
        }
        let first = PairwiseFileEdges::open(&path, -1.0, None, 2, 1).unwrap();
        let seed = first.seed();
        let expected = collect(first);
        same(&collect(PairwiseFileEdges::open(&path, -1.0, Some(seed), 2, 4).unwrap()), &expected);
    }
}

#[test]
fn final_matching_chunk_waits_for_empty_trailing_tiles_and_discards_partial_output_on_error() {
    let directory = TestDir::new();
    let path = directory.path();
    // Only the first diagonal tile has a qualifying pair. A full chunk must
    // not escape before corruption in the following nonmatching region.
    let index = SimilarityIndex::new(array![[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], SimilarityMeasure::CosineSimilarity);
    let saved = bytes(&index);
    fs::write(&path, &saved).unwrap();
    let mut valid = PairwiseFileEdges::open(&path, 1.0, None, 2, 1).unwrap();
    assert_eq!(valid.next().unwrap().unwrap(), [SimilarityEdge { row: 0, column: 1, score: 1.0 }]);
    assert!(valid.is_closed() && valid.is_validated());
    assert!(valid.next().is_none());
    let mut corrupt = saved.clone();
    *corrupt.last_mut().unwrap() ^= 1;
    let mut trailing = saved.clone();
    trailing.push(1);
    for (bad, kind) in [
        (corrupt, io::ErrorKind::InvalidData),
        (trailing, io::ErrorKind::InvalidData),
        (saved[..saved.len() - 3].to_vec(), io::ErrorKind::UnexpectedEof),
    ] {
        fs::write(&path, bad).unwrap();
        for chunk_size in [1, 2, usize::MAX] {
            for minimum in [1.0, 2.0] {
                let mut edges = PairwiseFileEdges::open(&path, minimum, None, 2, chunk_size).unwrap();
                assert_eq!(edges.next().unwrap().unwrap_err().kind(), kind);
                assert!(edges.is_closed() && !edges.is_validated());
                assert!(edges.next().is_none());
                assert!(edges.next().is_none());
                assert_eq!(edges.finish().unwrap_err().kind(), io::ErrorKind::InvalidInput);
            }
        }
    }
}

#[test]
fn previously_emitted_chunks_stay_provisional_and_ranges_validate_unscored_tails() {
    let directory = TestDir::new();
    let path = directory.path();
    let mut corrupt = bytes(&SimilarityIndex::new(Array2::from_elem((6, 2), 1.0), SimilarityMeasure::CosineSimilarity));
    *corrupt.last_mut().unwrap() ^= 1;
    fs::write(&path, corrupt).unwrap();
    let mut edges = PairwiseFileEdges::open(&path, 0.0, None, 2, 2).unwrap();
    assert_eq!(edges.next().unwrap().unwrap().len(), 2);
    assert!(!edges.is_closed() && !edges.is_validated());
    let mut errors = 0;
    for chunk in edges.by_ref() {
        if let Err(error) = chunk {
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            errors += 1;
        }
    }
    assert_eq!(errors, 1);
    assert!(edges.is_closed() && !edges.is_validated());
    for range in [0..0, 0..1, 1..2] {
        let mut ranged = PairwiseFileEdges::open_range(&path, 0.0, None, 2, 1, range).unwrap();
        assert_eq!(ranged.next().unwrap().unwrap_err().kind(), io::ErrorKind::InvalidData);
        assert!(ranged.next().is_none());
    }
}

#[test]
fn empty_singleton_zero_width_and_legacy_inputs_validate_without_empty_output_chunks() {
    let directory = TestDir::new();
    let path = directory.path();
    for measure in SimilarityMeasure::ALL {
        for shape in [(0, 0), (0, 17), (1, 17), (6, 0)] {
            let saved = bytes(&SimilarityIndex::new(fixture(shape.0, shape.1), measure));
            fs::write(&path, &saved).unwrap();
            assert!(collect(PairwiseFileEdges::open(&path, -1.0, None, 2, 2).unwrap()).is_empty());
            let mut bad = saved;
            *bad.last_mut().unwrap() ^= 1;
            fs::write(&path, bad).unwrap();
            let mut edges = PairwiseFileEdges::open(&path, -1.0, None, 2, 2).unwrap();
            assert_eq!(edges.next().unwrap().unwrap_err().kind(), io::ErrorKind::InvalidData);
        }
    }
    let rows = fixture(7, 17);
    let mut legacy = b"FVSIDX\0\0".to_vec();
    legacy.extend(1u32.to_le_bytes());
    legacy.extend([5, 0, 0, 0]);
    legacy.extend(7u64.to_le_bytes());
    legacy.extend(17u64.to_le_bytes());
    legacy.extend((rows.len() as u64 * 8).to_le_bytes());
    for &value in &rows { legacy.extend(value.to_le_bytes()); }
    legacy.extend([0; 8]);
    checksum(&mut legacy);
    fs::write(&path, legacy).unwrap();
    let expected = oracle(&SimilarityIndex::new(rows, SimilarityMeasure::HoeffdingD).pairwise_similarity(Some(7)), 3, -1.0, 0..u128::MAX);
    same(&collect(PairwiseFileEdges::open(&path, -1.0, Some(7), 3, 2).unwrap()), &expected);

    let mut huge = bytes(&SimilarityIndex::new(Array2::zeros((0, 0)), SimilarityMeasure::KendallTau));
    huge[16..24].copy_from_slice(&(isize::MAX as u64).to_le_bytes());
    checksum(&mut huge);
    fs::write(&path, huge).unwrap();
    let edges = PairwiseFileEdges::open(&path, -1.0, None, 1, usize::MAX).unwrap();
    assert!(edges.total_tiles() > usize::MAX as u128);
    assert!(collect(edges).is_empty());
}

#[test]
fn pinned_source_and_early_finish_close_preserve_cursor_and_validation_contracts() {
    let directory = TestDir::new();
    let path = directory.path();
    let index = SimilarityIndex::new(fixture(7, 29), SimilarityMeasure::SpearmanRho);
    index.save(&path).unwrap();
    let expected = oracle(&index.pairwise_similarity(Some(81)), 2, -1.0, 0..u128::MAX);
    let pinned = PairwiseFileEdges::open(&path, -1.0, Some(81), 2, 2).unwrap();
    SimilarityIndex::new(array![[1.0, 0.0]], SimilarityMeasure::CosineSimilarity).save(&path).unwrap();
    same(&collect(pinned), &expected);

    index.save(&path).unwrap();
    let mut finished = PairwiseFileEdges::open(&path, -1.0, Some(81), 20, 1).unwrap();
    let retained = finished.next().unwrap().unwrap();
    assert!(!finished.is_closed() && !finished.is_validated());
    finished.finish().unwrap();
    finished.finish().unwrap();
    finished.close();
    assert!(finished.is_closed() && finished.is_validated());
    assert!(finished.next().is_none());
    assert_eq!(retained.len(), 1);
    let mut closed = PairwiseFileEdges::open(&path, -1.0, None, 20, 1).unwrap();
    closed.next().unwrap().unwrap();
    closed.close();
    closed.close();
    assert!(closed.is_closed() && !closed.is_validated());
    assert!(closed.next().is_none());
    assert_eq!(closed.finish().unwrap_err().kind(), io::ErrorKind::InvalidInput);
}

#[test]
fn invalid_thresholds_sizes_and_ranges_fail_before_scoring_or_eager_chunk_allocation() {
    let directory = TestDir::new();
    let missing = directory.0.join("missing.fvs");
    for minimum in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        assert_eq!(PairwiseFileEdges::open(&missing, minimum, None, 2, 2).err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
    for (block, chunk) in [(0, 1), (1, 0), (usize::MAX, 1)] {
        assert_eq!(PairwiseFileEdges::open(&missing, 0.0, None, block, chunk).err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
    assert_eq!(PairwiseFileEdges::open(&missing, 0.0, None, 2, usize::MAX).err().unwrap().kind(), io::ErrorKind::NotFound);
    assert_eq!(PairwiseFileEdges::open_range(&missing, 0.0, None, 2, 2, ..=u128::MAX).err().unwrap().kind(), io::ErrorKind::InvalidInput);
    let path = directory.path();
    SimilarityIndex::new(fixture(4, 7), SimilarityMeasure::CosineSimilarity).save(&path).unwrap();
    for range in [2..1, 0..4] {
        assert_eq!(PairwiseFileEdges::open_range(&path, 0.0, None, 2, 2, range).err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
}
