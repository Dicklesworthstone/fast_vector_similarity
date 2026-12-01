use fast_vector_similarity::{
    pairwise_similarity, pairwise_top_k, PairwiseFileTopK, SimilarityIndex,
    SimilarityMatch, SimilarityMeasure,
};
use ndarray::{array, s, Array2};
use rayon::ThreadPoolBuilder;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fvs-pairwise-file-topk-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> PathBuf { self.0.join("corpus.fvs") }
}

impl Drop for TestDir {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn fixture(rows: usize, dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions), |(row, column)| {
        ((column * column + (row + 3) * column + row * 11) % 47) as f64 - 23.0
    })
}

fn bytes(index: &SimilarityIndex) -> Vec<u8> {
    let mut bytes = Vec::new();
    index.write_to(&mut bytes).unwrap();
    bytes
}

fn checksum(bytes: &mut [u8]) {
    let end = bytes.len() - 8;
    let hash = bytes[..end].iter().fold(0xcbf29ce484222325u64, |hash, &byte| {
        (hash ^ byte as u64).wrapping_mul(0x100000001b3)
    });
    bytes[end..].copy_from_slice(&hash.to_le_bytes());
}

fn legacy_hoeffding(rows: &Array2<f64>) -> Vec<u8> {
    let mut data = b"FVSIDX\0\0".to_vec();
    data.extend(1u32.to_le_bytes());
    data.extend([5, 0, 0, 0]);
    data.extend((rows.nrows() as u64).to_le_bytes());
    data.extend((rows.ncols() as u64).to_le_bytes());
    data.extend((rows.len() as u64 * 8).to_le_bytes());
    for &value in rows { data.extend(value.to_le_bytes()); }
    data.extend([0; 8]);
    checksum(&mut data);
    data
}

// Independent graph reduction: rank complete pairwise matrix rows, rather
// than using the production heap selection or streaming block reduction.
fn reference(scores: &Array2<f64>, k: usize, minimum: Option<f64>) -> Vec<Vec<SimilarityMatch>> {
    scores.rows().into_iter().enumerate().map(|(row, scores)| {
        let mut neighbors: Vec<_> = scores.iter().enumerate()
            .filter(|&(column, score)| row != column && score.is_finite()
                && minimum.map_or(true, |minimum| *score >= minimum))
            .map(|(index, &score)| SimilarityMatch { index, score }).collect();
        neighbors.sort_by(|left, right| right.score.partial_cmp(&left.score).unwrap()
            .then(left.index.cmp(&right.index)));
        neighbors.truncate(k);
        neighbors
    }).collect()
}

fn assert_bits(actual: &[Vec<SimilarityMatch>], expected: &[Vec<SimilarityMatch>]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.index, expected.index);
            assert_eq!(actual.score.to_bits(), expected.score.to_bits(),
                "score differs for neighbor {}", expected.index);
        }
    }
}

fn collect(
    path: &Path, rows: usize, k: usize, seed: u64, block_rows: usize, minimum: Option<f64>,
) -> Vec<Vec<SimilarityMatch>> {
    let mut graph = PairwiseFileTopK::open(path, k, Some(seed), block_rows, minimum).unwrap();
    assert_eq!(graph.total_rows(), rows);
    assert_eq!(graph.k(), k);
    assert_eq!(graph.block_rows(), block_rows);
    assert_eq!(graph.seed(), seed);
    assert_eq!(graph.size_hint(), (0, None));
    assert!(!graph.is_closed() && !graph.is_validated());
    let mut result = Vec::new();
    while let Some(batch) = graph.next() {
        let (offset, neighbors) = batch.unwrap();
        assert_eq!(offset, result.len());
        assert_eq!(neighbors.len(), block_rows.min(rows - offset));
        result.extend(neighbors);
        assert_eq!(graph.is_validated(), result.len() == rows);
        assert_eq!(graph.is_closed(), result.len() == rows);
    }
    assert_eq!(result.len(), rows);
    assert!(graph.is_closed() && graph.is_validated());
    assert!(graph.next().is_none());
    graph.finish().unwrap();
    graph.close();
    assert!(graph.is_validated());
    result
}

#[test]
fn all_metrics_match_full_graphs_and_independent_ranking_across_block_edges() {
    let directory = TestDir::new();
    let path = directory.path();
    let logical = Array2::from_shape_fn((8, 31), |(row, column)| {
        let coordinate = ((column * column + (row % 4 + 3) * column + row % 4 * 11) % 47) as f64 - 23.0;
        match row {
            1 => 7.0,
            2 => if column % 2 == 0 { -0.0 } else { 0.0 },
            3 => coordinate * 1.0e306,
            5 if column == 3 => f64::NAN,
            6 if column == 3 => f64::INFINITY,
            _ => coordinate,
        }
    });
    // Reversed, strided storage and duplicate vectors preserve logical row IDs.
    let rows = Array2::from_shape_fn((16, 62), |(row, column)| logical[(row / 2, column / 2)])
        .slice_move(s![..;2, ..;2]).slice_move(s![..;-1, ..;-1]);
    let pools: Vec<_> = [1, 3].into_iter()
        .map(|workers| ThreadPoolBuilder::new().num_threads(workers).build().unwrap()).collect();
    for measure in SimilarityMeasure::ALL {
        let scores = pairwise_similarity(&rows, measure, Some(37));
        let index = SimilarityIndex::new(rows.clone(), measure);
        index.save(&path).unwrap();
        let original = fs::read(&path).unwrap();
        for k in [1, usize::MAX] {
            for minimum in [None, Some(0.2)] {
                let expected = reference(&scores, k, minimum);
                assert_bits(&pairwise_top_k(&rows, k, measure, Some(37), minimum).unwrap(), &expected);
                for pool in &pools {
                    for block_rows in [1, 3, 20] {
                        pool.install(|| assert_bits(
                            &collect(&path, rows.nrows(), k, 37, block_rows, minimum), &expected,
                        ));
                    }
                }
            }
        }
        assert_eq!(fs::read(&path).unwrap(), original);
    }
}

#[test]
fn sampled_graphs_preserve_canonical_orientation_global_pair_seeds_and_auto_replay() {
    let directory = TestDir::new();
    let path = directory.path();
    let rows = fixture(5, 1013);
    let pools: Vec<_> = [1, 3].into_iter()
        .map(|workers| ThreadPoolBuilder::new().num_threads(workers).build().unwrap()).collect();
    for measure in [SimilarityMeasure::ApproximateDistanceCorrelation,
        SimilarityMeasure::JensenShannonDependencyMeasure]
    {
        SimilarityIndex::new(rows.clone(), measure).save(&path).unwrap();
        for seed in [0, u64::MAX] {
            let expected = reference(&pairwise_similarity(&rows, measure, Some(seed)), 4, None);
            for pool in &pools {
                for block_rows in [1, 2, 4] {
                    pool.install(|| assert_bits(&collect(&path, 5, 4, seed, block_rows, None), &expected));
                }
            }
        }
        let mut automatic = PairwiseFileTopK::open(&path, 4, None, 2, None).unwrap();
        let seed = automatic.seed();
        let (offset, first) = automatic.next().unwrap().unwrap();
        assert_eq!(offset, 0);
        automatic.finish().unwrap();
        let expected = reference(&pairwise_similarity(&rows, measure, Some(seed)), 4, None);
        assert_bits(&first, &expected[..2]);
        assert_bits(&collect(&path, 5, 4, seed, 3, None), &expected);
    }
}

#[test]
fn thresholds_are_inclusive_ties_keep_original_ids_and_self_rows_are_excluded() {
    let directory = TestDir::new();
    let path = directory.path();
    let rows = array![[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, 0.0]];
    SimilarityIndex::new(rows.clone(), SimilarityMeasure::CosineSimilarity).save(&path).unwrap();
    let expected = vec![
        vec![SimilarityMatch { index: 1, score: 1.0 }, SimilarityMatch { index: 2, score: 0.0 }],
        vec![SimilarityMatch { index: 0, score: 1.0 }, SimilarityMatch { index: 2, score: 0.0 }],
        vec![SimilarityMatch { index: 0, score: 0.0 }, SimilarityMatch { index: 1, score: 0.0 }],
        vec![SimilarityMatch { index: 2, score: 0.0 }],
        vec![],
    ];
    assert_bits(&collect(&path, 5, 2, 7, 2, Some(0.0)), &expected);
    assert!(collect(&path, 5, 10, 7, 2, Some(2.0)).iter().all(Vec::is_empty));
}

#[test]
fn empty_singleton_zero_width_zero_k_and_legacy_snapshots_keep_row_batches() {
    let directory = TestDir::new();
    let path = directory.path();
    for measure in SimilarityMeasure::ALL {
        for shape in [(0, 0), (0, 7), (1, 7), (5, 0), (5, 1), (5, 7)] {
            let rows = fixture(shape.0, shape.1);
            SimilarityIndex::new(rows.clone(), measure).save(&path).unwrap();
            for k in [0, usize::MAX] {
                let expected = pairwise_top_k(&rows, k, measure, Some(13), None).unwrap();
                assert_bits(&collect(&path, shape.0, k, 13, 2, None), &expected);
                if measure == SimilarityMeasure::HoeffdingD {
                    fs::write(&path, legacy_hoeffding(&rows)).unwrap();
                    assert_bits(&collect(&path, shape.0, k, 13, 2, None), &expected);
                }
            }
        }
    }
}

#[test]
fn corruption_withholds_scored_batches_and_final_empty_batches_then_fuses() {
    let directory = TestDir::new();
    let path = directory.path();
    let original = bytes(&SimilarityIndex::new(fixture(5, 6), SimilarityMeasure::HoeffdingD));
    let mut bad_checksum = original.clone();
    *bad_checksum.last_mut().unwrap() ^= 1;
    let mut trailing = original.clone();
    trailing.push(1);
    let mut bad_rank = original.clone();
    let last_record = 40 + 4 * (1 + 6 * 8);
    bad_rank[last_record + 1..last_record + 9].copy_from_slice(&0.0_f64.to_le_bytes());
    checksum(&mut bad_rank);
    for (corrupt, kind) in [
        (bad_checksum, io::ErrorKind::InvalidData),
        (trailing, io::ErrorKind::InvalidData),
        (bad_rank, io::ErrorKind::InvalidData),
        (original[..original.len() - 3].to_vec(), io::ErrorKind::UnexpectedEof),
    ] {
        fs::write(&path, corrupt).unwrap();
        for k in [0, 3] {
            let mut graph = PairwiseFileTopK::open(&path, k, Some(3), 2, None).unwrap();
            if k == 0 {
                for offset in [0, 2] {
                    assert_eq!(graph.next().unwrap().unwrap(), (offset, vec![vec![], vec![]]));
                    assert!(!graph.is_validated());
                }
            }
            assert_eq!(graph.next().unwrap().unwrap_err().kind(), kind);
            assert!(graph.is_closed() && !graph.is_validated());
            assert!(graph.next().is_none());
            assert!(graph.next().is_none());
            assert_eq!(graph.finish().unwrap_err().kind(), io::ErrorKind::InvalidInput);
            let mut before_first = PairwiseFileTopK::open(&path, k, Some(3), 2, None).unwrap();
            assert_eq!(before_first.finish().unwrap_err().kind(), kind);
            assert!(before_first.is_closed() && !before_first.is_validated());
        }
        let mut whole = PairwiseFileTopK::open(&path, 3, Some(3), 10, None).unwrap();
        assert_eq!(whole.next().unwrap().unwrap_err().kind(), kind);
    }
    let mut empty = bytes(&SimilarityIndex::new(Array2::zeros((0, 6)), SimilarityMeasure::CosineSimilarity));
    *empty.last_mut().unwrap() ^= 1;
    fs::write(&path, empty).unwrap();
    let mut graph = PairwiseFileTopK::open(&path, 0, None, 2, None).unwrap();
    assert_eq!(graph.next().unwrap().unwrap_err().kind(), io::ErrorKind::InvalidData);
    assert!(graph.is_closed() && !graph.is_validated());
}

#[test]
fn pinned_source_finish_and_close_preserve_validation_and_owned_results() {
    let directory = TestDir::new();
    let path = directory.path();
    let rows = fixture(7, 31);
    let index = SimilarityIndex::new(rows.clone(), SimilarityMeasure::KendallTau);
    index.save(&path).unwrap();
    let expected = index.pairwise_top_k(3, Some(42), None).unwrap();
    let mut graph = PairwiseFileTopK::open(&path, 3, Some(42), 2, None).unwrap();
    let (offset, mut result) = graph.next().unwrap().unwrap();
    assert_eq!(offset, 0);
    // Atomic replacement changes the pathname but not any later source pass.
    SimilarityIndex::new(fixture(3, 5), SimilarityMeasure::CosineSimilarity).save(&path).unwrap();
    while let Some(batch) = graph.next() {
        let (offset, neighbors) = batch.unwrap();
        assert_eq!(offset, result.len());
        result.extend(neighbors);
    }
    assert!(graph.is_validated());
    drop(graph);
    assert_bits(&result, &expected);
    index.save(&path).unwrap();
    let mut early = PairwiseFileTopK::open(&path, 3, Some(42), 2, None).unwrap();
    let retained = early.next().unwrap().unwrap().1;
    early.finish().unwrap();
    early.finish().unwrap();
    assert!(early.is_closed() && early.is_validated());
    assert!(early.next().is_none());
    assert_bits(&retained, &expected[..2]);
    let mut closed = PairwiseFileTopK::open(&path, 3, Some(42), 2, None).unwrap();
    closed.next().unwrap().unwrap();
    closed.close();
    closed.close();
    assert!(closed.is_closed() && !closed.is_validated());
    assert!(closed.next().is_none());
    assert_eq!(closed.finish().unwrap_err().kind(), io::ErrorKind::InvalidInput);
    let mut untouched = PairwiseFileTopK::open(&path, 3, Some(42), 2, None).unwrap();
    untouched.finish().unwrap();
    assert!(untouched.is_validated() && untouched.next().is_none());
}

#[test]
fn in_place_changes_between_passes_or_before_early_finish_are_detected() {
    let directory = TestDir::new();
    let path = directory.path();
    let rows = fixture(9, 1024);
    let original = bytes(&SimilarityIndex::new(rows.clone(), SimilarityMeasure::KendallTau));
    let mut changed_rows = rows;
    changed_rows[(8, 1023)] += 0.5;
    let changed = bytes(&SimilarityIndex::new(changed_rows, SimilarityMeasure::KendallTau));
    for finish in [false, true] {
        fs::write(&path, &original).unwrap();
        let mut graph = PairwiseFileTopK::open(&path, 2, Some(42), 2, None).unwrap();
        graph.next().unwrap().unwrap();
        fs::write(&path, &changed).unwrap();
        let error = if finish { graph.finish().unwrap_err() }
            else { graph.next().unwrap().unwrap_err() };
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(graph.is_closed() && !graph.is_validated());
        assert!(graph.next().is_none());
    }
}

#[test]
fn options_precede_io_and_untrusted_headers_never_size_graph_allocations() {
    let directory = TestDir::new();
    let path = directory.path();
    for block_rows in [0, usize::MAX] {
        assert_eq!(PairwiseFileTopK::open(&path, usize::MAX, None, block_rows, None)
            .err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
    for minimum in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(PairwiseFileTopK::open(&path, 0, None, 2, Some(minimum))
            .err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
    assert_eq!(PairwiseFileTopK::open(&path, 0, None, 2, None)
        .err().unwrap().kind(), io::ErrorKind::NotFound);
    for measure in [SimilarityMeasure::KendallTau, SimilarityMeasure::HoeffdingD] {
        let mut huge = bytes(&SimilarityIndex::new(Array2::zeros((0, 0)), measure));
        huge[16..24].copy_from_slice(&(isize::MAX as u64).to_le_bytes());
        checksum(&mut huge);
        fs::write(&path, huge).unwrap();
        let mut graph = PairwiseFileTopK::open(&path, usize::MAX, Some(3), 2, None).unwrap();
        assert_eq!(graph.total_rows(), isize::MAX as usize);
        assert_eq!(graph.k(), usize::MAX);
        assert_eq!(graph.measure(), measure);
        assert_eq!(graph.dimensions(), 0);
        assert_eq!(graph.size_hint(), (0, None));
        assert_eq!(graph.next().unwrap().unwrap(), (0, vec![vec![], vec![]]));
        graph.finish().unwrap();
        assert!(graph.is_closed() && graph.is_validated());
        assert!(graph.next().is_none());
    }
    let mut missing = bytes(&SimilarityIndex::new(Array2::zeros((0, 1)), SimilarityMeasure::KendallTau));
    missing.truncate(40);
    let rows = (isize::MAX as u64 / 16).min(100_000_000_000);
    missing[16..24].copy_from_slice(&rows.to_le_bytes());
    missing[32..40].copy_from_slice(&(rows * 8).to_le_bytes());
    fs::write(&path, missing).unwrap();
    let mut graph = PairwiseFileTopK::open(&path, usize::MAX, None, 4096, None).unwrap();
    assert_eq!(graph.size_hint(), (0, None));
    assert_eq!(graph.next().unwrap().unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
    assert!(graph.is_closed() && !graph.is_validated());
}
