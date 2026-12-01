use fast_vector_similarity::{
    pairwise_similarity, pairwise_top_k_file, SimilarityIndex, SimilarityMatch, SimilarityMeasure,
};
use ndarray::{array, s, Array2};
use rayon::ThreadPoolBuilder;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fvs-pairwise-file-top-k-{}-{}",
            std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf { self.0.join(name) }
}

impl Drop for TestDir {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

// Rank a complete score matrix independently of the bounded graph reducer.
fn ranked_rows(matrix: &Array2<f64>, k: usize, min_score: Option<f64>) -> Vec<Vec<SimilarityMatch>> {
    matrix.outer_iter().enumerate().map(|(row_index, row)| {
        let mut matches: Vec<_> = row.iter().enumerate()
            .filter(|&(index, &score)| {
                index != row_index && score.is_finite()
                    && min_score.map_or(true, |minimum| score >= minimum)
            })
            .map(|(index, &score)| SimilarityMatch { index, score })
            .collect();
        matches.sort_unstable_by(|a, b| {
            b.score.partial_cmp(&a.score).unwrap().then(a.index.cmp(&b.index))
        });
        matches.truncate(k);
        matches
    }).collect()
}

fn assert_graph(actual: &[Vec<SimilarityMatch>], expected: &[Vec<SimilarityMatch>]) {
    assert_eq!(actual.len(), expected.len());
    for (row, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.len(), expected.len(), "neighbor count for row {row}");
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.index, expected.index, "neighbor ID for row {row}");
            assert_eq!(actual.score.to_bits(), expected.score.to_bits(), "score for row {row}");
        }
    }
}

fn snapshot(rows: Array2<f64>, measure: SimilarityMeasure) -> Vec<u8> {
    let mut bytes = Vec::new();
    SimilarityIndex::new(rows, measure).write_to(&mut bytes).unwrap();
    bytes
}

fn checksum(bytes: &mut [u8]) {
    let end = bytes.len() - 8;
    let hash = bytes[..end].iter().fold(0xcbf29ce484222325u64, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    });
    bytes[end..].copy_from_slice(&hash.to_le_bytes());
}

fn legacy_hoeffding(rows: &Array2<f64>) -> Vec<u8> {
    let mut bytes = b"FVSIDX\0\0".to_vec();
    bytes.extend(1u32.to_le_bytes());
    bytes.extend([5, 0, 0, 0]);
    bytes.extend((rows.nrows() as u64).to_le_bytes());
    bytes.extend((rows.ncols() as u64).to_le_bytes());
    bytes.extend((rows.len() as u64 * 8).to_le_bytes());
    for &value in rows { bytes.extend(value.to_le_bytes()); }
    bytes.extend([0; 8]);
    checksum(&mut bytes);
    bytes
}

#[test]
fn every_measure_matches_dense_rankings_with_invalid_rows_and_irregular_blocks() {
    let directory = TestDir::new();
    let path = directory.path("corpus.fvs");
    let rows = Array2::from_shape_fn((9, 31), |(r, c)| match r {
        1 => 3.0,
        2 => if c % 2 == 0 { -0.0 } else { 0.0 },
        3 => [f64::MAX, -f64::MAX, f64::from_bits(1), -f64::from_bits(1), 0.0][c % 5],
        5 if c == 30 => f64::NAN,
        6 if c == 30 => f64::INFINITY,
        _ => ((c * c + (r % 4 + 3) * c + r % 4 * 7) % 23) as f64 - 11.0,
    }).slice_move(s![..;-1, ..;-1]);
    for measure in SimilarityMeasure::ALL {
        let original = snapshot(rows.clone(), measure);
        fs::write(&path, &original).unwrap();
        let matrix = pairwise_similarity(&rows, measure, Some(991));
        for (k, min_score) in [(0, None), (1, None), (3, Some(0.0)), (usize::MAX, None)] {
            let expected = ranked_rows(&matrix, k, min_score);
            for block_rows in [1, 3, 64] {
                let actual = pairwise_top_k_file(&path, k, Some(991), block_rows, min_score).unwrap();
                assert_graph(&actual, &expected);
            }
        }
        assert_eq!(fs::read(&path).unwrap(), original);
    }
}

#[test]
fn sampled_scores_keep_global_pair_seeds_across_blocks_and_worker_counts() {
    let directory = TestDir::new();
    let path = directory.path("sampled.fvs");
    let rows = Array2::from_shape_fn((5, 1031), |(r, c)| {
        ((c * c + (r + 7) * c + 13 * r) % 43) as f64 - 21.0
    });
    let pools: Vec<_> = [1, 3].into_iter().map(|workers| {
        ThreadPoolBuilder::new().num_threads(workers).build().unwrap()
    }).collect();
    for measure in [SimilarityMeasure::ApproximateDistanceCorrelation, SimilarityMeasure::JensenShannonDependencyMeasure] {
        SimilarityIndex::new(rows.clone(), measure).save(&path).unwrap();
        for seed in [0, u64::MAX] {
            let expected = ranked_rows(&pairwise_similarity(&rows, measure, Some(seed)), 3, None);
            for pool in &pools {
                for block_rows in [1, 2, 64] {
                    let actual = pool.install(|| {
                        pairwise_top_k_file(&path, 3, Some(seed), block_rows, None).unwrap()
                    });
                    assert_graph(&actual, &expected);
                }
            }
        }
    }
}

#[test]
fn ties_thresholds_and_self_exclusion_are_global_not_block_local() {
    let directory = TestDir::new();
    let path = directory.path("ties.fvs");
    let rows = array![
        [1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [-1.0, 0.0],
        [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0],
    ];
    let measure = SimilarityMeasure::CosineSimilarity;
    SimilarityIndex::new(rows.clone(), measure).save(&path).unwrap();
    let matrix = pairwise_similarity(&rows, measure, None);
    for block_rows in [1, 3, 5, 64] {
        for (k, threshold) in [(1, 1.0), (3, 0.0), (usize::MAX, -1.0), (2, 2.0)] {
            let actual = pairwise_top_k_file(&path, k, None, block_rows, Some(threshold)).unwrap();
            assert_graph(&actual, &ranked_rows(&matrix, k, Some(threshold)));
            assert!(actual[4].is_empty());
            for (i, neighbors) in actual.iter().enumerate() {
                assert!(neighbors.iter().all(|entry| entry.index != i && entry.index != 4));
            }
        }
    }
    let tied = pairwise_top_k_file(&path, 1, None, 3, Some(1.0)).unwrap();
    assert_eq!(tied[0], [SimilarityMatch { index: 2, score: 1.0 }]);
    assert_eq!(tied[2], [SimilarityMatch { index: 0, score: 1.0 }]);
    assert_eq!(tied[5], [SimilarityMatch { index: 0, score: 1.0 }]);
}

#[test]
fn legacy_hoeffding_empty_and_singleton_shapes_retain_one_result_per_row() {
    let directory = TestDir::new();
    let path = directory.path("legacy.fvs");
    for shape in [(0, 0), (0, 6), (1, 6), (5, 0), (5, 4), (7, 31)] {
        let rows = Array2::from_shape_fn(shape, |(r, c)| {
            ((c * c + (r + 3) * c + r * 11) % 29) as f64 - 14.0
        });
        fs::write(&path, legacy_hoeffding(&rows)).unwrap();
        let expected = ranked_rows(&pairwise_similarity(&rows, SimilarityMeasure::HoeffdingD, Some(17)), 3, None);
        assert_graph(&pairwise_top_k_file(&path, 3, Some(17), 2, None).unwrap(), &expected);
        assert_eq!(pairwise_top_k_file(&path, 0, Some(17), 2, None).unwrap(), vec![vec![]; shape.0]);
    }
}

#[test]
fn checksum_truncation_and_trailing_bytes_fail_even_when_no_scores_are_needed() {
    let directory = TestDir::new();
    let path = directory.path("corrupt.fvs");
    for shape in [(0, 6), (1, 6), (5, 0), (5, 6)] {
        let original = snapshot(Array2::from_shape_fn(shape, |(r, c)| (r * c + c * c) as f64), SimilarityMeasure::KendallTau);
        let mut bad_checksum = original.clone();
        *bad_checksum.last_mut().unwrap() ^= 1;
        let mut trailing = original.clone();
        trailing.push(0);
        for (bad, kind) in [
            (bad_checksum, io::ErrorKind::InvalidData),
            (trailing, io::ErrorKind::InvalidData),
            (original[..original.len() - 3].to_vec(), io::ErrorKind::UnexpectedEof),
        ] {
            fs::write(&path, bad).unwrap();
            for k in [0, 3] {
                assert_eq!(pairwise_top_k_file(&path, k, Some(42), 2, None).unwrap_err().kind(), kind);
            }
        }
        fs::write(&path, original).unwrap();
        assert_eq!(pairwise_top_k_file(&path, 0, None, 2, None).unwrap(), vec![vec![]; shape.0]);
    }

    // A valid checksum does not excuse malformed prepared payloads. Place a
    // bad rank in the final row so earlier tiles may already have been reduced.
    let mut bad_rank = snapshot(Array2::from_shape_fn((5, 6), |(r, c)| (r * c + c * c) as f64), SimilarityMeasure::HoeffdingD);
    let rank = 40 + 4 * (1 + 6 * 8) + 1;
    bad_rank[rank..rank + 8].copy_from_slice(&0.0_f64.to_le_bytes());
    checksum(&mut bad_rank);
    fs::write(&path, bad_rank).unwrap();
    for k in [0, 3] {
        assert_eq!(pairwise_top_k_file(&path, k, None, 2, None).unwrap_err().kind(), io::ErrorKind::InvalidData);
    }
}

#[test]
fn invalid_options_are_rejected_before_opening_the_source() {
    let directory = TestDir::new();
    let missing = directory.path("does-not-exist.fvs");
    for threshold in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        assert_eq!(pairwise_top_k_file(&missing, 0, None, 1, Some(threshold)).unwrap_err().kind(), io::ErrorKind::InvalidInput);
    }
    let square_too_large = 1usize << ((usize::BITS - 4) / 2);
    for block_rows in [0, square_too_large, usize::MAX] {
        assert_eq!(pairwise_top_k_file(&missing, 0, None, block_rows, None).unwrap_err().kind(), io::ErrorKind::InvalidInput);
    }
    assert_eq!(pairwise_top_k_file(&missing, 0, None, 1, None).unwrap_err().kind(), io::ErrorKind::NotFound);
}

#[test]
fn forged_headers_do_not_drive_graph_allocations_before_input_validation() {
    let directory = TestDir::new();
    let path = directory.path("forged.fvs");
    let mut missing_payload = snapshot(Array2::zeros((0, 1)), SimilarityMeasure::KendallTau);
    missing_payload.truncate(40);
    let rows = (isize::MAX as u64 / 16).min(100_000_000_000);
    missing_payload[16..24].copy_from_slice(&rows.to_le_bytes());
    missing_payload[32..40].copy_from_slice(&(rows * 8).to_le_bytes());
    fs::write(&path, missing_payload).unwrap();
    for k in [0, 3, usize::MAX] {
        assert_eq!(pairwise_top_k_file(&path, k, Some(7), 16, None).unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
    }

    // A payload-free shape can legitimately describe huge row counts. There
    // still must be one output Vec per row: fail fallibly rather than panic,
    // and validate the checksum before attempting even that output allocation.
    for measure in [SimilarityMeasure::KendallTau, SimilarityMeasure::HoeffdingD] {
        let mut huge = snapshot(Array2::zeros((0, 0)), measure);
        huge[16..24].copy_from_slice(&(isize::MAX as u64).to_le_bytes());
        checksum(&mut huge);
        fs::write(&path, &huge).unwrap();
        for k in [0, 3] {
            assert_eq!(pairwise_top_k_file(&path, k, None, 2, None).unwrap_err().kind(), io::ErrorKind::OutOfMemory);
        }
        *huge.last_mut().unwrap() ^= 1;
        fs::write(&path, huge).unwrap();
        for k in [0, 3] {
            assert_eq!(pairwise_top_k_file(&path, k, None, 2, None).unwrap_err().kind(), io::ErrorKind::InvalidData);
        }
    }
}
