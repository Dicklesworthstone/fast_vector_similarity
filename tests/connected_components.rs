use fast_vector_similarity::{connected_components_file, dbscan_file, SimilarityIndex, SimilarityMeasure};
use ndarray::{array, Array2};
use rayon::ThreadPoolBuilder;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fvs-connected-components-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> PathBuf { self.0.join("corpus.fvs") }
}

impl Drop for Directory {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn fixture(rows: usize, width: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, width), |(row, column)| {
        ((column * column + (row + 7) * column + 13 * row) % 43) as f64 - 21.0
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

// Independent graph traversal oracle; no union-find or file edge adapter.
fn oracle(scores: &Array2<f64>, minimum: f64) -> Vec<usize> {
    let mut labels = vec![usize::MAX; scores.nrows()];
    for start in 0..scores.nrows() {
        if labels[start] != usize::MAX { continue; }
        labels[start] = start;
        let mut pending = vec![start];
        while let Some(row) = pending.pop() {
            for column in 0..scores.nrows() {
                let score = scores[(row, column)];
                if row != column && labels[column] == usize::MAX
                    && score.is_finite() && score >= minimum
                {
                    labels[column] = start;
                    pending.push(column);
                }
            }
        }
    }
    labels
}

fn next_greater(value: f64) -> f64 {
    assert!(value.is_finite());
    if value == 0.0 { f64::from_bits(1) }
    else if value > 0.0 { f64::from_bits(value.to_bits() + 1) }
    else { f64::from_bits(value.to_bits() - 1) }
}

#[test]
fn all_measures_match_dense_graph_traversal_across_thresholds_and_block_sizes() {
    let directory = Directory::new();
    let path = directory.path();
    let mut rows = fixture(9, 29);
    rows.row_mut(2).fill(0.0);
    rows[(6, 7)] = f64::NAN;
    rows[(7, 9)] = f64::INFINITY;
    let duplicate = rows.row(0).to_owned();
    rows.row_mut(8).assign(&duplicate);
    for measure in SimilarityMeasure::ALL {
        let index = SimilarityIndex::new(rows.clone(), measure);
        index.save(&path).unwrap();
        let original = fs::read(&path).unwrap();
        let scores = index.pairwise_similarity(Some(71));
        let boundary = scores[(0, 1)];
        assert!(boundary.is_finite());
        for minimum in [f64::MIN, boundary, 0.7, f64::MAX] {
            let expected = oracle(&scores, minimum);
            for block in [1, 3, 20] {
                let actual = connected_components_file(&path, minimum, Some(71), block).unwrap();
                assert_eq!(actual, expected, "{measure:?}, threshold={minimum}, block={block}");
                assert!(actual.iter().enumerate().all(|(row, &label)| label <= row && actual[label] == label));
            }
        }
        assert_eq!(fs::read(&path).unwrap(), original);
    }
}

#[test]
fn transitive_paths_have_canonical_minimum_labels_and_undefined_rows_stay_isolated() {
    let directory = Directory::new();
    let path = directory.path();
    let rows = array![
        [1.0, 0.0], [0.8, 0.6], [0.0, 1.0], [-1.0, 0.0],
        [f64::NAN, 1.0], [0.0, 0.0], [-0.8, -0.6], [-1.0, 0.0],
    ];
    let index = SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity);
    let scores = index.pairwise_similarity(None);
    assert!(scores[(0, 1)] >= 0.59 && scores[(1, 2)] >= 0.59 && scores[(0, 2)] < 0.59);
    index.save(&path).unwrap();
    for block in [1, 2, 3, 20] {
        assert_eq!(connected_components_file(&path, 0.59, None, block).unwrap(), [0, 0, 0, 3, 4, 5, 3, 3]);
        assert_eq!(dbscan_file(&path, 0.59, 1, None, block).unwrap(), [0, 0, 0, 1, 2, 3, 1, 1]);
    }
}

#[test]
fn exact_thresholds_are_inclusive_and_orthogonal_bridges_merge_components() {
    let directory = Directory::new();
    let path = directory.path();
    SimilarityIndex::new(
        array![[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]],
        SimilarityMeasure::CosineSimilarity,
    ).save(&path).unwrap();
    for block in [1, 3, 20] {
        assert_eq!(connected_components_file(&path, 1.0, None, block).unwrap(), [0, 0, 2, 2, 4]);
        assert_eq!(connected_components_file(&path, next_greater(1.0), None, block).unwrap(), [0, 1, 2, 3, 4]);
        assert_eq!(connected_components_file(&path, 0.0, None, block).unwrap(), [0; 5]);
    }
}

#[test]
fn sampled_statistics_preserve_global_pair_seeds_and_threshold_boundaries() {
    let directory = Directory::new();
    let path = directory.path();
    let pools: Vec<_> = [1, 3].into_iter().map(|workers| {
        ThreadPoolBuilder::new().num_threads(workers).build().unwrap()
    }).collect();
    for measure in [SimilarityMeasure::ApproximateDistanceCorrelation, SimilarityMeasure::JensenShannonDependencyMeasure] {
        let index = SimilarityIndex::new(fixture(5, 1019), measure);
        index.save(&path).unwrap();
        for seed in [0, u64::MAX] {
            let scores = index.pairwise_similarity(Some(seed));
            let mut maximum = f64::NEG_INFINITY;
            for row in 0..5 {
                for column in row + 1..5 {
                    maximum = maximum.max(scores[(row, column)]);
                }
            }
            assert!(maximum.is_finite());
            for minimum in [maximum, next_greater(maximum)] {
                let expected = oracle(&scores, minimum);
                if minimum > maximum { assert_eq!(expected, [0, 1, 2, 3, 4]); }
                else { assert!(expected.iter().enumerate().any(|(row, &label)| row != label)); }
                for pool in &pools {
                    pool.install(|| {
                        for block in [1, 3, 8] {
                            assert_eq!(connected_components_file(&path, minimum, Some(seed), block).unwrap(), expected);
                        }
                    });
                }
            }
        }
    }
}

#[test]
fn dense_graphs_connect_all_rows_but_never_assume_unseen_rows_are_connected() {
    let directory = Directory::new();
    let path = directory.path();
    let mut rows = Array2::from_elem((160, 2), 1.0);
    SimilarityIndex::new(rows.clone(), SimilarityMeasure::CosineSimilarity).save(&path).unwrap();
    for block in [8, 128, 200] {
        assert_eq!(connected_components_file(&path, 0.5, Some(17), block).unwrap(), vec![0; 160]);
    }
    // The first diagonal tile emits more than one internal edge chunk before
    // any edge reaches the last block. Unseen vertices cannot be discarded.
    rows.row_mut(159).fill(f64::NAN);
    SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity).save(&path).unwrap();
    let mut expected = vec![0; 160];
    expected[159] = 159;
    for block in [8, 128, 200] {
        assert_eq!(connected_components_file(&path, 0.5, Some(17), block).unwrap(), expected);
    }
}

#[test]
fn empty_singleton_zero_width_and_all_undefined_corpora_return_original_row_labels() {
    let directory = Directory::new();
    let path = directory.path();
    for measure in SimilarityMeasure::ALL {
        for shape in [(0, 0), (0, 17), (1, 17), (7, 0), (5, 17)] {
            let rows = Array2::from_elem(shape, f64::NAN);
            let saved = bytes(&SimilarityIndex::new(rows, measure));
            fs::write(&path, &saved).unwrap();
            assert_eq!(connected_components_file(&path, -1.0, None, 2).unwrap(), (0..shape.0).collect::<Vec<_>>());
            let mut corrupt = saved;
            *corrupt.last_mut().unwrap() ^= 1;
            fs::write(&path, corrupt).unwrap();
            assert_eq!(connected_components_file(&path, -1.0, None, 2).unwrap_err().kind(), io::ErrorKind::InvalidData);
        }
    }
}

#[test]
fn corruption_after_provisional_edges_and_nonmatching_tails_never_publishes_labels() {
    let directory = Directory::new();
    let path = directory.path();
    let saved = bytes(&SimilarityIndex::new(Array2::from_elem((160, 2), 1.0), SimilarityMeasure::CosineSimilarity));
    for corruption in 0..3 {
        let mut bad = saved.clone();
        let kind = match corruption {
            0 => { *bad.last_mut().unwrap() ^= 1; io::ErrorKind::InvalidData }
            1 => { bad.truncate(bad.len() - 3); io::ErrorKind::UnexpectedEof }
            _ => { bad.push(1); io::ErrorKind::InvalidData }
        };
        fs::write(&path, bad).unwrap();
        for minimum in [0.5, 2.0] {
            for block in [16, 128] {
                assert_eq!(connected_components_file(&path, minimum, None, block).unwrap_err().kind(), kind);
            }
        }
    }
}

#[test]
fn legacy_hoeffding_snapshots_match_prepared_rank_components() {
    let directory = Directory::new();
    let path = directory.path();
    let mut rows = fixture(7, 17);
    rows.row_mut(1).fill(0.0);
    rows[(4, 7)] = f64::NAN;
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
    let scores = SimilarityIndex::new(rows, SimilarityMeasure::HoeffdingD).pairwise_similarity(Some(7));
    for minimum in [-1.0, 0.0, 0.7] {
        let expected = oracle(&scores, minimum);
        for block in [1, 3, 20] {
            assert_eq!(connected_components_file(&path, minimum, Some(7), block).unwrap(), expected);
        }
    }
}

#[test]
fn untrusted_headers_do_not_allocate_labels_and_valid_huge_outputs_fail_fallibly() {
    let directory = Directory::new();
    let path = directory.path();
    for measure in [SimilarityMeasure::KendallTau, SimilarityMeasure::HoeffdingD] {
        let mut huge = bytes(&SimilarityIndex::new(Array2::zeros((0, 0)), measure));
        huge[16..24].copy_from_slice(&(isize::MAX as u64).to_le_bytes());
        checksum(&mut huge);
        fs::write(&path, &huge).unwrap();
        assert_eq!(connected_components_file(&path, 0.0, None, 1).unwrap_err().kind(), io::ErrorKind::OutOfMemory);
        *huge.last_mut().unwrap() ^= 1;
        fs::write(&path, huge).unwrap();
        // Corruption must win over the impossible eventual label allocation.
        assert_eq!(connected_components_file(&path, 0.0, None, 1).unwrap_err().kind(), io::ErrorKind::InvalidData);
    }
    let mut truncated = bytes(&SimilarityIndex::new(Array2::zeros((0, 0)), SimilarityMeasure::KendallTau));
    let rows = isize::MAX as u64 / 16;
    truncated[16..24].copy_from_slice(&rows.to_le_bytes());
    truncated[24..32].copy_from_slice(&1u64.to_le_bytes());
    truncated[32..40].copy_from_slice(&(rows * 8).to_le_bytes());
    checksum(&mut truncated);
    fs::write(&path, truncated).unwrap();
    assert_eq!(connected_components_file(&path, 0.0, None, 2).unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
}

#[test]
fn invalid_thresholds_and_block_sizes_are_rejected_before_opening_the_path() {
    let directory = Directory::new();
    let missing = directory.0.join("missing.fvs");
    for minimum in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        assert_eq!(connected_components_file(&missing, minimum, None, 2).unwrap_err().kind(), io::ErrorKind::InvalidInput);
    }
    for block in [0, usize::MAX] {
        assert_eq!(connected_components_file(&missing, 0.0, None, block).unwrap_err().kind(), io::ErrorKind::InvalidInput);
    }
    assert_eq!(connected_components_file(&missing, 0.0, None, 2).unwrap_err().kind(), io::ErrorKind::NotFound);
}
