use fast_vector_similarity::{dbscan_file, dbscan_file_many, SimilarityIndex, SimilarityMeasure};
use ndarray::{array, Array2};
use std::{fs, io, path::PathBuf, sync::atomic::{AtomicU64, Ordering}};

struct TempFile(PathBuf);

impl TempFile {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(std::env::temp_dir().join(format!("fvs-dbscan-{}-{}.fvs",
            std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed))))
    }
    fn save(&self, rows: Array2<f64>, measure: SimilarityMeasure) -> SimilarityIndex {
        let index = SimilarityIndex::new(rows, measure);
        index.save(&self.0).unwrap();
        index
    }
}
impl Drop for TempFile {
    fn drop(&mut self) { let _ = fs::remove_file(&self.0); }
}

// Dense independent reference: expand clusters in ascending core-row order,
// claim each border on first visit, and never expand through borders.
fn dense_dbscan(scores: &Array2<f64>, minimum: f64, samples: usize) -> Vec<isize> {
    let neighbors: Vec<Vec<usize>> = (0..scores.nrows()).map(|i| {
        (0..scores.nrows()).filter(|&j| i == j || {
            let score = scores[(i, j)];
            score.is_finite() && score >= minimum
        }).collect()
    }).collect();
    let mut labels = vec![-1; neighbors.len()];
    let mut next = 0;
    for i in 0..neighbors.len() {
        if neighbors[i].len() < samples || labels[i] >= 0 { continue; }
        let mut pending = vec![i];
        labels[i] = next;
        while let Some(core) = pending.pop() {
            for &neighbor in &neighbors[core] {
                if labels[neighbor] < 0 {
                    labels[neighbor] = next;
                    if neighbors[neighbor].len() >= samples { pending.push(neighbor); }
                }
            }
        }
        next += 1;
    }
    labels
}

#[test]
fn ambiguous_borders_choose_the_component_with_the_smallest_core_id() {
    // Core cliques interleave; border 8 touches core 1 in the second clique
    // and core 6 in the first. It must pick the first clique, without merging.
    let mut edges = vec![(1, 8), (6, 8)];
    for clique in [[0, 4, 5, 6], [1, 2, 3, 7]] {
        for (i, &a) in clique.iter().enumerate() {
            for &b in &clique[i + 1..] { edges.push((a, b)); }
        }
    }
    let mut rows = Array2::zeros((10, 10 + edges.len()));
    for row in 0..10 { rows[(row, row)] = 1.0; }
    for (j, &(a, b)) in edges.iter().enumerate() {
        rows[(a, 10 + j)] = 1.0;
        rows[(b, 10 + j)] = 1.0;
    }
    let file = TempFile::new();
    file.save(rows, SimilarityMeasure::CosineSimilarity);
    for block in [1, 2, 3, 12] {
        assert_eq!(dbscan_file(&file.0, 0.1, 4, Some(0), block).unwrap(),
            [0, 1, 1, 1, 0, 0, 0, 1, 0, -1]);
        assert_eq!(dbscan_file_many(&file.0, &[0.1, 2.0, 0.1], 4, Some(0), block).unwrap(),
            [vec![0, 1, 1, 1, 0, 0, 0, 1, 0, -1], vec![-1; 10], vec![0, 1, 1, 1, 0, 0, 0, 1, 0, -1]]);
        assert_eq!(dbscan_file(&file.0, 0.1, 1, None, block).unwrap(),
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
    }
}

#[test]
fn all_metrics_match_dense_dbscan_across_block_sizes() {
    let file = TempFile::new();
    for measure in SimilarityMeasure::ALL {
        let mut rows = Array2::from_shape_fn((7, 23), |(r,c)| {
            ((c*c + (r+2)*c + r*7) % 31) as f64 - 15.0
        });
        rows.row_mut(1).fill(0.);
        let original = rows.row(0).to_owned();
        rows.row_mut(6).assign(&original);
        let dense = file.save(rows, measure).pairwise_similarity(Some(71));
        for (threshold, samples) in [(0.0, 3), (0.3, 2), (-0.25, 1)] {
            let expected = dense_dbscan(&dense, threshold, samples);
            for block in [2, 9] {
                assert_eq!(dbscan_file(&file.0, threshold, samples, Some(71), block).unwrap(),
                    expected, "{measure:?} {threshold} {samples} {block}");
            }
        }
    }
}

#[test]
fn sampled_metrics_replay_global_pair_seeds_across_scans() {
    let file = TempFile::new();
    // Above the distance sample cap; thresholds exactly on observed pairs.
    for measure in [SimilarityMeasure::ApproximateDistanceCorrelation,
        SimilarityMeasure::JensenShannonDependencyMeasure] {
        let rows = Array2::from_shape_fn((5, 1013), |(r,c)| ((c*c + (r+4)*c + 17*r) % (101+2*r)) as f64);
        let dense = file.save(rows, measure).pairwise_similarity(Some(u64::MAX));
        let cutoffs = [dense[(0, 3)], dense[(1, 4)]];
        let expected: Vec<_> = cutoffs.iter().map(|&t| dense_dbscan(&dense, t, 3)).collect();
        assert_eq!(dbscan_file_many(&file.0, &cutoffs, 3, Some(u64::MAX), 3).unwrap(), expected);
        for threshold in cutoffs {
            assert!(threshold.is_finite());
            let expected = dense_dbscan(&dense, threshold, 3);
            for block in [1, 3] {
                assert_eq!(dbscan_file(&file.0, threshold, 3, Some(u64::MAX), block).unwrap(), expected);
            }
        }
    }
}

#[test]
fn inclusive_threshold_self_count_empty_shapes_and_corruption() {
    let file = TempFile::new();
    file.save(array![[1.0], [1.0], [-1.0], [0.0]], SimilarityMeasure::CosineSimilarity);
    assert_eq!(dbscan_file(&file.0, 1., 2, None, 3).unwrap(), [0, 0, -1, -1]);
    assert_eq!(dbscan_file(&file.0, 1., 1, None, 3).unwrap(), [0, 0, 1, 2]);
    assert_eq!(dbscan_file(&file.0, 1., 5, None, 3).unwrap(), [-1; 4]);
    for (rows, dims) in [(0, 3), (1, 3), (5, 0)] {
        file.save(Array2::zeros((rows, dims)), SimilarityMeasure::KendallTau);
        assert_eq!(dbscan_file(&file.0, -1., 1, None, 3).unwrap(), (0..rows as isize).collect::<Vec<_>>());
        assert_eq!(dbscan_file(&file.0, -1., 2, None, 3).unwrap(), vec![-1; rows]);
        let mut corrupt = fs::read(&file.0).unwrap();
        *corrupt.last_mut().unwrap() ^= 1;
        fs::write(&file.0, corrupt).unwrap();
        assert_eq!(dbscan_file(&file.0, -1., rows + 2, None, 3).unwrap_err().kind(), io::ErrorKind::InvalidData);
    }
    fs::remove_file(&file.0).unwrap();
    for (minimum, n, block) in [(f64::NAN, 2, 2), (f64::INFINITY, 2, 2), (0.0, 0, 3), (0.0, 1, 0),
        (0.0, 1, usize::MAX)] {
        assert_eq!(dbscan_file(&file.0, minimum, n, None, block).unwrap_err().kind(), io::ErrorKind::InvalidInput);
    }
}

#[test]
fn oversized_header_does_not_reserve_labels_before_checksum_validation() {
    let file = TempFile::new();
    file.save(Array2::zeros((0, 0)), SimilarityMeasure::KendallTau);
    let mut bytes = fs::read(&file.0).unwrap();
    bytes[16..24].copy_from_slice(&(isize::MAX as u64).to_le_bytes());
    fs::write(&file.0, &bytes).unwrap();
    assert_eq!(dbscan_file(&file.0, 0., 1, None, 128).unwrap_err().kind(), io::ErrorKind::InvalidData);
    let end = bytes.len() - 8;
    let hash = bytes[..end].iter().fold(0xcbf29ce484222325_u64, |h, &byte| {
        (h ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    });
    bytes[end..].copy_from_slice(&hash.to_le_bytes());
    fs::write(&file.0, bytes).unwrap();
    assert_eq!(dbscan_file(&file.0, 0., 1, None, 128).unwrap_err().kind(), io::ErrorKind::OutOfMemory);
}

#[test]
fn cutoff_sweep_matches_dense_for_every_metric_and_preserves_input_order() {
    let path = TempFile::new();
    for metric in SimilarityMeasure::ALL {
        let rows = Array2::from_shape_fn((8, 31), |(r, c)| {
            if r == 7 { 0. } else { ((r * c + 3 * c * c + r) % 17) as f64 }
        });
        let dense = path.save(rows, metric).pairwise_similarity(Some(41));
        let cutoffs = [1.1, -0.5, 0.45, -0.5, 0.0];
        for samples in [1, 3, 9] {
            let expected: Vec<_> = cutoffs.iter()
                .map(|&minimum| dense_dbscan(&dense, minimum, samples)).collect();
            for block in [2, 9] {
                assert_eq!(dbscan_file_many(&path.0, &cutoffs, samples, Some(41), block).unwrap(),
                    expected, "{metric:?}, samples={samples}, block={block}");
            }
        }
    }
}

#[test]
fn invalid_sweep_fails_before_open_and_impossible_density_still_validates() {
    let path = TempFile::new();
    for cutoffs in [&[][..], &[0., f64::NAN], &[f64::INFINITY]] {
        assert_eq!(dbscan_file_many(&path.0, cutoffs, 3, None, 8).unwrap_err().kind(),
            io::ErrorKind::InvalidInput);
    }
    path.save(Array2::zeros((2, 3)), SimilarityMeasure::CosineSimilarity);
    let mut bytes = fs::read(&path.0).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&path.0, bytes).unwrap();
    assert_eq!(dbscan_file_many(&path.0, &[1., 0.5], 3, None, 8).unwrap_err().kind(),
        io::ErrorKind::InvalidData);
}
