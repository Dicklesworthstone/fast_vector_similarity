use fast_vector_similarity::{
    silhouette_samples_file, silhouette_samples_file_selected, silhouette_score_file_selected,
    SimilarityIndex, SimilarityMeasure,
};
use ndarray::{array, s, Array2};
use std::io;
use std::path::PathBuf;

struct SavedIndex(PathBuf);

impl SavedIndex {
    fn new(rows: Array2<f64>, measure: SimilarityMeasure) -> Self {
        let path = std::env::temp_dir().join(format!(
            "fvs-silhouette-selected-{}-{}.fvs", std::process::id(), rand::random::<u64>(),
        ));
        SimilarityIndex::new(rows, measure).save(&path).unwrap();
        Self(path)
    }
}

impl Drop for SavedIndex {
    fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); }
}

fn fixture(rows: usize, dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions), |(r, c)| {
        ((c * c + (r + 3) * c + r * 7) % 31) as f64 - 15.0
    })
}

#[test]
fn selected_rows_match_full_silhouettes_bitwise_for_every_measure_and_block_size() {
    let rows = fixture(11, 31).slice_move(s![..;-1, ..;-1]);
    let labels = [0, 0, 0, 5, 5, 5, 9, 9, 9, 9, 10];
    let selected = [10, 0, 6, 3, 6, 9, 1];
    for measure in SimilarityMeasure::ALL {
        let saved = SavedIndex::new(rows.clone(), measure);
        let full = silhouette_samples_file(&saved.0, &labels, Some(147), 4).unwrap();
        for block_rows in [1, 2, 5, 32] {
            let actual = silhouette_samples_file_selected(&saved.0, &labels, &selected, Some(147), block_rows).unwrap();
            assert_eq!(actual.len(), selected.len());
            for (&actual, &row) in actual.iter().zip(&selected) {
                assert_eq!(actual.to_bits(), full[row].to_bits(),
                           "{measure:?}, row {row}, block_rows {block_rows}");
            }
        }
        let all: Vec<_> = (0..rows.nrows()).rev().collect();
        let actual = silhouette_samples_file_selected(&saved.0, &labels, &all, Some(147), 3).unwrap();
        assert_eq!(actual.iter().map(|score| score.to_bits()).collect::<Vec<_>>(),
                   full.iter().rev().map(|score| score.to_bits()).collect::<Vec<_>>());
    }
}

#[test]
fn sampled_distance_metric_preserves_global_pair_streams_above_sampling_cap() {
    let saved = SavedIndex::new(fixture(7, 1_037), SimilarityMeasure::ApproximateDistanceCorrelation);
    let labels = [0, 0, 0, 1, 1, 1, 2];
    let selected = [5, 1, 6, 5];
    for seed in [0, 91, u64::MAX] {
        let full = silhouette_samples_file(&saved.0, &labels, Some(seed), 3).unwrap();
        for block_rows in [1, 2, 9] {
            let actual = silhouette_samples_file_selected(&saved.0, &labels, &selected, Some(seed), block_rows).unwrap();
            for (&score, &row) in actual.iter().zip(&selected) {
                assert_eq!(score.to_bits(), full[row].to_bits());
            }
        }
    }
}

#[test]
fn anchors_use_complete_cluster_populations_and_preserve_request_order_and_duplicates() {
    let saved = SavedIndex::new(array![[1., 0.], [1., 1.], [0., 1.], [-1., 0.]], SimilarityMeasure::CosineSimilarity);
    let labels = [0, 0, 1, 1];
    let full = silhouette_samples_file(&saved.0, &labels, Some(7), 2).unwrap();
    // A one-row subset has too few clusters to define silhouette by itself.
    // The selected anchor is still valid because all original rows contribute.
    let one = silhouette_samples_file_selected(&saved.0, &labels, &[0], Some(7), 3).unwrap();
    let within = 1.0 - 1.0 / 2.0_f64.sqrt();
    let between = (1.0 + 2.0) / 2.0;
    assert!((one[0] - (between - within) / between).abs() < 1e-15);
    let selected = [3, 1, 3, 0, 1];
    let result = silhouette_samples_file_selected(&saved.0, &labels, &selected, Some(7), 1).unwrap();
    assert_eq!(result, selected.map(|row| full[row]));
}

#[test]
fn selected_scalar_mean_reduces_in_request_order_and_weights_duplicates() {
    let rows = Array2::from_shape_fn((6, 41), |(r, c)| {
        ((c * c + (r + 2) * c + 3 * r) % (31 + r)) as f64
    });
    let saved = SavedIndex::new(rows, SimilarityMeasure::PearsonCorrelation);
    let labels = [0, 0, 1, 2, 2, 0];
    let full = silhouette_samples_file(&saved.0, &labels, Some(219), 3).unwrap();
    for rows in [&[5, 0, 2, 5][..], &[2][..], &[0, 5, 5, 2][..]] {
        let expected = rows.iter().fold(0.0, |sum, &row| sum + full[row]) / rows.len() as f64;
        for block_rows in [1, 2, 8] {
            let mean = silhouette_score_file_selected(&saved.0, &labels, rows, Some(219), block_rows).unwrap();
            assert_eq!(mean.to_bits(), expected.to_bits());
        }
    }
    assert_eq!(silhouette_score_file_selected(&saved.0, &labels, &[], Some(219), 3)
        .unwrap_err().kind(), io::ErrorKind::InvalidInput);
}

#[test]
fn singleton_clusters_zero_distances_and_worker_counts_keep_exact_coefficients() {
    let saved = SavedIndex::new(array![[1., 0.], [2., 0.], [3., 0.], [4., 0.], [5., 0.]], SimilarityMeasure::CosineSimilarity);
    let labels = [0, 0, 1, 2, 2];
    let selected = [4, 2, 0, 2];
    for workers in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
        let actual = pool.install(|| silhouette_samples_file_selected(&saved.0, &labels, &selected, Some(6), 3)).unwrap();
        assert!(actual.iter().all(|&score| score.to_bits() == 0.0_f64.to_bits()));
    }
}

#[test]
fn only_requested_pairs_must_have_defined_distances() {
    let rows = array![
        [0., 0., 0., 0., 0., 0.], [1., 1., 1., 1., 1., 1.],
        [0., 1., 0., 1., 0., 1.], [1., 0., 1., 0., 1., 0.],
    ];
    let saved = SavedIndex::new(rows, SimilarityMeasure::NormalizedMutualInformation);
    let labels = [0, 0, 1, 1];
    // The two constant rows have undefined mutual NMI. Their distances to
    // nonconstant anchors are finite and must still count in full populations.
    assert!(silhouette_samples_file(&saved.0, &labels, Some(5), 2).is_err());
    let actual = silhouette_samples_file_selected(&saved.0, &labels, &[3, 2, 3], Some(5), 4).unwrap();
    assert!(actual.iter().all(|&score| (score - 1.0).abs() < 1e-15));
    let error = silhouette_samples_file_selected(&saved.0, &labels, &[0], Some(5), 4).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert!(error.to_string().contains("rows 0 and 1"));
}

#[test]
fn invalid_selection_labels_and_block_sizes_fail_before_scoring() {
    let saved = SavedIndex::new(fixture(4, 8), SimilarityMeasure::CosineSimilarity);
    let labels = [0, 0, 1, 1];
    for selected in [&[4][..], &[usize::MAX][..], &[0, 4][..]] {
        assert_eq!(silhouette_samples_file_selected(&saved.0, &labels, selected, Some(1), 2)
            .unwrap_err().kind(), io::ErrorKind::InvalidInput);
    }
    for bad_labels in [&[0, 0, 1][..], &[0, 0, 0, 0][..], &[0, 1, 2, 3][..]] {
        assert_eq!(silhouette_samples_file_selected(&saved.0, bad_labels, &[], Some(1), 2)
            .unwrap_err().kind(), io::ErrorKind::InvalidInput);
    }
    for block_rows in [0, usize::MAX] {
        assert_eq!(silhouette_samples_file_selected(&saved.0, &labels, &[], Some(1), block_rows)
            .unwrap_err().kind(), io::ErrorKind::InvalidInput);
    }
    assert!(silhouette_samples_file_selected(&saved.0, &labels, &[], Some(1), 2).unwrap().is_empty());
}

#[test]
fn unselected_rows_and_empty_selections_still_require_complete_snapshot_validation() {
    let saved = SavedIndex::new(fixture(8, 9), SimilarityMeasure::CosineSimilarity);
    let labels = [0, 0, 0, 1, 1, 1, 2, 2];
    let bytes = std::fs::read(&saved.0).unwrap();
    for selected in [&[][..], &[0][..], &[1, 0, 1][..]] {
        for end in [0, 8, 40, bytes.len() - 1] {
            std::fs::write(&saved.0, &bytes[..end]).unwrap();
            assert!(silhouette_samples_file_selected(&saved.0, &labels, selected, Some(4), 2).is_err());
        }
        let mut corrupt = bytes.clone();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 1;
        std::fs::write(&saved.0, &corrupt).unwrap();
        assert_eq!(silhouette_samples_file_selected(&saved.0, &labels, selected, Some(4), 2)
            .unwrap_err().kind(), io::ErrorKind::InvalidData);
        assert_eq!(silhouette_score_file_selected(&saved.0, &labels, selected, Some(4), 2)
            .unwrap_err().kind(), io::ErrorKind::InvalidData);
        let mut trailing = bytes.clone();
        trailing.push(0);
        std::fs::write(&saved.0, &trailing).unwrap();
        assert_eq!(silhouette_samples_file_selected(&saved.0, &labels, selected, Some(4), 2)
            .unwrap_err().kind(), io::ErrorKind::InvalidData);
    }
}
