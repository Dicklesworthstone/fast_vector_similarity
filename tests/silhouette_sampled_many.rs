use fast_vector_similarity::{
    silhouette_samples_file, silhouette_samples_file_selected, silhouette_scores_file,
    silhouette_scores_file_selected, SimilarityIndex, SimilarityMeasure,
};
use ndarray::{array, s, Array2};
use std::io;
use std::path::PathBuf;

struct SavedIndex(PathBuf);

impl SavedIndex {
    fn new(rows: Array2<f64>, measure: SimilarityMeasure) -> Self {
        let path = std::env::temp_dir().join(format!(
            "fvs-silhouette-sampled-many-{}-{}.fvs", std::process::id(), rand::random::<u64>(),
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
        ((c * c + (r + 3) * c + r * 7) % (31 + r)) as f64 - 15.0
    })
}

fn assert_bits(actual: &[f64], expected: &[f64]) {
    assert_eq!(
        actual.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
    );
}

#[test]
fn all_metrics_share_exact_selected_coefficients_across_different_clusterings() {
    let rows = fixture(9, 31).slice_move(s![..;-1, ..;-1]);
    let labelings = [
        [0, 0, 0, 1, 1, 1, 2, 2, 2],
        [7, 9, 7, 9, 7, 9, 7, 9, 7],
        [usize::MAX, 1, usize::MAX, 1, 2, 2, 2, 2, 3],
    ];
    let selected = [8, 0, 5, 3, 5, 1, 8];
    for measure in SimilarityMeasure::ALL {
        let saved = SavedIndex::new(rows.clone(), measure);
        let expected: Vec<_> = labelings.iter().map(|labels| {
            let full = silhouette_samples_file(&saved.0, labels, Some(147), 4).unwrap();
            selected.iter().map(|&row| full[row]).sum::<f64>() / selected.len() as f64
        }).collect();
        for block_rows in [1, 2, 4, 16] {
            let actual = silhouette_scores_file_selected(
                &saved.0, &labelings, &selected, Some(147), block_rows,
            ).unwrap();
            assert_bits(&actual, &expected);
        }
        let all: Vec<_> = (0..rows.nrows()).collect();
        assert_bits(
            &silhouette_scores_file_selected(&saved.0, &labelings, &all, Some(147), 3).unwrap(),
            &silhouette_scores_file(&saved.0, &labelings, Some(147), 4).unwrap(),
        );
    }
}

#[test]
fn random_metrics_keep_global_streams_and_choose_one_seed_for_the_whole_comparison() {
    let labelings = [
        [0, 0, 0, 1, 1, 1, 2],
        [3, 4, 3, 4, 3, 4, 3],
        [0, 0, 0, 1, 1, 1, 2],
    ];
    let selected = [5, 1, 6, 5];
    for measure in [
        SimilarityMeasure::ApproximateDistanceCorrelation,
        SimilarityMeasure::JensenShannonDependencyMeasure,
    ] {
        // Exceed the approximate-distance sample cap to exercise real sampling.
        let saved = SavedIndex::new(fixture(7, 1_037), measure);
        for seed in [0, 91, u64::MAX] {
            let expected: Vec<_> = labelings.iter().map(|labels| {
                let full = silhouette_samples_file(&saved.0, labels, Some(seed), 3).unwrap();
                selected.iter().map(|&row| full[row]).sum::<f64>() / selected.len() as f64
            }).collect();
            for block_rows in [1, 3, 9] {
                let actual = silhouette_scores_file_selected(
                    &saved.0, &labelings, &selected, Some(seed), block_rows,
                ).unwrap();
                assert_bits(&actual, &expected);
            }
        }
        let actual = silhouette_scores_file_selected(&saved.0, &labelings, &selected, None, 2).unwrap();
        assert_eq!(actual[0].to_bits(), actual[2].to_bits());
    }
}

#[test]
fn one_anchor_uses_full_populations_and_duplicate_requests_weight_the_mean() {
    let saved = SavedIndex::new(
        array![[1., 0.], [1., 1.], [0., 1.], [-1., 0.]],
        SimilarityMeasure::CosineSimilarity,
    );
    let labelings = [[0, 0, 1, 1], [0, 1, 1, 1]];
    let one = silhouette_scores_file_selected(&saved.0, &labelings, &[0], Some(7), 3).unwrap();
    let within = 1.0 - 1.0 / 2.0_f64.sqrt();
    let between = (1.0 + 2.0) / 2.0;
    assert!((one[0] - (between - within) / between).abs() < 1e-15);
    assert_eq!(one[1], 0.0); // The same anchor is a singleton in the second partition.
    for selected in [&[3, 1, 3, 0, 1][..], &[0, 3, 1, 1, 3][..], &[3, 3, 3][..]] {
        let expected: Vec<_> = labelings.iter().map(|labels| {
            let coefficients = silhouette_samples_file_selected(&saved.0, labels, selected, Some(7), 2).unwrap();
            coefficients.iter().sum::<f64>() / selected.len() as f64
        }).collect();
        let actual = silhouette_scores_file_selected(&saved.0, &labelings, selected, Some(7), 1).unwrap();
        assert_bits(&actual, &expected);
    }
}

#[test]
fn worker_counts_and_singleton_partitions_preserve_requested_reduction_order() {
    let saved = SavedIndex::new(fixture(9, 27), SimilarityMeasure::PearsonCorrelation);
    let labelings = [[0, 0, 1, 2, 2, 3, 3, 3, 3], [0, 1, 1, 1, 1, 0, 0, 0, 0]];
    let selected = [8, 1, 7, 0, 3, 8, 2, 7];
    let expected: Vec<_> = labelings.iter().map(|labels| {
        let coefficients = silhouette_samples_file_selected(&saved.0, labels, &selected, Some(18), 4).unwrap();
        coefficients.iter().sum::<f64>() / selected.len() as f64
    }).collect();
    for workers in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
        let actual = pool.install(|| {
            silhouette_scores_file_selected(&saved.0, &labelings, &selected, Some(18), 3)
        }).unwrap();
        assert_bits(&actual, &expected);
    }
}

#[test]
fn undefined_unrequested_pairs_are_not_scored_for_any_partition() {
    let saved = SavedIndex::new(
        array![
            [0., 0., 0., 0., 0., 0.], [1., 1., 1., 1., 1., 1.],
            [0., 1., 0., 1., 0., 1.], [1., 0., 1., 0., 1., 0.],
        ],
        SimilarityMeasure::NormalizedMutualInformation,
    );
    let labelings = [[0, 0, 1, 1], [0, 1, 0, 1]];
    assert!(silhouette_scores_file(&saved.0, &labelings, Some(5), 2).is_err());
    let selected = [3, 2, 3];
    let actual = silhouette_scores_file_selected(&saved.0, &labelings, &selected, Some(5), 4).unwrap();
    let expected: Vec<_> = labelings.iter().map(|labels| {
        silhouette_samples_file_selected(&saved.0, labels, &selected, Some(5), 1)
            .unwrap().iter().sum::<f64>() / selected.len() as f64
    }).collect();
    assert_bits(&actual, &expected);
    let error = silhouette_scores_file_selected(&saved.0, &labelings, &[0], Some(5), 4).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert!(error.to_string().contains("rows 0 and 1"));
}

#[test]
fn invalid_selections_and_any_invalid_partition_fail_the_whole_comparison() {
    let saved = SavedIndex::new(fixture(6, 19), SimilarityMeasure::CosineSimilarity);
    let labels = [0, 0, 0, 1, 1, 1];
    let no_labelings: [&[usize]; 0] = [];
    assert_eq!(silhouette_scores_file_selected(&saved.0, &no_labelings, &[0], Some(1), 2)
        .unwrap_err().kind(), io::ErrorKind::InvalidInput);
    let error = silhouette_scores_file_selected(&saved.0, &[labels], &[], Some(1), 2).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    assert!(error.to_string().contains("at least one row"));
    for selected in [&[6][..], &[usize::MAX][..], &[0, 6][..]] {
        assert_eq!(silhouette_scores_file_selected(&saved.0, &[labels], selected, Some(1), 2)
            .unwrap_err().kind(), io::ErrorKind::InvalidInput);
    }
    for invalid in [&[0, 0, 1][..], &[0; 6][..], &[0, 1, 2, 3, 4, 5][..]] {
        for labelings in [[&labels[..], invalid], [invalid, &labels[..]]] {
            assert_eq!(silhouette_scores_file_selected(&saved.0, &labelings, &[0], Some(1), 2)
                .unwrap_err().kind(), io::ErrorKind::InvalidInput);
        }
    }
    for block_rows in [0, usize::MAX] {
        assert_eq!(silhouette_scores_file_selected(
            saved.0.with_extension("missing"), &[labels], &[0], Some(1), block_rows,
        ).unwrap_err().kind(), io::ErrorKind::InvalidInput);
    }
}

#[test]
fn selected_comparisons_validate_unselected_rows_checksum_and_eof() {
    let saved = SavedIndex::new(fixture(8, 23), SimilarityMeasure::CosineSimilarity);
    let labelings = [[0, 0, 0, 1, 1, 1, 2, 2], [0, 1, 0, 1, 0, 1, 0, 1]];
    let bytes = std::fs::read(&saved.0).unwrap();
    for selected in [&[0][..], &[7, 0, 7][..]] {
        for end in [0, 8, 40, bytes.len() - 1] {
            std::fs::write(&saved.0, &bytes[..end]).unwrap();
            assert!(silhouette_scores_file_selected(&saved.0, &labelings, selected, Some(4), 2).is_err());
        }
        let mut corrupt = bytes.clone();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 1;
        std::fs::write(&saved.0, &corrupt).unwrap();
        assert_eq!(silhouette_scores_file_selected(&saved.0, &labelings, selected, Some(4), 2)
            .unwrap_err().kind(), io::ErrorKind::InvalidData);
        let mut trailing = bytes.clone();
        trailing.push(0);
        std::fs::write(&saved.0, &trailing).unwrap();
        assert_eq!(silhouette_scores_file_selected(&saved.0, &labelings, selected, Some(4), 2)
            .unwrap_err().kind(), io::ErrorKind::InvalidData);
    }
}
