use fast_vector_similarity::{
    k_medoids_clara_file, k_medoids_file, k_medoids_pam_file, ClaraResult, SimilarityIndex,
    SimilarityMeasure,
};
use ndarray::{array, Array2};
use std::{fs, io::ErrorKind, path::PathBuf};

struct Snapshot(PathBuf);
impl Snapshot {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!("fvs-clara-{}.fvs", rand::random::<u64>())))
    }
}
impl Drop for Snapshot {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn assert_same(left: &ClaraResult, right: &ClaraResult) {
    assert_eq!(left.medoids, right.medoids);
    assert_eq!(left.labels, right.labels);
    assert_eq!(left.inertia.to_bits(), right.inertia.to_bits());
    assert_eq!(left.seed, right.seed);
    assert_eq!(left.best_round, right.best_round);
    assert_eq!(left.sample_size, right.sample_size);
    assert_eq!(left.sampling_rounds, right.sampling_rounds);
    assert_eq!(
        left.sample_inertia.to_bits(),
        right.sample_inertia.to_bits()
    );
    assert_eq!(left.sample_iterations, right.sample_iterations);
    assert_eq!(left.sample_converged, right.sample_converged);
}

#[test]
fn whole_corpus_sample_matches_exact_pam_for_every_metric() {
    let file = Snapshot::new();
    for metric in SimilarityMeasure::ALL {
        let dims = if metric == SimilarityMeasure::ApproximateDistanceCorrelation {
            1019
        } else {
            43
        };
        let rows = Array2::from_shape_fn((7, dims), |(r, c)| {
            ((c * c + 23 * r + (r + 2) * c) % 137) as f64
        });
        let index = SimilarityIndex::new(rows, metric);
        index.save(&file.0).unwrap();
        let initial = k_medoids_clara_file(&file.0, 2, 7, 1, 0, Some(31), 2).unwrap();
        assert!(!initial.sample_converged);
        assert_eq!(initial.sample_iterations, 0);
        for limit in [1, 20] {
            let exact = k_medoids_pam_file(&file.0, &initial.medoids, limit, Some(31), 3).unwrap();
            let mut medoids = exact.medoids.clone();
            medoids.sort_unstable();
            let canonical = k_medoids_file(&file.0, &medoids, 0, Some(31), 2).unwrap();
            let sampled = k_medoids_clara_file(&file.0, 2, 7, 1, limit, Some(31), 1).unwrap();
            assert_eq!(sampled.medoids, canonical.medoids, "{metric:?}");
            assert_eq!(sampled.labels, canonical.labels);
            assert_eq!(sampled.inertia.to_bits(), canonical.inertia.to_bits());
            assert_eq!(sampled.sample_inertia.to_bits(), sampled.inertia.to_bits());
            assert_eq!(sampled.sample_iterations, exact.iterations);
            assert_eq!(sampled.sample_converged, exact.converged);
        }
    }
}

#[test]
fn more_sampling_rounds_never_worsen_the_full_corpus_objective() {
    let file = Snapshot::new();
    let rows = Array2::from_shape_fn((19, 3), |(r, c)| {
        (((r + 1) * (c + 3) + r * r) % 23) as f64 - 11.
    });
    let index = SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity);
    index.save(&file.0).unwrap();
    let mut previous = f64::INFINITY;
    for rounds in 1..=5 {
        let fit = k_medoids_clara_file(&file.0, 3, 7, rounds, 20, Some(847), 3).unwrap();
        assert!(fit.inertia <= previous);
        previous = fit.inertia;
        assert_eq!(fit.sampling_rounds, rounds);
        assert_eq!(fit.sample_size, 7);
        assert!(fit.best_round < rounds);
        assert!(fit.medoids.windows(2).all(|pair| pair[0] < pair[1]));
        let expected = k_medoids_file(&file.0, &fit.medoids, 0, Some(fit.seed), 4).unwrap();
        assert_eq!(fit.labels, expected.labels);
        assert_eq!(fit.inertia.to_bits(), expected.inertia.to_bits());
    }
}

#[test]
fn generated_seed_replays_across_block_sizes() {
    let file = Snapshot::new();
    let rows = Array2::from_shape_fn((12, 7), |(r, c)| {
        ((r * 17 + c * c + (r + 2) * c) % 47) as f64
    });
    SimilarityIndex::new(rows, SimilarityMeasure::SpearmanRho)
        .save(&file.0)
        .unwrap();
    let actual = k_medoids_clara_file(&file.0, 2, 6, 3, 20, None, 3).unwrap();
    for block in [1, 4, 20] {
        let replay = k_medoids_clara_file(&file.0, 2, 6, 3, 20, Some(actual.seed), block).unwrap();
        assert_same(&actual, &replay);
    }
}

#[test]
fn sample_size_equal_to_k_skips_unneeded_pairs_and_owns_singletons() {
    let file = Snapshot::new();
    SimilarityIndex::new(Array2::zeros((4, 0)), SimilarityMeasure::HoeffdingD)
        .save(&file.0)
        .unwrap();
    for limit in [0, 10] {
        let fit = k_medoids_clara_file(&file.0, 4, 4, 3, limit, Some(7), 2).unwrap();
        assert_eq!(fit.medoids, [0, 1, 2, 3]);
        assert_eq!(fit.labels, [0, 1, 2, 3]);
        assert_eq!(fit.inertia, 0.0);
        assert_eq!(fit.sample_inertia, 0.0);
        assert_eq!(fit.best_round, 0);
        assert_eq!(fit.sample_iterations, usize::from(limit != 0));
        assert_eq!(fit.sample_converged, limit != 0);
    }
    SimilarityIndex::new(
        array![[1., 0.], [0., 1.], [-1., 0.], [0., -1.]],
        SimilarityMeasure::CosineSimilarity,
    )
    .save(&file.0)
    .unwrap();
    let fit = k_medoids_clara_file(&file.0, 2, 2, 4, 20, Some(81), 1).unwrap();
    assert_eq!(fit.sample_inertia, 0.0);
    let expected = k_medoids_file(&file.0, &fit.medoids, 0, Some(fit.seed), 2).unwrap();
    assert_eq!(fit.labels, expected.labels);
    assert_eq!(fit.inertia, expected.inertia);
}

#[test]
fn validates_controls_undefined_rows_and_corrupt_complete_snapshots() {
    let file = Snapshot::new();
    SimilarityIndex::new(
        array![[1., 0.], [0., 1.], [-1., 0.]],
        SimilarityMeasure::CosineSimilarity,
    )
    .save(&file.0)
    .unwrap();
    for (k, size, rounds, block) in [
        (0, 1, 1, 1),
        (2, 1, 1, 1),
        (1, 4, 1, 1),
        (1, 2, 0, 1),
        (1, 2, 1, 0),
        (1, usize::MAX, 1, 1),
        (1, 2, 1, usize::MAX),
    ] {
        assert_eq!(
            k_medoids_clara_file(&file.0, k, size, rounds, 10, Some(8), block)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
    let original = fs::read(&file.0).unwrap();
    let mut corrupt = original.clone();
    corrupt.push(0);
    fs::write(&file.0, &corrupt).unwrap();
    assert!(k_medoids_clara_file(&file.0, 3, 3, 1, 0, None, 1).is_err());
    corrupt = original;
    let last = corrupt.len() - 1;
    corrupt[last] ^= 1;
    fs::write(&file.0, &corrupt).unwrap();
    assert!(k_medoids_clara_file(&file.0, 1, 2, 1, 10, None, 1).is_err());
    SimilarityIndex::new(
        array![[0., 0.], [1., 0.], [0., 1.]],
        SimilarityMeasure::CosineSimilarity,
    )
    .save(&file.0)
    .unwrap();
    let error = k_medoids_clara_file(&file.0, 1, 3, 1, 10, Some(8), 1).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidData);
    assert!(error.to_string().contains("rows 0 and"));
    SimilarityIndex::new(Array2::zeros((0, 2)), SimilarityMeasure::CosineSimilarity)
        .save(&file.0)
        .unwrap();
    assert_eq!(
        k_medoids_clara_file(&file.0, 1, 1, 1, 0, None, 1)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
}
