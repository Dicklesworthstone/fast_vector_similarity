use fast_vector_similarity::{
    k_medoids_build_file, k_medoids_clara_file, k_medoids_clara_file_with_init,
    k_medoids_file, k_medoids_file_with_init, k_medoids_file_with_k,
    k_medoids_pam_file, k_medoids_pam_file_with_init, k_medoids_pam_file_with_k,
    KMedoidsResult, MedoidInitialization, SimilarityIndex, SimilarityMeasure,
};
use ndarray::{array, Array2};
use std::{fs, io::ErrorKind, path::PathBuf};

struct Snapshot(PathBuf);
impl Snapshot {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!("fvs-build-{}.fvs", rand::random::<u64>())))
    }
}
impl Drop for Snapshot {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn assignment(distances: &Array2<f64>, medoids: &[usize]) -> (Vec<usize>, f64) {
    let mut labels = Vec::new();
    let mut inertia = 0.0;
    for row in 0..distances.nrows() {
        let slot = medoids.iter().position(|&medoid| medoid == row).unwrap_or_else(|| {
            (0..medoids.len()).min_by(|&a, &b| {
                distances[(row, medoids[a])].total_cmp(&distances[(row, medoids[b])])
                    .then(medoids[a].cmp(&medoids[b]))
            }).unwrap()
        });
        labels.push(slot);
        inertia += distances[(row, medoids[slot])];
    }
    (labels, inertia)
}

// Recompute each proposed partition directly, without a nearest-distance
// cache or dependence on the file implementation's batching and anchor scans.
fn oracle(distances: &Array2<f64>, k: usize) -> Vec<usize> {
    if k == distances.nrows() {
        return (0..k).collect();
    }
    let mut medoids = Vec::new();
    for _ in 0..k {
        let next = (0..distances.nrows()).filter(|row| !medoids.contains(row)).map(|row| {
            let mut proposed = medoids.clone();
            proposed.push(row);
            (assignment(distances, &proposed).1, row)
        }).min_by(|(a_cost, a), (b_cost, b)| a_cost.total_cmp(b_cost).then(a.cmp(b))).unwrap().1;
        medoids.push(next);
    }
    medoids
}

fn assert_fit(actual: &KMedoidsResult, expected: &KMedoidsResult) {
    assert_eq!(actual.medoids, expected.medoids);
    assert_eq!(actual.labels, expected.labels);
    assert_eq!(actual.inertia.to_bits(), expected.inertia.to_bits());
    assert_eq!(actual.iterations, expected.iterations);
    assert_eq!(actual.converged, expected.converged);
    assert_eq!(actual.seed, expected.seed);
}

#[test]
fn every_metric_matches_dense_greedy_objectives_and_original_pair_seeds() {
    let file = Snapshot::new();
    for metric in SimilarityMeasure::ALL {
        let dimensions = if metric == SimilarityMeasure::ApproximateDistanceCorrelation { 1037 } else { 43 };
        let rows = Array2::from_shape_fn((7, dimensions), |(r, c)| {
            ((c * c + 19 * r + (r + 3) * c + c / (r + 1)) % 151) as f64
        });
        let index = SimilarityIndex::new(rows, metric);
        index.save(&file.0).unwrap();
        let distances = index.pairwise_distances(Some(371));
        assert!(distances.iter().all(|distance| distance.is_finite()), "{metric:?}");
        let expected = oracle(&distances, 3);
        let (labels, inertia) = assignment(&distances, &expected);
        for block in [1, 3, 20] {
            let actual = k_medoids_build_file(&file.0, 3, Some(371), block).unwrap();
            assert_eq!(actual.medoids, expected, "{metric:?}, block {block}");
            assert_eq!(actual.labels, labels);
            assert_eq!(actual.inertia.to_bits(), inertia.to_bits());
            assert_eq!(actual.seed, 371);
        }
    }
}

#[test]
fn build_initialization_and_refinement_match_explicit_representatives() {
    let file = Snapshot::new();
    SimilarityIndex::new(
        Array2::from_shape_fn((11, 31), |(r, c)| ((r * r + c * c + (r + 7) * c) % 71) as f64),
        SimilarityMeasure::SpearmanRho,
    ).save(&file.0).unwrap();
    let initial = k_medoids_build_file(&file.0, 3, None, 2).unwrap();
    let replay = k_medoids_build_file(&file.0, 3, Some(initial.seed), 4).unwrap();
    assert_eq!(initial.medoids, replay.medoids);
    assert_eq!(initial.labels, replay.labels);
    assert_eq!(initial.inertia.to_bits(), replay.inertia.to_bits());
    for limit in [0, 1, 10] {
        let alternating = k_medoids_file_with_init(
            &file.0, 3, limit, Some(initial.seed), 4, MedoidInitialization::Build,
        ).unwrap();
        let explicit = k_medoids_file(&file.0, &initial.medoids, limit, Some(initial.seed), 2).unwrap();
        assert_fit(&alternating, &explicit);
        let pam = k_medoids_pam_file_with_init(
            &file.0, 3, limit, Some(initial.seed), 3, MedoidInitialization::Build,
        ).unwrap();
        let explicit = k_medoids_pam_file(&file.0, &initial.medoids, limit, Some(initial.seed), 2).unwrap();
        assert_fit(&pam, &explicit);
        if limit == 0 {
            assert_eq!(alternating.labels, initial.labels);
            assert_eq!(alternating.inertia.to_bits(), initial.inertia.to_bits());
            assert_eq!(alternating.iterations, 0);
            assert!(!alternating.converged);
            assert_eq!(pam.iterations, 0);
            assert!(!pam.converged);
        }
    }
}

#[test]
fn informed_initialization_avoids_a_duplicate_majority_fixed_point() {
    let file = Snapshot::new();
    let rows = Array2::from_shape_fn((12, 2), |(row, column)| {
        if column == 1 { 0.0 } else if row < 10 { 1.0 } else { -1.0 }
    });
    SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity).save(&file.0).unwrap();
    let stuck = k_medoids_file(&file.0, &[0, 1], 10, Some(4), 3).unwrap();
    assert!(stuck.converged);
    assert_eq!(stuck.inertia, 4.0);
    let informed = k_medoids_file_with_init(
        &file.0, 2, 0, Some(4), 3, MedoidInitialization::Build,
    ).unwrap();
    assert_eq!(informed.medoids, [0, 10]);
    assert_eq!(informed.inertia, 0.0);
    assert_eq!(informed.labels, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1]);
}

#[test]
fn original_id_ties_self_ownership_and_prefixes_are_stable() {
    let file = Snapshot::new();
    SimilarityIndex::new(
        array![[1., 0.], [1., 0.], [0., 1.], [0., 1.], [-1., 0.], [-1., 0.]],
        SimilarityMeasure::CosineSimilarity,
    ).save(&file.0).unwrap();
    let mut previous = Vec::new();
    for k in 1..6 {
        let fit = k_medoids_build_file(&file.0, k, Some(91), 2).unwrap();
        assert_eq!(&fit.medoids[..previous.len()], &previous);
        for (slot, &medoid) in fit.medoids.iter().enumerate() {
            assert_eq!(fit.labels[medoid], slot);
        }
        previous = fit.medoids;
    }
    assert_eq!(previous, [2, 0, 4, 1, 3]);
}

#[test]
fn random_variants_preserve_the_existing_initialization_and_metadata() {
    let file = Snapshot::new();
    SimilarityIndex::new(
        array![[1., 0.], [0., 1.], [-1., 0.], [0., -1.], [1., 1.], [-1., 1.]],
        SimilarityMeasure::CosineSimilarity,
    ).save(&file.0).unwrap();
    assert_eq!(MedoidInitialization::default(), MedoidInitialization::Random);
    for seed in [0, 7, u64::MAX] {
        for limit in [0, 10] {
            assert_fit(
                &k_medoids_file_with_init(&file.0, 2, limit, Some(seed), 2, MedoidInitialization::Random).unwrap(),
                &k_medoids_file_with_k(&file.0, 2, limit, Some(seed), 3).unwrap(),
            );
            assert_fit(
                &k_medoids_pam_file_with_init(&file.0, 2, limit, Some(seed), 2, MedoidInitialization::Random).unwrap(),
                &k_medoids_pam_file_with_k(&file.0, 2, limit, Some(seed), 3).unwrap(),
            );
            let old = k_medoids_clara_file(&file.0, 2, 4, 3, limit, Some(seed), 2).unwrap();
            let new = k_medoids_clara_file_with_init(
                &file.0, 2, 4, 3, limit, Some(seed), 3, MedoidInitialization::Random,
            ).unwrap();
            assert_eq!(new.medoids, old.medoids);
            assert_eq!(new.labels, old.labels);
            assert_eq!(new.inertia.to_bits(), old.inertia.to_bits());
            assert_eq!(new.sample_inertia.to_bits(), old.sample_inertia.to_bits());
            assert_eq!(new.sample_iterations, old.sample_iterations);
            assert_eq!(new.sample_converged, old.sample_converged);
            assert_eq!(new.best_round, old.best_round);
        }
    }
}

#[test]
fn clara_full_sample_build_matches_exact_build_then_pam() {
    let file = Snapshot::new();
    for metric in SimilarityMeasure::ALL {
        let dimensions = if metric == SimilarityMeasure::ApproximateDistanceCorrelation { 1027 } else { 37 };
        SimilarityIndex::new(
            Array2::from_shape_fn((7, dimensions), |(r, c)| ((c * c + 23 * r + (r + 2) * c) % 137) as f64),
            metric,
        ).save(&file.0).unwrap();
        let initial = k_medoids_build_file(&file.0, 2, Some(31), 3).unwrap();
        for limit in [0, 10] {
            let exact = k_medoids_pam_file(&file.0, &initial.medoids, limit, Some(31), 3).unwrap();
            let mut ids = exact.medoids.clone();
            ids.sort_unstable();
            let expected = k_medoids_file(&file.0, &ids, 0, Some(31), 2).unwrap();
            let sampled = k_medoids_clara_file_with_init(
                &file.0, 2, 7, 1, limit, Some(31), 2, MedoidInitialization::Build,
            ).unwrap();
            assert_eq!(sampled.medoids, expected.medoids, "{metric:?}");
            assert_eq!(sampled.labels, expected.labels);
            assert_eq!(sampled.inertia.to_bits(), expected.inertia.to_bits());
            assert_eq!(sampled.sample_inertia.to_bits(), sampled.inertia.to_bits());
            assert_eq!(sampled.sample_iterations, exact.iterations);
            assert_eq!(sampled.sample_converged, exact.converged);
        }
    }
}

#[test]
fn clara_build_keeps_candidate_prefix_and_full_cost_selection() {
    let file = Snapshot::new();
    SimilarityIndex::new(
        Array2::from_shape_fn((19, 7), |(r, c)| ((r * r + c * c + (r + 3) * c) % 73) as f64),
        SimilarityMeasure::SpearmanRho,
    ).save(&file.0).unwrap();
    let mut previous = f64::INFINITY;
    for rounds in 1..=4 {
        let actual = k_medoids_clara_file_with_init(
            &file.0, 3, 7, rounds, 0, Some(47), 2, MedoidInitialization::Build,
        ).unwrap();
        assert!(actual.inertia <= previous);
        previous = actual.inertia;
        assert_eq!(actual.sampling_rounds, rounds);
        assert!(actual.best_round < rounds);
        assert_eq!(actual.sample_iterations, 0);
        assert!(!actual.sample_converged);
        let replay = k_medoids_clara_file_with_init(
            &file.0, 3, 7, rounds, 0, Some(47), 4, MedoidInitialization::Build,
        ).unwrap();
        assert_eq!(replay.medoids, actual.medoids);
        assert_eq!(replay.labels, actual.labels);
        assert_eq!(replay.inertia.to_bits(), actual.inertia.to_bits());
        assert_eq!(replay.sample_inertia.to_bits(), actual.sample_inertia.to_bits());
        assert_eq!(replay.best_round, actual.best_round);
    }
}

#[test]
fn all_rows_as_medoids_skip_undefined_pairs_for_every_build_path() {
    let file = Snapshot::new();
    for n in [1, 4] {
        SimilarityIndex::new(Array2::zeros((n, 0)), SimilarityMeasure::HoeffdingD).save(&file.0).unwrap();
        let expected: Vec<_> = (0..n).collect();
        let build = k_medoids_build_file(&file.0, n, Some(8), 2).unwrap();
        assert_eq!(build.medoids, expected);
        assert_eq!(build.labels, expected);
        assert_eq!(build.inertia, 0.0);
        let alternate = k_medoids_file_with_init(&file.0, n, 10, Some(8), 2, MedoidInitialization::Build).unwrap();
        let pam = k_medoids_pam_file_with_init(&file.0, n, 10, Some(8), 2, MedoidInitialization::Build).unwrap();
        assert_fit(&alternate, &pam);
        assert!(alternate.converged);
        assert_eq!(alternate.iterations, 1);
        let clara = k_medoids_clara_file_with_init(&file.0, n, n, 2, 0, Some(8), 2, MedoidInitialization::Build).unwrap();
        assert_eq!(clara.medoids, expected);
        assert_eq!(clara.labels, expected);
        assert_eq!(clara.inertia, 0.0);
        assert_eq!(clara.best_round, 0);
        assert_eq!(clara.sample_iterations, 0);
        assert!(!clara.sample_converged);
    }
}

#[test]
fn controls_and_complete_snapshots_are_validated_before_early_returns() {
    let file = Snapshot::new();
    SimilarityIndex::new(array![[1., 0.], [0., 1.], [-1., 0.]], SimilarityMeasure::CosineSimilarity).save(&file.0).unwrap();
    for (k, block) in [(0, 1), (4, 1), (usize::MAX, 1), (1, 0), (1, usize::MAX)] {
        assert_eq!(k_medoids_build_file(&file.0, k, Some(9), block).unwrap_err().kind(), ErrorKind::InvalidInput);
    }
    let original = fs::read(&file.0).unwrap();
    let mut trailing = original.clone();
    trailing.push(0);
    let mut bad_hash = original.clone();
    let last = bad_hash.len() - 1;
    bad_hash[last] ^= 1;
    for corrupt in [original[..original.len() - 1].to_vec(), trailing, bad_hash] {
        fs::write(&file.0, corrupt).unwrap();
        assert!(k_medoids_build_file(&file.0, 3, Some(9), 1).is_err());
        assert!(k_medoids_file_with_init(&file.0, 3, 0, Some(9), 1, MedoidInitialization::Build).is_err());
        assert!(k_medoids_pam_file_with_init(&file.0, 3, 0, Some(9), 1, MedoidInitialization::Build).is_err());
    }
    SimilarityIndex::new(array![[0., 0.], [1., 0.], [0., 1.]], SimilarityMeasure::CosineSimilarity).save(&file.0).unwrap();
    let error = k_medoids_build_file(&file.0, 2, Some(9), 1).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidData);
    assert!(error.to_string().contains("rows 0 and"));
    SimilarityIndex::new(Array2::zeros((0, 2)), SimilarityMeasure::CosineSimilarity).save(&file.0).unwrap();
    assert_eq!(k_medoids_build_file(&file.0, 1, None, 1).unwrap_err().kind(), ErrorKind::InvalidInput);
}
