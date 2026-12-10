use fast_vector_similarity::{
    k_medoids_file, k_medoids_file_with_k, k_medoids_pam_file, k_medoids_pam_file_with_k,
    KMedoidsResult, SimilarityIndex, SimilarityMeasure,
};
use ndarray::{array, Array2};
use std::{fs, io::ErrorKind, path::PathBuf};

struct Snapshot(PathBuf);
impl Snapshot {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!("fvs-pam-{}.fvs", rand::random::<u64>())))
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
        if let Some(slot) = medoids.iter().position(|&medoid| medoid == row) {
            labels.push(slot);
        } else {
            let slot = (0..medoids.len())
                .min_by(|&a, &b| {
                    distances[(row, medoids[a])]
                        .total_cmp(&distances[(row, medoids[b])])
                        .then(medoids[a].cmp(&medoids[b]))
                })
                .unwrap();
            labels.push(slot);
            inertia += distances[(row, medoids[slot])];
        }
    }
    (labels, inertia)
}

// Deliberately recompute every proposed partition from the dense distance
// matrix. This oracle shares neither nearest-two caches nor swap accumulation.
fn oracle(distances: &Array2<f64>, initial: &[usize], limit: usize, seed: u64) -> KMedoidsResult {
    let mut medoids = initial.to_vec();
    let (mut labels, mut inertia) = assignment(distances, &medoids);
    let mut iterations = 0;
    let mut converged = false;
    for _ in 0..limit {
        iterations += 1;
        let mut best: Option<(f64, usize, usize, Vec<usize>)> = None;
        for incoming in 0..distances.nrows() {
            if medoids.contains(&incoming) {
                continue;
            }
            for slot in 0..medoids.len() {
                let mut proposal = medoids.clone();
                proposal[slot] = incoming;
                let (new_labels, cost) = assignment(distances, &proposal);
                if cost >= inertia {
                    continue;
                }
                if best
                    .as_ref()
                    .is_none_or(|(old_cost, old_incoming, old_slot, _)| {
                        cost.total_cmp(old_cost)
                            .then(incoming.cmp(old_incoming))
                            .then(medoids[slot].cmp(&medoids[*old_slot]))
                            .is_lt()
                    })
                {
                    best = Some((cost, incoming, slot, new_labels));
                }
            }
        }
        match best {
            Some((cost, incoming, slot, new_labels)) => {
                medoids[slot] = incoming;
                labels = new_labels;
                inertia = cost;
            }
            None => {
                converged = true;
                break;
            }
        }
    }
    KMedoidsResult {
        medoids,
        labels,
        inertia,
        iterations,
        converged,
        seed,
    }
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
fn every_metric_matches_exhaustive_swaps_and_original_pair_seeds() {
    let file = Snapshot::new();
    for metric in SimilarityMeasure::ALL {
        let dimensions = if metric == SimilarityMeasure::ApproximateDistanceCorrelation {
            1037
        } else {
            37
        };
        let rows = Array2::from_shape_fn((7, dimensions), |(r, c)| {
            ((c * c + 19 * r + (r + 3) * c + c / (r + 1)) % 151) as f64
        });
        let index = SimilarityIndex::new(rows, metric);
        index.save(&file.0).unwrap();
        for seed in [7, 43] {
            let distances = index.pairwise_distances(Some(seed));
            assert!(
                distances.iter().all(|distance| distance.is_finite()),
                "{metric:?}"
            );
            for limit in [0, 1, 10] {
                let expected = oracle(&distances, &[5, 1], limit, seed);
                for block in [1, 3, 20] {
                    let actual =
                        k_medoids_pam_file(&file.0, &[5, 1], limit, Some(seed), block).unwrap();
                    assert_fit(&actual, &expected);
                }
            }
        }
    }
}

#[test]
fn global_replacement_escapes_an_alternating_fixed_point() {
    let angles: [f64; 8] = [
        2.6172832741544996,
        2.178637219651373,
        -0.42635410144057984,
        -1.1272808860648236,
        1.9616803591833483,
        0.7714574325563817,
        -3.0872582556189694,
        -2.0484970885219993,
    ];
    let rows = Array2::from_shape_fn((8, 2), |(r, c)| {
        if c == 0 {
            angles[r].cos()
        } else {
            angles[r].sin()
        }
    });
    let index = SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity);
    let file = Snapshot::new();
    index.save(&file.0).unwrap();
    let alternate = k_medoids_file(&file.0, &[7, 5], 50, Some(34), 3).unwrap();
    assert!(alternate.converged);
    assert_eq!(alternate.medoids, [7, 5]);
    let pam = k_medoids_pam_file(&file.0, &alternate.medoids, 50, Some(alternate.seed), 3).unwrap();
    assert!(pam.converged);
    assert!(pam.inertia < alternate.inertia - 1.0);
    let expected = oracle(
        &index.pairwise_distances(Some(34)),
        &alternate.medoids,
        50,
        34,
    );
    assert_fit(&pam, &expected);
    let one_swap = k_medoids_pam_file(&file.0, &[7, 5], 1, Some(34), 3).unwrap();
    assert_eq!(one_swap.medoids, [7, 4]);
    assert!(!one_swap.converged);
    assert_eq!(one_swap.iterations, 1);
    let (labels, inertia) = assignment(&index.pairwise_distances(Some(34)), &one_swap.medoids);
    assert_eq!(one_swap.labels, labels);
    assert_eq!(one_swap.inertia.to_bits(), inertia.to_bits());
}

#[test]
fn duplicate_rows_ties_and_reordered_cluster_slots_are_deterministic() {
    let rows = array![[1., 0.], [1., 0.], [0., 1.], [0., 1.], [-1., 0.], [-1., 0.]];
    let index = SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity);
    let file = Snapshot::new();
    index.save(&file.0).unwrap();
    let distances = index.pairwise_distances(Some(123));
    for initial in [
        vec![1],
        vec![1, 0],
        vec![5, 4],
        vec![5, 1, 3],
        vec![3, 1, 5],
    ] {
        for limit in [0, 1, 10] {
            let actual = k_medoids_pam_file(&file.0, &initial, limit, Some(123), 2).unwrap();
            assert_fit(&actual, &oracle(&distances, &initial, limit, 123));
            for (slot, &medoid) in actual.medoids.iter().enumerate() {
                assert_eq!(actual.labels[medoid], slot);
            }
        }
    }
}

#[test]
fn random_initialization_replays_and_matches_alternating_sampler() {
    let file = Snapshot::new();
    let index = SimilarityIndex::new(
        array![[1., 0.], [0., 1.], [-1., 0.], [0., -1.], [1., 1.]],
        SimilarityMeasure::CosineSimilarity,
    );
    index.save(&file.0).unwrap();
    for seed in [None, Some(0), Some(7), Some(u64::MAX)] {
        let initial = k_medoids_pam_file_with_k(&file.0, 2, 0, seed, 1).unwrap();
        let alternate = k_medoids_file_with_k(&file.0, 2, 0, Some(initial.seed), 3).unwrap();
        assert_fit(&initial, &alternate);
        let sampled = k_medoids_pam_file_with_k(&file.0, 2, 20, Some(initial.seed), 2).unwrap();
        let explicit =
            k_medoids_pam_file(&file.0, &initial.medoids, 20, Some(initial.seed), 3).unwrap();
        assert_fit(&sampled, &explicit);
    }
}

#[test]
fn singleton_ownership_and_all_medoids_do_not_score_undefined_pairs() {
    let file = Snapshot::new();
    for count in [1, 4] {
        let index = SimilarityIndex::new(Array2::zeros((count, 0)), SimilarityMeasure::HoeffdingD);
        index.save(&file.0).unwrap();
        let initial: Vec<_> = (0..count).rev().collect();
        let fit = k_medoids_pam_file(&file.0, &initial, 5, Some(4), 2).unwrap();
        assert_eq!(fit.medoids, initial);
        assert_eq!(fit.labels, initial);
        assert_eq!(fit.inertia, 0.0);
        assert!(fit.converged);
        assert_eq!(fit.iterations, 1);
        let start = k_medoids_pam_file(&file.0, &initial, 0, Some(4), 2).unwrap();
        assert!(!start.converged);
        assert_eq!(start.iterations, 0);
    }
}

#[test]
fn invalid_arguments_and_undefined_distances_are_errors() {
    let file = Snapshot::new();
    let index = SimilarityIndex::new(
        array![[0., 0.], [1., 0.], [0., 1.]],
        SimilarityMeasure::CosineSimilarity,
    );
    index.save(&file.0).unwrap();
    for ids in [vec![], vec![0, 0], vec![3], vec![usize::MAX]] {
        assert_eq!(
            k_medoids_pam_file(&file.0, &ids, 2, Some(4), 1)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
    for k in [0, 4, usize::MAX] {
        assert_eq!(
            k_medoids_pam_file_with_k(&file.0, k, 2, Some(4), 1)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
    assert_eq!(
        k_medoids_pam_file(&file.0, &[1], 2, None, 0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        k_medoids_pam_file(&file.0, &[1], 2, None, usize::MAX)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let error = k_medoids_pam_file(&file.0, &[0, 1], 2, Some(4), 1).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidData);
    assert!(error.to_string().contains("rows 0 and 1"));

    let empty = SimilarityIndex::new(Array2::zeros((0, 2)), SimilarityMeasure::CosineSimilarity);
    empty.save(&file.0).unwrap();
    assert_eq!(
        k_medoids_pam_file_with_k(&file.0, 1, 2, None, 1)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn checksum_and_trailing_data_are_checked_before_early_returns() {
    let file = Snapshot::new();
    let index = SimilarityIndex::new(
        array![[1., 0.], [0., 1.]],
        SimilarityMeasure::CosineSimilarity,
    );
    index.save(&file.0).unwrap();
    let original = fs::read(&file.0).unwrap();
    let mut changed = original.clone();
    let last = changed.len() - 1;
    changed[last] ^= 1;
    fs::write(&file.0, &changed).unwrap();
    assert!(k_medoids_pam_file(&file.0, &[0, 1], 0, None, 1).is_err());
    changed = original;
    changed.push(0);
    fs::write(&file.0, &changed).unwrap();
    assert!(k_medoids_pam_file(&file.0, &[0, 1], 20, None, 1).is_err());
    assert!(k_medoids_pam_file_with_k(&file.0, 2, 0, None, 1).is_err());
}
