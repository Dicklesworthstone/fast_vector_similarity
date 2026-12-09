use fast_vector_similarity::{k_medoids_file, k_medoids_file_with_k, SimilarityIndex, SimilarityMeasure};
use ndarray::{array, Array2};
use std::{fs, io::ErrorKind, path::PathBuf};

struct Snapshot(PathBuf);
impl Snapshot {
    fn new() -> Self { Self(std::env::temp_dir().join(format!("fvs-kmedoids-{}.fvs", rand::random::<u64>()))) }
}
impl Drop for Snapshot {
    fn drop(&mut self) { let _ = fs::remove_file(&self.0); }
}

fn assign_dense(distances: &Array2<f64>, medoids: &[usize]) -> (Vec<usize>, f64) {
    let mut labels = Vec::new();
    let mut cost = 0.0;
    for row in 0..distances.nrows() {
        let slot = medoids.iter().position(|&id| id == row).unwrap_or_else(|| {
            (0..medoids.len()).min_by(|&a, &b| {
                distances[(row, medoids[a])].total_cmp(&distances[(row, medoids[b])])
                    .then(medoids[a].cmp(&medoids[b]))
            }).unwrap()
        });
        labels.push(slot);
        cost += distances[(row, medoids[slot])];
    }
    (labels, cost)
}

fn dense_fit(distances: &Array2<f64>, mut medoids: Vec<usize>, limit: usize)
    -> (Vec<usize>, Vec<usize>, f64, usize, bool)
{
    let (mut labels, mut inertia) = assign_dense(distances, &medoids);
    for step in 1..=limit {
        let mut updated = medoids.clone();
        for (slot, best) in updated.iter_mut().enumerate() {
            let group: Vec<_> = (0..labels.len()).filter(|&row| labels[row] == slot).collect();
            let cost = |row: usize| group.iter().map(|&other| distances[(row, other)]).sum::<f64>();
            let incumbent = *best;
            for &candidate in &group {
                if cost(candidate) < cost(*best) ||
                    (cost(candidate) == cost(*best) && *best != incumbent && candidate < *best) {
                    *best = candidate;
                }
            }
        }
        let (next_labels, next_inertia) = assign_dense(distances, &updated);
        let stable = labels == next_labels;
        labels = next_labels;
        inertia = next_inertia;
        medoids = updated;
        if stable { return (medoids, labels, inertia, step, true); }
    }
    (medoids, labels, inertia, limit, false)
}

#[test]
fn every_metric_matches_dense_fit_and_original_seed_streams() {
    let file = Snapshot::new();
    for metric in SimilarityMeasure::ALL {
        let dimensions = if metric == SimilarityMeasure::ApproximateDistanceCorrelation { 1011 } else { 41 };
        let rows = Array2::from_shape_fn((8, dimensions), |(i,j)| ((j*j + (i+3)*j + j/(i+1) + 17*i) % 103) as f64);
        let index = SimilarityIndex::new(rows, metric);
        index.save(&file.0).unwrap();
        let initial = [6, 1, 4];
        let matrix = index.pairwise_distances(Some(59));
        let expected = dense_fit(&matrix, initial.to_vec(), 5);
        for b in [2, 6] {
            let fit = k_medoids_file(&file.0, &initial, 5, Some(59), b).unwrap();
            assert_eq!(fit.seed, 59);
            assert_eq!((fit.medoids, fit.labels, fit.inertia.to_bits(), fit.iterations, fit.converged),
                (expected.0.clone(), expected.1.clone(), expected.2.to_bits(), expected.3, expected.4), "{metric:?}, b={b}");
        }
    }
}

#[test]
fn capped_fit_returns_labels_and_cost_for_the_final_medoids() {
    let file = Snapshot::new();
    let angles: [f64; 7] = [0., 0.1, 0.2, 0.3, 1., 1.1, 1.2];
    let rows = Array2::from_shape_fn((7, 2), |(i,j)| if j == 0 { angles[i].cos() } else { angles[i].sin() });
    let index = SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity);
    index.save(&file.0).unwrap();
    let matrix = index.pairwise_distances(Some(1));
    let initial = [0, 1];
    let zero = k_medoids_file(&file.0, &initial, 0, None, 1).unwrap();
    assert_eq!(zero.medoids, initial);
    assert_eq!((zero.labels.clone(), zero.inertia), assign_dense(&matrix, &initial));
    assert_eq!((zero.iterations, zero.converged), (0, false));
    let once = k_medoids_file(&file.0, &initial, 1, Some(zero.seed), 1).unwrap();
    assert_ne!(once.medoids, initial);
    assert_ne!(once.labels, zero.labels);
    assert_eq!((once.labels, once.inertia), assign_dense(&matrix, &once.medoids));
    assert_eq!((once.iterations, once.converged), (1, false));
}

#[test]
fn medoids_own_duplicate_rows_and_only_required_distances_must_be_defined() {
    let file = Snapshot::new();
    SimilarityIndex::new(Array2::ones((5,2)), SimilarityMeasure::CosineSimilarity).save(&file.0).unwrap();
    let fit = k_medoids_file(&file.0, &[3,1], 8, None, 1).unwrap();
    assert_eq!(fit.medoids, [3,1]);
    assert_eq!(fit.labels, [1,1,1,0,1]);
    assert!(fit.converged);
    let rows = array![[0.,0.], [1.,0.], [0.,1.]];
    SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity).save(&file.0).unwrap();
    let all = k_medoids_file(&file.0, &[2,0,1], 4, None, 1).unwrap();
    assert_eq!((all.labels, all.inertia), (vec![1,2,0], 0.0));
    let error = k_medoids_file(&file.0, &[0,1], 0, None, 2).unwrap_err();
    assert!(error.to_string().contains("assignment distance for rows 0 and 2"));
    let rows = array![[0.,0.,0.,0.], [1.,1.,1.,1.], [0.,1.,0.,1.]];
    SimilarityIndex::new(rows, SimilarityMeasure::NormalizedMutualInformation).save(&file.0).unwrap();
    assert!(k_medoids_file(&file.0, &[2], 0, None, 2).is_ok());
    let error = k_medoids_file(&file.0, &[2], 1, None, 2).unwrap_err();
    assert!(error.to_string().contains("within-cluster distance for rows 0 and 1"));
}

#[test]
fn invalid_starts_and_corrupt_shortcut_sources_fail() {
    let file = Snapshot::new();
    SimilarityIndex::new(Array2::zeros((3,0)), SimilarityMeasure::CosineSimilarity).save(&file.0).unwrap();
    for ids in [&[][..], &[0,0][..], &[3][..]] {
        assert_eq!(k_medoids_file(&file.0, ids, 2, None, 1).unwrap_err().kind(), ErrorKind::InvalidInput);
    }
    assert!(k_medoids_file(&file.0, &[1], 0, None, 0).is_err());
    let mut bytes = fs::read(&file.0).unwrap();
    bytes.push(0);
    fs::write(&file.0, bytes).unwrap();
    assert!(k_medoids_file(&file.0, &[0,1,2], 0, None, 2).is_err());
}

#[test]
fn count_initialization_replays_explicit_ids_with_the_same_pair_seed() {
    let file = Snapshot::new();
    let rows = Array2::from_shape_fn((7, 31), |(r,c)| ((c*c + (r+3)*c + 3*r) % 29) as f64);
    SimilarityIndex::new(rows, SimilarityMeasure::JensenShannonDependencyMeasure).save(&file.0).unwrap();
    let initial = k_medoids_file_with_k(&file.0, 3, 0, None, 1).unwrap();
    let mut ids = initial.medoids.clone();
    ids.sort_unstable(); ids.dedup();
    assert_eq!(ids.len(), 3);
    let from_count = k_medoids_file_with_k(&file.0, 3, 5, Some(initial.seed), 3).unwrap();
    let explicit = k_medoids_file(&file.0, &initial.medoids, 5, Some(initial.seed), 2).unwrap();
    assert_eq!(from_count.medoids, explicit.medoids);
    assert_eq!(from_count.labels, explicit.labels);
    assert_eq!(from_count.inertia.to_bits(), explicit.inertia.to_bits());
    for k in [0, 8] { assert!(k_medoids_file_with_k(&file.0, k, 0, None, 2).is_err()); }
}
