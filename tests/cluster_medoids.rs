use fast_vector_similarity::{cluster_medoids_file, SimilarityIndex, SimilarityMeasure};
use ndarray::{array, Array2};
use std::{fs, io::ErrorKind, path::PathBuf};

struct Snapshot(PathBuf);
impl Snapshot {
    fn new() -> Self {
        Self(std::env::temp_dir().join(format!("fvs-medoids-{}.fvs", rand::random::<u64>())))
    }
}
impl Drop for Snapshot {
    fn drop(&mut self) { let _ = fs::remove_file(&self.0); }
}

fn dense_medoids(matrix: &Array2<f64>, labels: &[i32]) -> Vec<usize> {
    let mut result = Vec::new();
    for (first, &label) in labels.iter().enumerate() {
        if labels[..first].contains(&label) { continue; }
        let mut best = (first, f64::INFINITY);
        for (row, &candidate_label) in labels.iter().enumerate() {
            if candidate_label != label { continue; }
            let sum: f64 = (0..labels.len()).filter(|&other| labels[other] == label)
                .map(|other| matrix[(row, other)]).sum();
            assert!(sum.is_finite());
            if sum < best.1 { best = (row, sum); }
        }
        result.push(best.0);
    }
    result
}

#[test]
fn every_metric_matches_dense_distances_with_interleaved_labels() {
    let file = Snapshot::new();
    let labels = [-1, 62, 3, -1, 62, 3, 62, 62, 3, -1];
    for metric in SimilarityMeasure::ALL {
        let dims = if metric == SimilarityMeasure::ApproximateDistanceCorrelation { 1017 } else { 51 };
        let rows = Array2::from_shape_fn((labels.len(), dims), |(r, c)| {
            ((c*c + 17*r + (r+2)*c + c/(r+1)) % 131) as f64
        });
        let index = SimilarityIndex::new(rows, metric);
        index.save(&file.0).unwrap();
        let expected = dense_medoids(&index.pairwise_distances(Some(758)), &labels);
        for block in [1, 3, 20] {
            assert_eq!(cluster_medoids_file(&file.0, &labels, Some(758), block).unwrap(), expected,
                       "{metric:?} block={block}");
        }
    }
}

#[test]
fn lowest_id_wins_ties_and_undefined_cross_group_distances_are_skipped() {
    let file = Snapshot::new();
    let index = SimilarityIndex::new(array![[0., 0.], [1., 0.], [0., 1.], [1., 1.], [1., 1.]],
                                     SimilarityMeasure::CosineSimilarity);
    index.save(&file.0).unwrap();
    let labels = ["isolate", "group", "group", "group", "group"];
    assert_eq!(cluster_medoids_file(&file.0, &labels, Some(1), 2).unwrap(), [0, 3]);
    let error = cluster_medoids_file(&file.0, &[0,0,1,2,2], Some(1), 1).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidData);
    assert!(error.to_string().contains("rows 0 and 1"));
    assert_eq!(cluster_medoids_file(&file.0, &[9; 4], None, 2).unwrap_err().kind(), ErrorKind::InvalidInput);
    assert!(cluster_medoids_file(&file.0, &labels, None, 0).is_err());
}

#[test]
fn singleton_shortcut_and_empty_result_require_a_valid_snapshot() {
    let file = Snapshot::new();
    for rows in [0, 1, 5] {
        let index = SimilarityIndex::new(Array2::zeros((rows, 0)), SimilarityMeasure::HoeffdingD);
        index.save(&file.0).unwrap();
        let labels: Vec<_> = (0..rows).rev().collect();
        assert_eq!(cluster_medoids_file(&file.0, &labels, None, 2).unwrap(), (0..rows).collect::<Vec<_>>());
        let mut bytes = fs::read(&file.0).unwrap();
        bytes.push(0);
        fs::write(&file.0, bytes).unwrap();
        assert!(cluster_medoids_file(&file.0, &labels, None, 2).is_err());
    }
}
