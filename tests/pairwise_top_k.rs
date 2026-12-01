use fast_vector_similarity::{
    pairwise_similarity, pairwise_top_k, SearchError, SimilarityMatch, SimilarityMeasure,
};
use ndarray::{array, s, Array2};
use rayon::ThreadPoolBuilder;

fn ranked_rows(matrix: &Array2<f64>, k: usize, min_score: f64) -> Vec<Vec<SimilarityMatch>> {
    matrix
        .outer_iter()
        .enumerate()
        .map(|(i, row)| {
            let mut neighbors: Vec<_> = row
                .iter()
                .enumerate()
                .filter(|&(j, &s)| j != i && s.is_finite() && s >= min_score)
                .map(|(index, &score)| SimilarityMatch { index, score })
                .collect();
            neighbors.sort_by(|a, b| {
                b.score.partial_cmp(&a.score).unwrap().then(a.index.cmp(&b.index))
            });
            neighbors.truncate(k);
            neighbors
        })
        .collect()
}

#[test]
fn every_measure_matches_ranked_seeded_square_matrix() {
    // Reverse both axes to exercise nonstandard ndarray strides.
    let mut rows = Array2::from_shape_fn((9, 23), |(i, j)| ((i * 17 + j * (i + j)) % 29) as f64);
    rows[[3, 2]] = f64::NAN;
    let rows = rows.slice_move(s![..;-1, ..;-1]);
    for measure in SimilarityMeasure::ALL {
        let scores = pairwise_similarity(&rows, measure, Some(123));
        for (k, cutoff) in [(0, None), (2, Some(0.0)), (usize::MAX, None)] {
            let expected = ranked_rows(&scores, k, cutoff.unwrap_or(f64::NEG_INFINITY));
            let actual = pairwise_top_k(&rows, k, measure, Some(123), cutoff).unwrap();
            assert_eq!(actual, expected, "{measure:?}, k={k}");
        }
    }
}

#[test]
fn parallel_column_heaps_merge_ties_deterministically_at_the_threshold() {
    let rows = Array2::from_shape_fn((131, 3), |(i, j)| if i % 3 == j { 1.0 } else { 0.0 });
    let metric = SimilarityMeasure::CosineSimilarity;
    let expected = ranked_rows(&pairwise_similarity(&rows, metric, None), 4, 1.0);
    for workers in [1, 2, 4] {
        let actual = ThreadPoolBuilder::new().num_threads(workers).build().unwrap()
            .install(|| pairwise_top_k(&rows, 4, metric, None, Some(1.0)).unwrap());
        assert_eq!(actual, expected);
    }
}

#[test]
fn empty_rows_signed_scores_and_invalid_cutoffs() {
    let metric = SimilarityMeasure::CosineSimilarity;
    for n in [0, 1, 4] {
        let rows = Array2::zeros((n, 0));
        assert_eq!(pairwise_top_k(&rows, usize::MAX, metric, None, None).unwrap(), vec![vec![]; n]);
        for cutoff in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
            assert_eq!(pairwise_top_k(&rows, 0, metric, None, Some(cutoff)), Err(SearchError::InvalidMinScore));
        }
    }
    let data = array![[1.0], [-1.0]];
    let matches = pairwise_top_k(&data, 1, metric, None, Some(-1.0)).unwrap();
    assert_eq!(matches[0], [SimilarityMatch { index: 1, score: -1.0 }]);
    assert_eq!(matches[1], [SimilarityMatch { index: 0, score: -1.0 }]);
}
