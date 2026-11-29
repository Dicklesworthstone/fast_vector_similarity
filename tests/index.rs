use fast_vector_similarity::{
    batch_similarity, cosine_similarity, SimilarityIndex, SimilarityMatch, SimilarityMeasure,
};
use ndarray::{array, s, Array1, Array2};
use rayon::ThreadPoolBuilder;
use std::sync::Arc;

fn assert_same_scores(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (row, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        if expected.is_nan() {
            assert!(actual.is_nan(), "row {row}: expected NaN, got {actual}");
        } else {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "row {row}: expected {expected}, got {actual}"
            );
        }
    }
}

fn sorted_reference(scores: &[f64], k: usize) -> Vec<SimilarityMatch> {
    let mut matches: Vec<_> = scores
        .iter()
        .enumerate()
        .filter(|(_, score)| score.is_finite())
        .map(|(index, &score)| SimilarityMatch { index, score })
        .collect();
    matches.sort_by(|left, right| {
        right
            .score
            .partial_cmp(&left.score)
            .unwrap()
            .then_with(|| left.index.cmp(&right.index))
    });
    matches.truncate(k);
    matches
}

fn matrix_layouts(values: &Array2<f64>) -> Vec<Array2<f64>> {
    let (rows, columns) = values.dim();
    let mut padded = Array2::from_elem((rows * 2, columns * 2), f64::NAN);
    for ((row, column), &value) in values.indexed_iter() {
        padded[(row * 2, column * 2)] = value;
    }
    let strided = padded.slice_move(s![..;2, ..;2]);
    let reversed = Array2::from_shape_fn((rows, columns), |(row, column)| {
        values[(rows - row - 1, columns - column - 1)]
    })
    .slice_move(s![..;-1, ..;-1]);
    let column_major =
        Array2::from_shape_fn((columns, rows), |(column, row)| values[(row, column)])
            .reversed_axes();
    vec![values.clone(), strided, reversed, column_major]
}

#[test]
fn prepared_cosine_agrees_with_independent_dot_product_and_full_sort() {
    let query = Array1::from_iter((0..37).map(|i| ((i * 7 + 3) % 19) as f64 - 9.0));
    let candidates = Array2::from_shape_fn((43, query.len()), |(row, column)| {
        ((column * column + row * 11 + column * (row + 1)) % 31) as f64 - 15.0
    });
    let query_norm = query.iter().map(|value| value * value).sum::<f64>().sqrt();
    let expected: Vec<_> = candidates
        .rows()
        .into_iter()
        .map(|row| {
            let dot: f64 = query.iter().zip(row.iter()).map(|(x, y)| x * y).sum();
            let norm = row.iter().map(|value| value * value).sum::<f64>().sqrt();
            dot / query_norm / norm
        })
        .collect();
    let index = SimilarityIndex::new(candidates, SimilarityMeasure::CosineSimilarity);
    assert_eq!(index.len(), 43);
    assert_eq!(index.dimensions(), 37);
    assert_eq!(index.measure(), SimilarityMeasure::CosineSimilarity);
    assert!(!index.is_empty());
    let actual = index.scores(&query, None);
    for (&actual, &expected) in actual.iter().zip(&expected) {
        assert!(actual.is_finite() && (actual - expected).abs() < 3e-15);
    }
    for k in [0, 1, 7, 43, usize::MAX] {
        let ranked = index.top_k(&query, k, None);
        let reference = sorted_reference(&expected, k);
        assert_eq!(
            ranked.iter().map(|entry| entry.index).collect::<Vec<_>>(),
            reference
                .iter()
                .map(|entry| entry.index)
                .collect::<Vec<_>>()
        );
        for (actual, expected) in ranked.iter().zip(reference) {
            assert!((actual.score - expected.score).abs() < 3e-15);
        }
    }
}

#[test]
fn cosine_preparation_preserves_extreme_scales_cancellation_and_exact_ties() {
    let tiny = f64::from_bits(1);
    let candidates = array![
        [1.0, 1.0, 1.0],
        [f64::MAX, f64::MAX, f64::MAX],
        [tiny, tiny, tiny],
        [-2.0, -2.0, -2.0],
        [0.0, -0.0, 0.0],
        [f64::NAN, 1.0, 1.0],
        [1.0, f64::INFINITY, 1.0],
        [1.0, 0.0, -1.0],
    ];
    let index = SimilarityIndex::new(candidates.clone(), SimilarityMeasure::CosineSimilarity);
    for query in [
        array![1e16, 1.0, -1e16],
        array![tiny, -tiny, tiny],
        array![f64::MAX, -f64::MAX, f64::MAX],
        array![1.0, 1.0, 1.0],
    ] {
        let expected: Vec<_> = candidates
            .rows()
            .into_iter()
            .map(|row| cosine_similarity(query.as_slice().unwrap(), row.as_slice().unwrap()))
            .collect();
        assert_same_scores(&index.scores(&query, None), &expected);
        for k in [0, 1, 2, 5, usize::MAX] {
            assert_eq!(index.top_k(&query, k, None), sorted_reference(&expected, k));
        }
    }
    let score = index.scores(&array![1e16, 1.0, -1e16], None)[0];
    let expected = 1e-16 / 6.0_f64.sqrt();
    assert!(score > 0.0 && (score / expected - 1.0).abs() < 1e-14);
    assert_eq!(
        index
            .top_k(&array![1.0, 1.0, 1.0], 3, None)
            .iter()
            .map(|entry| entry.index)
            .collect::<Vec<_>>(),
        [0, 1, 2]
    );
}

#[test]
fn every_measure_matches_one_shot_scores_and_independent_ranking() {
    let query = Array1::from_iter((0..47).map(|i| ((i * 7 + i * i) % 17) as f64 - 8.0));
    let candidates = Array2::from_shape_fn((13, query.len()), |(row, column)| {
        ((column * (row + 3) + column * column + row * 7) % 23) as f64 - 11.0
    });
    for measure in SimilarityMeasure::ALL {
        let expected = batch_similarity(&query, &candidates, measure, Some(613));
        let index = SimilarityIndex::new(candidates.clone(), measure);
        assert_eq!(index.measure(), measure);
        assert_same_scores(&index.scores(&query, Some(613)), &expected);
        for k in [0, 1, 6, 13, usize::MAX] {
            assert_eq!(
                index.top_k(&query, k, Some(613)),
                sorted_reference(&expected, k),
                "metric: {measure:?}, k: {k}"
            );
        }
    }
}

#[test]
fn owned_strides_and_column_major_storage_preserve_rows_and_coordinates() {
    let queries = Array2::from_shape_fn((3, 17), |(row, column)| {
        ((column * 7 + row * 3 + column * column) % 19) as f64
    });
    let candidates = Array2::from_shape_fn((5, 17), |(row, column)| {
        ((column * (row + 3) + row * 7) % 11) as f64
    });
    for measure in SimilarityMeasure::ALL {
        let expected: Vec<_> = queries
            .rows()
            .into_iter()
            .map(|query| batch_similarity(&query.to_owned(), &candidates, measure, Some(37)))
            .collect();
        for corpus in matrix_layouts(&candidates) {
            let index = SimilarityIndex::new(corpus, measure);
            for queries in matrix_layouts(&queries) {
                let scores = index.scores_many(&queries, Some(37));
                let ranked = index.top_k_many(&queries, 3, Some(37));
                assert_eq!(scores.dim(), (3, 5));
                for row in 0..queries.nrows() {
                    assert_same_scores(scores.row(row).as_slice().unwrap(), &expected[row]);
                    assert_eq!(ranked[row], sorted_reference(&expected[row], 3));
                    let strided_query = Array1::from_iter(
                        queries.row(row).iter().flat_map(|&value| [value, f64::NAN]),
                    )
                    .slice_move(s![..;2]);
                    assert_same_scores(&index.scores(&strided_query, Some(37)), &expected[row]);
                }
            }
        }
    }
}

#[test]
fn multiquery_seeds_are_invariant_under_worker_count_reordering_and_chunking() {
    let queries = Array2::from_shape_fn((5, 41), |(row, column)| {
        ((column * 13 + column * column * (row + 1) + row * 3) % 31) as f64
    });
    let candidates = Array2::from_shape_fn((7, 41), |(row, column)| {
        ((column * (row + 2) + column * column + row * 5) % 29) as f64
    });
    for measure in SimilarityMeasure::ALL {
        let index = SimilarityIndex::new(candidates.clone(), measure);
        let expected: Vec<_> = queries
            .rows()
            .into_iter()
            .map(|query| index.scores(&query.to_owned(), Some(718)))
            .collect();
        for threads in [1, 2, 4] {
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let scores = index.scores_many(&queries, Some(718));
                    let ranked = index.top_k_many(&queries, 4, Some(718));
                    for row in 0..queries.nrows() {
                        assert_same_scores(scores.row(row).as_slice().unwrap(), &expected[row]);
                        assert_eq!(ranked[row], sorted_reference(&expected[row], 4));
                    }
                    for query_rows in [s![..1, ..], s![1..3, ..], s![3.., ..], s![..;-1, ..]] {
                        let subset = queries.slice(query_rows).to_owned();
                        let many_scores = index.scores_many(&subset, Some(718));
                        let many_ranked = index.top_k_many(&subset, 4, Some(718));
                        for row in 0..subset.nrows() {
                            let query = subset.row(row).to_owned();
                            assert_same_scores(
                                many_scores.row(row).as_slice().unwrap(),
                                &index.scores(&query, Some(718)),
                            );
                            assert_eq!(many_ranked[row], index.top_k(&query, 4, Some(718)));
                        }
                    }
                });
        }
    }
}

#[test]
fn seeded_distance_sampling_beyond_the_cap_matches_one_shot_and_many_query_calls() {
    let queries = Array2::from_shape_fn((2, 1031), |(row, column)| {
        ((column * (13 + row * 3) + column * column + row * 11) % 71) as f64
    });
    let candidates = Array2::from_shape_fn((2, 1031), |(row, column)| {
        ((column * (row + 2) + column * column * (row + 1) + 7) % 83) as f64
    });
    let measure = SimilarityMeasure::ApproximateDistanceCorrelation;
    let expected: Vec<_> = queries
        .rows()
        .into_iter()
        .map(|query| batch_similarity(&query.to_owned(), &candidates, measure, Some(93)))
        .collect();
    let index = SimilarityIndex::new(candidates, measure);
    for threads in [1, 3] {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let scores = index.scores_many(&queries, Some(93));
                let ranked = index.top_k_many(&queries, 1, Some(93));
                for row in 0..queries.nrows() {
                    assert_same_scores(scores.row(row).as_slice().unwrap(), &expected[row]);
                    assert_eq!(ranked[row], sorted_reference(&expected[row], 1));
                }
            });
    }
}

#[test]
fn undefined_rows_and_queries_keep_their_positions_for_every_metric() {
    let candidates = array![
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        [1.0, f64::NAN, 3.0, 4.0, 5.0, 6.0],
        [0.0, 0.0, 0.0, -0.0, 0.0, 0.0],
        [1.0, 2.0, 3.0, f64::NEG_INFINITY, 5.0, 6.0],
    ];
    let queries = array![
        [6.0, 2.0, 3.0, 4.0, 5.0, 1.0],
        [1.0, 2.0, f64::INFINITY, 4.0, 5.0, 6.0],
        [0.0, 0.0, 0.0, 0.0, -0.0, 0.0],
    ];
    for measure in SimilarityMeasure::ALL {
        let index = SimilarityIndex::new(candidates.clone(), measure);
        let many = index.scores_many(&queries, Some(25));
        let ranked = index.top_k_many(&queries, usize::MAX, Some(25));
        for row in 0..queries.nrows() {
            let query = queries.row(row).to_owned();
            let expected = batch_similarity(&query, &candidates, measure, Some(25));
            assert_same_scores(&index.scores(&query, Some(25)), &expected);
            assert_same_scores(many.row(row).as_slice().unwrap(), &expected);
            assert_eq!(ranked[row], sorted_reference(&expected, usize::MAX));
        }
        assert!(ranked[1].is_empty());
    }
}

#[test]
fn empty_axes_and_shape_validation_do_not_depend_on_requested_work() {
    for measure in SimilarityMeasure::ALL {
        let empty = SimilarityIndex::new(Array2::zeros((0, 3)), measure);
        assert!(empty.is_empty());
        assert_eq!(empty.dimensions(), 3);
        assert!(empty.scores(&Array1::zeros(3), None).is_empty());
        assert!(empty.top_k(&Array1::zeros(3), 7, None).is_empty());
        assert_eq!(
            empty.scores_many(&Array2::zeros((4, 3)), None).dim(),
            (4, 0)
        );
        assert_eq!(
            empty.top_k_many(&Array2::zeros((4, 3)), 7, None),
            vec![vec![]; 4]
        );
        let no_coordinates = SimilarityIndex::new(Array2::zeros((3, 0)), measure);
        assert_eq!(no_coordinates.len(), 3);
        assert_same_scores(
            &no_coordinates.scores(&Array1::zeros(0), None),
            &[f64::NAN; 3],
        );
        let scores = no_coordinates.scores_many(&Array2::zeros((2, 0)), None);
        assert_eq!(scores.dim(), (2, 3));
        assert!(scores.iter().all(|value| value.is_nan()));
        assert_eq!(
            no_coordinates.top_k_many(&Array2::zeros((2, 0)), 5, None),
            vec![vec![]; 2]
        );
        assert_eq!(
            empty.scores_many(&Array2::zeros((0, 3)), None).dim(),
            (0, 0)
        );
        assert!(empty.top_k_many(&Array2::zeros((0, 3)), 5, None).is_empty());
        assert!(std::panic::catch_unwind(|| empty.scores(&Array1::zeros(4), None)).is_err());
        assert!(std::panic::catch_unwind(|| empty.top_k(&Array1::zeros(4), 0, None)).is_err());
        assert!(
            std::panic::catch_unwind(|| empty.scores_many(&Array2::zeros((0, 4)), None)).is_err()
        );
        assert!(
            std::panic::catch_unwind(|| empty.top_k_many(&Array2::zeros((0, 4)), 0, None)).is_err()
        );
    }
}

#[test]
fn one_immutable_index_can_be_shared_by_concurrent_callers() {
    let queries = Arc::new(Array2::from_shape_fn((4, 31), |(row, column)| {
        ((column * (row + 3) + column * column) % 17) as f64
    }));
    let candidates = Array2::from_shape_fn((11, 31), |(row, column)| {
        ((column * (row + 7) + row * 3) % 19) as f64
    });
    let index = Arc::new(SimilarityIndex::new(
        candidates,
        SimilarityMeasure::JensenShannonDependencyMeasure,
    ));
    let expected = index.top_k_many(&queries, 5, Some(51));
    let workers: Vec<_> = (0..3)
        .map(|_| {
            let index = Arc::clone(&index);
            let queries = Arc::clone(&queries);
            std::thread::spawn(move || index.top_k_many(&queries, 5, Some(51)))
        })
        .collect();
    for worker in workers {
        assert_eq!(worker.join().unwrap(), expected);
    }
}
