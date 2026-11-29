use fast_vector_similarity::{
    batch_similarity, score_similarity, top_k_similarity, SimilarityMatch, SimilarityMeasure,
};
use ndarray::{s, Array1, Array2};
use rayon::ThreadPoolBuilder;

const MEASURES: [SimilarityMeasure; 8] = [
    SimilarityMeasure::SpearmanRho,
    SimilarityMeasure::KendallTau,
    SimilarityMeasure::ApproximateDistanceCorrelation,
    SimilarityMeasure::JensenShannonDependencyMeasure,
    SimilarityMeasure::HoeffdingD,
    SimilarityMeasure::NormalizedMutualInformation,
    SimilarityMeasure::CosineSimilarity,
    SimilarityMeasure::DistanceCorrelation,
];

fn assert_scores(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        if expected.is_nan() {
            assert!(actual.is_nan(), "row {index}: expected NaN, got {actual}");
        } else {
            assert!(
                actual.is_finite() && (actual - expected).abs() <= 2e-13,
                "row {index}: expected {expected}, got {actual}"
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

#[test]
fn batch_scores_match_scalar_metrics_and_preserve_row_indices() {
    // All values occupy distinct histogram bins, making JSD's shuffled baseline
    // invariant. Other tests exercise nontrivial independently seeded JSD rows.
    let query = Array1::from(vec![3.0, 0.0, 5.0, 1.0, 4.0, 2.0]);
    let candidates = Array2::from_shape_vec(
        (3, 6),
        vec![
            5.0, 1.0, 4.0, 2.0, 0.0, 3.0, 3.0, 0.0, 5.0, 1.0, 4.0, 2.0, 2.0, 4.0, 1.0, 5.0, 0.0,
            3.0,
        ],
    )
    .unwrap();
    for measure in MEASURES {
        let expected: Vec<_> = candidates
            .rows()
            .into_iter()
            .map(|row| score_similarity(&query, &row.to_owned(), measure, Some(34)))
            .collect();
        assert_scores(
            &batch_similarity(&query, &candidates, measure, Some(34)),
            &expected,
        );
    }
}

#[test]
fn top_k_matches_independent_full_sort_for_every_metric_and_k() {
    let query = Array1::from_iter((0..53).map(|i| ((i * 7 + 1) % 17) as f64 - 8.0));
    let candidates = Array2::from_shape_fn((19, query.len()), |(row, col)| {
        ((col * (row + 3) + col * col + row * 7) % 23) as f64 - 11.0
    });
    for measure in MEASURES {
        let scores = batch_similarity(&query, &candidates, measure, Some(9123));
        for k in [0, 1, 2, 7, 19, 25, usize::MAX] {
            let expected = sorted_reference(&scores, k);
            assert_eq!(
                top_k_similarity(&query, &candidates, k, measure, Some(9123)),
                expected,
                "metric: {measure:?}, k: {k}"
            );
        }
    }
}

#[test]
fn ranking_ties_are_stable_and_undefined_rows_are_excluded() {
    let query = Array1::from(vec![1.0, 0.0]);
    let candidates = Array2::from_shape_vec(
        (9, 2),
        vec![
            2.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            -1.0,
            0.0,
            0.0,
            -1.0,
            0.0,
            1.0,
            f64::NAN,
            1.0,
            3.0,
            0.0,
            f64::INFINITY,
            0.0,
        ],
    )
    .unwrap();
    let measure = SimilarityMeasure::CosineSimilarity;
    for threads in [1, 2, 4] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let scores = batch_similarity(&query, &candidates, measure, None);
            assert_scores(
                &scores,
                &[1.0, 1.0, f64::NAN, -1.0, 0.0, 0.0, f64::NAN, 1.0, f64::NAN],
            );
            let all = top_k_similarity(&query, &candidates, usize::MAX, measure, None);
            assert_eq!(
                all.iter().map(|entry| entry.index).collect::<Vec<_>>(),
                [0, 1, 7, 4, 5, 3]
            );
            assert_eq!(
                top_k_similarity(&query, &candidates, 2, measure, None),
                all[..2]
            );
        });
    }
}

#[test]
fn seeded_random_metrics_are_independent_of_worker_scheduling() {
    // Cross the distance-correlation cap, so this exercises random subsampling
    // as well as JSD's permutation rather than only deterministic small inputs.
    let query = Array1::from_iter((0..1031).map(|i| ((i * 13 + i * i) % 71) as f64));
    let candidates = Array2::from_shape_fn((3, query.len()), |(row, col)| {
        ((col * (row + 2) + col * col * (row + 1) + 7) % 83) as f64
    });
    for measure in [
        SimilarityMeasure::ApproximateDistanceCorrelation,
        SimilarityMeasure::JensenShannonDependencyMeasure,
    ] {
        let run = |threads| {
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    (
                        batch_similarity(&query, &candidates, measure, Some(718)),
                        top_k_similarity(&query, &candidates, 2, measure, Some(718)),
                    )
                })
        };
        let expected = run(1);
        assert_eq!(run(4), expected);
        assert_eq!(run(2), expected);
        assert_eq!(expected.1, sorted_reference(&expected.0, 2));
    }
}

#[test]
fn nonfinite_queries_and_rows_follow_the_scalar_undefined_contract() {
    let finite = Array1::from(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut query = finite.clone();
        query[2] = invalid;
        let candidates = Array2::from_shape_fn((3, 6), |(_, col)| finite[col]);
        for measure in MEASURES {
            assert_scores(
                &batch_similarity(&query, &candidates, measure, Some(1)),
                &[f64::NAN; 3],
            );
            assert!(top_k_similarity(&query, &candidates, 3, measure, Some(1)).is_empty());
            let mut invalid_rows = candidates.clone();
            invalid_rows[(1, 4)] = invalid;
            let scores = batch_similarity(&finite, &invalid_rows, measure, Some(1));
            assert!(scores[1].is_nan());
            let matches = top_k_similarity(&finite, &invalid_rows, 3, measure, Some(1));
            assert!(matches.iter().all(|entry| entry.index != 1));
        }
    }
    let zeros = Array1::zeros(6);
    let candidates = Array2::ones((2, 6));
    assert_scores(
        &batch_similarity(
            &zeros,
            &candidates,
            SimilarityMeasure::CosineSimilarity,
            None,
        ),
        &[f64::NAN; 2],
    );
    assert!(top_k_similarity(
        &zeros,
        &candidates,
        2,
        SimilarityMeasure::CosineSimilarity,
        None
    )
    .is_empty());
}

#[test]
fn strided_reversed_and_column_major_layouts_preserve_logical_pairing() {
    let query = Array1::from(vec![3.0, 0.0, 5.0, 1.0, 4.0, 2.0]);
    let candidates = Array2::from_shape_fn((4, 6), |(i, j)| ((j * 3 + i * 5) % 11) as f64);
    let strided_query =
        Array1::from_iter(query.iter().flat_map(|value| [*value, f64::NAN])).slice_move(s![..;2]);
    let mut padded = Array2::from_elem((8, 12), f64::NAN);
    for ((i, j), value) in candidates.indexed_iter() {
        padded[(2 * i, 2 * j)] = *value;
    }
    let strided = padded.slice_move(s![..;2, ..;2]);
    let reversed = Array2::from_shape_fn((4, 6), |(i, j)| candidates[(3 - i, 5 - j)])
        .slice_move(s![..;-1, ..;-1]);
    let column_major = Array2::from_shape_fn((6, 4), |(j, i)| candidates[(i, j)]).reversed_axes();
    for measure in MEASURES {
        let expected = batch_similarity(&query, &candidates, measure, Some(47));
        for layout in [&strided, &reversed, &column_major] {
            assert_scores(
                &batch_similarity(&strided_query, layout, measure, Some(47)),
                &expected,
            );
            assert_eq!(
                top_k_similarity(&strided_query, layout, 3, measure, Some(47)),
                sorted_reference(&expected, 3)
            );
        }
    }
}

#[test]
fn empty_corpora_zero_dimensions_and_mismatched_shapes_are_explicit() {
    for measure in MEASURES {
        let query = Array1::from(vec![1.0, 2.0, 3.0]);
        let empty = Array2::zeros((0, 3));
        assert!(batch_similarity(&query, &empty, measure, None).is_empty());
        assert!(top_k_similarity(&query, &empty, 10, measure, None).is_empty());
        let no_coordinates = Array2::zeros((3, 0));
        assert_scores(
            &batch_similarity(&Array1::zeros(0), &no_coordinates, measure, None),
            &[f64::NAN; 3],
        );
        assert!(top_k_similarity(&Array1::zeros(0), &no_coordinates, 3, measure, None).is_empty());
        let wrong_dimensions = Array2::zeros((0, 4));
        assert!(std::panic::catch_unwind(|| batch_similarity(
            &query,
            &wrong_dimensions,
            measure,
            None
        ))
        .is_err());
        assert!(std::panic::catch_unwind(|| top_k_similarity(
            &query,
            &wrong_dimensions,
            0,
            measure,
            None
        ))
        .is_err());
    }
}
