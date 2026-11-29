use fast_vector_similarity::{
    batch_similarity, score_similarity, spearman_rho, top_k_similarity, SimilarityIndex,
    SimilarityMatch, SimilarityMeasure,
};
use ndarray::{array, s, Array1, Array2};
use rayon::ThreadPoolBuilder;

const MEASURE: SimilarityMeasure = SimilarityMeasure::SpearmanRho;

/// Quadratic tied midranks, independently of the production sorting helper.
/// Preserve the old scalar accumulation and normalization order to check the
/// promise that cached scores keep the same last bits and ranking ties.
fn reference(x: &[f64], y: &[f64]) -> f64 {
    if x.len() < 2 || x.iter().chain(y).any(|value| !value.is_finite()) {
        return f64::NAN;
    }
    let ranks = |values: &[f64]| -> Vec<f64> {
        values
            .iter()
            .map(|&value| {
                let lower = values.iter().filter(|&&other| other < value).count();
                let equal = values.iter().filter(|&&other| other == value).count();
                lower as f64 + (equal as f64 + 1.0) / 2.0
            })
            .collect()
    };
    let rx = ranks(x);
    let ry = ranks(y);
    let mean = (x.len() as f64 + 1.0) / 2.0;
    let (mut covariance, mut variance_x, mut variance_y) = (0.0, 0.0, 0.0);
    for (&rx, &ry) in rx.iter().zip(&ry) {
        let dx = rx - mean;
        let dy = ry - mean;
        covariance += dx * dy;
        variance_x += dx * dx;
        variance_y += dy * dy;
    }
    if variance_x == 0.0 || variance_y == 0.0 {
        return f64::NAN;
    }
    (covariance / variance_x.sqrt() / variance_y.sqrt()).clamp(-1.0, 1.0)
}

fn assert_score(actual: f64, expected: f64) {
    if expected.is_nan() {
        assert!(actual.is_nan(), "expected NaN, got {actual}");
    } else {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "expected {expected}, got {actual}"
        );
    }
}

fn assert_scores(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) {
        assert_score(actual, expected);
    }
}

fn ranked(scores: &[f64], k: usize) -> Vec<SimilarityMatch> {
    let mut result: Vec<_> = scores
        .iter()
        .enumerate()
        .filter(|(_, score)| score.is_finite())
        .map(|(index, &score)| SimilarityMatch { index, score })
        .collect();
    result.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap()
            .then(a.index.cmp(&b.index))
    });
    result.truncate(k);
    result
}

#[test]
fn exhaustive_ties_preserve_scalar_batch_and_index_bits_against_quadratic_midranks() {
    for dimensions in 0..=4 {
        let count = 3_usize.pow(dimensions as u32);
        let candidates = Array2::from_shape_fn((count, dimensions), |(row, column)| {
            ((row / 3_usize.pow(column as u32)) % 3) as f64 - 1.0
        });
        let index = SimilarityIndex::new(candidates.clone(), MEASURE);
        let many = index.scores_many(&candidates, None);
        let many_top = index.top_k_many(&candidates, 5, None);
        for (query_index, query) in candidates.rows().into_iter().enumerate() {
            let query = query.to_owned();
            let expected: Vec<_> = candidates
                .rows()
                .into_iter()
                .map(|row| {
                    let expected = reference(query.as_slice().unwrap(), row.as_slice().unwrap());
                    assert_score(
                        spearman_rho(query.as_slice().unwrap(), row.as_slice().unwrap()),
                        expected,
                    );
                    expected
                })
                .collect();
            assert_scores(
                &batch_similarity(&query, &candidates, MEASURE, None),
                &expected,
            );
            assert_scores(&index.scores(&query, None), &expected);
            assert_scores(many.row(query_index).as_slice().unwrap(), &expected);
            assert_eq!(index.top_k(&query, 5, None), ranked(&expected, 5));
            assert_eq!(
                top_k_similarity(&query, &candidates, 5, MEASURE, None),
                ranked(&expected, 5)
            );
            assert_eq!(many_top[query_index], ranked(&expected, 5));
        }
    }
}

#[test]
fn extreme_finite_scales_signed_zero_and_invalid_rows_preserve_rank_semantics() {
    let tiny = f64::from_bits(1);
    let query = array![-3.0, -1.0, -0.0, 0.0, 1.0, 1.0, 3.0];
    let base = array![3.0, 0.0, -2.0, -2.0, 1.0, 0.0, -1.0];
    let mut candidates = Array2::from_shape_fn((8, query.len()), |(row, column)| {
        let value = base[column];
        match row {
            0 => value,
            1 => value * tiny,
            2 => value * f64::MIN_POSITIVE,
            3 => value * (f64::MAX / 4.0),
            4 => -value,
            5 => 7.0,
            _ => value,
        }
    });
    candidates[(6, 3)] = f64::NAN;
    candidates[(7, 5)] = f64::INFINITY;
    let index = SimilarityIndex::new(candidates.clone(), MEASURE);
    for scale in [tiny, f64::MIN_POSITIVE, 1.0, f64::MAX / 4.0] {
        let query = query.mapv(|value| value * scale);
        let expected: Vec<_> = candidates
            .rows()
            .into_iter()
            .map(|row| reference(query.as_slice().unwrap(), row.as_slice().unwrap()))
            .collect();
        assert_scores(&index.scores(&query, None), &expected);
        assert_scores(
            &batch_similarity(&query, &candidates, MEASURE, None),
            &expected,
        );
        assert_eq!(
            index.top_k(&query, usize::MAX, None),
            ranked(&expected, usize::MAX)
        );
        assert!(expected[5..].iter().all(|value| value.is_nan()));
        assert!(expected[..4]
            .iter()
            .all(|value| value.to_bits() == expected[0].to_bits()));
    }
}

#[test]
fn transformed_corpus_preserves_nontrivial_logical_strides_and_query_layouts() {
    let candidates = Array2::from_shape_fn((7, 37), |(row, column)| {
        ((column * (row + 3) + column * column + row * 7) % 19) as f64 - 9.0
    });
    let query = Array1::from_iter((0..37).map(|i| ((i * 7 + i * i) % 13) as f64 - 6.0));
    let expected: Vec<_> = candidates
        .rows()
        .into_iter()
        .map(|row| reference(query.as_slice().unwrap(), row.as_slice().unwrap()))
        .collect();
    let mut padded = Array2::from_elem((14, 74), f64::NAN);
    for ((row, column), &value) in candidates.indexed_iter() {
        padded[(2 * row, 2 * column)] = value;
    }
    let strided = padded.slice_move(s![..;2, ..;2]);
    let reversed =
        Array2::from_shape_fn((7, 37), |(row, column)| candidates[(6 - row, 36 - column)])
            .slice_move(s![..;-1, ..;-1]);
    let column_major =
        Array2::from_shape_fn((37, 7), |(column, row)| candidates[(row, column)]).reversed_axes();
    let strided_query =
        Array1::from_iter(query.iter().flat_map(|&value| [value, f64::NAN])).slice_move(s![..;2]);
    let reversed_query = Array1::from_iter(query.iter().rev().copied()).slice_move(s![..;-1]);
    for corpus in [candidates, strided, reversed, column_major] {
        let index = SimilarityIndex::new(corpus, MEASURE);
        for query in [&query, &strided_query, &reversed_query] {
            assert_scores(&index.scores(query, None), &expected);
            assert_eq!(index.top_k(query, 4, None), ranked(&expected, 4));
        }
    }
}

#[test]
fn prepared_rank_ties_undefined_queries_and_original_indices_are_stable() {
    let query = array![3.0_f64, 0.0, 1.0, 1.0, 2.0, 4.0];
    let candidates = Array2::from_shape_fn((6, query.len()), |(row, column)| match row {
        0 => 2.0 * query[column] + 5.0,
        1 => -query[column],
        2 => 7.0,
        3 => query[column].powi(3),
        4 => {
            if column == 2 {
                f64::NEG_INFINITY
            } else {
                query[column]
            }
        }
        _ => query[column],
    });
    let index = SimilarityIndex::new(candidates.clone(), MEASURE);
    let expected: Vec<_> = candidates
        .rows()
        .into_iter()
        .map(|row| reference(query.as_slice().unwrap(), row.as_slice().unwrap()))
        .collect();
    for threads in [1, 3] {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                assert_scores(&index.scores(&query, Some(99)), &expected);
                for k in [0, 1, 2, 4, usize::MAX] {
                    assert_eq!(index.top_k(&query, k, Some(0)), ranked(&expected, k));
                }
            });
    }
    assert_eq!(
        index
            .top_k(&query, 3, None)
            .iter()
            .map(|entry| entry.index)
            .collect::<Vec<_>>(),
        [0, 3, 5]
    );
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut contaminated = query.clone();
        contaminated[5] = invalid;
        assert!(index
            .scores(&contaminated, None)
            .iter()
            .all(|score| score.is_nan()));
        assert!(index.top_k(&contaminated, 6, None).is_empty());
        assert!(score_similarity(&contaminated, &query, MEASURE, None).is_nan());
    }
    assert!(index
        .scores(&Array1::from_elem(6, 3.0), None)
        .iter()
        .all(|score| score.is_nan()));
}

#[test]
fn empty_singleton_and_wrong_shapes_keep_existing_contracts() {
    let empty = SimilarityIndex::new(Array2::zeros((0, 3)), MEASURE);
    assert_eq!(empty.dimensions(), 3);
    assert!(empty.scores(&array![1.0, 2.0, 3.0], None).is_empty());
    assert!(empty.top_k(&array![1.0, 2.0, 3.0], 5, None).is_empty());
    assert!(std::panic::catch_unwind(|| empty.top_k(&array![1.0, 2.0], 0, None)).is_err());
    assert!(std::panic::catch_unwind(|| spearman_rho(&[], &[1.0])).is_err());
    for dimensions in [0, 1] {
        let index = SimilarityIndex::new(Array2::zeros((3, dimensions)), MEASURE);
        let query = Array1::zeros(dimensions);
        assert_scores(&index.scores(&query, None), &[f64::NAN; 3]);
        assert!(index.top_k(&query, 3, None).is_empty());
        assert!(index
            .top_k_many(&Array2::zeros((2, dimensions)), 3, None)
            .iter()
            .all(Vec::is_empty));
        assert!(index
            .scores_many(&Array2::zeros((2, dimensions)), None)
            .iter()
            .all(|value| value.is_nan()));
    }
}
