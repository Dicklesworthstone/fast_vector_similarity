use fast_vector_similarity::{
    batch_similarity, cosine_similarity, top_k_similarity, CosineIndex, SimilarityMatch,
    SimilarityMeasure,
};
use ndarray::{s, Array1, Array2};
use rayon::ThreadPoolBuilder;

fn assert_score_bits(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        if expected.is_nan() {
            assert!(actual.is_nan(), "row {index}: expected NaN, got {actual}");
        } else {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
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
fn repeated_queries_match_scalar_and_one_shot_scores_bit_for_bit() {
    let candidates = Array2::from_shape_fn((29, 37), |(row, col)| {
        ((col * (row + 3) + row * row + 7) % 31) as f64 - 15.0
    });
    let index = CosineIndex::new(&candidates);
    assert_eq!(index.len(), 29);
    assert_eq!(index.dimensions(), 37);
    assert!(!index.is_empty());
    for offset in 0..7 {
        let query = Array1::from_iter((0..37).map(|i| ((i * 7 + offset) % 17) as f64 - 8.0));
        let scalar: Vec<_> = candidates
            .rows()
            .into_iter()
            .map(|row| cosine_similarity(query.as_slice().unwrap(), row.as_slice().unwrap()))
            .collect();
        assert_score_bits(&index.scores(&query), &scalar);
        assert_score_bits(
            &index.scores(&query),
            &batch_similarity(
                &query,
                &candidates,
                SimilarityMeasure::CosineSimilarity,
                None,
            ),
        );
        for k in [0, 1, 3, 14, 29, 40, usize::MAX] {
            let expected = sorted_reference(&scalar, k);
            assert_eq!(index.top_k(&query, k), expected);
            assert_eq!(
                index.top_k(&query, k),
                top_k_similarity(
                    &query,
                    &candidates,
                    k,
                    SimilarityMeasure::CosineSimilarity,
                    None
                ),
            );
        }
    }
}

#[test]
fn ordinary_scores_agree_with_an_independent_dot_product() {
    let candidates = Array2::from_shape_vec(
        (4, 3),
        vec![
            3.0, 4.0, 0.0, -6.0, -8.0, 0.0, -4.0, 3.0, 0.0, 1.0, 2.0, 2.0,
        ],
    )
    .unwrap();
    let query = Array1::from(vec![3.0, 4.0, 0.0]);
    let scores = CosineIndex::new(&candidates).scores(&query);
    let expected = [1.0, -1.0, 0.0, 11.0 / 15.0];
    for (score, expected) in scores.iter().zip(expected) {
        assert!((score - expected).abs() <= 2e-15);
    }
}

#[test]
fn extreme_subnormal_and_cancelling_rows_keep_the_scalar_contract() {
    let tiny = f64::from_bits(1);
    let huge = f64::MAX / 4.0;
    let mut rows = Vec::new();
    for scale in [tiny, f64::MIN_POSITIVE, 1.0, huge] {
        rows.extend([-3.0 * scale, scale, 4.0 * scale, 2.0 * scale]);
        rows.extend([scale, -2.0 * scale, 3.0 * scale, -4.0 * scale]);
    }
    rows.extend([0.0, -0.0, 0.0, 0.0]);
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        rows.extend([1.0, 2.0, invalid, 4.0]);
    }
    let candidates = Array2::from_shape_vec((12, 4), rows).unwrap();
    let index = CosineIndex::new(&candidates);
    for scale in [tiny, f64::MIN_POSITIVE, 1.0, huge] {
        let query = Array1::from(vec![scale, -2.0 * scale, 3.0 * scale, -4.0 * scale]);
        let expected: Vec<_> = candidates
            .rows()
            .into_iter()
            .map(|row| cosine_similarity(query.as_slice().unwrap(), row.as_slice().unwrap()))
            .collect();
        assert_score_bits(&index.scores(&query), &expected);
        assert_eq!(
            index.top_k(&query, usize::MAX),
            sorted_reference(&expected, usize::MAX)
        );
    }

    let candidates = Array2::from_shape_vec((2, 3), vec![1.0, 1.0, 1.0, -1.0, -1.0, -1.0]).unwrap();
    let query = Array1::from(vec![1e16, 1.0, -1e16]);
    let index = CosineIndex::new(&candidates);
    let scores = index.scores(&query);
    let expected = 1e-16 / 6.0_f64.sqrt();
    assert!(scores[0] > 0.0 && scores[1] < 0.0);
    assert!((scores[0] / expected - 1.0).abs() < 1e-14);
    assert_eq!(index.top_k(&query, 1)[0].index, 0);
}

#[test]
fn undefined_queries_and_rows_and_exact_ties_preserve_indices() {
    let candidates = Array2::from_shape_vec(
        (8, 2),
        vec![
            2.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            f64::NAN,
            0.0,
            0.0,
            1.0,
            -1.0,
            0.0,
            3.0,
            0.0,
            0.0,
            -1.0,
        ],
    )
    .unwrap();
    let index = CosineIndex::new(&candidates);
    let query = Array1::from(vec![1.0, 0.0]);
    assert_score_bits(
        &index.scores(&query),
        &[1.0, f64::NAN, 1.0, f64::NAN, 0.0, -1.0, 1.0, 0.0],
    );
    assert_eq!(
        index
            .top_k(&query, 8)
            .iter()
            .map(|entry| entry.index)
            .collect::<Vec<_>>(),
        [0, 2, 6, 4, 7, 5]
    );
    assert_eq!(
        index
            .top_k(&query, 2)
            .iter()
            .map(|entry| entry.index)
            .collect::<Vec<_>>(),
        [0, 2]
    );
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0] {
        let query = Array1::from(vec![invalid, 0.0]);
        assert!(index.scores(&query).iter().all(|score| score.is_nan()));
        assert!(index.top_k(&query, 8).is_empty());
    }
    // Near ties must use the same arithmetic as one-shot scoring; they must not
    // be perturbed by storing unit-normalized instead of max-scaled rows.
    let close = Array2::from_shape_vec((3, 2), vec![1.0, 6e-8, 1.0, 5e-8, 1.0, 4e-8]).unwrap();
    let expected = batch_similarity(&query, &close, SimilarityMeasure::CosineSimilarity, None);
    let close_index = CosineIndex::new(&close);
    assert_score_bits(&close_index.scores(&query), &expected);
    assert_eq!(close_index.top_k(&query, 3), sorted_reference(&expected, 3));
}

#[test]
fn construction_owns_logical_rows_and_queries_support_arbitrary_layouts() {
    let mut original =
        Array2::from_shape_fn((7, 6), |(row, col)| ((col * 3 + row * 5) % 11) as f64 - 5.0);
    let query = Array1::from(vec![3.0, 0.0, 5.0, 1.0, 4.0, 2.0]);
    let expected = batch_similarity(&query, &original, SimilarityMeasure::CosineSimilarity, None);
    let index = CosineIndex::new(&original);
    let mut padded = Array2::from_elem((14, 12), f64::NAN);
    for ((i, j), &value) in original.indexed_iter() {
        padded[(2 * i, 2 * j)] = value;
    }
    let strided = padded.slice_move(s![..;2, ..;2]);
    let reversed = Array2::from_shape_fn((7, 6), |(i, j)| original[(6 - i, 5 - j)])
        .slice_move(s![..;-1, ..;-1]);
    let column_major = Array2::from_shape_fn((6, 7), |(j, i)| original[(i, j)]).reversed_axes();
    let strided_query =
        Array1::from_iter(query.iter().flat_map(|&value| [value, f64::NAN])).slice_move(s![..;2]);
    let reversed_query = Array1::from_iter(query.iter().rev().copied()).slice_move(s![..;-1]);
    for candidates in [&strided, &reversed, &column_major] {
        let index = CosineIndex::new(candidates);
        for query in [&query, &strided_query, &reversed_query] {
            assert_score_bits(&index.scores(query), &expected);
            assert_eq!(index.top_k(query, 4), sorted_reference(&expected, 4));
        }
    }
    original.fill(f64::NAN);
    assert_score_bits(&index.scores(&query), &expected);
}

#[test]
fn owned_construction_preserves_logical_rows_and_undefined_values() {
    let candidates = Array2::from_shape_vec(
        (5, 4),
        vec![
            f64::MAX, 0.0, -f64::MAX, f64::MAX,
            f64::from_bits(1), f64::from_bits(2), f64::from_bits(3), f64::from_bits(4),
            0.0, 0.0, 0.0, 0.0,
            1.0, 2.0, f64::NAN, 4.0,
            3.0, -1.0, 2.0, 4.0,
        ],
    )
    .unwrap();
    let query = Array1::from(vec![2.0, -3.0, 1.0, 4.0]);
    let expected = batch_similarity(&query, &candidates, SimilarityMeasure::CosineSimilarity, None);
    let mut padded = Array2::from_elem((10, 8), f64::INFINITY);
    for ((row, col), &value) in candidates.indexed_iter() {
        padded[(2 * row, 2 * col)] = value;
    }
    let strided = padded.slice_move(s![..;2, ..;2]);
    let reversed = Array2::from_shape_fn((5, 4), |(row, col)| candidates[(4 - row, 3 - col)])
        .slice_move(s![..;-1, ..;-1]);
    let column_major = Array2::from_shape_fn((4, 5), |(col, row)| candidates[(row, col)])
        .reversed_axes();
    for owned in [candidates, strided, reversed, column_major] {
        let index = CosineIndex::from_owned(owned);
        assert_eq!(index.len(), 5);
        assert_eq!(index.dimensions(), 4);
        assert_score_bits(&index.scores(&query), &expected);
        assert_eq!(index.top_k(&query, 5), sorted_reference(&expected, 5));
    }
    let empty = CosineIndex::from_owned(Array2::zeros((0, 7)));
    assert!(empty.is_empty());
    assert_eq!(empty.dimensions(), 7);
    assert!(empty.top_k(&Array1::ones(7), 5).is_empty());
    let zero = CosineIndex::from_owned(Array2::zeros((3, 0)));
    assert_eq!(zero.len(), 3);
    assert_eq!(zero.dimensions(), 0);
    assert!(zero.scores(&Array1::zeros(0)).iter().all(|score| score.is_nan()));
}

#[test]
fn multiple_queries_preserve_order_and_match_individual_scans() {
    let candidates = Array2::from_shape_fn((17, 8), |(row, col)| (row * 3 + col * 7) as f64 - 18.0);
    let index = CosineIndex::new(&candidates);
    let mut queries =
        Array2::from_shape_fn((6, 8), |(row, col)| ((row * 3 + col) % 7) as f64 - 3.0);
    queries.row_mut(1).fill(0.0);
    queries[(4, 7)] = f64::NAN;
    let expected: Vec<_> = queries
        .rows()
        .into_iter()
        .map(|row| index.scores(&row.to_owned()))
        .collect();
    let column_major = Array2::from_shape_fn((8, 6), |(j, i)| queries[(i, j)]).reversed_axes();
    let reversed = Array2::from_shape_fn((6, 8), |(i, j)| queries[(5 - i, 7 - j)])
        .slice_move(s![..;-1, ..;-1]);
    for layout in [&queries, &column_major, &reversed] {
        for (actual, expected) in index.scores_many(layout).iter().zip(&expected) {
            assert_score_bits(actual, expected);
        }
        for k in [0, 1, 5, 20] {
            let rankings: Vec<_> = expected
                .iter()
                .map(|scores| sorted_reference(scores, k))
                .collect();
            assert_eq!(index.top_k_many(layout, k), rankings);
        }
    }
    let single = queries.slice(s![0..1, ..]).to_owned();
    assert_score_bits(&index.scores_many(&single)[0], &expected[0]);
    assert_eq!(
        index.top_k_many(&single, 5),
        vec![sorted_reference(&expected[0], 5)]
    );
}

#[test]
fn worker_counts_and_shared_concurrent_queries_do_not_change_results() {
    let candidates = Array2::from_shape_fn((101, 31), |(row, col)| {
        ((row * 11 + col * 13 + col * col) % 41) as f64 - 20.0
    });
    let queries = Array2::from_shape_fn((9, 31), |(row, col)| {
        ((row * 5 + col * 7) % 19) as f64 - 9.0
    });
    let index = CosineIndex::new(&candidates);
    let expected_scores = index.scores_many(&queries);
    let expected_matches = index.top_k_many(&queries, 9);
    for threads in [1, 2, 4] {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                assert_eq!(index.scores_many(&queries), expected_scores);
                assert_eq!(index.top_k_many(&queries, 9), expected_matches);
                for row in 0..queries.nrows() {
                    assert_eq!(
                        index.scores(&queries.row(row).to_owned()),
                        expected_scores[row]
                    );
                    assert_eq!(
                        index.top_k(&queries.row(row).to_owned(), 9),
                        expected_matches[row]
                    );
                }
            });
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|_| scope.spawn(|| index.top_k_many(&queries, 9)))
            .collect();
        for handle in handles {
            assert_eq!(handle.join().unwrap(), expected_matches);
        }
    });
}

#[test]
fn empty_shapes_are_defined_and_dimensions_are_always_checked() {
    let index = CosineIndex::new(&Array2::zeros((0, 3)));
    assert!(index.is_empty());
    assert_eq!(index.dimensions(), 3);
    let query = Array1::ones(3);
    assert!(index.scores(&query).is_empty());
    assert!(index.top_k(&query, usize::MAX).is_empty());
    assert_eq!(
        index.scores_many(&Array2::ones((2, 3))),
        vec![Vec::<f64>::new(); 2]
    );
    assert_eq!(
        index.top_k_many(&Array2::ones((2, 3)), 5),
        vec![Vec::<SimilarityMatch>::new(); 2]
    );
    assert!(index.scores_many(&Array2::zeros((0, 3))).is_empty());
    assert!(index.top_k_many(&Array2::zeros((0, 3)), 0).is_empty());
    assert!(std::panic::catch_unwind(|| index.scores(&Array1::zeros(2))).is_err());
    assert!(std::panic::catch_unwind(|| index.top_k(&Array1::zeros(2), 0)).is_err());
    assert!(std::panic::catch_unwind(|| index.scores_many(&Array2::zeros((0, 2)))).is_err());
    assert!(std::panic::catch_unwind(|| index.top_k_many(&Array2::zeros((0, 2)), 0)).is_err());

    let index = CosineIndex::new(&Array2::zeros((4, 0)));
    assert_eq!(index.len(), 4);
    assert_eq!(index.dimensions(), 0);
    assert!(index
        .scores(&Array1::zeros(0))
        .iter()
        .all(|score| score.is_nan()));
    assert!(index.top_k(&Array1::zeros(0), 4).is_empty());
    let scores = index.scores_many(&Array2::zeros((2, 0)));
    assert_eq!(scores.len(), 2);
    assert!(scores
        .iter()
        .all(|row| row.len() == 4 && row.iter().all(|score| score.is_nan())));
    assert_eq!(
        index.top_k_many(&Array2::zeros((2, 0)), 4),
        vec![Vec::<SimilarityMatch>::new(); 2]
    );
}
