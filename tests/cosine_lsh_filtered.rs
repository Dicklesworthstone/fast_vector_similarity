use fast_vector_similarity::{
    CandidateSelection, CosineLshError, CosineLshIndex, SearchError, SearchOptions,
    SimilarityIndex, SimilarityMatch, SimilarityMeasure,
};
use ndarray::{array, s, Array1, Array2, ShapeBuilder};
use rand::{rngs::StdRng, Rng, SeedableRng};

fn fixture() -> (Array2<f64>, SimilarityIndex, CosineLshIndex) {
    let mut rng = StdRng::seed_from_u64(8495);
    let mut rows = Array2::from_shape_fn((79, 11), |_| rng.gen_range(-1.0..1.0));
    let duplicate = rows.row(4).to_owned();
    rows.row_mut(5).assign(&duplicate);
    rows.row_mut(77).fill(0.0);
    rows.row_mut(78).fill(f64::NAN);
    let exact = SimilarityIndex::new(rows.clone(), SimilarityMeasure::CosineSimilarity);
    let angular = CosineLshIndex::from_index(&exact, 3, 6, 91).unwrap();
    (rows, exact, angular)
}

fn oracle(
    exact: &SimilarityIndex, angular: &CosineLshIndex, query: &Array1<f64>, k: usize,
    probes: usize, options: SearchOptions<'_>, query_exclusion: Option<usize>,
) -> Vec<SimilarityMatch> {
    let retrieved = angular.candidates(query, probes).unwrap();
    let intersection = CandidateSelection::new(exact.len(), retrieved.indices().iter().copied()
        .filter(|id| options.selection.map_or(true, |selection| selection.indices().binary_search(id).is_ok()))
        .filter(|&id| Some(id) != query_exclusion)).unwrap();
    exact.top_k_filtered(query, k, None, SearchOptions {
        selection: Some(&intersection), ..options
    }).unwrap()
}

fn assert_matches(actual: &[SimilarityMatch], expected: &[SimilarityMatch]) {
    assert_eq!(actual, expected);
    assert!(actual.iter().zip(expected).all(|(a, b)| a.score.to_bits() == b.score.to_bits()));
}

#[test]
fn exhaustive_filtered_retrieval_matches_exact_with_ties_thresholds_and_invalid_rows() {
    let (rows, exact, angular) = fixture();
    let sparse = CandidateSelection::new(exact.len(), [78, 77, 4, 5, 7, 31, 31, 0]).unwrap();
    let dense = CandidateSelection::new(exact.len(), (0..exact.len()).filter(|row| row % 5 != 0)).unwrap();
    let empty = CandidateSelection::new(exact.len(), []).unwrap();
    for selection in [None, Some(&sparse), Some(&dense), Some(&empty)] {
        for query in [rows.row(4).to_owned(), rows.row(0).to_owned(), Array1::zeros(11)] {
            for (k, minimum, excluded) in [(0, None, None), (1, None, Some(4)),
                (5, Some(0.0), Some(5)), (usize::MAX, None, None), (10, Some(1.0), None),
                (10, Some(1.1), Some(77))] {
                let options = SearchOptions { selection, min_score: minimum, exclude_index: excluded };
                let expected = exact.top_k_filtered(&query, k, None, options).unwrap();
                let actual = angular.top_k_filtered(&query, k, 64, options).unwrap();
                assert_matches(&actual, &expected);
            }
        }
    }
}

#[test]
fn low_budget_filters_intersect_geometric_candidates_without_changing_probe_order() {
    let (rows, exact, angular) = fixture();
    let eligible = CandidateSelection::new(exact.len(), (0..exact.len()).filter(|row| row % 3 == 1)).unwrap();
    let options = SearchOptions { selection: Some(&eligible), min_score: None, exclude_index: Some(4) };
    for query in [rows.row(4).to_owned(), rows.row(33).to_owned()] {
        let mut previous: Vec<usize> = Vec::new();
        for probes in [1, 2, 5, 13, 32, 64] {
            let expected = oracle(&exact, &angular, &query, usize::MAX, probes, options, None);
            let actual = angular.top_k_filtered(&query, usize::MAX, probes, options).unwrap();
            assert_matches(&actual, &expected);
            assert!(actual.iter().all(|item| item.index % 3 == 1 && item.index != 4));
            assert!(previous.iter().all(|id| actual.iter().any(|item| item.index == *id)));
            previous = actual.iter().map(|item| item.index).collect();
            // Selection occurs before top-k, not by removing matches after an
            // unfiltered result has already filled the requested slots.
            let expected = oracle(&exact, &angular, &query, 3, probes, options, None);
            assert_matches(&angular.top_k_filtered(&query, 3, probes, options).unwrap(), &expected);
        }
    }
}

#[test]
fn batch_common_and_per_query_exclusions_combine_before_ranking() {
    let (rows, exact, angular) = fixture();
    let queries = rows.slice(s![2..20;3, ..]).to_owned();
    let eligible = CandidateSelection::new(exact.len(), (0..exact.len()).filter(|row| row % 2 == 0 || *row == 5)).unwrap();
    let options = SearchOptions { selection: Some(&eligible), min_score: Some(-0.5), exclude_index: Some(4) };
    let exclusions = [Some(2), Some(5), None, Some(4), Some(14), Some(78)];
    for probes in [1, 7, 64] {
        for k in [0, 1, 20, usize::MAX] {
            let actual = angular.top_k_many_filtered(&queries, k, probes, options, Some(&exclusions)).unwrap();
            for (row, matches) in actual.iter().enumerate() {
                let expected = oracle(&exact, &angular, &queries.row(row).to_owned(), k, probes, options, exclusions[row]);
                assert_matches(matches, &expected);
                assert!(matches.iter().all(|item| item.index != 4 && Some(item.index) != exclusions[row]));
            }
        }
    }
    let one_query = queries.slice(s![..1, ..]).to_owned();
    assert_matches(&angular.top_k_many_filtered(&one_query, 10, 64, options, Some(&exclusions[..1])).unwrap()[0],
        &oracle(&exact, &angular, &one_query.row(0).to_owned(), 10, 64, options, exclusions[0]));
}

#[test]
fn separate_query_options_preserve_layout_order_and_parallel_determinism() {
    let (rows, exact, angular) = fixture();
    let mut queries = Array2::from_shape_fn((6, 11).f(), |(r, c)| rows[(r * 7, c)]);
    queries.row_mut(1).fill(0.0);
    queries = queries.slice_move(s![..;-1, ..;-1]);
    let sparse = CandidateSelection::new(exact.len(), [0, 4, 5, 20, 78]).unwrap();
    let dense = CandidateSelection::new(exact.len(), (0..exact.len()).rev()).unwrap();
    let empty = CandidateSelection::new(exact.len(), []).unwrap();
    let options = [
        SearchOptions { selection: Some(&sparse), min_score: None, exclude_index: Some(4) },
        SearchOptions { selection: Some(&empty), ..SearchOptions::default() },
        SearchOptions { selection: None, min_score: Some(0.1), exclude_index: Some(5) },
        SearchOptions { selection: Some(&dense), min_score: Some(1.1), exclude_index: None },
        SearchOptions::default(),
        SearchOptions { selection: Some(&dense), min_score: Some(-0.9), exclude_index: Some(0) },
    ];
    let exclusions = [Some(5), None, Some(7), Some(77), Some(0), None];
    for probes in [1, 9, 64] {
        let expected: Vec<_> = (0..queries.nrows()).map(|row| {
            oracle(&exact, &angular, &queries.row(row).to_owned(), 8, probes, options[row], exclusions[row])
        }).collect();
        for workers in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
            let actual = pool.install(|| angular.top_k_many_with_options(&queries, 8, probes, &options, Some(&exclusions))).unwrap();
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.iter().zip(&expected) { assert_matches(actual, expected); }
        }
    }
}

#[test]
fn all_invalid_filters_are_rejected_before_zero_work_early_returns() {
    let (rows, _, angular) = fixture();
    let query = rows.row(0).to_owned();
    let empty = CandidateSelection::new(angular.len(), []).unwrap();
    let wrong = CandidateSelection::new(angular.len() + 1, []).unwrap();
    let zero_queries = Array2::zeros((0, angular.dimensions()));
    let queries = rows.slice(s![..2, ..]).to_owned();
    for options in [
        SearchOptions { selection: Some(&wrong), ..SearchOptions::default() },
        SearchOptions { selection: Some(&empty), min_score: Some(f64::NAN), exclude_index: None },
        SearchOptions { selection: Some(&empty), min_score: None, exclude_index: Some(angular.len()) },
    ] {
        assert!(angular.top_k_filtered(&query, 0, 1, options).is_err());
        assert!(angular.top_k_many_filtered(&zero_queries, 0, 1, options, None).is_err());
        assert!(angular.top_k_many_with_options(&queries, 0, 1, &[SearchOptions::default(), options], None).is_err());
    }
    assert_eq!(angular.top_k_many_with_options(&queries, 0, 1, &[], None).unwrap_err(),
        CosineLshError::Search(SearchError::QueryOptionsCountMismatch { expected: 2, actual: 0 }));
    assert_eq!(angular.top_k_many_with_options(&zero_queries, 0, 1, &[SearchOptions::default()], None).unwrap_err(),
        CosineLshError::Search(SearchError::QueryOptionsCountMismatch { expected: 0, actual: 1 }));
    for exclusions in [&[None][..], &[None, Some(angular.len())][..]] {
        assert!(angular.top_k_many_filtered(&queries, 0, 1,
            SearchOptions { selection: Some(&empty), ..SearchOptions::default() }, Some(exclusions)).is_err());
        assert!(angular.top_k_many_with_options(&queries, 0, 1,
            &[SearchOptions::default(); 2], Some(exclusions)).is_err());
    }
    assert!(matches!(angular.top_k_filtered(&Array1::zeros(1), 0, 1, SearchOptions::default()),
        Err(CosineLshError::Search(SearchError::QueryDimensionMismatch { .. }))));
    assert!(matches!(angular.top_k_many_with_options(&zero_queries, 0, 0, &[], None),
        Err(CosineLshError::InvalidProbeCount { .. })));
    assert!(angular.top_k_many_with_options(&zero_queries, 0, 1, &[], Some(&[])).unwrap().is_empty());
}

#[test]
fn filtered_loaded_indexes_preserve_original_ids_and_score_bits() {
    let (rows, _, angular) = fixture();
    let mut saved = Vec::new();
    angular.write_to(&mut saved).unwrap();
    let restored = CosineLshIndex::read_from(saved.as_slice()).unwrap();
    let selected = CandidateSelection::new(angular.len(), [78, 77, 20, 4, 5, 1, 1]).unwrap();
    let options = SearchOptions { selection: Some(&selected), min_score: Some(-0.2), exclude_index: Some(4) };
    let queries = rows.slice(s![..8, ..]).to_owned();
    for probes in [1, 4, 64] {
        let expected = angular.top_k_many_filtered(&queries, 5, probes, options, None).unwrap();
        let actual = restored.top_k_many_filtered(&queries, 5, probes, options, None).unwrap();
        for (actual, expected) in actual.iter().zip(&expected) { assert_matches(actual, expected); }
    }
}

#[test]
fn huge_buckets_sparse_metadata_and_zero_dimension_corpora_keep_filter_semantics() {
    let exact = SimilarityIndex::new(Array2::ones((10_000, 1)), SimilarityMeasure::CosineSimilarity);
    let angular = CosineLshIndex::from_index(&exact, 4, 1, 5).unwrap();
    let selected = CandidateSelection::new(exact.len(), [9_999, 5_000, 2]).unwrap();
    let options = SearchOptions { selection: Some(&selected), min_score: Some(1.0), exclude_index: Some(2) };
    let result = angular.top_k_many_filtered(&array![[1.0], [1.0]], 5, 1, options,
        Some(&[Some(5_000), Some(9_999)])).unwrap();
    assert_eq!(result[0], vec![SimilarityMatch { index: 9_999, score: 1.0 }]);
    assert_eq!(result[1], vec![SimilarityMatch { index: 5_000, score: 1.0 }]);

    let no_width = SimilarityIndex::new(Array2::zeros((5, 0)), SimilarityMeasure::CosineSimilarity);
    let angular = CosineLshIndex::from_index(&no_width, 2, 3, 5).unwrap();
    let selected = CandidateSelection::new(5, [1, 3]).unwrap();
    let options = SearchOptions { selection: Some(&selected), ..SearchOptions::default() };
    let result = angular.top_k_many_filtered(&Array2::zeros((2, 0)), 5, 3, options, Some(&[Some(1), Some(3)])).unwrap();
    assert_eq!(result, vec![Vec::new(), Vec::new()]);
}
