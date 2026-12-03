//! Fused reranking must match the existing materialized-shortlist pipeline.

use fast_vector_similarity::{
    CandidateSelection, CosineLshError, CosineLshIndex, SearchError, SearchOptions,
    SimilarityIndex, SimilarityMatch, SimilarityMeasure,
};
use ndarray::{array, s, Array1, Array2, ShapeBuilder};

fn fixture(rows: usize, dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions), |(r, c)| {
        ((r * 17 + c * c + r * c * 3) % 43) as f64 - 21.0
    })
}

fn angular(rows: Array2<f64>) -> CosineLshIndex {
    CosineLshIndex::from_index(&SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity), 3, 4, 51).unwrap()
}

fn same(actual: &[SimilarityMatch], expected: &[SimilarityMatch]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!((actual.index, actual.score.to_bits()), (expected.index, expected.score.to_bits()));
    }
}

fn same_rows(actual: &[Vec<SimilarityMatch>], expected: &[Vec<SimilarityMatch>]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) { same(actual, expected); }
}

fn materialized(
    lookup: &CosineLshIndex, target: &SimilarityIndex, query: &Array1<f64>,
    k: usize, probes: usize, seed: Option<u64>, options: SearchOptions<'_>,
    query_exclusion: Option<usize>,
) -> Vec<SimilarityMatch> {
    let shortlist = lookup.candidates(query, probes).unwrap();
    let eligible = CandidateSelection::new(target.len(), shortlist.indices().iter().copied().filter(|&row| {
        Some(row) != options.exclude_index && Some(row) != query_exclusion
            && options.selection.map_or(true, |selected| selected.indices().binary_search(&row).is_ok())
    })).unwrap();
    target.top_k_filtered(query, k, seed, SearchOptions {
        selection: Some(&eligible), min_score: options.min_score, exclude_index: None,
    }).unwrap()
}

#[test]
fn all_nine_measures_match_materialized_shortlists_and_target_threshold_bits() {
    let mut rows = fixture(19, 13);
    rows.row_mut(0).fill(0.0);
    rows.row_mut(1).fill(3.0);
    let duplicate = rows.row(2).to_owned();
    rows.row_mut(3).assign(&duplicate);
    let lookup = angular(rows.clone());
    let queries = [rows.row(2).to_owned(), rows.row(7).to_owned(), Array1::zeros(13)];
    for measure in SimilarityMeasure::ALL {
        let target = SimilarityIndex::new(rows.clone(), measure);
        let mut before = Vec::new();
        target.write_to(&mut before).unwrap();
        for probes in [1, 5, 16] {
            for k in [4, usize::MAX] {
                for query in &queries {
                    let expected = materialized(&lookup, &target, query, k, probes, Some(107), SearchOptions::default(), None);
                    let actual = lookup.top_k_reranked(query, &target, k, probes, Some(107), None, None).unwrap();
                    same(&actual, &expected);
                    if measure == SimilarityMeasure::CosineSimilarity {
                        same(&actual, &lookup.top_k(query, k, probes, None, None).unwrap());
                    }
                }
            }
        }
        // Use a real target score as an inclusive boundary; it need not be a
        // cosine threshold, and seeded JSD must reuse the original row stream.
        let query = &queries[0];
        let all = materialized(&lookup, &target, query, usize::MAX, 16, Some(107), SearchOptions::default(), None);
        let boundary = all.get(2).expect("fixture has at least three finite eligible scores");
        let options = SearchOptions { min_score: Some(boundary.score), ..SearchOptions::default() };
        let expected = materialized(&lookup, &target, query, usize::MAX, 16, Some(107), options, None);
        let actual = lookup.top_k_reranked_filtered(query, &target, usize::MAX, 16, Some(107), options).unwrap();
        same(&actual, &expected);
        assert!(actual.iter().any(|entry| entry.index == boundary.index && entry.score.to_bits() == boundary.score.to_bits()));
        let mut after = Vec::new();
        target.write_to(&mut after).unwrap();
        assert_eq!(after, before, "reranking mutated prepared {measure} state");
    }
}

#[test]
fn shared_and_per_query_filters_combine_both_exclusions_before_target_ranking() {
    let rows = fixture(23, 11);
    let lookup = angular(rows.clone());
    let queries = Array2::from_shape_fn((4, 11), |(r, c)| rows[([2, 5, 11, 18][r], c)]);
    let sparse = CandidateSelection::new(23, [0, 2, 5, 7, 11, 18, 22]).unwrap();
    let empty = CandidateSelection::new(23, []).unwrap();
    let options = [
        SearchOptions { selection: Some(&sparse), exclude_index: Some(2), min_score: Some(-0.1) },
        SearchOptions { selection: None, exclude_index: Some(5), min_score: Some(0.0) },
        SearchOptions { selection: Some(&empty), min_score: None, exclude_index: Some(11) },
        SearchOptions { selection: Some(&sparse), exclude_index: Some(22), min_score: None },
    ];
    let excluded = [Some(7), Some(2), Some(18), Some(11)];
    let shared = SearchOptions { selection: Some(&sparse), exclude_index: Some(0), min_score: Some(0.0) };
    for measure in SimilarityMeasure::ALL {
        let target = SimilarityIndex::new(rows.clone(), measure);
        for probes in [2, 16] {
            for k in [0, 5, usize::MAX] {
                let expected: Vec<_> = (0..4).map(|row| materialized(
                    &lookup, &target, &queries.row(row).to_owned(), k, probes, Some(41), options[row], excluded[row],
                )).collect();
                same_rows(&lookup.top_k_reranked_many_with_options(
                    &queries, &target, k, probes, Some(41), &options, Some(&excluded),
                ).unwrap(), &expected);
                let expected: Vec<_> = (0..4).map(|row| materialized(
                    &lookup, &target, &queries.row(row).to_owned(), k, probes, Some(41), shared, excluded[row],
                )).collect();
                same_rows(&lookup.top_k_reranked_many_filtered(
                    &queries, &target, k, probes, Some(41), shared, Some(&excluded),
                ).unwrap(), &expected);
            }
        }
        let expected: Vec<_> = (0..4).map(|row| materialized(
            &lookup, &target, &queries.row(row).to_owned(), 5, 16, Some(41),
            SearchOptions { min_score: Some(0.0), ..SearchOptions::default() }, excluded[row],
        )).collect();
        same_rows(&lookup.top_k_reranked_many(&queries, &target, 5, 16, Some(41), Some(0.0), Some(&excluded)).unwrap(), &expected);
    }
}

#[test]
fn workers_strides_and_restored_metric_indexes_preserve_reranked_results() {
    let rows = fixture(31, 9).slice_move(s![..;-1, ..;-1]);
    let lookup = angular(rows.clone());
    let mut saved = Vec::new();
    lookup.write_to(&mut saved).unwrap();
    let lookup = CosineLshIndex::read_from(saved.as_slice()).unwrap();
    let queries = Array2::from_shape_fn((4, 9).f(), |(r, c)| rows[(r * 5, c)])
        .slice_move(s![..;-1, ..]);
    let pools: Vec<_> = [1, 3].into_iter().map(|workers| {
        rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap()
    }).collect();
    for measure in [SimilarityMeasure::CosineSimilarity, SimilarityMeasure::SpearmanRho,
                    SimilarityMeasure::JensenShannonDependencyMeasure] {
        let target = SimilarityIndex::new(rows.clone(), measure);
        let mut saved = Vec::new();
        target.write_to(&mut saved).unwrap();
        let target = SimilarityIndex::read_from(saved.as_slice()).unwrap();
        let expected: Vec<_> = queries.rows().into_iter().map(|query| materialized(
            &lookup, &target, &query.to_owned(), 9, 7, Some(91), SearchOptions::default(), None,
        )).collect();
        for pool in &pools {
            pool.install(|| {
                same_rows(&lookup.top_k_reranked_many(&queries, &target, 9, 7, Some(91), None, None).unwrap(), &expected);
                for (row, query) in queries.rows().into_iter().enumerate() {
                    same(&lookup.top_k_reranked(&query.to_owned(), &target, 9, 7, Some(91), None, None).unwrap(), &expected[row]);
                }
            });
        }
    }
}

#[test]
fn above_cap_sampled_distance_keeps_original_row_streams_and_query_regrouping() {
    const DIMENSIONS: usize = 1201; // Exceeds the actual 1000-observation sample cap.
    let rows = Array2::from_shape_fn((7, DIMENSIONS), |(r, c)| {
        ((r + 3) as f64 * (c + 1) as f64 * 0.013).sin()
            + (c % 47) as f64 * 0.02 + ((c as f64 * 0.17) + r as f64 * 2.0).sin()
    });
    let lookup = CosineLshIndex::from_index(&SimilarityIndex::new(rows.clone(), SimilarityMeasure::CosineSimilarity), 2, 2, 8).unwrap();
    let target = SimilarityIndex::new(rows.clone(), SimilarityMeasure::ApproximateDistanceCorrelation);
    let queries = Array2::from_shape_fn((2, DIMENSIONS), |(r, c)| rows[([2, 6][r], c)]);
    let selected = CandidateSelection::new(7, [0, 1, 4, 5, 6]).unwrap();
    let options = SearchOptions { selection: Some(&selected), exclude_index: Some(1), min_score: None };
    let excluded = [Some(6), Some(0)];
    let mut seed_results = Vec::new();
    for seed in [13, 99] {
        let expected: Vec<_> = (0..2).map(|row| materialized(
            &lookup, &target, &queries.row(row).to_owned(), 7, 4, Some(seed), options, excluded[row],
        )).collect();
        let actual = lookup.top_k_reranked_many_filtered(&queries, &target, 7, 4, Some(seed), options, Some(&excluded)).unwrap();
        same_rows(&actual, &expected);
        seed_results.push(actual);
        let reversed = queries.clone().slice_move(s![..;-1, ..]);
        let reordered = lookup.top_k_reranked_many_filtered(&reversed, &target, 7, 4, Some(seed), options,
            Some(&[excluded[1], excluded[0]])).unwrap();
        same(&reordered[0], &expected[1]);
        same(&reordered[1], &expected[0]);
        for row in 0..2 {
            let single = queries.slice(s![row..row + 1, ..]).to_owned();
            let actual = lookup.top_k_reranked_many_filtered(&single, &target, 7, 4, Some(seed), options,
                Some(&[excluded[row]])).unwrap();
            same(&actual[0], &expected[row]);
        }
    }
    assert!(seed_results[0].iter().zip(&seed_results[1]).any(|(first_query, second_query)| {
        first_query.iter().any(|first| second_query.iter().any(|second| {
            first.index == second.index && first.score.to_bits() != second.score.to_bits()
        }))
    }), "fixture must exercise genuinely sampled target scores");
}

#[test]
fn angular_and_target_undefined_states_apply_to_their_own_stage() {
    let rows = array![[0., 0., 0.], [2., 2., 2.], [1., 2., 3.], [3., 2., 1.], [f64::NAN, 0., 1.]];
    let lookup = angular(rows.clone());
    let distance = SimilarityIndex::new(rows.clone(), SimilarityMeasure::DistanceCorrelation);
    let zero = array![0., 0., 0.];
    // Distance correlation scores a constant vector as finite zero, but the
    // angular query has no direction and therefore has no eligible shortlist.
    assert!(!distance.top_k(&zero, 5, None).is_empty());
    assert!(lookup.top_k_reranked(&zero, &distance, 5, 16, None, None, None).unwrap().is_empty());
    let query = array![1., 2., 3.];
    assert!(distance.top_k(&query, 5, None).iter().any(|entry| entry.index == 0));
    let actual = lookup.top_k_reranked(&query, &distance, 5, 16, None, None, None).unwrap();
    same(&actual, &materialized(&lookup, &distance, &query, 5, 16, None, SearchOptions::default(), None));
    assert!(!actual.iter().any(|entry| entry.index == 0 || entry.index == 4));
    let constant = array![2., 2., 2.];
    let actual = lookup.top_k_reranked(&constant, &distance, 5, 16, None, None, None).unwrap();
    assert_eq!(actual.iter().map(|entry| entry.index).collect::<Vec<_>>(), [1, 2, 3]);
    assert!(actual.iter().all(|entry| entry.score == 0.0));
    let pearson = SimilarityIndex::new(rows, SimilarityMeasure::PearsonCorrelation);
    assert!(!lookup.candidates(&constant, 16).unwrap().is_empty());
    assert!(lookup.top_k_reranked(&constant, &pearson, 5, 16, None, None, None).unwrap().is_empty());
    let actual = lookup.top_k_reranked(&query, &pearson, 5, 16, None, None, None).unwrap();
    assert!(actual.iter().all(|entry| entry.index != 1));
    same(&actual, &materialized(&lookup, &pearson, &query, 5, 16, None, SearchOptions::default(), None));
}

#[test]
fn schema_filter_and_exclusion_checks_apply_to_zero_k_and_empty_results() {
    for rows in [Array2::zeros((0, 3)), Array2::zeros((3, 3)), fixture(3, 3)] {
        let lookup = angular(rows.clone());
        let n = rows.nrows();
        let target = SimilarityIndex::new(rows, SimilarityMeasure::SpearmanRho);
        let query = array![1., 2., 3.];
        let queries = array![[1., 2., 3.], [3., 2., 1.]];
        let no_queries = Array2::zeros((0, 3));
        let empty = CandidateSelection::new(n, []).unwrap();
        let empty_options = SearchOptions { selection: Some(&empty), ..SearchOptions::default() };
        let wrong_selection = CandidateSelection::new(n + 1, []).unwrap();
        let wrong_rows = SimilarityIndex::new(Array2::zeros((n + 1, 3)), SimilarityMeasure::SpearmanRho);
        let wrong_dimensions = SimilarityIndex::new(Array2::zeros((n, 4)), SimilarityMeasure::SpearmanRho);
        for k in [0, 5] {
            assert!(lookup.top_k_reranked_filtered(&query, &target, k, 1, Some(1), empty_options).unwrap().is_empty());
            assert!(lookup.top_k_reranked_many(&no_queries, &target, k, 1, Some(1), None, Some(&[])).unwrap().is_empty());
            assert!(lookup.top_k_reranked_many_with_options(&no_queries, &target, k, 1, Some(1), &[], Some(&[])).unwrap().is_empty());
            assert!(matches!(lookup.top_k_reranked(&query, &wrong_rows, k, 1, None, None, None),
                Err(CosineLshError::RerankRowCountMismatch { .. })));
            assert!(matches!(lookup.top_k_reranked_many(&no_queries, &wrong_rows, k, 1, None, None, None),
                Err(CosineLshError::RerankRowCountMismatch { .. })));
            assert!(matches!(lookup.top_k_reranked(&query, &wrong_dimensions, k, 1, None, None, None),
                Err(CosineLshError::Search(SearchError::QueryDimensionMismatch { .. }))));
            assert!(lookup.top_k_reranked(&array![1.], &target, k, 1, None, None, None).is_err());
            for probes in [0, 17] {
                assert!(matches!(lookup.top_k_reranked(&query, &target, k, probes, None, None, None),
                    Err(CosineLshError::InvalidProbeCount { .. })));
            }
            for options in [
                SearchOptions { min_score: Some(f64::NAN), ..empty_options },
                SearchOptions { exclude_index: Some(n), ..empty_options },
                SearchOptions { selection: Some(&wrong_selection), ..SearchOptions::default() },
            ] {
                assert!(lookup.top_k_reranked_filtered(&query, &target, k, 1, None, options).is_err());
                assert!(lookup.top_k_reranked_many_filtered(&queries, &target, k, 1, None, options, None).is_err());
                assert!(lookup.top_k_reranked_many_with_options(&queries, &target, k, 1, None,
                    &[SearchOptions::default(), options], None).is_err());
            }
            assert!(matches!(lookup.top_k_reranked_many_filtered(&queries, &target, k, 1, None, empty_options, Some(&[])),
                Err(CosineLshError::Search(SearchError::ExclusionCountMismatch { .. }))));
            assert!(matches!(lookup.top_k_reranked_many_filtered(&queries, &target, k, 1, None, empty_options, Some(&[None, Some(n)])),
                Err(CosineLshError::Search(SearchError::ExcludedIndexOutOfBounds { .. }))));
            assert!(matches!(lookup.top_k_reranked_many_with_options(&queries, &target, k, 1, None, &[empty_options], None),
                Err(CosineLshError::Search(SearchError::QueryOptionsCountMismatch { .. }))));
            assert!(lookup.top_k_reranked_many_with_options(&queries, &target, k, 1, None,
                &[empty_options, empty_options], Some(&[None])).is_err());
        }
    }
}
