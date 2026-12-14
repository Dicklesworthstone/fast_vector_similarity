//! Resident angular retrieval must reuse both independently prepared query views.

use fast_vector_similarity::{
    CandidateSelection, CosineLshError, CosineLshIndex, SearchError, SearchOptions,
    SimilarityIndex, SimilarityMatch, SimilarityMeasure,
};
use ndarray::{s, Array2, Axis};

fn fixture(dimensions: usize) -> Array2<f64> {
    let mut rows = Array2::from_shape_fn((19, dimensions), |(row, column)| {
        ((row * 17 + column * column + row * column * 3) % 67) as f64 - 33.0
    });
    let duplicate = rows.row(0).to_owned();
    rows.row_mut(1).assign(&duplicate);
    rows.row_mut(5).fill(0.0);
    rows.row_mut(8).fill(4.0);
    rows[(12, 1)] = f64::NAN;
    rows
}

fn restored(values: Array2<f64>, measure: SimilarityMeasure) -> SimilarityIndex {
    let index = SimilarityIndex::new(values, measure);
    let mut bytes = Vec::new();
    index.write_to(&mut bytes).unwrap();
    SimilarityIndex::read_from(bytes.as_slice()).unwrap()
}

fn bits(rows: &[Vec<SimilarityMatch>]) -> Vec<Vec<(usize, u64)>> {
    rows.iter().map(|row| row.iter().map(|m| (m.index, m.score.to_bits())).collect()).collect()
}

fn oracle(
    angular: &CosineLshIndex, angular_queries: &SimilarityIndex,
    scoring_queries: &SimilarityIndex, target: &SimilarityIndex,
    k: usize, probes: usize, seed: u64, options: &[SearchOptions<'_>],
    excluded: Option<&[Option<usize>]>,
) -> Vec<Vec<SimilarityMatch>> {
    let retrieved = angular.candidates_index(angular_queries, probes).unwrap();
    let selected: Vec<_> = retrieved.iter().zip(options).map(|(rows, option)| {
        CandidateSelection::new(target.len(), rows.indices().iter().copied().filter(|row| {
            option.selection.map_or(true, |ids| ids.indices().binary_search(row).is_ok())
        })).unwrap()
    }).collect();
    let filters: Vec<_> = selected.iter().zip(options).map(|(selection, option)| SearchOptions {
        selection: Some(selection), ..*option
    }).collect();
    target.top_k_index_with_options(scoring_queries, k, Some(seed), &filters, excluded).unwrap()
}

#[test]
fn every_measure_matches_raw_queries_and_the_prepared_shortlist_oracle() {
    let rows = fixture(15);
    let cosine = SimilarityMeasure::CosineSimilarity;
    let angular = CosineLshIndex::from_index(&restored(rows.clone(), cosine), 3, 3, 31).unwrap();
    let raw = rows.select(Axis(0), &[0, 5, 8, 12, 16, 18]).slice_move(s![.., ..;-1]);
    let angular_queries = restored(raw.clone(), cosine);
    let selection = CandidateSelection::new(rows.nrows(), [0, 1, 2, 3, 5, 7, 8, 10, 12, 15, 18]).unwrap();
    let option = SearchOptions {
        selection: Some(&selection), exclude_index: Some(1), min_score: Some(-0.25),
    };
    let excluded = [Some(0), None, Some(8), None, Some(10), Some(18)];
    for measure in SimilarityMeasure::ALL {
        let scoring_queries = restored(raw.clone(), measure);
        let target = restored(rows.clone(), measure);
        for probes in [1, 8] {
            for k in [0, 1, 4, 99] {
                let expected = oracle(&angular, &angular_queries, &scoring_queries, &target,
                    k, probes, 83, &vec![option; raw.nrows()], Some(&excluded));
                let prepared = angular.top_k_reranked_index(&angular_queries, &scoring_queries,
                    &target, k, probes, Some(83), option, Some(&excluded)).unwrap();
                let raw_result = angular.top_k_reranked_many_filtered(&raw, &target,
                    k, probes, Some(83), option, Some(&excluded)).unwrap();
                assert_eq!(bits(&prepared), bits(&expected), "prepared: {measure}, probes={probes}, k={k}");
                assert_eq!(bits(&prepared), bits(&raw_result), "raw: {measure}, probes={probes}, k={k}");
            }
        }
    }
}

#[test]
fn independent_query_views_and_per_query_filters_keep_their_own_semantics() {
    let rows = fixture(17);
    let angular = CosineLshIndex::from_index(
        &SimilarityIndex::new(rows.clone(), SimilarityMeasure::CosineSimilarity), 3, 3, 17,
    ).unwrap();
    let queries = rows.select(Axis(0), &[0, 5, 8, 12, 16, 18]);
    let angular_queries = restored(queries.clone(), SimilarityMeasure::CosineSimilarity);
    let mut scoring_values = queries.mapv(|value| value * value + value);
    // Distinct validity demonstrates that scoring preparation never substitutes
    // for angular preparation, or the other way around.
    scoring_values.row_mut(1).assign(&rows.row(2));
    scoring_values[(4, 2)] = f64::NAN;
    let sparse = CandidateSelection::new(rows.nrows(), [0, 1, 3, 7, 8, 10, 13, 18]).unwrap();
    let empty = CandidateSelection::new(rows.nrows(), []).unwrap();
    let options = [
        SearchOptions { selection: Some(&sparse), exclude_index: Some(0), min_score: Some(-0.2) },
        SearchOptions::default(),
        SearchOptions { selection: Some(&empty), ..Default::default() },
        SearchOptions::default(),
        SearchOptions { selection: Some(&sparse), ..Default::default() },
        SearchOptions { min_score: Some(0.1), exclude_index: Some(15), ..Default::default() },
    ];
    let excluded = [Some(1), None, Some(8), None, None, Some(18)];
    for measure in SimilarityMeasure::ALL {
        let scoring_queries = restored(scoring_values.clone(), measure);
        let target = restored(rows.clone(), measure);
        for probes in [1, 8] {
            let expected = oracle(&angular, &angular_queries, &scoring_queries, &target,
                50, probes, 97, &options, Some(&excluded));
            let actual = angular.top_k_reranked_index_with_options(&angular_queries, &scoring_queries,
                &target, 50, probes, Some(97), &options, Some(&excluded)).unwrap();
            assert_eq!(bits(&actual), bits(&expected), "{measure}, probes={probes}");
            assert!(actual[1..5].iter().all(Vec::is_empty));
        }
    }
}

#[test]
fn seeded_sampling_retains_original_candidate_ids_in_single_reordered_and_batched_queries() {
    let rows = fixture(1_031);
    let measure = SimilarityMeasure::ApproximateDistanceCorrelation;
    let angular = CosineLshIndex::from_index(
        &SimilarityIndex::new(rows.clone(), SimilarityMeasure::CosineSimilarity), 2, 2, 8,
    ).unwrap();
    let raw = rows.select(Axis(0), &[2, 7, 16]);
    let angular_queries = restored(raw.clone(), SimilarityMeasure::CosineSimilarity);
    let scoring_queries = restored(raw.clone(), measure);
    let target = restored(rows.clone(), measure);
    let selection = CandidateSelection::new(rows.nrows(), [0, 1, 3, 9, 14, 17, 18]).unwrap();
    let option = SearchOptions { selection: Some(&selection), exclude_index: Some(3), min_score: Some(0.0) };
    for seed in [17, 83] {
        let expected = oracle(&angular, &angular_queries, &scoring_queries, &target,
            4, 4, seed, &[option; 3], None);
        let actual = angular.top_k_reranked_index(&angular_queries, &scoring_queries,
            &target, 4, 4, Some(seed), option, None).unwrap();
        assert_eq!(bits(&actual), bits(&expected));
        for row in [2, 0, 1] {
            let values = raw.slice(s![row..row + 1, ..]).to_owned();
            let angular_one = restored(values.clone(), SimilarityMeasure::CosineSimilarity);
            let scoring_one = restored(values, measure);
            let single = angular.top_k_reranked_index(&angular_one, &scoring_one,
                &target, 4, 4, Some(seed), option, None).unwrap();
            assert_eq!(bits(&single), bits(&[expected[row].clone()]));
        }
    }
}

#[test]
fn empty_queries_and_zero_k_still_validate_every_schema_and_filter() {
    let rows = fixture(13);
    let cosine = SimilarityMeasure::CosineSimilarity;
    let pearson = SimilarityMeasure::PearsonCorrelation;
    let angular = CosineLshIndex::from_index(&restored(rows.clone(), cosine), 2, 3, 11).unwrap();
    let queries = restored(Array2::zeros((0, 13)), cosine);
    let scoring_queries = restored(Array2::zeros((0, 13)), pearson);
    let target = restored(rows.clone(), pearson);
    let default = SearchOptions::default();
    assert!(angular.top_k_reranked_index(&queries, &scoring_queries, &target,
        0, 1, None, default, None).unwrap().is_empty());
    assert!(angular.top_k_reranked_index_with_options(&queries, &scoring_queries, &target,
        0, 1, None, &[], None).unwrap().is_empty());
    let wrong_dimension = restored(Array2::zeros((0, 12)), cosine);
    let wrong_scoring_dimension = restored(Array2::zeros((0, 12)), pearson);
    let one_angular = restored(rows.slice(s![..1, ..]).to_owned(), cosine);
    let one_scoring = restored(rows.slice(s![..1, ..]).to_owned(), pearson);
    for (a, q) in [(&scoring_queries, &scoring_queries), (&wrong_dimension, &scoring_queries),
        (&queries, &wrong_scoring_dimension), (&queries, &queries), (&one_angular, &scoring_queries)] {
        assert!(angular.top_k_reranked_index(a, q, &target, 0, 1, None, default, None).is_err());
        assert!(angular.top_k_reranked_index_with_options(a, q, &target, 0, 1, None, &[], None).is_err());
    }
    assert_eq!(angular.top_k_reranked_index(&one_angular, &scoring_queries, &target,
        0, 1, None, default, None).unwrap_err(),
        CosineLshError::RerankQueryCountMismatch { expected: 1, actual: 0 });
    for shape in [(18, 13), (19, 12)] {
        let wrong_target = restored(Array2::zeros(shape), pearson);
        assert!(angular.top_k_reranked_index(&queries, &scoring_queries, &wrong_target,
            0, 1, None, default, None).is_err());
    }
    let wrong_selection = CandidateSelection::new(target.len() + 1, []).unwrap();
    for option in [SearchOptions { selection: Some(&wrong_selection), ..default },
        SearchOptions { exclude_index: Some(target.len()), ..default },
        SearchOptions { min_score: Some(f64::NAN), ..default },
        SearchOptions { min_score: Some(f64::INFINITY), ..default }] {
        assert!(angular.top_k_reranked_index(&queries, &scoring_queries, &target,
            0, 1, None, option, None).is_err());
        assert!(angular.top_k_reranked_index_with_options(&one_angular, &one_scoring, &target,
            0, 1, None, &[option], None).is_err());
    }
    for excluded in [vec![], vec![Some(target.len())], vec![None, None]] {
        assert!(angular.top_k_reranked_index(&one_angular, &one_scoring, &target,
            0, 1, None, default, Some(&excluded)).is_err());
        assert!(angular.top_k_reranked_index_with_options(&one_angular, &one_scoring, &target,
            0, 1, None, &[default], Some(&excluded)).is_err());
    }
    for probes in [0, 9] {
        assert!(angular.top_k_reranked_index(&queries, &scoring_queries, &target,
            0, probes, None, default, None).is_err());
        assert!(angular.top_k_reranked_index_with_options(&queries, &scoring_queries, &target,
            0, probes, None, &[], None).is_err());
    }
    assert_eq!(angular.top_k_reranked_index_with_options(&queries, &scoring_queries, &target,
        0, 1, None, &[default], None).unwrap_err(),
        CosineLshError::Search(SearchError::QueryOptionsCountMismatch { expected: 0, actual: 1 }));
}

#[test]
fn cosine_prepared_norms_keep_extreme_and_subnormal_score_bits() {
    let subnormal = f64::from_bits(1);
    let rows = Array2::from_shape_fn((4, 17), |(row, column)| match row {
        0 => (column + 1) as f64 * 1e300,
        1 => (column + 1) as f64 * subnormal,
        2 => (column % 7) as f64 - 3.0,
        _ => 0.0,
    }).slice_move(s![.., ..;-1]);
    let cosine = SimilarityMeasure::CosineSimilarity;
    let target = restored(rows.clone(), cosine);
    let angular = CosineLshIndex::from_index(&target, 2, 2, 13).unwrap();
    let query = restored(rows.clone(), cosine);
    let actual = angular.top_k_reranked_index(&query, &query, &target,
        10, 4, None, SearchOptions::default(), None).unwrap();
    let expected = angular.top_k_many(&rows, 10, 4, None, None).unwrap();
    assert_eq!(bits(&actual), bits(&expected));
}
