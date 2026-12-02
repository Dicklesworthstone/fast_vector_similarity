//! Streaming bucket-union ranking must preserve the materialized-shortlist contract.
use fast_vector_similarity::{
    CandidateSelection, CosineLshIndex, SearchOptions, SimilarityIndex,
    SimilarityMatch, SimilarityMeasure,
};
use ndarray::{array, s, Array1, Array2, ShapeBuilder};

fn cosine(rows: Array2<f64>) -> SimilarityIndex {
    SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity)
}

fn fixture(rows: usize, dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions), |(r, c)| {
        ((r * 17 + c * c + r * c * 3) % 43) as f64 - 21.0
    })
}

fn same(actual: &[SimilarityMatch], expected: &[SimilarityMatch]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert_eq!((a.index, a.score.to_bits()), (b.index, b.score.to_bits()));
    }
}

fn materialized_oracle(
    exact: &SimilarityIndex, angular: &CosineLshIndex, query: &Array1<f64>,
    k: usize, probes: usize, options: SearchOptions<'_>, query_exclusion: Option<usize>,
) -> Vec<SimilarityMatch> {
    let retrieved = angular.candidates(query, probes).unwrap();
    let eligible = CandidateSelection::new(exact.len(), retrieved.indices().iter().copied()
        .filter(|id| options.selection.map_or(true, |allowed| allowed.indices().binary_search(id).is_ok()))
        .filter(|&id| Some(id) != query_exclusion)).unwrap();
    exact.top_k_filtered(query, k, None, SearchOptions {
        selection: Some(&eligible), ..options
    }).unwrap()
}

#[test]
fn duplicate_heavy_buckets_deduplicate_table_postings_before_ranking() {
    const ROWS: usize = 4_099;
    const POSITIVE: usize = 3_073;
    let rows = Array2::from_shape_fn((ROWS, 1), |(r, _)| if r < POSITIVE { 1.0 } else { -1.0 });
    let exact = cosine(rows);
    let angular = CosineLshIndex::from_index(&exact, 16, 1, 77).unwrap();
    let selected = CandidateSelection::new(ROWS, (0..ROWS).step_by(3)).unwrap();
    let options = SearchOptions { selection: Some(&selected), exclude_index: Some(0), min_score: Some(1.0) };
    let queries = array![[1.0], [-1.0], [0.0]];
    let prepared = cosine(queries.clone());
    let exclusions = [Some(3), Some(POSITIVE), None];
    for probes in [1, 2] {
        let candidates = angular.candidates(&array![1.0], probes).unwrap();
        assert_eq!(candidates.len(), if probes == 1 { POSITIVE } else { ROWS });
        assert!(candidates.indices().windows(2).all(|pair| pair[0] < pair[1]));
        let expected: Vec<_> = (0..queries.nrows()).map(|row| materialized_oracle(
            &exact, &angular, &queries.row(row).to_owned(), 7, probes, options, exclusions[row],
        )).collect();
        for actual in [
            angular.top_k_many_filtered(&queries, 7, probes, options, Some(&exclusions)).unwrap(),
            angular.top_k_index_filtered(&prepared, 7, probes, options, Some(&exclusions)).unwrap(),
        ] {
            for (actual, expected) in actual.iter().zip(&expected) { same(actual, expected); }
        }
        // More than 1024 candidates also exercises multiple bounded scoring
        // blocks on the single-query parallel path.
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let top = pool.install(|| angular.top_k(&array![1.0], 7, probes, Some(1.0), Some(0))).unwrap();
        assert_eq!(top.iter().map(|item| item.index).collect::<Vec<_>>(), (1..8).collect::<Vec<_>>());
        assert!(top.iter().all(|item| item.score.to_bits() == 1.0_f64.to_bits()));
        let graph = angular.pairwise_top_k_rows(7, probes, Some(1.0), 0..3).unwrap();
        for (row, neighbors) in graph.iter().enumerate() {
            assert_eq!(neighbors.iter().map(|item| item.index).collect::<Vec<_>>(),
                (0..POSITIVE).filter(|&id| id != row).take(7).collect::<Vec<_>>());
        }
    }
}

#[test]
fn overlapping_probed_buckets_match_materialized_filters_for_raw_and_prepared_batches() {
    let mut rows = fixture(127, 11);
    let duplicate = rows.row(4).to_owned();
    for row in 119..125 { rows.row_mut(row).assign(&duplicate); }
    rows.row_mut(125).fill(0.0);
    rows.row_mut(126).fill(f64::NAN);
    let exact = cosine(rows.clone());
    let angular = CosineLshIndex::from_index(&exact, 8, 5, 93).unwrap();
    let queries = Array2::from_shape_fn((4, 11).f(), |(r, c)| rows[([4, 30, 125, 119][r], c)])
        .slice_move(s![..;-1, ..]);
    let prepared = cosine(queries.clone());
    let sparse = CandidateSelection::new(exact.len(), [0, 4, 17, 119, 121, 125, 126]).unwrap();
    let dense = CandidateSelection::new(exact.len(), (0..exact.len()).filter(|id| id % 4 != 0)).unwrap();
    let empty = CandidateSelection::new(exact.len(), []).unwrap();
    let options = [
        SearchOptions { selection: Some(&sparse), exclude_index: Some(4), min_score: None },
        SearchOptions { selection: Some(&empty), ..SearchOptions::default() },
        SearchOptions { selection: Some(&dense), exclude_index: Some(17), min_score: Some(-0.2) },
        SearchOptions { selection: None, exclude_index: Some(119), min_score: Some(0.0) },
    ];
    let exclusions = [Some(119), None, Some(30), Some(4)];
    for probes in [1, 6, 32] {
        for k in [0, 1, 7, usize::MAX] {
            let expected: Vec<_> = (0..queries.nrows()).map(|row| materialized_oracle(
                &exact, &angular, &queries.row(row).to_owned(), k, probes, options[row], exclusions[row],
            )).collect();
            for workers in [1, 3] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
                pool.install(|| {
                    for actual in [
                        angular.top_k_many_with_options(&queries, k, probes, &options, Some(&exclusions)).unwrap(),
                        angular.top_k_index_with_options(&prepared, k, probes, &options, Some(&exclusions)).unwrap(),
                    ] {
                        for (actual, expected) in actual.iter().zip(&expected) { same(actual, expected); }
                    }
                    let expected = materialized_oracle(&exact, &angular, &queries.row(0).to_owned(),
                        k, probes, options[0], None);
                    same(&angular.top_k_filtered(&queries.row(0).to_owned(), k, probes, options[0]).unwrap(), &expected);
                });
            }
        }
    }
}

#[test]
fn merged_graph_candidates_preserve_canonical_bits_and_inclusive_thresholds() {
    let rows = fixture(31, 7);
    let exact = cosine(rows.clone());
    let angular = CosineLshIndex::from_index(&exact, 8, 4, 51).unwrap();
    let directed = exact.scores_index(&exact, None).unwrap();
    let canonical = exact.pairwise_similarity(Some(0));
    let (upper, lower) = (0..rows.nrows()).flat_map(|r| (0..r).map(move |c| (r, c)))
        .find(|&(r, c)| canonical[(r, c)] > directed[(r, c)])
        .expect("fixture exercises canonical division-order rounding");
    let boundary = canonical[(upper, lower)];
    for probes in [1, 7, 16] {
        let candidates = angular.candidates_many(&rows, probes).unwrap();
        for minimum in [None, Some(boundary)] {
            let expected: Vec<Vec<_>> = (0..rows.nrows()).map(|row| {
                let mut matches: Vec<_> = candidates[row].indices().iter().copied()
                    .filter(|&id| id != row)
                    .filter_map(|id| {
                        let score = canonical[(row, id)];
                        (score.is_finite() && minimum.map_or(true, |value| score >= value))
                            .then_some(SimilarityMatch { index: id, score })
                    }).collect();
                matches.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.index.cmp(&b.index)));
                matches.truncate(9);
                matches
            }).collect();
            for workers in [1, 3] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
                let actual = pool.install(|| angular.pairwise_top_k(9, probes, minimum)).unwrap();
                for (actual, expected) in actual.iter().zip(&expected) { same(actual, expected); }
            }
            let batches = angular.pairwise_top_k_batches(9, probes, minimum, 4, 5..29).unwrap();
            let actual: Vec<_> = batches.flat_map(|batch| batch.unwrap().1).collect();
            for (actual, expected) in actual.iter().zip(&expected[5..29]) { same(actual, expected); }
        }
    }
    let boundary_neighbors = angular.pairwise_top_k_rows(usize::MAX, 16, Some(boundary), upper..upper + 1).unwrap();
    assert!(boundary_neighbors[0].iter().any(|item| item.index == lower && item.score.to_bits() == boundary.to_bits()));
}

#[test]
fn empty_unions_zero_k_and_invalid_queries_keep_validation_semantics() {
    for rows in [Array2::zeros((0, 3)), Array2::zeros((3, 3))] {
        let exact = cosine(rows);
        let angular = CosineLshIndex::from_index(&exact, 4, 3, 17).unwrap();
        let query = array![1.0, 0.0, 0.0];
        let queries = array![[1.0, 0.0, 0.0]];
        let prepared = cosine(queries.clone());
        for k in [0, 7] {
            assert!(angular.top_k(&query, k, 1, None, None).unwrap().is_empty());
            assert_eq!(angular.top_k_many(&queries, k, 1, None, None).unwrap(), vec![Vec::new()]);
            assert_eq!(angular.top_k_index(&prepared, k, 1, None, None).unwrap(), vec![Vec::new()]);
            assert!(angular.top_k(&query, k, 0, None, None).is_err());
            assert!(angular.top_k(&query, k, 1, Some(f64::NAN), None).is_err());
            assert!(angular.top_k(&array![1.0], k, 1, None, None).is_err());
            assert!(angular.top_k_index(&prepared, k, 1, None, Some(&[])).is_err());
        }
    }
}
