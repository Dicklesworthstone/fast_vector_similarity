use fast_vector_similarity::{
    CandidateSelection, CosineLshError, CosineLshIndex, SearchError, SearchOptions,
    SimilarityIndex, SimilarityMatch, SimilarityMeasure,
};
use ndarray::{array, s, Array1, Array2, ShapeBuilder};

fn cosine(rows: Array2<f64>) -> SimilarityIndex {
    SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity)
}

fn snapshot(index: &SimilarityIndex) -> Vec<u8> {
    let mut bytes = Vec::new();
    index.write_to(&mut bytes).unwrap();
    bytes
}

fn restored(rows: Array2<f64>) -> SimilarityIndex {
    SimilarityIndex::read_from(snapshot(&cosine(rows)).as_slice()).unwrap()
}

fn fixture(rows: usize, dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions), |(r, c)| {
        ((r * 17 + c * c + r * c * 3) % 43) as f64 - 21.0
    })
}

fn same_matches(actual: &[Vec<SimilarityMatch>], expected: &[Vec<SimilarityMatch>]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!((actual.index, actual.score.to_bits()), (expected.index, expected.score.to_bits()));
        }
    }
}

// Independent filtered-ranking reference: retrieve the complete angular
// shortlist first, combine all eligibility constraints, then use exact search.
fn expected_filtered(
    lookup: &CosineLshIndex, exact: &SimilarityIndex, queries: &Array2<f64>,
    k: usize, probes: usize, options: &[SearchOptions<'_>], exclusions: &[Option<usize>],
) -> Vec<Vec<SimilarityMatch>> {
    queries.rows().into_iter().enumerate().map(|(row, query)| {
        let query = query.to_owned();
        let option = options[row];
        let shortlist = lookup.candidates(&query, probes).unwrap();
        let selected = CandidateSelection::new(exact.len(), shortlist.indices().iter().copied().filter(|&id| {
            option.exclude_index != Some(id) && exclusions[row] != Some(id)
                && option.selection.map_or(true, |ids| ids.indices().binary_search(&id).is_ok())
        })).unwrap();
        exact.top_k_filtered(&query, k, None, SearchOptions {
            selection: Some(&selected), min_score: option.min_score, exclude_index: None,
        }).unwrap()
    }).collect()
}

fn expected_graph(
    lookup: &CosineLshIndex, exact: &SimilarityIndex, rows: &Array2<f64>,
    k: usize, probes: usize, minimum: Option<f64>,
) -> Vec<Vec<SimilarityMatch>> {
    let pairs = exact.pairwise_similarity(Some(0));
    rows.rows().into_iter().enumerate().map(|(row, query)| {
        let candidates = lookup.candidates(&query.to_owned(), probes).unwrap();
        let mut matches: Vec<_> = candidates.indices().iter().copied().filter(|&candidate| candidate != row)
            .filter_map(|candidate| {
                let score = pairs[(row, candidate)];
                (score.is_finite() && minimum.map_or(true, |minimum| score >= minimum))
                    .then_some(SimilarityMatch { index: candidate, score })
            }).collect();
        matches.sort_unstable_by(|a, b| b.score.partial_cmp(&a.score).unwrap().then_with(|| a.index.cmp(&b.index)));
        matches.truncate(k);
        matches
    }).collect()
}

#[test]
fn restored_prepared_queries_preserve_raw_shortlists_and_exact_score_bits() {
    let tiny = f64::from_bits(1);
    let rows = array![
        [f64::MAX, f64::MAX / 2.0, -f64::MAX, 1.0],
        [tiny, 2.0 * tiny, -tiny, 0.0],
        [1.0, -2.0, 3.0, -4.0], [1.0, -2.0, 3.0, -4.0],
        [0.0, 0.0, 0.0, 0.0], [f64::NAN, 1.0, 2.0, 3.0],
        [-1.0, 2.0, -3.0, 4.0],
    ];
    let lookup = CosineLshIndex::from_index(&cosine(rows.clone()), 3, 4, 57).unwrap();
    let queries = rows.slice(s![..;-1, ..]).to_owned();
    for prepared in [cosine(queries.clone()), restored(queries.clone())] {
        let before = snapshot(&prepared);
        for probes in [1, 5, 16] {
            assert_eq!(lookup.candidates_index(&prepared, probes).unwrap(),
                       lookup.candidates_many(&queries, probes).unwrap());
            for k in [0, 1, 4, usize::MAX] {
                let exclusions = [Some(6), None, Some(4), Some(3), Some(2), Some(1), Some(0)];
                let expected = lookup.top_k_many(&queries, k, probes, Some(-0.25), Some(&exclusions)).unwrap();
                let actual = lookup.top_k_index(&prepared, k, probes, Some(-0.25), Some(&exclusions)).unwrap();
                same_matches(&actual, &expected);
            }
        }
        assert_eq!(snapshot(&prepared), before);
    }
}

#[test]
fn prepared_filters_combine_metadata_thresholds_and_both_exclusions_before_ranking() {
    let rows = fixture(41, 11);
    let queries = rows.slice(s![2..27;3, ..]).to_owned();
    let prepared = restored(queries.clone());
    let exact = cosine(rows);
    let lookup = CosineLshIndex::from_index(&exact, 4, 5, 71).unwrap();
    let even = CandidateSelection::new(exact.len(), (0..exact.len()).step_by(2)).unwrap();
    let odd = CandidateSelection::new(exact.len(), (1..exact.len()).step_by(2)).unwrap();
    let none = CandidateSelection::new(exact.len(), []).unwrap();
    let exclusions: Vec<_> = (0..queries.nrows()).map(|row| Some(2 + row * 3)).collect();
    let common = SearchOptions { selection: Some(&even), min_score: Some(-0.3), exclude_index: Some(0) };
    let separate: Vec<_> = (0..queries.nrows()).map(|row| SearchOptions {
        selection: match row % 4 { 0 => Some(&even), 1 => Some(&odd), 2 => Some(&none), _ => None },
        min_score: Some(-0.5 + row as f64 / 10.0),
        exclude_index: Some(row),
    }).collect();
    for probes in [1, 7, 32] {
        for k in [0, 1, 7, usize::MAX] {
            let shared_options = vec![common; queries.nrows()];
            let expected = expected_filtered(&lookup, &exact, &queries, k, probes, &shared_options, &exclusions);
            same_matches(&lookup.top_k_index_filtered(&prepared, k, probes, common, Some(&exclusions)).unwrap(), &expected);
            let expected = expected_filtered(&lookup, &exact, &queries, k, probes, &separate, &exclusions);
            same_matches(&lookup.top_k_index_with_options(&prepared, k, probes, &separate, Some(&exclusions)).unwrap(), &expected);
        }
    }
}

#[test]
fn approximate_neighbor_graph_excludes_only_self_and_exhaustive_probes_match_exact() {
    let tiny = f64::from_bits(1);
    let rows = array![
        [1.0, 0.0], [f64::MAX, 0.0], [tiny, 0.0], [-tiny, 0.0],
        [0.0, 1.0], [0.0, 0.0], [f64::NAN, 1.0],
    ];
    let exact = cosine(rows.clone());
    let lookup = CosineLshIndex::from_index(&exact, 3, 3, 28).unwrap();
    for probes in [1, 3, 8] {
        for k in [0, 1, 5, usize::MAX] {
            for minimum in [None, Some(0.0), Some(1.0), Some(1.1)] {
                let expected = expected_graph(&lookup, &exact, &rows, k, probes, minimum);
                let actual = lookup.pairwise_top_k(k, probes, minimum).unwrap();
                same_matches(&actual, &expected);
                for (row, neighbors) in actual.iter().enumerate() {
                    assert!(neighbors.iter().all(|entry| entry.index != row));
                }
                if probes == 8 {
                    let expected = exact.pairwise_top_k(k, Some(0), minimum).unwrap();
                    same_matches(&actual, &expected);
                }
            }
        }
    }
    let graph = lookup.pairwise_top_k(6, 8, Some(1.0)).unwrap();
    assert_eq!(graph[0].iter().map(|entry| entry.index).collect::<Vec<_>>(), [1, 2]);
    assert_eq!(graph[1].iter().map(|entry| entry.index).collect::<Vec<_>>(), [0, 2]);
    assert!(graph[5].is_empty() && graph[6].is_empty());
}

#[test]
fn graph_uses_canonical_pairwise_bits_at_unequal_norm_threshold_boundaries() {
    let rows = fixture(31, 7);
    for corpus in [rows.clone(), rows.t().to_owned().reversed_axes(), rows.slice_move(s![..;-1, ..;-1])] {
        let exact = cosine(corpus.clone());
        let lookup = CosineLshIndex::from_index(&exact, 2, 4, 51).unwrap();
        let directed = exact.scores_index(&exact, None).unwrap();
        let canonical = exact.pairwise_similarity(Some(0));
        // Real-number cosine is symmetric, but sequential divisions by unequal
        // norms need not commute in floating point. Pick an actual boundary
        // where the old independently directed graph would drop an edge that
        // the canonical pairwise graph includes at its exact threshold.
        let (upper, lower) = (0..corpus.nrows()).flat_map(|upper| (0..upper).map(move |lower| (upper, lower)))
            .find(|&(upper, lower)| canonical[(upper, lower)] > directed[(upper, lower)])
            .expect("fixture must exercise asymmetric rounding from unequal norms");
        let threshold = canonical[(upper, lower)];
        let expected = exact.pairwise_top_k(usize::MAX, Some(0), Some(threshold)).unwrap();
        assert!(expected[upper].iter().any(|entry| entry.index == lower && entry.score.to_bits() == threshold.to_bits()));
        same_matches(&lookup.pairwise_top_k(usize::MAX, 16, Some(threshold)).unwrap(), &expected);
        for probes in [1, 5, 16] {
            for k in [1, 9, usize::MAX] {
                let expected = expected_graph(&lookup, &exact, &corpus, k, probes, None);
                same_matches(&lookup.pairwise_top_k(k, probes, None).unwrap(), &expected);
            }
        }
        let mut saved = Vec::new();
        lookup.write_to(&mut saved).unwrap();
        let restored = CosineLshIndex::read_from(saved.as_slice()).unwrap();
        same_matches(&restored.pairwise_top_k(usize::MAX, 16, Some(threshold)).unwrap(), &expected);
        // Prepared external queries still retain the directed search contract.
        same_matches(&lookup.top_k_index(&exact, 8, 16, None, None).unwrap(),
            &lookup.top_k_many(&corpus, 8, 16, None, None).unwrap());
    }
}

#[test]
fn prepared_layouts_and_worker_counts_preserve_shortlists_and_rankings() {
    let rows = fixture(91, 13).slice_move(s![..;-1, ..;-1]);
    let queries = Array2::from_shape_fn((17, 13).f(), |(r, c)| rows[(r * 4, c)])
        .slice_move(s![..;-2, ..]);
    let lookup = CosineLshIndex::from_index(&cosine(rows), 4, 7, 88).unwrap();
    let prepared = cosine(queries.clone());
    let expected_candidates = lookup.candidates_many(&queries, 24).unwrap();
    let expected_matches = lookup.top_k_many(&queries, 14, 24, None, None).unwrap();
    for workers in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
        pool.install(|| {
            assert_eq!(lookup.candidates_index(&prepared, 24).unwrap(), expected_candidates);
            same_matches(&lookup.top_k_index(&prepared, 14, 24, None, None).unwrap(), &expected_matches);
        });
    }
}

#[test]
fn prepared_query_validation_covers_empty_results_and_every_filter() {
    let exact = cosine(array![[1.0, 0.0], [0.0, 1.0]]);
    let lookup = CosineLshIndex::from_index(&exact, 2, 3, 9).unwrap();
    let query = cosine(array![[1.0, 0.0]]);
    let wrong_measure = SimilarityIndex::new(Array2::zeros((0, 2)), SimilarityMeasure::PearsonCorrelation);
    let wrong_dimensions = cosine(Array2::zeros((0, 3)));
    let wrong_selection = CandidateSelection::new(3, []).unwrap();
    for k in [0, 1] {
        assert!(matches!(lookup.top_k_index(&wrong_measure, k, 1, None, None),
            Err(CosineLshError::Search(SearchError::IndexMeasureMismatch { .. }))));
        assert!(matches!(lookup.top_k_index(&wrong_dimensions, k, 1, None, None),
            Err(CosineLshError::Search(SearchError::QueryDimensionMismatch { .. }))));
        assert!(matches!(lookup.top_k_index(&query, k, 9, None, None),
            Err(CosineLshError::InvalidProbeCount { .. })));
        assert!(matches!(lookup.top_k_index(&query, k, 1, Some(f64::INFINITY), None),
            Err(CosineLshError::Search(SearchError::InvalidMinScore))));
        assert!(matches!(lookup.top_k_index(&query, k, 1, None, Some(&[])),
            Err(CosineLshError::Search(SearchError::ExclusionCountMismatch { .. }))));
        assert!(matches!(lookup.top_k_index(&query, k, 1, None, Some(&[Some(2)])),
            Err(CosineLshError::Search(SearchError::ExcludedIndexOutOfBounds { .. }))));
        assert!(matches!(lookup.top_k_index_filtered(&query, k, 1,
            SearchOptions { selection: Some(&wrong_selection), ..SearchOptions::default() }, None),
            Err(CosineLshError::Search(SearchError::SelectionCorpusMismatch { .. }))));
        assert!(matches!(lookup.top_k_index_with_options(&query, k, 1, &[], None),
            Err(CosineLshError::Search(SearchError::QueryOptionsCountMismatch { .. }))));
        assert!(matches!(lookup.top_k_index_with_options(&query, k, 1,
            &[SearchOptions { exclude_index: Some(2), ..SearchOptions::default() }], None),
            Err(CosineLshError::Search(SearchError::ExcludedIndexOutOfBounds { .. }))));
        assert!(matches!(lookup.pairwise_top_k(k, 0, None), Err(CosineLshError::InvalidProbeCount { .. })));
        assert!(matches!(lookup.pairwise_top_k(k, 1, Some(f64::NAN)),
            Err(CosineLshError::Search(SearchError::InvalidMinScore))));
    }
    assert!(matches!(lookup.candidates_index(&wrong_measure, 1),
        Err(CosineLshError::Search(SearchError::IndexMeasureMismatch { .. }))));
    assert!(matches!(lookup.candidates_index(&wrong_dimensions, 1),
        Err(CosineLshError::Search(SearchError::QueryDimensionMismatch { .. }))));
    let empty_queries = cosine(Array2::zeros((0, 2)));
    assert!(lookup.top_k_index_with_options(&empty_queries, 0, 1, &[], Some(&[])).unwrap().is_empty());
    assert!(matches!(lookup.top_k_index_with_options(&empty_queries, 0, 1, &[SearchOptions::default()], None),
        Err(CosineLshError::Search(SearchError::QueryOptionsCountMismatch { .. }))));
}

#[test]
fn empty_corpora_zero_width_and_singletons_preserve_output_shape() {
    for shape in [(0, 0), (0, 5), (3, 0), (3, 5)] {
        let queries = cosine(Array2::zeros((4, shape.1)));
        let lookup = CosineLshIndex::from_index(&cosine(Array2::zeros(shape)), 2, 2, 1).unwrap();
        assert_eq!(lookup.top_k_index(&queries, 10, 4, None, None).unwrap(), vec![vec![]; 4]);
        assert_eq!(lookup.candidates_index(&queries, 4).unwrap(),
                   vec![CandidateSelection::new(shape.0, []).unwrap(); 4]);
        assert_eq!(lookup.pairwise_top_k(10, 4, None).unwrap(), vec![vec![]; shape.0]);
    }
    let singleton = CosineLshIndex::from_index(&cosine(array![[1.0, 2.0]]), 1, 1, 0).unwrap();
    assert_eq!(singleton.pairwise_top_k(usize::MAX, 2, None).unwrap(), vec![vec![]]);
    let query = restored(Array1::from_vec(vec![1.0, 2.0]).insert_axis(ndarray::Axis(0)));
    assert_eq!(singleton.top_k_index(&query, 1, 2, None, None).unwrap()[0][0].index, 0);
}
