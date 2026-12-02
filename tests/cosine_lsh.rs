use fast_vector_similarity::{
    CandidateSelection, CosineLshError, CosineLshIndex, SearchError, SearchOptions, SimilarityIndex,
    SimilarityMeasure,
};
use ndarray::{array, s, Array1, Array2, ShapeBuilder};
use rand::{rngs::StdRng, Rng, SeedableRng};

fn cosine(rows: Array2<f64>) -> SimilarityIndex {
    SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity)
}

#[test]
fn exhaustive_single_bit_probes_match_exact_with_invalid_rows_ties_and_filters() {
    let tiny = f64::from_bits(1);
    let rows = array![
        [f64::MAX, 0.0], [1.0, 0.0], [tiny, 0.0], [-tiny, 0.0], [0.0, f64::MAX],
        [0.0, 0.0], [f64::NAN, 1.0], [1.0, f64::INFINITY],
    ];
    let exact = cosine(rows);
    let angular = CosineLshIndex::from_index(&exact, 6, 1, 780).unwrap();
    assert_eq!((angular.len(), angular.dimensions(), angular.tables(), angular.bits(), angular.seed()), (8, 2, 6, 1, 780));
    let query = array![tiny, 0.0];
    assert_eq!(angular.candidates(&query, 2).unwrap().indices(), &[0, 1, 2, 3, 4]);
    for (k, min_score, exclude_index) in [(0, None, None), (2, Some(1.0), Some(1)), (usize::MAX, Some(0.0), Some(2)), (8, None, Some(6)), (8, Some(1.1), None)] {
        let expected = exact.top_k_filtered(&query, k, None, SearchOptions { selection: None, min_score, exclude_index }).unwrap();
        assert_eq!(angular.top_k(&query, k, 2, min_score, exclude_index).unwrap(), expected);
    }
    for invalid in [array![0., 0.], array![f64::NAN, 1.], array![1., f64::NEG_INFINITY]] {
        assert!(angular.candidates(&invalid, 2).unwrap().is_empty());
        assert!(angular.top_k(&invalid, 4, 2, None, None).unwrap().is_empty());
    }
}

#[test]
fn probes_and_tables_expand_seeded_shortlists_and_reranking_matches_exact_filter() {
    let mut rng = StdRng::seed_from_u64(54321);
    let rows = Array2::from_shape_fn((320, 16), |_| rng.gen_range(-1.0..1.0));
    let query = rows.row(17).to_owned();
    let exact = cosine(rows);
    let one = CosineLshIndex::from_index(&exact, 1, 9, 4).unwrap();
    let angular = CosineLshIndex::from_index(&exact, 5, 9, 4).unwrap();
    let replay = CosineLshIndex::from_index(&exact, 5, 9, 4).unwrap();
    let changed = CosineLshIndex::from_index(&exact, 5, 9, 99).unwrap();
    let mut last = angular.candidates(&query, 1).unwrap();
    assert!(last.indices().contains(&17));
    assert_ne!(last, changed.candidates(&query, 1).unwrap());
    assert!(one.candidates(&query, 1).unwrap().indices().iter().all(|id| last.indices().contains(id)));
    let first_len = last.len();
    for probes in 2..=10 {
        let next = angular.candidates(&query, probes).unwrap();
        assert_eq!(next.corpus_len(), 320);
        assert!(next.indices().windows(2).all(|pair| pair[0] < pair[1]));
        assert!(last.indices().iter().all(|id| next.indices().contains(id)));
        assert_eq!(next, replay.candidates(&query, probes).unwrap());
        let expected = exact.top_k_filtered(&query, 12, None, SearchOptions { selection: Some(&next), min_score: Some(0.15), exclude_index: Some(17) }).unwrap();
        assert_eq!(angular.top_k(&query, 12, probes, Some(0.15), Some(17)).unwrap(), expected);
        last = next;
    }
    assert!(last.len() > first_len && last.len() < 320);
}

#[test]
fn logical_array_layouts_and_batched_shortlists_agree_with_individual_queries() {
    let mut rng = StdRng::seed_from_u64(543);
    let rows = Array2::from_shape_fn((45, 9).f(), |_| rng.gen_range(-1.0..1.0))
        .slice_move(s![..;-1, ..;-1]);
    let queries = rows.clone().slice_move(s![2..30;3, ..]);
    let standard = Array2::from_shape_vec(rows.dim(), rows.iter().copied().collect()).unwrap();
    let angular = CosineLshIndex::from_index(&cosine(rows), 3, 64, 15).unwrap();
    let standard = CosineLshIndex::from_index(&cosine(standard), 3, 64, 15).unwrap();
    let batched = angular.candidates_many(&queries, 65).unwrap();
    assert_eq!(batched, standard.candidates_many(&queries, 65).unwrap());
    for (i, row) in queries.rows().into_iter().enumerate() {
        assert_eq!(batched[i], angular.candidates(&row.to_owned(), 65).unwrap());
        assert!(batched[i].indices().contains(&(2+i*3)));
    }
}

#[test]
fn validates_parameters_dimensions_and_filters_even_for_empty_results() {
    let empty = cosine(Array2::zeros((0, 3)));
    assert!(matches!(CosineLshIndex::from_index(&empty, 0, 1, 0), Err(CosineLshError::InvalidTableCount(0))));
    assert!(matches!(CosineLshIndex::from_index(&empty, usize::MAX, 1, 0), Err(CosineLshError::InvalidTableCount(_))));
    assert!(matches!(CosineLshIndex::from_index(&empty, 1, 65, 0), Err(CosineLshError::InvalidBitCount(65))));
    assert!(matches!(CosineLshIndex::from_index(&empty, 1, 0, 0), Err(CosineLshError::InvalidBitCount(0))));
    assert!(matches!(CosineLshIndex::from_index(&cosine(Array2::zeros((0, 2049))), 64, 64, 0), Err(CosineLshError::TooManyCoefficients)));
    let other = SimilarityIndex::new(Array2::zeros((0, 2)), SimilarityMeasure::SpearmanRho);
    assert!(matches!(CosineLshIndex::from_index(&other, 1, 1, 0), Err(CosineLshError::RequiresCosine(SimilarityMeasure::SpearmanRho))));

    let angular = CosineLshIndex::from_index(&empty, 1, 5, 0).unwrap();
    assert!(angular.is_empty());
    let query = array![1., 0., 1.];
    assert_eq!(angular.candidates(&query, 1).unwrap(), CandidateSelection::new(0, []).unwrap());
    assert!(matches!(angular.top_k(&query, 0, 0, None, None), Err(CosineLshError::InvalidProbeCount { .. })));
    assert_eq!(angular.max_probes_per_table(), 32);
    assert!(angular.candidates(&query, 32).unwrap().is_empty());
    assert!(matches!(angular.candidates(&query, 33), Err(CosineLshError::InvalidProbeCount { probes: 33, maximum: 32 })));
    assert!(matches!(angular.top_k(&query, 0, 1, Some(f64::INFINITY), None), Err(CosineLshError::Search(SearchError::InvalidMinScore))));
    assert!(matches!(angular.top_k(&query, 0, 1, None, Some(0)), Err(CosineLshError::Search(SearchError::ExcludedIndexOutOfBounds { .. }))));
    assert!(matches!(angular.candidates_many(&Array2::zeros((0, 2)), 1), Err(CosineLshError::Search(SearchError::QueryDimensionMismatch { .. }))));
    assert!(matches!(angular.candidates_many(&Array2::zeros((0, 3)), 0), Err(CosineLshError::InvalidProbeCount { .. })));
    assert!(angular.candidates_many(&Array2::zeros((0, 3)), 1).unwrap().is_empty());

    let no_width = CosineLshIndex::from_index(&cosine(Array2::zeros((3, 0))), 2, 4, 8).unwrap();
    let none = CandidateSelection::new(3, []).unwrap();
    assert_eq!(no_width.candidates(&Array1::zeros(0), 2).unwrap(), none);
    assert_eq!(no_width.candidates_many(&Array2::zeros((2, 0)), 5).unwrap(), vec![none; 2]);
}

#[test]
fn multibit_probes_exhaust_hash_spaces_and_match_exact_rankings() {
    let mut rng = StdRng::seed_from_u64(76423);
    let mut rows = Array2::from_shape_fn((83, 12), |_| rng.gen_range(-1.0..1.0));
    let query = rows.row(17).to_owned();
    rows.row_mut(80).assign(&query);
    rows.row_mut(81).fill(0.0);
    rows.row_mut(82).fill(f64::NAN);
    let exact = cosine(rows);
    for bits in [2, 4, 8] {
        let angular = CosineLshIndex::from_index(&exact, 1, bits, 43).unwrap();
        let maximum = angular.max_probes_per_table();
        assert_eq!(maximum, 1 << bits);
        let mut previous = angular.candidates(&query, 1).unwrap();
        for probes in 2..=maximum {
            let next = angular.candidates(&query, probes).unwrap();
            assert!(previous.indices().iter().all(|id| next.indices().binary_search(id).is_ok()));
            previous = next;
        }
        assert_eq!(previous.indices(), &(0..81).collect::<Vec<_>>());
        if bits == 8 {
            // The old one-bit-only budget misses valid rows. Multi-bit probes
            // make exhaustive retrieval possible without changing the index.
            assert!(angular.candidates(&query, bits + 1).unwrap().len() < previous.len());
        }
        for (k, minimum, excluded) in [(0, None, None), (5, None, Some(17)),
            (usize::MAX, Some(0.0), Some(80)), (83, Some(1.1), None)] {
            let expected = exact.top_k_filtered(&query, k, None, SearchOptions {
                selection: None, min_score: minimum, exclude_index: excluded,
            }).unwrap();
            assert_eq!(angular.top_k(&query, k, maximum, minimum, excluded).unwrap(), expected);
        }
    }
}

#[test]
fn multibit_probe_limits_are_bounded_for_wide_signatures() {
    let empty = cosine(Array2::zeros((0, 2)));
    let query = array![1., 0.];
    for bits in [1, 15, 16, 17, 31, 32, 63, 64] {
        let angular = CosineLshIndex::from_index(&empty, 1, bits, 8).unwrap();
        let expected = 1 << bits.min(16);
        assert_eq!(angular.max_probes_per_table(), expected);
        assert!(angular.candidates(&query, expected).unwrap().is_empty());
        assert!(matches!(angular.candidates(&query, expected + 1),
            Err(CosineLshError::InvalidProbeCount { probes, maximum })
            if probes == expected + 1 && maximum == expected));
        assert!(matches!(angular.top_k(&query, 0, usize::MAX, None, None),
            Err(CosineLshError::InvalidProbeCount { .. })));
        assert!(matches!(angular.candidates_many(&Array2::zeros((0, 2)), expected + 1),
            Err(CosineLshError::InvalidProbeCount { .. })));
    }
}
