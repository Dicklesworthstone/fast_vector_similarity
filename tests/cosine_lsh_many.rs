use fast_vector_similarity::{
    CosineLshError, CosineLshIndex, SearchError, SimilarityIndex, SimilarityMeasure,
};
use ndarray::{array, s, Array2, ShapeBuilder};
use rand::{rngs::StdRng, Rng, SeedableRng};

fn index(rows: Array2<f64>, bits: usize) -> CosineLshIndex {
    let corpus = SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity);
    CosineLshIndex::from_index(&corpus, 3, bits, 731).unwrap()
}

#[test]
fn batches_match_single_queries_with_ties_extremes_and_per_query_exclusions() {
    let tiny = f64::from_bits(1);
    let rows = array![
        [1., 0., 0.], [f64::MAX, 0., 0.], [tiny, 0., 0.], [-tiny, 0., 0.],
        [0., 1., 0.], [1., 1., 1.], [0., 0., 0.], [f64::NAN, 1., 0.],
    ];
    let queries = rows.slice(s![..;-1, ..]).to_owned();
    let excluded: Vec<_> = (0..queries.nrows()).map(|i| Some(queries.nrows() - 1 - i)).collect();
    let lookup = index(rows, 4);
    for probes in [1, 5, 9, 16] {
        for k in [0, 1, 4, usize::MAX] {
            for minimum in [None, Some(0.), Some(1.), Some(1.1)] {
                let actual = lookup.top_k_many(&queries, k, probes, minimum, Some(&excluded)).unwrap();
                let expected: Vec<_> = queries.rows().into_iter().zip(&excluded)
                    .map(|(q, &excluded)| lookup.top_k(&q.to_owned(), k, probes, minimum, excluded).unwrap())
                    .collect();
                assert_eq!(actual, expected);
            }
        }
    }
    let matches = lookup.top_k_many(&array![[1., 0., 0.]], 8, 16, Some(1.), Some(&[Some(1)])).unwrap();
    assert_eq!(matches[0].iter().map(|m| m.index).collect::<Vec<_>>(), vec![0, 2]);
}

#[test]
fn logical_layouts_query_order_and_worker_counts_preserve_score_bits() {
    let mut rng = StdRng::seed_from_u64(418);
    let rows = Array2::from_shape_fn((180, 11), |_| rng.gen_range(-1.0..1.0));
    let queries = Array2::from_shape_fn((26, 11).f(), |(i, j)| rows[(i * 5, j)])
        .slice_move(s![..;-2, ..;-1]);
    let lookup = index(rows.slice_move(s![.., ..;-1]), 7);
    let exclusions: Vec<_> = (0..queries.nrows()).map(|i| Some((25 - 2 * i) * 5)).collect();
    let expected: Vec<_> = queries.rows().into_iter().zip(&exclusions)
        .map(|(q, &excluded)| lookup.top_k(&q.to_owned(), 17, 32, Some(-0.2), excluded).unwrap())
        .collect();
    for workers in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
        let actual = pool.install(|| lookup.top_k_many(&queries, 17, 32, Some(-0.2), Some(&exclusions))).unwrap();
        for (actual, expected) in actual.iter().zip(&expected) {
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.iter().zip(expected) {
                assert_eq!((actual.index, actual.score.to_bits()), (expected.index, expected.score.to_bits()));
            }
        }
    }
}

#[test]
fn batch_validation_precedes_zero_k_and_empty_batch_shortcuts() {
    let lookup = index(array![[1., 0.], [0., 1.]], 4);
    let query = array![[1., 0.]];
    for k in [0, 1] {
        assert!(matches!(lookup.top_k_many(&query, k, 0, None, None),
            Err(CosineLshError::InvalidProbeCount { .. })));
        assert!(matches!(lookup.top_k_many(&query, k, 1, Some(f64::NAN), None),
            Err(CosineLshError::Search(SearchError::InvalidMinScore))));
        assert!(matches!(lookup.top_k_many(&query, k, 1, None, Some(&[])),
            Err(CosineLshError::Search(SearchError::ExclusionCountMismatch { .. }))));
        assert!(matches!(lookup.top_k_many(&query, k, 1, None, Some(&[Some(2)])),
            Err(CosineLshError::Search(SearchError::ExcludedIndexOutOfBounds { .. }))));
        assert!(matches!(lookup.top_k_many(&Array2::zeros((0, 3)), k, 1, None, None),
            Err(CosineLshError::Search(SearchError::QueryDimensionMismatch { .. }))));
    }
    let empty = Array2::zeros((0, 2));
    assert!(matches!(lookup.top_k_many(&empty, 0, 1, None, Some(&[None])),
        Err(CosineLshError::Search(SearchError::ExclusionCountMismatch { .. }))));
    assert!(lookup.top_k_many(&empty, 0, 1, None, Some(&[])).unwrap().is_empty());
    assert_eq!(lookup.top_k_many(&query, 0, 1, None, None).unwrap(), vec![vec![]]);
}

#[test]
fn empty_corpus_and_zero_width_keep_query_count_without_false_neighbors() {
    let empty = index(Array2::zeros((0, 2)), 2);
    assert_eq!(empty.top_k_many(&Array2::zeros((5, 2)), 3, 4, None, None).unwrap(), vec![vec![]; 5]);
    assert!(matches!(empty.top_k_many(&array![[1., 0.]], 0, 1, None, Some(&[Some(0)])),
        Err(CosineLshError::Search(SearchError::ExcludedIndexOutOfBounds { .. }))));
    let no_width = index(Array2::zeros((3, 0)), 2);
    assert_eq!(no_width.top_k_many(&Array2::zeros((5, 0)), 3, 4, None, None).unwrap(), vec![vec![]; 5]);
}
