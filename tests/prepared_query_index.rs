use fast_vector_similarity::{
    batch_similarity, CandidateSelection, CosineIndex, SearchError, SearchOptions, SimilarityIndex,
    SimilarityMatch, SimilarityMeasure,
};
use ndarray::{array, s, Array1, Array2, ShapeBuilder};
use rayon::ThreadPoolBuilder;

fn fixture(rows: usize, dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions), |(r, c)| {
        ((c * c + (r + 3) * c + r * 7) % 31) as f64 - 15.0
    })
}

fn snapshot(index: &SimilarityIndex) -> Vec<u8> {
    let mut bytes = Vec::new();
    index.write_to(&mut bytes).unwrap();
    bytes
}

fn restored(rows: Array2<f64>, measure: SimilarityMeasure) -> SimilarityIndex {
    let bytes = snapshot(&SimilarityIndex::new(rows, measure));
    SimilarityIndex::read_from(bytes.as_slice()).unwrap()
}

fn same_scores(actual: &Array2<f64>, expected: &Array2<f64>) {
    assert_eq!(actual.dim(), expected.dim());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!(
            a.is_nan() && b.is_nan() || a.to_bits() == b.to_bits(),
            "{a:?} != {b:?}"
        );
    }
}

fn reference_scores(
    queries: &Array2<f64>,
    candidates: &Array2<f64>,
    measure: SimilarityMeasure,
    seed: u64,
) -> Array2<f64> {
    let values = queries
        .rows()
        .into_iter()
        .flat_map(|query| {
            // One-shot raw candidate scoring does not consume a prepared query
            // index or use the shared many-query index kernel.
            batch_similarity(&query.to_owned(), candidates, measure, Some(seed))
        })
        .collect();
    Array2::from_shape_vec((queries.nrows(), candidates.nrows()), values).unwrap()
}

fn ranked(
    scores: &Array2<f64>,
    k: usize,
    options: SearchOptions<'_>,
    exclusions: Option<&[Option<usize>]>,
) -> Vec<Vec<SimilarityMatch>> {
    scores
        .rows()
        .into_iter()
        .enumerate()
        .map(|(query, row)| {
            let mut matches: Vec<_> = row
                .iter()
                .enumerate()
                .filter(|&(index, &score)| {
                    score.is_finite()
                        && options
                            .selection
                            .map_or(true, |selection| selection.indices().contains(&index))
                        && options.exclude_index != Some(index)
                        && exclusions.and_then(|ids| ids[query]) != Some(index)
                        && options.min_score.map_or(true, |minimum| score >= minimum)
                })
                .map(|(index, &score)| SimilarityMatch { index, score })
                .collect();
            matches.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap()
                    .then(a.index.cmp(&b.index))
            });
            matches.truncate(k);
            matches
        })
        .collect()
}

#[test]
fn restored_prepared_query_indexes_match_raw_scores_and_rankings_for_every_metric() {
    let mut candidates = fixture(9, 43);
    candidates.row_mut(6).fill(0.0);
    candidates.row_mut(8).assign(&fixture(1, 43).row(0));
    for measure in SimilarityMeasure::ALL {
        let target = restored(candidates.clone(), measure);
        let before = snapshot(&target);
        for count in [0, 1, 3, 7] {
            let queries = fixture(count, 43);
            let query_index = restored(queries.clone(), measure);
            let query_before = snapshot(&query_index);
            let expected = reference_scores(&queries, &candidates, measure, 71);
            for workers in [1, 3] {
                ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .unwrap()
                    .install(|| {
                        same_scores(
                            &target.scores_index(&query_index, Some(71)).unwrap(),
                            &expected,
                        );
                        same_scores(&target.scores_many(&queries, Some(71)), &expected);
                        for k in [0, 1, 5, 50] {
                            let ranking = ranked(&expected, k, SearchOptions::default(), None);
                            assert_eq!(
                                target.top_k_index(&query_index, k, Some(71)).unwrap(),
                                ranking
                            );
                            assert_eq!(target.top_k_many(&queries, k, Some(71)), ranking);
                        }
                    });
            }
            assert_eq!(snapshot(&query_index), query_before);
        }
        assert_eq!(snapshot(&target), before);
    }
}

#[test]
fn self_queries_keep_candidate_ids_and_combine_filters_before_selection() {
    let mut rows = fixture(9, 23);
    let duplicate = rows.row(0).to_owned();
    rows.row_mut(7).assign(&duplicate);
    let selection = CandidateSelection::new(9, [8, 0, 5, 3, 3, 1, 7]).unwrap();
    let exclusions: Vec<_> = (0..9).map(Some).collect();
    let options = SearchOptions {
        selection: Some(&selection),
        exclude_index: Some(5),
        min_score: Some(0.0),
    };
    for measure in SimilarityMeasure::ALL {
        let index = restored(rows.clone(), measure);
        let scores = reference_scores(&rows, &rows, measure, 42);
        for k in [0, 1, 4, 99] {
            let expected = ranked(&scores, k, options, Some(&exclusions));
            assert_eq!(
                index
                    .top_k_index_filtered(&index, k, Some(42), options, Some(&exclusions))
                    .unwrap(),
                expected,
            );
            assert_eq!(
                index
                    .top_k_many_filtered(&rows, k, Some(42), options, Some(&exclusions))
                    .unwrap(),
                expected,
            );
        }
        let result = index
            .top_k_index_filtered(
                &index,
                9,
                Some(42),
                SearchOptions {
                    selection: Some(&selection),
                    ..Default::default()
                },
                Some(&exclusions),
            )
            .unwrap();
        assert!(result[0].iter().any(|entry| entry.index == 7));
        assert!(result[0].iter().all(|entry| entry.index != 0));
    }
}

#[test]
fn borrowed_fortran_reversed_and_strided_query_rows_preserve_logical_order() {
    let candidates = fixture(6, 29);
    let queries = fixture(4, 29);
    let fortran = Array2::from_shape_fn((4, 29).f(), |(r, c)| queries[(r, c)]);
    let reversed = queries.clone().slice_move(s![..;-1, ..;-1]);
    let mut padded = Array2::from_elem((8, 58), f64::NAN);
    padded.slice_mut(s![..;2, ..;2]).assign(&queries);
    let strided = padded.slice_move(s![..;2, ..;2]);
    assert!(!fortran.is_standard_layout());
    assert!(!reversed.is_standard_layout());
    assert!(!strided.is_standard_layout());
    for measure in SimilarityMeasure::ALL {
        // Nonstandard candidate storage also exercises prepared scoring views.
        let target = SimilarityIndex::new(
            Array2::from_shape_fn((6, 29).f(), |(r, c)| candidates[(r, c)]),
            measure,
        );
        for queries in [&fortran, &reversed, &strided] {
            let source = SimilarityIndex::new(queries.clone(), measure);
            let expected = reference_scores(queries, &candidates, measure, 9);
            same_scores(&target.scores_index(&source, Some(9)).unwrap(), &expected);
            assert_eq!(
                target.top_k_index(&source, 3, Some(9)).unwrap(),
                ranked(&expected, 3, SearchOptions::default(), None),
            );
        }
    }
}

#[test]
fn undefined_extreme_short_and_empty_rows_keep_full_output_shapes() {
    let tiny = f64::from_bits(1);
    let rows = array![
        [f64::MAX, -f64::MAX, 0.0, 1.0, 2.0],
        [tiny, 0.0, -tiny, tiny, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 2.0, f64::NAN, 4.0, 5.0],
        [1.0, f64::INFINITY, 3.0, 4.0, 5.0],
    ];
    for measure in SimilarityMeasure::ALL {
        for rows in [&rows, &Array2::zeros((3, 0)), &array![[1.0], [0.0], [2.0]]] {
            let target = restored(rows.clone(), measure);
            let source = restored(rows.clone(), measure);
            let expected = reference_scores(rows, rows, measure, 3);
            same_scores(&target.scores_index(&source, Some(3)).unwrap(), &expected);
            assert_eq!(
                target.top_k_index(&source, 10, Some(3)).unwrap(),
                ranked(&expected, 10, SearchOptions::default(), None),
            );
        }
        for dimensions in [0, 3] {
            for (query_rows, candidate_rows) in [(0, 0), (0, 4), (1, 0), (4, 0)] {
                let queries = restored(Array2::zeros((query_rows, dimensions)), measure);
                let target = restored(Array2::zeros((candidate_rows, dimensions)), measure);
                assert_eq!(
                    target.scores_index(&queries, Some(1)).unwrap().dim(),
                    (query_rows, candidate_rows),
                );
                assert_eq!(
                    target.top_k_index(&queries, 10, Some(1)).unwrap(),
                    vec![Vec::<SimilarityMatch>::new(); query_rows]
                );
            }
        }
    }
}

#[test]
fn metric_dimension_and_filter_errors_are_checked_before_empty_fast_paths() {
    let cosine = SimilarityMeasure::CosineSimilarity;
    let target = SimilarityIndex::new(Array2::zeros((3, 2)), cosine);
    for count in [0, 2] {
        let dimensions = SimilarityIndex::new(Array2::zeros((count, 3)), cosine);
        let metric = SimilarityIndex::new(
            Array2::zeros((count, 2)),
            SimilarityMeasure::PearsonCorrelation,
        );
        assert!(matches!(
            target.scores_index(&dimensions, None),
            Err(SearchError::QueryDimensionMismatch {
                expected: 2,
                actual: 3
            })
        ));
        assert!(matches!(
            target.top_k_index(&dimensions, 0, None),
            Err(SearchError::QueryDimensionMismatch { .. })
        ));
        assert!(matches!(target.scores_index(&metric, None),
                         Err(SearchError::IndexMeasureMismatch { expected, actual })
                         if expected == cosine && actual == SimilarityMeasure::PearsonCorrelation));
        assert!(matches!(
            target.top_k_index(&metric, 0, None),
            Err(SearchError::IndexMeasureMismatch { .. })
        ));

        let queries = SimilarityIndex::new(Array2::zeros((count, 2)), cosine);
        let wrong_selection = CandidateSelection::new(2, [0]).unwrap();
        for options in [
            SearchOptions {
                selection: Some(&wrong_selection),
                ..Default::default()
            },
            SearchOptions {
                exclude_index: Some(3),
                ..Default::default()
            },
            SearchOptions {
                min_score: Some(f64::NAN),
                ..Default::default()
            },
        ] {
            assert!(target
                .top_k_index_filtered(&queries, 0, None, options, None)
                .is_err());
        }
        let wrong_count = vec![None; count + 1];
        assert!(matches!(
            target.top_k_index_filtered(
                &queries,
                0,
                None,
                SearchOptions::default(),
                Some(&wrong_count)
            ),
            Err(SearchError::ExclusionCountMismatch { .. }),
        ));
        if count != 0 {
            let mut invalid_ids = vec![None; count];
            invalid_ids[0] = Some(3);
            assert!(matches!(
                target.top_k_index_filtered(
                    &queries,
                    0,
                    None,
                    SearchOptions::default(),
                    Some(&invalid_ids)
                ),
                Err(SearchError::ExcludedIndexOutOfBounds {
                    index: 3,
                    corpus_len: 3
                }),
            ));
        }
    }
    let empty = SimilarityIndex::new(Array2::zeros((0, 2)), cosine);
    assert!(matches!(
        empty.top_k_index_filtered(
            &target,
            0,
            None,
            SearchOptions::default(),
            Some(&[Some(0), None, None])
        ),
        Err(SearchError::ExcludedIndexOutOfBounds { .. }),
    ));
}

#[test]
fn sampled_metrics_preserve_seed_streams_under_query_reordering_and_regrouping() {
    let candidates = fixture(6, 1103);
    let queries = fixture(4, 1103);
    for measure in [
        SimilarityMeasure::ApproximateDistanceCorrelation,
        SimilarityMeasure::JensenShannonDependencyMeasure,
    ] {
        let target = restored(candidates.clone(), measure);
        for seed in [0, 19, u64::MAX] {
            let expected = reference_scores(&queries, &candidates, measure, seed);
            let reversed = restored(queries.clone().slice_move(s![..;-1, ..]), measure);
            let reversed_scores = target.scores_index(&reversed, Some(seed)).unwrap();
            same_scores(&reversed_scores, &expected.slice(s![..;-1, ..]).to_owned());
            for row in 0..queries.nrows() {
                let one = restored(queries.slice(s![row..row + 1, ..]).to_owned(), measure);
                same_scores(
                    &target.scores_index(&one, Some(seed)).unwrap(),
                    &expected.slice(s![row..row + 1, ..]).to_owned(),
                );
            }
        }
    }
}

#[test]
fn cosine_convenience_accepts_both_shared_index_representations() {
    let rows = array![[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 0.0]];
    let target = CosineIndex::new(&rows);
    let queries = CosineIndex::new(&array![[1.0, 0.0], [0.0, 0.0]]);
    let generic = restored(
        array![[1.0, 0.0], [0.0, 0.0]],
        SimilarityMeasure::CosineSimilarity,
    );
    for source in [queries.as_ref(), &generic] {
        let scores = target.scores_index(source).unwrap();
        assert_eq!(scores.len(), 2);
        assert_eq!(scores[0][0], 1.0);
        assert!(scores[0][1].is_nan());
        assert!(scores[1].iter().all(|score| score.is_nan()));
        assert_eq!(
            target.top_k_index(source, 2).unwrap()[0],
            vec![
                SimilarityMatch {
                    index: 0,
                    score: 1.0
                },
                SimilarityMatch {
                    index: 3,
                    score: 1.0
                }
            ]
        );
        let filtered = target
            .top_k_index_filtered(
                source,
                2,
                SearchOptions {
                    exclude_index: Some(0),
                    ..Default::default()
                },
                Some(&[Some(3), None]),
            )
            .unwrap();
        assert_eq!(
            filtered[0],
            vec![SimilarityMatch {
                index: 2,
                score: 0.0
            }]
        );
    }
    let query = Array1::from(vec![1.0, 0.0]);
    assert_eq!(
        target.top_k(&query, 2),
        target.top_k_index(queries.as_ref(), 2).unwrap()[0]
    );
}
