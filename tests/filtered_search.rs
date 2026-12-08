use fast_vector_similarity::{
    batch_similarity, top_k_similarity, top_k_similarity_filtered, CandidateSelection, CosineIndex,
    SearchError, SearchOptions, SimilarityIndex, SimilarityMatch, SimilarityMeasure,
};
use ndarray::{array, s, Array1, Array2};
use rayon::ThreadPoolBuilder;

// Independently filter a full, corpus-ordered score vector, then sort all
// eligible matches. This deliberately does not use the selection heap engine.
fn reference(
    scores: &[f64],
    allowed: Option<&[usize]>,
    exclusions: &[Option<usize>],
    minimum: Option<f64>,
    k: usize,
) -> Vec<SimilarityMatch> {
    let mut matches: Vec<_> = scores
        .iter()
        .enumerate()
        .filter(|(index, score)| {
            score.is_finite()
                && allowed.map_or(true, |allowed| allowed.contains(index))
                && !exclusions.contains(&Some(*index))
                && minimum.map_or(true, |minimum| **score >= minimum)
        })
        .map(|(index, &score)| SimilarityMatch { index, score })
        .collect();
    matches.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap()
            .then_with(|| a.index.cmp(&b.index))
    });
    matches.truncate(k);
    matches
}

#[test]
fn selections_own_sorted_unique_original_row_ids_and_validate_every_index() {
    let mut supplied = vec![7, 1, 5, 7, 1, 3];
    let selection = CandidateSelection::new(8, supplied.iter().copied()).unwrap();
    supplied.fill(0);
    assert_eq!(selection.corpus_len(), 8);
    assert_eq!(selection.indices(), [1, 3, 5, 7]);
    assert_eq!(selection.len(), 4);
    assert!(!selection.is_empty());
    let empty = CandidateSelection::new(0, []).unwrap();
    assert!(empty.is_empty());
    assert!(empty.indices().is_empty());
    assert_eq!(
        CandidateSelection::new(0, [0]).unwrap_err(),
        SearchError::CandidateIndexOutOfBounds {
            index: 0,
            corpus_len: 0
        }
    );
    assert_eq!(
        CandidateSelection::new(8, [1, 5, usize::MAX]).unwrap_err(),
        SearchError::CandidateIndexOutOfBounds {
            index: usize::MAX,
            corpus_len: 8
        }
    );
}

#[test]
fn every_metric_matches_full_scores_then_filter_and_sort_with_original_seed_streams() {
    let query = Array1::from_iter((0..43).map(|i| ((i * 7 + i * i) % 17) as f64 - 8.0));
    let candidates = Array2::from_shape_fn((17, query.len()), |(row, column)| {
        ((column * (row + 3) + column * column + row * 7) % 23) as f64 - 11.0
    });
    // Nonconsecutive original row IDs must remain the keys for randomized
    // metrics; deriving seeds from compact selection positions is incorrect.
    let supplied = [16, 9, 2, 11, 2, 5, 9];
    let selection = CandidateSelection::new(candidates.nrows(), supplied).unwrap();
    for measure in SimilarityMeasure::ALL {
        let scores = batch_similarity(&query, &candidates, measure, Some(192));
        let index = SimilarityIndex::new(candidates.clone(), measure);
        for minimum in [
            None,
            Some(0.0),
            Some(scores[9]),
            Some(f64::MAX),
            Some(-f64::MAX),
        ] {
            for excluded in [None, Some(9), Some(0)] {
                let options = SearchOptions {
                    selection: Some(&selection),
                    exclude_index: excluded,
                    min_score: minimum,
                };
                for k in [0, 1, 3, 8, usize::MAX] {
                    let expected = reference(&scores, Some(&supplied), &[excluded], minimum, k);
                    assert_eq!(
                        top_k_similarity_filtered(
                            &query,
                            &candidates,
                            k,
                            measure,
                            Some(192),
                            options
                        )
                        .unwrap(),
                        expected,
                        "one-shot: {measure:?}, k={k}, minimum={minimum:?}"
                    );
                    assert_eq!(
                        index.top_k_filtered(&query, k, Some(192), options).unwrap(),
                        expected,
                        "index: {measure:?}, k={k}, minimum={minimum:?}"
                    );
                }
            }
        }
        assert_eq!(
            index
                .top_k_filtered(&query, 9, Some(192), SearchOptions::default())
                .unwrap(),
            top_k_similarity(&query, &candidates, 9, measure, Some(192))
        );
    }
}

#[test]
fn thresholds_are_inclusive_and_self_exclusion_retains_other_equal_vectors() {
    let candidates = array![
        [2.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 0.0],
        [f64::NAN, 0.0],
        [3.0, 0.0],
        [0.0, -1.0],
    ];
    let query = array![1.0, 0.0];
    let index = CosineIndex::new(&candidates);
    let selection = CandidateSelection::new(8, [7, 6, 5, 4, 3, 2, 1, 0, 6]).unwrap();
    let options = SearchOptions {
        selection: Some(&selection),
        exclude_index: Some(2),
        min_score: Some(0.0),
    };
    let matches = index.top_k_filtered(&query, usize::MAX, options).unwrap();
    assert_eq!(
        matches,
        vec![
            SimilarityMatch {
                index: 0,
                score: 1.0
            },
            SimilarityMatch {
                index: 6,
                score: 1.0
            },
            SimilarityMatch {
                index: 1,
                score: 0.0
            },
            SimilarityMatch {
                index: 7,
                score: 0.0
            },
        ]
    );
    assert_eq!(
        index
            .top_k_filtered(
                &query,
                8,
                SearchOptions {
                    min_score: Some(1.0),
                    ..options
                }
            )
            .unwrap(),
        matches[..2]
    );
    assert!(index
        .top_k_filtered(&array![0.0, 0.0], 8, options)
        .unwrap()
        .is_empty());
    let empty = CandidateSelection::new(8, []).unwrap();
    assert!(index
        .top_k_filtered(
            &query,
            8,
            SearchOptions {
                selection: Some(&empty),
                ..SearchOptions::default()
            }
        )
        .unwrap()
        .is_empty());

    let queries = array![[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]];
    let excludes = [Some(0), Some(1), Some(2)];
    let ranked = index
        .top_k_many_filtered(&queries, 2, SearchOptions::default(), Some(&excludes))
        .unwrap();
    assert_eq!(
        ranked[0].iter().map(|hit| hit.index).collect::<Vec<_>>(),
        [2, 6]
    );
    assert_eq!(
        ranked[1].iter().map(|hit| hit.index).collect::<Vec<_>>(),
        [0, 2]
    );
    assert_eq!(
        ranked[2].iter().map(|hit| hit.index).collect::<Vec<_>>(),
        [0, 6]
    );
}

#[test]
fn many_query_filters_and_both_exclusions_match_the_oracle_across_thread_counts() {
    let candidates = Array2::from_shape_fn((9, 37), |(row, column)| {
        ((column * (row + 3) + column * column + row * 7) % 23) as f64 - 11.0
    });
    let queries = candidates.slice(s![..6, ..]).to_owned();
    let supplied = [8, 6, 4, 2, 0, 2];
    let selection = CandidateSelection::new(9, supplied).unwrap();
    let exclusions = [Some(0), Some(1), None, Some(4), Some(8), Some(5)];
    let options = SearchOptions {
        selection: Some(&selection),
        exclude_index: Some(6),
        min_score: Some(-0.1),
    };
    for measure in SimilarityMeasure::ALL {
        let expected: Vec<_> = queries
            .rows()
            .into_iter()
            .enumerate()
            .map(|(row, query)| {
                let scores = batch_similarity(&query.to_owned(), &candidates, measure, Some(26));
                reference(
                    &scores,
                    Some(&supplied),
                    &[Some(6), exclusions[row]],
                    Some(-0.1),
                    3,
                )
            })
            .collect();
        let index = SimilarityIndex::new(candidates.clone(), measure);
        for threads in [1, 2, 4] {
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    assert_eq!(
                        index
                            .top_k_many_filtered(&queries, 3, Some(26), options, Some(&exclusions))
                            .unwrap(),
                        expected,
                        "measure={measure:?}, threads={threads}"
                    );
                    let single = queries.slice(s![..1, ..]).to_owned();
                    assert_eq!(
                        index
                            .top_k_many_filtered(
                                &single,
                                3,
                                Some(26),
                                options,
                                Some(&exclusions[..1])
                            )
                            .unwrap(),
                        expected[..1]
                    );
                    let reversed = queries.slice(s![..;-1, ..]).to_owned();
                    let reversed_exclusions: Vec<_> = exclusions.iter().rev().copied().collect();
                    assert_eq!(
                        index
                            .top_k_many_filtered(
                                &reversed,
                                3,
                                Some(26),
                                options,
                                Some(&reversed_exclusions)
                            )
                            .unwrap(),
                        expected.iter().rev().cloned().collect::<Vec<_>>()
                    );
                });
        }
    }
}

#[test]
fn sparse_selection_preserves_logical_indices_in_strided_and_reversed_storage() {
    let candidates = Array2::from_shape_fn((7, 11), |(row, column)| {
        ((row * 5 + column * column + column * 3) % 17) as f64 - 8.0
    });
    let query = array![2.0, 1.0, 3.0, 5.0, 4.0, 7.0, 6.0, 8.0, 9.0, 0.0, -1.0];
    let mut padded = Array2::from_elem((14, 22), f64::NAN);
    for ((row, column), &value) in candidates.indexed_iter() {
        padded[(2 * row, 2 * column)] = value;
    }
    let strided = padded.slice_move(s![..;2, ..;2]);
    let reversed =
        Array2::from_shape_fn((7, 11), |(row, column)| candidates[(6 - row, 10 - column)])
            .slice_move(s![..;-1, ..;-1]);
    let column_major =
        Array2::from_shape_fn((11, 7), |(column, row)| candidates[(row, column)]).reversed_axes();
    let query = Array1::from_iter(query.iter().rev().copied()).slice_move(s![..;-1]);
    let selection = CandidateSelection::new(7, [6, 1, 4]).unwrap();
    let options = SearchOptions {
        selection: Some(&selection),
        ..SearchOptions::default()
    };
    for measure in SimilarityMeasure::ALL {
        let scores = batch_similarity(&query, &candidates, measure, Some(13));
        let expected = reference(&scores, Some(&[1, 4, 6]), &[], None, 3);
        for layout in [&strided, &reversed, &column_major] {
            assert_eq!(
                top_k_similarity_filtered(&query, layout, 3, measure, Some(13), options).unwrap(),
                expected
            );
            assert_eq!(
                SimilarityIndex::new((*layout).clone(), measure)
                    .top_k_filtered(&query, 3, Some(13), options)
                    .unwrap(),
                expected
            );
        }
    }
}

#[test]
fn random_distance_sampling_keeps_original_row_streams_for_sparse_candidates() {
    let query = Array1::from_iter((0..1031).map(|i| ((i * 13 + i * i) % 71) as f64));
    let candidates = Array2::from_shape_fn((4, query.len()), |(row, column)| {
        ((column * (row + 2) + column * column * (row + 1) + 7) % 83) as f64
    });
    let measure = SimilarityMeasure::ApproximateDistanceCorrelation;
    let scores = batch_similarity(&query, &candidates, measure, Some(981));
    let selection = CandidateSelection::new(4, [3, 1, 3]).unwrap();
    let options = SearchOptions {
        selection: Some(&selection),
        ..SearchOptions::default()
    };
    let expected = reference(&scores, Some(&[1, 3]), &[], None, 2);
    assert_eq!(
        top_k_similarity_filtered(&query, &candidates, 2, measure, Some(981), options).unwrap(),
        expected
    );
    assert_eq!(
        SimilarityIndex::new(candidates, measure)
            .top_k_filtered(&query, 2, Some(981), options)
            .unwrap(),
        expected
    );
}

#[test]
fn all_options_are_validated_before_empty_or_zero_k_returns() {
    let candidates = Array2::zeros((3, 2));
    let index = SimilarityIndex::new(candidates.clone(), SimilarityMeasure::CosineSimilarity);
    let query = Array1::ones(2);
    let empty = CandidateSelection::new(3, []).unwrap();
    let wrong = CandidateSelection::new(4, []).unwrap();
    let options = SearchOptions {
        selection: Some(&empty),
        ..SearchOptions::default()
    };
    for k in [0, 1] {
        for bad in [
            SearchOptions {
                selection: Some(&wrong),
                ..SearchOptions::default()
            },
            SearchOptions {
                exclude_index: Some(3),
                ..options
            },
            SearchOptions {
                min_score: Some(f64::NAN),
                ..options
            },
            SearchOptions {
                min_score: Some(f64::INFINITY),
                ..options
            },
            SearchOptions {
                min_score: Some(f64::NEG_INFINITY),
                ..options
            },
        ] {
            assert!(top_k_similarity_filtered(
                &query,
                &candidates,
                k,
                SimilarityMeasure::CosineSimilarity,
                None,
                bad
            )
            .is_err());
            assert!(index.top_k_filtered(&query, k, None, bad).is_err());
            assert!(index
                .top_k_many_filtered(&Array2::zeros((0, 2)), k, None, bad, None)
                .is_err());
        }
        assert_eq!(
            index
                .top_k_filtered(&Array1::zeros(1), k, None, options)
                .unwrap_err(),
            SearchError::QueryDimensionMismatch {
                expected: 2,
                actual: 1
            }
        );
        assert!(index
            .top_k_many_filtered(&Array2::zeros((0, 1)), k, None, options, None)
            .is_err());
        assert_eq!(
            index
                .top_k_many_filtered(&Array2::zeros((2, 2)), k, None, options, Some(&[None]))
                .unwrap_err(),
            SearchError::ExclusionCountMismatch {
                expected: 2,
                actual: 1
            }
        );
        assert_eq!(
            index
                .top_k_many_filtered(
                    &Array2::zeros((2, 2)),
                    k,
                    None,
                    options,
                    Some(&[None, Some(3)])
                )
                .unwrap_err(),
            SearchError::ExcludedIndexOutOfBounds {
                index: 3,
                corpus_len: 3
            }
        );
        assert!(index
            .top_k_many_filtered(&Array2::zeros((0, 2)), k, None, options, Some(&[None]))
            .is_err());
    }
    let empty_corpus = CosineIndex::new(&Array2::zeros((0, 2)));
    assert!(empty_corpus
        .top_k_filtered(
            &query,
            0,
            SearchOptions {
                exclude_index: Some(0),
                ..SearchOptions::default()
            }
        )
        .is_err());
    assert!(empty_corpus
        .top_k_filtered(&Array1::zeros(1), 0, SearchOptions::default())
        .is_err());
    assert_eq!(
        empty_corpus
            .top_k_many_filtered(
                &Array2::zeros((2, 2)),
                3,
                SearchOptions::default(),
                Some(&[None, None])
            )
            .unwrap(),
        vec![vec![]; 2]
    );
    assert!(index
        .top_k_many_filtered(&Array2::zeros((0, 2)), 3, None, options, Some(&[]))
        .unwrap()
        .is_empty());
}

#[test]
fn query_specific_filters_match_full_score_reference_for_raw_and_prepared_queries() {
    let corpus = Array2::from_shape_fn((11, 1009), |(row, column)| {
        ((column * column + (row + 2) * column + row * 3) % 31) as f64
    });
    let queries = corpus.slice(s![..;3, ..;-1]).to_owned();
    let shortlist = CandidateSelection::new(11, [8, 1, 4, 2, 2]).unwrap();
    let empty = CandidateSelection::new(11, []).unwrap();
    let alternate = CandidateSelection::new(11, [10, 3, 7, 2, 1]).unwrap();
    let options = [
        SearchOptions { selection: Some(&shortlist), exclude_index: Some(8), min_score: None },
        SearchOptions { selection: Some(&empty), ..Default::default() },
        SearchOptions { selection: None, min_score: Some(0.0), ..Default::default() },
        SearchOptions { selection: Some(&alternate), ..Default::default() },
    ];
    let exclusions = [Some(1), None, Some(4), None];
    for measure in SimilarityMeasure::ALL {
        let index = SimilarityIndex::new(corpus.clone(), measure);
        let prepared = SimilarityIndex::new(queries.clone(), measure);
        let mut expected = Vec::new();
        for (row, &option) in options.iter().enumerate() {
            let scores = index.scores(&queries.row(row).to_owned(), Some(379));
            expected.push(reference(
                &scores, option.selection.map(CandidateSelection::indices),
                &[option.exclude_index, exclusions[row]], option.min_score, 3,
            ));
        }
        assert_eq!(index.top_k_many_with_options(&queries, 3, Some(379), &options, Some(&exclusions)).unwrap(), expected);
        assert_eq!(index.top_k_index_with_options(&prepared, 3, Some(379), &options, Some(&exclusions)).unwrap(), expected);
    }
}

#[test]
fn query_specific_filters_validate_every_row_before_empty_results() {
    let queries = array![[0., 1.], [1., 0.]];
    let index = SimilarityIndex::new(queries.clone(), SimilarityMeasure::ALL[0]);
    let invalid = CandidateSelection::new(1, []).unwrap();
    let options = [SearchOptions::default(), SearchOptions { selection: Some(&invalid), ..Default::default() }];
    assert!(matches!(index.top_k_many_with_options(&queries, 0, None, &options[..1], None),
        Err(SearchError::QueryOptionsCountMismatch { expected: 2, actual: 1 })));
    assert!(matches!(index.top_k_index_with_options(&index, 0, None, &options, None),
        Err(SearchError::SelectionCorpusMismatch { .. })));
    let valid = [SearchOptions::default(); 2];
    assert!(index.top_k_many_with_options(&queries, 0, None, &valid, Some(&[Some(2), None])).is_err());
    assert!(index.top_k_many_with_options(&Array2::zeros((0, 3)), 0, None, &[], None).is_err());
    assert!(index.top_k_many_with_options(&Array2::zeros((0, 2)), 0, None, &[], None).unwrap().is_empty());
}

#[test]
fn cloned_selections_share_immutable_ids_after_the_original_is_dropped() {
    let selection = CandidateSelection::new(10, [8, 3, 8, 4]).unwrap();
    let clone = selection.clone();
    assert_eq!(selection.indices().as_ptr(), clone.indices().as_ptr());
    drop(selection);
    assert_eq!(clone.indices(), &[3, 4, 8]);
    assert_eq!(clone, CandidateSelection::new(10, [3, 4, 8]).unwrap());
    assert_ne!(clone, CandidateSelection::new(11, [3, 4, 8]).unwrap());
}
