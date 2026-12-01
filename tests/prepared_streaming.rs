use fast_vector_similarity::{
    batch_similarity, CandidateSelection, SearchError, SearchOptions, SimilarityIndex,
    SimilarityMatch, SimilarityMeasure, StreamingSearchError, StreamingTopK, StreamingTopKMany,
};
use ndarray::{array, s, Array2};
use rayon::ThreadPoolBuilder;

// Independent oracle: fully materialize and sort the original corpus scores.
// In particular, random metric scores are keyed by global IDs, not shard IDs.
fn ranked(scores: &[f64], k: usize, eligible: impl Fn(usize) -> bool) -> Vec<SimilarityMatch> {
    let mut matches: Vec<_> = scores
        .iter()
        .enumerate()
        .filter(|(index, score)| score.is_finite() && eligible(*index))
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

fn restore(index: &SimilarityIndex) -> SimilarityIndex {
    let mut bytes = Vec::new();
    index.write_to(&mut bytes).unwrap();
    SimilarityIndex::read_from(bytes.as_slice()).unwrap()
}

#[test]
fn saved_shards_and_raw_blocks_match_full_corpus_for_every_metric_and_query_count() {
    let queries = Array2::from_shape_fn((3, 37), |(row, column)| {
        ((column * (row + 5) + column * column + row * 3) % 19) as f64 - 9.0
    });
    let candidates = Array2::from_shape_fn((11, 37), |(row, column)| {
        ((column * (row + 3) + column * column + row * 7) % 23) as f64 - 11.0
    });
    for measure in SimilarityMeasure::ALL {
        let scores: Vec<_> = queries
            .rows()
            .into_iter()
            .map(|query| batch_similarity(&query.to_owned(), &candidates, measure, Some(192)))
            .collect();
        for threads in [1, 3] {
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    for k in [0, 1, 4, usize::MAX] {
                        let mut many =
                            StreamingTopKMany::new(queries.clone(), k, measure, Some(192));
                        let mut one = StreamingTopKMany::new(
                            queries.slice(s![1..2, ..]).to_owned(),
                            k,
                            measure,
                            Some(192),
                        );
                        let mut single =
                            StreamingTopK::new(queries.row(1).to_owned(), k, measure, Some(192));
                        for (part, (start, end)) in
                            [(0, 0), (0, 2), (2, 6), (6, 6), (6, 9), (9, 11)]
                                .into_iter()
                                .enumerate()
                        {
                            let block = candidates.slice(s![start..end, ..]).to_owned();
                            if part == 2 {
                                // Prepared and raw appends share one global ID space.
                                many.add_block(&block).unwrap();
                                one.add_block(&block).unwrap();
                                single.add_block(&block).unwrap();
                            } else {
                                // The cached Spearman/histogram representations no
                                // longer retain the original coordinates.
                                let index = restore(&SimilarityIndex::new(block, measure));
                                many.add_index(&index).unwrap();
                                one.add_index(&index).unwrap();
                                single.add_index(&index).unwrap();
                            }
                            let expected: Vec<_> = scores
                                .iter()
                                .map(|scores| ranked(&scores[..end], k, |_| true))
                                .collect();
                            assert_eq!(many.rows_seen(), end);
                            assert_eq!(one.rows_seen(), end);
                            assert_eq!(single.rows_seen(), end);
                            assert_eq!(
                                many.matches(),
                                expected,
                                "{measure:?}, threads={threads}, k={k}"
                            );
                            assert_eq!(one.matches()[0], expected[1]);
                            assert_eq!(single.matches(), expected[1]);
                        }
                    }
                });
        }
    }
}

#[test]
fn filtered_saved_shards_keep_global_seeds_and_query_self_exclusions() {
    let queries = Array2::from_shape_fn((3, 41), |(row, column)| {
        ((column * (row + 2) + column * column + row * 7) % 17) as f64 - 8.0
    });
    let mut candidates = Array2::from_shape_fn((12, 41), |(row, column)| {
        ((column * (row + 3) + column * column + row * 5) % 23) as f64 - 11.0
    });
    // Duplicate vectors stay eligible when only the query's self ID is excluded.
    candidates.row_mut(4).assign(&queries.row(0));
    candidates.row_mut(11).assign(&queries.row(0));
    let self_ids = [Some(4), Some(9), None];
    for measure in SimilarityMeasure::ALL {
        let scores: Vec<_> = queries
            .rows()
            .into_iter()
            .map(|query| batch_similarity(&query.to_owned(), &candidates, measure, Some(781)))
            .collect();
        let mut stream = StreamingTopKMany::new(queries.clone(), 3, measure, Some(781));
        let mut single = StreamingTopK::new(queries.row(2).to_owned(), 3, measure, Some(781));
        let mut allowed = vec![false; 12];
        for (start, end) in [(0, 4), (4, 8), (8, 12)] {
            let index = restore(&SimilarityIndex::new(
                candidates.slice(s![start..end, ..]).to_owned(),
                measure,
            ));
            let selection = CandidateSelection::new(index.len(), [3, 0, 2, 3]).unwrap();
            let options = SearchOptions {
                selection: Some(&selection),
                exclude_index: Some(2),
                min_score: Some(-0.1),
            };
            stream
                .add_index_filtered(&index, options, Some(&self_ids))
                .unwrap();
            single.add_index_filtered(&index, options).unwrap();
            for local in [0, 3] {
                allowed[start + local] = true;
            }
            for query in 0..queries.nrows() {
                let expected = ranked(&scores[query][..end], 3, |row| {
                    allowed[row] && Some(row) != self_ids[query] && scores[query][row] >= -0.1
                });
                assert_eq!(
                    stream.matches()[query],
                    expected,
                    "{measure:?}, query={query}"
                );
                if query == 2 {
                    assert_eq!(single.matches(), expected);
                }
            }
            assert_eq!(stream.rows_seen(), end);
            assert_eq!(single.rows_seen(), end);
        }
    }
}

#[test]
fn sampled_distance_uses_global_ids_in_prepared_shards() {
    // Dimensions above 1000 activate randomized coordinate sampling. At these
    // dimensions, local shard seeding changes scores even when no rows are lost.
    let queries = Array2::from_shape_fn((2, 1031), |(row, column)| {
        ((column * (row + 13) + column * column + row * 11) % 71) as f64
    });
    let candidates = Array2::from_shape_fn((5, 1031), |(row, column)| {
        ((column * (row + 2) + column * column * (row + 1) + 7) % 83) as f64
    });
    let measure = SimilarityMeasure::ApproximateDistanceCorrelation;
    let expected: Vec<_> = queries
        .rows()
        .into_iter()
        .map(|query| {
            ranked(
                &batch_similarity(&query.to_owned(), &candidates, measure, Some(981)),
                5,
                |_| true,
            )
        })
        .collect();
    let mut many = StreamingTopKMany::new(queries.clone(), 5, measure, Some(981));
    let mut single = StreamingTopK::new(queries.row(0).to_owned(), 5, measure, Some(981));
    for (start, end) in [(0, 1), (1, 3), (3, 5)] {
        let index = restore(&SimilarityIndex::new(
            candidates.slice(s![start..end, ..]).to_owned(),
            measure,
        ));
        many.add_index(&index).unwrap();
        single.add_index(&index).unwrap();
    }
    assert_eq!(many.matches(), expected);
    assert_eq!(single.matches(), expected[0]);
}

#[test]
fn borrowed_indexes_preserve_nonstandard_layouts_and_remain_reusable() {
    let queries = array![[1.0, 3.0, 2.0, 4.0, 6.0], [5.0, 1.0, 3.0, 4.0, 0.0]];
    let candidates = array![
        [2.0, 4.0, 3.0, 1.0, 0.0],
        [6.0, 4.0, 2.0, 3.0, 1.0],
        [1.0, 3.0, 2.0, 4.0, 6.0],
    ];
    let mut padded = Array2::from_elem((6, 10), f64::NAN);
    for ((row, column), &value) in candidates.indexed_iter() {
        padded[(2 * row, 2 * column)] = value;
    }
    let layouts = [
        padded.slice_move(s![..;2, ..;2]),
        Array2::from_shape_fn((3, 5), |(row, column)| candidates[(2 - row, 4 - column)])
            .slice_move(s![..;-1, ..;-1]),
        Array2::from_shape_fn((5, 3), |(column, row)| candidates[(row, column)]).reversed_axes(),
    ];
    for measure in SimilarityMeasure::ALL {
        let expected: Vec<_> = queries
            .rows()
            .into_iter()
            .map(|query| {
                ranked(
                    &batch_similarity(&query.to_owned(), &candidates, measure, Some(13)),
                    3,
                    |_| true,
                )
            })
            .collect();
        for layout in &layouts {
            let index = SimilarityIndex::new(layout.clone(), measure);
            let mut before = Vec::new();
            index.write_to(&mut before).unwrap();
            let mut first = StreamingTopKMany::new(queries.clone(), 3, measure, Some(13));
            let mut second = StreamingTopK::new(queries.row(1).to_owned(), 3, measure, Some(13));
            first.add_index(&index).unwrap();
            second.add_index(&index).unwrap();
            assert_eq!(first.matches(), expected, "{measure:?}");
            assert_eq!(second.matches(), expected[1]);
            let mut after = Vec::new();
            index.write_to(&mut after).unwrap();
            assert_eq!(before, after, "search must not alter the prepared shard");
        }
    }
}

#[test]
fn prepared_rows_keep_undefined_positions_and_global_tie_order() {
    let queries = array![[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0], [f64::NAN, 1.0]];
    let candidates = array![
        [0.0, 0.0],
        [1.0, 0.0],
        [f64::NAN, 1.0],
        [2.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
    ];
    let measure = SimilarityMeasure::CosineSimilarity;
    let first = restore(&SimilarityIndex::new(
        candidates.slice(s![..3, ..]).to_owned(),
        measure,
    ));
    let second = restore(&SimilarityIndex::new(
        candidates.slice(s![3.., ..]).to_owned(),
        measure,
    ));
    let mut stream = StreamingTopKMany::new(queries, 3, measure, None);
    stream.add_index(&first).unwrap();
    stream.add_index(&second).unwrap();
    assert_eq!(stream.rows_seen(), 6);
    assert_eq!(
        stream.matches()[0],
        [
            SimilarityMatch {
                index: 1,
                score: 1.0
            },
            SimilarityMatch {
                index: 3,
                score: 1.0
            },
            SimilarityMatch {
                index: 4,
                score: 0.0
            },
        ]
    );
    assert_eq!(
        stream.matches()[1][0],
        SimilarityMatch {
            index: 5,
            score: 1.0
        }
    );
    assert!(stream.matches()[2].is_empty());
    assert!(stream.matches()[3].is_empty());
}

#[test]
fn incompatible_prepared_shards_are_rejected_before_any_early_return() {
    let measure = SimilarityMeasure::CosineSimilarity;
    for queries in [
        array![[1.0, 2.0]],
        array![[1.0, 2.0], [2.0, 1.0]],
        Array2::zeros((0, 2)),
        Array2::zeros((2, 2)),
    ] {
        for k in [0, 2] {
            let mut many = StreamingTopKMany::new(queries.clone(), k, measure, None);
            let mut single = StreamingTopK::new(array![1.0, 2.0], k, measure, None);
            let prefix = array![[1.0, 2.0], [2.0, 1.0]];
            many.add_block(&prefix).unwrap();
            single.add_block(&prefix).unwrap();
            let previous = many.matches().to_vec();
            let single_previous = single.matches().to_vec();
            for rows in [0, 3] {
                for (bad, error) in [
                    (
                        SimilarityIndex::new(Array2::zeros((rows, 3)), measure),
                        StreamingSearchError::BlockDimensionMismatch {
                            expected: 2,
                            actual: 3,
                        },
                    ),
                    (
                        SimilarityIndex::new(
                            Array2::zeros((rows, 2)),
                            SimilarityMeasure::SpearmanRho,
                        ),
                        StreamingSearchError::IndexMeasureMismatch {
                            expected: measure,
                            actual: SimilarityMeasure::SpearmanRho,
                        },
                    ),
                ] {
                    assert_eq!(many.add_index(&bad).unwrap_err(), error);
                    assert_eq!(single.add_index(&bad).unwrap_err(), error);
                    assert_eq!(many.matches(), previous);
                    assert_eq!(single.matches(), single_previous);
                    assert_eq!(many.rows_seen(), 2);
                    assert_eq!(single.rows_seen(), 2);
                }
            }
            // A later valid append still uses the unmodified global offset.
            let next = SimilarityIndex::new(prefix, measure);
            many.add_index(&next).unwrap();
            single.add_index(&next).unwrap();
            assert_eq!(many.rows_seen(), 4);
            assert_eq!(single.rows_seen(), 4);
        }
    }
}

#[test]
fn invalid_shard_filters_are_transactional_even_with_no_scores() {
    let measure = SimilarityMeasure::CosineSimilarity;
    for queries in [
        array![[1.0, 2.0]],
        array![[1.0, 2.0], [2.0, 1.0]],
        Array2::zeros((0, 2)),
        Array2::zeros((2, 2)),
    ] {
        for k in [0, 2] {
            let mut many = StreamingTopKMany::new(queries.clone(), k, measure, None);
            let mut single = StreamingTopK::new(array![1.0, 2.0], k, measure, None);
            let index = SimilarityIndex::new(array![[1.0, 2.0], [2.0, 1.0]], measure);
            many.add_index(&index).unwrap();
            single.add_index(&index).unwrap();
            let previous = many.matches().to_vec();
            let single_previous = single.matches().to_vec();
            let wrong_selection = CandidateSelection::new(3, []).unwrap();
            for (options, error) in [
                (
                    SearchOptions {
                        selection: Some(&wrong_selection),
                        ..SearchOptions::default()
                    },
                    SearchError::SelectionCorpusMismatch {
                        expected: 2,
                        actual: 3,
                    },
                ),
                (
                    SearchOptions {
                        exclude_index: Some(2),
                        ..SearchOptions::default()
                    },
                    SearchError::ExcludedIndexOutOfBounds {
                        index: 2,
                        corpus_len: 2,
                    },
                ),
                (
                    SearchOptions {
                        min_score: Some(f64::NAN),
                        ..SearchOptions::default()
                    },
                    SearchError::InvalidMinScore,
                ),
            ] {
                assert_eq!(
                    many.add_index_filtered(&index, options, None).unwrap_err(),
                    StreamingSearchError::InvalidFilter(error.clone())
                );
                assert_eq!(
                    single.add_index_filtered(&index, options).unwrap_err(),
                    StreamingSearchError::InvalidFilter(error)
                );
                assert_eq!(many.matches(), previous);
                assert_eq!(single.matches(), single_previous);
                assert_eq!(many.rows_seen(), 2);
                assert_eq!(single.rows_seen(), 2);
            }
            let empty = SimilarityIndex::new(Array2::zeros((0, 2)), measure);
            let exclusions = vec![None; queries.nrows() + 1];
            assert_eq!(
                many.add_index_filtered(&empty, SearchOptions::default(), Some(&exclusions)),
                Err(StreamingSearchError::InvalidFilter(
                    SearchError::ExclusionCountMismatch {
                        expected: queries.nrows(),
                        actual: queries.nrows() + 1,
                    }
                ))
            );
            assert_eq!(many.matches(), previous);
            assert_eq!(many.rows_seen(), 2);
            let selection = CandidateSelection::new(index.len(), []).unwrap();
            let options = SearchOptions {
                selection: Some(&selection),
                ..SearchOptions::default()
            };
            many.add_index_filtered(&index, options, None).unwrap();
            single.add_index_filtered(&index, options).unwrap();
            assert_eq!(many.matches(), previous);
            assert_eq!(single.matches(), single_previous);
            assert_eq!(many.rows_seen(), 4);
            assert_eq!(single.rows_seen(), 4);
        }
    }
}

#[test]
fn empty_prepared_shapes_preserve_zero_dimensions_and_query_counts() {
    for measure in SimilarityMeasure::ALL {
        let index = restore(&SimilarityIndex::new(Array2::zeros((3, 0)), measure));
        let empty = restore(&SimilarityIndex::new(Array2::zeros((0, 0)), measure));
        for query_count in [0, 1, 3] {
            let mut many =
                StreamingTopKMany::new(Array2::zeros((query_count, 0)), 5, measure, Some(7));
            many.add_index(&index).unwrap();
            many.add_index(&empty).unwrap();
            assert_eq!(many.rows_seen(), 3);
            assert_eq!(
                many.matches(),
                vec![Vec::<SimilarityMatch>::new(); query_count]
            );
        }
        let mut single = StreamingTopK::new(array![], 5, measure, Some(7));
        single.add_index(&index).unwrap();
        single.add_index(&empty).unwrap();
        assert_eq!(single.rows_seen(), 3);
        assert!(single.matches().is_empty());
    }
}
