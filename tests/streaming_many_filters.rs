use fast_vector_similarity::{
    batch_similarity, CandidateSelection, SearchError, SearchOptions, SimilarityMatch,
    SimilarityMeasure, StreamingSearchError, StreamingTopKMany,
};
use ndarray::{array, s, Array2};
use rayon::ThreadPoolBuilder;

// Independent ranking oracle: filter the complete score vector, then sort it.
fn reference(
    scores: &[f64],
    eligible: &[bool],
    excluded: Option<usize>,
    minimum: f64,
    k: usize,
) -> Vec<SimilarityMatch> {
    let mut hits: Vec<_> = scores
        .iter()
        .enumerate()
        .filter(|&(row, score)| {
            eligible[row] && excluded != Some(row) && score.is_finite() && *score >= minimum
        })
        .map(|(index, &score)| SimilarityMatch { index, score })
        .collect();
    hits.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap()
            .then(a.index.cmp(&b.index))
    });
    hits.truncate(k);
    hits
}

#[test]
fn every_metric_matches_filtered_full_scores_at_each_stream_prefix() {
    let corpus = Array2::from_shape_fn((13, 37), |(row, column)| {
        ((column * column + (row + 3) * column + row * 7) % 29) as f64 - 14.0
    });
    let queries = Array2::from_shape_fn((4, 37), |(row, column)| corpus[(row * 4, column)]);
    let exclusions = [Some(0), Some(4), None, Some(12)];
    let eligible: Vec<_> = (0..13).map(|row| row % 3 != 1 && row != 3).collect();
    for measure in SimilarityMeasure::ALL {
        let scores: Vec<_> = queries
            .rows()
            .into_iter()
            .map(|query| batch_similarity(&query.to_owned(), &corpus, measure, Some(193)))
            .collect();
        for count in [1, 4] {
            for k in [1, 5, 40] {
                for minimum in [-1.0, 0.35] {
                    for sizes in [vec![13], vec![0, 4, 0, 3, 6, 0]] {
                        let mut stream = StreamingTopKMany::new(
                            queries.slice(s![..count, ..]).to_owned(),
                            k,
                            measure,
                            Some(193),
                        );
                        let mut start = 0;
                        for size in sizes {
                            let end = start + size;
                            let selection = CandidateSelection::new(
                                size,
                                (0..size)
                                    .filter(|&local| (start + local) % 3 != 1)
                                    .rev()
                                    .flat_map(|local| [local, local]),
                            )
                            .unwrap();
                            let options = SearchOptions {
                                selection: Some(&selection),
                                exclude_index: (start..end).contains(&3).then(|| 3 - start),
                                min_score: Some(minimum),
                            };
                            stream
                                .add_block_filtered(
                                    &corpus.slice(s![start..end, ..]).to_owned(),
                                    options,
                                    Some(&exclusions[..count]),
                                )
                                .unwrap();
                            let expected: Vec<_> = scores[..count]
                                .iter()
                                .zip(&exclusions[..count])
                                .map(|(scores, &excluded)| {
                                    reference(&scores[..end], &eligible[..end], excluded, minimum, k)
                                })
                                .collect();
                            assert_eq!(stream.rows_seen(), end);
                            assert_eq!(
                                stream.matches(),
                                expected,
                                "{measure:?}, queries={count}, k={k}, min={minimum}, rows={end}"
                            );
                            start = end;
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn global_self_ids_keep_seeded_scores_across_layouts_workers_and_query_order() {
    let queries = Array2::from_shape_fn((3, 1013), |(row, column)| {
        ((column * column + (row + 7) * column + row * 3) % 43) as f64
    });
    let corpus = Array2::from_shape_fn((7, 1013), |(row, column)| {
        ((column * column + (row + 3) * column + row * 11) % 47) as f64
    });
    let exclusions = [Some(5), None, Some(0)];
    let eligible = [true, false, true, true, false, true, false];
    for measure in [
        SimilarityMeasure::ApproximateDistanceCorrelation,
        SimilarityMeasure::JensenShannonDependencyMeasure,
    ] {
        let expected: Vec<_> = queries
            .rows()
            .into_iter()
            .zip(exclusions)
            .map(|(query, excluded)| {
                reference(
                    &batch_similarity(&query.to_owned(), &corpus, measure, Some(991)),
                    &eligible,
                    excluded,
                    -2.0,
                    7,
                )
            })
            .collect();
        for workers in [1, 3] {
            ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| {
                    let mut stream = StreamingTopKMany::new(queries.clone(), 7, measure, Some(991));
                    let mut reordered = StreamingTopKMany::new(
                        queries.slice(s![..;-1, ..]).to_owned(),
                        7,
                        measure,
                        Some(991),
                    );
                    let reverse_exclusions = [exclusions[2], exclusions[1], exclusions[0]];
                    for (start, end) in [(0, 2), (2, 2), (2, 7)] {
                        let block = Array2::from_shape_fn(
                            (queries.ncols(), end - start),
                            |(column, row)| corpus[(start + row, column)],
                        )
                        .reversed_axes();
                        let selection = CandidateSelection::new(
                            end - start,
                            (start..end)
                                .filter(|&row| row != 1 && row != 4)
                                .map(|row| row - start),
                        )
                        .unwrap();
                        let options = SearchOptions {
                            selection: Some(&selection),
                            exclude_index: (start..end).contains(&6).then(|| 6 - start),
                            min_score: Some(-2.0),
                        };
                        stream
                            .add_block_filtered(&block, options, Some(&exclusions))
                            .unwrap();
                        reordered
                            .add_block_filtered(&block, options, Some(&reverse_exclusions))
                            .unwrap();
                    }
                    assert_eq!(stream.rows_seen(), 7);
                    assert_eq!(stream.matches(), expected);
                    assert_eq!(
                        reordered.matches(),
                        expected.iter().rev().cloned().collect::<Vec<_>>()
                    );
                });
        }
    }
}

#[test]
fn filters_precede_top_k_and_exclude_ids_without_removing_duplicate_vectors() {
    let block = array![
        [1.0, 0.0],
        [2.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
        [-2.0, 0.0],
        [0.0, -1.0],
    ];
    let mut stream = StreamingTopKMany::new(
        array![[1.0, 0.0], [-1.0, 0.0]],
        1,
        SimilarityMeasure::CosineSimilarity,
        None,
    );
    stream
        .add_block_filtered(
            &block,
            SearchOptions {
                exclude_index: Some(1),
                min_score: Some(0.0),
                ..SearchOptions::default()
            },
            Some(&[Some(0), Some(3)]),
        )
        .unwrap();
    // Query 0 loses both unrestricted winners but still gets row 2. Query 1
    // excludes self row 3 while retaining its identical vector in row 4.
    let expected = vec![
        vec![SimilarityMatch { index: 2, score: 0.0 }],
        vec![SimilarityMatch { index: 4, score: 1.0 }],
    ];
    assert_eq!(stream.matches(), expected);
    let empty = CandidateSelection::new(6, []).unwrap();
    stream
        .add_block_filtered(
            &block,
            SearchOptions { selection: Some(&empty), ..SearchOptions::default() },
            Some(&[Some(0), Some(3)]),
        )
        .unwrap();
    assert_eq!(stream.rows_seen(), 12);
    assert_eq!(stream.matches(), expected);
    // A later threshold and exclusions do not retroactively remove old hits.
    stream
        .add_block_filtered(
            &array![[0.0, 1.0]],
            SearchOptions { min_score: Some(1.0), ..SearchOptions::default() },
            Some(&[Some(2), Some(4)]),
        )
        .unwrap();
    assert_eq!(stream.rows_seen(), 13);
    assert_eq!(stream.matches(), expected);
    // Those same IDs are now in the past, so eligible later duplicates stay.
    stream
        .add_block_filtered(&block, SearchOptions::default(), Some(&[Some(0), Some(3)]))
        .unwrap();
    assert_eq!(stream.matches()[0], [SimilarityMatch { index: 13, score: 1.0 }]);
    assert_eq!(stream.matches()[1], [SimilarityMatch { index: 4, score: 1.0 }]);
    assert_eq!(stream.rows_seen(), 19);
}

#[test]
fn every_filter_is_validated_transactionally_even_when_no_scores_are_needed() {
    let block = array![[1.0, 0.0], [0.0, 1.0]];
    let wrong_length = CandidateSelection::new(3, [0]).unwrap();
    let empty = CandidateSelection::new(2, []).unwrap();
    for queries in [
        Array2::zeros((0, 2)),
        array![[1.0, 0.0]],
        array![[1.0, 0.0], [0.0, 1.0], [f64::NAN, 0.0]],
        Array2::zeros((3, 2)),
    ] {
        for k in [0, 3] {
            let mut stream = StreamingTopKMany::new(
                queries.clone(), k, SimilarityMeasure::CosineSimilarity, None,
            );
            stream.add_block(&block).unwrap();
            let before = stream.matches().to_vec();
            // The final corpus length is unknown; arbitrary future IDs are valid.
            let exclusions = vec![Some(usize::MAX); stream.len()];
            for (options, expected) in [
                (SearchOptions { selection: Some(&wrong_length), ..SearchOptions::default() },
                 SearchError::SelectionCorpusMismatch { expected: 2, actual: 3 }),
                (SearchOptions { exclude_index: Some(2), ..SearchOptions::default() },
                 SearchError::ExcludedIndexOutOfBounds { index: 2, corpus_len: 2 }),
                (SearchOptions { selection: Some(&empty), min_score: Some(f64::NAN),
                                 ..SearchOptions::default() }, SearchError::InvalidMinScore),
                (SearchOptions { min_score: Some(f64::INFINITY), ..SearchOptions::default() },
                 SearchError::InvalidMinScore),
                (SearchOptions { min_score: Some(f64::NEG_INFINITY), ..SearchOptions::default() },
                 SearchError::InvalidMinScore),
            ] {
                assert_eq!(
                    stream.add_block_filtered(&block, options, Some(&exclusions)),
                    Err(StreamingSearchError::InvalidFilter(expected))
                );
                assert_eq!(stream.rows_seen(), 2);
                assert_eq!(stream.matches(), before);
            }
            let wrong_count = vec![None; stream.len() + 1];
            for candidates in [&block, &Array2::zeros((0, 2))] {
                assert_eq!(
                    stream.add_block_filtered(candidates, SearchOptions::default(), Some(&wrong_count)),
                    Err(StreamingSearchError::InvalidFilter(SearchError::ExclusionCountMismatch {
                        expected: stream.len(), actual: wrong_count.len(),
                    }))
                );
                assert_eq!(stream.rows_seen(), 2);
                assert_eq!(stream.matches(), before);
            }
            assert_eq!(
                stream.add_block_filtered(&Array2::zeros((0, 3)),
                    SearchOptions { min_score: Some(f64::NAN), ..SearchOptions::default() },
                    Some(&wrong_count)),
                Err(StreamingSearchError::BlockDimensionMismatch { expected: 2, actual: 3 })
            );
            assert_eq!(stream.rows_seen(), 2);
            assert_eq!(stream.matches(), before);
            stream.add_block_filtered(&Array2::zeros((0, 2)),
                SearchOptions::default(), Some(&exclusions)).unwrap();
            assert_eq!(stream.rows_seen(), 2);
            assert_eq!(stream.matches(), before);
            stream.add_block_filtered(&block, SearchOptions::default(), Some(&exclusions)).unwrap();
            assert_eq!(stream.rows_seen(), 4);
        }
    }
}

#[test]
fn mixed_shortlists_keep_original_seeded_ids_across_raw_prepared_and_saved_appends() {
    use fast_vector_similarity::SimilarityIndex;

    let rows = Array2::from_shape_fn((11, 1013), |(row, col)| {
        ((col * col + (row + 3) * col + 7 * row) % 41) as f64 - 20.0
    });
    let queries = rows.slice(s![..;3, ..;-1]).to_owned();
    let exclusions = [Some(4), Some(8), None, Some(usize::MAX)];
    let mins = [-1., 0.1, 0.0, -1.];
    for measure in SimilarityMeasure::ALL {
        let scores: Vec<_> = queries.rows().into_iter().map(|query| {
            batch_similarity(&query.to_owned(), &rows, measure, Some(413))
        }).collect();
        for chunk in [1, 4] {
            let mut stream = StreamingTopKMany::new(queries.clone(), 5, measure, Some(413));
            let mut eligible = vec![vec![false; rows.nrows()]; queries.nrows()];
            for (step, (start, end)) in [(0, 3), (3, 6), (6, 11)].into_iter().enumerate() {
                let block = rows.slice(s![start..end, ..]).to_owned();
                let size = end - start;
                let sparse = CandidateSelection::new(size, [size - 1, 0, size - 1]).unwrap();
                let empty = CandidateSelection::new(size, []).unwrap();
                let alternate = CandidateSelection::new(size, (1..size).step_by(2)).unwrap();
                let selections = [Some(&sparse), None, Some(&empty), Some(&alternate)];
                let options: Vec<_> = selections.iter().enumerate().map(|(q, &selection)| {
                    for local in 0..size {
                        eligible[q][start + local] = local != 1 && selection.map_or(true, |s| {
                            s.indices().binary_search(&local).is_ok()
                        });
                    }
                    SearchOptions { selection, exclude_index: Some(1), min_score: Some(mins[q]) }
                }).collect();
                match step {
                    0 => stream.add_block_with_options(&block, &options, Some(&exclusions)).unwrap(),
                    1 => stream.add_index_with_options(&SimilarityIndex::new(block, measure), &options, Some(&exclusions)).unwrap(),
                    _ => {
                        let mut bytes = Vec::new();
                        SimilarityIndex::new(block, measure).write_to(&mut bytes).unwrap();
                        stream.add_reader_with_options(bytes.as_slice(), chunk, &options, Some(&exclusions)).unwrap();
                    }
                }
                assert_eq!(stream.rows_seen(), end);
                for q in 0..queries.nrows() {
                    assert_eq!(stream.matches()[q], reference(
                        &scores[q][..end], &eligible[q][..end], exclusions[q], mins[q], 5
                    ), "{measure:?}, step {step}, query {q}, chunk {chunk}");
                }
            }
        }
    }
}

#[test]
fn malformed_shortlists_and_late_corruption_preserve_all_stream_results() {
    use fast_vector_similarity::SimilarityIndex;
    let rows = array![[1., 0.], [0., 1.], [-1., 0.]];
    let measure = SimilarityMeasure::CosineSimilarity;
    let index = SimilarityIndex::new(rows.clone(), measure);
    let mut corrupted = Vec::new();
    index.write_to(&mut corrupted).unwrap();
    *corrupted.last_mut().unwrap() ^= 1;
    let small = CandidateSelection::new(2, []).unwrap();
    let bad = SearchOptions { selection: Some(&small), ..Default::default() };
    for k in [0, 2] {
        let mut stream = StreamingTopKMany::new(rows.clone(), k, measure, None);
        stream.add_index(&index).unwrap();
        let before = stream.matches().to_vec();
        let valid = [SearchOptions::default(); 3];
        assert!(stream.add_block_with_options(&rows, &valid[..2], None).is_err());
        assert!(stream.add_index_with_options(&index, &[valid[0], valid[1], bad], None).is_err());
        assert!(stream.add_block_with_options(&rows, &valid, Some(&[None; 2])).is_err());
        assert!(stream.add_reader_with_options(corrupted.as_slice(), 1, &valid, None).is_err());
        assert_eq!(stream.rows_seen(), 3);
        assert_eq!(stream.matches(), before);
    }
}
