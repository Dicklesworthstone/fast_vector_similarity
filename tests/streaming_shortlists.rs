use fast_vector_similarity::{
    batch_similarity, CandidateSelection, SearchOptions, SimilarityIndex, SimilarityMatch,
    SimilarityMeasure, StreamingTopKMany,
};
use ndarray::{s, Array2, ShapeBuilder};
use rayon::ThreadPoolBuilder;

fn reference(
    scores: &[f64], selected: Option<&[usize]>, excluded: Option<usize>, self_id: Option<usize>,
    min_score: Option<f64>, k: usize,
) -> Vec<SimilarityMatch> {
    let mut matches: Vec<_> = scores.iter().enumerate().filter(|&(row, &score)| {
        score.is_finite() && selected.map_or(true, |ids| ids.contains(&row))
            && excluded != Some(row) && self_id != Some(row)
            && min_score.map_or(true, |minimum| score >= minimum)
    }).map(|(index, &score)| SimilarityMatch { index, score }).collect();
    matches.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap().then(a.index.cmp(&b.index)));
    matches.truncate(k);
    matches
}

fn assert_bits(actual: &[Vec<SimilarityMatch>], expected: &[Vec<SimilarityMatch>]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.index, expected.index);
            assert_eq!(actual.score.to_bits(), expected.score.to_bits());
        }
    }
}

fn snapshot(index: &SimilarityIndex) -> Vec<u8> {
    let mut bytes = Vec::new();
    index.write_to(&mut bytes).unwrap();
    bytes
}

#[test]
fn independent_shortlists_match_full_scores_at_every_raw_prepared_and_saved_prefix() {
    let mut corpus = Array2::from_shape_fn((17, 37), |(row, column)| {
        let row = if row == 12 { 1 } else { row };
        ((column * column + (row + 3) * column + row * 7) % 23) as f64 - 11.0
    });
    corpus[(3, 5)] = f64::NAN;
    corpus.row_mut(5).fill(-0.0);
    let mut queries = Array2::from_shape_fn((4, 37).f(), |(row, column)| {
        corpus[([1, 8, 5, 4][row], column)]
    });
    queries[(3, 7)] = f64::NAN;
    let self_ids = [Some(12), Some(8), None, Some(usize::MAX)];
    let excluded = [Some(2), Some(6), Some(9), Some(13)];
    let minimums = [None, Some(0.0), Some(-1.0), Some(0.25)];
    for measure in SimilarityMeasure::ALL {
        let scores: Vec<_> = queries.outer_iter().map(|query| {
            batch_similarity(&query.to_owned(), &corpus, measure, Some(731))
        }).collect();
        let prepared_queries = SimilarityIndex::new(queries.clone(), measure);
        for unrestricted in [false, true] {
            let shortlists = [
                Some(vec![16, 12, 2, 1, 0, 12]),
                (!unrestricted).then_some(vec![16, 12, 8, 4, 3, 0]),
                Some(Vec::new()),
                Some(vec![2, 7, 11, 16]),
            ];
            for workers in [1, 4] {
                ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
                    for k in [1, 6, usize::MAX] {
                        let mut raw = StreamingTopKMany::new(queries.clone(), k, measure, Some(731));
                        let mut prepared = StreamingTopKMany::from_index(&prepared_queries, k, Some(731));
                        let mut saved = StreamingTopKMany::new(queries.clone(), k, measure, Some(731));
                        for (start, end) in [(0, 5), (5, 5), (5, 11), (11, 17)] {
                            let selections: Vec<_> = shortlists.iter().map(|list| list.as_ref().map(|ids| {
                                CandidateSelection::new(end - start, ids.iter().copied()
                                    .filter(|id| (start..end).contains(id)).map(|id| id - start)).unwrap()
                            })).collect();
                            let options: Vec<_> = selections.iter().enumerate().map(|(query, selected)| {
                                SearchOptions {
                                    selection: selected.as_ref(),
                                    exclude_index: excluded[query].filter(|id| (start..end).contains(id))
                                        .map(|id| id - start),
                                    min_score: minimums[query],
                                }
                            }).collect();
                            let block = Array2::from_shape_fn((end - start, 37).f(), |(row, column)| {
                                corpus[(start + row, column)]
                            });
                            raw.add_block_with_options(&block, &options, Some(&self_ids)).unwrap();
                            let index = SimilarityIndex::new(block, measure);
                            prepared.add_index_with_options(&index, &options, Some(&self_ids)).unwrap();
                            saved.add_reader_with_options(snapshot(&index).as_slice(), 2, &options, Some(&self_ids)).unwrap();
                            let expected: Vec<_> = scores.iter().enumerate().map(|(query, scores)| {
                                reference(&scores[..end], shortlists[query].as_deref(), excluded[query],
                                    self_ids[query], minimums[query], k)
                            }).collect();
                            assert_bits(raw.matches(), &expected);
                            assert_bits(prepared.matches(), &expected);
                            assert_bits(saved.matches(), &expected);
                            assert_eq!((raw.rows_seen(), prepared.rows_seen(), saved.rows_seen()), (end, end, end));
                        }
                    }
                });
            }
        }
    }
}

#[test]
fn sampled_shortlists_keep_original_global_ids_across_compaction_and_saved_chunks() {
    let corpus = Array2::from_shape_fn((11, 1013), |(row, column)| {
        ((column * column + (row + 3) * column + row * 7) % 43) as f64
    });
    let queries = Array2::from_shape_fn((3, 1013), |(row, column)| {
        ((column * column + (row + 7) * column + row * 5) % 47) as f64
    });
    let lists = [vec![9, 5, 2, 0, 9], vec![10, 8, 6, 4, 1], Vec::new()];
    let self_ids = [Some(5), Some(1), Some(100)];
    for measure in [SimilarityMeasure::ApproximateDistanceCorrelation, SimilarityMeasure::JensenShannonDependencyMeasure] {
        for seed in [0, 991] {
            let expected: Vec<_> = queries.outer_iter().enumerate().map(|(query, values)| {
                reference(&batch_similarity(&values.to_owned(), &corpus, measure, Some(seed)),
                    Some(&lists[query]), None, self_ids[query], None, 11)
            }).collect();
            let mut stream = StreamingTopKMany::new(queries.clone(), 11, measure, Some(seed));
            for (start, end) in [(0, 3), (3, 11)] {
                let selections: Vec<_> = lists.iter().map(|ids| {
                    CandidateSelection::new(end - start, ids.iter().copied()
                        .filter(|id| (start..end).contains(id)).map(|id| id - start)).unwrap()
                }).collect();
                let options: Vec<_> = selections.iter().map(|selection| SearchOptions {
                    selection: Some(selection), ..SearchOptions::default()
                }).collect();
                let block = corpus.slice(s![start..end, ..]).to_owned();
                if start == 0 {
                    stream.add_block_with_options(&block, &options, Some(&self_ids)).unwrap();
                } else {
                    let index = SimilarityIndex::new(block, measure);
                    stream.add_reader_with_options(snapshot(&index).as_slice(), 3, &options, Some(&self_ids)).unwrap();
                }
            }
            assert_bits(stream.matches(), &expected);
        }
    }
}

#[test]
fn every_query_filter_is_validated_before_early_returns_and_mutation() {
    let corpus = Array2::from_shape_fn((4, 3), |(row, column)| (row + column + 1) as f64);
    let empty = CandidateSelection::new(4, []).unwrap();
    let wrong_rows = CandidateSelection::new(5, [4]).unwrap();
    let good = SearchOptions { selection: Some(&empty), ..SearchOptions::default() };
    for k in [0, 2] {
        let queries = corpus.slice(s![..2, ..]).to_owned();
        let mut stream = StreamingTopKMany::new(queries, k, SimilarityMeasure::CosineSimilarity, Some(4));
        stream.add_block(&corpus).unwrap();
        let before = stream.matches().to_vec();
        let index = SimilarityIndex::new(corpus.clone(), SimilarityMeasure::CosineSimilarity);
        let bytes = snapshot(&index);
        let cases = [
            vec![good],
            vec![good, SearchOptions { selection: Some(&wrong_rows), ..good }],
            vec![good, SearchOptions { exclude_index: Some(4), ..good }],
            vec![good, SearchOptions { min_score: Some(f64::NAN), ..good }],
        ];
        for options in cases {
            assert!(stream.add_block_with_options(&corpus, &options, None).is_err());
            assert!(stream.add_index_with_options(&index, &options, None).is_err());
            assert!(stream.add_reader_with_options(bytes.as_slice(), 2, &options, None).is_err());
            assert_eq!(stream.rows_seen(), 4);
            assert_bits(stream.matches(), &before);
        }
        assert!(stream.add_block_with_options(&corpus, &[good, good], Some(&[None])).is_err());
        assert!(stream.add_reader_with_options(bytes.as_slice(), 0, &[good, good], None).is_err());
        assert!(stream.add_block_with_options(&Array2::zeros((0, 2)), &[good, good], None).is_err());
        let wrong_measure = SimilarityIndex::new(corpus.clone(), SimilarityMeasure::SpearmanRho);
        assert!(stream.add_index_with_options(&wrong_measure, &[good, good], None).is_err());
        assert_eq!(stream.rows_seen(), 4);
        assert_bits(stream.matches(), &before);
    }
    let mut no_queries = StreamingTopKMany::new(Array2::zeros((0, 3)), 0, SimilarityMeasure::CosineSimilarity, None);
    assert!(no_queries.add_block_with_options(&corpus, &[good], None).is_err());
    no_queries.add_block_with_options(&corpus, &[], None).unwrap();
    assert_eq!(no_queries.rows_seen(), 4);
}

#[test]
fn corrupt_saved_shortlists_never_publish_partial_matches_or_row_progress() {
    let corpus = Array2::from_shape_fn((7, 5), |(row, column)| ((row + 3) * column % 11) as f64);
    let index = SimilarityIndex::new(corpus.clone(), SimilarityMeasure::CosineSimilarity);
    let bytes = snapshot(&index);
    let mut bad_checksum = bytes.clone();
    *bad_checksum.last_mut().unwrap() ^= 1;
    let mut trailing = bytes.clone();
    trailing.push(0);
    let truncated = bytes[..bytes.len() - 1].to_vec();
    let empty = CandidateSelection::new(7, []).unwrap();
    let sparse = CandidateSelection::new(7, [0, 3, 6]).unwrap();
    for query_count in [0, 2] {
        for k in [0, 3] {
            for selection in [&empty, &sparse] {
                let options = vec![SearchOptions { selection: Some(selection), ..SearchOptions::default() }; query_count];
                let mut stream = StreamingTopKMany::new(corpus.slice(s![..query_count, ..]).to_owned(), k,
                    SimilarityMeasure::CosineSimilarity, Some(8));
                stream.add_block(&corpus.slice(s![..2, ..]).to_owned()).unwrap();
                let before = stream.matches().to_vec();
                for corrupted in [&bad_checksum, &trailing, &truncated] {
                    assert!(stream.add_reader_with_options(corrupted.as_slice(), 2, &options, None).is_err());
                    assert_eq!(stream.rows_seen(), 2);
                    assert_bits(stream.matches(), &before);
                }
                stream.add_reader_with_options(bytes.as_slice(), 2, &options, None).unwrap();
                assert_eq!(stream.rows_seen(), 9);
            }
        }
    }
}
