use fast_vector_similarity::{
    batch_similarity, exact_hoeffdings_d_func, CandidateSelection, SearchOptions, SimilarityIndex,
    SimilarityMatch, SimilarityMeasure, StreamingTopKMany,
};
use ndarray::{s, Array2, ShapeBuilder};
use rayon::ThreadPoolBuilder;

fn ranked(
    scores: impl IntoIterator<Item = f64>,
    k: usize,
    eligible: impl Fn(usize) -> bool,
    minimum: Option<f64>,
) -> Vec<SimilarityMatch> {
    let mut matches: Vec<_> = scores.into_iter().enumerate()
        .filter(|&(row, score)| {
            eligible(row) && score.is_finite() && minimum.map_or(true, |floor| score >= floor)
        })
        .map(|(index, score)| SimilarityMatch { index, score })
        .collect();
    matches.sort_by(|a, b| {
        b.score.partial_cmp(&a.score).unwrap().then_with(|| a.index.cmp(&b.index))
    });
    matches.truncate(k);
    matches
}

#[test]
fn raw_hoeffding_batches_reuse_ranked_blocks_without_changing_filtered_prefixes() {
    // Ties, undefined observations, and small widths exercise the semantics
    // that a shared candidate preparation must preserve for every query.
    for dimensions in [0, 4, 37] {
        let mut corpus = Array2::from_shape_fn((19, dimensions), |(row, column)| {
            ((column * column + (row % 7 + 3) * column + row % 5) % 11) as f64
        });
        corpus.row_mut(7).fill(-0.0);
        if dimensions != 0 {
            corpus[(8, dimensions - 1)] = f64::NAN;
            corpus[(10, 0)] = f64::INFINITY;
            let extremes = [-f64::MAX, f64::MAX, -0.0, 0.0, f64::from_bits(1)];
            for (column, value) in corpus.row_mut(12).iter_mut().enumerate() {
                *value = extremes[column % extremes.len()];
            }
        }
        let queries = Array2::from_shape_fn((3, dimensions), |(row, column)| {
            corpus[([1, 7, 8][row], column)]
        });
        let exclusions = [Some(1), Some(7), Some(18)];
        let scores: Vec<Vec<_>> = queries.outer_iter().map(|query| {
            corpus.outer_iter().map(|candidate| {
                exact_hoeffdings_d_func(&query.to_owned(), &candidate.to_owned())
            }).collect()
        }).collect();
        for workers in [1, 4] {
            ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
                let mut raw = StreamingTopKMany::new(
                    queries.clone(), 5, SimilarityMeasure::HoeffdingD, Some(891),
                );
                let mut prepared = StreamingTopKMany::new(
                    queries.clone(), 5, SimilarityMeasure::HoeffdingD, Some(891),
                );
                for (start, end) in [(0, 6), (6, 6), (6, 13), (13, 19)] {
                    let block = Array2::from_shape_fn((end - start, dimensions).f(), |(r, c)| {
                        corpus[(start + r, c)]
                    });
                    let selection = CandidateSelection::new(
                        end - start,
                        (start..end).filter(|row| row % 3 != 2).map(|row| row - start),
                    ).unwrap();
                    let options = SearchOptions {
                        selection: Some(&selection),
                        exclude_index: (start..end).contains(&4).then(|| 4 - start),
                        min_score: Some(-0.5),
                    };
                    raw.add_block_filtered(&block, options, Some(&exclusions)).unwrap();
                    let index = SimilarityIndex::new(block, SimilarityMeasure::HoeffdingD);
                    prepared.add_index_filtered(&index, options, Some(&exclusions)).unwrap();
                    let expected: Vec<_> = scores.iter().zip(exclusions).map(|(scores, excluded)| {
                        ranked(scores[..end].iter().copied(), 5, |row| {
                            row % 3 != 2 && row != 4 && excluded != Some(row)
                        }, Some(-0.5))
                    }).collect();
                    assert_eq!(raw.rows_seen(), end);
                    assert_eq!(raw.matches(), expected, "dimensions={dimensions}, workers={workers}");
                    assert_eq!(prepared.matches(), expected);
                }
            });
        }
    }
}

fn assert_scores(actual: &Array2<f64>, expected: &[Vec<f64>]) {
    assert_eq!(actual.nrows(), expected.len());
    for (actual, expected) in actual.outer_iter().zip(expected) {
        assert_eq!(actual.len(), expected.len());
        for (&actual, &expected) in actual.iter().zip(expected) {
            assert!(actual.is_nan() && expected.is_nan() || actual.to_bits() == expected.to_bits(),
                "score changed: {actual:?} != {expected:?}");
        }
    }
}

fn assert_matches(actual: &[Vec<SimilarityMatch>], expected: &[Vec<SimilarityMatch>]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.index, expected.index);
            assert_eq!(actual.score.to_bits(), expected.score.to_bits());
        }
    }
}

#[test]
fn small_query_batches_preserve_every_metric_filters_and_saved_streams() {
    // More than 512 selected candidates exercises candidate partitioning in
    // the eight-worker pool. The one-worker pool uses the original row scan.
    let mut corpus = Array2::from_shape_fn((1033, 19), |(row, column)| {
        ((column * column + (row % 31 + 3) * column + row % 17) % 29) as f64 - 14.0
    });
    let duplicate = corpus.row(0).to_owned();
    corpus.row_mut(66).assign(&duplicate);
    corpus.row_mut(33).fill(-0.0);
    corpus[(15, 7)] = f64::NAN;
    corpus[(21, 18)] = f64::INFINITY;
    let mut queries = Array2::from_shape_fn((3, 19).f(), |(row, column)| {
        corpus[([0, 137, 15][row], column)]
    });
    queries[(2, 0)] = f64::NAN;
    let exclusions = [Some(0), Some(137), None];
    let selection = CandidateSelection::new(
        corpus.nrows(), (0..corpus.nrows()).rev().filter(|row| row % 3 != 1),
    ).unwrap();
    let tiny_selection = CandidateSelection::new(corpus.nrows(), [999, 66, 0, 33, 66]).unwrap();
    for measure in SimilarityMeasure::ALL {
        let scores: Vec<_> = queries.outer_iter().map(|query| {
            batch_similarity(&query.to_owned(), &corpus, measure, Some(124))
        }).collect();
        let index = SimilarityIndex::new(corpus.clone(), measure);
        let prepared_queries = SimilarityIndex::new(queries.clone(), measure);
        let tail = SimilarityIndex::new(corpus.slice(s![17.., ..]).to_owned(), measure);
        let mut saved_tail = Vec::new();
        tail.write_to(&mut saved_tail).unwrap();
        for workers in [1, 8] {
            ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
                assert_scores(&index.scores_many(&queries, Some(124)), &scores);
                assert_scores(&index.scores_index(&prepared_queries, Some(124)).unwrap(), &scores);
                for selected in [None, Some(&selection), Some(&tiny_selection)] {
                    let options = SearchOptions {
                        selection: selected, exclude_index: Some(66), min_score: Some(-0.25),
                    };
                    let expected: Vec<_> = scores.iter().zip(exclusions).map(|(scores, excluded)| {
                        ranked(scores.iter().copied(), 17, |row| {
                            row != 66 && excluded != Some(row)
                                && selected.map_or(true, |s| s.indices().contains(&row))
                        }, options.min_score)
                    }).collect();
                    assert_matches(&index.top_k_many_filtered(
                        &queries, 17, Some(124), options, Some(&exclusions),
                    ).unwrap(), &expected);
                    assert_matches(&index.top_k_index_filtered(
                        &prepared_queries, 17, Some(124), options, Some(&exclusions),
                    ).unwrap(), &expected);
                }

                let mut raw = StreamingTopKMany::new(queries.clone(), 17, measure, Some(124));
                let mut prepared = StreamingTopKMany::from_index(
                    &prepared_queries, 17, Some(124),
                );
                let mut saved = StreamingTopKMany::new(queries.clone(), 17, measure, Some(124));
                for (start, end) in [(0, 17), (17, 1033)] {
                    let selected = CandidateSelection::new(
                        end - start,
                        (start..end).filter(|row| row % 3 != 1).map(|row| row - start),
                    ).unwrap();
                    let options = SearchOptions {
                        selection: Some(&selected),
                        exclude_index: (start..end).contains(&66).then(|| 66 - start),
                        min_score: Some(-0.25),
                    };
                    let block = Array2::from_shape_fn((end - start, 19).f(), |(r, c)| {
                        corpus[(start + r, c)]
                    });
                    raw.add_block_filtered(&block, options, Some(&exclusions)).unwrap();
                    prepared.add_index_filtered(
                        &SimilarityIndex::new(block.clone(), measure), options, Some(&exclusions),
                    ).unwrap();
                    if start == 0 {
                        saved.add_block_filtered(&block, options, Some(&exclusions)).unwrap();
                    } else {
                        saved.add_reader_filtered(
                            saved_tail.as_slice(), 1016, options, Some(&exclusions),
                        ).unwrap();
                    }
                    let expected: Vec<_> = scores.iter().zip(exclusions).map(|(scores, excluded)| {
                        ranked(scores[..end].iter().copied(), 17, |row| {
                            row % 3 != 1 && row != 66 && excluded != Some(row)
                        }, Some(-0.25))
                    }).collect();
                    assert_matches(raw.matches(), &expected);
                    assert_matches(prepared.matches(), &expected);
                    assert_matches(saved.matches(), &expected);
                    assert_eq!((raw.rows_seen(), prepared.rows_seen(), saved.rows_seen()), (end, end, end));
                }
            });
        }
    }
}

#[test]
fn sampled_small_batches_keep_global_seeded_scores_across_candidate_partitions() {
    let measure = SimilarityMeasure::ApproximateDistanceCorrelation;
    // Activate actual subsampling as well as the candidate partition planner.
    let corpus = Array2::from_shape_fn((529, 1001), |(row, column)| {
        ((column * column + (row % 31 + 7) * column + row * 11) % 67) as f64
    });
    let queries = Array2::from_shape_fn((2, 1001), |(row, column)| {
        ((column * column + (row + 13) * column + row * 17) % 61) as f64
    });
    let exclusions = [Some(3), None];
    let scores: Vec<_> = queries.outer_iter().map(|query| {
        batch_similarity(&query.to_owned(), &corpus, measure, Some(443))
    }).collect();
    let expected: Vec<_> = scores.iter().zip(exclusions).map(|(scores, excluded)| {
        ranked(scores.iter().copied(), 9, |row| excluded != Some(row), None)
    }).collect();
    ThreadPoolBuilder::new().num_threads(8).build().unwrap().install(|| {
        let index = SimilarityIndex::new(corpus.clone(), measure);
        assert_scores(&index.scores_many(&queries, Some(443)), &scores);
        assert_matches(&index.top_k_many_filtered(
            &queries, 9, Some(443), SearchOptions::default(), Some(&exclusions),
        ).unwrap(), &expected);
        let mut stream = StreamingTopKMany::new(queries, 9, measure, Some(443));
        for (start, end) in [(0, 17), (17, 529)] {
            stream.add_block_filtered(
                &corpus.slice(s![start..end, ..]).to_owned(),
                SearchOptions::default(), Some(&exclusions),
            ).unwrap();
        }
        assert_matches(stream.matches(), &expected);
    });
}
