use fast_vector_similarity::{
    batch_similarity, CandidateSelection, SearchOptions, SimilarityIndex, SimilarityMatch,
    SimilarityMeasure, StreamingTopKMany,
};
use ndarray::{s, Array2};
use rayon::ThreadPoolBuilder;

const CACHED_MEASURES: [SimilarityMeasure; 6] = [
    SimilarityMeasure::CosineSimilarity,
    SimilarityMeasure::PearsonCorrelation,
    SimilarityMeasure::SpearmanRho,
    SimilarityMeasure::HoeffdingD,
    SimilarityMeasure::NormalizedMutualInformation,
    SimilarityMeasure::JensenShannonDependencyMeasure,
];

// Rank a complete raw score vector independently of prepared indexes, sparse
// scanning, and the streaming heaps. Original IDs define the order of ties.
fn rank(
    scores: &[f64],
    eligible: &[bool],
    excluded: Option<usize>,
    minimum: f64,
    k: usize,
) -> Vec<SimilarityMatch> {
    let mut matches: Vec<_> = scores.iter().enumerate()
        .filter(|&(index, score)| eligible[index] && excluded != Some(index)
            && score.is_finite() && *score >= minimum)
        .map(|(index, &score)| SimilarityMatch { index, score })
        .collect();
    matches.sort_by(|left, right| right.score.partial_cmp(&left.score).unwrap()
        .then(left.index.cmp(&right.index)));
    matches.truncate(k);
    matches
}

fn assert_bits(actual: &[Vec<SimilarityMatch>], expected: &[Vec<SimilarityMatch>]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.index, expected.index);
            assert_eq!(actual.score.to_bits(), expected.score.to_bits(),
                "score changed for original row {}", expected.index);
        }
    }
}

#[test]
fn sparse_preparation_matches_raw_ranking_at_every_mixed_append_prefix() {
    let corpus = Array2::from_shape_fn((19, 43), |(row, column)| {
        // Repeated vectors deliberately exercise original-ID tie ordering.
        let row = if row == 17 { 1 } else { row };
        ((column * column + (row + 3) * column + row * 7) % 29) as f64 - 14.0
    });
    let queries = Array2::from_shape_fn((4, 43), |(row, column)| {
        corpus[([1, 6, 13, 17][row], column)]
    });
    let exclusions = [Some(17), Some(6), Some(1), Some(usize::MAX)];
    let eligible: Vec<_> = (0..19)
        .map(|row| row % 4 != 0 && ![2, 10, 13].contains(&row)).collect();
    for measure in CACHED_MEASURES {
        let scores: Vec<_> = queries.rows().into_iter()
            .map(|query| batch_similarity(&query.to_owned(), &corpus, measure, Some(731)))
            .collect();
        for k in [0, 1, 4, usize::MAX] {
            for minimum in [-2.0, 0.35] {
                let mut stream = StreamingTopKMany::new(queries.clone(), k, measure, Some(731));
                for (append, (start, end)) in [(0, 5), (5, 5), (5, 12), (12, 19)]
                    .into_iter().enumerate()
                {
                    let selection = CandidateSelection::new(end - start,
                        (start..end).rev().filter(|row| row % 4 != 0)
                            .flat_map(|row| [row - start, row - start])).unwrap();
                    let common = [2, 10, 13].into_iter()
                        .find(|row| (start..end).contains(row)).map(|row| row - start);
                    let options = SearchOptions {
                        selection: Some(&selection), exclude_index: common,
                        min_score: Some(minimum),
                    };
                    let block = corpus.slice(s![start..end, ..]).to_owned();
                    if append == 2 {
                        let prepared = SimilarityIndex::new(block, measure);
                        stream.add_index_filtered(&prepared, options, Some(&exclusions)).unwrap();
                    } else {
                        stream.add_block_filtered(&block, options, Some(&exclusions)).unwrap();
                    }
                    let expected: Vec<_> = scores.iter().zip(exclusions)
                        .map(|(scores, excluded)| rank(&scores[..end], &eligible[..end],
                            excluded, minimum, k)).collect();
                    assert_eq!(stream.rows_seen(), end, "{measure:?}");
                    assert_bits(stream.matches(), &expected);
                }
            }
        }
    }
}

#[test]
fn sparse_preparation_preserves_extremes_invalid_rows_and_logical_layouts() {
    let corpus = Array2::from_shape_fn((10, 37), |(row, column)| {
        let coordinate = ((column * column + column * 5) % 17) as f64 - 8.0;
        match row {
            1 => f64::NAN,
            2 => f64::INFINITY,
            3 => coordinate * 1.0e307,
            4 => 0.0,
            5 => 1.0e300,
            6 => coordinate * f64::from_bits(1),
            9 if column == 3 => f64::NEG_INFINITY,
            _ => coordinate,
        }
    });
    let queries = Array2::from_shape_fn((5, 37), |(row, column)| {
        if row == 4 { f64::NAN } else { corpus[([0, 3, 6, 4][row], column)] }
    });
    let fortran = Array2::from_shape_fn((37, 10), |(column, row)| corpus[(row, column)])
        .reversed_axes();
    let reversed = Array2::from_shape_fn((10, 37), |(row, column)| corpus[(9 - row, 36 - column)])
        .slice_move(s![..;-1, ..;-1]);
    let strided = Array2::from_shape_fn((20, 74), |(row, column)| corpus[(row / 2, column / 2)])
        .slice_move(s![..;2, ..;2]);
    let selection = CandidateSelection::new(10, [9, 8, 6, 3, 1, 8]).unwrap();
    let eligible: Vec<_> = (0..10).map(|row| [3, 6, 8, 9].contains(&row)).collect();
    let exclusions = [Some(8), None, Some(6), None, Some(0)];
    for measure in CACHED_MEASURES {
        let expected: Vec<_> = queries.rows().into_iter().zip(exclusions)
            .map(|(query, excluded)| rank(
                &batch_similarity(&query.to_owned(), &corpus, measure, Some(91)),
                &eligible, excluded, -2.0, 10,
            )).collect();
        for block in [&corpus, &fortran, &reversed, &strided] {
            let mut stream = StreamingTopKMany::new(queries.clone(), 10, measure, Some(91));
            stream.add_block_filtered(block, SearchOptions {
                selection: Some(&selection), exclude_index: Some(1), min_score: Some(-2.0),
            }, Some(&exclusions)).unwrap();
            assert_eq!(stream.rows_seen(), 10);
            assert_bits(stream.matches(), &expected);
        }
    }
}

#[test]
fn sampled_sparse_appends_keep_original_global_seed_streams() {
    let corpus = Array2::from_shape_fn((17, 1013), |(row, column)| {
        ((column * column + (row + 3) * column + row * 11) % 47) as f64
    });
    let queries = Array2::from_shape_fn((4, 1013), |(row, column)| {
        ((column * column + (row + 7) * column + row * 3) % 43) as f64
    });
    let selected = [1, 4, 7, 8, 12, 13, 16];
    let eligible: Vec<_> = (0..17).map(|row| selected.contains(&row) && row != 8).collect();
    let exclusions = [Some(13), Some(0), None, Some(7)];
    for measure in [SimilarityMeasure::JensenShannonDependencyMeasure,
        SimilarityMeasure::ApproximateDistanceCorrelation]
    {
        for seed in [0, 991] {
            let expected: Vec<_> = queries.rows().into_iter().zip(exclusions)
                .map(|(query, excluded)| rank(
                    &batch_similarity(&query.to_owned(), &corpus, measure, Some(seed)),
                    &eligible, excluded, -2.0, 6,
                )).collect();
            for workers in [1, 3] {
                ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
                    let mut stream = StreamingTopKMany::new(queries.clone(), 6, measure, Some(seed));
                    for (start, end) in [(0, 3), (3, 10), (10, 17)] {
                        let selection = CandidateSelection::new(end - start, selected.iter().copied()
                            .filter(|row| (start..end).contains(row)).map(|row| row - start)).unwrap();
                        let options = SearchOptions {
                            selection: Some(&selection),
                            exclude_index: (start..end).contains(&8).then(|| 8 - start),
                            min_score: Some(-2.0),
                        };
                        let block = corpus.slice(s![start..end, ..]).to_owned();
                        if start == 3 {
                            let prepared = SimilarityIndex::new(block, measure);
                            stream.add_index_filtered(&prepared, options, Some(&exclusions)).unwrap();
                        } else {
                            stream.add_block_filtered(&block, options, Some(&exclusions)).unwrap();
                        }
                    }
                    assert_eq!(stream.rows_seen(), 17);
                    assert_bits(stream.matches(), &expected);
                });
            }
        }
    }
}

#[test]
fn small_query_partitions_preserve_compact_positions_global_ids_and_exclusions() {
    // Two queries leave spare workers in the six-thread pool. More than 768
    // selected positions survive the common exclusion, so the scan actually
    // partitions candidates instead of using the query-only fallback.
    let prefix_rows = 9;
    let block_rows = 1029;
    let dimensions = 1031;
    let seed = 0xfedc_ba98_7654_3210;
    let k = 32;
    let minimum = 0.0;
    let corpus = Array2::from_shape_fn((prefix_rows + block_rows, dimensions), |(row, column)| {
        ((column * column + (row + 3) * column + row * 11) % 97) as f64
    });
    let excluded_local = [515, 1027];
    let queries = Array2::from_shape_fn((2, dimensions), |(query, column)| {
        corpus[(prefix_rows + excluded_local[query], column)]
    });
    let exclusions = excluded_local.map(|row| Some(prefix_rows + row));
    let common = 5;
    let selection = CandidateSelection::new(block_rows,
        (0..block_rows).rev().filter(|row| row % 4 != 0).flat_map(|row| [row, row]),
    ).unwrap();
    assert!(selection.len() - 1 >= 3 * 256);
    let eligible: Vec<_> = (0..corpus.nrows()).map(|row| {
        row < prefix_rows || ((row - prefix_rows) % 4 != 0 && row - prefix_rows != common)
    }).collect();
    let prefix = corpus.slice(s![..prefix_rows, ..]).to_owned();
    let block = corpus.slice(s![prefix_rows.., ..]).to_owned();
    for measure in CACHED_MEASURES.into_iter()
        .chain([SimilarityMeasure::ApproximateDistanceCorrelation])
    {
        // Full raw score vectors are independent of both the compact prepared
        // rows and SmallQueryPlan's partition/heap bookkeeping. The >1000
        // coordinates also exercise original candidate seeds for sampled work.
        let scores: Vec<_> = queries.rows().into_iter().map(|query| {
            batch_similarity(&query.to_owned(), &corpus, measure, Some(seed))
        }).collect();
        let expected: Vec<_> = scores.iter().zip(exclusions).map(|(scores, excluded)| {
            rank(scores, &eligible, excluded, minimum, k)
        }).collect();
        for workers in [2, 6] {
            ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
                let mut stream = StreamingTopKMany::new(queries.clone(), k, measure, Some(seed));
                stream.add_block_filtered(&prefix, SearchOptions {
                    min_score: Some(minimum), ..SearchOptions::default()
                }, Some(&exclusions)).unwrap();
                let prefix_expected: Vec<_> = scores.iter().zip(exclusions)
                    .map(|(scores, excluded)| rank(&scores[..prefix_rows], &eligible[..prefix_rows],
                        excluded, minimum, k)).collect();
                assert_bits(stream.matches(), &prefix_expected);
                stream.add_block_filtered(&block, SearchOptions {
                    selection: Some(&selection), exclude_index: Some(common), min_score: Some(minimum),
                }, Some(&exclusions)).unwrap();
                assert_eq!(stream.rows_seen(), corpus.nrows(), "{measure:?}, workers={workers}");
                assert_bits(stream.matches(), &expected);
                for (matches, excluded) in stream.matches().iter().zip(exclusions) {
                    assert!(matches.iter().all(|entry| Some(entry.index) != excluded
                        && entry.index != prefix_rows + common && eligible[entry.index]));
                }
            });
        }
    }
}

#[test]
fn sparse_empty_work_preserves_validation_and_append_transactions() {
    let block = Array2::from_shape_fn((8, 7), |(row, column)| ((row * 3 + column * 5) % 11) as f64);
    let selected = CandidateSelection::new(8, [5, 2]).unwrap();
    let empty = CandidateSelection::new(8, []).unwrap();
    let wrong_length = CandidateSelection::new(9, []).unwrap();
    let excluded_only = CandidateSelection::new(8, [5]).unwrap();
    for measure in CACHED_MEASURES {
        for queries in [Array2::zeros((0, 7)), Array2::from_elem((2, 7), f64::NAN),
            block.slice(s![..3, ..]).to_owned()]
        {
            for k in [0, 3] {
                let exclusions = vec![None; queries.nrows()];
                let wrong_exclusions = vec![None; queries.nrows() + 1];
                let mut stream = StreamingTopKMany::new(queries.clone(), k, measure, Some(3));
                stream.add_block(&block).unwrap();
                let previous = stream.matches().to_vec();
                for options in [
                    SearchOptions { selection: Some(&wrong_length), ..SearchOptions::default() },
                    SearchOptions { selection: Some(&empty), exclude_index: Some(8), min_score: None },
                    SearchOptions { selection: Some(&selected), min_score: Some(f64::NAN),
                        exclude_index: None },
                    SearchOptions { selection: Some(&empty), min_score: Some(f64::INFINITY),
                        exclude_index: None },
                ] {
                    assert!(stream.add_block_filtered(&block, options, Some(&exclusions)).is_err());
                    assert_eq!(stream.rows_seen(), 8);
                    assert_bits(stream.matches(), &previous);
                }
                assert!(stream.add_block_filtered(&block, SearchOptions {
                    selection: Some(&empty), ..SearchOptions::default()
                }, Some(&wrong_exclusions)).is_err());
                assert!(stream.add_block_filtered(&Array2::zeros((8, 6)), SearchOptions {
                    selection: Some(&empty), ..SearchOptions::default()
                }, Some(&exclusions)).is_err());
                assert_eq!(stream.rows_seen(), 8);
                assert_bits(stream.matches(), &previous);
                stream.add_block_filtered(&block, SearchOptions {
                    selection: Some(&empty), ..SearchOptions::default()
                }, Some(&exclusions)).unwrap();
                assert_eq!(stream.rows_seen(), 16);
                assert_bits(stream.matches(), &previous);
                stream.add_block_filtered(&block, SearchOptions {
                    selection: Some(&excluded_only), exclude_index: Some(5), min_score: None,
                }, Some(&exclusions)).unwrap();
                assert_eq!(stream.rows_seen(), 24);
                assert_bits(stream.matches(), &previous);
                stream.add_block_filtered(&block, SearchOptions {
                    selection: Some(&selected), ..SearchOptions::default()
                }, Some(&exclusions)).unwrap();
                assert_eq!(stream.rows_seen(), 32);
                assert!(stream.matches().iter().flatten()
                    .all(|entry| entry.index < 8 || entry.index == 26 || entry.index == 29));
            }
        }
    }
}
