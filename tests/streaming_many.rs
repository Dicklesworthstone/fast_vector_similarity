use fast_vector_similarity::{
    batch_similarity, SimilarityMatch, SimilarityMeasure, StreamingSearchError, StreamingTopK,
    StreamingTopKMany,
};
use ndarray::{array, s, Array1, Array2};
use rayon::ThreadPoolBuilder;

// Independent selection oracle: keep the full score vector and fully sort
// finite rows instead of using either production top-k/merge implementation.
fn reference(scores: &[f64], k: usize) -> Vec<SimilarityMatch> {
    let mut ranked: Vec<_> = scores
        .iter()
        .enumerate()
        .filter(|(_, score)| score.is_finite())
        .map(|(index, &score)| SimilarityMatch { index, score })
        .collect();
    ranked.sort_by(|left, right| {
        right
            .score
            .partial_cmp(&left.score)
            .unwrap()
            .then_with(|| left.index.cmp(&right.index))
    });
    ranked.truncate(k);
    ranked
}

fn full_scores(
    queries: &Array2<f64>,
    candidates: &Array2<f64>,
    measure: SimilarityMeasure,
    seed: u64,
) -> Vec<Vec<f64>> {
    queries
        .rows()
        .into_iter()
        .map(|query| batch_similarity(&query.to_owned(), candidates, measure, Some(seed)))
        .collect()
}

#[test]
fn every_metric_and_prefix_matches_full_scores_across_block_boundaries() {
    let queries = Array2::from_shape_fn((4, 37), |(row, column)| {
        if row == 0 {
            0.0
        } else {
            ((column * (row + 5) + column * column + row * 3) % 19) as f64 - 9.0
        }
    });
    let candidates = Array2::from_shape_fn((13, 37), |(row, column)| {
        ((column * (row + 3) + column * column + row * 7) % 23) as f64 - 11.0
    });
    let partitions = [vec![13], vec![1; 13], vec![0, 4, 0, 1, 6, 2, 0]];
    for measure in SimilarityMeasure::ALL {
        let scores = full_scores(&queries, &candidates, measure, 192);
        for k in [0, 1, 5, 32, usize::MAX] {
            for sizes in &partitions {
                let mut stream = StreamingTopKMany::new(queries.clone(), k, measure, Some(192));
                assert_eq!(stream.len(), 4);
                assert!(!stream.is_empty());
                assert_eq!(stream.dimensions(), 37);
                assert_eq!(stream.k(), k);
                assert_eq!(stream.measure(), measure);
                assert_eq!(stream.rows_seen(), 0);
                assert_eq!(stream.matches(), vec![Vec::new(); 4]);
                let mut end = 0;
                for &size in sizes {
                    let start = end;
                    end += size;
                    stream
                        .add_block(&candidates.slice(s![start..end, ..]).to_owned())
                        .unwrap();
                    let expected: Vec<_> = scores
                        .iter()
                        .map(|scores| reference(&scores[..end], k))
                        .collect();
                    assert_eq!(stream.rows_seen(), end);
                    assert_eq!(
                        stream.matches(),
                        expected,
                        "measure={measure:?}, k={k}, partition={sizes:?}, end={end}"
                    );
                }
                let expected: Vec<_> = scores.iter().map(|scores| reference(scores, k)).collect();
                assert_eq!(end, candidates.nrows());
                assert_eq!(stream.into_matches(), expected);
            }
        }
    }
}

#[test]
fn one_query_matches_single_stream_and_many_queries_reuse_the_same_seed() {
    let queries = Array2::from_shape_fn((3, 29), |(row, column)| {
        ((column * (row + 5) + column * column + row * 3) % 17) as f64 - 8.0
    });
    let candidates = Array2::from_shape_fn((8, 29), |(row, column)| {
        ((column * (row + 3) + column * column + row * 7) % 23) as f64 - 11.0
    });
    for measure in SimilarityMeasure::ALL {
        let expected: Vec<_> = full_scores(&queries, &candidates, measure, 78)
            .iter()
            .map(|scores| reference(scores, 5))
            .collect();
        for threads in [1, 3] {
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let mut many = StreamingTopKMany::new(queries.clone(), 5, measure, Some(78));
                    let mut reordered = StreamingTopKMany::new(
                        queries.slice(s![..;-1, ..]).to_owned(),
                        5,
                        measure,
                        Some(78),
                    );
                    let mut one = StreamingTopKMany::new(
                        queries.slice(s![1..2, ..]).to_owned(),
                        5,
                        measure,
                        Some(78),
                    );
                    let mut single =
                        StreamingTopK::new(queries.row(1).to_owned(), 5, measure, Some(78));
                    for (start, end) in [(0, 0), (0, 3), (3, 5), (5, 8)] {
                        let block = candidates.slice(s![start..end, ..]).to_owned();
                        many.add_block(&block).unwrap();
                        reordered.add_block(&block).unwrap();
                        one.add_block(&block).unwrap();
                        single.add_block(&block).unwrap();
                        assert_eq!(one.matches()[0], single.matches());
                        assert_eq!(one.matches()[0], many.matches()[1]);
                    }
                    assert_eq!(many.matches(), expected);
                    assert_eq!(one.matches()[0], expected[1]);
                    assert_eq!(
                        reordered.into_matches(),
                        expected.iter().rev().cloned().collect::<Vec<_>>()
                    );
                });
        }
    }
}

#[test]
fn sampled_distance_keeps_global_ids_for_every_query_and_worker_count() {
    // Over 1,000 coordinates activates randomized sampling. Retaining all
    // candidate rows checks each seeded score, not just the winning IDs.
    let queries = Array2::from_shape_fn((2, 1013), |(row, column)| {
        ((column * (row + 13) + column * column + row * 11) % 71) as f64
    });
    let candidates = Array2::from_shape_fn((4, 1013), |(row, column)| {
        ((column * (row + 2) + column * column * (row + 1) + 7) % 83) as f64
    });
    let measure = SimilarityMeasure::ApproximateDistanceCorrelation;
    let expected: Vec<_> = full_scores(&queries, &candidates, measure, 981)
        .iter()
        .map(|scores| reference(scores, 4))
        .collect();
    for threads in [1, 3] {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                for sizes in [vec![4], vec![1, 0, 2, 1]] {
                    let mut stream = StreamingTopKMany::new(queries.clone(), 4, measure, Some(981));
                    let mut start = 0;
                    for size in sizes {
                        let end = start + size;
                        stream
                            .add_block(&candidates.slice(s![start..end, ..]).to_owned())
                            .unwrap();
                        start = end;
                    }
                    assert_eq!(stream.rows_seen(), 4);
                    assert_eq!(stream.matches(), expected);
                }
            });
    }
}

fn layouts(values: &Array2<f64>) -> Vec<Array2<f64>> {
    let (rows, columns) = values.dim();
    let mut padded = Array2::from_elem((rows * 2, columns * 2), f64::NAN);
    for ((row, column), &value) in values.indexed_iter() {
        padded[(2 * row, 2 * column)] = value;
    }
    let strided = padded.slice_move(s![..;2, ..;2]);
    let reversed = Array2::from_shape_fn(values.dim(), |(row, column)| {
        values[(rows - row - 1, columns - column - 1)]
    })
    .slice_move(s![..;-1, ..;-1]);
    let column_major =
        Array2::from_shape_fn((columns, rows), |(column, row)| values[(row, column)])
            .reversed_axes();
    vec![strided, reversed, column_major]
}

#[test]
fn queries_and_prepared_blocks_follow_nonstandard_logical_layouts() {
    let queries = Array2::from_shape_fn((3, 19), |(row, column)| {
        ((column * (row + 5) + column * column + row * 3) % 13) as f64 - 6.0
    });
    let candidates = Array2::from_shape_fn((7, 19), |(row, column)| {
        ((column * (row + 3) + column * column + row * 7) % 17) as f64 - 8.0
    });
    for measure in SimilarityMeasure::ALL {
        let expected: Vec<_> = full_scores(&queries, &candidates, measure, 13)
            .iter()
            .map(|scores| reference(scores, 4))
            .collect();
        for queries in layouts(&queries) {
            for candidates in layouts(&candidates) {
                let mut stream = StreamingTopKMany::new(queries.clone(), 4, measure, Some(13));
                stream
                    .add_block(&candidates.clone().slice_move(s![..3, ..]))
                    .unwrap();
                stream
                    .add_block(&candidates.slice_move(s![3.., ..]))
                    .unwrap();
                assert_eq!(stream.matches(), expected, "measure={measure:?}");
            }
        }
    }
}

#[test]
fn global_ties_and_undefined_rows_preserve_independent_query_results() {
    let queries = array![[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0], [f64::NAN, 2.0]];
    let candidates = array![
        [0.0, 0.0],
        [f64::NAN, 0.0],
        [2.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [f64::INFINITY, 1.0],
        [-1.0, 0.0],
        [3.0, 0.0],
        [0.0, -1.0],
    ];
    let measure = SimilarityMeasure::CosineSimilarity;
    let expected: Vec<_> = full_scores(&queries, &candidates, measure, 15)
        .iter()
        .map(|scores| reference(scores, 4))
        .collect();
    let mut stream = StreamingTopKMany::new(queries, 4, measure, Some(15));
    for start in (0..9).step_by(3) {
        let mut block = candidates.slice(s![start..start + 3, ..]).to_owned();
        stream.add_block(&block).unwrap();
        let saved = stream.matches().to_vec();
        block.fill(f64::NAN);
        assert_eq!(stream.matches(), saved);
    }
    assert_eq!(stream.rows_seen(), 9);
    assert_eq!(stream.matches(), expected);
    assert_eq!(
        stream.matches()[0]
            .iter()
            .map(|entry| entry.index)
            .collect::<Vec<_>>(),
        [2, 4, 7, 3]
    );
    assert_eq!(
        stream.matches()[1]
            .iter()
            .map(|entry| entry.index)
            .collect::<Vec<_>>(),
        [6, 3, 8, 2]
    );
    assert!(stream.matches()[2].is_empty());
    assert!(stream.matches()[3].is_empty());
}

#[test]
fn rejected_blocks_are_atomic_even_without_queries_or_results() {
    let candidates = array![[1.0, 2.0], [2.0, 1.0], [3.0, 6.0]];
    let queries = [
        Array2::zeros((0, 2)),
        array![[1.0, 2.0]],
        array![[1.0, 2.0], [2.0, 1.0], [f64::NAN, 2.0]],
        Array2::zeros((3, 2)),
    ];
    for queries in queries {
        for k in [0, 3] {
            let measure = SimilarityMeasure::CosineSimilarity;
            let mut stream = StreamingTopKMany::new(queries.clone(), k, measure, None);
            stream
                .add_block(&candidates.slice(s![..2, ..]).to_owned())
                .unwrap();
            let previous = stream.matches().to_vec();
            for bad in [Array2::zeros((0, 1)), Array2::zeros((3, 3))] {
                assert_eq!(
                    stream.add_block(&bad).unwrap_err(),
                    StreamingSearchError::BlockDimensionMismatch {
                        expected: 2,
                        actual: bad.ncols(),
                    }
                );
                assert_eq!(stream.rows_seen(), 2);
                assert_eq!(stream.matches(), previous);
            }
            stream.add_block(&Array2::zeros((0, 2))).unwrap();
            stream
                .add_block(&candidates.slice(s![2.., ..]).to_owned())
                .unwrap();
            assert_eq!(stream.rows_seen(), 3);
            let expected: Vec<_> = full_scores(&queries, &candidates, measure, 8)
                .iter()
                .map(|scores| reference(scores, k))
                .collect();
            assert_eq!(stream.matches(), expected);
        }
    }
}

#[test]
fn empty_axes_and_invalid_queries_keep_the_query_schema_and_row_counts() {
    for measure in SimilarityMeasure::ALL {
        for dimensions in [0, 1, 5] {
            for query_count in [0, 1, 4] {
                let queries = Array2::zeros((query_count, dimensions));
                let rows = Array2::zeros((3, dimensions));
                let expected: Vec<_> = full_scores(&queries, &rows, measure, 5)
                    .iter()
                    .map(|scores| reference(scores, 3))
                    .collect();
                let mut stream = StreamingTopKMany::new(queries, 3, measure, Some(5));
                assert_eq!(stream.is_empty(), query_count == 0);
                assert_eq!(stream.len(), query_count);
                assert_eq!(stream.dimensions(), dimensions);
                stream.add_block(&Array2::zeros((0, dimensions))).unwrap();
                stream.add_block(&rows).unwrap();
                assert_eq!(stream.rows_seen(), 3);
                assert_eq!(stream.into_matches(), expected);
            }
        }
        let queries =
            Array2::from_shape_vec((3, 1), vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY])
                .unwrap();
        let mut stream = StreamingTopKMany::new(queries, 3, measure, Some(5));
        stream.add_block(&Array2::zeros((4, 1))).unwrap();
        assert_eq!(stream.rows_seen(), 4);
        assert_eq!(stream.matches(), vec![Vec::new(); 3]);
    }
}

#[test]
fn adding_and_reordering_queries_does_not_change_existing_seeded_streams() {
    let query = Array1::from_iter((0..53).map(|i| ((i * 7 + i * i) % 17) as f64));
    let queries = Array2::from_shape_fn((3, query.len()), |(row, column)| {
        if row == 1 {
            query[column]
        } else {
            ((column * (row + 3) + column * column + row * 7) % 23) as f64
        }
    });
    let candidates = Array2::from_shape_fn((11, query.len()), |(row, column)| {
        ((column * (row + 5) + column * column + row * 11) % 29) as f64
    });
    let measure = SimilarityMeasure::JensenShannonDependencyMeasure;
    let expected = reference(
        &batch_similarity(&query, &candidates, measure, Some(123)),
        7,
    );
    let mut many = StreamingTopKMany::new(queries, 7, measure, Some(123));
    for (start, end) in [(0, 2), (2, 7), (7, 11)] {
        many.add_block(&candidates.slice(s![start..end, ..]).to_owned())
            .unwrap();
    }
    assert_eq!(many.matches()[1], expected);
}

#[test]
fn dense_distance_ranking_matches_scalar_scores_across_marginal_batches() {
    use fast_vector_similarity::{SearchOptions, SimilarityIndex};
    let metric = SimilarityMeasure::DistanceCorrelation;
    let queries = Array2::from_shape_fn((5, 43), |(r, c)| match r {
        0 => 5.0,
        1 if c == 0 => f64::NAN,
        _ => ((c * c + r * c + 9 * r) % 29) as f64 - 8.0,
    });
    let mut candidates = Array2::from_shape_fn((75, 43), |(r, c)| {
        ((c * c + (r + 6) * c + 11 * r) % (17 + r % 9)) as f64 - 7.0
    }).slice_move(s![..;-1, ..;-1]);
    candidates.row_mut(17).fill(1.);
    candidates[(52, 3)] = f64::INFINITY;
    let duplicate = candidates.row(4).to_owned();
    candidates.row_mut(40).assign(&duplicate);
    candidates.row_mut(72).assign(&duplicate);

    let prefix = candidates.slice(s![..3, ..]).to_owned();
    let suffix = candidates.slice(s![3.., ..]).to_owned();
    let prepared = SimilarityIndex::new(suffix.clone(), metric);
    let mut snapshot = Vec::new();
    prepared.write_to(&mut snapshot).unwrap();
    let expected: Vec<_> = full_scores(&queries, &candidates, metric, 91)
        .into_iter().map(|scores| reference(&scores, 70)).collect();
    let options = SearchOptions { min_score: Some(0.), ..Default::default() };
    for workers in [1, 4] {
        let pool = ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
        pool.install(|| {
            for mode in 0..3 {
                let mut stream = StreamingTopKMany::new(queries.clone(), 70, metric, Some(91));
                stream.add_block(&prefix).unwrap();
                match mode {
                    0 => stream.add_block_filtered(&suffix, options, None).unwrap(),
                    1 => stream.add_index_filtered(&prepared, options, None).unwrap(),
                    _ => stream.add_reader_filtered(&snapshot[..], 49, options, None).unwrap(),
                }
                assert_eq!(stream.rows_seen(), candidates.nrows());
                assert_eq!(stream.matches(), expected, "workers={workers}, mode={mode}");
            }
        });
    }
}
