use fast_vector_similarity::{
    batch_similarity, SimilarityMatch, SimilarityMeasure, StreamingSearchError, StreamingTopK,
};
use ndarray::{array, s, Array1, Array2};
use rayon::ThreadPoolBuilder;

// Independent selection oracle: materialize all scores, retain finite rows,
// and fully sort them instead of using either production top-k engine.
fn reference(scores: &[f64], k: usize) -> Vec<SimilarityMatch> {
    let mut matches: Vec<_> = scores
        .iter()
        .enumerate()
        .filter(|(_, score)| score.is_finite())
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

#[test]
fn every_metric_matches_full_scores_after_each_arbitrary_contiguous_block() {
    let query = Array1::from_iter((0..47).map(|i| ((i * 7 + i * i) % 17) as f64 - 8.0));
    let candidates = Array2::from_shape_fn((17, query.len()), |(row, column)| {
        ((column * (row + 3) + column * column + row * 7) % 23) as f64 - 11.0
    });
    let partitions = [vec![17], vec![1; 17], vec![0, 1, 0, 5, 3, 0, 8, 0]];
    for measure in SimilarityMeasure::ALL {
        let scores = batch_similarity(&query, &candidates, measure, Some(192));
        for k in [0, 1, 4, 50, usize::MAX] {
            for sizes in &partitions {
                let mut stream = StreamingTopK::new(query.clone(), k, measure, Some(192));
                assert_eq!(stream.rows_seen(), 0);
                assert_eq!(stream.dimensions(), query.len());
                assert_eq!(stream.k(), k);
                assert_eq!(stream.measure(), measure);
                assert!(stream.matches().is_empty());
                let mut end = 0;
                for &size in sizes {
                    let start = end;
                    end += size;
                    let block = candidates.slice(s![start..end, ..]).to_owned();
                    stream.add_block(&block).unwrap();
                    assert_eq!(stream.rows_seen(), end);
                    assert_eq!(
                        stream.matches(),
                        reference(&scores[..end], k),
                        "measure={measure:?}, k={k}, partition={sizes:?}, end={end}"
                    );
                }
                assert_eq!(end, candidates.nrows());
                assert_eq!(stream.into_matches(), reference(&scores, k));
            }
        }
    }
}

#[test]
fn sampled_distance_scores_use_global_ids_across_block_sizes_and_worker_counts() {
    // More than 1,000 dimensions activates randomized observation sampling.
    // Returning all rows checks each row's score, not merely top-k membership.
    let query = Array1::from_iter((0..1031).map(|i| ((i * 13 + i * i) % 71) as f64));
    let candidates = Array2::from_shape_fn((5, query.len()), |(row, column)| {
        ((column * (row + 2) + column * column * (row + 1) + 7) % 83) as f64
    });
    let measure = SimilarityMeasure::ApproximateDistanceCorrelation;
    let expected = reference(
        &batch_similarity(&query, &candidates, measure, Some(981)),
        5,
    );
    for threads in [1, 3] {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                for sizes in [vec![5], vec![1; 5], vec![0, 2, 1, 0, 2]] {
                    let mut stream = StreamingTopK::new(query.clone(), 5, measure, Some(981));
                    let mut start = 0;
                    for size in sizes {
                        let end = start + size;
                        stream
                            .add_block(&candidates.slice(s![start..end, ..]).to_owned())
                            .unwrap();
                        start = end;
                    }
                    assert_eq!(stream.rows_seen(), 5);
                    assert_eq!(stream.matches(), expected);
                }
            });
    }
}

#[test]
fn every_metric_keeps_seeded_scores_across_rayon_worker_counts() {
    let query = Array1::from_iter((0..29).map(|i| ((i * 3 + i * i) % 17) as f64 - 8.0));
    let candidates = Array2::from_shape_fn((8, query.len()), |(row, column)| {
        ((column * (row + 5) + column * column + row * 3) % 23) as f64 - 11.0
    });
    for measure in SimilarityMeasure::ALL {
        let expected = reference(&batch_similarity(&query, &candidates, measure, Some(78)), 3);
        for threads in [1, 3] {
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let mut stream = StreamingTopK::new(query.clone(), 3, measure, Some(78));
                    stream
                        .add_block(&candidates.slice(s![..3, ..]).to_owned())
                        .unwrap();
                    stream
                        .add_block(&candidates.slice(s![3.., ..]).to_owned())
                        .unwrap();
                    assert_eq!(stream.matches(), expected, "measure={measure:?}, threads={threads}");
                });
        }
    }
}

#[test]
fn merging_keeps_global_ties_and_undefined_rows_consume_ids() {
    let query = array![1.0, 0.0];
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
    let scores = batch_similarity(&query, &candidates, SimilarityMeasure::CosineSimilarity, None);
    let mut stream = StreamingTopK::new(query, 4, SimilarityMeasure::CosineSimilarity, None);
    for start in (0..9).step_by(3) {
        stream
            .add_block(&candidates.slice(s![start..start + 3, ..]).to_owned())
            .unwrap();
        assert_eq!(stream.rows_seen(), start + 3);
        assert_eq!(stream.matches(), reference(&scores[..start + 3], 4));
    }
    assert_eq!(
        stream.matches().iter().map(|hit| hit.index).collect::<Vec<_>>(),
        [2, 4, 7, 3]
    );
    // The caller may discard or reuse its block immediately after add_block.
    let mut block = array![[4.0, 0.0], [0.0, 1.0]];
    stream.add_block(&block).unwrap();
    let saved = stream.matches().to_vec();
    block.fill(f64::NAN);
    assert_eq!(stream.matches(), saved);
}

#[test]
fn owned_query_and_blocks_preserve_nonstandard_logical_layouts() {
    let query = Array1::from_iter((0..19).map(|i| ((i * 7 + i * i) % 13) as f64 - 6.0));
    let candidates = Array2::from_shape_fn((7, query.len()), |(row, column)| {
        ((column * (row + 3) + column * column + row * 7) % 17) as f64 - 8.0
    });
    let mut padded = Array2::from_elem((14, 38), f64::NAN);
    for ((row, column), &value) in candidates.indexed_iter() {
        padded[(2 * row, 2 * column)] = value;
    }
    let strided = padded.slice_move(s![..;2, ..;2]);
    let reversed =
        Array2::from_shape_fn((7, 19), |(row, column)| candidates[(6 - row, 18 - column)])
            .slice_move(s![..;-1, ..;-1]);
    let column_major =
        Array2::from_shape_fn((19, 7), |(column, row)| candidates[(row, column)]).reversed_axes();
    for measure in SimilarityMeasure::ALL {
        let expected = reference(&batch_similarity(&query, &candidates, measure, Some(13)), 4);
        for layout in [&strided, &reversed, &column_major] {
            let strided_query = Array1::from_iter(query.iter().flat_map(|&value| [value, f64::NAN]))
                .slice_move(s![..;2]);
            let mut stream = StreamingTopK::new(strided_query, 4, measure, Some(13));
            let first = (*layout).clone().slice_move(s![..3, ..]);
            let second = (*layout).clone().slice_move(s![3.., ..]);
            stream.add_block(&first).unwrap();
            stream.add_block(&second).unwrap();
            assert_eq!(stream.matches(), expected, "measure={measure:?}");
        }
        let reversed_query = Array1::from_iter(query.iter().rev().copied()).slice_move(s![..;-1]);
        let mut stream = StreamingTopK::new(reversed_query, 4, measure, Some(13));
        stream.add_block(&candidates).unwrap();
        assert_eq!(stream.matches(), expected);
    }
}

#[test]
fn rejected_shapes_leave_results_and_global_row_offsets_unchanged() {
    for k in [0, 3] {
        for query in [array![1.0, 2.0], array![f64::NAN, 2.0]] {
            let mut stream =
                StreamingTopK::new(query.clone(), k, SimilarityMeasure::CosineSimilarity, None);
            stream.add_block(&array![[1.0, 2.0], [2.0, 1.0]]).unwrap();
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
            stream.add_block(&array![[3.0, 6.0]]).unwrap();
            let scores = batch_similarity(
                &query,
                &array![[1.0, 2.0], [2.0, 1.0], [3.0, 6.0]],
                SimilarityMeasure::CosineSimilarity,
                None,
            );
            assert_eq!(stream.rows_seen(), 3);
            assert_eq!(stream.matches(), reference(&scores, k));
        }
    }
}

#[test]
fn empty_streams_invalid_queries_and_degenerate_dimensions_retain_contracts() {
    for measure in SimilarityMeasure::ALL {
        for query in [
            array![],
            array![f64::NAN],
            array![f64::INFINITY],
            array![f64::NEG_INFINITY],
        ] {
            let dimensions = query.len();
            let mut stream = StreamingTopK::new(query, 3, measure, Some(42));
            assert!(stream.matches().is_empty());
            stream.add_block(&Array2::zeros((0, dimensions))).unwrap();
            stream.add_block(&Array2::zeros((4, dimensions))).unwrap();
            assert_eq!(stream.rows_seen(), 4);
            assert!(stream.into_matches().is_empty());
        }
        for dimensions in [1, 2] {
            let query = Array1::zeros(dimensions);
            let rows = Array2::zeros((3, dimensions));
            let expected = reference(&batch_similarity(&query, &rows, measure, Some(5)), 3);
            let mut stream = StreamingTopK::new(query, 3, measure, Some(5));
            stream.add_block(&rows).unwrap();
            assert_eq!(stream.rows_seen(), 3);
            assert_eq!(stream.matches(), expected);
        }
    }
}
