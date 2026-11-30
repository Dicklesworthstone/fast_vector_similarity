use fast_vector_similarity::{
    batch_similarity, CandidateSelection, SearchError, SearchOptions, SimilarityMatch,
    SimilarityMeasure, StreamingSearchError, StreamingTopK,
};
use ndarray::{array, s, Array1, Array2};
use rayon::ThreadPoolBuilder;

// Fully sort eligible scores independently of the production bounded heaps.
fn reference(scores: &[f64], eligible: &[bool], minimum: f64, k: usize) -> Vec<SimilarityMatch> {
    let mut hits: Vec<_> = scores
        .iter()
        .enumerate()
        .filter(|&(row, score)| eligible[row] && score.is_finite() && *score >= minimum)
        .map(|(index, &score)| SimilarityMatch { index, score })
        .collect();
    hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap().then(a.index.cmp(&b.index)));
    hits.truncate(k);
    hits
}

#[test]
fn all_metrics_keep_global_scores_and_ids_when_filtering_arbitrary_blocks() {
    let query = Array1::from_iter((0..43).map(|i| ((i * i + i * 5) % 19) as f64));
    let corpus = Array2::from_shape_fn((13, 43), |(row, col)| {
        ((col * col + (row + 2) * col + 3 * row) % 31) as f64
    });
    let eligible: Vec<_> = (0..13).map(|row| row % 3 != 1 && row != 6).collect();
    for measure in SimilarityMeasure::ALL {
        let scores = batch_similarity(&query, &corpus, measure, Some(179));
        for k in [0, 1, 4, 20] {
            for minimum in [-0.5, 0.4] {
                for sizes in [vec![13], vec![1; 13], vec![0, 3, 0, 4, 6, 0]] {
                    let mut stream = StreamingTopK::new(query.clone(), k, measure, Some(179));
                    let mut start = 0;
                    for size in sizes {
                        let end = start + size;
                        let block = corpus.slice(s![start..end, ..]).to_owned();
                        let indices: Vec<_> = (0..size)
                            .filter(|&local| (start + local) % 3 != 1)
                            .rev()
                            .flat_map(|local| [local, local])
                            .collect();
                        let selection = CandidateSelection::new(size, indices).unwrap();
                        let options = SearchOptions {
                            selection: Some(&selection),
                            exclude_index: (start..end).contains(&6).then(|| 6 - start),
                            min_score: Some(minimum),
                        };
                        stream.add_block_filtered(&block, options).unwrap();
                        assert_eq!(stream.rows_seen(), end);
                        assert_eq!(
                            stream.matches(),
                            reference(&scores[..end], &eligible[..end], minimum, k),
                            "{measure:?}, k={k}, minimum={minimum}, rows={end}"
                        );
                        start = end;
                    }
                }
            }
        }
    }
}

#[test]
fn filter_before_selection_preserves_eligible_winners_and_unselected_row_offsets() {
    let mut stream = StreamingTopK::new(array![1.0, 0.0], 2, SimilarityMeasure::CosineSimilarity, None);
    // Both unrestricted top-2 rows are ineligible. Post-filtering top-2 would
    // lose row 2, the best eligible result.
    let block = array![[1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [-1.0, 0.0]];
    let selection = CandidateSelection::new(4, [3, 2, 2]).unwrap();
    stream.add_block_filtered(&block, SearchOptions {
        selection: Some(&selection),
        min_score: Some(0.0),
        ..SearchOptions::default()
    }).unwrap();
    assert_eq!(stream.matches(), [SimilarityMatch { index: 2, score: 0.0 }]);
    assert_eq!(stream.rows_seen(), 4);

    let empty = CandidateSelection::new(4, []).unwrap();
    stream.add_block_filtered(&block, SearchOptions {
        selection: Some(&empty),
        ..SearchOptions::default()
    }).unwrap();
    assert_eq!(stream.rows_seen(), 8);
    stream.add_block_filtered(&block, SearchOptions {
        exclude_index: Some(0),
        min_score: Some(1.0),
        ..SearchOptions::default()
    }).unwrap();
    assert_eq!(stream.matches(), [
        SimilarityMatch { index: 9, score: 1.0 },
        SimilarityMatch { index: 2, score: 0.0 },
    ]);
    // The later block's threshold never retroactively removes an earlier hit.
    assert_eq!(stream.rows_seen(), 12);
}

#[test]
fn rejected_filters_are_transactional_even_for_no_work_paths() {
    let block = array![[1.0, 0.0], [0.0, 1.0]];
    let wrong_length = CandidateSelection::new(3, [0]).unwrap();
    let no_candidates = CandidateSelection::new(2, []).unwrap();
    for (query, k) in [(array![1.0, 0.0], 3), (array![1.0, 0.0], 0), (array![0.0, 0.0], 3)] {
        let mut stream = StreamingTopK::new(query, k, SimilarityMeasure::CosineSimilarity, None);
        stream.add_block(&block).unwrap();
        let before = stream.matches().to_vec();
        let invalid = [
            (SearchOptions { selection: Some(&wrong_length), ..SearchOptions::default() },
             SearchError::SelectionCorpusMismatch { expected: 2, actual: 3 }),
            (SearchOptions { exclude_index: Some(2), ..SearchOptions::default() },
             SearchError::ExcludedIndexOutOfBounds { index: 2, corpus_len: 2 }),
            (SearchOptions { selection: Some(&no_candidates), min_score: Some(f64::NAN),
                             ..SearchOptions::default() }, SearchError::InvalidMinScore),
            (SearchOptions { min_score: Some(f64::INFINITY), ..SearchOptions::default() },
             SearchError::InvalidMinScore),
        ];
        for (options, error) in invalid {
            assert_eq!(stream.add_block_filtered(&block, options),
                       Err(StreamingSearchError::InvalidFilter(error)));
            assert_eq!(stream.rows_seen(), 2);
            assert_eq!(stream.matches(), before);
        }
        let empty = Array2::zeros((0, 2));
        assert!(stream.add_block_filtered(&empty, SearchOptions {
            exclude_index: Some(0), ..SearchOptions::default()
        }).is_err());
        assert_eq!(stream.rows_seen(), 2);
        stream.add_block(&block).unwrap();
        assert_eq!(stream.rows_seen(), 4);
    }
}

#[test]
fn sampled_and_shuffled_metrics_retain_global_streams_across_layouts_and_workers() {
    let query = Array1::from_iter((0..1013).map(|i| ((i * i + i * 7) % 41) as f64));
    let corpus = Array2::from_shape_fn((5, query.len()), |(row, col)| {
        ((col * col + (row + 3) * col + 5 * row) % 47) as f64
    });
    let eligible = [false, true, false, true, true];
    for measure in [SimilarityMeasure::ApproximateDistanceCorrelation,
                    SimilarityMeasure::JensenShannonDependencyMeasure] {
        let expected = reference(&batch_similarity(&query, &corpus, measure, Some(991)),
                                 &eligible, -2.0, 5);
        for workers in [1, 3] {
            ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
                let mut stream = StreamingTopK::new(query.clone(), 5, measure, Some(991));
                for (start, end) in [(0, 2), (2, 5)] {
                    // Column-major blocks test logical coordinates rather than
                    // contiguous memory offsets in the filtered scanner.
                    let block = Array2::from_shape_fn((query.len(), end - start), |(col, row)| {
                        corpus[(start + row, col)]
                    }).reversed_axes();
                    let selection = CandidateSelection::new(end - start,
                        (start..end).filter(|&row| eligible[row]).map(|row| row - start)).unwrap();
                    stream.add_block_filtered(&block, SearchOptions {
                        selection: Some(&selection), ..SearchOptions::default()
                    }).unwrap();
                }
                assert_eq!(stream.rows_seen(), 5);
                assert_eq!(stream.matches(), expected);
            });
        }
    }
}
