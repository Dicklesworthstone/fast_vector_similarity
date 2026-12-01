use fast_vector_similarity::{
    batch_similarity, CandidateSelection, SearchError, SearchOptions, SimilarityIndex,
    SimilarityMatch, SimilarityMeasure, StreamingSearchError, StreamingTopK, StreamingTopKMany,
};
use ndarray::{s, Array2, ShapeBuilder};
use rayon::ThreadPoolBuilder;
use std::sync::atomic::{AtomicU64, Ordering};

fn bytes(index: &SimilarityIndex) -> Vec<u8> {
    let mut bytes = Vec::new();
    index.write_to(&mut bytes).unwrap();
    bytes
}

fn loaded(rows: Array2<f64>, measure: SimilarityMeasure) -> SimilarityIndex {
    SimilarityIndex::read_from(bytes(&SimilarityIndex::new(rows, measure)).as_slice()).unwrap()
}

fn ranked(scores: &[f64], k: usize, eligible: impl Fn(usize) -> bool) -> Vec<SimilarityMatch> {
    let mut result: Vec<_> = scores.iter().enumerate()
        .filter(|&(index, score)| score.is_finite() && eligible(index))
        .map(|(index, &score)| SimilarityMatch { index, score }).collect();
    result.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap().then(a.index.cmp(&b.index)));
    result.truncate(k);
    result
}

fn fixture(dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((8, dimensions), |(r, c)| match r {
        1 => 3.0,
        6 if c == dimensions - 1 => f64::NAN,
        7 if c == dimensions - 1 => f64::INFINITY,
        _ => ((c * c + (r + 3) * c + r * 7) % 29) as f64 - 14.0,
    })
}

#[test]
fn every_metric_owns_saved_query_preparation_and_matches_raw_streams() {
    let rows = fixture(37);
    let original_queries = Array2::from_shape_fn((4, 37), |(r, c)| rows[([3, 1, 6, 0][r], c)]);
    let fortran = Array2::from_shape_fn(original_queries.raw_dim().f(), |i| original_queries[i]);
    let reversed = original_queries.slice_move(s![..;-1, ..;-1]);
    for measure in SimilarityMeasure::ALL {
        for queries in [&fortran, &reversed] {
            let scores: Vec<_> = queries.rows().into_iter()
                .map(|row| batch_similarity(&row.to_owned(), &rows, measure, Some(191))).collect();
            for workers in [1, 3] {
                ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
                    for k in [0, 3, 20] {
                        let source = loaded(queries.clone(), measure);
                        let before = bytes(&source);
                        let mut many = StreamingTopKMany::from_index(&source, k, Some(191));
                        let mut singles: Vec<_> = (0..queries.nrows())
                            .map(|row| StreamingTopK::from_index(&source, row, k, Some(191)).unwrap())
                            .collect();
                        assert_eq!(bytes(&source), before);
                        assert_eq!((many.len(), many.dimensions(), many.measure(), many.k()), (4, 37, measure, k));
                        drop(source); // No borrowed query index may survive in either stream.
                        for (part, (start, end)) in [(0, 3), (3, 5), (5, 8)].into_iter().enumerate() {
                            let block = rows.slice(s![start..end, ..]).to_owned();
                            if part == 0 {
                                many.add_block(&block).unwrap();
                                for stream in &mut singles { stream.add_block(&block).unwrap(); }
                            } else {
                                let prepared = loaded(block, measure);
                                if part == 1 {
                                    many.add_index(&prepared).unwrap();
                                    for stream in &mut singles { stream.add_index(&prepared).unwrap(); }
                                } else {
                                    let saved = bytes(&prepared);
                                    many.add_reader(saved.as_slice(), 1).unwrap();
                                    for stream in &mut singles { stream.add_reader(saved.as_slice(), 2).unwrap(); }
                                }
                            }
                            let expected: Vec<_> = scores.iter().map(|row| ranked(&row[..end], k, |_| true)).collect();
                            assert_eq!(many.matches(), expected, "{measure:?}, workers={workers}, k={k}");
                            assert_eq!(many.rows_seen(), end);
                            for (stream, reference) in singles.iter().zip(&expected) {
                                assert_eq!(stream.matches(), reference);
                                assert_eq!(stream.rows_seen(), end);
                                assert_eq!((stream.dimensions(), stream.measure(), stream.k()), (37, measure, k));
                            }
                        }
                    }
                });
            }
        }
    }
}

#[test]
fn prepared_query_rows_preserve_global_self_filters_and_block_local_selections() {
    let rows = fixture(31);
    let queries = rows.slice(s![..4, ..]).to_owned();
    let self_ids = [Some(0), Some(1), Some(2), Some(3)];
    for measure in SimilarityMeasure::ALL {
        let scores: Vec<_> = queries.rows().into_iter()
            .map(|row| batch_similarity(&row.to_owned(), &rows, measure, Some(773))).collect();
        let mut stream = StreamingTopKMany::from_index(&loaded(queries.clone(), measure), 4, Some(773));
        let mut eligible = [false; 8];
        for (part, (start, end)) in [(0, 3), (3, 5), (5, 8)].into_iter().enumerate() {
            let block = rows.slice(s![start..end, ..]).to_owned();
            let count = end - start;
            let selection = CandidateSelection::new(count, [count - 1, 0, 0]).unwrap();
            let options = SearchOptions { selection: Some(&selection), exclude_index: Some(1), min_score: Some(-0.5) };
            match part {
                0 => stream.add_block_filtered(&block, options, Some(&self_ids)).unwrap(),
                1 => stream.add_index_filtered(&loaded(block, measure), options, Some(&self_ids)).unwrap(),
                _ => stream.add_reader_filtered(bytes(&loaded(block, measure)).as_slice(), 1, options, Some(&self_ids)).unwrap(),
            }
            for &local in selection.indices() {
                if local != 1 { eligible[start + local] = true; }
            }
            let expected: Vec<_> = scores.iter().enumerate().map(|(q, row)| {
                ranked(&row[..end], 4, |i| eligible[i] && self_ids[q] != Some(i) && row[i] >= -0.5)
            }).collect();
            assert_eq!(stream.matches(), expected, "{measure:?}, prefix={end}");
        }
    }
}

#[test]
fn saved_queries_keep_sampled_global_streams_across_files_and_rollback_errors() {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let folder = std::env::temp_dir().join(format!("fvs-query-stream-{}-{}", std::process::id(), SEQUENCE.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir(&folder).unwrap();
    let rows = Array2::from_shape_fn((7, 1031), |(r, c)| ((r * 13 + c * c + r * c) % 47) as f64);
    let queries = rows.slice(s![1..3, ..;-1]).to_owned();
    for measure in [SimilarityMeasure::ApproximateDistanceCorrelation, SimilarityMeasure::JensenShannonDependencyMeasure] {
        let path = folder.join("candidates.fvs");
        loaded(rows.slice(s![2..5, ..]).to_owned(), measure).save(&path).unwrap();
        let suffix = loaded(rows.slice(s![5.., ..]).to_owned(), measure);
        for seed in [0, u64::MAX] {
            let expected: Vec<_> = queries.rows().into_iter().map(|query| {
                ranked(&batch_similarity(&query.to_owned(), &rows, measure, Some(seed)), 5, |_| true)
            }).collect();
            let source = loaded(queries.clone(), measure);
            let mut many = StreamingTopKMany::from_index(&source, 5, Some(seed));
            let mut single = StreamingTopK::from_index(&source, 1, 5, Some(seed)).unwrap();
            drop(source);
            many.add_block(&rows.slice(s![..2, ..]).to_owned()).unwrap();
            single.add_block(&rows.slice(s![..2, ..]).to_owned()).unwrap();
            many.add_file(&path, 1).unwrap();
            single.add_file(&path, 2).unwrap();
            many.add_index(&suffix).unwrap();
            single.add_index(&suffix).unwrap();
            assert_eq!(many.matches(), expected);
            assert_eq!(single.matches(), expected[1]);
            let mut corrupt = std::fs::read(&path).unwrap();
            *corrupt.last_mut().unwrap() ^= 1;
            let bad = folder.join("bad.fvs");
            std::fs::write(&bad, corrupt).unwrap();
            assert!(many.add_file(&bad, 1).is_err());
            assert!(single.add_file(&bad, 1).is_err());
            assert_eq!((many.rows_seen(), single.rows_seen()), (7, 7));
            assert_eq!(many.matches(), expected);
            assert_eq!(single.matches(), expected[1]);
        }
    }
    std::fs::remove_dir_all(folder).unwrap();
}

#[test]
fn constructors_validate_row_bounds_and_keep_empty_query_schemas() {
    for measure in SimilarityMeasure::ALL {
        let empty = loaded(Array2::zeros((0, 17)), measure);
        assert!(matches!(StreamingTopK::from_index(&empty, 0, 0, None), Err(SearchError::QueryIndexOutOfBounds { index: 0, query_count: 0 })));
        let mut many = StreamingTopKMany::from_index(&empty, 0, None);
        assert_eq!((many.len(), many.dimensions(), many.measure()), (0, 17, measure));
        many.add_block(&Array2::zeros((3, 17))).unwrap();
        assert_eq!(many.rows_seen(), 3);
        assert!(many.matches().is_empty());
        assert!(matches!(many.add_block(&Array2::zeros((0, 18))), Err(StreamingSearchError::BlockDimensionMismatch { expected: 17, actual: 18 })));
        let mismatch = loaded(Array2::zeros((0, 17)), if measure == SimilarityMeasure::CosineSimilarity {
            SimilarityMeasure::HoeffdingD
        } else { SimilarityMeasure::CosineSimilarity });
        assert!(matches!(many.add_index(&mismatch), Err(StreamingSearchError::IndexMeasureMismatch { .. })));
        assert_eq!(many.rows_seen(), 3);
        let zero_width = loaded(Array2::zeros((2, 0)), measure);
        let mut single = StreamingTopK::from_index(&zero_width, 1, 10, None).unwrap();
        single.add_block(&Array2::zeros((5, 0))).unwrap();
        assert_eq!(single.rows_seen(), 5);
        assert!(single.matches().is_empty());
        assert!(matches!(StreamingTopK::from_index(&zero_width, usize::MAX, 0, None), Err(SearchError::QueryIndexOutOfBounds { index: usize::MAX, query_count: 2 })));
    }
}
