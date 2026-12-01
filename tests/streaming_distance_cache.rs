use fast_vector_similarity::{
    batch_similarity, CandidateSelection, SearchOptions, SimilarityIndex, SimilarityMatch,
    SimilarityMeasure, StreamingTopKMany,
};
use ndarray::{s, Array2};
use rayon::ThreadPoolBuilder;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

const MEASURES: [SimilarityMeasure; 2] = [
    SimilarityMeasure::DistanceCorrelation,
    SimilarityMeasure::ApproximateDistanceCorrelation,
];
const SEED: u64 = 381;

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fvs-streaming-distance-cache-{}-{}", std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf { self.0.join(name) }
}

impl Drop for TestDir {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn fixture(rows: usize, dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions), |(row, column)| {
        let tied = ((column * column + column * (row + 3) + row * 11) % 19) as f64 - 9.0;
        match row % 12 {
            1 => 3.0,
            2 => 0.0,
            3 => tied * f64::from_bits(1),
            4 => tied * 1.0e307,
            5 => if column + 1 == dimensions { 1.0 } else { 0.0 },
            6 => [f64::MAX, -f64::MAX, 0.0][column % 3],
            7 if column + 1 == dimensions => f64::NAN,
            8 if column + 1 == dimensions => f64::INFINITY,
            9 => 1.0 + ((column * 7) % 13) as f64 * f64::EPSILON,
            10 => column as f64,
            _ => tied,
        }
    })
}

fn queries(dimensions: usize) -> Array2<f64> {
    let source = fixture(12, dimensions);
    Array2::from_shape_fn((6, dimensions), |(row, column)| {
        source[([0, 3, 4, 9, 1, 7][row], column)]
    })
}

fn raw_scores(
    queries: &Array2<f64>,
    candidates: &Array2<f64>,
    measure: SimilarityMeasure,
) -> Vec<Vec<f64>> {
    queries.rows().into_iter()
        .map(|query| batch_similarity(&query.to_owned(), candidates, measure, Some(SEED)))
        .collect()
}

// Independent full-score sorting oracle: no prepared candidate cache,
// sparse scanner, streaming merge or bounded heap is used here.
fn ranked(
    scores: &[Vec<f64>],
    eligible: &[bool],
    exclusions: &[Option<usize>],
    minimum: f64,
    k: usize,
) -> Vec<Vec<SimilarityMatch>> {
    scores.iter().zip(exclusions).map(|(scores, &excluded)| {
        let mut matches: Vec<_> = scores.iter().enumerate().take(eligible.len())
            .filter(|&(index, score)| eligible[index] && excluded != Some(index)
                && score.is_finite() && *score >= minimum)
            .map(|(index, &score)| SimilarityMatch { index, score }).collect();
        matches.sort_by(|left, right| right.score.partial_cmp(&left.score).unwrap()
            .then(left.index.cmp(&right.index)));
        matches.truncate(k);
        matches
    }).collect()
}

fn same(actual: &[Vec<SimilarityMatch>], expected: &[Vec<SimilarityMatch>]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.index, expected.index);
            assert_eq!(actual.score.to_bits(), expected.score.to_bits(),
                "score bits changed for original row {}", expected.index);
        }
    }
}

#[test]
fn cached_raw_and_prepared_blocks_match_the_raw_sort_oracle_at_every_prefix() {
    let exclusions = [Some(2), Some(11), None, Some(usize::MAX), Some(0), Some(8)];
    for measure in MEASURES {
        for dimensions in [1, 37, 129] {
            let corpus = fixture(15, dimensions);
            let query = queries(dimensions);
            let scores = raw_scores(&query, &corpus, measure);
            for workers in [1, 4] {
                ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
                    for k in [0, 3, usize::MAX] {
                        for minimum in [-1.0, 0.4] {
                            let mut stream = StreamingTopKMany::new(query.clone(), k, measure, Some(SEED));
                            let mut eligible = vec![false; corpus.nrows()];
                            for (append, (start, end)) in [(0, 4), (4, 4), (4, 10), (10, 15)]
                                .into_iter().enumerate()
                            {
                                let selection = CandidateSelection::new(end - start,
                                    (start..end).rev().filter(|row| row % 3 != 1)
                                        .flat_map(|row| [row - start, row - start])).unwrap();
                                let common = (end - start > 1).then_some(1);
                                let options = SearchOptions {
                                    selection: Some(&selection), exclude_index: common,
                                    min_score: Some(minimum),
                                };
                                for row in start..end {
                                    eligible[row] = row % 3 != 1 && common != Some(row - start);
                                }
                                let logical = corpus.slice(s![start..end, ..]);
                                // Fortran layout and negative strides must retain observation pairs.
                                let block = Array2::from_shape_fn((dimensions, end - start),
                                    |(column, row)| logical[(row, column)]).reversed_axes();
                                if append == 2 {
                                    let prepared = SimilarityIndex::new(block, measure);
                                    stream.add_index_filtered(&prepared, options, Some(&exclusions)).unwrap();
                                } else {
                                    stream.add_block_filtered(&block, options, Some(&exclusions)).unwrap();
                                }
                                assert_eq!(stream.rows_seen(), end);
                                same(stream.matches(),
                                    &ranked(&scores, &eligible[..end], &exclusions, minimum, k));
                            }
                        }
                    }
                });
            }
        }
    }
}

#[test]
fn cached_saved_chunks_preserve_global_ids_across_multiple_files_and_rollback() {
    let directory = TestDir::new();
    let first = directory.path("first.fvs");
    let second = directory.path("second.fvs");
    for measure in MEASURES {
        // The sample boundary checks both cached complete observations and the
        // candidate-specific sampled path, whose global streams must not change.
        for dimensions in [37, 1000, 1001] {
            let shard = fixture(6, dimensions);
            let prefix = fixture(3, dimensions);
            let query = queries(dimensions);
            let corpus = Array2::from_shape_fn((15, dimensions), |(row, column)| {
                if row < 3 { prefix[(row, column)] } else { shard[((row - 3) % 6, column)] }
            });
            let scores = raw_scores(&query, &corpus, measure);
            let index = SimilarityIndex::new(shard.clone(), measure);
            index.save(&first).unwrap();
            index.save(&second).unwrap();
            let prepared_queries = SimilarityIndex::new(query, measure);
            let selection = CandidateSelection::new(6, [5, 4, 2, 1, 2]).unwrap();
            let exclusions = [Some(4), Some(14), None, Some(0), None, Some(usize::MAX)];
            let options = SearchOptions {
                selection: Some(&selection), exclude_index: Some(2), min_score: Some(0.0),
            };
            for chunk_rows in [1, 4, 20] {
                let mut stream = StreamingTopKMany::from_index(&prepared_queries, 5, Some(SEED));
                stream.add_block_filtered(&prefix,
                    SearchOptions { min_score: Some(0.0), ..SearchOptions::default() },
                    Some(&exclusions)).unwrap();
                let mut eligible = vec![true; 3];
                for (append, path) in [&first, &second].into_iter().enumerate() {
                    stream.add_file_filtered(path, chunk_rows, options, Some(&exclusions)).unwrap();
                    eligible.extend((0..6).map(|row| [1, 4, 5].contains(&row)));
                    assert_eq!(stream.rows_seen(), 3 + (append + 1) * 6);
                    same(stream.matches(), &ranked(&scores, &eligible, &exclusions, 0.0, 5));
                }
                // A corrupt final checksum must discard every provisional
                // improvement, even after several candidate chunks were scored.
                let mut corrupt = fs::read(&first).unwrap();
                *corrupt.last_mut().unwrap() ^= 1;
                let before = stream.matches().to_vec();
                let rows_seen = stream.rows_seen();
                assert!(stream.add_reader_filtered(corrupt.as_slice(), chunk_rows,
                    options, Some(&exclusions)).is_err());
                assert_eq!(stream.rows_seen(), rows_seen);
                same(stream.matches(), &before);
            }
        }
    }
}

#[test]
fn sparse_distance_cache_keeps_spare_worker_partitions_and_tie_order() {
    let directory = TestDir::new();
    let path = directory.path("partitioned.fvs");
    let logical = fixture(1536, 23);
    let corpus = Array2::from_shape_fn((1536, 23),
        |(row, column)| logical[(1535 - row, 22 - column)])
        .slice_move(s![..;-1, ..;-1]);
    let query = queries(23).slice(s![..2, ..]).to_owned();
    let selection = CandidateSelection::new(1536, (0..1536).step_by(2)).unwrap();
    let exclusions = [Some(12), Some(18)];
    let eligible: Vec<_> = (0..1536).map(|row| row % 2 == 0 && row != 2).collect();
    let options = SearchOptions {
        selection: Some(&selection), exclude_index: Some(2), min_score: Some(0.1),
    };
    for measure in MEASURES {
        let scores = raw_scores(&query, &corpus, measure);
        let expected = ranked(&scores, &eligible, &exclusions, 0.1, 7);
        let index = SimilarityIndex::new(corpus.clone(), measure);
        index.save(&path).unwrap();
        ThreadPoolBuilder::new().num_threads(4).build().unwrap().install(|| {
            let mut raw = StreamingTopKMany::new(query.clone(), 7, measure, Some(SEED));
            raw.add_block_filtered(&corpus, options, Some(&exclusions)).unwrap();
            same(raw.matches(), &expected);
            let mut prepared = StreamingTopKMany::new(query.clone(), 7, measure, Some(SEED));
            prepared.add_index_filtered(&index, options, Some(&exclusions)).unwrap();
            same(prepared.matches(), &expected);
            let mut saved = StreamingTopKMany::new(query.clone(), 7, measure, Some(SEED));
            saved.add_file_filtered(&path, 1536, options, Some(&exclusions)).unwrap();
            same(saved.matches(), &expected);
        });
    }
}

#[test]
fn constant_invalid_and_empty_query_batches_keep_existing_distance_conventions() {
    for measure in MEASURES {
        for dimensions in [0, 31] {
            for nonconstant in [0, 1, 2] {
                let query = Array2::from_shape_fn((4, dimensions), |(row, column)| {
                    if row < nonconstant {
                        ((column * column + (row + 3) * column) % 19) as f64
                    } else if row == 3 { f64::NAN } else { 7.0 }
                });
                let corpus = fixture(11, dimensions);
                let scores = raw_scores(&query, &corpus, measure);
                let exclusions = [None; 4];
                let expected = ranked(&scores, &vec![true; 11], &exclusions, -1.0, 5);
                let mut stream = StreamingTopKMany::new(query, 5, measure, Some(SEED));
                stream.add_block(&corpus).unwrap();
                assert_eq!(stream.rows_seen(), 11);
                same(stream.matches(), &expected);
                let mut empty = StreamingTopKMany::new(Array2::zeros((0, dimensions)),
                    5, measure, Some(SEED));
                empty.add_block(&corpus).unwrap();
                assert_eq!(empty.rows_seen(), 11);
                assert!(empty.matches().is_empty());
            }
        }
    }
}

#[test]
fn distance_cache_does_not_change_independent_streaming_shortlists() {
    let directory = TestDir::new();
    let path = directory.path("shortlists.fvs");
    let corpus = fixture(11, 41);
    let query = queries(41).slice(s![..2, ..]).to_owned();
    let first = CandidateSelection::new(11, [10, 5, 0, 3]).unwrap();
    let second = CandidateSelection::new(11, [9, 6, 4, 1]).unwrap();
    let options = [
        SearchOptions { selection: Some(&first), exclude_index: Some(5), min_score: Some(0.0) },
        SearchOptions { selection: Some(&second), exclude_index: None, min_score: Some(0.3) },
    ];
    let exclusions = [Some(10), Some(4)];
    for measure in MEASURES {
        let scores = raw_scores(&query, &corpus, measure);
        let expected: Vec<_> = scores.iter().enumerate().map(|(row, scores)| {
            let eligible: Vec<_> = (0..11).map(|index|
                options[row].selection.unwrap().indices().contains(&index)
                    && options[row].exclude_index != Some(index)).collect();
            ranked(&[scores.clone()], &eligible, &[exclusions[row]],
                options[row].min_score.unwrap(), 3).remove(0)
        }).collect();
        let index = SimilarityIndex::new(corpus.clone(), measure);
        index.save(&path).unwrap();
        let mut raw = StreamingTopKMany::new(query.clone(), 3, measure, Some(SEED));
        raw.add_block_with_options(&corpus, &options, Some(&exclusions)).unwrap();
        same(raw.matches(), &expected);
        let mut prepared = StreamingTopKMany::new(query.clone(), 3, measure, Some(SEED));
        prepared.add_index_with_options(&index, &options, Some(&exclusions)).unwrap();
        same(prepared.matches(), &expected);
        let mut saved = StreamingTopKMany::new(query.clone(), 3, measure, Some(SEED));
        saved.add_file_with_options(&path, 3, &options, Some(&exclusions)).unwrap();
        same(saved.matches(), &expected);
    }
}

#[test]
fn sparse_distance_windows_and_long_history_fallback_preserve_global_results() {
    let directory = TestDir::new();
    let path = directory.path("many-windows.fvs");
    let dimensions = 43;
    let prefix = fixture(13, dimensions);
    let logical = fixture(191, dimensions);
    let block = Array2::from_shape_fn((382, dimensions * 2), |(row, column)| {
        logical[(row / 2, column / 2)]
    }).slice_move(s![..;2, ..;2]);
    let tail = fixture(4, dimensions);
    let queries = queries(dimensions).slice(s![..4, ..]).to_owned();
    let corpus = Array2::from_shape_fn((208, dimensions), |(row, column)| {
        if row < 13 { prefix[(row, column)] }
        else if row < 204 { logical[(row - 13, column)] }
        else { tail[(row - 204, column)] }
    });
    let selected = CandidateSelection::new(191, (0..191).filter(|row| row % 3 != 1)).unwrap();
    let options = SearchOptions {
        selection: Some(&selected), exclude_index: Some(33), min_score: Some(0.0),
    };
    let tail_selection = CandidateSelection::new(4, [2, 0]).unwrap();
    let tail_options = SearchOptions {
        selection: Some(&tail_selection), exclude_index: None, min_score: Some(0.0),
    };
    let exclusions = [Some(13), Some(109), Some(202), Some(usize::MAX)];
    for measure in MEASURES {
        let scores = raw_scores(&queries, &corpus, measure);
        let index = SimilarityIndex::new(block.clone(), measure);
        index.save(&path).unwrap();
        for workers in [1, 4] {
            ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
                for source in 0..3 {
                    let mut stream = StreamingTopKMany::new(queries.clone(), 9, measure, Some(SEED));
                    stream.add_block_filtered(&prefix,
                        SearchOptions { min_score: Some(0.0), ..SearchOptions::default() },
                        Some(&exclusions)).unwrap();
                    let mut eligible = vec![true; 13];
                    same(stream.matches(), &ranked(&scores, &eligible, &exclusions, 0.0, 9));
                    // More than 32 selected rows require several bounded cache
                    // windows. Every window must retain the original local IDs.
                    match source {
                        0 => stream.add_block_filtered(&block, options, Some(&exclusions)).unwrap(),
                        1 => stream.add_index_filtered(&index, options, Some(&exclusions)).unwrap(),
                        _ => stream.add_file_filtered(&path, 61, options, Some(&exclusions)).unwrap(),
                    }
                    eligible.extend((0..191).map(|row| row % 3 != 1 && row != 33));
                    assert_eq!(stream.rows_seen(), 204);
                    same(stream.matches(), &ranked(&scores, &eligible, &exclusions, 0.0, 9));
                    // Nine retained neighbors exceed this two-row shortlist:
                    // the existing short-block merge path must still be used.
                    stream.add_block_filtered(&tail, tail_options, Some(&exclusions)).unwrap();
                    eligible.extend([true, false, true, false]);
                    assert_eq!(stream.rows_seen(), 208);
                    same(stream.matches(), &ranked(&scores, &eligible, &exclusions, 0.0, 9));
                }
            });
        }
    }
}
