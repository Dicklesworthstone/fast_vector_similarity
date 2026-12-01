use fast_vector_similarity::{
    CandidateSelection, SearchOptions, SimilarityIndex, SimilarityMatch, SimilarityMeasure,
    StreamingTopK, StreamingTopKMany,
};
use ndarray::{s, Array2};
use rayon::ThreadPoolBuilder;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

const SEED: u64 = 0x738a_b12c_96d4_e50f;
const MEASURES: [SimilarityMeasure; 2] = [
    SimilarityMeasure::DistanceCorrelation, SimilarityMeasure::ApproximateDistanceCorrelation,
];

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fvs-shortlist-distance-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn path(&self) -> PathBuf { self.0.join("candidates.fvs") }
}

impl Drop for Directory {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn fixture(rows: usize, dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions), |(row, column)| {
        if row % 19 == 3 { 7.0 }
        else if row % 19 == 5 && column + 1 == dimensions { f64::NAN }
        else if row % 19 == 6 && column + 1 == dimensions { f64::INFINITY }
        else { ((column * column + (row % 29 + 3) * column + row % 29 * 7) % 31) as f64 - 15.0 }
    })
}

fn queries(rows: usize, dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((dimensions, rows), |(column, row)| {
        if row % 8 == 4 { 7.0 }
        else if row % 8 == 5 && column + 1 == dimensions { f64::NAN }
        else {
            let value = ((column * column + (row + 7) * column + row * 11) % 37) as f64 - 18.0;
            if row % 8 == 7 { value * 1e280 } else { value }
        }
    }).reversed_axes()
}

fn selections(rows: usize, count: usize) -> Vec<Option<CandidateSelection>> {
    (0..count).map(|query| {
        if query % 8 == 0 || query % 8 == 5 { return None; }
        Some(CandidateSelection::new(rows, (0..rows).rev().filter(|&row| {
            match query % 8 {
                1 => row % 2 == 0,
                2 => row % 3 != 1,
                3 => row >= rows / 3,
                4 => row % 2 == 1,
                6 => false,
                _ => row % 5 == 0,
            }
        }).flat_map(|row| [row, row])).unwrap())
    }).collect()
}

fn options(selections: &[Option<CandidateSelection>], rows: usize) -> Vec<SearchOptions<'_>> {
    let thresholds = [None, Some(0.0), Some(0.25), Some(1.1), Some(-0.0), None, Some(0.0), Some(-1.0)];
    selections.iter().enumerate().map(|(query, selection)| SearchOptions {
        selection: selection.as_ref(),
        exclude_index: (rows != 0).then(|| (query * 7 + 1) % rows),
        min_score: thresholds[query % thresholds.len()],
    }).collect()
}

fn singles(query: &Array2<f64>, k: usize, measure: SimilarityMeasure, seed: u64) -> Vec<StreamingTopK> {
    query.outer_iter().map(|row| StreamingTopK::new(row.to_owned(), k, measure, Some(seed))).collect()
}

// Independent one-query streams do not use the candidate cache. Fold the
// additional global exclusion into a block-local selection, keeping both
// exclusions active without changing the source row IDs or random streams.
fn append_singles(
    streams: &mut [StreamingTopK], block: &Array2<f64>, options: &[SearchOptions<'_>],
    exclusions: &[Option<usize>],
) {
    for (query, stream) in streams.iter_mut().enumerate() {
        let base = stream.rows_seen();
        let selected = CandidateSelection::new(block.nrows(), (0..block.nrows()).filter(|&row| {
            options[query].selection.map_or(true, |selection| selection.indices().binary_search(&row).is_ok())
                && exclusions[query] != Some(base + row)
        })).unwrap();
        stream.add_block_filtered(block, SearchOptions {
            selection: Some(&selected),
            exclude_index: options[query].exclude_index,
            min_score: options[query].min_score,
        }).unwrap();
    }
}

fn expected(streams: &[StreamingTopK]) -> Vec<Vec<SimilarityMatch>> {
    streams.iter().map(|stream| stream.matches().to_vec()).collect()
}

fn same(actual: &[Vec<SimilarityMatch>], expected: &[Vec<SimilarityMatch>]) {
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
fn mixed_shortlists_cross_cache_windows_and_match_single_query_streams_at_every_prefix() {
    let directory = Directory::new();
    let path = directory.path();
    let dimensions = 43;
    let query = queries(8, dimensions);
    let logical = fixture(191, dimensions);
    let strided = Array2::from_shape_fn((382, dimensions * 2), |(row, column)| {
        logical[(row / 2, column / 2)]
    }).slice_move(s![..;2, ..;2]);
    let blocks = [fixture(13, dimensions), Array2::zeros((0, dimensions)), strided, fixture(4, dimensions)];
    let exclusions = [Some(45), Some(77), Some(usize::MAX), None, Some(16), None, None, Some(0)];
    for measure in MEASURES {
        let query_index = SimilarityIndex::new(query.clone(), measure);
        for workers in [1, 4] {
            ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
                for k in [1, 9, 128] {
                    let mut reference = singles(&query, k, measure, SEED);
                    let mut raw = StreamingTopKMany::new(query.clone(), k, measure, Some(SEED));
                    let mut prepared = StreamingTopKMany::from_index(&query_index, k, Some(SEED));
                    let mut reader = StreamingTopKMany::new(query.clone(), k, measure, Some(SEED));
                    let mut saved = StreamingTopKMany::from_index(&query_index, k, Some(SEED));
                    let mut count = 0;
                    for block in &blocks {
                        let selected = selections(block.nrows(), query.nrows());
                        let filters = options(&selected, block.nrows());
                        append_singles(&mut reference, block, &filters, &exclusions);
                        raw.add_block_with_options(block, &filters, Some(&exclusions)).unwrap();
                        let index = SimilarityIndex::new(block.clone(), measure);
                        prepared.add_index_with_options(&index, &filters, Some(&exclusions)).unwrap();
                        reader.add_reader_with_options(snapshot(&index).as_slice(), 61, &filters, Some(&exclusions)).unwrap();
                        index.save(&path).unwrap();
                        saved.add_file_with_options(&path, 37, &filters, Some(&exclusions)).unwrap();
                        count += block.nrows();
                        let expected = expected(&reference);
                        for actual in [&raw, &prepared, &reader, &saved] {
                            assert_eq!(actual.rows_seen(), count);
                            same(actual.matches(), &expected);
                        }
                        assert!(expected[5].is_empty() && expected[6].is_empty());
                        assert!(expected[4].iter().all(|entry| entry.score.to_bits() == 0.0_f64.to_bits()));
                    }
                }
            });
        }
    }
}

#[test]
fn cap_boundaries_and_repeated_saved_shards_preserve_global_sampled_streams() {
    let directory = Directory::new();
    let path = directory.path();
    for (measure, dimensions) in [
        (SimilarityMeasure::DistanceCorrelation, 1031),
        (SimilarityMeasure::ApproximateDistanceCorrelation, 1000),
        (SimilarityMeasure::ApproximateDistanceCorrelation, 1001),
    ] {
        let query = queries(4, dimensions);
        let prefix = fixture(7, dimensions);
        let logical = fixture(73, dimensions);
        let reversed = Array2::from_shape_fn((73, dimensions), |(row, column)| {
            logical[(72 - row, dimensions - 1 - column)]
        }).slice_move(s![..;-1, ..;-1]);
        let index = SimilarityIndex::new(reversed.clone(), measure);
        index.save(&path).unwrap();
        let selected = selections(73, 4);
        let filters = options(&selected, 73);
        let prefix_selected = selections(7, 4);
        let prefix_filters = options(&prefix_selected, 7);
        let exclusions = [Some(39), Some(84), None, Some(usize::MAX)];
        for seed in [0, u64::MAX] {
            for chunk_rows in [1, 37, 100] {
                let mut reference = singles(&query, 5, measure, seed);
                let mut raw = StreamingTopKMany::new(query.clone(), 5, measure, Some(seed));
                let mut prepared = StreamingTopKMany::new(query.clone(), 5, measure, Some(seed));
                let mut saved = StreamingTopKMany::new(query.clone(), 5, measure, Some(seed));
                append_singles(&mut reference, &prefix, &prefix_filters, &exclusions);
                for stream in [&mut raw, &mut prepared, &mut saved] {
                    stream.add_block_with_options(&prefix, &prefix_filters, Some(&exclusions)).unwrap();
                }
                for append in 1..=2 {
                    append_singles(&mut reference, &reversed, &filters, &exclusions);
                    raw.add_block_with_options(&reversed, &filters, Some(&exclusions)).unwrap();
                    prepared.add_index_with_options(&index, &filters, Some(&exclusions)).unwrap();
                    saved.add_file_with_options(&path, chunk_rows, &filters, Some(&exclusions)).unwrap();
                    let expected = expected(&reference);
                    for stream in [&raw, &prepared, &saved] {
                        assert_eq!(stream.rows_seen(), 7 + append * 73);
                        same(stream.matches(), &expected);
                    }
                }
            }
        }
    }
}

#[test]
fn many_disjoint_and_boundary_overlapping_shortlists_never_cross_query_membership() {
    let query = queries(137, 23);
    let block = fixture(2048, 23);
    let selected: Vec<_> = (0..query.nrows()).map(|row| {
        CandidateSelection::new(block.nrows(), if row % 11 == 0 {
            Vec::new()
        } else {
            // Shared rows straddle full 32-row cache windows; the high IDs
            // differ per query and mostly appear in only one shortlist.
            vec![0, 30, 31, 32, 33, 62, 63, 64, 100 + row * 8, 101 + row * 8]
        }).unwrap()
    }).collect();
    let filters: Vec<_> = selected.iter().enumerate().map(|(row, selection)| SearchOptions {
        selection: Some(selection), exclude_index: Some(30 + row % 5), min_score: Some(-1.0),
    }).collect();
    let exclusions: Vec<_> = (0..query.nrows()).map(|row| Some(100 + row * 8)).collect();
    for measure in MEASURES {
        let mut reference = singles(&query, 7, measure, SEED);
        append_singles(&mut reference, &block, &filters, &exclusions);
        let expected = expected(&reference);
        for workers in [1, 4] {
            ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
                let mut raw = StreamingTopKMany::new(query.clone(), 7, measure, Some(SEED));
                raw.add_block_with_options(&block, &filters, Some(&exclusions)).unwrap();
                same(raw.matches(), &expected);
                let index = SimilarityIndex::new(block.clone(), measure);
                let mut prepared = StreamingTopKMany::new(query.clone(), 7, measure, Some(SEED));
                prepared.add_index_with_options(&index, &filters, Some(&exclusions)).unwrap();
                same(prepared.matches(), &expected);
            });
        }
    }
}

#[test]
fn interleaved_disjoint_shortlists_keep_the_independent_scoring_path_and_filters() {
    let query = queries(4, 31);
    let block = fixture(257, 31);
    let selected: Vec<_> = (0..4).map(|query| {
        CandidateSelection::new(257, (query..257).step_by(4)).unwrap()
    }).collect();
    let filters: Vec<_> = selected.iter().enumerate().map(|(query, selection)| SearchOptions {
        selection: Some(selection), exclude_index: Some(16 + query), min_score: Some(0.0),
    }).collect();
    let exclusions = [Some(64), Some(65), Some(66), Some(67)];
    for measure in MEASURES {
        let mut reference = singles(&query, 7, measure, SEED);
        append_singles(&mut reference, &block, &filters, &exclusions);
        let expected = expected(&reference);
        let index = SimilarityIndex::new(block.clone(), measure);
        let bytes = snapshot(&index);
        for workers in [1, 4] {
            ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
                let mut raw = StreamingTopKMany::new(query.clone(), 7, measure, Some(SEED));
                raw.add_block_with_options(&block, &filters, Some(&exclusions)).unwrap();
                same(raw.matches(), &expected);
                let mut prepared = StreamingTopKMany::new(query.clone(), 7, measure, Some(SEED));
                prepared.add_index_with_options(&index, &filters, Some(&exclusions)).unwrap();
                same(prepared.matches(), &expected);
                let mut saved = StreamingTopKMany::new(query.clone(), 7, measure, Some(SEED));
                saved.add_reader_with_options(bytes.as_slice(), 83, &filters, Some(&exclusions)).unwrap();
                assert_eq!(saved.rows_seen(), 257);
                same(saved.matches(), &expected);
            });
        }
    }
}

#[test]
fn constants_with_large_unrestricted_lists_do_not_change_sparse_nonconstant_results() {
    let directory = Directory::new();
    let path = directory.path();
    let mut query = queries(5, 47);
    query.row_mut(2).fill(0.0);
    query.row_mut(3).fill(f64::MAX);
    query.row_mut(4).fill(f64::NAN);
    let block = fixture(1025, 47);
    let first = CandidateSelection::new(1025, [2, 33, 64, 1024]).unwrap();
    let second = CandidateSelection::new(1025, [0, 32, 65, 1023]).unwrap();
    let empty = CandidateSelection::new(1025, []).unwrap();
    let filters = [
        SearchOptions { selection: Some(&first), exclude_index: Some(33), min_score: Some(0.0) },
        SearchOptions { selection: Some(&second), exclude_index: Some(65), min_score: None },
        SearchOptions { selection: None, exclude_index: Some(0), min_score: Some(0.0) },
        SearchOptions { selection: None, exclude_index: None, min_score: Some(f64::MIN_POSITIVE) },
        SearchOptions { selection: Some(&empty), ..SearchOptions::default() },
    ];
    let exclusions = [Some(1024), Some(usize::MAX), Some(1), None, None];
    for measure in MEASURES {
        let mut reference = singles(&query, 11, measure, SEED);
        append_singles(&mut reference, &block, &filters, &exclusions);
        let expected = expected(&reference);
        assert!(expected[3].is_empty() && expected[4].is_empty());
        assert!(expected[2].iter().all(|entry| entry.score == 0.0));
        let mut raw = StreamingTopKMany::new(query.clone(), 11, measure, Some(SEED));
        raw.add_block_with_options(&block, &filters, Some(&exclusions)).unwrap();
        same(raw.matches(), &expected);
        let index = SimilarityIndex::new(block.clone(), measure);
        index.save(&path).unwrap();
        let mut saved = StreamingTopKMany::new(query.clone(), 11, measure, Some(SEED));
        // Many chunks have only one or no eligible nonconstant queries.
        saved.add_file_with_options(&path, 32, &filters, Some(&exclusions)).unwrap();
        same(saved.matches(), &expected);
    }
}

#[test]
fn cached_saved_work_remains_transactional_and_rejects_all_invalid_options_before_mutation() {
    let query = queries(4, 37);
    let prefix = fixture(11, 37);
    let block = fixture(97, 37);
    let exclusions = [None, Some(43), Some(usize::MAX), None];
    for measure in MEASURES {
        let index = SimilarityIndex::new(block.clone(), measure);
        let good = snapshot(&index);
        let selected = selections(97, 4);
        let filters = options(&selected, 97);
        for k in [0, 7] {
            let mut stream = StreamingTopKMany::new(query.clone(), k, measure, Some(SEED));
            stream.add_block(&prefix).unwrap();
            let before = stream.matches().to_vec();
            let wrong = CandidateSelection::new(98, [97]).unwrap();
            let invalid_options = [
                SearchOptions { selection: Some(&wrong), ..SearchOptions::default() },
                SearchOptions { exclude_index: Some(97), ..SearchOptions::default() },
                SearchOptions { min_score: Some(f64::NAN), ..SearchOptions::default() },
            ];
            for invalid in invalid_options {
                let mut invalid_filters = filters.clone();
                invalid_filters[3] = invalid;
                assert!(stream.add_block_with_options(&block, &invalid_filters, Some(&exclusions)).is_err());
                assert_eq!(stream.add_reader_with_options(good.as_slice(), 41, &invalid_filters, Some(&exclusions))
                    .unwrap_err().kind(), io::ErrorKind::InvalidInput);
                assert_eq!(stream.rows_seen(), 11);
                same(stream.matches(), &before);
            }
            assert!(stream.add_block_with_options(&block, &filters[..3], None).is_err());
            assert!(stream.add_index_with_options(&index, &filters, Some(&exclusions[..3])).is_err());
            assert!(stream.add_reader_with_options(good.as_slice(), 0, &filters, None).is_err());
            for corruption in 0..3 {
                let mut bad = good.clone();
                match corruption {
                    0 => *bad.last_mut().unwrap() ^= 1,
                    1 => bad.truncate(bad.len() - 3),
                    _ => bad.push(1),
                }
                assert!(stream.add_reader_with_options(bad.as_slice(), 41, &filters, Some(&exclusions)).is_err());
                assert_eq!(stream.rows_seen(), 11);
                same(stream.matches(), &before);
            }
            let mut reference = singles(&query, k, measure, SEED);
            for single in &mut reference { single.add_block(&prefix).unwrap(); }
            append_singles(&mut reference, &block, &filters, &exclusions);
            stream.add_reader_with_options(good.as_slice(), 41, &filters, Some(&exclusions)).unwrap();
            assert_eq!(stream.rows_seen(), 108);
            same(stream.matches(), &expected(&reference));
        }
    }
}

#[test]
fn zero_width_empty_and_single_query_batches_keep_validation_and_existing_scoring() {
    for measure in MEASURES {
        for dimensions in [0, 31] {
            for count in [0, 1, 2] {
                let query = queries(count, dimensions);
                let block = fixture(37, dimensions);
                let selected = selections(37, count);
                let filters = options(&selected, 37);
                let exclusions = vec![None; count];
                let mut reference = singles(&query, 5, measure, SEED);
                append_singles(&mut reference, &block, &filters, &exclusions);
                let mut stream = StreamingTopKMany::new(query, 5, measure, Some(SEED));
                stream.add_block_with_options(&block, &filters, Some(&exclusions)).unwrap();
                assert_eq!(stream.rows_seen(), 37);
                same(stream.matches(), &expected(&reference));
                let index = SimilarityIndex::new(block, measure);
                let before = stream.matches().to_vec();
                let mut bad = snapshot(&index);
                *bad.last_mut().unwrap() ^= 1;
                assert!(stream.add_reader_with_options(bad.as_slice(), 11, &filters, Some(&exclusions)).is_err());
                assert_eq!(stream.rows_seen(), 37);
                same(stream.matches(), &before);
            }
        }
    }
}

