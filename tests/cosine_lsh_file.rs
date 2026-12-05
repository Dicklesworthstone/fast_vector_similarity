//! Saved ANN queries preserve loaded-index results without retaining the corpus.
use fast_vector_similarity::{
    CandidateSelection, CosineLshFileIndex, CosineLshIndex, SearchOptions,
    SimilarityIndex, SimilarityMatch, SimilarityMeasure,
};
use ndarray::{array, s, Array1, Array2, ShapeBuilder};
use rayon::ThreadPoolBuilder;
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

fn angular(rows: Array2<f64>, tables: usize, bits: usize, seed: u64) -> CosineLshIndex {
    CosineLshIndex::from_index(
        &SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity), tables, bits, seed,
    ).unwrap()
}

fn bytes(index: &CosineLshIndex) -> Vec<u8> {
    let mut bytes = Vec::new();
    index.write_to(&mut bytes).unwrap();
    bytes
}

struct TempFile(PathBuf);
impl TempFile {
    fn new(bytes: &[u8]) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!("fvs-disk-lsh-{}-{}.bin",
            std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::write(&path, bytes).unwrap();
        Self(path)
    }
}
impl Drop for TempFile { fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); } }

fn same(actual: &[SimilarityMatch], expected: &[SimilarityMatch]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert_eq!((a.index, a.score.to_bits()), (b.index, b.score.to_bits()));
    }
}

fn same_rows(actual: &[Vec<SimilarityMatch>], expected: &[Vec<SimilarityMatch>]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) { same(a, b); }
}

fn fix_checksum(data: &mut [u8]) {
    let end = data.len() - 8;
    let hash = data[..end].iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    data[end..].copy_from_slice(&hash.to_le_bytes());
}

#[test]
fn all_query_filter_modes_probes_layouts_and_workers_match_loaded_score_bits() {
    let mut rows = Array2::from_shape_fn((83, 11).f(), |(r, c)| {
        ((r * 17 + c * c + r * c * 3) % 43) as f64 - 21.0
    });
    let duplicate = rows.row(4).to_owned();
    for row in [63, 79] { rows.row_mut(row).assign(&duplicate); }
    rows.row_mut(80).fill(0.0);
    rows.row_mut(81).fill(f64::NAN);
    for column in 0..11 {
        rows[(5, column)] = if column % 2 == 0 { f64::MAX } else { -f64::MAX / 3.0 };
        rows[(6, column)] = f64::from_bits((column + 1) as u64);
    }
    let loaded = angular(rows.clone(), 5, 4, 29);
    let file = TempFile::new(&bytes(&loaded));
    let disk = CosineLshFileIndex::open(&file.0).unwrap();
    assert_eq!((disk.len(), disk.dimensions(), disk.tables(), disk.bits(), disk.seed()),
        (83, 11, 5, 4, 29));
    assert!(!disk.is_empty());
    assert_eq!(disk.max_probes_per_table(), 16);
    let queries = Array2::from_shape_fn((5, 11).f(), |(r, c)| rows[([4, 5, 6, 80, 81][r], c)])
        .slice_move(s![..;-1, ..]);
    let sparse = CandidateSelection::new(rows.nrows(), [0, 4, 5, 6, 63, 79, 80, 81]).unwrap();
    let dense = CandidateSelection::new(rows.nrows(), (0..rows.nrows()).filter(|row| row % 3 != 1)).unwrap();
    let empty = CandidateSelection::new(rows.nrows(), []).unwrap();
    let options = [
        SearchOptions::default(),
        SearchOptions { selection: Some(&empty), ..SearchOptions::default() },
        SearchOptions { selection: Some(&sparse), exclude_index: Some(4), min_score: Some(-0.3) },
        SearchOptions { selection: Some(&dense), exclude_index: Some(5), min_score: Some(0.0) },
        SearchOptions { selection: None, exclude_index: Some(79), min_score: None },
    ];
    let shared = SearchOptions { selection: Some(&dense), exclude_index: Some(4), min_score: Some(-0.25) };
    let excluded = [Some(5), None, Some(6), Some(63), Some(79)];
    for workers in [1, 3] {
        ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
            for probes in [1, 5, 16] {
                for k in [0, 1, 9, usize::MAX] {
                    same_rows(&disk.top_k_many(&queries, k, probes, None, Some(&excluded)).unwrap(),
                        &loaded.top_k_many(&queries, k, probes, None, Some(&excluded)).unwrap());
                    same_rows(&disk.top_k_many_filtered(&queries, k, probes, shared, Some(&excluded)).unwrap(),
                        &loaded.top_k_many_filtered(&queries, k, probes, shared, Some(&excluded)).unwrap());
                    same_rows(&disk.top_k_many_with_options(&queries, k, probes, &options, Some(&excluded)).unwrap(),
                        &loaded.top_k_many_with_options(&queries, k, probes, &options, Some(&excluded)).unwrap());
                    for (row, query) in queries.rows().into_iter().enumerate() {
                        let query = query.to_owned();
                        same(&disk.top_k_filtered(&query, k, probes, options[row]).unwrap(),
                            &loaded.top_k_filtered(&query, k, probes, options[row]).unwrap());
                    }
                }
            }
        });
    }
    let query = rows.row(4).to_owned();
    let exact = SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity);
    let expected = exact.top_k(&query, 83, None);
    same(&disk.top_k(&query, 83, 16, None, None).unwrap(), &expected);
    let boundary = expected[4].score;
    let options = SearchOptions { min_score: Some(boundary), ..SearchOptions::default() };
    same(&disk.top_k_filtered(&query, 83, 16, options).unwrap(),
        &exact.top_k_filtered(&query, 83, None, options).unwrap());
}

#[test]
fn duplicate_heavy_buckets_deduplicate_and_sparse_filters_keep_original_ids() {
    const POSITIVE: usize = 3073;
    const ROWS: usize = 4099;
    let rows = Array2::from_shape_fn((ROWS, 1), |(row, _)| if row < POSITIVE { 1.0 } else { -1.0 });
    let loaded = angular(rows, 16, 1, 77);
    let file = TempFile::new(&bytes(&loaded));
    let disk = CosineLshFileIndex::open(&file.0).unwrap();
    let selected = CandidateSelection::new(ROWS, (0..ROWS).step_by(3)).unwrap();
    let options = SearchOptions { selection: Some(&selected), exclude_index: Some(0), min_score: Some(1.0) };
    let queries = array![[1.0], [-1.0], [0.0]];
    let excluded = [Some(3), Some(POSITIVE), None];
    for probes in [1, 2] {
        same_rows(&disk.top_k_many_filtered(&queries, 7, probes, options, Some(&excluded)).unwrap(),
            &loaded.top_k_many_filtered(&queries, 7, probes, options, Some(&excluded)).unwrap());
        let result = disk.top_k(&array![1.0], 11, probes, Some(1.0), Some(0)).unwrap();
        assert_eq!(result.iter().map(|hit| hit.index).collect::<Vec<_>>(), (1..12).collect::<Vec<_>>());
        assert!(result.iter().all(|hit| hit.score.to_bits() == 1.0f64.to_bits()));
    }
}

#[test]
fn actual_saved_planes_are_used_independently_of_seed_and_v2_empty_generations() {
    let rows = Array2::from_shape_fn((37, 7), |(r, c)| ((r * 13 + c * 7) % 29) as f64 - 14.0);
    let original = angular(rows.clone(), 3, 4, 18);
    let mut saved = bytes(&original);
    saved[32..40].copy_from_slice(&u64::MAX.to_le_bytes());
    fix_checksum(&mut saved);
    let path = TempFile::new(&saved);
    let disk = CosineLshFileIndex::open(&path.0).unwrap();
    assert_eq!(disk.seed(), u64::MAX);
    for probes in [1, 7, 16] {
        same_rows(&disk.top_k_many(&rows, 7, probes, None, None).unwrap(),
            &original.top_k_many(&rows, 7, probes, None, None).unwrap());
    }
    let deleted = original.without_rows(&(0..rows.nrows()).collect::<Vec<_>>()).unwrap();
    let saved = bytes(&deleted);
    assert_eq!(u32::from_le_bytes(saved[8..12].try_into().unwrap()), 2);
    let path = TempFile::new(&saved);
    let disk = CosineLshFileIndex::open(&path.0).unwrap();
    assert_eq!(disk.len(), rows.nrows());
    assert!(disk.top_k(&rows.row(0).to_owned(), 7, 16, None, None).unwrap().is_empty());
    let refilled = deleted.with_replaced(&[9], rows.slice(s![3..4, ..]).to_owned()).unwrap();
    let path = TempFile::new(&bytes(&refilled));
    let disk = CosineLshFileIndex::open(&path.0).unwrap();
    same_rows(&disk.top_k_many(&rows, 7, 16, None, None).unwrap(),
        &refilled.top_k_many(&rows, 7, 16, None, None).unwrap());
    for (shape, bits) in [((0, 0), 1), ((0, 7), 64), ((5, 0), 64), ((5, 7), 16)] {
        let index = angular(Array2::zeros(shape), 1, bits, 8);
        let path = TempFile::new(&bytes(&index));
        let disk = CosineLshFileIndex::open(&path.0).unwrap();
        assert_eq!((disk.len(), disk.dimensions(), disk.bits()), (shape.0, shape.1, bits));
        assert!(disk.top_k(&Array1::zeros(shape.1), 7, disk.max_probes_per_table(), None, None).unwrap().is_empty());
    }
    let wide = angular(array![[1.0], [-1.0], [0.0]], 3, 64, 19);
    let path = TempFile::new(&bytes(&wide));
    let disk = CosineLshFileIndex::open(&path.0).unwrap();
    for probes in [1, 3] {
        same(&disk.top_k(&array![1.0], 7, probes, None, None).unwrap(),
            &wide.top_k(&array![1.0], 7, probes, None, None).unwrap());
    }
}

#[test]
fn every_truncation_corruption_and_checksummed_invalid_posting_is_rejected_at_open() {
    let source = angular(array![[1.0, 0.0], [0.0, 1.0], [-1.0, 1.0], [0.0, 0.0]], 2, 3, 7);
    let saved = bytes(&source);
    let file = TempFile::new(&saved);
    for end in 0..saved.len() {
        std::fs::write(&file.0, &saved[..end]).unwrap();
        assert!(CosineLshFileIndex::open(&file.0).is_err(), "accepted truncation {end}");
    }
    for position in 0..saved.len() {
        let mut damaged = saved.clone();
        damaged[position] ^= 1;
        std::fs::write(&file.0, damaged).unwrap();
        assert!(CosineLshFileIndex::open(&file.0).is_err(), "accepted corruption {position}");
    }
    let mut trailing = saved.clone();
    trailing.push(0);
    std::fs::write(&file.0, trailing).unwrap();
    assert!(CosineLshFileIndex::open(&file.0).is_err());
    let corpus_bytes = u64::from_le_bytes(saved[40..48].try_into().unwrap()) as usize;
    let planes = 48 + corpus_bytes;
    let postings = planes + 3 * 2 * 8;
    for (offset, replacement) in [
        (8, 3u32.to_le_bytes().to_vec()),
        (12, 2u32.to_le_bytes().to_vec()),
        (16, 0u64.to_le_bytes().to_vec()),
        (24, 65u64.to_le_bytes().to_vec()),
        (40, u64::MAX.to_le_bytes().to_vec()),
        (61, vec![0]), // Cosine must use prepared storage=1, never raw fixed rows.
        (planes, f64::NAN.to_bits().to_le_bytes().to_vec()),
        (planes, 2.0f64.to_bits().to_le_bytes().to_vec()),
        (postings, u64::MAX.to_le_bytes().to_vec()),
        (postings + 8, 4u64.to_le_bytes().to_vec()),
        (postings + 8, 3u64.to_le_bytes().to_vec()),
        (postings + 16, saved[postings..postings + 16].to_vec()),
    ] {
        let mut damaged = saved.clone();
        damaged[offset..offset + replacement.len()].copy_from_slice(&replacement);
        fix_checksum(&mut damaged);
        std::fs::write(&file.0, damaged).unwrap();
        assert!(CosineLshFileIndex::open(&file.0).is_err(), "accepted semantic corruption at {offset}");
    }
    let mut wrong_signature = saved;
    wrong_signature[postings] ^= 1;
    fix_checksum(&mut wrong_signature);
    std::fs::write(&file.0, wrong_signature).unwrap();
    assert!(CosineLshFileIndex::open(&file.0).is_err());
}

#[test]
fn query_validation_still_applies_to_empty_zero_k_and_undefined_paths() {
    for rows in [Array2::zeros((0, 3)), Array2::zeros((3, 3)), array![[1.0, 2.0, 3.0]]] {
        let n = rows.nrows();
        let path = TempFile::new(&bytes(&angular(rows, 2, 3, 0)));
        let disk = CosineLshFileIndex::open(&path.0).unwrap();
        let query = array![0.0, 0.0, 0.0];
        let queries = Array2::zeros((0, 3));
        let wrong = CandidateSelection::new(n + 1, []).unwrap();
        let empty = CandidateSelection::new(n, []).unwrap();
        for k in [0, 7] {
            for probes in [0, 9, usize::MAX] {
                assert_eq!(disk.top_k(&query, k, probes, None, None).unwrap_err().kind(), io::ErrorKind::InvalidInput);
                assert!(disk.top_k_many(&queries, k, probes, None, None).is_err());
            }
            for options in [
                SearchOptions { selection: Some(&wrong), ..SearchOptions::default() },
                SearchOptions { exclude_index: Some(n), ..SearchOptions::default() },
                SearchOptions { min_score: Some(f64::NAN), ..SearchOptions::default() },
                SearchOptions { selection: Some(&empty), min_score: Some(f64::INFINITY), exclude_index: None },
            ] {
                assert!(disk.top_k_filtered(&query, k, 1, options).is_err());
                assert!(disk.top_k_many_filtered(&queries, k, 1, options, None).is_err());
            }
            assert!(disk.top_k(&array![1.0], k, 1, None, None).is_err());
            assert!(disk.top_k_many(&Array2::zeros((0, 2)), k, 1, None, None).is_err());
            assert!(disk.top_k_many(&queries, k, 1, None, Some(&[None])).is_err());
            assert!(disk.top_k_many_with_options(&queries, k, 1, &[SearchOptions::default()], None).is_err());
            let one = array![[1.0, 2.0, 3.0]];
            assert!(disk.top_k_many(&one, k, 1, None, Some(&[Some(n)])).is_err());
            assert!(disk.top_k_many_with_options(&one, k, 1, &[], None).is_err());
            assert!(disk.top_k_many(&queries, k, 1, None, None).unwrap().is_empty());
            assert!(disk.top_k_filtered(&query, k, 1, SearchOptions { selection: Some(&empty),
                ..SearchOptions::default() }).unwrap().is_empty());
        }
    }
}

#[cfg(unix)]
#[test]
fn atomic_path_replacement_and_unlink_keep_the_original_file_identity() {
    let original = angular(array![[1.0, 0.0], [0.0, 1.0]], 2, 2, 7);
    let replacement = angular(array![[-1.0, 0.0], [-1.0, 0.0]], 2, 2, 81);
    let file = TempFile::new(&bytes(&original));
    let disk = CosineLshFileIndex::open(&file.0).unwrap();
    replacement.save(&file.0).unwrap();
    let next = CosineLshFileIndex::open(&file.0).unwrap();
    std::fs::remove_file(&file.0).unwrap();
    let query = array![1.0, 0.0];
    same(&disk.top_k(&query, 7, 4, None, None).unwrap(), &original.top_k(&query, 7, 4, None, None).unwrap());
    same(&next.top_k(&query, 7, 4, None, None).unwrap(), &replacement.top_k(&query, 7, 4, None, None).unwrap());
    same_rows(&disk.pairwise_top_k_rows(1, 4, None, 1..2).unwrap(),
        &original.pairwise_top_k_rows(1, 4, None, 1..2).unwrap());
}

#[test]
fn in_place_edits_and_checksum_token_changes_are_rejected_even_without_scoring() {
    let saved = bytes(&angular(array![[1.0, 2.0], [2.0, 1.0]], 2, 3, 7));
    for change in 0..3 {
        let file = TempFile::new(&saved);
        let disk = CosineLshFileIndex::open(&file.0).unwrap();
        let modified = std::fs::metadata(&file.0).unwrap().modified().unwrap();
        let mut output = std::fs::OpenOptions::new().write(true).open(&file.0).unwrap();
        match change {
            0 => output.set_len(saved.len() as u64 - 1).unwrap(),
            1 => output.set_modified(SystemTime::now() + Duration::from_secs(2)).unwrap(),
            _ => {
                let mut changed = saved.clone();
                *changed.last_mut().unwrap() ^= 1;
                output.write_all(&changed).unwrap();
                output.set_modified(modified).unwrap();
            }
        }
        drop(output);
        for k in [0, 3] {
            assert!(disk.pairwise_top_k_rows(k, 1, None, 1..2).is_err());
            assert!(disk.pairwise_top_k_rows(k, 1, None, 1..1).is_err());
            assert!(disk.top_k(&array![0.0, 0.0], k, 1, None, None).is_err());
            assert!(disk.top_k_many(&Array2::zeros((0, 2)), k, 1, None, None).is_err());
            assert!(disk.top_k_many_with_options(&Array2::zeros((0, 2)), k, 1, &[], None).is_err());
        }
    }
}

#[test]
fn concurrent_queries_share_a_pinned_descriptor_without_sharing_seek_positions() {
    let rows = Array2::from_shape_fn((53, 7), |(r, c)| ((r * 11 + c * 7) % 31) as f64 - 15.0);
    let loaded = angular(rows.clone(), 5, 4, 17);
    let file = TempFile::new(&bytes(&loaded));
    let disk = CosineLshFileIndex::open(&file.0).unwrap();
    let expected = loaded.top_k_many(&rows, 7, 7, Some(-0.2), None).unwrap();
    std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..3).map(|_| scope.spawn(|| {
            disk.top_k_many(&rows, 7, 7, Some(-0.2), None).unwrap()
        })).collect();
        for job in jobs { same_rows(&job.join().unwrap(), &expected); }
    });
}

#[test]
fn contiguous_reads_validate_each_selected_row_across_block_boundaries() {
    // With two coordinates, 3000 contiguous 24-byte rows span multiple reads.
    let rows = Array2::from_shape_fn((3000, 2), |(_, col)| if col == 0 { 1.0 } else { 0.0 });
    let saved = bytes(&angular(rows, 1, 1, 42));
    let file = TempFile::new(&saved);
    let disk = CosineLshFileIndex::open(&file.0).unwrap();
    let modified = std::fs::metadata(&file.0).unwrap().modified().unwrap();

    // Keep the metadata/identity tokens intact, so detection depends on
    // decoding the selected row rather than the cheap identity checks.
    use std::io::{Seek, SeekFrom};
    let mut output = std::fs::OpenOptions::new().write(true).open(&file.0).unwrap();
    let damaged = 2800;
    output.seek(SeekFrom::Start(88 + 24 * damaged as u64)).unwrap();
    output.write_all(&2.0f64.to_le_bytes()).unwrap();
    output.set_modified(modified).unwrap();
    drop(output);

    let query = array![1.0, 0.0];
    let matches = disk.top_k(&query, 1, 1, None, Some(damaged)).unwrap();
    assert_eq!(matches[0].index, 0);
    assert_eq!(disk.top_k(&query, 1, 1, None, None).unwrap_err().kind(), io::ErrorKind::InvalidData);
}

#[test]
fn graph_partitions_preserve_original_ids_and_loaded_score_bits() {
    let mut rows = Array2::from_shape_fn((31, 7), |(r, c)| {
        ((r * 17 + c * c + r * c * 3) % 43) as f64 - 21.0
    });
    for id in [1, 7, 16] {
        rows.row_mut(id).fill(0.0);
        rows[(id, 0)] = 1.0;
    }
    rows.row_mut(21).fill(0.0);
    rows[(22, 0)] = f64::NAN;
    let index = angular(rows, 3, 4, 50).without_rows(&[20]).unwrap();
    let path = TempFile::new(&bytes(&index));
    let disk = CosineLshFileIndex::open(&path.0).unwrap();
    for probes in [1, 5, 16] {
        for (k, minimum) in [(0, None), (1, Some(1.0)), (8, Some(-0.1)), (usize::MAX, None)] {
            let complete = index.pairwise_top_k(k, probes, minimum).unwrap();
            for range in [0..13, 13..27, 27..31, 31..31] {
                let local = disk.pairwise_top_k_rows(k, probes, minimum, range.clone()).unwrap();
                same_rows(&local, &complete[range]);
            }
        }
    }
    let only = disk.pairwise_top_k_rows(2, 16, Some(1.0), 16..17).unwrap();
    assert_eq!(only[0].iter().map(|m| m.index).collect::<Vec<_>>(), [1, 7]);
    assert!(disk.pairwise_top_k_rows(10, 16, None, 20..23).unwrap().iter().all(Vec::is_empty));
    for (probes, minimum, range) in [
        (0, None, 0..0), (17, None, 31..31), (1, Some(f64::NAN), 1..1),
        (1, None, 32..32), (1, None, std::ops::Range { start: 2, end: 1 }),
    ] {
        assert_eq!(disk.pairwise_top_k_rows(0, probes, minimum, range).unwrap_err().kind(),
            io::ErrorKind::InvalidInput);
    }
}

#[test]
fn disk_graph_threshold_keeps_lower_id_first_rounding() {
    let rows = Array2::from_shape_fn((31, 7), |(r, c)| {
        ((r * 17 + c * c + r * c * 3) % 43) as f64 - 21.0
    });
    let exact = SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity);
    let directed = exact.scores_index(&exact, None).unwrap();
    let canonical = exact.pairwise_similarity(Some(0));
    let (higher, lower) = (0..exact.len()).flat_map(|hi| (0..hi).map(move |lo| (hi, lo)))
        .find(|&(hi, lo)| canonical[(hi, lo)] > directed[(hi, lo)])
        .expect("fixture contains an edge at a norm-division rounding boundary");
    let minimum = Some(canonical[(higher, lower)]);
    let index = CosineLshIndex::from_index(&exact, 2, 4, 51).unwrap();
    let path = TempFile::new(&bytes(&index));
    let disk = CosineLshFileIndex::open(&path.0).unwrap();
    let graph = disk.pairwise_top_k_rows(usize::MAX, 16, minimum, higher..higher + 1).unwrap();
    let expected = exact.pairwise_top_k(usize::MAX, None, minimum).unwrap();
    same(&graph[0], &expected[higher]);
    assert!(graph[0].iter().any(|m| m.index == lower));
}
