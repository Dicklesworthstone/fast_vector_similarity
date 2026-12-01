use fast_vector_similarity::{PairwiseFileTiles, PairwiseFileTopK, SimilarityIndex, SimilarityMeasure};
use ndarray::{array, Array2};
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fvs-pairwise-file-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed),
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
    Array2::from_shape_fn((rows, dimensions), |(r, c)| {
        ((c * c + (r + 3) * c + r * 11) % 29) as f64 - 14.0
    })
}

fn bytes(index: &SimilarityIndex) -> Vec<u8> {
    let mut bytes = Vec::new();
    index.write_to(&mut bytes).unwrap();
    bytes
}

fn checksum(bytes: &mut [u8]) {
    let end = bytes.len() - 8;
    let hash = bytes[..end].iter().fold(0xcbf29ce484222325u64, |hash, &byte| {
        (hash ^ byte as u64).wrapping_mul(0x100000001b3)
    });
    bytes[end..].copy_from_slice(&hash.to_le_bytes());
}

fn legacy_hoeffding(rows: &Array2<f64>) -> Vec<u8> {
    let mut data = b"FVSIDX\0\0".to_vec();
    data.extend(1u32.to_le_bytes());
    data.extend([5, 0, 0, 0]);
    data.extend((rows.nrows() as u64).to_le_bytes());
    data.extend((rows.ncols() as u64).to_le_bytes());
    data.extend((rows.len() as u64 * 8).to_le_bytes());
    for &value in rows { data.extend(value.to_le_bytes()); }
    data.extend([0; 8]);
    checksum(&mut data);
    data
}

fn assert_value(actual: f64, expected: f64) {
    if expected.is_nan() { assert!(actual.is_nan()); }
    else { assert_eq!(actual.to_bits(), expected.to_bits()); }
}

fn assert_tile(expected: &Array2<f64>, row: usize, column: usize, tile: &Array2<f64>) {
    for ((i, j), &value) in tile.indexed_iter() {
        assert_value(value, expected[(row + i, column + j)]);
    }
}

#[test]
fn tile_grid_metadata_offsets_and_final_validation_are_explicit() {
    let directory = TestDir::new();
    let path = directory.path("corpus.fvs");
    let index = SimilarityIndex::new(fixture(5, 6), SimilarityMeasure::KendallTau);
    index.save(&path).unwrap();
    let expected = index.pairwise_similarity(Some(42));
    let mut tiles = PairwiseFileTiles::open(&path, Some(42), 2, false).unwrap();
    assert_eq!(tiles.total_rows(), 5);
    assert_eq!(tiles.dimensions(), 6);
    assert_eq!(tiles.measure(), SimilarityMeasure::KendallTau);
    assert_eq!(tiles.block_rows(), 2);
    assert!(!tiles.is_distances());
    assert!(!tiles.is_closed() && !tiles.is_validated());
    assert_eq!(tiles.size_hint(), (0, None));
    let positions = [(0, 0), (0, 2), (0, 4), (2, 2), (2, 4), (4, 4)];
    let mut retained = None;
    for (at, &(row, column)) in positions.iter().enumerate() {
        let (actual_row, actual_column, tile) = tiles.next().unwrap().unwrap();
        assert_eq!((actual_row, actual_column), (row, column));
        assert_eq!(tile.dim(), ((5 - row).min(2), (5 - column).min(2)));
        assert_tile(&expected, row, column, &tile);
        assert_eq!(tiles.is_validated(), at + 1 == positions.len());
        assert_eq!(tiles.is_closed(), at + 1 == positions.len());
        if retained.is_none() { retained = Some(tile); }
    }
    assert!(tiles.next().is_none());
    tiles.finish().unwrap();
    tiles.close();
    assert!(tiles.is_validated());
    drop(tiles);
    assert_tile(&expected, 0, 0, &retained.unwrap());
}

#[test]
fn legacy_hoeffding_and_empty_snapshots_keep_pairwise_semantics() {
    let directory = TestDir::new();
    let path = directory.path("legacy.fvs");
    for shape in [(0, 0), (0, 6), (5, 0), (5, 1), (5, 6)] {
        let rows = fixture(shape.0, shape.1);
        fs::write(&path, legacy_hoeffding(&rows)).unwrap();
        let index = SimilarityIndex::new(rows, SimilarityMeasure::HoeffdingD);
        for distances in [false, true] {
            let expected = if distances { index.pairwise_distances(Some(42)) }
                else { index.pairwise_similarity(Some(42)) };
            let mut tiles = PairwiseFileTiles::open(&path, Some(42), 2, distances).unwrap();
            assert_eq!((tiles.total_rows(), tiles.dimensions()), shape);
            assert_eq!(tiles.measure(), SimilarityMeasure::HoeffdingD);
            assert_eq!(tiles.is_distances(), distances);
            let mut count = 0;
            for tile in tiles.by_ref() {
                let (row, column, values) = tile.unwrap();
                assert_tile(&expected, row, column, &values);
                count += 1;
            }
            assert_eq!(count, if shape.0 == 0 { 0 } else { 6 });
            assert!(tiles.is_validated() && tiles.is_closed());
        }
    }
}

#[test]
fn each_pass_withholds_its_last_tile_on_corruption_and_errors_fuse() {
    let directory = TestDir::new();
    let path = directory.path("corrupt.fvs");
    let original = bytes(&SimilarityIndex::new(fixture(5, 6), SimilarityMeasure::HoeffdingD));
    let mut cases = Vec::new();
    let mut bad_checksum = original.clone();
    *bad_checksum.last_mut().unwrap() ^= 1;
    cases.push((bad_checksum, io::ErrorKind::InvalidData));
    cases.push((original[..original.len() - 3].to_vec(), io::ErrorKind::UnexpectedEof));
    let mut trailing = original.clone();
    trailing.push(1);
    cases.push((trailing, io::ErrorKind::InvalidData));
    let mut bad_rank = original.clone();
    let last_row = 40 + 4 * (1 + 6 * 8);
    bad_rank[last_row + 1..last_row + 9].copy_from_slice(&0.0_f64.to_le_bytes());
    checksum(&mut bad_rank);
    cases.push((bad_rank, io::ErrorKind::InvalidData));
    for (saved, kind) in cases {
        fs::write(&path, &saved).unwrap();
        let mut tiles = PairwiseFileTiles::open(&path, Some(42), 2, false).unwrap();
        let (row, column, _) = tiles.next().unwrap().unwrap();
        assert_eq!((row, column), (0, 0));
        let (row, column, _) = tiles.next().unwrap().unwrap();
        assert_eq!((row, column), (0, 2));
        assert!(!tiles.is_validated());
        assert_eq!(tiles.next().unwrap().unwrap_err().kind(), kind);
        assert!(tiles.is_closed() && !tiles.is_validated());
        assert!(tiles.next().is_none());
        assert!(tiles.next().is_none());
        assert_eq!(tiles.finish().unwrap_err().kind(), io::ErrorKind::InvalidInput);
        let mut one = PairwiseFileTiles::open(&path, Some(42), 10, true).unwrap();
        assert_eq!(one.next().unwrap().unwrap_err().kind(), kind);
        assert!(one.next().is_none());
    }
    let mut empty = bytes(&SimilarityIndex::new(Array2::zeros((0, 6)), SimilarityMeasure::CosineSimilarity));
    *empty.last_mut().unwrap() ^= 1;
    fs::write(&path, empty).unwrap();
    let mut tiles = PairwiseFileTiles::open(&path, None, 2, false).unwrap();
    assert_eq!(tiles.next().unwrap().unwrap_err().kind(), io::ErrorKind::InvalidData);
    assert!(tiles.next().is_none());
    assert!(!tiles.is_validated());
}

#[test]
fn finish_validates_without_remaining_scores_while_close_stays_unvalidated() {
    let directory = TestDir::new();
    let path = directory.path("corpus.fvs");
    let saved = bytes(&SimilarityIndex::new(fixture(5, 31), SimilarityMeasure::KendallTau));
    fs::write(&path, &saved).unwrap();
    let mut before_iteration = PairwiseFileTiles::open(&path, None, 2, true).unwrap();
    before_iteration.finish().unwrap();
    assert!(before_iteration.is_validated() && before_iteration.is_closed());
    assert!(before_iteration.next().is_none());
    let mut early = PairwiseFileTiles::open(&path, None, 2, true).unwrap();
    let retained = early.next().unwrap().unwrap().2;
    early.finish().unwrap();
    early.finish().unwrap();
    assert!(early.is_validated() && early.is_closed());
    assert!(early.next().is_none());
    assert_eq!(retained.dim(), (2, 2));
    early.close();
    assert!(early.is_validated());
    let mut closed = PairwiseFileTiles::open(&path, None, 2, false).unwrap();
    closed.next().unwrap().unwrap();
    closed.close();
    closed.close();
    assert!(closed.is_closed() && !closed.is_validated());
    assert!(closed.next().is_none());
    assert_eq!(closed.finish().unwrap_err().kind(), io::ErrorKind::InvalidInput);
    let mut corrupt = saved;
    *corrupt.last_mut().unwrap() ^= 1;
    fs::write(&path, corrupt).unwrap();
    let mut bad = PairwiseFileTiles::open(&path, None, 2, false).unwrap();
    bad.next().unwrap().unwrap();
    assert_eq!(bad.finish().unwrap_err().kind(), io::ErrorKind::InvalidData);
    assert!(bad.is_closed() && !bad.is_validated());
    assert!(bad.next().is_none());
}

#[test]
fn untrusted_headers_do_not_allocate_tiles_and_zero_payload_finish_skips_rows() {
    let directory = TestDir::new();
    let path = directory.path("large-header.fvs");
    for measure in [SimilarityMeasure::KendallTau, SimilarityMeasure::HoeffdingD] {
        let mut huge = bytes(&SimilarityIndex::new(Array2::zeros((0, 0)), measure));
        huge[16..24].copy_from_slice(&(isize::MAX as u64).to_le_bytes());
        checksum(&mut huge);
        fs::write(&path, huge).unwrap();
        let mut tiles = PairwiseFileTiles::open(&path, Some(42), 2, false).unwrap();
        assert_eq!(tiles.total_rows(), isize::MAX as usize);
        assert_eq!(tiles.size_hint(), (0, None));
        let (row, column, first) = tiles.next().unwrap().unwrap();
        assert_eq!((row, column, first.dim()), (0, 0, (2, 2)));
        assert!(first.iter().all(|value| value.is_nan()));
        tiles.finish().unwrap();
        assert!(tiles.is_validated());
        assert!(tiles.next().is_none());
    }
    let mut missing = bytes(&SimilarityIndex::new(Array2::zeros((0, 1)), SimilarityMeasure::KendallTau));
    missing.truncate(40);
    let rows = (isize::MAX as u64 / 16).min(100_000_000_000);
    missing[16..24].copy_from_slice(&rows.to_le_bytes());
    missing[32..40].copy_from_slice(&(rows * 8).to_le_bytes());
    fs::write(&path, missing).unwrap();
    let mut tiles = PairwiseFileTiles::open(&path, None, 4096, false).unwrap();
    assert_eq!(tiles.size_hint(), (0, None));
    assert_eq!(tiles.next().unwrap().unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
    assert!(tiles.next().is_none());
    let missing_path = directory.path("does-not-exist.fvs");
    let square_too_large = 1usize << ((usize::BITS - 4) / 2);
    for block_rows in [0, square_too_large, usize::MAX] {
        assert_eq!(PairwiseFileTiles::open(&missing_path, None, block_rows, false).err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
    assert_eq!(PairwiseFileTiles::open(&missing_path, None, 1, false).err().unwrap().kind(), io::ErrorKind::NotFound);
}

#[test]
fn all_rescans_use_the_original_handle_after_atomic_path_replacement() {
    let directory = TestDir::new();
    let path = directory.path("corpus.fvs");
    let original = SimilarityIndex::new(fixture(5, 31), SimilarityMeasure::SpearmanRho);
    original.save(&path).unwrap();
    let expected = original.pairwise_similarity(Some(42));
    let mut tiles = PairwiseFileTiles::open(&path, Some(42), 2, false).unwrap();
    let (row, column, first) = tiles.next().unwrap().unwrap();
    assert_tile(&expected, row, column, &first);
    let replacement = SimilarityIndex::new(array![[1.0, 0.0]], SimilarityMeasure::CosineSimilarity);
    replacement.save(&path).unwrap();
    assert_eq!(SimilarityIndex::load(&path).unwrap().len(), 1);
    let mut count = 1;
    for tile in tiles.by_ref() {
        let (row, column, values) = tile.unwrap();
        assert_tile(&expected, row, column, &values);
        count += 1;
    }
    assert_eq!(count, 6);
    assert!(tiles.is_validated());
    assert_eq!(tiles.measure(), SimilarityMeasure::SpearmanRho);
    drop(tiles);
    assert_tile(&expected, 0, 0, &first);
}

#[test]
fn valid_but_changed_snapshot_is_rejected_between_completed_candidate_passes() {
    let directory = TestDir::new();
    let path = directory.path("mutable.fvs");
    let rows = fixture(4, 6);
    let original = bytes(&SimilarityIndex::new(rows.clone(), SimilarityMeasure::KendallTau));
    let changed = bytes(&SimilarityIndex::new(rows + 1.0, SimilarityMeasure::KendallTau));
    assert_eq!(original.len(), changed.len());
    assert_ne!(original, changed);
    fs::write(&path, original).unwrap();
    let mut tiles = PairwiseFileTiles::open(&path, Some(42), 2, false).unwrap();
    tiles.next().unwrap().unwrap();
    let (row, column, _) = tiles.next().unwrap().unwrap();
    assert_eq!((row, column), (0, 2));
    // This replaces bytes in the existing file, unlike atomic index.save().
    fs::write(&path, changed).unwrap();
    let error = tiles.next().unwrap().unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert!(error.to_string().contains("changed"));
    assert!(tiles.is_closed() && !tiles.is_validated());
    assert!(tiles.next().is_none());
}

#[test]
fn finish_checks_query_and_candidate_passes_against_the_same_snapshot() {
    let directory = TestDir::new();
    let path = directory.path("mutable.fvs");
    let rows = fixture(6, 6);
    fs::write(&path, bytes(&SimilarityIndex::new(rows.clone(), SimilarityMeasure::KendallTau))).unwrap();
    let mut tiles = PairwiseFileTiles::open(&path, Some(42), 2, false).unwrap();
    // The initial source cursor buffered the small old snapshot at open. The
    // first candidate pass will read a different, independently valid snapshot.
    fs::write(&path, bytes(&SimilarityIndex::new(rows + 1.0, SimilarityMeasure::KendallTau))).unwrap();
    tiles.next().unwrap().unwrap();
    let error = tiles.finish().unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert!(error.to_string().contains("changed"));
    assert!(tiles.is_closed() && !tiles.is_validated());
    assert!(tiles.next().is_none());
}

#[test]
fn streamed_graph_matches_prepared_graph_across_every_measure_and_block_boundary() {
    let directory = TestDir::new();
    let path = directory.path("graph.fvs");
    for measure in SimilarityMeasure::ALL {
        // Actually cross the subsampling limit for the randomized distance metric.
        let dimensions = if measure == SimilarityMeasure::ApproximateDistanceCorrelation {
            1_031
        } else {
            24
        };
        let mut rows = fixture(7, dimensions);
        let duplicate = rows.row(2).to_owned();
        rows.row_mut(5).assign(&duplicate);
        rows[[3, 4]] = f64::NAN;
        let index = SimilarityIndex::new(rows, measure);
        index.save(&path).unwrap();
        for (block_rows, k, cutoff) in [(1, 2, Some(0.0)), (3, usize::MAX, None), (9, 1, None)] {
            let expected = index.pairwise_top_k(k, Some(37), cutoff).unwrap();
            let mut graph = PairwiseFileTopK::open(&path, k, Some(37), block_rows, cutoff).unwrap();
            let mut next = 0;
            while let Some(batch) = graph.next() {
                let (offset, matches) = batch.unwrap();
                assert_eq!(offset, next);
                next += block_rows.min(index.len() - offset);
                assert_eq!(matches, expected[offset..next], "{measure:?} at row {offset}");
                assert_eq!(graph.is_validated(), next == index.len());
            }
            assert_eq!(next, index.len());
            assert!(graph.is_closed() && graph.is_validated());
            graph.finish().unwrap();
        }
    }
}

#[test]
fn graph_validates_even_for_empty_results_and_rejects_invalid_arguments() {
    let directory = TestDir::new();
    let path = directory.path("graph.fvs");
    for (k, block_rows, min_score) in [(1, 0, None), (0, 3, Some(f64::NAN))] {
        assert_eq!(PairwiseFileTopK::open(&path, k, None, block_rows, min_score)
            .err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
    for (n, dimensions, k) in [(7, 0, 5), (8, 3, 0), (0, 5, 10), (1, 3, 5)] {
        let snapshot = legacy_hoeffding(&fixture(n, dimensions));
        fs::write(&path, &snapshot).unwrap();
        let mut graph = PairwiseFileTopK::open(&path, k, None, 3, None).unwrap();
        assert_eq!(graph.size_hint(), (0, None));
        let empty_row_count = graph.by_ref().map(|batch| {
            let (_, matches) = batch.unwrap();
            assert!(matches.iter().all(Vec::is_empty));
            matches.len()
        }).sum::<usize>();
        assert_eq!(empty_row_count, n);
        assert!(graph.is_validated());
        fs::write(&path, &snapshot[..snapshot.len() - 1]).unwrap();
        let mut graph = PairwiseFileTopK::open(&path, k, None, 3, None).unwrap();
        assert_eq!(graph.find_map(Result::err).unwrap().kind(), io::ErrorKind::UnexpectedEof);
        assert!(graph.is_closed() && !graph.is_validated());
        assert!(graph.next().is_none());
    }
}

#[test]
fn graph_withholds_results_from_a_corrupt_candidate_scan() {
    let directory = TestDir::new();
    let path = directory.path("graph.fvs");
    let mut snapshot = bytes(&SimilarityIndex::new(fixture(6, 8), SimilarityMeasure::KendallTau));
    *snapshot.last_mut().unwrap() ^= 1;
    fs::write(&path, &snapshot).unwrap();
    let mut graph = PairwiseFileTopK::open(&path, 2, None, 2, None).unwrap();
    assert_eq!(graph.next().unwrap().unwrap_err().kind(), io::ErrorKind::InvalidData);
    assert!(graph.is_closed() && !graph.is_validated());
    assert!(graph.next().is_none());
}

#[test]
fn file_graph_query_ranges_partition_global_neighbors_at_unaligned_boundaries() {
    let directory = TestDir::new();
    let path = directory.path("ranged.fvs");
    let index = SimilarityIndex::new(fixture(11, 45), SimilarityMeasure::JensenShannonDependencyMeasure);
    index.save(&path).unwrap();
    let expected = index.pairwise_top_k(3, Some(105), None).unwrap();
    let mut output = Vec::new();
    for range in [0..2, 2..2, 2..9, 9..11] {
        let mut graph = PairwiseFileTopK::open_range(&path, 3, Some(105), 4, None, range.clone()).unwrap();
        assert_eq!((graph.row_start(), graph.row_stop()), (range.start, range.end));
        while let Some(batch) = graph.next() {
            let (offset, matches) = batch.unwrap();
            assert_eq!(offset, output.len());
            assert!(matches.len() <= 4 && !matches.is_empty());
            assert_eq!(matches, expected[offset..offset + matches.len()]);
            output.extend(matches);
            assert_eq!(graph.is_validated(), output.len() == range.end);
        }
        assert!(graph.is_validated());
        assert_eq!(output.len(), range.end);
    }
    assert_eq!(output, expected);
    let mut tail = PairwiseFileTopK::open_range(&path, 3, Some(105), 4, None, 10..).unwrap();
    assert_eq!(tail.next().unwrap().unwrap(), (10, expected[10..].to_vec()));
    assert!(tail.is_validated());
}

#[test]
fn file_graph_ranges_validate_full_input_even_without_scoring() {
    use std::ops::Bound;
    let directory = TestDir::new();
    let path = directory.path("ranged.fvs");
    let saved = bytes(&SimilarityIndex::new(fixture(6, 8), SimilarityMeasure::KendallTau));
    fs::write(&path, &saved).unwrap();
    for (start, end) in [(2, 1), (6, 7)] {
        let error = PairwiseFileTopK::open_range(&path, 0, None, 2, None, start..end)
            .err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    }
    for bounds in [(Bound::Excluded(usize::MAX), Bound::Unbounded),
                   (Bound::Unbounded, Bound::Included(usize::MAX))] {
        let error = PairwiseFileTopK::open_range(&path, 0, None, 2, None, bounds)
            .err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    }
    // Even empty ranges and a one-row k=0 prefix must see trailing corruption
    // before reporting exhaustion or returning the final empty neighbor list.
    fs::write(&path, &saved[..saved.len() - 1]).unwrap();
    for range in [2..2, 0..1, 6..6] {
        let mut graph = PairwiseFileTopK::open_range(&path, 0, None, 2, None, range).unwrap();
        assert_eq!(graph.next().unwrap().unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
        assert!(graph.is_closed() && !graph.is_validated());
        assert!(graph.next().is_none());
    }
}
