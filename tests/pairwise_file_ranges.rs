use fast_vector_similarity::{PairwiseFileTiles, SimilarityIndex, SimilarityMeasure};
use ndarray::Array2;
use std::fs;
use std::io;
use std::ops::{Bound, Range};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

type Tile = (usize, usize, Array2<f64>);

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fvs-pairwise-file-ranges-{}-{}", std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> PathBuf { self.0.join("corpus.fvs") }
}

impl Drop for TestDir {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn fixture(rows: usize, dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions), |(r, c)| {
        if r == 1 { 3.0 } else if r == 2 { 0.0 }
        else { ((c * c + (r + 3) * c + r * 11) % 29) as f64 - 14.0 }
    })
}

fn same_value(actual: f64, expected: f64) {
    assert!(actual.is_nan() && expected.is_nan() || actual.to_bits() == expected.to_bits(),
            "{actual:?} != {expected:?}");
}

fn same_tile(actual: &Tile, expected: &Tile) {
    assert_eq!((actual.0, actual.1, actual.2.dim()), (expected.0, expected.1, expected.2.dim()));
    for ((i, j), &value) in actual.2.indexed_iter() {
        same_value(value, expected.2[(i, j)]);
    }
}

fn check_matrix(tiles: &[Tile], expected: &Array2<f64>) {
    for (row, column, tile) in tiles {
        for ((i, j), &value) in tile.indexed_iter() {
            same_value(value, expected[(*row + i, *column + j)]);
        }
    }
}

fn collect_range(
    path: &Path, seed: u64, block_rows: usize, distances: bool, range: Range<u128>,
) -> Vec<Tile> {
    let mut stream = PairwiseFileTiles::open_range(path, Some(seed), block_rows, distances, range.clone()).unwrap();
    assert_eq!(stream.start_tile(), range.start);
    assert_eq!(stream.stop_tile(), range.end);
    assert_eq!(stream.tile_offset(), range.start);
    assert_eq!(stream.seed(), seed);
    assert_eq!(stream.size_hint(), (0, None));
    assert!(!stream.is_closed() && !stream.is_validated());
    let mut result = Vec::new();
    for offset in range.clone() {
        result.push(stream.next().expect("missing selected tile").unwrap());
        assert_eq!(stream.tile_offset(), offset + 1);
        assert_eq!(stream.is_validated(), offset + 1 == range.end);
        assert_eq!(stream.is_closed(), offset + 1 == range.end);
    }
    assert!(stream.next().is_none());
    assert!(stream.next().is_none());
    assert_eq!(stream.tile_offset(), range.end);
    assert!(stream.is_closed() && stream.is_validated());
    stream.finish().unwrap();
    result
}

#[test]
fn arbitrary_adjacent_partitions_cover_the_same_tiles_and_scores_for_every_metric() {
    let directory = TestDir::new();
    let path = directory.path();
    let rows = fixture(7, 31);
    for measure in SimilarityMeasure::ALL {
        let index = SimilarityIndex::new(rows.clone(), measure);
        index.save(&path).unwrap();
        let saved = fs::read(&path).unwrap();
        for distances in [false, true] {
            let expected = if distances { index.pairwise_distances(Some(41)) }
                else { index.pairwise_similarity(Some(41)) };
            for block_rows in [1, 2, 3, 20] {
                let mut complete = PairwiseFileTiles::open(&path, Some(41), block_rows, distances).unwrap();
                let total = complete.total_tiles();
                let full: Vec<Tile> = complete.by_ref().collect::<io::Result<_>>().unwrap();
                assert_eq!(full.len() as u128, total);
                assert_eq!(complete.tile_offset(), total);
                check_matrix(&full, &expected);
                let mut boundaries = vec![0, 1, total / 3, total / 2, total - 1, total];
                boundaries.sort_unstable();
                boundaries.dedup();
                let mut joined = Vec::new();
                for pair in boundaries.windows(2) {
                    joined.extend(collect_range(&path, 41, block_rows, distances, pair[0]..pair[1]));
                }
                assert_eq!(joined.len(), full.len());
                for (actual, expected) in joined.iter().zip(&full) { same_tile(actual, expected); }
            }
        }
        assert_eq!(fs::read(&path).unwrap(), saved);
    }
}

#[test]
fn midrow_resumption_preserves_sampled_global_seeds_and_an_automatic_seed_can_be_replayed() {
    let directory = TestDir::new();
    let path = directory.path();
    let rows = fixture(5, 1013);
    for measure in [SimilarityMeasure::ApproximateDistanceCorrelation, SimilarityMeasure::JensenShannonDependencyMeasure] {
        let index = SimilarityIndex::new(rows.clone(), measure);
        index.save(&path).unwrap();
        for seed in [0, u64::MAX] {
            let selected = collect_range(&path, seed, 2, false, 1..5);
            assert_eq!((selected.first().unwrap().0, selected.first().unwrap().1), (0, 2));
            assert_eq!((selected.last().unwrap().0, selected.last().unwrap().1), (2, 4));
            check_matrix(&selected, &index.pairwise_similarity(Some(seed)));
        }
        let mut original = PairwiseFileTiles::open(&path, None, 2, false).unwrap();
        let seed = original.seed();
        let total = original.total_tiles();
        let mut joined = vec![original.next().unwrap().unwrap(), original.next().unwrap().unwrap()];
        let resume = original.tile_offset();
        assert_eq!(resume, 2); // Resume within the first block row.
        original.finish().unwrap();
        assert_eq!(original.tile_offset(), resume); // Validation does not claim uncomputed work.
        assert!(original.is_validated() && original.is_closed());
        joined.extend(collect_range(&path, seed, 2, false, resume..total));
        assert_eq!(joined.len() as u128, total);
        check_matrix(&joined, &index.pairwise_similarity(Some(seed)));
    }
}

#[test]
fn empty_ranges_finish_and_close_preserve_actual_progress_and_validate_the_source() {
    let directory = TestDir::new();
    let path = directory.path();
    SimilarityIndex::new(fixture(5, 17), SimilarityMeasure::SpearmanRho).save(&path).unwrap();
    for offset in [0, 2, 6] {
        assert!(collect_range(&path, 7, 2, false, offset..offset).is_empty());
    }
    let mut finished = PairwiseFileTiles::open_range(&path, Some(7), 2, false, 1..5).unwrap();
    finished.finish().unwrap();
    assert_eq!(finished.tile_offset(), 1);
    assert!(finished.is_closed() && finished.is_validated());
    assert!(finished.next().is_none());
    let mut closed = PairwiseFileTiles::open_range(&path, Some(7), 2, false, 1..5).unwrap();
    closed.next().unwrap().unwrap();
    closed.close();
    assert_eq!(closed.tile_offset(), 2);
    assert!(closed.is_closed() && !closed.is_validated());
    assert!(closed.next().is_none());
    assert_eq!(closed.finish().unwrap_err().kind(), io::ErrorKind::InvalidInput);
    SimilarityIndex::new(Array2::zeros((0, 17)), SimilarityMeasure::KendallTau).save(&path).unwrap();
    let mut empty = PairwiseFileTiles::open_range(&path, Some(7), 2, true, ..).unwrap();
    assert_eq!((empty.total_tiles(), empty.start_tile(), empty.stop_tile(), empty.tile_offset()), (0, 0, 0, 0));
    assert_eq!(empty.dimensions(), 17);
    assert!(empty.next().is_none());
    assert!(empty.is_closed() && empty.is_validated());
}

#[test]
fn bound_forms_normalize_exactly_and_invalid_or_overflowing_ranges_are_rejected() {
    let directory = TestDir::new();
    let path = directory.path();
    let index = SimilarityIndex::new(fixture(3, 7), SimilarityMeasure::CosineSimilarity);
    index.save(&path).unwrap();
    let saved = fs::read(&path).unwrap();
    let full = collect_range(&path, 13, 2, false, 0..3);
    let mut inclusive = PairwiseFileTiles::open_range(&path, Some(13), 2, false, ..=2).unwrap();
    assert_eq!((inclusive.start_tile(), inclusive.stop_tile()), (0, 3));
    for expected in &full { same_tile(&inclusive.next().unwrap().unwrap(), expected); }
    let mut tail = PairwiseFileTiles::open_range(&path, Some(13), 2, false, 1..).unwrap();
    assert_eq!((tail.start_tile(), tail.stop_tile()), (1, 3));
    for expected in &full[1..] { same_tile(&tail.next().unwrap().unwrap(), expected); }
    let mut single = PairwiseFileTiles::open_range(
        &path, Some(13), 2, false, (Bound::Excluded(0), Bound::Included(1)),
    ).unwrap();
    assert_eq!((single.start_tile(), single.stop_tile()), (1, 2));
    same_tile(&single.next().unwrap().unwrap(), &full[1]);
    assert!(single.is_validated());
    for range in [2..1, 0..4, 4..4, u128::MAX..u128::MAX] {
        assert_eq!(PairwiseFileTiles::open_range(&path, None, 2, false, range)
                   .err().unwrap().kind(), io::ErrorKind::InvalidInput);
    }
    assert_eq!(PairwiseFileTiles::open_range(&path, None, 2, false, 4..)
               .err().unwrap().kind(), io::ErrorKind::InvalidInput);
    let missing = directory.0.join("missing.fvs");
    assert_eq!(PairwiseFileTiles::open_range(&missing, None, 2, false, ..=u128::MAX)
               .err().unwrap().kind(), io::ErrorKind::InvalidInput);
    assert_eq!(PairwiseFileTiles::open_range(
        &missing, None, 2, false, (Bound::Excluded(u128::MAX), Bound::Unbounded),
    ).err().unwrap().kind(), io::ErrorKind::InvalidInput);
    assert_eq!(PairwiseFileTiles::open_range(&missing, None, 2, false, 2..1)
               .err().unwrap().kind(), io::ErrorKind::InvalidInput);
    assert_eq!(fs::read(&path).unwrap(), saved);
}

fn update_checksum(bytes: &mut [u8]) {
    let end = bytes.len() - 8;
    let hash = bytes[..end].iter().fold(0xcbf29ce484222325u64, |hash, &byte| {
        (hash ^ byte as u64).wrapping_mul(0x100000001b3)
    });
    bytes[end..].copy_from_slice(&hash.to_le_bytes());
}

#[test]
fn corruption_outside_selected_tiles_is_detected_before_the_range_is_published() {
    let directory = TestDir::new();
    let path = directory.path();
    SimilarityIndex::new(fixture(5, 6), SimilarityMeasure::HoeffdingD).save(&path).unwrap();
    let saved = fs::read(&path).unwrap();
    let mut bad_checksum = saved.clone();
    *bad_checksum.last_mut().unwrap() ^= 1;
    let mut bad_rank = saved.clone();
    let final_record = 40 + 4 * (1 + 6 * 8);
    bad_rank[final_record + 1..final_record + 9].copy_from_slice(&0.0_f64.to_le_bytes());
    update_checksum(&mut bad_rank);
    let mut trailing = saved.clone();
    trailing.push(1);
    for corrupt in [bad_checksum, bad_rank, trailing, saved[..saved.len() - 3].to_vec()] {
        fs::write(&path, &corrupt).unwrap();
        // Every selected pair is before the corrupt final record or trailer.
        for range in [0..1, 1..2, 3..4, 2..2] {
            let start = range.start;
            let mut tiles = PairwiseFileTiles::open_range(&path, Some(17), 2, false, range).unwrap();
            let error = tiles.next().expect("must validate even an empty selection").unwrap_err();
            assert!(matches!(error.kind(), io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof));
            assert_eq!(tiles.tile_offset(), start);
            assert!(tiles.is_closed() && !tiles.is_validated());
            assert!(tiles.next().is_none());
            assert_eq!(tiles.finish().unwrap_err().kind(), io::ErrorKind::InvalidInput);
        }
    }
}

#[test]
fn ranged_scans_keep_the_pinned_source_and_detect_inconsistent_passes() {
    let directory = TestDir::new();
    let path = directory.path();
    let rows = fixture(7, 31);
    let original = SimilarityIndex::new(rows.clone(), SimilarityMeasure::KendallTau);
    original.save(&path).unwrap();
    let expected = original.pairwise_similarity(Some(19));
    let mut pinned = PairwiseFileTiles::open_range(&path, Some(19), 2, false, 2..6).unwrap();
    SimilarityIndex::new(Array2::zeros((1, 2)), SimilarityMeasure::CosineSimilarity).save(&path).unwrap();
    let selected: Vec<Tile> = pinned.by_ref().collect::<io::Result<_>>().unwrap();
    assert_eq!(selected.len(), 4);
    check_matrix(&selected, &expected);
    assert!(pinned.is_validated());

    original.save(&path).unwrap();
    let mut changed = PairwiseFileTiles::open_range(&path, Some(19), 2, false, 1..2).unwrap();
    let replacement = SimilarityIndex::new(rows + 1.0, SimilarityMeasure::KendallTau);
    let mut bytes = Vec::new();
    replacement.write_to(&mut bytes).unwrap();
    fs::write(&path, bytes).unwrap(); // Preserve file identity but replace its contents.
    let error = changed.next().unwrap().unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert!(error.to_string().contains("changed"));
    assert_eq!(changed.tile_offset(), 1);
    assert!(changed.is_closed() && !changed.is_validated());
    assert!(changed.next().is_none());
}

#[test]
fn huge_zero_width_sources_support_exact_ordinals_beyond_usize_without_prefix_loops() {
    let directory = TestDir::new();
    let path = directory.path();
    let rows = isize::MAX as usize;
    let blocks = rows / 2 + rows % 2;
    let total = blocks as u128 * (blocks as u128 + 1) / 2;
    assert!(total > usize::MAX as u128);
    for measure in [SimilarityMeasure::KendallTau, SimilarityMeasure::HoeffdingD] {
        let mut bytes = Vec::new();
        SimilarityIndex::new(Array2::zeros((0, 0)), measure).write_to(&mut bytes).unwrap();
        bytes[16..24].copy_from_slice(&(rows as u64).to_le_bytes());
        update_checksum(&mut bytes);
        fs::write(&path, bytes).unwrap();
        for distances in [false, true] {
            let mut final_tile = PairwiseFileTiles::open_range(&path, Some(3), 2, distances, total - 1..total).unwrap();
            assert_eq!(final_tile.total_tiles(), total);
            assert_eq!(final_tile.size_hint(), (0, None));
            let (row, column, tile) = final_tile.next().unwrap().unwrap();
            assert_eq!((row, column, tile.dim()), (rows - 1, rows - 1, (1, 1)));
            if distances { assert_eq!(tile[(0, 0)].to_bits(), 0.0_f64.to_bits()); }
            else { assert!(tile[(0, 0)].is_nan()); }
            assert_eq!(final_tile.tile_offset(), total);
            assert!(final_tile.is_closed() && final_tile.is_validated());
            assert!(final_tile.next().is_none());
        }
        let row_block = blocks / 2;
        let prefix = row_block as u128 * (2 * blocks as u128 - row_block as u128 + 1) / 2;
        let mut interior = PairwiseFileTiles::open_range(&path, Some(3), 2, false, prefix + 1..prefix + 2).unwrap();
        let (row, column, tile) = interior.next().unwrap().unwrap();
        assert_eq!((row, column, tile.dim()), (row_block * 2, (row_block + 1) * 2, (2, 2)));
        assert!(tile.iter().all(|value| value.is_nan()));
        assert!(interior.is_closed() && interior.is_validated());
        let mut empty = PairwiseFileTiles::open_range(&path, Some(3), 2, false, total..).unwrap();
        assert_eq!(empty.size_hint(), (0, None));
        assert!(empty.next().is_none());
        assert_eq!(empty.tile_offset(), total);
        assert!(empty.is_closed() && empty.is_validated());
    }
}
