//! Disk-backed growth preserves the complete in-memory append representation.

use fast_vector_similarity::{
    CandidateSelection, CosineLshFileIndex, CosineLshIndex, SearchOptions, SimilarityIndex,
    SimilarityMeasure,
};
use ndarray::{array, s, Array2, ShapeBuilder};
use std::fs::{self, File, FileTimes};
use std::io::{self, Cursor, Seek, SeekFrom, Write};
use std::path::PathBuf;

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("fvs-append-lsh-{:016x}", rand::random::<u64>()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn prepared(rows: Array2<f64>) -> SimilarityIndex {
    SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity)
}

fn angular(rows: Array2<f64>, bits: usize) -> CosineLshIndex {
    CosineLshIndex::from_index(&prepared(rows), 3, bits, 728).unwrap()
}

fn bytes(index: &CosineLshIndex) -> Vec<u8> {
    let mut bytes = Vec::new();
    index.write_to(&mut bytes).unwrap();
    bytes
}

fn fixture(rows: usize, dimensions: usize) -> Array2<f64> {
    let mut values = Array2::from_shape_fn((rows, dimensions).f(), |(r, c)| {
        ((r * c + c * c * 3 + r * 7) % 53) as f64 - 26.0
    });
    for row in (0..rows).step_by(11) {
        values.row_mut(row).fill(0.0);
    }
    if rows > 2 && dimensions > 0 {
        values[(1, 0)] = f64::NAN;
        values[(2, 0)] = f64::MAX;
    }
    values
}

fn changed_seed(index: &CosineLshIndex) -> CosineLshIndex {
    let mut saved = bytes(index);
    saved[32..40].copy_from_slice(&u64::MAX.to_le_bytes());
    let end = saved.len() - 8;
    let hash = saved[..end]
        .iter()
        .fold(0xcbf2_9ce4_8422_2325u64, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        });
    saved[end..].copy_from_slice(&hash.to_le_bytes());
    CosineLshIndex::read_from(Cursor::new(saved)).unwrap()
}

fn compare(index: &CosineLshIndex, incoming: &SimilarityIndex, blocks: &[usize]) {
    let directory = Directory::new();
    let original = directory.0.join("original.fvslsh");
    let source = directory.0.join("incoming.fvs");
    let destination = directory.0.join("appended.fvslsh");
    index.save(&original).unwrap();
    incoming.save(&source).unwrap();
    let disk = CosineLshFileIndex::open(&original).unwrap();
    let expected = index.with_appended_index(incoming).unwrap();
    let saved = bytes(&expected);
    for &block in blocks {
        disk.append_from_file(&source, &destination, block).unwrap();
        assert_eq!(fs::read(&destination).unwrap(), saved, "block_rows={block}");
        let appended = CosineLshFileIndex::open(&destination).unwrap();
        assert_eq!(appended.len(), index.len() + incoming.len());
        assert_eq!(appended.seed(), index.seed());
        assert_eq!(appended.dimensions(), index.dimensions());
        assert_eq!(
            fs::read_dir(&directory.0).unwrap().count(),
            3,
            "temporary files leaked"
        );
    }
}

#[test]
fn external_merges_match_every_prepared_and_posting_bit() {
    let original = angular(fixture(47, 5), 64);
    let incoming = prepared(fixture(333, 5).slice_move(s![..;-1, ..]));
    // Exercise full-width signatures, partial runs and several merge levels.
    compare(&original, &incoming, &[1, 4, 33, usize::MAX]);
}

#[test]
fn reuse_actual_planes_for_populated_deleted_and_refilled_generations() {
    let original = changed_seed(&angular(fixture(37, 7), 4));
    let deleted = original
        .without_rows(&(0..original.len()).collect::<Vec<_>>())
        .unwrap();
    assert_eq!(
        u32::from_le_bytes(bytes(&deleted)[8..12].try_into().unwrap()),
        2
    );
    let incoming = prepared(fixture(31, 7));
    for old in [&original, &deleted] {
        compare(old, &incoming, &[1, 9]);
        compare(old, &prepared(Array2::zeros((11, 7))), &[3]);
        compare(old, &prepared(Array2::zeros((0, 7))), &[1]);
    }
}

#[test]
fn never_populated_empty_and_zero_width_indexes_grow_consistently() {
    for rows in [0, 13] {
        let original = angular(Array2::zeros((rows, 7)), 3);
        compare(&original, &prepared(fixture(23, 7)), &[1, 7]);
        compare(&original, &prepared(Array2::zeros((9, 7))), &[2]);
    }
    for (old, added) in [(0, 0), (0, 7), (11, 13)] {
        compare(
            &angular(Array2::zeros((old, 0)), 64),
            &prepared(Array2::zeros((added, 0))),
            &[1, 19],
        );
    }
}

#[test]
fn same_path_publication_preserves_pinned_readers_and_original_row_ids() {
    let directory = Directory::new();
    let path = directory.0.join("corpus.fvslsh");
    let source = directory.0.join("incoming.fvs");
    let original = angular(array![[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]], 3);
    let incoming = prepared(array![[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]);
    original.save(&path).unwrap();
    incoming.save(&source).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o640)).unwrap();
    }
    let disk = CosineLshFileIndex::open(&path).unwrap();
    let expected = original.with_appended_index(&incoming).unwrap();
    disk.append_from_file(&source, &path, 1).unwrap();
    assert_eq!(fs::read(&path).unwrap(), bytes(&expected));
    assert_eq!(disk.len(), original.len());
    assert_eq!(
        disk.top_k(&array![1.0, 0.0], 20, 8, None, None).unwrap(),
        original
            .top_k(&array![1.0, 0.0], 20, 8, None, None)
            .unwrap()
    );
    let appended = CosineLshFileIndex::open(&path).unwrap();
    let selection = CandidateSelection::new(7, [3, 4, 5, 6]).unwrap();
    let options = SearchOptions {
        selection: Some(&selection),
        ..SearchOptions::default()
    };
    let matches = appended
        .top_k_filtered(&array![1.0, 0.0], 20, 8, options)
        .unwrap();
    assert_eq!(
        matches.iter().map(|hit| hit.index).collect::<Vec<_>>(),
        [3, 6, 4]
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o640
        );
    }
    // Destination may also replace the incoming source: its validated bytes
    // were staged through the same opened descriptor before publication.
    disk.append_from_file(&source, &source, 3).unwrap();
    assert_eq!(fs::read(&source).unwrap(), bytes(&expected));
    assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 2);
}

#[test]
fn repeated_saved_appends_match_one_combined_append() {
    let directory = Directory::new();
    let path = directory.0.join("corpus.fvslsh");
    let source = directory.0.join("incoming.fvs");
    let original = changed_seed(&angular(fixture(13, 5), 5));
    original.save(&path).unwrap();
    let incoming = fixture(79, 5);
    for (start, stop, block) in [(0, 7, 1), (7, 41, 3), (41, 79, 8)] {
        prepared(incoming.slice(s![start..stop, ..]).to_owned())
            .save(&source)
            .unwrap();
        let disk = CosineLshFileIndex::open(&path).unwrap();
        disk.append_from_file(&source, &path, block).unwrap();
    }
    let expected = original.with_appended(incoming).unwrap();
    assert_eq!(fs::read(&path).unwrap(), bytes(&expected));
    assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 2);
}

#[test]
fn invalid_schema_and_late_corruption_preserve_destination_and_cleanup() {
    let directory = Directory::new();
    let path = directory.0.join("corpus.fvslsh");
    let source = directory.0.join("incoming.fvs");
    let destination = directory.0.join("destination");
    let original = angular(fixture(17, 5), 5);
    original.save(&path).unwrap();
    fs::write(&destination, b"previous generation").unwrap();
    let disk = CosineLshFileIndex::open(&path).unwrap();
    prepared(fixture(333, 5)).save(&source).unwrap();
    assert_eq!(
        disk.append_from_file(&source, &destination, 0)
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidInput
    );
    assert_eq!(
        disk.append_from_file(directory.0.join("missing"), &destination, 3)
            .unwrap_err()
            .kind(),
        io::ErrorKind::NotFound
    );
    let good = fs::read(&source).unwrap();
    for change in 0..3 {
        let mut bad = good.clone();
        match change {
            0 => {
                *bad.last_mut().unwrap() ^= 1;
            }
            1 => {
                bad.push(1);
            }
            _ => {
                bad.pop();
            }
        }
        fs::write(&source, bad).unwrap();
        assert!(disk.append_from_file(&source, &destination, 3).is_err());
        assert_eq!(fs::read(&destination).unwrap(), b"previous generation");
        assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 3);
        // A failed append cannot truncate the generation used as its own destination.
        assert!(disk.append_from_file(&source, &path, 3).is_err());
        assert_eq!(fs::read(&path).unwrap(), bytes(&original));
    }
    for incoming in [
        SimilarityIndex::new(Array2::zeros((0, 5)), SimilarityMeasure::PearsonCorrelation),
        prepared(Array2::zeros((0, 7))),
    ] {
        incoming.save(&source).unwrap();
        assert_eq!(
            disk.append_from_file(&source, &destination, 3)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(fs::read(&destination).unwrap(), b"previous generation");
        assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 3);
    }
}

#[test]
fn original_checksum_is_rechecked_even_when_metadata_and_tokens_are_unchanged() {
    let directory = Directory::new();
    let path = directory.0.join("corpus.fvslsh");
    let source = directory.0.join("incoming.fvs");
    let destination = directory.0.join("destination");
    let original = angular(array![[1.0, 1.0], [-1.0, 1.0]], 3);
    original.save(&path).unwrap();
    prepared(array![[0.0, 1.0]]).save(&source).unwrap();
    fs::write(&destination, b"previous generation").unwrap();
    let disk = CosineLshFileIndex::open(&path).unwrap();
    let modified = fs::metadata(&path).unwrap().modified().unwrap();
    let mut file = File::options().write(true).open(&path).unwrap();
    file.seek(SeekFrom::Start(96)).unwrap(); // First prepared coordinate, after both headers and its norm.
    file.write_all(&(-1.0f64).to_le_bytes()).unwrap();
    file.set_times(FileTimes::new().set_modified(modified))
        .unwrap();
    drop(file);
    assert!(disk.append_from_file(&source, &destination, 1).is_err());
    assert_eq!(fs::read(&destination).unwrap(), b"previous generation");
    assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 3);
}
