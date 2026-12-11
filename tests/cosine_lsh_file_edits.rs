//! Saved angular edits match immutable in-memory edits without loading the corpus.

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
            std::env::temp_dir().join(format!("fvs-edit-lsh-{:016x}", rand::random::<u64>()));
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

fn compare_replacement(
    index: &CosineLshIndex,
    ids: &[usize],
    incoming: &SimilarityIndex,
    blocks: &[usize],
) {
    let directory = Directory::new();
    let original = directory.0.join("original.fvslsh");
    let source = directory.0.join("replacement.fvs");
    let destination = directory.0.join("edited.fvslsh");
    index.save(&original).unwrap();
    incoming.save(&source).unwrap();
    let disk = CosineLshFileIndex::open(&original).unwrap();
    let expected = index.with_replaced_index(ids, incoming).unwrap();
    let saved = bytes(&expected);
    for &block in blocks {
        disk.replace_from_file(ids, &source, &destination, block)
            .unwrap();
        assert_eq!(fs::read(&destination).unwrap(), saved, "block_rows={block}");
        let edited = CosineLshFileIndex::open(&destination).unwrap();
        assert_eq!(edited.len(), index.len());
        assert_eq!(edited.seed(), index.seed());
        assert_eq!(edited.dimensions(), index.dimensions());
        assert_eq!(
            fs::read_dir(&directory.0).unwrap().count(),
            3,
            "temporary files leaked"
        );
    }
}

fn compare_removal(index: &CosineLshIndex, ids: &[usize]) {
    let directory = Directory::new();
    let original = directory.0.join("original.fvslsh");
    let destination = directory.0.join("removed.fvslsh");
    index.save(&original).unwrap();
    let disk = CosineLshFileIndex::open(&original).unwrap();
    disk.remove_rows(ids, &destination).unwrap();
    let expected = index.without_rows(ids).unwrap();
    assert_eq!(fs::read(&destination).unwrap(), bytes(&expected));
    assert_eq!(
        CosineLshFileIndex::open(&destination).unwrap().len(),
        index.len()
    );
    let removed = CosineLshFileIndex::open(&destination).unwrap();
    removed.remove_rows(ids, &destination).unwrap();
    assert_eq!(
        fs::read(&destination).unwrap(),
        bytes(&expected),
        "removal is idempotent"
    );
    assert_eq!(
        fs::read_dir(&directory.0).unwrap().count(),
        2,
        "temporary files leaked"
    );
}

#[test]
fn arbitrary_ids_and_multilevel_external_merges_match_every_saved_bit() {
    let original = angular(fixture(401, 5), 64);
    let incoming = prepared(fixture(333, 5).slice_move(s![..;-1, ..]));
    let ids = (0..incoming.len())
        .map(|row| (row * 73 + 27) % 401)
        .collect::<Vec<_>>();
    // Full-width signatures, mapped original IDs, partial runs and multiple
    // external merge passes all participate in byte-for-byte equality.
    compare_replacement(&original, &ids, &incoming, &[1, 4, 33, usize::MAX]);
}

#[test]
fn replacements_reuse_actual_planes_after_deletion_or_initialize_them_once() {
    let original = changed_seed(&angular(fixture(37, 7), 4));
    let deleted = original
        .without_rows(&(0..original.len()).collect::<Vec<_>>())
        .unwrap();
    let never_populated = angular(Array2::zeros((37, 7)), 4);
    let ids = [36, 4, 0, 17, 9, 23];
    assert_eq!(
        u32::from_le_bytes(bytes(&deleted)[8..12].try_into().unwrap()),
        2
    );
    for index in [&original, &deleted, &never_populated] {
        compare_replacement(index, &ids, &prepared(fixture(ids.len(), 7)), &[1, 4]);
        compare_replacement(index, &ids, &prepared(Array2::zeros((ids.len(), 7))), &[3]);
        compare_replacement(index, &[], &prepared(Array2::zeros((0, 7))), &[1]);
    }
}

#[test]
fn removal_preserves_ids_tombstones_planes_and_duplicate_semantics() {
    let original = changed_seed(&angular(fixture(41, 7), 4));
    let all = (0..original.len()).rev().collect::<Vec<_>>();
    for ids in [vec![], vec![40, 3, 22, 1, 3, 40], all] {
        compare_removal(&original, &ids);
    }
    compare_removal(&angular(Array2::zeros((0, 7)), 3), &[]);
    compare_removal(&angular(Array2::zeros((13, 7)), 3), &[1, 12, 1]);
    compare_removal(&angular(Array2::zeros((13, 0)), 64), &[1, 12, 1]);
    compare_replacement(
        &angular(Array2::zeros((13, 0)), 64),
        &[12, 0, 5],
        &prepared(Array2::zeros((3, 0))),
        &[1, 19],
    );
    compare_replacement(
        &angular(Array2::zeros((0, 0)), 64),
        &[],
        &prepared(Array2::zeros((0, 0))),
        &[1],
    );
}

#[test]
fn removing_then_refilling_all_rows_preserves_saved_projection_bits() {
    let directory = Directory::new();
    let path = directory.0.join("corpus.fvslsh");
    let source = directory.0.join("replacements.fvs");
    let original = changed_seed(&angular(fixture(31, 5), 6));
    let ids = (0..31).rev().collect::<Vec<_>>();
    original.save(&path).unwrap();
    let disk = CosineLshFileIndex::open(&path).unwrap();
    disk.remove_rows(&ids, &path).unwrap();
    let deleted = original.without_rows(&ids).unwrap();
    assert_eq!(fs::read(&path).unwrap(), bytes(&deleted));
    assert_eq!(
        u32::from_le_bytes(bytes(&deleted)[8..12].try_into().unwrap()),
        2
    );
    let replacement = prepared(fixture(31, 5).slice_move(s![..;-1, ..]));
    replacement.save(&source).unwrap();
    CosineLshFileIndex::open(&path)
        .unwrap()
        .replace_from_file(&ids, &source, &path, 3)
        .unwrap();
    let expected = deleted.with_replaced_index(&ids, &replacement).unwrap();
    assert_eq!(fs::read(&path).unwrap(), bytes(&expected));
    assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 2);
}

#[test]
fn same_path_publication_preserves_reader_generations_and_filtered_row_ids() {
    let directory = Directory::new();
    let path = directory.0.join("corpus.fvslsh");
    let source = directory.0.join("replacement.fvs");
    let original = angular(
        array![[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]],
        3,
    );
    let incoming = prepared(array![[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]]);
    let ids = [4, 1, 3];
    original.save(&path).unwrap();
    incoming.save(&source).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o640)).unwrap();
    }
    let disk = CosineLshFileIndex::open(&path).unwrap();
    let expected = original.with_replaced_index(&ids, &incoming).unwrap();
    disk.replace_from_file(&ids, &source, &path, 1).unwrap();
    assert_eq!(fs::read(&path).unwrap(), bytes(&expected));
    assert_eq!(
        disk.top_k(&array![1.0, 0.0], 20, 8, None, None).unwrap(),
        original
            .top_k(&array![1.0, 0.0], 20, 8, None, None)
            .unwrap()
    );
    let edited = CosineLshFileIndex::open(&path).unwrap();
    let selection = CandidateSelection::new(5, [1, 3, 4]).unwrap();
    let options = SearchOptions {
        selection: Some(&selection),
        ..SearchOptions::default()
    };
    assert_eq!(
        edited
            .top_k_filtered(&array![1.0, 0.0], 20, 8, options)
            .unwrap()
            .iter()
            .map(|hit| hit.index)
            .collect::<Vec<_>>(),
        [1, 4]
    );
    edited.remove_rows(&[0, 4, 0], &path).unwrap();
    let removed = expected.without_rows(&[0, 4]).unwrap();
    assert_eq!(fs::read(&path).unwrap(), bytes(&removed));
    assert_eq!(
        edited.top_k(&array![1.0, 0.0], 20, 8, None, None).unwrap(),
        expected
            .top_k(&array![1.0, 0.0], 20, 8, None, None)
            .unwrap()
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o640
        );
    }
    // Replacing the incoming pathname is also safe: the complete prepared
    // input was validated and staged before the destination is published.
    disk.replace_from_file(&ids, &source, &source, 2).unwrap();
    assert_eq!(fs::read(&source).unwrap(), bytes(&expected));
    assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 2);
}

#[test]
fn replacement_and_deletion_arguments_are_validated_before_publication() {
    let directory = Directory::new();
    let path = directory.0.join("corpus.fvslsh");
    let source = directory.0.join("replacement.fvs");
    let destination = directory.0.join("destination");
    let original = angular(fixture(17, 5), 5);
    original.save(&path).unwrap();
    fs::write(&destination, b"previous generation").unwrap();
    let disk = CosineLshFileIndex::open(&path).unwrap();
    prepared(fixture(3, 5)).save(&source).unwrap();
    for (ids, block) in [
        (vec![1, 2, 3], 0),
        (vec![1, 2], 3),
        (vec![1, 1, 2], 3),
        (vec![1, 17, 2], 3),
        (vec![usize::MAX, 1, 2], 3),
    ] {
        assert_eq!(
            disk.replace_from_file(&ids, &source, &destination, block)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(fs::read(&destination).unwrap(), b"previous generation");
        assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 3);
    }
    for ids in [[1, 17], [usize::MAX, 1]] {
        assert_eq!(
            disk.remove_rows(&ids, &destination).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(fs::read(&destination).unwrap(), b"previous generation");
    }
    for wrong in [
        prepared(Array2::zeros((0, 7))),
        SimilarityIndex::new(Array2::zeros((0, 5)), SimilarityMeasure::PearsonCorrelation),
    ] {
        wrong.save(&source).unwrap();
        assert_eq!(
            disk.replace_from_file(&[], &source, &destination, 3)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(fs::read(&destination).unwrap(), b"previous generation");
        assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 3);
    }
    assert_eq!(
        disk.replace_from_file(&[], directory.0.join("missing"), &destination, 3)
            .unwrap_err()
            .kind(),
        io::ErrorKind::NotFound
    );
}

#[test]
fn late_incoming_corruption_preserves_destinations_and_cleans_temporary_files() {
    let directory = Directory::new();
    let path = directory.0.join("corpus.fvslsh");
    let source = directory.0.join("replacement.fvs");
    let destination = directory.0.join("destination");
    let original = angular(fixture(401, 5), 5);
    original.save(&path).unwrap();
    fs::write(&destination, b"previous generation").unwrap();
    let disk = CosineLshFileIndex::open(&path).unwrap();
    prepared(fixture(333, 5)).save(&source).unwrap();
    let ids = (0..333).rev().collect::<Vec<_>>();
    let good = fs::read(&source).unwrap();
    for change in 0..3 {
        let mut bad = good.clone();
        match change {
            0 => *bad.last_mut().unwrap() ^= 1,
            1 => bad.push(1),
            _ => {
                bad.pop();
            }
        }
        fs::write(&source, &bad).unwrap();
        assert!(disk
            .replace_from_file(&ids, &source, &destination, 3)
            .is_err());
        assert_eq!(fs::read(&destination).unwrap(), b"previous generation");
        assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 3);
        assert!(disk.replace_from_file(&ids, &source, &path, 3).is_err());
        assert_eq!(fs::read(&path).unwrap(), bytes(&original));
        assert!(disk.replace_from_file(&ids, &source, &source, 3).is_err());
        assert_eq!(fs::read(&source).unwrap(), bad);
    }
}

#[test]
fn original_checksum_covers_discarded_rows_and_no_op_edits() {
    let directory = Directory::new();
    let path = directory.0.join("corpus.fvslsh");
    let source = directory.0.join("replacement.fvs");
    let empty = directory.0.join("empty.fvs");
    let destination = directory.0.join("destination");
    let original = angular(fixture(23, 5), 5);
    original.save(&path).unwrap();
    prepared(fixture(1, 5)).save(&source).unwrap();
    prepared(Array2::zeros((0, 5))).save(&empty).unwrap();
    fs::write(&destination, b"previous generation").unwrap();
    let disk = CosineLshFileIndex::open(&path).unwrap();
    let metadata = fs::metadata(&path).unwrap();
    let good = fs::read(&path).unwrap();
    let offset = 88 + 3 * 48 + 8 + 7; // Sign bit of an otherwise valid coordinate.
    let mut changed = File::options().write(true).open(&path).unwrap();
    changed.seek(SeekFrom::Start(offset as u64)).unwrap();
    changed.write_all(&[good[offset] ^ 0x80]).unwrap();
    changed.sync_all().unwrap();
    changed
        .set_times(FileTimes::new().set_modified(metadata.modified().unwrap()))
        .unwrap();
    // Header/checksum tokens, length and mtime match. The corrupt row is about
    // to be discarded, but its bytes must still reach the full-file decoder.
    for result in [
        disk.replace_from_file(&[3], &source, &destination, 1),
        disk.replace_from_file(&[], &empty, &destination, 1),
        disk.remove_rows(&[3], &destination),
        disk.remove_rows(&[], &destination),
    ] {
        let error = result.unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("checksum"), "{error}");
        assert_eq!(fs::read(&destination).unwrap(), b"previous generation");
        assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 4);
    }
}

#[test]
fn publication_errors_cleanup_without_modifying_the_source() {
    let directory = Directory::new();
    let path = directory.0.join("corpus.fvslsh");
    let source = directory.0.join("replacement.fvs");
    let destination = directory.0.join("is-directory");
    fs::create_dir(&destination).unwrap();
    let original = angular(fixture(17, 5), 5);
    original.save(&path).unwrap();
    prepared(fixture(3, 5)).save(&source).unwrap();
    let disk = CosineLshFileIndex::open(&path).unwrap();
    assert!(disk
        .replace_from_file(&[3, 7, 9], &source, &destination, 1)
        .is_err());
    assert!(disk.remove_rows(&[3, 7, 9], &destination).is_err());
    assert_eq!(fs::read(&path).unwrap(), bytes(&original));
    assert!(destination.is_dir());
    assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 3);
}
