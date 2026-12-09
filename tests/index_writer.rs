use fast_vector_similarity::{
    CosineIndex, SimilarityIndex, SimilarityIndexWriter, SimilarityMeasure, StreamingTopK,
    StreamingTopKMany,
};
use ndarray::{array, s, Array1, Array2};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fvs-index-writer-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn temporary_files(&self) -> Vec<PathBuf> {
        fs::read_dir(&self.0)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| {
                path.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with(".fvs-index-")
            })
            .collect()
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bytes(index: &SimilarityIndex) -> Vec<u8> {
    let mut result = Vec::new();
    index.write_to(&mut result).unwrap();
    result
}

fn corpus(rows: usize, dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions), |(row, column)| {
        ((column * column + column * (row + 3) + row * 11) % 31) as f64 - 15.0
    })
}

fn build_in_blocks(path: &Path, rows: &Array2<f64>, measure: SimilarityMeasure) {
    let previous = fs::read(path).ok();
    let mut writer = SimilarityIndexWriter::create(path, rows.ncols(), measure).unwrap();
    assert_eq!(writer.dimensions(), rows.ncols());
    assert_eq!(writer.measure(), measure);
    assert!(!writer.is_closed());
    assert!(!writer.is_finished());
    let mut begin = 0;
    for (part, end) in [0, 2, 2, 5, rows.nrows()].into_iter().enumerate() {
        let block = rows.slice(s![begin..end, ..]).to_owned();
        if part % 2 == 0 {
            writer.add_block(block).unwrap();
        } else {
            let index = SimilarityIndex::new(block, measure);
            let restored = SimilarityIndex::read_from(bytes(&index).as_slice()).unwrap();
            writer.add_index(&restored).unwrap();
        }
        begin = end;
        assert_eq!(writer.rows_written(), end);
        assert_eq!(fs::read(path).ok(), previous, "published before finish");
    }
    writer.finish().unwrap();
    assert!(writer.is_closed());
    assert!(writer.is_finished());
    assert_eq!(writer.rows_written(), rows.nrows());
}

#[test]
fn mixed_raw_and_prepared_blocks_match_monolithic_bytes_for_every_metric_and_layout() {
    let directory = TestDir::new();
    let path = directory.path("corpus.fvs");
    let mut candidates = corpus(9, 31);
    candidates.row_mut(4).fill(0.0);
    candidates.row_mut(7).fill(3.0);
    let duplicate = candidates.row(0).to_owned();
    candidates.row_mut(8).assign(&duplicate);
    let queries = corpus(3, 31);
    let mut padded = Array2::from_elem((18, 62), f64::NAN);
    padded.slice_mut(s![..;2, ..;2]).assign(&candidates);
    let layouts = [
        candidates.clone(),
        candidates.t().to_owned().reversed_axes(),
        candidates.clone().slice_move(s![..;-1, ..;-1]),
        padded.slice_move(s![..;2, ..;2]),
    ];
    for workers in [1, 3] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        pool.install(|| {
            for measure in SimilarityMeasure::ALL {
                for candidates in &layouts {
                    let whole = SimilarityIndex::new(candidates.clone(), measure);
                    build_in_blocks(&path, candidates, measure);
                    assert_eq!(fs::read(&path).unwrap(), bytes(&whole));
                    let loaded = SimilarityIndex::load(&path).unwrap();
                    assert_eq!(bytes(&loaded), bytes(&whole));
                    assert_eq!(
                        loaded.top_k_many(&queries, 4, Some(42)),
                        whole.top_k_many(&queries, 4, Some(42))
                    );
                    let mut stream = StreamingTopKMany::new(queries.clone(), 4, measure, Some(42));
                    stream.add_file(&path, 2).unwrap();
                    assert_eq!(stream.matches(), whole.top_k_many(&queries, 4, Some(42)));
                    assert_eq!(stream.rows_seen(), candidates.nrows());
                    assert!(directory.temporary_files().is_empty());
                }
            }
        });
    }
}

#[test]
fn extreme_invalid_and_empty_rows_preserve_exact_snapshot_representations() {
    let directory = TestDir::new();
    let path = directory.path("special.fvs");
    let extremes = array![
        [
            f64::MAX,
            f64::MAX / 2.0,
            -f64::MAX,
            1.0,
            -0.0,
            f64::MIN_POSITIVE
        ],
        [
            f64::from_bits(1),
            f64::from_bits(2),
            0.0,
            -f64::from_bits(1),
            0.0,
            0.0
        ],
        [0.0, -0.0, 0.0, 0.0, 0.0, 0.0],
        [3.0, 3.0, 3.0, 3.0, 3.0, 3.0],
        [
            f64::from_bits(0x7ff8_0000_0000_0123),
            2.0,
            3.0,
            4.0,
            5.0,
            6.0
        ],
        [1.0, 2.0, f64::INFINITY, 4.0, 5.0, 6.0],
    ];
    for measure in SimilarityMeasure::ALL {
        for rows in [
            extremes.clone(),
            Array2::zeros((0, 0)),
            Array2::zeros((0, 768)),
            Array2::zeros((5, 0)),
            Array2::zeros((5, 1)),
        ] {
            let expected = SimilarityIndex::new(rows.clone(), measure);
            let mut writer = SimilarityIndexWriter::create(&path, rows.ncols(), measure).unwrap();
            let split = rows.nrows() / 2;
            writer
                .add_block(rows.slice(s![..split, ..]).to_owned())
                .unwrap();
            writer
                .add_index(&SimilarityIndex::new(
                    rows.slice(s![split.., ..]).to_owned(),
                    measure,
                ))
                .unwrap();
            writer.finish().unwrap();
            assert_eq!(fs::read(&path).unwrap(), bytes(&expected));
            let restored = SimilarityIndex::load(&path).unwrap();
            assert_eq!((restored.len(), restored.dimensions()), rows.dim());
            assert_eq!(bytes(&restored), bytes(&expected));
        }
    }
}

#[test]
fn schema_rejections_do_not_change_pending_bytes_or_prevent_later_valid_blocks() {
    let directory = TestDir::new();
    let path = directory.path("recoverable.fvs");
    let first = array![[1.0, 4.0], [2.0, 3.0]];
    let second = array![[3.0, 2.0], [4.0, 1.0]];
    let measure = SimilarityMeasure::SpearmanRho;
    let mut writer = SimilarityIndexWriter::create(&path, 2, measure).unwrap();
    writer.add_block(first.clone()).unwrap();
    let temporary = directory.temporary_files().pop().unwrap();
    let previous = fs::read(&temporary).unwrap();
    for rejected in [
        writer.add_block(Array2::zeros((0, 3))),
        writer.add_index(&SimilarityIndex::new(
            Array2::zeros((0, 2)),
            SimilarityMeasure::CosineSimilarity,
        )),
        writer.add_index(&SimilarityIndex::new(Array2::zeros((1, 3)), measure)),
    ] {
        assert_eq!(rejected.unwrap_err().kind(), io::ErrorKind::InvalidInput);
        assert!(!writer.is_closed());
        assert_eq!(writer.rows_written(), 2);
        assert_eq!(fs::read(&temporary).unwrap(), previous);
        assert!(!path.exists());
    }
    writer.add_block(second).unwrap();
    writer.finish().unwrap();
    let expected = SimilarityIndex::new(
        array![[1.0, 4.0], [2.0, 3.0], [3.0, 2.0], [4.0, 1.0]],
        measure,
    );
    assert_eq!(fs::read(&path).unwrap(), bytes(&expected));
    assert!(directory.temporary_files().is_empty());
}

#[test]
fn abort_drop_and_finish_have_atomic_idempotent_lifecycles() {
    let directory = TestDir::new();
    let path = directory.path("existing.fvs");
    let old = SimilarityIndex::new(array![[9.0, 3.0]], SimilarityMeasure::CosineSimilarity);
    old.save(&path).unwrap();
    let previous = fs::read(&path).unwrap();
    let replacement = CosineIndex::new(&array![[1.0, 0.0], [0.0, 1.0]]);
    {
        let mut writer =
            SimilarityIndexWriter::create(&path, 2, SimilarityMeasure::CosineSimilarity).unwrap();
        writer.add_index(replacement.as_ref()).unwrap();
        assert_eq!(fs::read(&path).unwrap(), previous);
        writer.abort().unwrap();
        writer.abort().unwrap();
        assert!(writer.is_closed());
        assert!(!writer.is_finished());
        assert_eq!(writer.rows_written(), 2);
        assert_eq!(
            writer.finish().unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            writer.add_block(Array2::zeros((0, 2))).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }
    assert_eq!(fs::read(&path).unwrap(), previous);
    assert!(directory.temporary_files().is_empty());
    {
        let mut writer =
            SimilarityIndexWriter::create(&path, 2, SimilarityMeasure::CosineSimilarity).unwrap();
        writer.add_index(replacement.as_ref()).unwrap();
        // Drop deliberately without finish or abort.
    }
    assert_eq!(fs::read(&path).unwrap(), previous);
    assert!(directory.temporary_files().is_empty());
    let mut writer =
        SimilarityIndexWriter::create(&path, 2, SimilarityMeasure::CosineSimilarity).unwrap();
    writer.add_index(replacement.as_ref()).unwrap();
    writer.finish().unwrap();
    let published = fs::read(&path).unwrap();
    assert_eq!(published, bytes(replacement.as_ref()));
    writer.finish().unwrap();
    writer.abort().unwrap();
    assert!(writer.is_finished());
    assert_eq!(fs::read(&path).unwrap(), published);
    assert_eq!(
        writer.add_index(replacement.as_ref()).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
    drop(writer);
    assert_eq!(CosineIndex::load(&path).unwrap().len(), 2);
    assert!(directory.temporary_files().is_empty());
}

#[test]
fn publication_failure_closes_pending_output_and_preserves_destination() {
    let directory = TestDir::new();
    let path = directory.path("destination");
    let mut writer =
        SimilarityIndexWriter::create(&path, 2, SimilarityMeasure::CosineSimilarity).unwrap();
    writer.add_block(array![[1.0, 2.0], [2.0, 1.0]]).unwrap();
    // A conflicting directory appears after construction but before publish.
    fs::create_dir(&path).unwrap();
    fs::write(path.join("keep"), b"untouched").unwrap();
    assert!(writer.finish().is_err());
    assert!(writer.is_closed());
    assert!(!writer.is_finished());
    assert_eq!(fs::read(path.join("keep")).unwrap(), b"untouched");
    assert_eq!(
        writer.add_block(array![[3.0, 4.0]]).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
    assert!(directory.temporary_files().is_empty());
    writer.abort().unwrap();
    assert!(SimilarityIndexWriter::create(
        directory.path("missing/child.fvs"),
        2,
        SimilarityMeasure::CosineSimilarity,
    )
    .is_err());
    assert_eq!(
        SimilarityIndexWriter::create(
            directory.path("invalid.fvs"),
            usize::MAX,
            SimilarityMeasure::CosineSimilarity,
        )
        .err()
        .unwrap()
        .kind(),
        io::ErrorKind::InvalidInput
    );
    assert!(directory.temporary_files().is_empty());
}

#[test]
fn huge_zero_coordinate_corpora_write_no_records_and_reject_cumulative_overflow() {
    let directory = TestDir::new();
    let path = directory.path("zero.fvs");
    let rows = isize::MAX as usize;
    let measure = SimilarityMeasure::KendallTau;
    // Both the raw matrix and its snapshot payload have zero allocated values.
    let index = SimilarityIndex::new(Array2::zeros((rows, 0)), measure);
    let mut writer = SimilarityIndexWriter::create(&path, 0, measure).unwrap();
    writer.add_index(&index).unwrap();
    assert_eq!(writer.rows_written(), rows);
    assert_eq!(
        writer.add_block(Array2::zeros((1, 0))).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
    assert!(!writer.is_closed());
    assert_eq!(writer.rows_written(), rows);
    writer.finish().unwrap();
    assert_eq!(fs::metadata(&path).unwrap().len(), 48);
    let loaded = SimilarityIndex::load(&path).unwrap();
    assert_eq!((loaded.len(), loaded.dimensions()), (rows, 0));
    assert_eq!(fs::read(&path).unwrap(), bytes(&index));
    let mut search = StreamingTopK::new(Array1::zeros(0), 1, measure, Some(42));
    search.add_file(&path, 1).unwrap();
    assert_eq!(search.rows_seen(), rows);
    assert!(search.matches().is_empty());
}

#[test]
#[cfg(unix)]
fn temporary_files_stay_private_and_published_permissions_match_save() {
    use std::os::unix::fs::PermissionsExt;
    let directory = TestDir::new();
    let path = directory.path("permissions.fvs");
    let mut writer =
        SimilarityIndexWriter::create(&path, 2, SimilarityMeasure::CosineSimilarity).unwrap();
    let temporary = directory.temporary_files().pop().unwrap();
    assert_eq!(
        fs::metadata(&temporary).unwrap().permissions().mode() & 0o777,
        0o600
    );
    writer.add_block(array![[1.0, 2.0]]).unwrap();
    writer.finish().unwrap();
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    fs::set_permissions(&path, fs::Permissions::from_mode(0o640)).unwrap();
    let mut writer =
        SimilarityIndexWriter::create(&path, 2, SimilarityMeasure::CosineSimilarity).unwrap();
    let temporary = directory.temporary_files().pop().unwrap();
    assert_eq!(
        fs::metadata(&temporary).unwrap().permissions().mode() & 0o777,
        0o600
    );
    writer.add_block(array![[2.0, 1.0]]).unwrap();
    writer.finish().unwrap();
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o640
    );
}

#[test]
fn edit_saved_shards_preserving_every_prepared_representation() {
    let directory = TestDir::new();
    let path = directory.path("source.fvs");
    let dest = directory.path("dest.fvs");
    for measure in SimilarityMeasure::ALL {
        let rows = corpus(9, 53);
        let original = SimilarityIndex::new(rows.clone(), measure).without_rows(&[1]).unwrap();
        let mut incoming = rows.slice(s![0..3, ..]).to_owned();
        incoming.row_mut(1).assign(&rows.row(0)); // restore ID 1; tie with row 0
        let replacements = SimilarityIndex::new(incoming, measure);
        let ids = [8, 1, 4];
        let edited = original.with_replaced_index(&ids, &replacements).unwrap()
            .without_rows(&[2, 3, 2]).unwrap();
        let prefix = SimilarityIndex::new(rows.slice(s![0..1, ..]).to_owned(), measure);
        let expected = prefix.with_appended_index(&edited).unwrap();
        original.save(&path).unwrap();
        for chunk in [1, 3, 11] {
            let mut writer = SimilarityIndexWriter::create(&dest, 53, measure).unwrap();
            writer.add_index(&prefix).unwrap();
            writer.add_file_edited(&path, chunk, &ids, Some(&replacements), &[2, 3, 2]).unwrap();
            assert_eq!(writer.rows_written(), 10);
            writer.finish().unwrap();
            assert_eq!(fs::read(&dest).unwrap(), bytes(&expected));
            let loaded = SimilarityIndex::load(&dest).unwrap();
            assert_eq!(loaded.top_k_many(&rows, 8, Some(42)), expected.top_k_many(&rows, 8, Some(42)));
        }
    }
}

#[test]
fn malformed_edited_shards_rollback_and_same_path_publication_is_atomic() {
    use SimilarityMeasure::*;
    let dir = TestDir::new();
    let path = dir.path("corpus.fvs");
    let broken = dir.path("broken.fvs");
    let source = SimilarityIndex::new(corpus(7, 18), NormalizedMutualInformation);
    let replacements = SimilarityIndex::new(corpus(2, 18), NormalizedMutualInformation);
    let wrong = SimilarityIndex::new(corpus(2, 18), SpearmanRho);
    source.save(&path).unwrap();
    let original = fs::read(&path).unwrap();
    let mut corrupt = original.clone();
    *corrupt.last_mut().unwrap() ^= 1;
    fs::write(&broken, corrupt).unwrap();
    let mut writer = SimilarityIndexWriter::create(&path, 18, NormalizedMutualInformation).unwrap();
    writer.add_index(&replacements).unwrap();
    for (ids, incoming, remove) in [
        (&[0, 7][..], Some(&replacements), &[][..]),
        (&[2, 2], Some(&replacements), &[]),
        (&[2, 4], Some(&replacements), &[4]),
        (&[2], Some(&replacements), &[]),
        (&[1], None, &[]),
        (&[0, 6], Some(&wrong), &[]),
        (&[], None, &[7]),
    ] {
        assert_eq!(writer.add_file_edited(&path, 1, ids, incoming, remove).unwrap_err().kind(),
                   io::ErrorKind::InvalidInput);
    }
    assert!(writer.add_file_edited(&broken, 1, &[6, 1], Some(&replacements), &[3]).is_err());
    assert!(!writer.is_closed());
    assert_eq!(writer.rows_written(), 2);
    assert_eq!(fs::read(&path).unwrap(), original);
    writer.add_file_edited(&path, 2, &[6, 1], Some(&replacements), &[3]).unwrap();
    assert_eq!(fs::read(&path).unwrap(), original);
    writer.finish().unwrap();
    let edited = source.with_replaced_index(&[6, 1], &replacements).unwrap().without_rows(&[3]).unwrap();
    assert_eq!(fs::read(path).unwrap(), bytes(&replacements.with_appended_index(&edited).unwrap()));
}

#[test]
fn empty_and_zero_width_shards_validate_edits_even_without_row_records() {
    let dir = TestDir::new();
    let src = dir.path("empty.fvs");
    let dest = dir.path("out.fvs");
    for measure in SimilarityMeasure::ALL {
        let mut writer = SimilarityIndexWriter::create(&dest, 0, measure).unwrap();
        let empty = SimilarityIndex::new(Array2::zeros((0, 0)), measure);
        empty.save(&src).unwrap();
        writer.add_file_edited(&src, 1, &[], Some(&empty), &[]).unwrap();
        assert!(writer.add_file_edited(&src, 1, &[], None, &[0]).is_err());
        let zero = SimilarityIndex::new(Array2::zeros((5, 0)), measure);
        let one = SimilarityIndex::new(Array2::zeros((1, 0)), measure);
        zero.save(&src).unwrap();
        assert!(writer.add_file_edited(&src, 1, &[0], Some(&one), &[0]).is_err());
        writer.add_file_edited(&src, 1, &[4], Some(&one), &[0]).unwrap();
        writer.finish().unwrap();
        assert_eq!(fs::read(&dest).unwrap(), bytes(&zero.with_replaced_index(&[4], &one).unwrap().without_rows(&[0]).unwrap()));
    }
}
