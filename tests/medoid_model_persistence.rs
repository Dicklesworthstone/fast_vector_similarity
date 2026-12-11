use fast_vector_similarity::{MedoidModel, SimilarityIndex, SimilarityMeasure};
use ndarray::{array, Array2};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "fvs-medoid-persistence-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_model(path: &Path) -> MedoidModel {
    SimilarityIndex::new(
        array![[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]],
        SimilarityMeasure::CosineSimilarity,
    )
    .save(path)
    .unwrap();
    MedoidModel::from_file(path, &[3, 0], Some(72), 2).unwrap()
}

fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn repair_checksum(bytes: &mut [u8]) {
    let end = bytes.len() - 8;
    let hash = checksum(&bytes[..end]);
    bytes[end..].copy_from_slice(&hash.to_le_bytes());
}

fn put_u64(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn assert_rejected(bytes: &[u8]) {
    let error = MedoidModel::from_bytes(bytes).err().expect("invalid model");
    assert!(
        matches!(
            error.kind(),
            io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
        ),
        "unexpected rejection: {error}"
    );
}

#[test]
fn all_measures_roundtrip_without_the_training_file_or_repreparation() {
    let dir = Fixture::new();
    // Above the approximate-distance sampling cap to exercise preserved seeds.
    let values = Array2::from_shape_fn((8, 1027), |(row, column)| {
        ((column * (row + 3) + 17 * row) % 79) as f64 + ((column + row * 11) as f64 * 0.31).sin()
    });
    for measure in SimilarityMeasure::ALL {
        let source = dir.path("training.fvs");
        let index = SimilarityIndex::new(values.clone(), measure);
        index.save(&source).unwrap();
        let model = MedoidModel::from_file(&source, &[6, 1, 4], Some(912), 3).unwrap();
        let original = model.predict_index(&index, Some(0)).unwrap();
        let new_rows = model.predict_index(&index, None).unwrap();
        let bytes = model.to_bytes().unwrap();
        fs::remove_file(&source).unwrap();

        let restored = MedoidModel::from_bytes(&bytes).unwrap();
        assert_eq!(restored.medoids(), &[6, 1, 4]);
        assert_eq!(restored.training_rows(), 8);
        assert_eq!(restored.dimensions(), 1027);
        assert_eq!(restored.measure(), measure);
        assert_eq!(restored.seed(), 912);
        assert_eq!(restored.to_bytes().unwrap(), bytes, "{measure:?}");
        for (offset, expected) in [(Some(0), original), (None, new_rows)] {
            let actual = restored.predict_index(&index, offset).unwrap();
            assert_eq!(actual.labels, expected.labels, "{measure:?}");
            assert_eq!(actual.inertia.to_bits(), expected.inertia.to_bits());
            assert_eq!(
                actual
                    .distances
                    .iter()
                    .map(|d| d.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .distances
                    .iter()
                    .map(|d| d.to_bits())
                    .collect::<Vec<_>>(),
                "{measure:?}"
            );
        }
        let saved = dir.path("model.fvsm");
        restored.save(&saved).unwrap();
        assert_eq!(
            MedoidModel::load(&saved).unwrap().to_bytes().unwrap(),
            bytes
        );
    }
}

#[test]
fn rejects_every_truncation_and_corruption_in_metadata_or_body() {
    let dir = Fixture::new();
    let bytes = make_model(&dir.path("training.fvs")).to_bytes().unwrap();
    for end in 0..bytes.len() {
        assert_rejected(&bytes[..end]);
    }
    for position in [0, 8, 12, 16, 24, 32, 40, 48, 64, bytes.len() - 1] {
        let mut corrupt = bytes.clone();
        corrupt[position] ^= 1;
        assert_rejected(&corrupt);
    }
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert_rejected(&trailing);
    let mut concatenated = bytes.clone();
    concatenated.extend_from_slice(&bytes);
    assert_rejected(&concatenated);
}

#[test]
fn validates_semantic_metadata_even_with_correct_outer_checksums() {
    let dir = Fixture::new();
    let bytes = make_model(&dir.path("training.fvs")).to_bytes().unwrap();
    for (offset, value) in [
        (24, 0),
        (24, u64::MAX),
        (32, 0),
        (32, 5),
        (32, u64::MAX),
        (40, 0),
        (40, 47),
        (40, u64::MAX),
        (48, 4),
        (48, u64::MAX),
        (56, 3), // The first original medoid ID is also 3.
    ] {
        let mut corrupt = bytes.clone();
        put_u64(&mut corrupt, offset, value);
        repair_checksum(&mut corrupt);
        assert_rejected(&corrupt);
    }
    for offset in [8, 12] {
        let mut corrupt = bytes.clone();
        corrupt[offset] = 2;
        repair_checksum(&mut corrupt);
        assert_rejected(&corrupt);
    }

    let mut mismatched_count = bytes.clone();
    put_u64(&mut mismatched_count, 32, 1);
    mismatched_count.drain(56..64); // Remove one ID, keep two embedded rows.
    repair_checksum(&mut mismatched_count);
    assert_rejected(&mismatched_count);

    let encoded_size = u64::from_le_bytes(bytes[40..48].try_into().unwrap());
    for size in [encoded_size - 1, encoded_size + 1] {
        let mut corrupt = bytes.clone();
        put_u64(&mut corrupt, 40, size);
        repair_checksum(&mut corrupt);
        assert_rejected(&corrupt);
    }
}

#[test]
fn validates_prepared_representatives_and_both_nested_checksums() {
    let dir = Fixture::new();
    let bytes = make_model(&dir.path("training.fvs")).to_bytes().unwrap();
    let start = 48 + 2 * 8;
    let end = bytes.len() - 8;

    let mut bad_inner_checksum = bytes.clone();
    bad_inner_checksum[end - 1] ^= 1;
    repair_checksum(&mut bad_inner_checksum);
    assert_rejected(&bad_inner_checksum);

    let mut invalid_norm = bytes.clone();
    put_u64(&mut invalid_norm, start + 40, (-1.0_f64).to_bits());
    repair_checksum(&mut invalid_norm[start..end]);
    repair_checksum(&mut invalid_norm);
    assert_rejected(&invalid_norm);

    let mut invalid_metric = bytes.clone();
    invalid_metric[start + 12] = 255;
    repair_checksum(&mut invalid_metric[start..end]);
    repair_checksum(&mut invalid_metric);
    assert_rejected(&invalid_metric);
}

#[test]
fn huge_claims_fail_without_reserving_the_claimed_model() {
    // There are no ID/body bytes. Even internally consistent huge counts must
    // stop on missing bytes before allocating storage for those nonexistent IDs.
    let mut header = Vec::new();
    header.extend_from_slice(b"FVSMED\0\0");
    header.extend_from_slice(&1u32.to_le_bytes());
    header.extend_from_slice(&0u32.to_le_bytes());
    header.extend_from_slice(&7u64.to_le_bytes());
    header.extend_from_slice(&1_000_000_000u64.to_le_bytes());
    header.extend_from_slice(&1_000_000_000u64.to_le_bytes());
    header.extend_from_slice(&48u64.to_le_bytes());
    assert_eq!(
        MedoidModel::from_bytes(&header).err().unwrap().kind(),
        io::ErrorKind::UnexpectedEof
    );
}

struct ShortReader<'a>(&'a [u8]);

impl Read for ShortReader<'_> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let count = output.len().min(self.0.len()).min(3);
        output[..count].copy_from_slice(&self.0[..count]);
        self.0 = &self.0[count..];
        Ok(count)
    }
}

struct ShortWriter(Vec<u8>);

impl Write for ShortWriter {
    fn write(&mut self, input: &[u8]) -> io::Result<usize> {
        let count = input.len().min(5);
        self.0.extend_from_slice(&input[..count]);
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct FailingWriter;

impl Write for FailingWriter {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "injected write failure",
        ))
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn supports_short_io_and_reports_write_failures() {
    let dir = Fixture::new();
    let model = make_model(&dir.path("training.fvs"));
    let expected = model.to_bytes().unwrap();
    let mut output = ShortWriter(Vec::new());
    model.write_to(&mut output).unwrap();
    assert_eq!(output.0, expected);
    let restored = MedoidModel::read_from(ShortReader(&output.0)).unwrap();
    assert_eq!(restored.to_bytes().unwrap(), expected);
    assert_eq!(
        model.write_to(FailingWriter).unwrap_err().kind(),
        io::ErrorKind::PermissionDenied
    );
}

#[test]
fn atomic_save_preserves_permissions_and_cleans_failed_publication() {
    let dir = Fixture::new();
    let model = make_model(&dir.path("training.fvs"));
    let destination = dir.path("model.fvsm");
    fs::write(&destination, b"previous contents").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&destination, fs::Permissions::from_mode(0o640)).unwrap();
    }
    model.save(&destination).unwrap();
    assert_eq!(fs::read(&destination).unwrap(), model.to_bytes().unwrap());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            fs::metadata(&destination).unwrap().permissions().mode() & 0o777,
            0o640
        );
    }
    let blocked = dir.path("directory.fvsm");
    fs::create_dir(&blocked).unwrap();
    fs::write(blocked.join("keep"), b"untouched").unwrap();
    assert!(model.save(&blocked).is_err());
    assert_eq!(fs::read(blocked.join("keep")).unwrap(), b"untouched");
    assert!(fs::read_dir(&dir.0).unwrap().all(|item| {
        !item
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".fvs-index-")
    }));
}

#[test]
fn zero_dimension_singleton_identity_survives_persistence() {
    let dir = Fixture::new();
    for measure in SimilarityMeasure::ALL {
        let source = dir.path("empty-dimension.fvs");
        let index = SimilarityIndex::new(Array2::zeros((1, 0)), measure);
        index.save(&source).unwrap();
        let model = MedoidModel::from_file(&source, &[0], Some(3), 1).unwrap();
        let restored = MedoidModel::from_bytes(&model.to_bytes().unwrap()).unwrap();
        assert_eq!(restored.dimensions(), 0);
        let prediction = restored.predict_index(&index, Some(0)).unwrap();
        assert_eq!(prediction.labels, vec![0]);
        assert_eq!(prediction.distances, vec![0.0]);
        assert_eq!(prediction.inertia, 0.0);
    }
}
