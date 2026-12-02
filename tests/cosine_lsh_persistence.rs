use fast_vector_similarity::{CosineLshIndex, SimilarityIndex, SimilarityMeasure};
use ndarray::{array, s, Array1, Array2};
use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicU64, Ordering};

fn lsh(rows: Array2<f64>, tables: usize, bits: usize, seed: u64) -> CosineLshIndex {
    CosineLshIndex::from_index(
        &SimilarityIndex::new(rows, SimilarityMeasure::CosineSimilarity), tables, bits, seed,
    ).unwrap()
}

fn bytes(index: &CosineLshIndex) -> Vec<u8> {
    let mut result = Vec::new();
    index.write_to(&mut result).unwrap();
    result
}

fn fix_checksum(data: &mut [u8]) {
    let end = data.len() - 8;
    let hash = data[..end].iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    data[end..].copy_from_slice(&hash.to_le_bytes());
}

#[test]
fn roundtrip_retains_actual_buckets_scores_filters_and_float_bits() {
    let rows = array![
        [f64::MAX, f64::MAX / 2.0, -f64::MAX, 1.0],
        [f64::from_bits(1), f64::from_bits(2), 0.0, -f64::from_bits(1)],
        [1.0, -2.0, 3.0, -4.0],
        [1.0, -2.0, 3.0, -4.0],
        [0.0, -0.0, 0.0, 0.0],
        [f64::from_bits(0x7ff8_0000_0000_0123), 2.0, 3.0, 4.0],
        [1.0, 2.0, f64::INFINITY, 4.0],
    ];
    let queries = array![[1.0, -2.0, 3.0, -4.0], [-1.0, 0.0, 2.0, 1.0], [0.0, 0.0, 0.0, 0.0]];
    for corpus in [rows.clone(), rows.clone().slice_move(s![..;-1, ..;-1]), rows.t().to_owned().reversed_axes()] {
        for seed in [0, 41, u64::MAX] {
            let original = lsh(corpus.clone(), 3, 3, seed);
            let saved = bytes(&original);
            let restored = CosineLshIndex::read_from(saved.as_slice()).unwrap();
            assert_eq!(bytes(&restored), saved);
            assert_eq!((restored.len(), restored.dimensions(), restored.tables(), restored.bits(), restored.seed()),
                       (7, 4, 3, 3, seed));
            for probes in [1, 3, 8] {
                for query in queries.rows() {
                    let query = query.to_owned();
                    assert_eq!(original.candidates(&query, probes).unwrap().indices(),
                               restored.candidates(&query, probes).unwrap().indices());
                    for (minimum, excluded) in [(None, None), (Some(-0.5), Some(2)), (Some(1.0), None)] {
                        let expected = original.top_k(&query, 7, probes, minimum, excluded).unwrap();
                        let actual = restored.top_k(&query, 7, probes, minimum, excluded).unwrap();
                        assert_eq!(actual, expected);
                        assert!(actual.iter().zip(expected).all(|(a, b)| a.score.to_bits() == b.score.to_bits()));
                    }
                }
                let expected = original.candidates_many(&queries, probes).unwrap();
                let actual = restored.candidates_many(&queries, probes).unwrap();
                assert!(actual.iter().zip(expected).all(|(a, b)| a.indices() == b.indices()));
            }
        }
    }
}

#[test]
fn empty_shapes_undefined_corpora_and_configuration_boundaries_roundtrip() {
    for shape in [(0, 0), (0, 768), (5, 0), (5, 3)] {
        let original = lsh(Array2::zeros(shape), 3, 7, 9);
        let saved = bytes(&original);
        let restored = CosineLshIndex::read_from(saved.as_slice()).unwrap();
        assert_eq!((restored.len(), restored.dimensions()), shape);
        assert_eq!(bytes(&restored), saved);
        assert!(restored.candidates(&Array1::zeros(shape.1), 1).unwrap().is_empty());
        assert!(restored.top_k(&Array1::zeros(shape.1), 5, 1, None, None).unwrap().is_empty());
    }
    for (tables, bits) in [(64, 1), (1, 64), (64, 64)] {
        let original = lsh(array![[1.0], [-1.0], [0.0], [f64::NAN]], tables, bits, 0);
        let saved = bytes(&original);
        let restored = CosineLshIndex::read_from(saved.as_slice()).unwrap();
        assert_eq!(bytes(&restored), saved);
        for query in [array![1.0], array![-1.0]] {
            assert_eq!(restored.top_k(&query, 4, 1, None, None).unwrap(),
                       original.top_k(&query, 4, 1, None, None).unwrap());
        }
    }
}

#[test]
fn loading_uses_saved_hyperplanes_and_never_replays_seeded_construction() {
    let rows = Array2::from_shape_fn((37, 8), |(r, c)| ((r * 17 + c * 11) % 31) as f64 - 15.0);
    let original = lsh(rows.clone(), 2, 5, 7);
    let mut saved = bytes(&original);
    // The seed is provenance, not a recipe for restoring the actual normals.
    // Changing only it in a valid snapshot must not reconstruct any buckets.
    saved[32..40].copy_from_slice(&u64::MAX.to_le_bytes());
    fix_checksum(&mut saved);
    let restored = CosineLshIndex::read_from(saved.as_slice()).unwrap();
    assert_eq!(restored.seed(), u64::MAX);
    assert_eq!(bytes(&restored), saved);
    for query in rows.rows() {
        let query = query.to_owned();
        for probes in [1, 3, 11] {
            assert_eq!(restored.candidates(&query, probes).unwrap(), original.candidates(&query, probes).unwrap());
            assert_eq!(restored.top_k(&query, 5, probes, None, None).unwrap(),
                       original.top_k(&query, 5, probes, None, None).unwrap());
        }
    }
}

#[test]
fn every_truncation_and_single_byte_corruption_and_trailing_data_fail() {
    let saved = bytes(&lsh(array![[1.0, 0.0], [1.0, 1.0], [0.0, 0.0]], 2, 3, 7));
    for end in 0..saved.len() {
        assert!(CosineLshIndex::read_from(&saved[..end]).is_err(), "accepted truncation at {end}");
    }
    for position in 0..saved.len() {
        let mut corrupt = saved.clone();
        corrupt[position] ^= 1;
        assert!(CosineLshIndex::read_from(corrupt.as_slice()).is_err(), "accepted corruption at {position}");
    }
    let mut trailing = saved;
    trailing.push(0);
    assert_eq!(CosineLshIndex::read_from(trailing.as_slice()).err().unwrap().kind(), io::ErrorKind::InvalidData);
}

#[test]
fn checksummed_semantic_corruption_cannot_change_planes_or_posting_invariants() {
    let saved = bytes(&lsh(array![[1.0, 0.0], [0.0, 1.0], [-1.0, 1.0], [0.0, 0.0]], 2, 3, 7));
    let corpus_bytes = u64::from_le_bytes(saved[40..48].try_into().unwrap()) as usize;
    let planes = 48 + corpus_bytes;
    let postings = planes + 3 * 2 * 8;
    for (offset, replacement) in [
        (8, 2u32.to_le_bytes().to_vec()),
        (12, 1u32.to_le_bytes().to_vec()),
        (16, 0u64.to_le_bytes().to_vec()),
        (16, 65u64.to_le_bytes().to_vec()),
        (24, 0u64.to_le_bytes().to_vec()),
        (24, 65u64.to_le_bytes().to_vec()),
        (40, u64::MAX.to_le_bytes().to_vec()),
        (40, 47u64.to_le_bytes().to_vec()),
        (planes, f64::NAN.to_bits().to_le_bytes().to_vec()),
        (planes, 2.0f64.to_bits().to_le_bytes().to_vec()),
        (planes, vec![0; 16]),
        (postings, u64::MAX.to_le_bytes().to_vec()),
        (postings + 8, 4u64.to_le_bytes().to_vec()),
        (postings + 8, 3u64.to_le_bytes().to_vec()),
        (postings + 16, saved[postings..postings + 16].to_vec()),
    ] {
        let mut corrupt = saved.clone();
        corrupt[offset..offset + replacement.len()].copy_from_slice(&replacement);
        fix_checksum(&mut corrupt);
        assert!(CosineLshIndex::read_from(corrupt.as_slice()).is_err(), "accepted semantic corruption at {offset}");
    }
    // A sorted, in-range signature is still invalid if it no longer describes
    // the stored row's side of the actual planes.
    let mut corrupt = saved.clone();
    corrupt[postings] ^= 1;
    fix_checksum(&mut corrupt);
    assert!(CosineLshIndex::read_from(corrupt.as_slice()).is_err());
}

#[test]
fn forged_sizes_and_noncosine_corpora_are_rejected_before_body_allocation() {
    let saved = bytes(&lsh(array![[1.0, 0.0]], 2, 3, 0));
    // This contains a syntactically consistent embedded index header claiming
    // huge dimensions but no payload bytes. The LSH coefficient budget is
    // checked before the prepared loader attempts any rows.
    let mut huge = saved[..88].to_vec();
    huge[40..48].copy_from_slice(&800_000_000_056u64.to_le_bytes());
    huge[72..80].copy_from_slice(&100_000_000_000u64.to_le_bytes());
    huge[80..88].copy_from_slice(&800_000_000_008u64.to_le_bytes());
    assert_eq!(CosineLshIndex::read_from(huge.as_slice()).err().unwrap().kind(), io::ErrorKind::InvalidData);

    // A huge but structurally valid row count cannot cause a header-sized
    // allocation: decoding must first encounter the missing norm/row bytes.
    let mut huge = saved[..88].to_vec();
    huge[40..48].copy_from_slice(&2_400_000_048u64.to_le_bytes());
    huge[64..72].copy_from_slice(&100_000_000u64.to_le_bytes());
    huge[80..88].copy_from_slice(&2_400_000_000u64.to_le_bytes());
    assert_eq!(CosineLshIndex::read_from(huge.as_slice()).err().unwrap().kind(), io::ErrorKind::UnexpectedEof);

    let mut other = Vec::new();
    SimilarityIndex::new(array![[1.0, 2.0]], SimilarityMeasure::SpearmanRho).write_to(&mut other).unwrap();
    let mut wrong_measure = saved[..48].to_vec();
    wrong_measure[40..48].copy_from_slice(&(other.len() as u64).to_le_bytes());
    wrong_measure.extend_from_slice(&other);
    assert_eq!(CosineLshIndex::read_from(wrong_measure.as_slice()).err().unwrap().kind(), io::ErrorKind::InvalidData);
}

struct TinyReads<'a>(&'a [u8]);
impl Read for TinyReads<'_> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let count = output.len().min(3);
        self.0.read(&mut output[..count])
    }
}

struct TinyWrites(Vec<u8>);
impl Write for TinyWrites {
    fn write(&mut self, input: &[u8]) -> io::Result<usize> {
        let count = input.len().min(3);
        self.0.extend_from_slice(&input[..count]);
        Ok(count)
    }
    fn flush(&mut self) -> io::Result<()> { Ok(()) }
}

struct FailingWriter;
impl Write for FailingWriter {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(io::ErrorKind::BrokenPipe, "closed"))
    }
    fn flush(&mut self) -> io::Result<()> { Ok(()) }
}

#[test]
fn stream_io_accepts_short_reads_and_writes_and_propagates_failures() {
    let original = lsh(Array2::from_shape_fn((7, 73), |(r, c)| (r + c % 23) as f64), 3, 12, 9);
    let saved = bytes(&original);
    let restored = CosineLshIndex::read_from(TinyReads(&saved)).unwrap();
    assert_eq!(bytes(&restored), saved);
    let mut tiny = TinyWrites(Vec::new());
    original.write_to(&mut tiny).unwrap();
    assert_eq!(tiny.0, saved);
    assert_eq!(original.write_to(FailingWriter).unwrap_err().kind(), io::ErrorKind::BrokenPipe);
}

#[test]
fn save_replaces_atomically_preserves_permissions_and_cleans_failed_temporary() {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let folder = std::env::temp_dir().join(format!("fvs-lsh-persistence-{}-{}", std::process::id(), SEQUENCE.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir(&folder).unwrap();
    let path = folder.join("angular.fvslsh");
    let original = lsh(array![[1.0, 2.0], [2.0, 1.0]], 3, 5, 7);
    original.save(&path).unwrap();
    assert_eq!(bytes(&CosineLshIndex::load(&path).unwrap()), bytes(&original));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
    }
    let replacement = lsh(array![[3.0, -2.0]], 2, 4, 8);
    replacement.save(&path).unwrap();
    assert_eq!(bytes(&CosineLshIndex::load(&path).unwrap()), bytes(&replacement));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o640);
    }
    let directory = folder.join("directory");
    std::fs::create_dir(&directory).unwrap();
    assert!(original.save(&directory).is_err());
    assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 2, "failed save left a temporary file");
    assert_eq!(bytes(&CosineLshIndex::load(&path).unwrap()), bytes(&replacement));
    assert_eq!(CosineLshIndex::load(folder.join("missing")).err().unwrap().kind(), io::ErrorKind::NotFound);
    std::fs::remove_dir_all(folder).unwrap();
}
