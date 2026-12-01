use fast_vector_similarity::{
    exact_hoeffdings_d_func, SimilarityIndex, SimilarityIndexWriter, SimilarityMeasure,
    StreamingTopK,
};
use ndarray::{array, s, Array2};
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};

fn snapshot(index: &SimilarityIndex) -> Vec<u8> {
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

// Independent encoder for the previously published raw-coordinate format.
fn legacy(rows: &Array2<f64>) -> Vec<u8> {
    let mut bytes = b"FVSIDX\0\0".to_vec();
    bytes.extend(1u32.to_le_bytes());
    bytes.extend([5, 0, 0, 0]);
    bytes.extend((rows.nrows() as u64).to_le_bytes());
    bytes.extend((rows.ncols() as u64).to_le_bytes());
    bytes.extend((rows.len() as u64 * 8).to_le_bytes());
    for &value in rows { bytes.extend(value.to_le_bytes()); }
    bytes.extend([0; 8]);
    checksum(&mut bytes);
    bytes
}

fn assert_scores(left: &[f64], right: &[f64]) {
    assert_eq!(left.len(), right.len());
    for (&a, &b) in left.iter().zip(right) {
        assert!(a.is_nan() && b.is_nan() || a.to_bits() == b.to_bits(), "{a} != {b}");
    }
}

#[test]
fn legacy_raw_rows_upgrade_to_rank_snapshots_and_keep_scalar_scores() {
    let rows = array![
        [10.0, 10.0, -4.0, 2.0, 99.0, 2.0],
        [3.0, 3.0, 3.0, 3.0, 3.0, 3.0],
        [f64::MAX, -f64::MAX, 0.0, -0.0, f64::from_bits(1), 1.0],
        [f64::from_bits(0x7ff8_0000_0000_0123), 2.0, 3.0, 4.0, 5.0, 6.0],
    ];
    let query = array![1.0, 3.0, 2.0, 2.0, 4.0, 5.0];
    let expected: Vec<_> = rows.rows().into_iter()
        .map(|row| exact_hoeffdings_d_func(&query, &row.to_owned())).collect();
    let loaded = SimilarityIndex::read_from(legacy(&rows).as_slice()).unwrap();
    assert_scores(&loaded.scores(&query, None), &expected);
    let saved = snapshot(&loaded);
    assert_eq!(&saved[8..16], &[2, 0, 0, 0, 5, 3, 0, 0]);
    assert_eq!(saved.len(), 48 + rows.nrows() * (1 + 8 * rows.ncols()));
    assert_eq!(saved[40], 1);
    assert_eq!(f64::from_le_bytes(saved[41..49].try_into().unwrap()), 4.5);
    assert_eq!(saved, snapshot(&SimilarityIndex::new(rows, SimilarityMeasure::HoeffdingD)));
    let reloaded = SimilarityIndex::read_from(saved.as_slice()).unwrap();
    assert_eq!(snapshot(&reloaded), saved);
    assert_scores(&reloaded.scores(&query, Some(42)), &expected);
}

#[test]
fn short_and_empty_legacy_shapes_preserve_their_contract() {
    for shape in [(0, 0), (0, 17), (4, 0), (4, 1), (4, 4)] {
        let rows = Array2::zeros(shape);
        let loaded = SimilarityIndex::read_from(legacy(&rows).as_slice()).unwrap();
        assert_eq!((loaded.len(), loaded.dimensions()), shape);
        let saved = snapshot(&loaded);
        let restored = SimilarityIndex::read_from(saved.as_slice()).unwrap();
        assert_eq!(snapshot(&restored), saved);
        assert!(restored.scores(&ndarray::Array1::zeros(shape.1), None).iter().all(|v| v.is_nan()));
    }
    // A legacy zero-width matrix has no row payload. Loading its shape must
    // not allocate a validity vector or walk every claimed row.
    let mut huge = legacy(&Array2::zeros((0, 0)));
    huge[16..24].copy_from_slice(&(isize::MAX as u64).to_le_bytes());
    checksum(&mut huge);
    let loaded = SimilarityIndex::read_from(huge.as_slice()).unwrap();
    assert_eq!(loaded.len(), isize::MAX as usize);
    assert_eq!(loaded.dimensions(), 0);
    let saved = snapshot(&loaded);
    assert_eq!(saved.len(), 48);
    let restored = SimilarityIndex::read_from(saved.as_slice()).unwrap();
    assert_eq!(restored.len(), loaded.len());
    let mut stream = StreamingTopK::new(ndarray::Array1::zeros(0), 1, SimilarityMeasure::HoeffdingD, None);
    stream.add_reader(saved.as_slice(), 1).unwrap();
    assert_eq!(stream.rows_seen(), loaded.len());
}

#[test]
fn malformed_rank_payloads_are_rejected_even_with_valid_checksums() {
    let rows = array![[10.0, 10.0, -4.0, 2.0, 99.0, 2.0]];
    let saved = snapshot(&SimilarityIndex::new(rows, SimilarityMeasure::HoeffdingD));
    let mut replacements = vec![
        (8, 1u32.to_le_bytes().to_vec()),
        (13, vec![0]),
        (40, vec![2]),
        (40, vec![0]), // A finite row with >=5 coordinates cannot be undefined.
    ];
    for bad in [0.0, 7.0, -1.0, 4.25, 4.0, 1.5, f64::NAN, f64::INFINITY] {
        replacements.push((41, bad.to_le_bytes().to_vec()));
    }
    for (offset, replacement) in replacements {
        let mut bad = saved.clone();
        bad[offset..offset + replacement.len()].copy_from_slice(&replacement);
        checksum(&mut bad);
        assert_eq!(SimilarityIndex::read_from(bad.as_slice()).err().unwrap().kind(), io::ErrorKind::InvalidData);
    }
    let mut short = snapshot(&SimilarityIndex::new(Array2::zeros((1, 4)), SimilarityMeasure::HoeffdingD));
    short[40] = 1;
    checksum(&mut short);
    assert!(SimilarityIndex::read_from(short.as_slice()).is_err());
    for length in 0..saved.len() {
        assert!(SimilarityIndex::read_from(&saved[..length]).is_err());
    }
    let mut huge = saved[..40].to_vec();
    huge[24..32].copy_from_slice(&100_000_000_000u64.to_le_bytes());
    huge[32..40].copy_from_slice(&800_000_000_001u64.to_le_bytes());
    assert_eq!(SimilarityIndex::read_from(huge.as_slice()).err().unwrap().kind(), io::ErrorKind::UnexpectedEof);
}

#[test]
fn incremental_writers_and_file_search_accept_legacy_and_prepared_ranks() {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let folder = std::env::temp_dir().join(format!("fvs-hoeffding-{}-{}", std::process::id(), SEQUENCE.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir(&folder).unwrap();
    let rows = Array2::from_shape_fn((7, 31), |(r, c)| ((r * 17 + c * c + r * c) % 23) as f64);
    let query = rows.row(2).to_owned();
    let index = SimilarityIndex::new(rows.clone(), SimilarityMeasure::HoeffdingD);
    let legacy_path = folder.join("legacy.fvs");
    let prepared_path = folder.join("prepared.fvs");
    std::fs::write(&legacy_path, legacy(&rows)).unwrap();
    let mut writer = SimilarityIndexWriter::create(&prepared_path, 31, SimilarityMeasure::HoeffdingD).unwrap();
    writer.add_block(rows.slice(s![..2, ..]).to_owned()).unwrap();
    writer.add_index(&SimilarityIndex::read_from(legacy(&rows.slice(s![2.., ..]).to_owned()).as_slice()).unwrap()).unwrap();
    writer.finish().unwrap();
    assert_eq!(std::fs::read(&prepared_path).unwrap(), snapshot(&index));
    for path in [&legacy_path, &prepared_path] {
        for chunk in [1, 3, 20] {
            let mut stream = StreamingTopK::new(query.clone(), 4, SimilarityMeasure::HoeffdingD, None);
            stream.add_file(path, chunk).unwrap();
            assert_eq!(stream.matches(), index.top_k(&query, 4, None));
            assert_eq!(stream.rows_seen(), rows.nrows());
            let before = stream.matches().to_vec();
            let mut corrupt = std::fs::read(path).unwrap();
            *corrupt.last_mut().unwrap() ^= 1;
            let bad = folder.join("corrupt.fvs");
            std::fs::write(&bad, corrupt).unwrap();
            assert!(stream.add_file(&bad, chunk).is_err());
            assert_eq!(stream.rows_seen(), rows.nrows());
            assert_eq!(stream.matches(), before);
        }
    }
    std::fs::remove_dir_all(folder).unwrap();
}
