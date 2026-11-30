use fast_vector_similarity::{CandidateSelection, CosineIndex, SearchOptions, SimilarityIndex, SimilarityMeasure};
use ndarray::{array, s, Array1, Array2};
use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicU64, Ordering};

fn bytes(index: &SimilarityIndex) -> Vec<u8> {
    let mut output = Vec::new();
    index.write_to(&mut output).unwrap();
    output
}

fn assert_scores(left: &[f64], right: &[f64]) {
    assert_eq!(left.len(), right.len());
    for (&left, &right) in left.iter().zip(right) {
        assert!(left.is_nan() && right.is_nan() || left.to_bits() == right.to_bits(),
                "score bits differ: {left:?} != {right:?}");
    }
}

#[test]
fn every_metric_roundtrips_scores_rankings_filters_and_seeded_many_queries() {
    let rows = Array2::from_shape_fn((9, 53), |(row, col)| ((row * 19 + col * col + col * (row + 3)) % 29) as f64);
    let queries = Array2::from_shape_fn((3, 53), |(row, col)| ((row * 7 + col * 13) % 31) as f64);
    let selection = CandidateSelection::new(rows.nrows(), [8, 0, 4, 7, 4]).unwrap();
    let options = SearchOptions { selection: Some(&selection), exclude_index: Some(4), min_score: Some(-0.1) };
    for measure in SimilarityMeasure::ALL {
        let original = SimilarityIndex::new(rows.clone(), measure);
        let saved = bytes(&original);
        let loaded = SimilarityIndex::read_from(saved.as_slice()).unwrap();
        assert_eq!((loaded.len(), loaded.dimensions(), loaded.measure()), (9, 53, measure));
        assert_eq!(saved, bytes(&loaded));
        for query in queries.rows() {
            let query = query.to_owned();
            assert_scores(&original.scores(&query, Some(42)), &loaded.scores(&query, Some(42)));
            assert_eq!(original.top_k_filtered(&query, 4, Some(42), options).unwrap(),
                       loaded.top_k_filtered(&query, 4, Some(42), options).unwrap());
        }
        assert_scores(original.scores_many(&queries, Some(19)).as_slice().unwrap(),
                      loaded.scores_many(&queries, Some(19)).as_slice().unwrap());
        assert_eq!(original.top_k_many_filtered(&queries, 7, Some(19), options, Some(&[None, Some(0), Some(8)])).unwrap(),
                   loaded.top_k_many_filtered(&queries, 7, Some(19), options, Some(&[None, Some(0), Some(8)])).unwrap());
    }
}

#[test]
fn randomized_streams_above_sampling_limit_survive_persistence() {
    let rows = Array2::from_shape_fn((4, 1207), |(r, c)| ((c * (r + 3) + c * c + r) % 37) as f64);
    let query = Array1::from_shape_fn(1207, |c| ((c * 11 + c / 19) % 41) as f64);
    for measure in [SimilarityMeasure::ApproximateDistanceCorrelation, SimilarityMeasure::JensenShannonDependencyMeasure] {
        let original = SimilarityIndex::new(rows.clone(), measure);
        let loaded = SimilarityIndex::read_from(bytes(&original).as_slice()).unwrap();
        for seed in [0, 42, u64::MAX] {
            assert_scores(&original.scores(&query, Some(seed)), &loaded.scores(&query, Some(seed)));
            assert_eq!(original.top_k(&query, 3, Some(seed)), loaded.top_k(&query, 3, Some(seed)));
        }
    }
}

#[test]
fn logical_layouts_extremes_and_undefined_rust_rows_keep_bits_and_positions() {
    let rows = array![
        [f64::MAX, f64::MAX / 2.0, -f64::MAX, 1.0, -0.0, f64::MIN_POSITIVE],
        [f64::from_bits(1), f64::from_bits(2), 0.0, -f64::from_bits(1), 0.0, 0.0],
        [0.0, -0.0, 0.0, 0.0, 0.0, 0.0],
        [3.0, 3.0, 3.0, 3.0, 3.0, 3.0],
        [f64::from_bits(0x7ff8_0000_0000_0123), 2.0, 3.0, 4.0, 5.0, 6.0],
        [1.0, 2.0, f64::INFINITY, 4.0, 5.0, 6.0],
    ];
    let query = array![1.0, 3.0, 2.0, 6.0, 4.0, 5.0];
    for measure in SimilarityMeasure::ALL {
        for corpus in [rows.clone(), rows.clone().slice_move(s![..;-1, ..;-1]), rows.t().to_owned().reversed_axes()] {
            let original = SimilarityIndex::new(corpus, measure);
            let saved = bytes(&original);
            let loaded = SimilarityIndex::read_from(saved.as_slice()).unwrap();
            assert_eq!(bytes(&loaded), saved);
            assert_scores(&original.scores(&query, Some(7)), &loaded.scores(&query, Some(7)));
            assert_eq!(original.top_k(&query, 100, Some(7)), loaded.top_k(&query, 100, Some(7)));
        }
    }
}

#[test]
fn empty_shapes_and_single_observation_rows_roundtrip_for_all_metrics() {
    for measure in SimilarityMeasure::ALL {
        for shape in [(0, 0), (0, 768), (5, 0), (5, 1)] {
            let index = SimilarityIndex::new(Array2::zeros(shape), measure);
            let loaded = SimilarityIndex::read_from(bytes(&index).as_slice()).unwrap();
            assert_eq!((loaded.len(), loaded.dimensions()), shape);
            assert_scores(&index.scores(&Array1::zeros(shape.1), Some(5)),
                          &loaded.scores(&Array1::zeros(shape.1), Some(5)));
        }
    }
}

#[test]
fn cosine_convenience_and_generic_indexes_share_one_file_format() {
    let cosine = CosineIndex::new(&array![[2.0, 0.0], [0.0, 0.0], [-2.0, 1.0]]);
    let mut saved = Vec::new();
    cosine.write_to(&mut saved).unwrap();
    let generic = SimilarityIndex::read_from(saved.as_slice()).unwrap();
    let restored = CosineIndex::read_from(bytes(&generic).as_slice()).unwrap();
    assert_scores(&cosine.scores(&array![1.0, 0.0]), &restored.scores(&array![1.0, 0.0]));
    let other = SimilarityIndex::new(array![[1.0, 2.0]], SimilarityMeasure::SpearmanRho);
    assert_eq!(CosineIndex::read_from(bytes(&other).as_slice()).err().unwrap().kind(), io::ErrorKind::InvalidData);
}

fn fix_checksum(data: &mut [u8]) {
    let end = data.len() - 8;
    let hash = data[..end].iter().fold(0xcbf29ce484222325u64, |hash, &byte| {
        (hash ^ byte as u64).wrapping_mul(0x100000001b3)
    });
    data[end..].copy_from_slice(&hash.to_le_bytes());
}

#[test]
fn truncated_changed_and_trailing_snapshots_are_rejected() {
    for measure in [SimilarityMeasure::CosineSimilarity, SimilarityMeasure::KendallTau, SimilarityMeasure::NormalizedMutualInformation] {
        let saved = bytes(&SimilarityIndex::new(array![[1.0, 2.0, 3.0], [3.0, 1.0, 2.0]], measure));
        for length in 0..saved.len() {
            assert!(SimilarityIndex::read_from(&saved[..length]).is_err(), "accepted truncated length {length}");
        }
        for offset in 0..saved.len() {
            let mut changed = saved.clone();
            changed[offset] ^= 1;
            assert!(SimilarityIndex::read_from(changed.as_slice()).is_err(), "accepted changed byte {offset}");
        }
        let mut trailing = saved;
        trailing.push(0);
        assert!(SimilarityIndex::read_from(trailing.as_slice()).is_err());
    }
}

#[test]
fn semantic_corruption_and_bogus_size_headers_fail_even_with_valid_checksums() {
    let cosine = bytes(&SimilarityIndex::new(array![[1.0, 2.0]], SimilarityMeasure::CosineSimilarity));
    for (offset, replacement) in [(8, vec![2, 0, 0, 0]), (12, vec![255]), (13, vec![0]), (14, vec![1]),
        (16, u64::MAX.to_le_bytes().to_vec()), (24, u64::MAX.to_le_bytes().to_vec()),
        (32, 0u64.to_le_bytes().to_vec()), (40, (-1.0_f64).to_le_bytes().to_vec()),
        (48, 2.0_f64.to_le_bytes().to_vec())] {
        let mut changed = cosine.clone();
        changed[offset..offset + replacement.len()].copy_from_slice(&replacement);
        fix_checksum(&mut changed);
        assert!(SimilarityIndex::read_from(changed.as_slice()).is_err());
    }
    let histogram = bytes(&SimilarityIndex::new(array![[1.0, 2.0]], SimilarityMeasure::NormalizedMutualInformation));
    for (offset, replacement) in [(40, vec![2]), (41, vec![20]), (43, 0.9_f64.to_le_bytes().to_vec())] {
        let mut changed = histogram.clone();
        changed[offset..offset + replacement.len()].copy_from_slice(&replacement);
        fix_checksum(&mut changed);
        assert!(SimilarityIndex::read_from(changed.as_slice()).is_err());
    }
    // Consistent but enormous lengths must hit EOF without reserving from them.
    let mut huge = cosine[..40].to_vec();
    huge[16..24].copy_from_slice(&1u64.to_le_bytes());
    huge[24..32].copy_from_slice(&100_000_000_000u64.to_le_bytes());
    huge[32..40].copy_from_slice(&800_000_000_008u64.to_le_bytes());
    assert_eq!(SimilarityIndex::read_from(huge.as_slice()).err().unwrap().kind(), io::ErrorKind::UnexpectedEof);
}

struct TinyReads<'a>(&'a [u8]);
impl Read for TinyReads<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let n = buffer.len().min(3);
        self.0.read(&mut buffer[..n])
    }
}

struct FailingWriter;
impl Write for FailingWriter {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> { Err(io::Error::new(io::ErrorKind::BrokenPipe, "closed")) }
    fn flush(&mut self) -> io::Result<()> { Ok(()) }
}

#[test]
fn streaming_io_accepts_short_reads_and_propagates_write_errors() {
    let original = SimilarityIndex::new(Array2::from_shape_fn((3, 1536), |(r, c)| (r + c % 23) as f64), SimilarityMeasure::NormalizedMutualInformation);
    let saved = bytes(&original);
    assert!(saved.len() < 3 * 1536 * 2, "compact histograms must not serialize raw f64 coordinates");
    let loaded = SimilarityIndex::read_from(TinyReads(&saved)).unwrap();
    assert_eq!(bytes(&loaded), saved);
    assert_eq!(original.write_to(FailingWriter).unwrap_err().kind(), io::ErrorKind::BrokenPipe);
}

#[test]
fn file_save_replaces_complete_snapshots_and_cleans_failed_temporaries() {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let folder = std::env::temp_dir().join(format!("fvs-persistence-{}-{}", std::process::id(), COUNTER.fetch_add(1, Ordering::Relaxed)));
    std::fs::create_dir(&folder).unwrap();
    let path = folder.join("corpus.fvs");
    let index = SimilarityIndex::new(array![[1.0, 2.0], [2.0, 1.0]], SimilarityMeasure::SpearmanRho);
    index.save(&path).unwrap();
    assert_eq!(bytes(&SimilarityIndex::load(&path).unwrap()), bytes(&index));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
    }
    let replacement = SimilarityIndex::new(array![[0.0, 1.0]], SimilarityMeasure::CosineSimilarity);
    replacement.save(&path).unwrap();
    assert_eq!(CosineIndex::load(&path).unwrap().len(), 1);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o640);
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        replacement.save(&path).unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
    }
    let directory = folder.join("directory");
    std::fs::create_dir(&directory).unwrap();
    assert!(replacement.save(&directory).is_err());
    let entries: Vec<_> = std::fs::read_dir(&folder).unwrap().map(|entry| entry.unwrap().file_name()).collect();
    assert_eq!(entries.len(), 2, "failed save left a temporary file");
    assert_eq!(bytes(&SimilarityIndex::load(&path).unwrap()), bytes(&replacement));
    assert!(SimilarityIndex::load(folder.join("missing")).is_err());
    std::fs::remove_dir_all(folder).unwrap();
}
