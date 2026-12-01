use fast_vector_similarity::{
    SimilarityIndex, SimilarityIndexReader, SimilarityIndexWriter, SimilarityMeasure,
    StreamingTopKMany,
};
use ndarray::{array, s, Array2};
use std::cell::Cell;
use std::fs;
use std::io::{self, Cursor, Read};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fvs-index-reader-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf { self.0.join(name) }
}

impl Drop for TestDir {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn bytes(index: &SimilarityIndex) -> Vec<u8> {
    let mut bytes = Vec::new();
    index.write_to(&mut bytes).unwrap();
    bytes
}

fn fixture(rows: usize, dimensions: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, dimensions), |(r, c)| match r {
        1 => 3.0,
        6 if c == dimensions - 1 => f64::NAN,
        _ => ((c * c + (r + 3) * c + r * 11) % 29) as f64 - 14.0,
    })
}

fn checksum(bytes: &mut [u8]) {
    let end = bytes.len() - 8;
    let checksum = bytes[..end].iter().fold(0xcbf29ce484222325u64, |hash, &byte| {
        (hash ^ byte as u64).wrapping_mul(0x100000001b3)
    });
    bytes[end..].copy_from_slice(&checksum.to_le_bytes());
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

#[test]
fn chunks_preserve_prepared_bytes_and_enable_bounded_query_search_for_every_metric() {
    let directory = TestDir::new();
    let query_path = directory.path("queries.fvs");
    let candidate_path = directory.path("candidates.fvs");
    let copy_path = directory.path("copy.fvs");
    let queries = fixture(8, 31).slice_move(s![..;-1, ..;-1]);
    let candidates = fixture(11, 31);
    for measure in SimilarityMeasure::ALL {
        let source = SimilarityIndex::new(queries.clone(), measure);
        let target = SimilarityIndex::new(candidates.clone(), measure);
        source.save(&query_path).unwrap();
        target.save(&candidate_path).unwrap();
        let expected = target.top_k_index(&source, 5, Some(817)).unwrap();
        for chunk_rows in [1, 3, 100] {
            let mut reader = SimilarityIndexReader::open(&query_path, chunk_rows).unwrap();
            assert_eq!((reader.total_rows(), reader.dimensions(), reader.measure(), reader.chunk_rows()), (8, 31, measure, chunk_rows));
            assert_eq!(reader.rows_read(), 0);
            assert!(!reader.is_closed());
            assert!(!reader.is_validated());
            assert_eq!(reader.size_hint(), (0, None));
            let mut writer = SimilarityIndexWriter::create(&copy_path, 31, measure).unwrap();
            let mut seen = 0;
            while let Some(chunk) = reader.next() {
                let (offset, index) = chunk.unwrap();
                assert_eq!(offset, seen);
                assert!(index.len() <= chunk_rows);
                assert_eq!(index.measure(), measure);
                assert_eq!(index.dimensions(), 31);
                seen += index.len();
                assert_eq!(reader.rows_read(), seen);
                assert_eq!(reader.is_validated(), seen == reader.total_rows());
                let raw_chunk = queries.slice(s![offset..seen, ..]).to_owned();
                assert_eq!(bytes(&index), bytes(&SimilarityIndex::new(raw_chunk, measure)));
                writer.add_index(&index).unwrap();
                let mut search = StreamingTopKMany::from_index(&index, 5, Some(817));
                drop(index);
                search.add_file(&candidate_path, 2).unwrap();
                assert_eq!(search.matches(), &expected[offset..seen]);
            }
            assert_eq!(seen, source.len());
            assert!(reader.is_closed() && reader.is_validated());
            reader.finish().unwrap();
            writer.finish().unwrap();
            assert_eq!(fs::read(&copy_path).unwrap(), bytes(&source));
        }
    }
}

#[test]
fn query_offsets_preserve_global_self_exclusions_and_sampled_candidate_streams() {
    let directory = TestDir::new();
    let path = directory.path("corpus.fvs");
    let rows = fixture(6, 1031);
    let self_ids: Vec<_> = (0..rows.nrows()).map(Some).collect();
    for measure in [SimilarityMeasure::ApproximateDistanceCorrelation, SimilarityMeasure::JensenShannonDependencyMeasure] {
        let whole = SimilarityIndex::new(rows.clone(), measure);
        whole.save(&path).unwrap();
        let expected = whole.top_k_index_filtered(&whole, 4, Some(u64::MAX), Default::default(), Some(&self_ids)).unwrap();
        for query_chunk in [1, 4] {
            let mut reader = SimilarityIndexReader::open(&path, query_chunk).unwrap();
            while let Some(chunk) = reader.next() {
                let (offset, queries) = chunk.unwrap();
                let excluded: Vec<_> = (offset..offset + queries.len()).map(Some).collect();
                let mut search = StreamingTopKMany::from_index(&queries, 4, Some(u64::MAX));
                search.add_file_filtered(&path, 2, Default::default(), Some(&excluded)).unwrap();
                assert_eq!(search.matches(), &expected[offset..offset + queries.len()]);
            }
            assert!(reader.is_validated());
        }
    }
}

#[test]
fn legacy_hoeffding_and_empty_shapes_keep_row_offsets_and_schema() {
    for shape in [(0, 0), (0, 31), (5, 0), (5, 1), (5, 6)] {
        let rows = fixture(shape.0, shape.1);
        let saved = legacy_hoeffding(&rows);
        let mut reader = SimilarityIndexReader::new(saved.as_slice(), 2).unwrap();
        assert_eq!((reader.total_rows(), reader.dimensions()), shape);
        let mut count = 0;
        while let Some(chunk) = reader.next() {
            let (offset, index) = chunk.unwrap();
            assert_eq!(offset, count);
            count += index.len();
            let expected = SimilarityIndex::new(rows.slice(s![offset..count, ..]).to_owned(), SimilarityMeasure::HoeffdingD);
            assert_eq!(bytes(&index), bytes(&expected));
        }
        assert_eq!(count, shape.0);
        assert!(reader.is_validated());
    }
    for measure in SimilarityMeasure::ALL {
        let saved = bytes(&SimilarityIndex::new(Array2::zeros((0, 13)), measure));
        let mut reader = SimilarityIndexReader::new(saved.as_slice(), 1).unwrap();
        assert!(!reader.is_validated());
        assert!(reader.next().is_none());
        assert!(reader.is_validated() && reader.is_closed());
        assert_eq!(reader.dimensions(), 13);
        assert!(reader.next().is_none());
    }
}

#[test]
fn final_chunk_is_withheld_on_corruption_and_read_errors_fuse_once() {
    let original = bytes(&SimilarityIndex::new(fixture(3, 6), SimilarityMeasure::HoeffdingD));
    let mut cases = Vec::new();
    let mut checksum_error = original.clone();
    *checksum_error.last_mut().unwrap() ^= 1;
    cases.push(checksum_error);
    cases.push(original[..original.len() - 3].to_vec());
    let mut trailer = original.clone();
    trailer.push(1);
    cases.push(trailer);
    let mut bad_rank = original.clone();
    // Semantic corruption in the final row, with a valid whole-file checksum.
    let last_row = 40 + 2 * (1 + 6 * 8);
    bad_rank[last_row + 1..last_row + 9].copy_from_slice(&0.0_f64.to_le_bytes());
    checksum(&mut bad_rank);
    cases.push(bad_rank);
    for saved in cases {
        let mut reader = SimilarityIndexReader::new(saved.as_slice(), 1).unwrap();
        assert_eq!(reader.next().unwrap().unwrap().0, 0);
        assert_eq!(reader.next().unwrap().unwrap().0, 1);
        assert!(!reader.is_validated());
        assert!(reader.next().unwrap().is_err());
        assert!(reader.is_closed());
        assert!(!reader.is_validated());
        assert!(reader.next().is_none());
        assert!(reader.next().is_none());
        assert_eq!(reader.finish().unwrap_err().kind(), io::ErrorKind::InvalidInput);
        // A single-chunk read must not return any prepared data before checksum.
        let mut one = SimilarityIndexReader::new(saved.as_slice(), usize::MAX).unwrap();
        assert!(one.next().unwrap().is_err());
        assert!(one.next().is_none());
    }
    let mut empty = bytes(&SimilarityIndex::new(Array2::zeros((0, 6)), SimilarityMeasure::CosineSimilarity));
    *empty.last_mut().unwrap() ^= 1;
    let mut reader = SimilarityIndexReader::new(empty.as_slice(), 2).unwrap();
    assert!(reader.next().unwrap().is_err());
    assert!(reader.next().is_none());
    assert!(!reader.is_validated());
}

struct ObservedReader {
    bytes: Cursor<Vec<u8>>,
    count: Rc<Cell<usize>>,
    dropped: Rc<Cell<bool>>,
    fail_after: Option<usize>,
}

impl Read for ObservedReader {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if self.fail_after.is_some_and(|limit| self.count.get() >= limit) {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "source failed"));
        }
        let length = output.len().min(3);
        let count = self.bytes.read(&mut output[..length])?;
        self.count.set(self.count.get() + count);
        Ok(count)
    }
}

impl Drop for ObservedReader {
    fn drop(&mut self) { self.dropped.set(true); }
}

fn observed(bytes: Vec<u8>, fail_after: Option<usize>) -> (ObservedReader, Rc<Cell<usize>>, Rc<Cell<bool>>) {
    let count = Rc::new(Cell::new(0));
    let dropped = Rc::new(Cell::new(false));
    (ObservedReader { bytes: Cursor::new(bytes), count: count.clone(), dropped: dropped.clone(), fail_after }, count, dropped)
}

#[test]
fn nonseekable_short_reads_finish_close_and_drop_have_distinct_lifetimes() {
    let saved = bytes(&SimilarityIndex::new(fixture(5, 31), SimilarityMeasure::NormalizedMutualInformation));
    let (source, count, dropped) = observed(saved.clone(), None);
    let mut reader = SimilarityIndexReader::new(source, 2).unwrap();
    let (_, retained) = reader.next().unwrap().unwrap();
    assert!(!dropped.get());
    reader.finish().unwrap();
    assert!(dropped.get() && reader.is_validated());
    assert_eq!(count.get(), saved.len());
    assert_eq!(reader.rows_read(), 5);
    reader.finish().unwrap();
    reader.close();
    assert!(reader.is_validated());
    assert!(reader.next().is_none());
    assert_eq!(count.get(), saved.len());
    assert_eq!(retained.len(), 2);
    assert_eq!(retained.top_k(&fixture(1, 31).row(0).to_owned(), 1, None).len(), 1);

    let (source, count, dropped) = observed(saved.clone(), None);
    let mut reader = SimilarityIndexReader::new(source, 1).unwrap();
    reader.next().unwrap().unwrap();
    let read_before_close = count.get();
    reader.close();
    reader.close();
    assert!(dropped.get() && reader.is_closed() && !reader.is_validated());
    assert!(reader.next().is_none());
    assert!(reader.finish().is_err());
    assert_eq!(count.get(), read_before_close);

    let (source, count, dropped) = observed(saved.clone(), None);
    let reader = SimilarityIndexReader::new(source, 1).unwrap();
    let before_drop = count.get();
    drop(reader);
    assert!(dropped.get());
    assert_eq!(count.get(), before_drop);

    let mut corrupt = saved.clone();
    *corrupt.last_mut().unwrap() ^= 1;
    let mut reader = SimilarityIndexReader::new(corrupt.as_slice(), 1).unwrap();
    reader.next().unwrap().unwrap();
    assert_eq!(reader.finish().unwrap_err().kind(), io::ErrorKind::InvalidData);
    assert!(reader.is_closed() && !reader.is_validated());
    assert!(reader.next().is_none());

    let raw = bytes(&SimilarityIndex::new(fixture(3, 6), SimilarityMeasure::KendallTau));
    let (source, _, dropped) = observed(raw, Some(40 + 48 + 10));
    let mut reader = SimilarityIndexReader::new(source, 1).unwrap();
    reader.next().unwrap().unwrap();
    assert_eq!(reader.next().unwrap().err().unwrap().kind(), io::ErrorKind::BrokenPipe);
    assert!(dropped.get());
    assert!(reader.next().is_none());
}

#[test]
fn bogus_header_sizes_do_not_reserve_and_zero_payload_finish_does_not_walk_rows() {
    let saved = bytes(&SimilarityIndex::new(Array2::zeros((0, 0)), SimilarityMeasure::HoeffdingD));
    let mut huge = saved.clone();
    huge[16..24].copy_from_slice(&(isize::MAX as u64).to_le_bytes());
    checksum(&mut huge);
    let mut reader = SimilarityIndexReader::new(huge.as_slice(), 2).unwrap();
    assert_eq!(reader.total_rows(), isize::MAX as usize);
    assert_eq!(reader.size_hint(), (0, None));
    let (offset, first) = reader.next().unwrap().unwrap();
    assert_eq!((offset, first.len(), first.dimensions()), (0, 2, 0));
    assert_eq!(reader.rows_read(), 2);
    reader.finish().unwrap();
    assert_eq!(reader.rows_read(), isize::MAX as usize);
    assert!(reader.is_validated());

    let mut missing = bytes(&SimilarityIndex::new(Array2::zeros((0, 1)), SimilarityMeasure::KendallTau));
    missing.truncate(40);
    let claimed_rows = (isize::MAX as u64 / 16).min(100_000_000_000);
    missing[16..24].copy_from_slice(&claimed_rows.to_le_bytes());
    missing[32..40].copy_from_slice(&(claimed_rows * 8).to_le_bytes());
    let mut reader = SimilarityIndexReader::new(missing.as_slice(), usize::MAX).unwrap();
    assert_eq!(reader.size_hint(), (0, None));
    assert_eq!(reader.next().unwrap().err().unwrap().kind(), io::ErrorKind::UnexpectedEof);
    assert!(reader.next().is_none());

    let (source, count, dropped) = observed(saved, None);
    assert_eq!(SimilarityIndexReader::new(source, 0).err().unwrap().kind(), io::ErrorKind::InvalidInput);
    assert_eq!(count.get(), 0);
    assert!(dropped.get());
    let directory = TestDir::new();
    assert_eq!(SimilarityIndexReader::open(directory.path("missing.fvs"), 0).err().unwrap().kind(), io::ErrorKind::InvalidInput);
    assert_eq!(SimilarityIndexReader::open(directory.path("missing.fvs"), 1).err().unwrap().kind(), io::ErrorKind::NotFound);
}

#[test]
fn opened_file_identity_survives_atomic_path_replacement() {
    let directory = TestDir::new();
    let path = directory.path("corpus.fvs");
    let original = SimilarityIndex::new(fixture(4, 31), SimilarityMeasure::SpearmanRho);
    original.save(&path).unwrap();
    let mut reader = SimilarityIndexReader::open(&path, 1).unwrap();
    let first = reader.next().unwrap().unwrap().1;
    let replacement = SimilarityIndex::new(array![[1.0, 0.0]], SimilarityMeasure::CosineSimilarity);
    replacement.save(&path).unwrap();
    assert_eq!(SimilarityIndex::load(&path).unwrap().len(), 1);
    let mut rows = first.len();
    for chunk in reader.by_ref() {
        let (offset, index) = chunk.unwrap();
        assert_eq!(offset, rows);
        assert_eq!(index.measure(), SimilarityMeasure::SpearmanRho);
        rows += index.len();
    }
    assert_eq!(rows, original.len());
    assert!(reader.is_validated());
    drop(reader);
    assert_eq!(first.measure(), SimilarityMeasure::SpearmanRho);
}
