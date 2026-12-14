//! Bounded-memory queries over pinned, fully validated angular snapshots.

use super::persistence::{Decoder, HAS_PLANES, MAGIC, VERSION, VERSION_WITH_PLANE_FLAGS};
use super::{CosineLshError, Table, MAX_BITS, MAX_COEFFICIENTS, MAX_PROBES_PER_TABLE, MAX_TABLES};
use crate::cosine::PreparedCosine;
use crate::index::{persistence, Corpus};
use crate::search::{retain_best, sorted_matches, validate_dimensions, validate_many_exclusions, QueryScorer, RankedMatch};
use crate::{CandidateSelection, SearchError, SearchOptions, SimilarityMatch, SimilarityMeasure};
use ndarray::{Array1, Array2, ArrayView1, Axis};
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::{File, Metadata};
use std::io::{self, Read};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(not(unix))]
use std::io::{Seek, SeekFrom};
use std::path::Path;
#[cfg(not(unix))]
use std::sync::Mutex;
use std::time::SystemTime;

const LSH_HEADER_BYTES: u64 = 48;
const CORPUS_HEADER_BYTES: u64 = 40;
const CORPUS_OFFSET: u64 = LSH_HEADER_BYTES + CORPUS_HEADER_BYTES;
const POSTING_BYTES: u64 = 16;
const VALIDATION_BYTES: usize = 64 * 1024;

#[path = "cosine_lsh_file_buckets.rs"]
mod buckets;
#[path = "cosine_lsh_file_rerank.rs"]
mod rerank;
#[path = "cosine_lsh_file_rerank_target.rs"]
mod saved_rerank;
#[path = "cosine_lsh_file_rerank_prepared.rs"]
mod prepared_rerank;
#[path = "cosine_lsh_file_append.rs"]
mod append;
#[path = "cosine_lsh_file_edits.rs"]
mod edits;
#[path = "cosine_lsh_file_queries.rs"]
mod queries;
pub use queries::CosineLshFileTopK;
#[path = "cosine_lsh_file_reranked.rs"]
mod reranked_queries;
pub use reranked_queries::CosineLshFileRerankedTopK;
use buckets::BucketUnion;

fn invalid(message: &str) -> io::Error { io::Error::new(io::ErrorKind::InvalidData, message) }
fn input(error: impl std::error::Error + Send + Sync + 'static) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, error)
}
fn allocation(error: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::OutOfMemory, error.to_string())
}

// All reads use the same pinned descriptor. Unix pread leaves the seek
// position alone, so independent queries can issue concurrent reads.
struct Source {
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: Mutex<File>,
    length: u64,
}

impl Source {
    fn new(file: File, length: u64) -> Self {
        Self {
            #[cfg(unix)]
            file,
            #[cfg(not(unix))]
            file: Mutex::new(file),
            length,
        }
    }

    #[cfg(not(unix))]
    fn locked(&self) -> io::Result<std::sync::MutexGuard<'_, File>> {
        self.file.lock().map_err(|_| invalid("LSH file lock is poisoned"))
    }

    fn metadata(&self) -> io::Result<Metadata> {
        #[cfg(unix)]
        { self.file.metadata() }
        #[cfg(not(unix))]
        { self.locked()?.metadata() }
    }

    fn read_at(&self, offset: u64, output: &mut [u8]) -> io::Result<usize> {
        #[cfg(unix)]
        { self.file.read_at(output, offset) }
        #[cfg(not(unix))]
        {
            let mut file = self.locked()?;
            file.seek(SeekFrom::Start(offset))?;
            file.read(output)
        }
    }

    fn read_exact_at(&self, offset: u64, output: &mut [u8]) -> io::Result<()> {
        offset.checked_add(output.len() as u64)
            .filter(|&end| end <= self.length)
            .ok_or_else(|| invalid("LSH read offset is outside the validated snapshot"))?;
        Cursor { source: self, position: offset }.read_exact(output)
    }
}

struct Cursor<'a> { source: &'a Source, position: u64 }

impl Read for Cursor<'_> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let count = self.source.read_at(self.position, output)?;
        self.position = self.position.checked_add(count as u64)
            .ok_or_else(|| invalid("LSH read offset overflows"))?;
        Ok(count)
    }
}

struct Identity {
    modified: Option<SystemTime>,
    header: [u8; CORPUS_OFFSET as usize],
    corpus_checksum_offset: u64,
    corpus_checksum: [u8; 8],
    checksum: [u8; 8],
}

impl Identity {
    fn check(&self, source: &Source) -> io::Result<()> {
        let metadata = source.metadata()?;
        if metadata.len() != source.length || metadata.modified().ok() != self.modified {
            return Err(invalid("LSH snapshot changed after opening"));
        }
        let mut header = [0; CORPUS_OFFSET as usize];
        let mut corpus_checksum = [0; 8];
        let mut checksum = [0; 8];
        source.read_exact_at(0, &mut header)?;
        source.read_exact_at(self.corpus_checksum_offset, &mut corpus_checksum)?;
        source.read_exact_at(source.length - 8, &mut checksum)?;
        if header != self.header || corpus_checksum != self.corpus_checksum || checksum != self.checksum {
            return Err(invalid("LSH snapshot header or checksum changed after opening"));
        }
        Ok(())
    }
}

struct FileTable {
    // Reuse the same exact signature/probe arithmetic; postings remain on disk.
    angular: Table,
    postings_offset: u64,
}

// Coalesce physically adjacent rows into a bounded read. Only requested rows
// enter the buffer, even when metadata filters leave gaps in a dense bucket.
struct RowBuffer {
    row_bytes: usize,
    bytes: Vec<u8>,
    values: Vec<f64>,
}

impl RowBuffer {
    fn new(dimensions: usize) -> io::Result<Self> {
        let length = dimensions.checked_add(1).and_then(|n| n.checked_mul(8))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| invalid("LSH row size overflows"))?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(length).map_err(allocation)?;
        bytes.resize(length, 0);
        let mut values = Vec::new();
        values.try_reserve_exact(dimensions).map_err(allocation)?;
        values.resize(dimensions, 0.0);
        Ok(Self { row_bytes: length, bytes, values })
    }

    fn max_run(&self) -> usize {
        (VALIDATION_BYTES / self.row_bytes).max(1)
    }

    fn read_run(&mut self, source: &Source, first: usize, count: usize) -> io::Result<()> {
        debug_assert!(count > 0 && count <= self.max_run());
        let length = count * self.row_bytes;
        if self.bytes.len() < length {
            self.bytes.try_reserve_exact(length - self.bytes.len()).map_err(allocation)?;
            self.bytes.resize(length, 0);
        }
        let offset = (first as u64).checked_mul(self.row_bytes as u64)
            .and_then(|bytes| CORPUS_OFFSET.checked_add(bytes))
            .ok_or_else(|| invalid("LSH corpus row offset overflows"))?;
        source.read_exact_at(offset, &mut self.bytes[..length])
    }

    fn decode(&mut self, position: usize) -> io::Result<f64> {
        let start = position * self.row_bytes;
        let row = &self.bytes[start..start + self.row_bytes];
        let norm = f64::from_bits(u64::from_le_bytes(row[..8].try_into().expect("norm bytes")));
        for (value, bytes) in self.values.iter_mut().zip(row[8..].chunks_exact(8)) {
            *value = f64::from_bits(u64::from_le_bytes(bytes.try_into().expect("coordinate bytes")));
        }
        persistence::validate_prepared(SimilarityMeasure::CosineSimilarity, &self.values, norm)?;
        Ok(norm)
    }

    fn decode_posting(&mut self, position: usize) -> io::Result<f64> {
        let norm = self.decode(position)?;
        if norm.is_nan() {
            return Err(invalid("LSH posting refers to an undefined corpus row"));
        }
        Ok(norm)
    }

    fn validate_postings(&mut self, source: &Source, table: &Table, signature: u64,
                         start: usize, count: usize) -> io::Result<()> {
        self.read_run(source, start, count)?;
        for position in 0..count {
            self.decode_posting(position)?;
            if table.signature(ArrayView1::from(self.values.as_slice()), |_, _| {}) != signature {
                return Err(invalid("LSH posting signature does not match its corpus row"));
            }
        }
        Ok(())
    }
}

/// Reusable cosine ANN queries with embeddings and bucket postings kept on disk.
///
/// [`Self::open`] accepts the same version 1/2 snapshots as
/// [`super::CosineLshIndex::load`]. It validates the complete embedded corpus,
/// actual planes, each posting's signature, both checksums, and exact EOF before
/// returning. Validation scans the file and verifies every posting against its
/// saved row, coalescing adjacent row IDs into bounded reads. This costs
/// O(tables * bits * dimensions * valid rows) work and at most one row read per
/// posting. Reuse the opened object across queries to amortize this cost. No corpus-sized row map or bitmap is built.
///
/// Only actual hyperplanes, table offsets and a pinned file handle persist in
/// memory. Each active query uses a bounded posting-page cache, one decoded
/// candidate row, a streaming union of probed buckets, and a top-k heap. With
/// T tables, B bits, D dimensions, P probes and k matches, memory is
/// O(T * B * D + active workers * (T * P + D + k)), plus returned batch results.
/// Duplicate candidate IDs are scored once. Sparse metadata selections search
/// the smaller side of each bucket intersection. No complete angular shortlist
/// or query-by-corpus score matrix is constructed.
///
/// Keep the opened file's contents unchanged for this object's lifetime.
/// Replacing or unlinking its path is safe: the original descriptor stays pinned.
/// Length, modification time, and saved header/checksum tokens are checked before
/// and after every query call, and malformed touched records fail. These guards
/// detect ordinary in-place changes; they do not guarantee detection of writes
/// that deliberately preserve metadata and tokens. Queries do not rescan the
/// entire checksum. Concurrent reads are supported; no unsafe mmap is used.
pub struct CosineLshFileIndex {
    source: Source,
    identity: Identity,
    tables: Vec<FileTable>,
    rows: usize,
    dimensions: usize,
    valid_rows: usize,
    bits: usize,
    seed: u64,
}

impl CosineLshFileIndex {
    /// Open and fully validate a saved angular index with bounded working memory.
    /// The source is opened once and remains pinned until this object is dropped.
    /// Unknown formats, inconsistent lengths, malformed prepared rows/planes,
    /// duplicate, missing or incorrect postings, checksum failures and trailing
    /// bytes are rejected before an object is returned.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        let metadata = file.metadata()?;
        let source = Source::new(file, metadata.len());
        let mut header = [0; CORPUS_OFFSET as usize];
        source.read_exact_at(0, &mut header)?;
        let mut reader = Decoder::new(Cursor { source: &source, position: 0 });
        if &reader.read_array::<8>()? != MAGIC { return Err(invalid("invalid LSH index magic")); }
        let version = u32::from_le_bytes(reader.read_array()?);
        if version != VERSION && version != VERSION_WITH_PLANE_FLAGS {
            return Err(invalid("unsupported LSH index format version"));
        }
        let flags = u32::from_le_bytes(reader.read_array()?);
        if (version == VERSION && flags != 0) || flags & !HAS_PLANES != 0 {
            return Err(invalid("invalid LSH index reserved flags"));
        }
        let tables = usize::try_from(reader.number()?).map_err(|_| invalid("LSH table count overflows"))?;
        let bits = usize::try_from(reader.number()?).map_err(|_| invalid("LSH bit count overflows"))?;
        if !(1..=MAX_TABLES).contains(&tables) || !(1..=MAX_BITS).contains(&bits) {
            return Err(invalid("invalid LSH table or bit count"));
        }
        let seed = reader.number()?;
        let corpus_bytes = reader.number()?;
        if corpus_bytes < CORPUS_HEADER_BYTES + 8 {
            return Err(invalid("invalid LSH corpus payload length"));
        }
        let corpus_end = LSH_HEADER_BYTES.checked_add(corpus_bytes)
            .filter(|&end| end <= source.length.saturating_sub(8))
            .ok_or_else(|| invalid("LSH corpus payload exceeds the file"))?;
        let mut corpus_checksum = [0; 8];
        let mut checksum = [0; 8];
        source.read_exact_at(corpus_end - 8, &mut corpus_checksum)?;
        source.read_exact_at(source.length - 8, &mut checksum)?;
        let identity = Identity { modified: metadata.modified().ok(), header,
            corpus_checksum_offset: corpus_end - 8, corpus_checksum, checksum };
        let (rows, dimensions, valid_rows) = {
            let mut bounded = (&mut reader).take(corpus_bytes);
            let mut snapshot = persistence::SnapshotReader::new(&mut bounded)?;
            if snapshot.measure() != SimilarityMeasure::CosineSimilarity {
                return Err(invalid("LSH snapshot requires a prepared cosine corpus"));
            }
            // SnapshotReader requires cosine's v1 prepared storage tag=1
            // and rejects raw/other representations. Its validated fixed
            // norm+coordinates layout is essential to positioned row reads.
            let (rows, dimensions) = (snapshot.len(), snapshot.dimensions());
            if dimensions > MAX_COEFFICIENTS / (tables * bits) {
                return Err(invalid("LSH snapshot has too many hyperplane coefficients"));
            }
            let expected_bytes = (dimensions as u64).checked_add(1)
                .and_then(|n| n.checked_mul(8)).and_then(|n| n.checked_mul(rows as u64))
                .and_then(|n| n.checked_add(CORPUS_HEADER_BYTES + 8))
                .ok_or_else(|| invalid("LSH corpus extent overflows"))?;
            if corpus_bytes != expected_bytes {
                return Err(invalid("LSH corpus payload length does not match its shape"));
            }
            let block_rows = (VALIDATION_BYTES / (8 * (dimensions + 1))).max(1);
            let mut valid_rows = 0;
            while snapshot.remaining_rows() != 0 {
                let block = snapshot.read_chunk(block_rows)?;
                let Corpus::Coordinates { prepared_norms: Some(norms), .. } = block.corpus.as_ref()
                    else { unreachable!("cosine snapshot chunks have prepared norms") };
                valid_rows += norms.iter().filter(|&&norm| norm.is_finite() && norm > 0.0).count();
            }
            snapshot.finish()?;
            if bounded.limit() != 0 {
                return Err(invalid("unused LSH corpus payload bytes"));
            }
            (rows, dimensions, valid_rows)
        };
        let has_planes = if version == VERSION { valid_rows != 0 } else { flags & HAS_PLANES != 0 };
        if (valid_rows != 0 && !has_planes) || (has_planes && dimensions == 0) {
            return Err(invalid("LSH plane flags do not match the corpus shape"));
        }
        let plane_count = if has_planes { bits * dimensions } else { 0 };
        let plane_bytes = (plane_count as u64).checked_mul(8)
            .ok_or_else(|| invalid("LSH plane extent overflows"))?;
        let table_bytes = (valid_rows as u64).checked_mul(POSTING_BYTES)
            .and_then(|n| n.checked_add(plane_bytes))
            .ok_or_else(|| invalid("LSH table extent overflows"))?;
        let expected_length = table_bytes.checked_mul(tables as u64)
            .and_then(|n| n.checked_add(corpus_end)).and_then(|n| n.checked_add(8))
            .ok_or_else(|| invalid("LSH snapshot extent overflows"))?;
        if expected_length != source.length {
            return Err(invalid("LSH table lengths do not match the file size"));
        }
        let mut restored = Vec::new();
        let mut row_buffer = (valid_rows != 0).then(|| RowBuffer::new(dimensions)).transpose()?;
        for table_number in 0..tables {
            let planes = reader.planes(plane_count)?;
            if plane_count != 0 {
                for plane in planes.chunks_exact(dimensions) {
                    let squared_norm: f64 = plane.iter().map(|&value| value * value).sum();
                    let tolerance = 8.0 * f64::EPSILON * dimensions as f64;
                    if (squared_norm - 1.0).abs() > tolerance {
                        return Err(invalid("LSH hyperplane is not unit length"));
                    }
                }
            }
            let angular = Table { planes, postings: Vec::new() };
            let postings_offset = corpus_end + table_number as u64 * table_bytes + plane_bytes;
            let mut previous = None;
            let mut run_length = 0;
            for _ in 0..valid_rows {
                let signature = reader.number()?;
                let row = usize::try_from(reader.number()?).map_err(|_| invalid("LSH posting row overflows"))?;
                if row >= rows { return Err(invalid("LSH posting row is out of bounds")); }
                let posting = (signature, row);
                if previous.is_some_and(|last| last >= posting) {
                    return Err(invalid("LSH postings are not strictly ordered"));
                }
                let row_buffer = row_buffer.as_mut().expect("valid postings have a row buffer");
                if let Some((key, last)) = previous {
                    if signature != key || row != last + 1 || run_length == row_buffer.max_run() {
                        row_buffer.validate_postings(&source, &angular, key, last + 1 - run_length, run_length)?;
                        run_length = 0;
                    }
                }
                run_length += 1;
                previous = Some(posting);
            }
            if let Some((key, last)) = previous {
                row_buffer.as_mut().expect("valid postings have a row buffer")
                    .validate_postings(&source, &angular, key, last + 1 - run_length, run_length)?;
            }
            // Each valid row has exactly one signature. Strict pair ordering
            // plus recomputation and the valid-row count proves full coverage
            // without an N-row seen bitmap or storing the posting arrays.
            restored.try_reserve(1).map_err(allocation)?;
            restored.push(FileTable { angular, postings_offset });
        }
        reader.finish()?;
        identity.check(&source)?;
        Ok(Self { source, identity, tables: restored, rows, dimensions, valid_rows, bits, seed })
    }

    pub fn len(&self) -> usize { self.rows }
    pub fn is_empty(&self) -> bool { self.rows == 0 }
    pub fn dimensions(&self) -> usize { self.dimensions }
    pub fn tables(&self) -> usize { self.tables.len() }
    pub fn bits(&self) -> usize { self.bits }
    pub fn seed(&self) -> u64 { self.seed }
    pub fn max_probes_per_table(&self) -> usize {
        1_usize.checked_shl(self.bits as u32).unwrap_or(usize::MAX).min(MAX_PROBES_PER_TABLE)
    }

    pub(crate) fn check_source(&self) -> io::Result<()> {
        self.identity.check(&self.source)
    }

    fn validate_query(&self, dimensions: usize, probes: usize) -> io::Result<()> {
        validate_dimensions(dimensions, self.dimensions).map_err(input)?;
        let maximum = self.max_probes_per_table();
        if probes == 0 || probes > maximum {
            return Err(input(CosineLshError::InvalidProbeCount { probes, maximum }));
        }
        Ok(())
    }

    /// Return the sorted, unique corpus IDs in the probed buckets. This reads
    /// postings from the pinned index without reading or scoring candidate
    /// vectors. An undefined query yields an empty selection. Output storage
    /// is proportional to the number of retrieved IDs.
    pub fn candidates(&self, query: &Array1<f64>, probes_per_table: usize) -> io::Result<CandidateSelection> {
        self.validate_query(query.len(), probes_per_table)?;
        self.check_source()?;
        let selected = self.candidates_for_row(query.view(), probes_per_table)?;
        self.check_source()?;
        Ok(selected)
    }

    /// Retrieve a selection for each query in input order. Limit the input
    /// batch when the combined shortlists are large. The complete batch is
    /// returned only after all posting reads and the source check succeed.
    pub fn candidates_many(
        &self, queries: &Array2<f64>, probes_per_table: usize,
    ) -> io::Result<Vec<CandidateSelection>> {
        self.validate_query(queries.ncols(), probes_per_table)?;
        self.check_source()?;
        let selections = queries.axis_iter(Axis(0)).into_par_iter()
            .map(|row| self.candidates_for_row(row, probes_per_table))
            .collect::<io::Result<Vec<_>>>()?;
        self.check_source()?;
        Ok(selections)
    }

    fn candidates_for_row(&self, query: ArrayView1<'_, f64>, probes: usize) -> io::Result<CandidateSelection> {
        let mut ids = Vec::new();
        if self.valid_rows != 0 {
            let scorer = QueryScorer::from_owned(query.to_owned(), SimilarityMeasure::CosineSimilarity, None);
            if let Some(scaled) = scorer.cosine_coordinates() {
                let mut postings = BucketUnion::new(self, scaled, probes, SearchOptions::default(), None)?;
                while let Some(row) = postings.next_row()? {
                    ids.try_reserve(1).map_err(allocation)?;
                    ids.push(row);
                }
            }
        }
        CandidateSelection::new(self.len(), ids).map_err(input)
    }

    /// Rank retrieved original rows by their exact saved cosine scores.
    /// Probe ordering, inclusive minimum scores, exclusions, ties, and score
    /// bits match an in-memory load of the same snapshot. A larger probe budget
    /// increases coverage; exhausting every bucket (bits <= 16) recovers exact
    /// cosine results. Invalid queries have no candidates. Arguments and source
    /// identity are checked even for zero k or an empty corpus.
    pub fn top_k(
        &self, query: &Array1<f64>, k: usize, probes_per_table: usize,
        min_score: Option<f64>, exclude_index: Option<usize>,
    ) -> io::Result<Vec<SimilarityMatch>> {
        self.top_k_filtered(query, k, probes_per_table,
            SearchOptions { selection: None, min_score, exclude_index })
    }

    /// Intersect angular candidates with original-row metadata before ranking.
    /// Selection corpus length and exclusions refer to the complete saved
    /// corpus. Unselected rows are not fetched or scored. File and I/O failures
    /// discard the entire result; input errors report InvalidInput.
    pub fn top_k_filtered(
        &self, query: &Array1<f64>, k: usize, probes_per_table: usize,
        options: SearchOptions<'_>,
    ) -> io::Result<Vec<SimilarityMatch>> {
        self.validate_query(query.len(), probes_per_table)?;
        options.validate(self.rows).map_err(input)?;
        let scorer = QueryScorer::new(query, SimilarityMeasure::CosineSimilarity, None);
        self.top_k_cosine_scorer(&scorer, k, probes_per_table, options, None)
    }

    /// Rank each query in logical order without loading the saved corpus.
    /// Queries run in parallel with independent bounded I/O caches and ranking
    /// heaps. Optional per-query exclusions refer to original saved row IDs.
    /// All schemas and exclusion counts are checked before work begins.
    pub fn top_k_many(
        &self, queries: &Array2<f64>, k: usize, probes_per_table: usize,
        min_score: Option<f64>, exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<Vec<Vec<SimilarityMatch>>> {
        self.top_k_many_filtered(queries, k, probes_per_table,
            SearchOptions { selection: None, min_score, exclude_index: None }, exclude_indices)
    }

    /// Rank a batch with shared metadata filters and additional query exclusions.
    /// Both exclusions combine before scoring, and the finite minimum is
    /// inclusive. No partial batch is returned if any I/O/source check fails.
    pub fn top_k_many_filtered(
        &self, queries: &Array2<f64>, k: usize, probes_per_table: usize,
        options: SearchOptions<'_>, exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<Vec<Vec<SimilarityMatch>>> {
        self.validate_query(queries.ncols(), probes_per_table)?;
        options.validate(self.rows).map_err(input)?;
        validate_many_exclusions(exclude_indices, queries.nrows(), self.rows).map_err(input)?;
        self.check_source()?;
        let matches = queries.axis_iter(Axis(0)).into_par_iter().enumerate()
            .map(|(row, query)| self.rank_row(query, k, probes_per_table, options,
                exclude_indices.and_then(|ids| ids[row])))
            .collect::<io::Result<Vec<_>>>()?;
        self.check_source()?;
        Ok(matches)
    }

    /// Rank every query using its own original-row filter and inclusive minimum.
    /// Every option and exclusion is validated before scoring, including empty
    /// selections, empty query batches and zero-k calls.
    pub fn top_k_many_with_options(
        &self, queries: &Array2<f64>, k: usize, probes_per_table: usize,
        options: &[SearchOptions<'_>], exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<Vec<Vec<SimilarityMatch>>> {
        self.validate_query(queries.ncols(), probes_per_table)?;
        if options.len() != queries.nrows() {
            return Err(input(SearchError::QueryOptionsCountMismatch {
                expected: queries.nrows(), actual: options.len(),
            }));
        }
        for option in options { option.validate(self.rows).map_err(input)?; }
        validate_many_exclusions(exclude_indices, queries.nrows(), self.rows).map_err(input)?;
        self.check_source()?;
        let matches = options.par_iter().enumerate().map(|(row, &option)| {
            self.rank_row(queries.row(row), k, probes_per_table, option,
                exclude_indices.and_then(|ids| ids[row]))
        }).collect::<io::Result<Vec<_>>>()?;
        self.check_source()?;
        Ok(matches)
    }

    /// Compute approximate cosine graph rows from a half-open range of stored query IDs.
    ///
    /// Each row probes the whole pinned corpus and excludes its own ID. Undefined
    /// and removed rows yield empty lists. Retrieved pairs use the lower original
    /// ID first, preserving exact pairwise score bits and inclusive thresholds.
    /// Range partitions reproduce the corresponding in-memory graph rows. Each
    /// worker holds one query row, bounded candidate buffers and its ranking heap.
    /// The returned lists require up to `rows.len() * min(k, self.len() - 1)` matches.
    pub fn pairwise_top_k_rows(
        &self, k: usize, probes_per_table: usize, min_score: Option<f64>,
        rows: std::ops::Range<usize>,
    ) -> io::Result<Vec<Vec<SimilarityMatch>>> {
        self.validate_query(self.dimensions, probes_per_table)?;
        let options = SearchOptions { min_score, ..SearchOptions::default() };
        options.validate(self.rows).map_err(input)?;
        if rows.start > rows.end || rows.end > self.rows {
            return Err(input(CosineLshError::InvalidRowRange {
                start: rows.start, stop: rows.end, rows: self.rows,
            }));
        }
        self.check_source()?;
        let k = k.min(self.valid_rows.saturating_sub(1));
        let matches = if k == 0 {
            vec![Vec::new(); rows.len()]
        } else {
            rows.into_par_iter().map(|query_id| {
                let mut query = RowBuffer::new(self.dimensions)?;
                query.read_run(&self.source, query_id, 1)?;
                let norm = query.decode(0)?;
                let coordinates = ArrayView1::from(query.values.as_slice());
                let Some(prepared) = PreparedCosine::from_prepared(coordinates, norm)
                    else { return Ok(Vec::new()); };
                self.rank_candidates(coordinates, k, probes_per_table, options, Some(query_id),
                    |candidate_id, values, candidate_norm| {
                        if candidate_id < query_id {
                            // The order of the two norm divisions affects rounding.
                            let lower = PreparedCosine::from_prepared(ArrayView1::from(values), candidate_norm)
                                .expect("postings contain only validated finite positive norms");
                            lower.score_prepared(query.values.iter().copied(), norm)
                        } else {
                            prepared.score_prepared(values.iter().copied(), candidate_norm)
                        }
                    })
            }).collect::<io::Result<Vec<_>>>()?
        };
        self.check_source()?;
        Ok(matches)
    }

    // Callers establish cosine metric and dimensions even for undefined
    // cached queries. This entry point reuses that preparation and performs
    // its own probe/filter/exclusion and pinned-source checks, so streaming
    // accumulators can stage matches transactionally without raw queries.
    pub(crate) fn top_k_cosine_scorer(
        &self, scorer: &QueryScorer<'_>, k: usize, probes: usize,
        options: SearchOptions<'_>, query_exclusion: Option<usize>,
    ) -> io::Result<Vec<SimilarityMatch>> {
        let dimensions = scorer.cosine_coordinates().map_or(self.dimensions, |row| row.len());
        self.validate_query(dimensions, probes)?;
        options.validate(self.rows).map_err(input)?;
        validate_many_exclusions(Some(&[query_exclusion]), 1, self.rows).map_err(input)?;
        self.check_source()?;
        let matches = self.rank_scorer(scorer, k, probes, options, query_exclusion)?;
        self.check_source()?;
        Ok(matches)
    }

    fn rank_row(
        &self, query: ArrayView1<'_, f64>, k: usize, probes: usize,
        options: SearchOptions<'_>, query_exclusion: Option<usize>,
    ) -> io::Result<Vec<SimilarityMatch>> {
        if k == 0 || self.valid_rows == 0 || options.candidate_count(self.rows) == 0 {
            return Ok(Vec::new());
        }
        let scorer = QueryScorer::from_owned(query.to_owned(), SimilarityMeasure::CosineSimilarity, None);
        self.rank_scorer(&scorer, k, probes, options, query_exclusion)
    }

    /// Caller checks probe/option validity and brackets staged work with
    /// check_source so a failed read or identity check discards the batch.
    pub(crate) fn rank_scorer(
        &self, scorer: &QueryScorer<'_>, k: usize, probes: usize,
        options: SearchOptions<'_>, query_exclusion: Option<usize>,
    ) -> io::Result<Vec<SimilarityMatch>> {
        let k = k.min(options.candidate_count(self.rows));
        if k == 0 || self.valid_rows == 0 { return Ok(Vec::new()); }
        let Some(query) = scorer.cosine_coordinates() else { return Ok(Vec::new()); };
        self.rank_candidates(query, k, probes, options, query_exclusion, |index, values, norm| {
            scorer.score(index, ArrayView1::from(values), Some(norm))
        })
    }

    fn rank_candidates(
        &self, query: ArrayView1<'_, f64>, k: usize, probes: usize,
        options: SearchOptions<'_>, query_exclusion: Option<usize>,
        score_pair: impl Fn(usize, &[f64], f64) -> f64,
    ) -> io::Result<Vec<SimilarityMatch>> {
        let mut candidates = BucketUnion::new(self, query, probes, options, query_exclusion)?;
        let Some(mut first) = candidates.next_row()? else { return Ok(Vec::new()); };
        let mut row = RowBuffer::new(self.dimensions)?;
        let mut best = BinaryHeap::new();
        loop {
            let mut count = 1;
            let mut next = candidates.next_row()?;
            while count < row.max_run() && next == Some(first + count) {
                count += 1;
                next = candidates.next_row()?;
            }
            row.read_run(&self.source, first, count)?;
            for position in 0..count {
                let index = first + position;
                let norm = row.decode_posting(position)?;
                let score = score_pair(index, &row.values, norm);
                retain_score(&mut best, k, options.min_score, index, score)?;
            }
            let Some(start) = next else { break; };
            first = start;
        }
        Ok(sorted_matches(best))
    }
}

fn retain_score(
    best: &mut BinaryHeap<RankedMatch>, k: usize, minimum: Option<f64>, index: usize, score: f64,
) -> io::Result<()> {
    if score.is_finite() && minimum.map_or(true, |threshold| score >= threshold) {
        if best.len() < k { best.try_reserve(1).map_err(allocation)?; }
        retain_best(best, RankedMatch(SimilarityMatch { index, score }), k);
    }
    Ok(())
}
