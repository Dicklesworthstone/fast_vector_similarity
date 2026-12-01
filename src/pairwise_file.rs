//! Bounded pairwise tiles over one pinned prepared-index snapshot.

use super::SnapshotReader;
use crate::{SimilarityIndex, SimilarityMeasure};
use ndarray::Array2;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::iter::FusedIterator;
use std::path::Path;
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Eq, PartialEq)]
enum State {
    Open,
    Validated,
    Closed,
    Failed,
}

// File::try_clone shares the operating-system cursor, so independent buffered
// readers cannot use it directly. Each cursor keeps its own position and moves
// the one pinned handle only while holding the lock. SnapshotReader supplies
// buffering above this adapter, avoiding a seek and lock for every scalar.
struct FileCursor {
    source: Arc<Mutex<File>>,
    position: u64,
}

impl FileCursor {
    fn new(source: &Arc<Mutex<File>>) -> Self {
        Self { source: Arc::clone(source), position: 0 }
    }
}

impl Read for FileCursor {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let mut source = self.source.lock().map_err(|_| {
            io::Error::new(io::ErrorKind::Other, "pairwise snapshot file lock is poisoned")
        })?;
        source.seek(SeekFrom::Start(self.position))?;
        let count = source.read(output)?;
        self.position = self.position.checked_add(count as u64).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "pairwise snapshot offset overflows")
        })?;
        Ok(count)
    }
}

fn validate_block_rows(block_rows: usize) -> io::Result<()> {
    if block_rows == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "block_rows must be positive"));
    }
    if block_rows.checked_mul(block_rows)
        .filter(|&values| values <= isize::MAX as usize / std::mem::size_of::<f64>())
        .is_none()
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "block_rows squared exceeds the maximum score tile size",
        ));
    }
    Ok(())
}

/// Compute pairwise score or distance tiles without loading a complete corpus.
///
/// Items are `(row_offset, column_offset, values)` in upper-triangle block-grid
/// order: `(0, 0), (0, block_rows), ..., (block_rows, block_rows), ...`.
/// Each matrix axis has at most `block_rows` entries. Diagonal tiles are
/// symmetric; their similarity diagonals contain actual self-statistics and
/// their distance diagonals are exactly positive zero. Off-diagonal tiles
/// contain every pair between their two blocks and can be transposed into the
/// corresponding lower-triangle position. Every unordered pair is scored once.
///
/// Tiles exactly preserve the existing pairwise seed, undefined-value, and
/// distance conventions. An omitted seed is drawn once when opened. The
/// iterator retains at most two prepared input blocks and one output tile,
/// plus bounded decoding buffers and per-worker metric working storage. Each
/// source block scans the candidate snapshot again, trading repeated file I/O
/// for bounded corpus memory. Retaining returned tiles retains their storage.
///
/// One open file handle pins the source even if its pathname is replaced.
/// Keep the file unchanged in place during iteration. Every completed scan,
/// including the source-row scan, must have the same validated checksum.
/// Earlier tiles remain provisional until exhaustion or successful `finish`.
/// Each candidate pass's final tile is withheld until that pass validates;
/// the final tile is withheld until all active input scans have validated.
/// Stage externally written results until complete validation succeeds.
///
/// `finish` validates unread input without computing omitted tiles. `close`
/// and Drop release the file without further reads or claiming validation.
/// An error is yielded once, releases the source, and fuses the iterator.
pub struct PairwiseFileTiles {
    source: Option<Arc<Mutex<File>>>,
    queries: Option<SnapshotReader<FileCursor>>,
    candidates: Option<SnapshotReader<FileCursor>>,
    query: Option<SimilarityIndex>,
    total_rows: usize,
    dimensions: usize,
    measure: SimilarityMeasure,
    block_rows: usize,
    distances: bool,
    seed: u64,
    next_query_offset: usize,
    row_offset: usize,
    column_offset: usize,
    validated_hash: Option<u64>,
    state: State,
}

impl PairwiseFileTiles {
    /// Open one saved prepared index and choose a bounded square tile size.
    ///
    /// Zero or overflowing tile sizes are rejected before opening the path.
    /// Header claims do not reserve input blocks or output tiles. The source
    /// may use any supported snapshot format, including legacy raw Hoeffding.
    pub fn open(
        path: impl AsRef<Path>,
        seed: Option<u64>,
        block_rows: usize,
        distances: bool,
    ) -> io::Result<Self> {
        validate_block_rows(block_rows)?;
        let source = Arc::new(Mutex::new(File::open(path)?));
        let queries = SnapshotReader::new(FileCursor::new(&source))?;
        Ok(Self {
            total_rows: queries.len(),
            dimensions: queries.dimensions(),
            measure: queries.measure(),
            source: Some(source),
            queries: Some(queries),
            candidates: None,
            query: None,
            block_rows,
            distances,
            seed: seed.unwrap_or_else(rand::random),
            next_query_offset: 0,
            row_offset: 0,
            column_offset: 0,
            validated_hash: None,
            state: State::Open,
        })
    }

    /// Declared source rows; this metadata does not certify payload validity.
    pub fn total_rows(&self) -> usize { self.total_rows }

    pub fn dimensions(&self) -> usize { self.dimensions }

    pub fn measure(&self) -> SimilarityMeasure { self.measure }

    pub fn block_rows(&self) -> usize { self.block_rows }

    pub fn is_distances(&self) -> bool { self.distances }

    pub fn is_closed(&self) -> bool { self.state != State::Open }

    /// Whether all active scans finished with matching validated checksums.
    /// Finishing early validates input without computing the remaining tiles.
    pub fn is_validated(&self) -> bool { self.state == State::Validated }

    /// Validate unread source data without scoring any omitted pairs.
    ///
    /// Active scans are drained one bounded block at a time. Raw and Hoeffding
    /// zero-width shapes skip their payload-free rows without a row loop.
    /// Success closes the file and is idempotent. Finishing an early-closed or
    /// failed iterator returns InvalidInput.
    pub fn finish(&mut self) -> io::Result<()> {
        match self.state {
            State::Validated => return Ok(()),
            State::Closed | State::Failed => return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "pairwise file iterator is closed without complete validation",
            )),
            State::Open => {}
        }
        self.query = None;
        let result = (|| {
            if let Some(snapshot) = self.queries.take() { self.drain_pass(snapshot)?; }
            if let Some(snapshot) = self.candidates.take() { self.drain_pass(snapshot)?; }
            self.complete();
            Ok(())
        })();
        if result.is_err() { self.fail(); }
        result
    }

    /// Release the file without reading further. An early close never validates.
    /// Closing an already validated iterator preserves its validated state.
    pub fn close(&mut self) {
        self.release();
        if self.state == State::Open { self.state = State::Closed; }
    }

    fn release(&mut self) {
        self.query = None;
        self.queries = None;
        self.candidates = None;
        self.source = None;
    }

    fn fail(&mut self) {
        self.release();
        self.state = State::Failed;
    }

    fn complete(&mut self) {
        self.release();
        self.state = State::Validated;
    }

    fn new_pass(&self) -> io::Result<SnapshotReader<FileCursor>> {
        let source = self.source.as_ref().expect("open iterator has a file");
        let snapshot = SnapshotReader::new(FileCursor::new(source))?;
        if snapshot.len() != self.total_rows || snapshot.dimensions() != self.dimensions
            || snapshot.measure() != self.measure
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "index snapshot schema changed while reading pairwise tiles",
            ));
        }
        Ok(snapshot)
    }

    fn validate_pass(&mut self, snapshot: SnapshotReader<FileCursor>) -> io::Result<()> {
        // finish consumes the decoder. Capture its complete hash immediately
        // beforehand, but compare or retain it only after checksum and EOF pass.
        let hash = snapshot.decoder.hash;
        snapshot.finish()?;
        if self.validated_hash.is_some_and(|expected| expected != hash) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "index snapshot changed while reading pairwise tiles",
            ));
        }
        self.validated_hash = Some(hash);
        Ok(())
    }

    fn drain_pass(&mut self, mut snapshot: SnapshotReader<FileCursor>) -> io::Result<()> {
        snapshot.skip_empty_raw_rows();
        while snapshot.remaining_rows() != 0 {
            drop(snapshot.read_chunk(self.block_rows)?);
        }
        self.validate_pass(snapshot)
    }

    fn next_tile(&mut self) -> io::Result<Option<(usize, usize, Array2<f64>)>> {
        if self.total_rows == 0 {
            let snapshot = self.queries.take().expect("empty source has its initial scan");
            self.validate_pass(snapshot)?;
            self.complete();
            return Ok(None);
        }

        if self.query.is_none() {
            let queries = self.queries.as_mut().expect("source rows remain unread");
            let query = queries.read_chunk(self.block_rows)?;
            self.row_offset = self.next_query_offset;
            self.next_query_offset += query.len();
            if queries.remaining_rows() == 0 {
                let snapshot = self.queries.take().expect("source scan just completed");
                self.validate_pass(snapshot)?;
            }
            self.query = Some(query);
            self.candidates = Some(self.new_pass()?);
            self.column_offset = 0;
        }

        let candidates = self.candidates.as_mut().expect("source block has a candidate scan");
        while self.column_offset < self.row_offset {
            let skipped = candidates.read_chunk(self.block_rows)?;
            self.column_offset += skipped.len();
        }
        let candidate = candidates.read_chunk(self.block_rows)?;
        let column_offset = self.column_offset;
        self.column_offset += candidate.len();
        let last_column = candidates.remaining_rows() == 0;
        if last_column {
            let snapshot = self.candidates.take().expect("candidate scan just completed");
            self.validate_pass(snapshot)?;
        }

        let query = self.query.as_ref().expect("source block is prepared");
        let values = if column_offset == self.row_offset {
            // The candidate record was decoded and validated as part of its
            // pass, but the diagonal must use one identical source block.
            drop(candidate);
            crate::pairwise::prepared_pairwise_tile(
                query, query, self.row_offset, column_offset, self.seed, self.distances,
            )
        } else {
            crate::pairwise::prepared_pairwise_tile(
                query, &candidate, self.row_offset, column_offset, self.seed, self.distances,
            )
        };
        let row_offset = self.row_offset;
        if last_column {
            self.query = None;
            if self.next_query_offset == self.total_rows { self.complete(); }
        }
        Ok(Some((row_offset, column_offset, values)))
    }
}

impl Iterator for PairwiseFileTiles {
    type Item = io::Result<(usize, usize, Array2<f64>)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.state != State::Open { return None; }
        match self.next_tile() {
            Ok(tile) => tile.map(Ok),
            Err(error) => {
                self.fail();
                Some(Err(error))
            }
        }
    }

    // Retain Iterator's (0, None) size hint: untrusted headers must not become
    // allocation hints, and the total block-pair count need not fit usize.
}

impl FusedIterator for PairwiseFileTiles {}
