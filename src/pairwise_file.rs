//! Bounded pairwise tiles over one pinned prepared-index snapshot.

use super::pinned::{FileCursor, PinnedSnapshot};
use super::SnapshotReader;
use crate::pairwise::{prepared_pairwise_tile_with_queries, TileScores};
use super::file_top_k::merge_tile_rows;
use crate::search::{sorted_matches, QueryScorer};
use crate::{SearchOptions, SimilarityIndex, SimilarityMatch, SimilarityMeasure};
use ndarray::Array2;
use std::collections::BinaryHeap;
use std::io;
use std::iter::FusedIterator;
use std::ops::{Bound, Range, RangeBounds};
use std::path::Path;

#[derive(Clone, Copy, Eq, PartialEq)]
enum State {
    Open,
    Validated,
    Closed,
    Failed,
}

pub(super) fn validate_block_rows(block_rows: usize) -> io::Result<()> {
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

fn invalid_range() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "expected 0 <= start_tile <= stop_tile <= total_tiles",
    )
}

// The snapshot header limits rows to u64 and to the platform's index space.
// Even the full inclusive block triangle therefore fits in u128. Divide an
// even factor first so the intermediate product cannot be larger than needed.
fn triangular(blocks: usize) -> u128 {
    let blocks = blocks as u128;
    if blocks % 2 == 0 { (blocks / 2) * (blocks + 1) }
    else { blocks * ((blocks + 1) / 2) }
}

fn row_start(row: usize, blocks: usize, total: u128) -> u128 {
    total - triangular(blocks - row)
}

// Invert upper-triangle row order exactly, including when ordinals exceed
// usize. Floating square roots lose boundary precision for large snapshots.
fn tile_position(ordinal: u128, blocks: usize, total: u128) -> (usize, usize) {
    debug_assert!(ordinal < total);
    let (mut low, mut high) = (0, blocks);
    while low + 1 < high {
        let middle = low + (high - low) / 2;
        if row_start(middle, blocks, total) <= ordinal { low = middle; }
        else { high = middle; }
    }
    let within_row = usize::try_from(ordinal - row_start(low, blocks, total))
        .expect("a tile row has at most usize::MAX entries");
    (low, low + within_row)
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
/// iterator retains two bounded decoded input blocks and one output tile,
/// plus bounded decoding buffers and metric preparation. Kendall ordering and
/// full-distance query marginals are retained across candidate blocks. Full
/// distance tiles can also retain one candidate block's marginals, reusing
/// the query marginals on diagonal tiles. Storage remains O(block_rows *
/// dimensions + block_rows²), plus per-worker metric working storage. Each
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
///
/// [`Self::open_range`] selects tile ordinals in this same block-grid order.
/// It skips preceding pair calculations and can resume inside a block row or
/// partition work between independent consumers. Ordinals use u128 because a
/// valid zero-width snapshot can have more than usize::MAX tiles. The selected
/// range's last tile is withheld until all unread input is also validated.
/// Replays require the same immutable snapshot, block size, distance mode,
/// and seed; [`Self::seed`] exposes even an automatically selected root seed.
pub struct PairwiseFileTiles {
    source: Option<PinnedSnapshot>,
    queries: Option<SnapshotReader<FileCursor>>,
    candidates: Option<SnapshotReader<FileCursor>>,
    query: Option<SimilarityIndex>,
    query_scorers: Option<Vec<QueryScorer<'static>>>,
    total_rows: usize,
    dimensions: usize,
    measure: SimilarityMeasure,
    block_rows: usize,
    mode: TileScores,
    seed: u64,
    blocks: usize,
    total_tiles: u128,
    start_tile: u128,
    stop_tile: u128,
    tile_offset: u128,
    next_query_offset: usize,
    row_offset: usize,
    column_offset: usize,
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
        let mode = if distances { TileScores::Distances } else { TileScores::Similarities };
        Self::open_mode(path, seed, block_rows, mode)
    }

    /// Compute only the requested tile ordinals of a saved prepared index.
    ///
    /// Bounds follow ordinary Rust ranges; an unbounded end means total_tiles.
    /// Query and candidate prefixes are decoded without scoring skipped pairs,
    /// preserving bounded memory and global pair seed identities. Finishing
    /// a range, including an empty one, still validates the complete snapshot.
    /// No output is yielded for an empty range. Invalid or overflowing bounds
    /// return InvalidInput; every bound is checked before pair computation.
    pub fn open_range(
        path: impl AsRef<Path>,
        seed: Option<u64>,
        block_rows: usize,
        distances: bool,
        range: impl RangeBounds<u128>,
    ) -> io::Result<Self> {
        let mode = if distances { TileScores::Distances } else { TileScores::Similarities };
        Self::open_mode_range(path, seed, block_rows, mode, range)
    }

    fn open_mode(
        path: impl AsRef<Path>,
        seed: Option<u64>,
        block_rows: usize,
        mode: TileScores,
    ) -> io::Result<Self> {
        Self::open_mode_range(path, seed, block_rows, mode, ..)
    }

    fn open_mode_range(
        path: impl AsRef<Path>,
        seed: Option<u64>,
        block_rows: usize,
        mode: TileScores,
        range: impl RangeBounds<u128>,
    ) -> io::Result<Self> {
        validate_block_rows(block_rows)?;
        let start = match range.start_bound() {
            Bound::Unbounded => 0,
            Bound::Included(&value) => value,
            Bound::Excluded(&value) => value.checked_add(1).ok_or_else(invalid_range)?,
        };
        let stop = match range.end_bound() {
            Bound::Unbounded => None,
            Bound::Excluded(&value) => Some(value),
            Bound::Included(&value) => Some(value.checked_add(1).ok_or_else(invalid_range)?),
        };
        if stop.is_some_and(|stop| start > stop) { return Err(invalid_range()); }
        let (source, queries) = PinnedSnapshot::open(path)?;
        Self::from_source(source, queries, seed, block_rows, mode, start, stop)
    }

    // Each clustering pass retains the opened file and the verified hash of
    // the original input. The normal tile reader checks every scan against it.
    pub(super) fn replay_similarities(
        source: &PinnedSnapshot, seed: u64, block_rows: usize,
    ) -> io::Result<Self> {
        debug_assert!(source.is_validated());
        Self::from_source(
            source.clone(), source.reader()?, Some(seed), block_rows, TileScores::Similarities, 0, None,
        )
    }

    fn from_source(
        source: PinnedSnapshot, queries: SnapshotReader<FileCursor>, seed: Option<u64>,
        block_rows: usize, mode: TileScores, start: u128, stop: Option<u128>,
    ) -> io::Result<Self> {
        let rows = source.len();
        let blocks = rows / block_rows + usize::from(rows % block_rows != 0);
        let total_tiles = triangular(blocks);
        let stop = stop.unwrap_or(total_tiles);
        if start > stop || stop > total_tiles { return Err(invalid_range()); }
        Ok(Self {
            total_rows: rows,
            dimensions: source.dimensions(),
            measure: source.measure(),
            source: Some(source),
            queries: Some(queries),
            candidates: None,
            query: None,
            query_scorers: None,
            block_rows,
            mode,
            seed: seed.unwrap_or_else(rand::random),
            blocks,
            total_tiles,
            start_tile: start,
            stop_tile: stop,
            tile_offset: start,
            next_query_offset: 0,
            row_offset: 0,
            column_offset: 0,
            state: State::Open,
        })
    }

    /// Declared source rows; this metadata does not certify payload validity.
    pub fn total_rows(&self) -> usize { self.total_rows }

    pub fn dimensions(&self) -> usize { self.dimensions }

    pub fn measure(&self) -> SimilarityMeasure { self.measure }

    pub fn block_rows(&self) -> usize { self.block_rows }

    /// Number of tiles in the complete grid, independent of this range.
    /// This is unvalidated header metadata, never a collection size hint.
    pub fn total_tiles(&self) -> u128 { self.total_tiles }

    /// First selected tile ordinal, inclusive.
    pub fn start_tile(&self) -> u128 { self.start_tile }

    /// End of the selected tile range, exclusive.
    pub fn stop_tile(&self) -> u128 { self.stop_tile }

    /// Next tile ordinal. Only successfully returned tiles advance it.
    /// Explicit finish skips computation without changing this progress.
    pub fn tile_offset(&self) -> u128 { self.tile_offset }

    /// Root seed selected at opening, including when none was supplied.
    /// Save this with the source identity, block size and next tile ordinal
    /// to reproduce the same random streams on a later ranged traversal.
    pub fn seed(&self) -> u64 { self.seed }

    pub fn is_distances(&self) -> bool { self.mode == TileScores::Distances }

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
        self.query_scorers = None;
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
        self.query_scorers = None;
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
        self.source.as_ref().expect("open iterator has a file").reader()
    }

    fn validate_pass(&mut self, snapshot: SnapshotReader<FileCursor>) -> io::Result<()> {
        self.source.as_mut().expect("open iterator has a file").validate_pass(snapshot)
    }

    fn drain_pass(&mut self, snapshot: SnapshotReader<FileCursor>) -> io::Result<()> {
        self.source.as_mut().expect("open iterator has a file")
            .drain_pass(snapshot, self.block_rows)
    }

    // Advance the pinned source-row scan. Its final block is withheld until
    // the source checksum agrees with any previously validated candidate pass.
    fn read_query_block(&mut self) -> io::Result<()> {
        let queries = self.queries.as_mut().expect("source scan is active");
        if queries.remaining_rows() != 0 {
            let query = queries.read_chunk(self.block_rows)?;
            self.row_offset = self.next_query_offset;
            self.next_query_offset += query.len();
            self.query = Some(query);
        }
        if queries.remaining_rows() == 0 {
            let snapshot = self.queries.take().expect("source scan just completed");
            self.validate_pass(snapshot)?;
            if self.total_rows == 0 { self.complete(); }
        }
        Ok(())
    }

    // Complete rows in candidate-ID order for reductions over all columns.
    pub(super) fn next_row_tile(&mut self) -> io::Result<Option<(usize, usize, Array2<f64>)>> {
        self.next_tile(false)
    }

    fn next_tile(&mut self, ranged: bool) -> io::Result<Option<(usize, usize, Array2<f64>)>> {
        if ranged && self.tile_offset == self.stop_tile {
            // Empty ranges still verify every source record, checksum and EOF.
            self.finish()?;
            return Ok(None);
        }

        if self.query.is_none() {
            if ranged {
                let (row_block, column_block) = tile_position(
                    self.tile_offset, self.blocks, self.total_tiles,
                );
                let row_offset = row_block * self.block_rows;
                let column_offset = column_block * self.block_rows;
                PinnedSnapshot::skip_rows(
                    self.queries.as_mut().expect("source rows remain unread"),
                    row_offset - self.next_query_offset, self.block_rows,
                )?;
                self.next_query_offset = row_offset;
                self.read_query_block()?;
                self.candidates = Some(self.new_pass()?);
                PinnedSnapshot::skip_rows(
                    self.candidates.as_mut().expect("new candidate scan exists"),
                    column_offset, self.block_rows,
                )?;
                self.column_offset = column_offset;
            } else {
                self.read_query_block()?;
                if self.is_closed() { return Ok(None); }
            }
        }
        if self.candidates.is_none() {
            // Graph rows need every candidate block, including lower-ID rows.
            // Upper-triangle ranges initialize their exact column above.
            self.candidates = Some(self.new_pass()?);
            self.column_offset = 0;
        }
        let candidates = self.candidates.as_mut().expect("source block has a candidate scan");
        let candidate = candidates.read_chunk(self.block_rows)?;
        let column_offset = self.column_offset;
        self.column_offset += candidate.len();
        let last_column = candidates.remaining_rows() == 0;
        if last_column {
            let snapshot = self.candidates.take().expect("candidate scan just completed");
            self.validate_pass(snapshot)?;
        }

        if column_offset >= self.row_offset && self.query_scorers.is_none()
            && matches!(self.measure,
                SimilarityMeasure::KendallTau | SimilarityMeasure::DistanceCorrelation)
        {
            // Prepare only when this block acts as the canonical query. Graph
            // batches with k = 0 never enter tile scoring, and lower graph
            // tiles use the earlier candidate block as their query instead.
            let query = self.query.as_ref().expect("source block is prepared");
            self.query_scorers = Some(crate::pairwise::prepare_pairwise_queries(
                query, self.row_offset, self.seed,
            ));
        }
        let query = self.query.as_ref().expect("source block is prepared");
        let values = if column_offset == self.row_offset {
            // The candidate record was decoded and validated as part of its
            // pass, but the diagonal must use one identical source block.
            drop(candidate);
            prepared_pairwise_tile_with_queries(
                query, query, self.row_offset, column_offset, self.seed, self.mode,
                self.query_scorers.as_deref(),
            )
        } else if column_offset < self.row_offset {
            // Graph scores use canonical smaller-ID-first pair orientation.
            // Transpose the owned tile without copying its score buffer.
            prepared_pairwise_tile_with_queries(
                &candidate, query, column_offset, self.row_offset, self.seed, self.mode,
                None,
            ).reversed_axes()
        } else {
            prepared_pairwise_tile_with_queries(
                query, &candidate, self.row_offset, column_offset, self.seed, self.mode,
                self.query_scorers.as_deref(),
            )
        };
        let row_offset = self.row_offset;
        if ranged && self.tile_offset + 1 == self.stop_tile {
            // The selected final tile stays private until all unread tails
            // validate. Explicit finish does not claim uncomputed progress.
            self.query = None;
            self.query_scorers = None;
            self.finish()?;
        } else if last_column {
            self.query = None;
            self.query_scorers = None;
            if !ranged && self.next_query_offset == self.total_rows { self.complete(); }
        }
        if ranged { self.tile_offset += 1; }
        Ok(Some((row_offset, column_offset, values)))
    }

}

impl Iterator for PairwiseFileTiles {
    type Item = io::Result<(usize, usize, Array2<f64>)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.state != State::Open { return None; }
        match self.next_tile(true) {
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

/// Stream complete rows of the exact nearest-neighbor graph for a saved index.
///
/// Each batch contains the global first-row offset and up to `block_rows`
/// neighbor lists in original row order. Ordering, ties, finite-score filtering,
/// self exclusion, and seeded scores match [`SimilarityIndex::pairwise_top_k`].
/// A candidate pass covers every block and validates before the batch is
/// emitted. Keep the snapshot unchanged and stage output until exhaustion or
/// successful [`Self::finish`], as for [`PairwiseFileTiles`].
///
/// Bounds resident storage to two prepared blocks, one score tile and at most
/// `block_rows * min(k, rows - 1)` matches, plus per-worker metric workspaces.
/// Pairs crossing blocks may be scored twice to release completed graph rows.
pub struct PairwiseFileTopK {
    scan: PairwiseFileTiles,
    k: usize,
    min_score: Option<f64>,
    rows: Range<usize>,
}

impl PairwiseFileTopK {
    /// Open a pinned snapshot for graph construction. A finite minimum score
    /// is inclusive. A zero k still returns one empty list per input row.
    pub fn open(
        path: impl AsRef<Path>,
        k: usize,
        seed: Option<u64>,
        block_rows: usize,
        min_score: Option<f64>,
    ) -> io::Result<Self> {
        Self::open_range(path, k, seed, block_rows, min_score, ..)
    }

    /// Select which global query rows to emit. Each selected row still searches
    /// the entire corpus. An unbounded end includes all remaining rows. Empty
    /// ranges yield no batches and still validate the full snapshot.
    pub fn open_range(
        path: impl AsRef<Path>,
        k: usize,
        seed: Option<u64>,
        block_rows: usize,
        min_score: Option<f64>,
        rows: impl RangeBounds<usize>,
    ) -> io::Result<Self> {
        SearchOptions { min_score, ..Default::default() }.validate(0)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err))?;
        let scan = PairwiseFileTiles::open_mode(path, seed, block_rows, TileScores::Neighbors)?;
        let rows = super::pinned::query_row_range(rows, scan.total_rows)?;
        Ok(Self { scan, k, min_score, rows })
    }

    pub fn total_rows(&self) -> usize { self.scan.total_rows() }
    pub fn dimensions(&self) -> usize { self.scan.dimensions() }
    pub fn measure(&self) -> SimilarityMeasure { self.scan.measure() }
    pub fn block_rows(&self) -> usize { self.scan.block_rows() }
    pub fn row_start(&self) -> usize { self.rows.start }
    pub fn row_stop(&self) -> usize { self.rows.end }
    pub fn k(&self) -> usize { self.k }
    pub fn seed(&self) -> u64 { self.scan.seed() }
    pub fn min_score(&self) -> Option<f64> { self.min_score }
    pub fn is_closed(&self) -> bool { self.scan.is_closed() }
    pub fn is_validated(&self) -> bool { self.scan.is_validated() }

    /// Validate all unread input and skip unrequested graph rows.
    pub fn finish(&mut self) -> io::Result<()> { self.scan.finish() }

    /// Release the source without further input validation.
    pub fn close(&mut self) { self.scan.close(); }

    fn next_batch(&mut self) -> io::Result<Option<(usize, Vec<Vec<SimilarityMatch>>)>> {
        let scan = &mut self.scan;
        if self.rows.is_empty() {
            scan.finish()?;
            return Ok(None);
        }

        // Decode the prefix to validate it. Keep source and candidate block
        // boundaries aligned so the existing symmetric tile kernel can use
        // canonical pair orientation, even at unaligned range boundaries.
        loop {
            scan.read_query_block()?;
            if scan.next_query_offset > self.rows.start { break; }
            scan.query = None;
            scan.query_scorers = None;
        }
        let offset = self.rows.start.max(scan.row_offset);
        let end = self.rows.end.min(scan.next_query_offset);
        let first_local = offset - scan.row_offset;
        let k = self.k.min(scan.total_rows.saturating_sub(1));
        let mut heaps = vec![BinaryHeap::new(); end - offset];
        if k == 0 || scan.dimensions == 0 {
            scan.query = None;
            scan.query_scorers = None;
        } else {
            while scan.query.is_some() {
                let (_, column, tile) = scan.next_row_tile()?.expect("active query has a tile");
                let rows = first_local..first_local + heaps.len();
                let scores = tile.slice_axis(ndarray::Axis(0), rows.into());
                merge_tile_rows(&mut heaps, scores, offset, column, k, self.min_score)?;
            }
        }
        if end == self.rows.end {
            // Drain any unrequested source suffix before releasing the last
            // batch, including on the no-scoring path.
            scan.finish()?;
        }
        Ok(Some((offset, heaps.into_iter().map(sorted_matches).collect())))
    }
}

impl Iterator for PairwiseFileTopK {
    type Item = io::Result<(usize, Vec<Vec<SimilarityMatch>>)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.is_closed() { return None; }
        match self.next_batch() {
            Ok(batch) => batch.map(Ok),
            Err(error) => {
                self.scan.fail();
                Some(Err(error))
            }
        }
    }
}

impl FusedIterator for PairwiseFileTopK {}
