//! Bounded sparse threshold edges over a pinned pairwise snapshot scan.

use super::PairwiseFileTiles;
use crate::SimilarityMeasure;
use ndarray::Array2;
use std::io;
use std::iter::FusedIterator;
use std::ops::RangeBounds;
use std::path::Path;

/// One finite-scoring unordered pair in a sparse similarity graph.
/// File iterators emit canonical original row IDs with `row < column`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimilarityEdge {
    pub row: usize,
    pub column: usize,
    pub score: f64,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum State { Open, Validated, Closed, Failed }

struct TileCursor {
    row: usize,
    column: usize,
    values: Array2<f64>,
    offset: usize,
}

/// Stream all finite pairwise scores at or above an inclusive threshold.
///
/// Each nonempty output contains at most `chunk_size` canonical edges; self
/// loops and mirrored duplicates are omitted. No top-k truncation is applied.
/// Scores match the saved index's seeded pairwise similarity matrix, including
/// randomized measures. Ordering is upper-triangle tile order, then row-major
/// order within each tile. Changing block size may change edge order, but not
/// the qualifying pairs or their seeded scores.
///
/// Uses the pinned, validated [`PairwiseFileTiles`] scan and retains one score
/// tile, its cursor, one bounded edge chunk and at most one lookahead edge.
/// Chunk capacity grows only as matches are discovered, never from a header
/// or the requested limit. The complete graph need not fit in memory, though
/// exhaustive pair scoring and a dense qualifying graph remain quadratic.
///
/// Earlier chunks are provisional. A filled chunk is held until another
/// qualifying edge proves it is not final, or all remaining input validates.
/// Thus the final chunk is withheld until checksum, EOF and pass-consistency
/// checks succeed, even when trailing tiles contain no qualifying edges.
/// An error discards the pending chunk, closes the source, and is emitted once.
/// Stage external output until exhaustion or successful [`Self::finish`].
///
/// The wrapper stays open while edges from a final validated tile remain.
/// `is_validated` becomes true on exhaustion or successful `finish`; early
/// `close` abandons the traversal without claiming validation. `finish`
/// validates input while skipping all remaining edge output. Returned chunks
/// own their data and remain usable after closure.
pub struct PairwiseFileEdges {
    scan: PairwiseFileTiles,
    current: Option<TileCursor>,
    pending: Option<SimilarityEdge>,
    min_score: f64,
    chunk_size: usize,
    state: State,
}

impl PairwiseFileEdges {
    pub fn open(
        path: impl AsRef<Path>,
        min_score: f64,
        seed: Option<u64>,
        block_rows: usize,
        chunk_size: usize,
    ) -> io::Result<Self> {
        Self::open_range(path, min_score, seed, block_rows, chunk_size, ..)
    }

    /// Restrict the source to whole tile ordinals of the complete upper grid.
    /// All source records still validate, including for an empty range. Use
    /// the same snapshot, seed and block size for adjacent output partitions.
    pub fn open_range(
        path: impl AsRef<Path>,
        min_score: f64,
        seed: Option<u64>,
        block_rows: usize,
        chunk_size: usize,
        range: impl RangeBounds<u128>,
    ) -> io::Result<Self> {
        if !min_score.is_finite() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "min_score must be finite"));
        }
        if chunk_size == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "chunk_size must be positive"));
        }
        let scan = PairwiseFileTiles::open_range(path, seed, block_rows, false, range)?;
        Ok(Self { scan, current: None, pending: None, min_score, chunk_size, state: State::Open })
    }

    pub fn total_rows(&self) -> usize { self.scan.total_rows() }
    pub fn dimensions(&self) -> usize { self.scan.dimensions() }
    pub fn measure(&self) -> SimilarityMeasure { self.scan.measure() }
    pub fn block_rows(&self) -> usize { self.scan.block_rows() }
    pub fn chunk_size(&self) -> usize { self.chunk_size }
    pub fn min_score(&self) -> f64 { self.min_score }
    pub fn seed(&self) -> u64 { self.scan.seed() }
    pub fn total_tiles(&self) -> u128 { self.scan.total_tiles() }
    pub fn start_tile(&self) -> u128 { self.scan.start_tile() }
    pub fn stop_tile(&self) -> u128 { self.scan.stop_tile() }
    pub fn is_closed(&self) -> bool { self.state != State::Open }
    pub fn is_validated(&self) -> bool { self.state == State::Validated }

    /// Validate unread input, discarding all unreturned edges without scoring
    /// additional tiles. Success closes the traversal and is idempotent.
    pub fn finish(&mut self) -> io::Result<()> {
        match self.state {
            State::Validated => return Ok(()),
            State::Closed | State::Failed => return Err(io::Error::new(
                io::ErrorKind::InvalidInput, "edge iterator is closed without complete validation",
            )),
            State::Open => {}
        }
        self.current = None;
        self.pending = None;
        match self.scan.finish() {
            Ok(()) => { self.state = State::Validated; Ok(()) }
            Err(error) => { self.fail(); Err(error) }
        }
    }

    /// Release source and cursor storage without validating unread contents.
    pub fn close(&mut self) {
        self.current = None;
        self.pending = None;
        self.scan.close();
        if self.state == State::Open { self.state = State::Closed; }
    }

    fn fail(&mut self) {
        self.close();
        self.state = State::Failed;
    }

    fn next_edge(&mut self) -> io::Result<Option<SimilarityEdge>> {
        if let Some(edge) = self.pending.take() { return Ok(Some(edge)); }
        loop {
            if let Some(tile) = &mut self.current {
                while tile.offset < tile.values.len() {
                    let i = tile.offset / tile.values.ncols();
                    let j = tile.offset % tile.values.ncols();
                    tile.offset += 1;
                    let row = tile.row + i;
                    let column = tile.column + j;
                    if row >= column { continue; }
                    let score = tile.values[(i, j)];
                    if score.is_finite() && score >= self.min_score {
                        return Ok(Some(SimilarityEdge { row, column, score }));
                    }
                }
                self.current = None;
            }
            match self.scan.next() {
                Some(Ok((row, column, values))) => {
                    self.current = Some(TileCursor { row, column, values, offset: 0 });
                }
                Some(Err(error)) => return Err(error),
                None => { self.scan.finish()?; return Ok(None); }
            }
        }
    }

    fn next_chunk(&mut self) -> io::Result<Option<Vec<SimilarityEdge>>> {
        if self.total_rows() < 2 || self.dimensions() == 0 {
            // No distinct finite pair can exist. In particular, a payload-free
            // huge zero-width header must not cause a quadratic row walk.
            self.finish()?;
            return Ok(None);
        }
        let mut edges = Vec::new();
        while edges.len() < self.chunk_size {
            match self.next_edge()? {
                Some(edge) => {
                    edges.try_reserve(1).map_err(super::allocation)?;
                    edges.push(edge);
                }
                None => {
                    self.state = State::Validated;
                    return Ok((!edges.is_empty()).then_some(edges));
                }
            }
        }
        // Do not publish a full but potentially final chunk before validating
        // a trailing nonmatching region. One following edge is sufficient to
        // prove this chunk is not final, without retaining a second chunk.
        match self.next_edge()? {
            Some(edge) => self.pending = Some(edge),
            None => self.state = State::Validated,
        }
        Ok(Some(edges))
    }
}

impl Iterator for PairwiseFileEdges {
    type Item = io::Result<Vec<SimilarityEdge>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.is_closed() { return None; }
        match self.next_chunk() {
            Ok(chunk) => chunk.map(Ok),
            Err(error) => { self.fail(); Some(Err(error)) }
        }
    }
}

impl FusedIterator for PairwiseFileEdges {}
