//! Bounded sparse threshold edges over a pinned pairwise snapshot scan.

use super::PairwiseFileTiles;
use super::threshold_edges::{validate_parameters, ThresholdEdges};
pub use super::threshold_edges::SimilarityEdge;
use crate::SimilarityMeasure;
use std::io;
use std::iter::FusedIterator;
use std::ops::RangeBounds;
use std::path::Path;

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
    inner: ThresholdEdges<PairwiseFileTiles, true>,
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
        validate_parameters(min_score, chunk_size)?;
        let scan = PairwiseFileTiles::open_range(path, seed, block_rows, false, range)?;
        let known_empty = scan.total_rows() < 2 || scan.dimensions() == 0;
        Ok(Self { inner: ThresholdEdges::new(scan, min_score, chunk_size, known_empty) })
    }

    pub fn total_rows(&self) -> usize { self.inner.source().total_rows() }
    pub fn dimensions(&self) -> usize { self.inner.source().dimensions() }
    pub fn measure(&self) -> SimilarityMeasure { self.inner.source().measure() }
    pub fn block_rows(&self) -> usize { self.inner.source().block_rows() }
    pub fn chunk_size(&self) -> usize { self.inner.chunk_size() }
    pub fn min_score(&self) -> f64 { self.inner.min_score() }
    pub fn seed(&self) -> u64 { self.inner.source().seed() }
    pub fn total_tiles(&self) -> u128 { self.inner.source().total_tiles() }
    pub fn start_tile(&self) -> u128 { self.inner.source().start_tile() }
    pub fn stop_tile(&self) -> u128 { self.inner.source().stop_tile() }
    pub fn is_closed(&self) -> bool { self.inner.is_closed() }
    pub fn is_validated(&self) -> bool { self.inner.is_validated() }

    /// Validate unread input, discarding all unreturned edges without scoring
    /// additional tiles. Success closes the traversal and is idempotent.
    pub fn finish(&mut self) -> io::Result<()> { self.inner.finish() }

    /// Release source and cursor storage without validating unread contents.
    pub fn close(&mut self) { self.inner.close(); }
}

impl Iterator for PairwiseFileEdges {
    type Item = io::Result<Vec<SimilarityEdge>>;

    fn next(&mut self) -> Option<Self::Item> { self.inner.next() }
}

impl FusedIterator for PairwiseFileEdges {}
