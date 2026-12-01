//! Complete sparse threshold joins between two saved prepared corpora.

use super::threshold_edges::{validate_parameters, SimilarityEdge, ThresholdEdges};
use super::ScoreFileTiles;
use crate::SimilarityMeasure;
use std::io;
use std::iter::FusedIterator;
use std::ops::RangeBounds;
use std::path::Path;

/// Stream every finite query-to-candidate score meeting an inclusive threshold.
///
/// Each nonempty chunk contains at most `chunk_size` edges. An edge's `row`
/// identifies its row in the saved query corpus; `column` identifies its row
/// in the saved candidate corpus. Equal IDs are eligible, even when both paths
/// refer to the same snapshot. There is no self exclusion, symmetry, mirroring,
/// or top-k truncation. Every qualifying directed matrix cell appears once.
///
/// Scores exactly match `candidates.scores_index(&queries, seed)`. Global
/// candidate IDs determine sampled random streams, independently of block and
/// chunk sizes. An omitted seed is selected once and exposed for replay. Edge
/// order is query-block outer, candidate-block inner, then row-major within
/// each score tile; changing block sizes can change order but not the scores.
///
/// Uses the same pinned and validated [`ScoreFileTiles`] traversal as dense
/// rectangular scoring. With query block size q, candidate block size c,
/// dimensions d and chunk size e, storage is O((q + c) * d + q * c + e), plus
/// metric working storage. No complete corpus, result matrix or matching edge
/// list is retained. Chunk allocations grow only when matches are discovered.
/// Thresholding reduces output; exhaustive scoring still visits all selected
/// query-candidate pairs. Retaining returned chunks retains their storage.
///
/// Both input handles stay pinned and their contents must remain unchanged.
/// Earlier chunks are provisional until complete validation. A full chunk is
/// held until a following match proves it is not final or all input validates.
/// The final selected chunk is therefore withheld until both complete files
/// pass checksums, exact EOF and repeated-pass consistency checks, including
/// when trailing tiles contain no matches. Empty joins still validate both
/// inputs. Errors close the iterator and are returned only once.
///
/// [`Self::finish`] validates unread input without calculating remaining score
/// tiles or emitting more edges. [`Self::close`] abandons unreturned output
/// without claiming validation. A final validated tile may yield many chunks;
/// the edge iterator stays open until those chunks are consumed or discarded.
/// Stage external output until exhaustion or successful finish.
pub struct ScoreFileEdges {
    inner: ThresholdEdges<ScoreFileTiles, false>,
}

impl ScoreFileEdges {
    pub fn open(
        query_path: impl AsRef<Path>,
        candidate_path: impl AsRef<Path>,
        min_score: f64,
        seed: Option<u64>,
        query_block_rows: usize,
        candidate_block_rows: usize,
        chunk_size: usize,
    ) -> io::Result<Self> {
        Self::open_range(
            query_path, candidate_path, min_score, seed,
            query_block_rows, candidate_block_rows, chunk_size, ..,
        )
    }

    /// Select whole tile ordinals from the same grid as [`ScoreFileTiles`].
    ///
    /// Adjacent ranges partition the complete join when input snapshots,
    /// block sizes, threshold and seed are identical. The bounds select tiles,
    /// not edge offsets; a tile may emit many chunks or none. Even an empty
    /// range validates both complete inputs on exhaustion or successful finish.
    #[allow(clippy::too_many_arguments)]
    pub fn open_range(
        query_path: impl AsRef<Path>,
        candidate_path: impl AsRef<Path>,
        min_score: f64,
        seed: Option<u64>,
        query_block_rows: usize,
        candidate_block_rows: usize,
        chunk_size: usize,
        range: impl RangeBounds<u128>,
    ) -> io::Result<Self> {
        validate_parameters(min_score, chunk_size)?;
        let scan = ScoreFileTiles::open_range(
            query_path, candidate_path, seed, query_block_rows, candidate_block_rows, range,
        )?;
        let known_empty = scan.query_rows() == 0 || scan.candidate_rows() == 0
            || scan.dimensions() == 0;
        Ok(Self { inner: ThresholdEdges::new(scan, min_score, chunk_size, known_empty) })
    }

    pub fn query_rows(&self) -> usize { self.inner.source().query_rows() }
    pub fn candidate_rows(&self) -> usize { self.inner.source().candidate_rows() }
    pub fn dimensions(&self) -> usize { self.inner.source().dimensions() }
    pub fn measure(&self) -> SimilarityMeasure { self.inner.source().measure() }
    pub fn query_block_rows(&self) -> usize { self.inner.source().query_block_rows() }
    pub fn candidate_block_rows(&self) -> usize { self.inner.source().candidate_block_rows() }
    pub fn chunk_size(&self) -> usize { self.inner.chunk_size() }
    pub fn min_score(&self) -> f64 { self.inner.min_score() }
    pub fn seed(&self) -> u64 { self.inner.source().seed() }
    pub fn total_tiles(&self) -> u128 { self.inner.source().total_tiles() }
    pub fn start_tile(&self) -> u128 { self.inner.source().start_tile() }
    pub fn stop_tile(&self) -> u128 { self.inner.source().stop_tile() }
    pub fn is_closed(&self) -> bool { self.inner.is_closed() }
    pub fn is_validated(&self) -> bool { self.inner.is_validated() }

    /// Validate both complete inputs without computing any more score tiles.
    /// Discards unreturned edges. Success closes the iterator and is idempotent.
    pub fn finish(&mut self) -> io::Result<()> { self.inner.finish() }

    /// Release all input and cursor storage without validating unread contents.
    pub fn close(&mut self) { self.inner.close(); }
}

impl Iterator for ScoreFileEdges {
    type Item = io::Result<Vec<SimilarityEdge>>;

    fn next(&mut self) -> Option<Self::Item> { self.inner.next() }
}

impl FusedIterator for ScoreFileEdges {}
