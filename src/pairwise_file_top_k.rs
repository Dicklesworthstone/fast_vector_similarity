//! Exact neighbor graphs from bounded prepared-index tiles.

use super::{allocation, PairwiseFileTiles};
use crate::search::{retain_best, sorted_matches, RankedMatch};
use crate::SimilarityMatch;
use ndarray::ArrayView2;
use rayon::prelude::*;
use std::collections::BinaryHeap;
use std::io;
use std::path::Path;

/// Build an exact neighbor graph without loading a complete saved corpus.
///
/// Returns one list of at most `k` neighbors per original snapshot row. Self
/// rows and non-finite scores are excluded; the optional finite `min_score`
/// is inclusive. Lists are ordered by descending score and then ascending
/// original row ID. With the same explicit seed, results exactly match
/// [`crate::SimilarityIndex::pairwise_top_k`] on the complete loaded index,
/// including randomized measures and legacy Hoeffding snapshots.
///
/// Each distinct unordered pair is scored once and considered at both
/// endpoints. One pinned file handle supplies bounded prepared blocks; each
/// query block rescans the candidate data. For `n` rows, `d` dimensions, tile
/// size `b`, and `k' = min(k, n - 1)`, resident storage is
/// O(b * d + b² + n * (k' + 1)), plus metric working storage. The graph must
/// fit in memory, but neither the complete corpus nor a quadratic score
/// matrix is retained. Exhaustive scoring still takes quadratic work.
///
/// Zero/overflowing tile sizes and non-finite thresholds are rejected before
/// opening the path. Heap storage grows only after input tiles are decoded,
/// never from an unvalidated header's total row count. The complete source
/// checksum, exact EOF, and consistent snapshots across passes are verified
/// before any result is returned. Keep the source contents unchanged in place;
/// replacing its pathname does not redirect existing scans to a new file.
/// With `k = 0`, fewer than two rows, or zero coordinates, input is validated
/// without scoring pairs before allocating the empty per-row result lists.
pub fn pairwise_top_k_file(
    path: impl AsRef<Path>,
    k: usize,
    seed: Option<u64>,
    block_rows: usize,
    min_score: Option<f64>,
) -> io::Result<Vec<Vec<SimilarityMatch>>> {
    if min_score.is_some_and(|score| !score.is_finite()) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "min_score must be finite"));
    }
    // The tile constructor validates its size before touching the path.
    let mut tiles = PairwiseFileTiles::open(path, seed, block_rows, false)?;
    let rows = tiles.total_rows();
    let k = k.min(rows.saturating_sub(1));
    if k == 0 || tiles.dimensions() == 0 {
        tiles.finish()?;
        let mut output = Vec::new();
        output.try_reserve_exact(rows).map_err(allocation)?;
        output.resize_with(rows, Vec::new);
        return Ok(output);
    }

    let mut neighbors: Vec<BinaryHeap<RankedMatch>> = Vec::new();
    for tile in tiles.by_ref() {
        let (row, column, values) = tile?;
        // The upper block grid reaches each candidate range before any later
        // query range. Grow only as actual decoded ranges become available.
        let covered_rows = column + values.ncols();
        if covered_rows > neighbors.len() {
            neighbors.try_reserve(covered_rows - neighbors.len()).map_err(allocation)?;
            neighbors.resize_with(covered_rows, BinaryHeap::new);
        }
        if row == column {
            // Diagonal tiles already mirror each single evaluation. Each row
            // can select its own neighbors independently, omitting its self.
            merge_tile_rows(
                &mut neighbors[row..row + values.nrows()],
                values.view(), row, column, k, min_score,
            )?;
        } else {
            // The two endpoint ranges are disjoint. Reuse the transpose view
            // for the other endpoint; no second evaluation or tile allocation
            // is needed. Parallelism is over independently owned row heaps.
            let (prefix, suffix) = neighbors.split_at_mut(column);
            merge_tile_rows(
                &mut prefix[row..row + values.nrows()],
                values.view(), row, column, k, min_score,
            )?;
            merge_tile_rows(
                &mut suffix[..values.ncols()],
                values.t(), column, row, k, min_score,
            )?;
        }
    }
    tiles.finish()?;
    debug_assert_eq!(neighbors.len(), rows);
    let mut output = Vec::new();
    output.try_reserve_exact(neighbors.len()).map_err(allocation)?;
    for heap in neighbors {
        output.push(sorted_matches(heap));
    }
    Ok(output)
}

pub(super) fn merge_tile_rows(
    neighbors: &mut [BinaryHeap<RankedMatch>],
    values: ArrayView2<'_, f64>,
    row_offset: usize,
    column_offset: usize,
    k: usize,
    min_score: Option<f64>,
) -> io::Result<()> {
    debug_assert_eq!(neighbors.len(), values.nrows());
    neighbors.par_iter_mut().enumerate().try_for_each(|(i, heap)| {
        for (j, &score) in values.row(i).iter().enumerate() {
            let index = column_offset + j;
            if index == row_offset + i || !score.is_finite()
                || min_score.is_some_and(|minimum| score < minimum)
            {
                continue;
            }
            // Bound storage by actual qualifying neighbors, not the supplied
            // k. Reserve before shared ranking pushes so growth is fallible.
            if heap.len() < k {
                heap.try_reserve(1).map_err(allocation)?;
            }
            retain_best(heap, RankedMatch(SimilarityMatch { index, score }), k);
        }
        Ok(())
    })
}
