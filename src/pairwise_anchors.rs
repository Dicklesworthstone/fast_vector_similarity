//! Scattered anchor rows for bounded, canonically seeded pairwise scans.

use super::{allocation, pinned::{FileCursor, PinnedSnapshot}, SnapshotReader};
use crate::{pairwise::prepare_pairwise_queries, search::QueryScorer, SimilarityIndex};
use std::io;

pub(super) struct Anchor {
    pub(super) original: usize,
    local: usize,
    // The scorers are owned; cloned indexes share their contiguous run's data.
    index: SimilarityIndex,
    scorer: QueryScorer<'static>,
}

impl Anchor {
    /// Retain a prepared representative with its original pairwise identity.
    pub(super) fn from_prepared(
        index: &SimilarityIndex, local: usize, original: usize, seed: u64,
    ) -> Self {
        Self {
            original,
            local,
            index: index.clone(),
            scorer: crate::pairwise::pair_scorer_at(index, local, original, seed).into_owned(),
        }
    }

    pub(super) fn distance(
        &self, candidates: &SimilarityIndex, local: usize, original: usize,
        candidate_scorers: Option<&[QueryScorer<'_>]>,
    ) -> f64 {
        if self.original == original { return 0.0; }
        let score = if self.original < original {
            candidates.score_with_row_id(&self.scorer, local, original)
        } else {
            let scorer = &candidate_scorers.expect("earlier rows have scorers")[local];
            self.index.score_with_row_id(scorer, self.local, self.original)
        };
        if score.is_finite() { (1.0 - score).max(0.0) } else { score }
    }
}

/// Read the next sorted batch of distinct original IDs from a forward cursor.
/// Contiguous runs share their prepared index. Skipped records are validated.
pub(super) fn read_anchors(
    reader: &mut SnapshotReader<FileCursor>, ids: &[usize], seed: u64, block_rows: usize,
) -> io::Result<Vec<Anchor>> {
    let mut anchors = Vec::new();
    anchors.try_reserve_exact(ids.len()).map_err(allocation)?;
    let mut remaining = ids;
    while let Some(&first) = remaining.first() {
        let next = reader.len() - reader.remaining_rows();
        PinnedSnapshot::skip_rows(reader, first - next, block_rows)?;
        let count = remaining.windows(2).take_while(|w| w[1] - w[0] == 1).count() + 1;
        let index = reader.read_chunk(count)?;
        let scorers = prepare_pairwise_queries(&index, first, seed);
        for (local, scorer) in scorers.into_iter().enumerate() {
            anchors.push(Anchor { original: first + local, local, index: index.clone(), scorer });
        }
        remaining = &remaining[count..];
    }
    Ok(anchors)
}
