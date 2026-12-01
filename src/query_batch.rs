//! Bounded candidate parallelism for query batches smaller than the worker pool.

use crate::search::{retain_best, sorted_matches, RankedMatch};
use crate::{SearchOptions, SimilarityMatch};
use rayon::prelude::*;
use std::{collections::BinaryHeap, ops::Range};

// Splitting short or sparse scans costs more scheduling and heap merging than
// it saves. Each planned partition contains at least this many candidate slots.
const MIN_PARTITION_ROWS: usize = 256;

pub(crate) struct SmallQueryPlan {
    queries: usize,
    candidates: usize,
    partitions: usize,
}

impl SmallQueryPlan {
    /// Allocate at most `workers` query/partition tasks. Single queries and
    /// batches already occupying the pool keep their existing execution paths.
    /// Candidate counts refer to the sparse selection when one is supplied.
    pub(crate) fn new(queries: usize, candidates: usize) -> Option<Self> {
        let workers = rayon::current_num_threads();
        if queries < 2 || queries >= workers {
            return None;
        }
        let partitions = (workers / queries).min(candidates / MIN_PARTITION_ROWS);
        (partitions >= 2).then_some(Self { queries, candidates, partitions })
    }

    fn range(&self, partition: usize) -> Range<usize> {
        let width = self.candidates / self.partitions;
        let remainder = self.candidates % self.partitions;
        let start = partition * width + partition.min(remainder);
        start..start + width + usize::from(partition < remainder)
    }

    /// Each task writes disjoint scores. The caller prepares and shares only
    /// one scorer per query, so neither preparation nor arithmetic is repeated.
    pub(crate) fn fill_scores(
        &self,
        output: &mut [f64],
        score: impl Fn(usize, usize) -> f64 + Sync,
    ) {
        debug_assert_eq!(output.len(), self.queries * self.candidates);
        let chunk = self.candidates / self.partitions
            + usize::from(self.candidates % self.partitions != 0);
        output.par_chunks_mut(self.candidates).enumerate().for_each(|(query, scores)| {
            scores.par_chunks_mut(chunk).enumerate().for_each(|(partition, values)| {
                let start = partition * chunk;
                for (within, value) in values.iter_mut().enumerate() {
                    *value = score(query, start + within);
                }
            });
        });
    }

    /// Scan selected positions in bounded partitions, then merge each query's
    /// partial heaps with the shared finite-score and original-ID ordering.
    /// All schema/filter validation precedes this helper. At most workers
    /// heaps of min(k, partition rows) entries coexist during scanning. The
    /// merged accumulator grows to at most min(k, selected candidates) while
    /// consuming partial heaps; no collection of complete scores is allocated.
    pub(crate) fn rank(
        &self,
        k: usize,
        options: SearchOptions<'_>,
        valid: impl Fn(usize) -> bool + Sync,
        excluded: impl Fn(usize) -> Option<usize> + Sync,
        score: impl Fn(usize, usize) -> f64 + Sync,
    ) -> Vec<Vec<SimilarityMatch>> {
        let k = k.min(self.candidates);
        let partial: Vec<_> = (0..self.queries * self.partitions).into_par_iter()
            .map(|task| {
                let query = task / self.partitions;
                let mut best = BinaryHeap::new();
                if !valid(query) || k == 0 {
                    return best;
                }
                let excluded = excluded(query);
                for position in self.range(task % self.partitions) {
                    let row = options.selection.map_or(position, |selected| selected.indices()[position]);
                    if options.exclude_index == Some(row) || excluded == Some(row) {
                        continue;
                    }
                    let score = score(query, row);
                    if score.is_finite() && options.min_score.map_or(true, |minimum| score >= minimum) {
                        retain_best(&mut best, RankedMatch(SimilarityMatch { index: row, score }), k);
                    }
                }
                best
            }).collect();
        let mut partial = partial.into_iter();
        (0..self.queries).map(|_| {
            let mut best = partial.next().expect("each query has planned partitions");
            for _ in 1..self.partitions {
                for candidate in partial.next().expect("each partition returns one heap") {
                    retain_best(&mut best, candidate, k);
                }
            }
            sorted_matches(best)
        }).collect()
    }
}
