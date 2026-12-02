//! Borrowed angular-bucket union and bounded top-k scoring.

use super::CosineLshIndex;
use crate::search::{retain_best, sorted_matches, RankedMatch};
use crate::{SearchOptions, SimilarityMatch};
use ndarray::ArrayView1;
use rayon::prelude::*;
use std::{cmp::Reverse, collections::BinaryHeap};

// Only single-query calls use this fixed-size staging buffer. Query batches
// and graph rows parallelize across queries and score their unions directly.
const SCORE_BLOCK: usize = 1024;

/// One bucket's eligible rows, always in ascending original row order.
struct BucketRows<'a> {
    postings: &'a [(u64, usize)],
    selection: Option<&'a [usize]>,
    position: usize,
    scan_selection: bool,
    exclusion: Option<usize>,
    query_exclusion: Option<usize>,
}

impl<'a> BucketRows<'a> {
    fn new(postings: &'a [(u64, usize)], options: SearchOptions<'a>, query_exclusion: Option<usize>) -> Self {
        let selection = options.selection.map(|selection| {
            let selected = selection.indices();
            if postings.is_empty() { return &selected[..0]; }
            let first = selected.partition_point(|&row| row < postings[0].1);
            let last = selected.partition_point(|&row| row <= postings[postings.len() - 1].1);
            &selected[first..last]
        });
        let scan_selection = selection.is_some_and(|selected| selected.len() < postings.len());
        Self { postings, selection, position: 0, scan_selection,
            exclusion: options.exclude_index, query_exclusion }
    }
}

impl Iterator for BucketRows<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        loop {
            let row = if self.scan_selection {
                *self.selection.expect("a selected-side scan has a selection").get(self.position)?
            } else {
                self.postings.get(self.position)?.1
            };
            self.position += 1;
            if Some(row) == self.exclusion || Some(row) == self.query_exclusion { continue; }
            let eligible = if self.scan_selection {
                self.postings.binary_search_by_key(&row, |&(_, id)| id).is_ok()
            } else {
                self.selection.map_or(true, |selected| selected.binary_search(&row).is_ok())
            };
            if eligible { return Some(row); }
        }
    }
}

/// K-way union of borrowed, sorted bucket rows. The heap stores one next row
/// per nonempty eligible bucket; repeated IDs are consumed before yielding.
/// Storage follows the number of probed buckets, not the number of candidates.
struct BucketUnion<'a> {
    buckets: Vec<BucketRows<'a>>,
    frontier: BinaryHeap<Reverse<(usize, usize)>>,
}

impl<'a> BucketUnion<'a> {
    fn new(index: &'a CosineLshIndex, query: ArrayView1<'_, f64>, probes: usize,
           options: SearchOptions<'a>, query_exclusion: Option<usize>) -> Self {
        let mut union = Self { buckets: Vec::new(), frontier: BinaryHeap::new() };
        for table in index.tables.iter() {
            table.probe_keys(query, probes, |key| {
                let mut rows = BucketRows::new(table.bucket(key), options, query_exclusion);
                if let Some(first) = rows.next() {
                    let bucket = union.buckets.len();
                    union.buckets.push(rows);
                    union.frontier.push(Reverse((first, bucket)));
                }
            });
        }
        union
    }
}

impl Iterator for BucketUnion<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        let row = self.frontier.peek()?.0.0;
        while self.frontier.peek().is_some_and(|entry| entry.0.0 == row) {
            let Reverse((_, bucket)) = self.frontier.pop().expect("peek found a bucket head");
            if let Some(next) = self.buckets[bucket].next() {
                self.frontier.push(Reverse((next, bucket)));
            }
        }
        Some(row)
    }
}

impl CosineLshIndex {
    // Callers validate the index/query, probes, filters and exclusions and
    // supply precisely the existing directed or canonical pairwise scorer.
    // Candidate APIs keep their materialized-selection contract separately.
    pub(super) fn rank_angular_candidates(
        &self, query: ArrayView1<'_, f64>, k: usize, probes: usize,
        options: SearchOptions<'_>, query_exclusion: Option<usize>, parallel: bool,
        score: impl Fn(usize) -> f64 + Sync,
    ) -> Vec<SimilarityMatch> {
        let k = k.min(options.candidate_count(self.len()));
        if k == 0 { return Vec::new(); }
        let mut candidates = BucketUnion::new(self, query, probes, options, query_exclusion);
        let mut best = BinaryHeap::new();
        let mut retain = |entry: SimilarityMatch| {
            if entry.score.is_finite() && options.min_score.map_or(true, |minimum| entry.score >= minimum) {
                retain_best(&mut best, RankedMatch(entry), k);
            }
        };
        if parallel && rayon::current_num_threads() > 1 {
            let mut block = Vec::with_capacity(SCORE_BLOCK);
            loop {
                block.extend(candidates.by_ref().take(SCORE_BLOCK)
                    .map(|index| SimilarityMatch { index, score: 0.0 }));
                if block.is_empty() { break; }
                block.par_iter_mut().for_each(|entry| entry.score = score(entry.index));
                for entry in block.drain(..) { retain(entry); }
            }
        } else {
            for index in candidates { retain(SimilarityMatch { index, score: score(index) }); }
        }
        sorted_matches(best)
    }
}
