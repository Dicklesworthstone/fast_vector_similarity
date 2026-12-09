//! Observed representatives of labeled groups in a saved similarity index.

use super::{file_tiles::validate_block_rows, invalid, pinned::PinnedSnapshot};
use crate::{pairwise::prepare_pairwise_queries, search::QueryScorer, SimilarityIndex};
use rayon::prelude::*;
use std::{collections::HashMap, hash::Hash, io, path::Path};

struct Members {
    group_of: Vec<usize>,
    rows: Vec<Vec<usize>>,
}

impl Members {
    fn new<L: Eq + Hash>(labels: &[L]) -> Self {
        let mut groups = HashMap::new();
        let mut rows = Vec::<Vec<usize>>::new();
        let mut group_of = Vec::with_capacity(labels.len());
        for (row, label) in labels.iter().enumerate() {
            let id = *groups.entry(label).or_insert_with(|| {
                rows.push(Vec::new());
                rows.len() - 1
            });
            rows[id].push(row);
            group_of.push(id);
        }
        Self { group_of, rows }
    }

    fn peers(&self, row: usize) -> &[usize] {
        &self.rows[self.group_of[row]]
    }
}

// Each score contributes to both endpoints. Replay the parallel results in
// original row order so each sum is independent of the tile boundaries.
fn accumulate(
    first: usize, scorers: &[QueryScorer<'_>], column: usize, candidates: &SimilarityIndex,
    members: &Members, totals: &mut [f64],
) -> io::Result<()> {
    let stop = column + candidates.len();
    let targets: Vec<_> = (first..first + scorers.len()).map(|row| {
        let peers = members.peers(row);
        let start = peers.partition_point(|&peer| peer < column || peer <= row);
        let end = peers.partition_point(|&peer| peer < stop);
        &peers[start..end]
    }).collect();
    let distances: Vec<Vec<f64>> = targets.par_iter().zip(scorers).map(|(ids, scorer)| {
        ids.iter().map(|&peer| {
            let score = candidates.score_with_row_id(scorer, peer - column, peer);
            if score.is_finite() { (1.0 - score).max(0.0) } else { f64::NAN }
        }).collect()
    }).collect();
    for (local, (peers, values)) in targets.into_iter().zip(distances).enumerate() {
        let row = first + local;
        for (&peer, distance) in peers.iter().zip(values) {
            if !distance.is_finite() {
                return Err(invalid(&format!("undefined within-cluster distance for rows {row} and {peer}")));
            }
            totals[row] += distance;
            totals[peer] += distance;
        }
    }
    Ok(())
}

/// Find the original row minimizing summed distance to its own cluster.
/// Returns one medoid ID per distinct label in first-appearance order.
/// Equal sums favor the smallest ID. An empty input yields no medoids, and
/// singleton groups represent themselves even if their scores are undefined.
///
/// Distances use the same seeded pair orientation as the dense pairwise
/// matrix. Only distinct within-cluster pairs are scored. An undefined
/// within-cluster distance is an error naming the offending original rows.
/// Working memory is O(n + b*d + b²) plus metric scratch for block size b
/// and dimension d. The candidate file may be reread for each query block.
/// All scans validate the same pinned snapshot.
pub fn cluster_medoids_file<L: Eq + Hash>(
    path: impl AsRef<Path>, labels: &[L], seed: Option<u64>, block_rows: usize,
) -> io::Result<Vec<usize>> {
    validate_block_rows(block_rows)?;
    let (mut source, reader) = PinnedSnapshot::open(path)?;
    if labels.len() != source.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "expected one cluster label per snapshot row"));
    }
    source.drain_pass(reader, block_rows)?;
    let members = Members::new(labels);
    if members.rows.len() == labels.len() { return Ok((0..labels.len()).collect()); }

    let mut totals = vec![0.0; labels.len()];
    let seed = seed.unwrap_or_else(rand::random);
    let mut queries = source.reader()?;
    let mut first = 0;
    while queries.remaining_rows() != 0 {
        let block = queries.read_chunk(block_rows)?;
        let end = first + block.len();
        // Rows with no higher-ID peers already received their contributions.
        let last_peer = (first..end).filter_map(|row| {
            members.peers(row).last().copied().filter(|&peer| peer > row)
        }).max();
        if let Some(last) = last_peer {
            let scorers = prepare_pairwise_queries(&block, first, seed);
            accumulate(first, &scorers, first, &block, &members, &mut totals)?;
            if last >= end {
                let mut reader = source.reader()?;
                PinnedSnapshot::skip_rows(&mut reader, end, block_rows)?;
                let mut column = end;
                while column <= last {
                    let candidates = reader.read_chunk(block_rows)?;
                    accumulate(first, &scorers, column, &candidates, &members, &mut totals)?;
                    column += candidates.len();
                }
                source.drain_pass(reader, block_rows)?;
            }
        }
        first = end;
    }
    source.validate_pass(queries)?;
    Ok(members.rows.iter().map(|group| {
        *group.iter().min_by(|&&a, &&b| totals[a].total_cmp(&totals[b]).then(a.cmp(&b))).unwrap()
    }).collect())
}
