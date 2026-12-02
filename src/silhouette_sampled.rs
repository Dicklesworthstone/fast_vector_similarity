//! Exact per-row silhouettes for selected anchors against a complete corpus.

use super::{label_error, Groups};
use super::super::{allocation, file_tiles::validate_block_rows, pinned::PinnedSnapshot};
use crate::pairwise::prepare_pairwise_queries;
use crate::SimilarityIndex;
use rayon::prelude::*;
use std::io;
use std::path::Path;

/// Compute exact silhouettes for selected original rows of a saved index.
///
/// Each selected row is compared with every member of every original cluster,
/// preserving full-population denominators. Results follow `sample_indices`
/// order, including repeated IDs; repeated rows are scored only once. Uniformly
/// sampling row IDs and averaging these coefficients estimates the complete
/// mean silhouette without changing the cluster populations. This API performs
/// no sampling itself and preserves the existing pairwise metric seed streams.
///
/// With m distinct selected rows and n corpus rows, only O(m * n) distances are
/// evaluated. Source blocks containing no selected rows perform no scoring.
/// The candidate snapshot is rescanned for each source block that contains an
/// anchor. With block size b, dimension d, and c clusters, working storage is
/// O(n + sample_indices.len() + b * d + b * c), plus metric preparation. No
/// complete distance matrix or complete selected-coordinate matrix is retained.
///
/// Labels must describe the complete snapshot, with between 2 and n - 1
/// distinct groups. Out-of-bounds selected IDs are rejected. Empty selections
/// return an empty vector after label and full snapshot validation. Singleton
/// clusters receive zero. Undefined distances between an anchor and any corpus
/// row fail with their original IDs; unrequested row pairs are not evaluated.
/// Every scan uses the same pinned file identity and validated checksum.
pub fn silhouette_samples_file_selected(
    path: impl AsRef<Path>, labels: &[usize], sample_indices: &[usize],
    seed: Option<u64>, block_rows: usize,
) -> io::Result<Vec<f64>> {
    validate_block_rows(block_rows)?;
    let (mut source, reader) = PinnedSnapshot::open(path)?;
    let groups = Groups::new(labels, source.len())?;
    if let Some(&row) = sample_indices.iter().find(|&&row| row >= source.len()) {
        return Err(label_error(&format!("sample row index {row} is out of bounds for {} rows", source.len())));
    }
    // Establish the identity of the entire input before returning anything or
    // using decoded source blocks across repeated candidate passes.
    source.drain_pass(reader, block_rows)?;
    selected_from_source(&mut source, &groups, sample_indices, seed.unwrap_or_else(rand::random), block_rows)
}

fn selected_from_source(
    source: &mut PinnedSnapshot, groups: &Groups, sample_indices: &[usize],
    seed: u64, block_rows: usize,
) -> io::Result<Vec<f64>> {
    debug_assert!(source.is_validated());
    let mut output = Vec::new();
    output.try_reserve_exact(sample_indices.len()).map_err(allocation)?;
    output.resize(sample_indices.len(), 0.0);
    if sample_indices.is_empty() { return Ok(output); }

    let mut requested = Vec::new();
    requested.try_reserve_exact(sample_indices.len()).map_err(allocation)?;
    requested.extend(sample_indices.iter().enumerate().map(|(position, &row)| (row, position)));
    requested.sort_unstable();

    let mut queries = source.reader()?;
    let mut row_offset = 0;
    let mut next = 0;
    while queries.remaining_rows() != 0 {
        let query = queries.read_chunk(block_rows)?;
        let stop = row_offset + query.len();
        let first = next;
        while next < requested.len() && requested[next].0 < stop { next += 1; }
        if first != next {
            let mut local_rows = Vec::new();
            for &(row, _) in &requested[first..next] {
                let local = row - row_offset;
                if local_rows.last() != Some(&local) {
                    local_rows.try_reserve(1).map_err(allocation)?;
                    local_rows.push(local);
                }
            }
            let coefficients = evaluate_block(source, groups, &query, row_offset, &local_rows, seed, block_rows)?;
            for &(row, position) in &requested[first..next] {
                let local = local_rows.binary_search(&(row - row_offset))
                    .expect("requested row belongs to this anchor block");
                output[position] = coefficients[local];
            }
        }
        row_offset = stop;
    }
    source.validate_pass(queries)?;
    Ok(output)
}

fn evaluate_block(
    source: &mut PinnedSnapshot, groups: &Groups, queries: &SimilarityIndex,
    row_offset: usize, local_rows: &[usize], seed: u64, block_rows: usize,
) -> io::Result<Vec<f64>> {
    let cluster_count = groups.sizes.len();
    let cells = local_rows.len().checked_mul(cluster_count)
        .ok_or_else(|| label_error("cluster accumulators exceed addressable memory"))?;
    let mut totals = Vec::new();
    totals.try_reserve_exact(cells).map_err(allocation)?;
    totals.resize(cells, 0.0);
    // Reuse the established pairwise seed derivation and metric preparation.
    // The bounded source block is prepared once, but only selected rows score.
    let query_scorers = prepare_pairwise_queries(queries, row_offset, seed);
    let largest_anchor = row_offset + local_rows[local_rows.len() - 1];
    let mut reader = source.reader()?;
    let mut column_offset = 0;
    while reader.remaining_rows() != 0 {
        let candidates = reader.read_chunk(block_rows)?;
        // Earlier-ID candidates become the canonical query for lower-triangle
        // cells. Their preparation is shared by every anchor in this block.
        let candidate_scorers = (column_offset < largest_anchor)
            .then(|| prepare_pairwise_queries(&candidates, column_offset, seed));
        totals.par_chunks_mut(cluster_count).enumerate().try_for_each(|(anchor, sums)| {
            let local = local_rows[anchor];
            let original = row_offset + local;
            for candidate in 0..candidates.len() {
                let candidate_id = column_offset + candidate;
                let distance = if original == candidate_id {
                    0.0
                } else {
                    let score = if original < candidate_id {
                        candidates.score_with_row_id(&query_scorers[local], candidate, candidate_id)
                    } else {
                        queries.score_with_row_id(
                            &candidate_scorers.as_ref().expect("earlier rows have scorers")[candidate],
                            local, original,
                        )
                    };
                    if score.is_finite() { (1.0 - score).max(0.0) } else { score }
                };
                if !distance.is_finite() || distance < 0.0 {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, format!(
                        "invalid pairwise distance for rows {original} and {candidate_id}: {distance}"
                    )));
                }
                // Candidate IDs are visited in ascending order, preserving
                // the exact full-evaluation floating-point reduction order.
                sums[groups.row_group[candidate_id]] += distance;
            }
            Ok(())
        })?;
        column_offset += candidates.len();
    }
    source.validate_pass(reader)?;
    Ok(totals.chunks_exact(cluster_count).zip(local_rows)
        .map(|(sums, &local)| groups.coefficient(row_offset + local, sums)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SimilarityMeasure;
    use ndarray::array;
    use std::fs;

    #[test]
    fn selected_evaluation_keeps_pinned_identity_and_rejects_in_place_rewrites() {
        let folder = std::env::temp_dir().join(format!("fvs-silhouette-selected-pin-{}", rand::random::<u64>()));
        fs::create_dir(&folder).unwrap();
        let path = folder.join("original.fvs");
        let moved = folder.join("pinned.fvs");
        let original = SimilarityIndex::new(array![[1., 0.], [1., 1.], [0., 1.], [-1., 0.]], SimilarityMeasure::CosineSimilarity);
        let changed = SimilarityIndex::new(array![[0., 1.], [1., 0.], [1., 1.], [1., 0.]], SimilarityMeasure::CosineSimilarity);
        let labels = [0, 0, 1, 1];
        original.save(&path).unwrap();
        let expected = silhouette_samples_file_selected(&path, &labels, &[3, 0], Some(7), 2).unwrap();
        let groups = Groups::new(&labels, 4).unwrap();
        let (mut source, reader) = PinnedSnapshot::open(&path).unwrap();
        source.drain_pass(reader, 2).unwrap();
        fs::rename(&path, &moved).unwrap();
        changed.save(&path).unwrap();
        assert_eq!(selected_from_source(&mut source, &groups, &[3, 0], 7, 2).unwrap(), expected);
        changed.write_to(fs::File::create(&moved).unwrap()).unwrap();
        assert_eq!(selected_from_source(&mut source, &groups, &[3, 0], 7, 2).unwrap_err().kind(), io::ErrorKind::InvalidData);
        drop(source);
        fs::remove_dir_all(folder).unwrap();
    }
}
