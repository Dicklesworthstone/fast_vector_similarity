//! Exact per-row silhouettes for selected anchors against a complete corpus.

use super::{label_error, Groups};
use super::super::{allocation, file_tiles::validate_block_rows, pinned::PinnedSnapshot};
use crate::pairwise::prepare_pairwise_queries;
use crate::search::QueryScorer;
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
/// evaluated. Up to b distinct anchors share a candidate pass regardless of
/// their original positions, yielding ceil(m / b) candidate passes. One
/// sequential anchor read and the initial validation pass are additional.
/// With block size b, dimension d, and c clusters, working storage is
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
    let (selected, scores) = selected_coefficients(path.as_ref(), [labels], sample_indices, seed, block_rows)?;
    let mut output = Vec::new();
    output.try_reserve_exact(sample_indices.len()).map_err(allocation)?;
    output.extend(selected.positions.iter().map(|&row| scores[row]));
    Ok(output)
}

const EMPTY_MEAN: &str = "sample_indices must contain at least one row for a mean silhouette";

/// Mean silhouette for selected original rows, comparing each distinct row with
/// the complete corpus once. Repeated IDs count repeatedly in the requested
/// summation order. Only one coefficient per distinct anchor is retained.
/// An empty selection fails after validating the labels and complete snapshot.
pub fn silhouette_score_file_selected(
    path: impl AsRef<Path>, labels: &[usize], sample_indices: &[usize],
    seed: Option<u64>, block_rows: usize,
) -> io::Result<f64> {
    let (selected, scores) = selected_coefficients(path.as_ref(), [labels], sample_indices, seed, block_rows)?;
    if selected.positions.is_empty() {
        return Err(label_error(EMPTY_MEAN));
    }
    Ok(selected.mean(&scores))
}

/// Compare clusterings using exact silhouettes for the same selected rows.
///
/// Returns one mean per labeling in input order. Each labeling describes every
/// original snapshot row, with between two and n - 1 distinct clusters. Every
/// selected anchor uses all members of each original cluster, not a clustering
/// restricted to the sample. Sample indices may be unsorted and repeated;
/// repeats count repeatedly in the mean but do not repeat distance scoring.
/// At least one labeling and at least one selected row are required.
///
/// Each anchor-candidate distance is evaluated once and shared by all labelings,
/// preserving canonical pair orientation, original row IDs, and seeded metric
/// streams. Each mean has the same floating-point reduction order as averaging
/// the corresponding [`silhouette_samples_file_selected`] result. An omitted
/// seed is drawn once for the whole comparison.
///
/// With m distinct anchors, n corpus rows, p labelings, block size b, dimension
/// d, and C total clusters across all labelings, metric work is O(m * n), not
/// O(p * m * n). Cluster updates still cost O(p * m * n). Working storage is
/// O(p * n + sample_indices.len() + b * d + b * C), plus metric preparation;
/// it includes one coefficient per distinct anchor and labeling, never an
/// m-by-n distance matrix. Every scan validates the same pinned snapshot.
/// Undefined distances involving an anchor fail with their original row IDs;
/// unselected pairs are not evaluated.
pub fn silhouette_scores_file_selected<L: AsRef<[usize]>>(
    path: impl AsRef<Path>, labelings: &[L], sample_indices: &[usize],
    seed: Option<u64>, block_rows: usize,
) -> io::Result<Vec<f64>> {
    validate_block_rows(block_rows)?;
    if sample_indices.is_empty() {
        return Err(label_error(EMPTY_MEAN));
    }
    let (selected, scores) = selected_coefficients(
        path.as_ref(), labelings.iter().map(AsRef::as_ref), sample_indices, seed, block_rows,
    )?;
    let mut means = Vec::new();
    means.try_reserve_exact(labelings.len()).map_err(allocation)?;
    for coefficients in scores.chunks_exact(selected.rows.len()) {
        means.push(selected.mean(coefficients));
    }
    Ok(means)
}

struct Selection {
    // Sorted distinct original IDs, followed by the requested-position mapping.
    // Keep one score per distinct row/partition, not one per duplicate request.
    rows: Vec<usize>,
    positions: Vec<usize>,
}

impl Selection {
    // Replay the caller's order rather than multiplying each score by its
    // frequency: even mathematically equivalent regrouping can round differently.
    fn mean(&self, coefficients: &[f64]) -> f64 {
        debug_assert!(!self.positions.is_empty());
        let sum: f64 = self.positions.iter().map(|&row| coefficients[row]).sum();
        sum / self.positions.len() as f64
    }

    fn new(sample_indices: &[usize], rows: usize) -> io::Result<Self> {
        if let Some(&row) = sample_indices.iter().find(|&&row| row >= rows) {
            return Err(label_error(&format!("sample row index {row} is out of bounds for {rows} rows")));
        }
        let mut selected = Vec::new();
        selected.try_reserve_exact(sample_indices.len()).map_err(allocation)?;
        selected.extend_from_slice(sample_indices);
        selected.sort_unstable();
        selected.dedup();
        let mut positions = Vec::new();
        positions.try_reserve_exact(sample_indices.len()).map_err(allocation)?;
        positions.extend(sample_indices.iter().map(|row| {
            selected.binary_search(row).expect("each requested row is selected")
        }));
        Ok(Self { rows: selected, positions })
    }
}

fn selected_coefficients<'a>(
    path: &Path, labelings: impl IntoIterator<Item = &'a [usize]>, sample_indices: &[usize],
    seed: Option<u64>, block_rows: usize,
) -> io::Result<(Selection, Vec<f64>)> {
    let (mut source, groups, selected) = prepare_selection(path, labelings, sample_indices, block_rows)?;
    let scores = selected_from_source(
        &mut source, &groups, &selected, seed.unwrap_or_else(rand::random), block_rows,
    )?;
    Ok((selected, scores))
}

fn prepare_selection<'a>(
    path: &Path, labelings: impl IntoIterator<Item = &'a [usize]>,
    sample_indices: &[usize], block_rows: usize,
) -> io::Result<(PinnedSnapshot, Vec<Groups>, Selection)> {
    validate_block_rows(block_rows)?;
    let (mut source, reader) = PinnedSnapshot::open(path)?;
    let groups = labelings.into_iter().map(|labels| Groups::new(labels, source.len()))
        .collect::<io::Result<Vec<_>>>()?;
    if groups.is_empty() {
        return Err(label_error("expected at least one clustering"));
    }
    let selected = Selection::new(sample_indices, source.len())?;
    // Establish the identity of the entire input before returning anything or
    // using decoded source blocks across repeated candidate passes.
    source.drain_pass(reader, block_rows)?;
    Ok((source, groups, selected))
}

fn selected_from_source(
    source: &mut PinnedSnapshot, groups: &[Groups], selected: &Selection,
    seed: u64, block_rows: usize,
) -> io::Result<Vec<f64>> {
    debug_assert!(source.is_validated());
    debug_assert!(!groups.is_empty());
    let cells = selected.rows.len().checked_mul(groups.len())
        .ok_or_else(|| label_error("selected silhouette scores exceed addressable memory"))?;
    let mut output = Vec::new();
    output.try_reserve_exact(cells).map_err(allocation)?;
    output.resize(cells, 0.0);
    if selected.rows.is_empty() { return Ok(output); }

    let mut queries = source.reader()?;
    let mut next_row = 0;
    for (batch_number, ids) in selected.rows.chunks(block_rows).enumerate() {
        let mut anchors = Vec::new();
        anchors.try_reserve_exact(ids.len()).map_err(allocation)?;
        let mut remaining = ids;
        while let Some(&first) = remaining.first() {
            // Decode each contiguous selected run as one small prepared index.
            // Gaps still contribute to source validation, but never consume an
            // anchor slot. No concatenation or copying of prepared rows is needed.
            PinnedSnapshot::skip_rows(&mut queries, first - next_row, block_rows)?;
            let count = remaining.windows(2).take_while(|w| w[1] - w[0] == 1).count() + 1;
            let index = queries.read_chunk(count)?;
            let scorers = prepare_pairwise_queries(&index, first, seed);
            for (local, scorer) in scorers.into_iter().enumerate() {
                anchors.push(Anchor { original: first + local, local, index: index.clone(), scorer });
            }
            next_row = first + count;
            remaining = &remaining[count..];
        }
        let coefficients = evaluate_block(source, groups, &anchors, seed, block_rows)?;
        let first = batch_number * block_rows;
        for (anchor, values) in coefficients.chunks_exact(groups.len()).enumerate() {
            for (partition, &score) in values.iter().enumerate() {
                output[partition * selected.rows.len() + first + anchor] = score;
            }
        }
    }
    // The last selected row may occur well before EOF. Check the remaining
    // source records and checksum against the same pinned snapshot.
    source.drain_pass(queries, block_rows)?;
    Ok(output)
}

struct Anchor {
    original: usize,
    local: usize,
    // Clones share one run's immutable storage. The scorer handles upper
    // triangle pairs; the index and local row handle lower triangle pairs.
    index: SimilarityIndex,
    scorer: QueryScorer<'static>,
}

fn evaluate_block(
    source: &mut PinnedSnapshot, groups: &[Groups], anchors: &[Anchor],
    seed: u64, block_rows: usize,
) -> io::Result<Vec<f64>> {
    // Lay out all partitions' cluster sums contiguously for each anchor. Rayon
    // owns disjoint anchor accumulators; each scored distance updates every
    // labeling before moving to the next candidate, with no score matrix.
    let mut layout = Vec::new();
    layout.try_reserve_exact(groups.len()).map_err(allocation)?;
    let mut cluster_count = 0usize;
    for group in groups {
        layout.push((cluster_count, group));
        cluster_count = cluster_count.checked_add(group.sizes.len())
            .ok_or_else(|| label_error("cluster accumulators exceed addressable memory"))?;
    }
    let cells = anchors.len().checked_mul(cluster_count)
        .ok_or_else(|| label_error("cluster accumulators exceed addressable memory"))?;
    let mut totals = Vec::new();
    totals.try_reserve_exact(cells).map_err(allocation)?;
    totals.resize(cells, 0.0);
    let largest_anchor = anchors.last().expect("nonempty anchor batch").original;
    let mut reader = source.reader()?;
    #[cfg(test)]
    tests::CANDIDATE_PASSES.with(|passes| passes.set(passes.get() + 1));
    let mut column_offset = 0;
    while reader.remaining_rows() != 0 {
        let candidates = reader.read_chunk(block_rows)?;
        // Earlier-ID candidates become the canonical query for lower-triangle
        // cells. Their preparation is shared by every anchor in this block.
        let candidate_scorers = (column_offset < largest_anchor)
            .then(|| prepare_pairwise_queries(&candidates, column_offset, seed));
        totals.par_chunks_mut(cluster_count).enumerate().try_for_each(|(anchor, sums)| {
            let anchor = &anchors[anchor];
            let original = anchor.original;
            for candidate in 0..candidates.len() {
                let candidate_id = column_offset + candidate;
                let distance = if original == candidate_id {
                    0.0
                } else {
                    let score = if original < candidate_id {
                        candidates.score_with_row_id(&anchor.scorer, candidate, candidate_id)
                    } else {
                        anchor.index.score_with_row_id(
                            &candidate_scorers.as_ref().expect("earlier rows have scorers")[candidate],
                            anchor.local, original,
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
                for &(offset, group) in &layout {
                    sums[offset + group.row_group[candidate_id]] += distance;
                }
            }
            Ok(())
        })?;
        column_offset += candidates.len();
    }
    source.validate_pass(reader)?;
    let cells = anchors.len().checked_mul(groups.len())
        .ok_or_else(|| label_error("selected silhouette scores exceed addressable memory"))?;
    let mut coefficients = Vec::new();
    coefficients.try_reserve_exact(cells).map_err(allocation)?;
    for (sums, anchor) in totals.chunks_exact(cluster_count).zip(anchors) {
        for &(offset, group) in &layout {
            coefficients.push(group.coefficient(anchor.original, &sums[offset..offset + group.sizes.len()]));
        }
    }
    Ok(coefficients)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SimilarityMeasure;
    use ndarray::array;
    use std::fs;

    // Candidate readers are opened on the calling thread; worker tasks only
    // compute scores. Per-thread counters isolate this test from parallel tests.
    thread_local! {
        pub(super) static CANDIDATE_PASSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[test]
    fn scattered_and_contiguous_anchors_share_candidate_passes() {
        let path = std::env::temp_dir().join(format!("fvs-packed-silhouette-{}.fvs", rand::random::<u64>()));
        let rows = ndarray::Array2::from_shape_fn((43, 23), |(r, c)| {
            ((c * c + (r + 3) * c + 7 * r) % 31) as f64
        });
        let index = SimilarityIndex::new(rows, SimilarityMeasure::JensenShannonDependencyMeasure);
        index.save(&path).unwrap();
        let labels: Vec<usize> = (0..43).map(|row| row % 3).collect();
        let seed = Some(2027);
        let full = crate::silhouette_samples_file(&path, &labels, seed, 7).unwrap();
        // Seven distinct IDs spread across seven three-row source blocks. The
        // sorted run at 8,9 straddles two ordinary source blocks. Repetitions
        // and the tail after row 37 test mapping and complete validation.
        let ids = [37, 8, 1, 16, 9, 24, 31, 8, 37];
        for (block, expected_passes) in [(1, 7), (3, 3), (8, 1)] {
            CANDIDATE_PASSES.with(|passes| passes.set(0));
            let actual = silhouette_samples_file_selected(&path, &labels, &ids, seed, block).unwrap();
            assert_eq!(actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                       ids.map(|row| full[row].to_bits()));
            assert_eq!(CANDIDATE_PASSES.with(|passes| passes.get()), expected_passes);
        }
        fs::remove_file(path).unwrap();
    }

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
        let groups = [Groups::new(&labels, 4).unwrap()];
        let selected = Selection::new(&[3, 0], 4).unwrap();
        let (mut source, reader) = PinnedSnapshot::open(&path).unwrap();
        source.drain_pass(reader, 2).unwrap();
        fs::rename(&path, &moved).unwrap();
        changed.save(&path).unwrap();
        let scores = selected_from_source(&mut source, &groups, &selected, 7, 2).unwrap();
        let actual: Vec<_> = selected.positions.iter().map(|&row| scores[row]).collect();
        assert_eq!(actual, expected);
        changed.write_to(fs::File::create(&moved).unwrap()).unwrap();
        assert_eq!(selected_from_source(&mut source, &groups, &selected, 7, 2).unwrap_err().kind(), io::ErrorKind::InvalidData);
        drop(source);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn selected_comparisons_share_pinned_identity_across_every_partition() {
        let folder = std::env::temp_dir().join(format!("fvs-silhouette-many-pin-{}", rand::random::<u64>()));
        fs::create_dir(&folder).unwrap();
        let path = folder.join("original.fvs");
        let moved = folder.join("pinned.fvs");
        let original = SimilarityIndex::new(array![[1., 0.], [1., 1.], [0., 1.], [-1., 0.]], SimilarityMeasure::CosineSimilarity);
        let changed = SimilarityIndex::new(array![[0., 1.], [1., 0.], [1., 1.], [1., 0.]], SimilarityMeasure::CosineSimilarity);
        let labelings = [[0, 0, 1, 1], [0, 1, 1, 1]];
        let sample_indices = [3, 0, 3];
        original.save(&path).unwrap();
        let expected = silhouette_scores_file_selected(&path, &labelings, &sample_indices, Some(7), 2).unwrap();
        let (mut source, groups, selected) = prepare_selection(
            &path, labelings.iter().map(|labels| &labels[..]), &sample_indices, 2,
        ).unwrap();
        fs::rename(&path, &moved).unwrap();
        changed.save(&path).unwrap();
        let scores = selected_from_source(&mut source, &groups, &selected, 7, 2).unwrap();
        let actual: Vec<_> = scores.chunks_exact(selected.rows.len()).map(|partition| {
            selected.positions.iter().map(|&row| partition[row]).sum::<f64>() / sample_indices.len() as f64
        }).collect();
        assert_eq!(actual, expected);
        assert_ne!(silhouette_scores_file_selected(&path, &labelings, &sample_indices, Some(7), 2).unwrap(), expected);
        changed.write_to(fs::File::create(&moved).unwrap()).unwrap();
        assert_eq!(selected_from_source(&mut source, &groups, &selected, 7, 2).unwrap_err().kind(), io::ErrorKind::InvalidData);
        drop(source);
        fs::remove_dir_all(folder).unwrap();
    }
}
