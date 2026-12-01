//! Exact cluster evaluation over a pinned snapshot, in bounded batches of rows.

use super::PairwiseFileTiles;
use std::collections::HashMap;
use std::io;
use std::path::Path;

fn label_error(reason: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, reason)
}

struct Groups {
    row_group: Vec<usize>,
    sizes: Vec<usize>,
}

impl Groups {
    fn new(labels: &[usize], rows: usize) -> io::Result<Self> {
        if labels.len() != rows {
            return Err(label_error("expected one cluster label per snapshot row"));
        }
        let mut ids = HashMap::new();
        let mut sizes = Vec::new();
        let mut row_group = Vec::with_capacity(rows);
        for label in labels {
            let group = *ids.entry(label).or_insert_with(|| {
                sizes.push(0);
                sizes.len() - 1
            });
            sizes[group] += 1;
            row_group.push(group);
        }
        if sizes.len() < 2 || sizes.len() >= rows {
            return Err(label_error("silhouette requires between 2 and n_rows - 1 distinct labels"));
        }
        Ok(Self { row_group, sizes })
    }

    fn coefficient(&self, row: usize, sums: &[f64]) -> f64 {
        let group = self.row_group[row];
        let size = self.sizes[group];
        if size == 1 {
            return 0.0;
        }
        let within = sums[group] / (size - 1) as f64;
        let nearest = sums.iter().zip(&self.sizes).enumerate()
            .filter(|(i, _)| *i != group)
            .map(|(_, (&sum, &count))| sum / count as f64)
            .fold(f64::INFINITY, f64::min);
        let scale = nearest.max(within);
        if scale == 0.0 { 0.0 } else { (nearest - within) / scale }
    }
}

fn evaluate(
    path: &Path, labels: &[usize], seed: Option<u64>, block_rows: usize,
    mut record: impl FnMut(f64),
) -> io::Result<()> {
    let mut tiles = PairwiseFileTiles::open(path, seed, block_rows, true)?;
    let groups = Groups::new(labels, tiles.total_rows())?;
    let cluster_count = groups.sizes.len();
    let mut sums = Vec::new();
    // Complete one query block against every candidate block, in ascending
    // candidate row order. Per-row addition order is independent of tile size.
    while !tiles.is_closed() {
        let Some((row, column, tile)) = tiles.next_row_tile()? else { break };
        if column == 0 {
            let cells = tile.nrows().checked_mul(cluster_count)
                .ok_or_else(|| label_error("cluster accumulators exceed addressable memory"))?;
            sums.clear();
            sums.try_reserve_exact(cells).map_err(super::allocation)?;
            sums.resize(cells, 0.0);
        }
        let last_column = column + tile.ncols() == labels.len();
        for (i, (values, totals)) in tile.rows().into_iter().zip(sums.chunks_exact_mut(cluster_count)).enumerate() {
            let source = row + i;
            for (j, &distance) in values.iter().enumerate() {
                let candidate = column + j;
                if !distance.is_finite() || distance < 0.0 {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, format!(
                        "invalid pairwise distance for rows {source} and {candidate}: {distance}"
                    )));
                }
                totals[groups.row_group[candidate]] += distance;
            }
            if last_column {
                record(groups.coefficient(source, totals));
            }
        }
    }
    Ok(())
}

/// Compute one silhouette coefficient per saved row. Labels may use any
/// usize values, in snapshot order. Distances follow the seeded pairwise
/// distance matrix exactly. Singleton clusters receive zero. Undefined
/// pairwise distances fail the calculation with their row IDs.
pub fn silhouette_samples_file(
    path: impl AsRef<Path>, labels: &[usize], seed: Option<u64>, block_rows: usize,
) -> io::Result<Vec<f64>> {
    let mut scores = Vec::new();
    evaluate(path.as_ref(), labels, seed, block_rows, |score| scores.push(score))?;
    Ok(scores)
}

/// Compute the mean silhouette over a saved index, retaining one score tile
/// and one row block's cluster totals. Results are returned after validation.
pub fn silhouette_score_file(
    path: impl AsRef<Path>, labels: &[usize], seed: Option<u64>, block_rows: usize,
) -> io::Result<f64> {
    let mut sum = 0.0;
    evaluate(path.as_ref(), labels, seed, block_rows, |score| sum += score)?;
    Ok(sum / labels.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_rust_labels_need_only_one_total_per_distinct_cluster() {
        let groups = Groups::new(&[usize::MAX, 7, usize::MAX, 7, 100_000], 5).unwrap();
        assert_eq!(groups.sizes, [2, 2, 1]);
        assert_eq!(groups.coefficient(0, &[1.0, 6.0, 4.0]), 2.0 / 3.0);
        assert_eq!(groups.coefficient(4, &[6.0, 4.0, 0.0]), 0.0);
    }
}
