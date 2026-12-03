//! Immutable corpus growth without recomputing existing angular signatures.

use super::{CosineLshError, CosineLshIndex, Table, LSH_STREAM};
use crate::index::Corpus;
use crate::{SearchError, SimilarityIndex, SimilarityMeasure};
use ndarray::Array2;
use rayon::prelude::*;
use std::sync::Arc;

fn reserved<T>(len: usize) -> Result<Vec<T>, CosineLshError> {
    let mut values = Vec::new();
    values.try_reserve_exact(len).map_err(|_| CosineLshError::AppendCapacity)?;
    Ok(values)
}

fn coordinates(index: &SimilarityIndex) -> (&Array2<f64>, &[f64]) {
    let Corpus::Coordinates { candidates, prepared_norms: Some(norms) } = index.corpus.as_ref()
        else { unreachable!("validated cosine indexes contain prepared coordinates and norms") };
    (candidates, norms)
}

fn concatenate(left: &SimilarityIndex, right: &SimilarityIndex) -> Result<SimilarityIndex, CosineLshError> {
    if left.is_empty() { return Ok(right.clone()); }
    let rows = left.len().checked_add(right.len()).ok_or(CosineLshError::AppendCapacity)?;
    let cells = rows.checked_mul(left.dimensions()).ok_or(CosineLshError::AppendCapacity)?;
    // ndarray also requires the nonzero dimensions' product to fit in isize,
    // even for zero-width matrices whose coordinate allocation is empty.
    if rows > isize::MAX as usize || cells > isize::MAX as usize / std::mem::size_of::<f64>() {
        return Err(CosineLshError::AppendCapacity);
    }
    let (left_rows, left_norms) = coordinates(left);
    let (right_rows, right_norms) = coordinates(right);
    let mut values = reserved(cells)?;
    // Logical iteration preserves row/coordinate order for reversed, strided,
    // and column-major prepared matrices. Copy bits, never normalize again.
    values.extend(left_rows.iter().copied());
    values.extend(right_rows.iter().copied());
    let mut norms = reserved(rows)?;
    norms.extend_from_slice(left_norms);
    norms.extend_from_slice(right_norms);
    let candidates = Array2::from_shape_vec((rows, left.dimensions()), values)
        .map_err(|_| CosineLshError::AppendCapacity)?;
    Ok(SimilarityIndex {
        corpus: Arc::new(Corpus::Coordinates { candidates, prepared_norms: Some(norms) }),
        measure: SimilarityMeasure::CosineSimilarity,
    })
}

impl Table {
    fn with_appended_rows(
        &self, rows: &Array2<f64>, norms: &[f64], offset: usize, valid_rows: usize,
        bits: usize, seed: u64,
    ) -> Result<Self, CosineLshError> {
        if self.planes.is_empty() {
            // Never-initialized corpora have no planes. Previously populated
            // generations retain their actual planes even after all rows are
            // removed; refill those using the ordinary merge path below.
            let mut table = Self::build(rows, norms, bits, seed);
            for (_, row) in &mut table.postings { *row += offset; }
            return Ok(table);
        }
        let mut added = reserved(valid_rows)?;
        for (row, &norm) in norms.iter().enumerate() {
            if norm.is_finite() && norm > 0.0 {
                added.push((self.signature(rows.row(row), |_, _| {}), offset + row));
            }
        }
        added.sort_unstable();
        let count = self.postings.len().checked_add(added.len()).ok_or(CosineLshError::AppendCapacity)?;
        let mut postings = reserved(count)?;
        let (mut old, mut new) = (0, 0);
        // Both sources are strictly sorted; merging is linear in total valid
        // rows. In particular, old signatures are neither hashed nor sorted.
        while old < self.postings.len() && new < added.len() {
            if self.postings[old] < added[new] {
                postings.push(self.postings[old]);
                old += 1;
            } else {
                postings.push(added[new]);
                new += 1;
            }
        }
        postings.extend_from_slice(&self.postings[old..]);
        postings.extend_from_slice(&added[new..]);
        let mut planes = reserved(self.planes.len())?;
        planes.extend_from_slice(&self.planes);
        Ok(Self { planes, postings })
    }
}

impl CosineLshIndex {
    /// Return a new angular index with raw candidate rows appended.
    ///
    /// Only the incoming rows are normalized and hashed. Existing corpus IDs,
    /// prepared coordinates, norms, and actual hyperplane bits are preserved;
    /// the first new row has ID `self.len()`. Zero/non-finite rows still occupy
    /// IDs but have no postings. The original index and its iterators remain
    /// usable and unchanged. Dimensions are checked even for an empty append.
    pub fn with_appended(&self, candidates: Array2<f64>) -> Result<Self, CosineLshError> {
        crate::search::validate_dimensions(candidates.ncols(), self.dimensions())?;
        self.with_appended_index(&SimilarityIndex::new(candidates, SimilarityMeasure::CosineSimilarity))
    }

    /// Append an already prepared cosine corpus without repeating normalization.
    ///
    /// Existing hyperplanes are reused exactly, including those restored from
    /// snapshots; the saved seed is not used to reconstruct them. Tables that
    /// have never contained a valid row initialize planes from the configured
    /// seed. Previously populated tables retain their planes after deletion. Appending
    /// in several batches gives the same buckets, score bits, and persisted
    /// bytes as a single construction with that data and those actual planes.
    ///
    /// This is an immutable extension, not an in-place update: contiguous
    /// coordinates and sorted postings are copied into a new index. With N old
    /// rows, M appended rows, D dimensions, T tables and B bits, it avoids the
    /// old O(T*B*D*N) hashing work. New work is O((N+M)*D + T*(B*D*M +
    /// M*log(M) + N + M)), plus copying T*B*D plane coefficients. Peak storage
    /// includes both generations; append in useful batches rather than one
    /// row at a time. An empty append shares the original storage, and an
    /// all-undefined append shares the old tables. Rebuild candidate selections
    /// against the returned index's new length before using them as filters.
    pub fn with_appended_index(&self, candidates: &SimilarityIndex) -> Result<Self, CosineLshError> {
        if candidates.measure() != SimilarityMeasure::CosineSimilarity {
            return Err(SearchError::IndexMeasureMismatch {
                expected: SimilarityMeasure::CosineSimilarity, actual: candidates.measure(),
            }.into());
        }
        crate::search::validate_dimensions(candidates.dimensions(), self.dimensions())?;
        if candidates.is_empty() { return Ok(self.clone()); }
        let index = concatenate(&self.index, candidates)?;
        let (rows, norms) = coordinates(candidates);
        let valid_rows = norms.iter().filter(|&&norm| norm.is_finite() && norm > 0.0).count();
        let tables = if valid_rows == 0 {
            self.tables.clone()
        } else {
            let appended = self.tables.par_iter().enumerate().map(|(number, table)| {
                let seed = crate::stats::derive_seed(self.seed, LSH_STREAM, number as u64);
                table.with_appended_rows(rows, norms, self.len(), valid_rows, self.bits, seed)
            }).collect::<Result<Vec<_>, _>>()?;
            Arc::new(appended)
        };
        Ok(Self { index, tables, bits: self.bits, seed: self.seed })
    }
}
