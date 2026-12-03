//! Immutable replacement and removal with stable original corpus row IDs.

use super::{CosineLshError, CosineLshIndex, Table, LSH_STREAM};
use crate::index::Corpus;
use crate::{SearchError, SimilarityIndex, SimilarityMeasure};
use ndarray::Array2;
use rayon::prelude::*;
use std::{collections::HashSet, sync::Arc};

fn reserved<T>(len: usize) -> Result<Vec<T>, CosineLshError> {
    let mut values = Vec::new();
    values.try_reserve_exact(len).map_err(|_| CosineLshError::EditCapacity)?;
    Ok(values)
}

fn coordinates(index: &SimilarityIndex) -> (&Array2<f64>, &[f64]) {
    let Corpus::Coordinates { candidates, prepared_norms: Some(norms) } = index.corpus.as_ref()
        else { unreachable!("validated cosine indexes contain prepared coordinates and norms") };
    (candidates, norms)
}

fn edit_ids(row_ids: &[usize], rows: usize, unique: bool) -> Result<HashSet<usize>, CosineLshError> {
    let mut edited = HashSet::new();
    // Reserve by distinct, validated IDs rather than the supplied list length:
    // repeated deletion IDs should not enlarge membership storage.
    for &index in row_ids {
        if index >= rows { return Err(CosineLshError::RowIndexOutOfBounds { index, rows }); }
        if edited.contains(&index) {
            if unique { return Err(CosineLshError::DuplicateReplacementIndex(index)); }
        } else {
            edited.try_reserve(1).map_err(|_| CosineLshError::EditCapacity)?;
            edited.insert(index);
        }
    }
    Ok(edited)
}

fn replacement_ids(row_ids: &[usize], replacements: usize, rows: usize) -> Result<HashSet<usize>, CosineLshError> {
    if row_ids.len() != replacements {
        return Err(CosineLshError::ReplacementCountMismatch { indices: row_ids.len(), rows: replacements });
    }
    edit_ids(row_ids, rows, true)
}

impl Table {
    fn with_edited_rows(
        &self, row_ids: &[usize], edited: &HashSet<usize>,
        replacements: Option<(&Array2<f64>, &[f64])>, bits: usize, seed: u64,
    ) -> Result<Self, CosineLshError> {
        let valid_replacements = replacements.map_or(0, |(_, norms)| {
            norms.iter().filter(|&&norm| norm.is_finite() && norm > 0.0).count()
        });
        if self.planes.is_empty() {
            // No existing valid row can lack planes. Initialize them only
            // when a never-populated generation receives its first valid row.
            if valid_replacements == 0 { return Ok(Self::default()); }
            let (rows, norms) = replacements.expect("valid replacement rows exist");
            let mut table = Self::build(rows, norms, bits, seed);
            for (_, row) in &mut table.postings { *row = row_ids[*row]; }
            // Remapping arbitrary replacement order to original IDs can
            // change tie order within a signature.
            table.postings.sort_unstable();
            return Ok(table);
        }

        let mut added = reserved(valid_replacements)?;
        if let Some((rows, norms)) = replacements {
            for (source, &norm) in norms.iter().enumerate() {
                if norm.is_finite() && norm > 0.0 {
                    added.push((self.signature(rows.row(source), |_, _| {}), row_ids[source]));
                }
            }
            added.sort_unstable();
        }
        let kept = self.postings.iter().filter(|&&(_, row)| !edited.contains(&row)).count();
        let count = kept.checked_add(added.len()).ok_or(CosineLshError::EditCapacity)?;
        let mut postings = reserved(count)?;
        // Membership uses O(edited rows) storage shared across table workers.
        // Existing signatures are filtered and merged without rehashing or
        // resorting them, even when the edits arrive in arbitrary row order.
        let mut old = self.postings.iter().copied()
            .filter(|&(_, row)| !edited.contains(&row)).peekable();
        let mut added = added.into_iter().peekable();
        while let (Some(&previous), Some(&next)) = (old.peek(), added.peek()) {
            if previous < next {
                postings.push(old.next().expect("old posting exists"));
            } else {
                postings.push(added.next().expect("replacement posting exists"));
            }
        }
        postings.extend(old);
        postings.extend(added);
        let mut planes = reserved(self.planes.len())?;
        planes.extend_from_slice(&self.planes);
        // Keep actual planes even if the last valid row was removed. A later
        // replacement/append and a save/load round trip must reuse these bits.
        Ok(Self { planes, postings })
    }
}

impl CosineLshIndex {
    /// Return an immutable generation replacing the specified original rows.
    ///
    /// `row_ids[i]` receives candidate row i. IDs must be distinct and within
    /// the original corpus, and their count must match the replacement count.
    /// Corpus length and every other ID remain unchanged. Only replacement
    /// rows are normalized and hashed. Zero/non-finite replacements retain
    /// their IDs with undefined scores and no postings. Dimensions and every
    /// ID are validated even for empty inputs. The old index remains usable.
    pub fn with_replaced(&self, row_ids: &[usize], candidates: Array2<f64>) -> Result<Self, CosineLshError> {
        crate::search::validate_dimensions(candidates.ncols(), self.dimensions())?;
        let edited = replacement_ids(row_ids, candidates.nrows(), self.len())?;
        if edited.is_empty() { return Ok(self.clone()); }
        let prepared = SimilarityIndex::new(candidates, SimilarityMeasure::CosineSimilarity);
        self.apply_edits(row_ids, &edited, Some(&prepared))
    }

    /// Replace rows with a prepared cosine corpus without normalizing again.
    ///
    /// Exact prepared coordinate/norm bits are copied in logical row order;
    /// the replacement corpus may have any supported ndarray layout. Metric,
    /// dimensions, replacement count, bounds, and distinct IDs are checked
    /// before the new generation is constructed. Empty valid edits share all
    /// storage. The actual planes are retained even if every row becomes
    /// undefined, including across snapshots and subsequent refills.
    pub fn with_replaced_index(&self, row_ids: &[usize], candidates: &SimilarityIndex) -> Result<Self, CosineLshError> {
        if candidates.measure() != SimilarityMeasure::CosineSimilarity {
            return Err(SearchError::IndexMeasureMismatch {
                expected: SimilarityMeasure::CosineSimilarity, actual: candidates.measure(),
            }.into());
        }
        crate::search::validate_dimensions(candidates.dimensions(), self.dimensions())?;
        let edited = replacement_ids(row_ids, candidates.len(), self.len())?;
        if edited.is_empty() { return Ok(self.clone()); }
        self.apply_edits(row_ids, &edited, Some(candidates))
    }

    /// Remove rows by replacing them with undefined zero-vector tombstones.
    ///
    /// IDs remain occupied: len() is unchanged and graph output retains an
    /// empty neighbor list for each removed row. Candidate results never
    /// include these rows. Replacing a removed row can revive the same ID.
    /// Duplicate deletion IDs are accepted and applied once; out-of-bounds
    /// IDs are always rejected. Repeated deletion is idempotent. Old readers,
    /// snapshots, and iterators continue to use their original generation.
    ///
    /// Edits copy the prepared corpus and table postings into a new generation;
    /// peak memory includes both generations. Untouched rows are neither
    /// normalized nor hashed again. Actual hyperplane bits survive even a
    /// deletion of all valid rows, and normal metadata selections retain their
    /// original corpus size and row-ID meaning.
    pub fn without_rows(&self, row_ids: &[usize]) -> Result<Self, CosineLshError> {
        let edited = edit_ids(row_ids, self.len(), false)?;
        if edited.is_empty() { return Ok(self.clone()); }
        self.apply_edits(row_ids, &edited, None)
    }

    fn apply_edits(
        &self, row_ids: &[usize], edited: &HashSet<usize>, replacements: Option<&SimilarityIndex>,
    ) -> Result<Self, CosineLshError> {
        let (old_rows, old_norms) = coordinates(&self.index);
        let cells = self.len().checked_mul(self.dimensions()).ok_or(CosineLshError::EditCapacity)?;
        if self.len() > isize::MAX as usize || cells > isize::MAX as usize / std::mem::size_of::<f64>() {
            return Err(CosineLshError::EditCapacity);
        }
        let mut values = reserved(cells)?;
        values.extend(old_rows.iter().copied());
        let mut norms = reserved(self.len())?;
        norms.extend_from_slice(old_norms);
        let replacement_rows = replacements.map(coordinates);
        if let Some((rows, replacement_norms)) = replacement_rows {
            for (source, &target) in row_ids.iter().enumerate() {
                let start = target * self.dimensions();
                for (output, &value) in values[start..start + self.dimensions()].iter_mut().zip(rows.row(source)) {
                    *output = value;
                }
                norms[target] = replacement_norms[source];
            }
        } else {
            for &target in edited {
                let start = target * self.dimensions();
                values[start..start + self.dimensions()].fill(0.0);
                norms[target] = f64::NAN;
            }
        }
        let candidates = Array2::from_shape_vec((self.len(), self.dimensions()), values)
            .map_err(|_| CosineLshError::EditCapacity)?;
        let index = SimilarityIndex {
            corpus: Arc::new(Corpus::Coordinates { candidates, prepared_norms: Some(norms) }),
            measure: SimilarityMeasure::CosineSimilarity,
        };
        let tables = self.tables.par_iter().enumerate().map(|(number, table)| {
            let seed = crate::stats::derive_seed(self.seed, LSH_STREAM, number as u64);
            table.with_edited_rows(row_ids, edited, replacement_rows, self.bits, seed)
        }).collect::<Result<Vec<_>, _>>()?;
        Ok(Self { index, tables: Arc::new(tables), bits: self.bits, seed: self.seed })
    }
}
