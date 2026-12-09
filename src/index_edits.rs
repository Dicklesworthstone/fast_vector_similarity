//! Immutable corpus lifecycle while retaining prepared representations and IDs.

use super::{Corpus, SimilarityIndex};
use crate::search::{validate_dimensions, SearchError};
use ndarray::Array2;
use std::{collections::HashSet, error::Error, fmt, sync::Arc};

/// Invalid corpus edits or storage that cannot fit in a new index generation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum IndexEditError {
    Search(SearchError),
    Capacity,
    ReplacementCountMismatch { indices: usize, rows: usize },
    DuplicateReplacementIndex(usize),
}

impl fmt::Display for IndexEditError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Search(error) => error.fmt(formatter),
            Self::Capacity => formatter.write_str("edited index exceeds supported capacity or its storage allocation failed"),
            Self::ReplacementCountMismatch { indices, rows } => write!(
                formatter, "received {indices} replacement row IDs for {rows} candidate rows"
            ),
            Self::DuplicateReplacementIndex(index) => write!(
                formatter, "replacement row index {index} occurs more than once"
            ),
        }
    }
}

impl Error for IndexEditError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self { Self::Search(error) => Some(error), _ => None }
    }
}

impl From<SearchError> for IndexEditError {
    fn from(error: SearchError) -> Self { Self::Search(error) }
}

fn reserved<T>(len: usize) -> Result<Vec<T>, IndexEditError> {
    let mut values = Vec::new();
    values.try_reserve_exact(len).map_err(|_| IndexEditError::Capacity)?;
    Ok(values)
}

fn checked_shape(rows: usize, dimensions: usize) -> Result<usize, IndexEditError> {
    let cells = rows.checked_mul(dimensions).ok_or(IndexEditError::Capacity)?;
    // Keep shapes compatible with ndarray and the prepared snapshot format,
    // including large logical zero-width matrices with no coordinate payload.
    if rows > isize::MAX as usize || dimensions > isize::MAX as usize
        || cells > isize::MAX as usize / std::mem::size_of::<f64>() {
        return Err(IndexEditError::Capacity);
    }
    Ok(cells)
}

fn copy_matrix(left: &Array2<f64>, right: Option<&Array2<f64>>) -> Result<Array2<f64>, IndexEditError> {
    let rows = left.nrows().checked_add(right.map_or(0, |rows| rows.nrows()))
        .ok_or(IndexEditError::Capacity)?;
    let cells = checked_shape(rows, left.ncols())?;
    let mut values = reserved(cells)?;
    // iter() follows logical row/coordinate order for column-major, reversed,
    // and strided matrices. Existing floating-point payloads are copied as-is.
    values.extend(left.iter().copied());
    if let Some(right) = right { values.extend(right.iter().copied()); }
    Array2::from_shape_vec((rows, left.ncols()), values).map_err(|_| IndexEditError::Capacity)
}

fn copy_metadata<T: Copy>(left: &[T], right: Option<&[T]>) -> Result<Vec<T>, IndexEditError> {
    let count = left.len().checked_add(right.map_or(0, |rows| rows.len()))
        .ok_or(IndexEditError::Capacity)?;
    let mut values = reserved(count)?;
    values.extend_from_slice(left);
    if let Some(right) = right { values.extend_from_slice(right); }
    Ok(values)
}

fn append_metadata<T: Copy>(left: &Option<Vec<T>>, right: &Option<Vec<T>>) -> Result<Option<Vec<T>>, IndexEditError> {
    match (left, right) {
        (Some(left), Some(right)) => copy_metadata(left, Some(right)).map(Some),
        (None, None) => Ok(None),
        _ => unreachable!("matching index metrics and dimensions use matching row metadata"),
    }
}

fn copy_corpus(corpus: &Corpus) -> Result<Corpus, IndexEditError> {
    Ok(match corpus {
        Corpus::Coordinates { candidates, prepared_norms } => Corpus::Coordinates {
            candidates: copy_matrix(candidates, None)?,
            prepared_norms: prepared_norms.as_ref().map(|norms| copy_metadata(norms, None)).transpose()?,
        },
        Corpus::Ranks { ranks, valid } => Corpus::Ranks {
            ranks: copy_matrix(ranks, None)?,
            valid: valid.as_ref().map(|valid| copy_metadata(valid, None)).transpose()?,
        },
        Corpus::Histograms { rows, dimensions } => {
            let mut copied = reserved(rows.len())?;
            // Clone prepared labels, probabilities and entropy directly;
            // reconstructing a histogram would repeat binning and lose state.
            copied.extend(rows.iter().cloned());
            Corpus::Histograms { rows: copied, dimensions: *dimensions }
        }
    })
}

fn append_corpora(left: &Corpus, right: &Corpus) -> Result<Corpus, IndexEditError> {
    Ok(match (left, right) {
        (Corpus::Coordinates { candidates: left, prepared_norms: left_norms },
         Corpus::Coordinates { candidates: right, prepared_norms: right_norms }) => Corpus::Coordinates {
            candidates: copy_matrix(left, Some(right))?,
            prepared_norms: append_metadata(left_norms, right_norms)?,
        },
        (Corpus::Ranks { ranks: left, valid: left_valid },
         Corpus::Ranks { ranks: right, valid: right_valid }) => Corpus::Ranks {
            ranks: copy_matrix(left, Some(right))?,
            valid: append_metadata(left_valid, right_valid)?,
        },
        (Corpus::Histograms { rows: left, dimensions },
         Corpus::Histograms { rows: right, .. }) => {
            let count = left.len().checked_add(right.len()).ok_or(IndexEditError::Capacity)?;
            let mut rows = reserved(count)?;
            rows.extend(left.iter().cloned());
            rows.extend(right.iter().cloned());
            Corpus::Histograms { rows, dimensions: *dimensions }
        },
        _ => unreachable!("matching index metrics have matching prepared representations"),
    })
}

fn edit_ids(row_ids: &[usize], rows: usize, distinct: bool) -> Result<HashSet<usize>, IndexEditError> {
    let mut edited = HashSet::new();
    for &index in row_ids {
        if index >= rows {
            return Err(SearchError::CandidateIndexOutOfBounds { index, corpus_len: rows }.into());
        }
        if edited.contains(&index) {
            if distinct { return Err(IndexEditError::DuplicateReplacementIndex(index)); }
        } else {
            // Repeated deletion IDs need no extra membership capacity.
            edited.try_reserve(1).map_err(|_| IndexEditError::Capacity)?;
            edited.insert(index);
        }
    }
    Ok(edited)
}

fn validate_replacements(row_ids: &[usize], replacements: usize, rows: usize) -> Result<(), IndexEditError> {
    if row_ids.len() != replacements {
        return Err(IndexEditError::ReplacementCountMismatch { indices: row_ids.len(), rows: replacements });
    }
    edit_ids(row_ids, rows, true)?;
    Ok(())
}

impl SimilarityIndex {
    /// Append raw candidate rows into a new immutable generation.
    ///
    /// Incoming rows are prepared using this index's fixed measure. Existing
    /// coordinates, ranks, norms, and histogram state are never prepared again.
    /// Old IDs remain unchanged; incoming rows start at self.len(). Dimensions
    /// are checked even for an empty append. A valid empty append shares the
    /// original storage. The original index and its iterators remain usable.
    pub fn with_appended(&self, candidates: Array2<f64>) -> Result<Self, IndexEditError> {
        validate_dimensions(candidates.ncols(), self.dimensions())?;
        let rows = self.len().checked_add(candidates.nrows()).ok_or(IndexEditError::Capacity)?;
        checked_shape(rows, self.dimensions())?;
        if candidates.nrows() == 0 { return Ok(self.clone()); }
        self.with_appended_index(&Self::new(candidates, self.measure))
    }

    /// Append another prepared corpus without repeating any row preparation.
    ///
    /// Both measure and dimensions must match, including empty inputs. Stored
    /// floating-point bits and logical row order are retained for every metric
    /// and ndarray layout. New rows use their appended IDs for seeded scores,
    /// matching a full index constructed in that order. Existing row streams
    /// are unchanged. Rebuild candidate selections for the new corpus length.
    ///
    /// Nonempty edits copy the compact prepared representation into a new
    /// generation; peak memory includes old and new storage. Append useful
    /// batches to avoid repeatedly copying the corpus. When the original index
    /// is empty, the supplied prepared corpus is shared directly instead.
    pub fn with_appended_index(&self, candidates: &Self) -> Result<Self, IndexEditError> {
        self.validate_query_index(candidates)?;
        let rows = self.len().checked_add(candidates.len()).ok_or(IndexEditError::Capacity)?;
        checked_shape(rows, self.dimensions())?;
        if candidates.is_empty() { return Ok(self.clone()); }
        if self.is_empty() { return Ok(candidates.clone()); }
        Ok(Self {
            corpus: Arc::new(append_corpora(self.corpus.as_ref(), candidates.corpus.as_ref())?),
            measure: self.measure,
        })
    }

    /// Replace distinct original row IDs with raw rows in the supplied order.
    ///
    /// row_ids[i] receives candidate row i. The number of IDs must match the
    /// number of rows, and every ID must be distinct and in bounds. Only the
    /// incoming rows are prepared. Corpus length, untouched prepared bits, and
    /// every original ID remain unchanged. Replacement can revive a removed
    /// slot. Dimensions and IDs are validated before any preparation, including
    /// for empty requests; a valid empty request shares the original corpus.
    pub fn with_replaced(&self, row_ids: &[usize], candidates: Array2<f64>) -> Result<Self, IndexEditError> {
        validate_dimensions(candidates.ncols(), self.dimensions())?;
        validate_replacements(row_ids, candidates.nrows(), self.len())?;
        if row_ids.is_empty() { return Ok(self.clone()); }
        self.replace_prepared(row_ids, &Self::new(candidates, self.measure))
    }

    /// Replace original IDs with rows from a matching prepared index.
    ///
    /// Copies cached coordinates, norms, ranks, validity and histogram state
    /// exactly, without recovering raw rows or preparing either generation
    /// again. The same metric, shape, count and distinct-ID checks apply even
    /// to empty edits. Old readers, clones and pairwise iterators remain valid.
    pub fn with_replaced_index(&self, row_ids: &[usize], candidates: &Self) -> Result<Self, IndexEditError> {
        self.validate_query_index(candidates)?;
        validate_replacements(row_ids, candidates.len(), self.len())?;
        if row_ids.is_empty() { return Ok(self.clone()); }
        self.replace_prepared(row_ids, candidates)
    }

    /// Remove original IDs without compacting the corpus or changing len().
    ///
    /// Removed slots are undefined both as candidates and prepared queries:
    /// full scores are NaN and finite-only searches omit them. Zero vectors
    /// alone would not achieve this for all metrics, so internal tombstones
    /// contain nonfinite coordinates/ranks or absent histogram state. Existing
    /// snapshot formats preserve these states without a format change.
    ///
    /// Duplicate IDs are applied once; every ID must be in bounds. Removing an
    /// already removed row is idempotent. Replacements can revive the same ID.
    /// An empty request shares storage. Nonempty edits copy the prepared corpus
    /// into a new generation; other rows are never prepared again, and existing
    /// filters keep their original corpus size and row-ID meaning.
    pub fn without_rows(&self, row_ids: &[usize]) -> Result<Self, IndexEditError> {
        let edited = edit_ids(row_ids, self.len(), false)?;
        if edited.is_empty() { return Ok(self.clone()); }
        let mut corpus = copy_corpus(self.corpus.as_ref())?;
        for row in edited {
            clear_prepared_row(&mut corpus, row);
        }
        Ok(Self { corpus: Arc::new(corpus), measure: self.measure })
    }

    fn replace_prepared(&self, row_ids: &[usize], replacements: &Self) -> Result<Self, IndexEditError> {
        let mut corpus = copy_corpus(self.corpus.as_ref())?;
        for (source, &target) in row_ids.iter().enumerate() {
            copy_prepared_row(&mut corpus, target, &replacements.corpus, source);
        }
        Ok(Self { corpus: Arc::new(corpus), measure: self.measure })
    }
}

fn clear_prepared_row(corpus: &mut Corpus, row: usize) {
    match corpus {
        Corpus::Coordinates { candidates, prepared_norms } => {
            candidates.row_mut(row).fill(f64::NAN);
            if let Some(norms) = prepared_norms { norms[row] = f64::NAN; }
        }
        Corpus::Ranks { ranks, valid } => {
            ranks.row_mut(row).fill(f64::NAN);
            if let Some(valid) = valid { valid[row] = false; }
        }
        Corpus::Histograms { rows, .. } => rows[row] = None,
    }
}

fn copy_prepared_row(corpus: &mut Corpus, target: usize, replacements: &Corpus, source: usize) {
    match (corpus, replacements) {
        (Corpus::Coordinates { candidates, prepared_norms },
         Corpus::Coordinates { candidates: incoming, prepared_norms: incoming_norms }) => {
            candidates.row_mut(target).assign(&incoming.row(source));
            if let (Some(norms), Some(incoming)) = (prepared_norms, incoming_norms) {
                norms[target] = incoming[source];
            }
        }
        (Corpus::Ranks { ranks, valid }, Corpus::Ranks { ranks: incoming, valid: incoming_valid }) => {
            ranks.row_mut(target).assign(&incoming.row(source));
            if let (Some(valid), Some(incoming)) = (valid, incoming_valid) {
                valid[target] = incoming[source];
            }
        }
        (Corpus::Histograms { rows, .. }, Corpus::Histograms { rows: incoming, .. }) => {
            rows[target] = incoming[source].clone();
        }
        _ => unreachable!("matching index metrics have matching prepared representations"),
    }
}

impl SimilarityIndex {
    // The file reader returns a newly owned index per chunk. Use its unique
    // representation directly; untouched rows need neither a copy nor preparation.
    pub(super) fn edit_decoded_chunk(
        &mut self,
        offset: usize,
        edits: &[(usize, Option<usize>)],
        replacements: Option<&Self>,
    ) {
        if edits.is_empty() { return; }
        let corpus = Arc::get_mut(&mut self.corpus).expect("a freshly decoded chunk owns its corpus");
        for &(id, source) in edits {
            let target = id - offset;
            if let Some(source) = source {
                let replacements = replacements.expect("replacement count was validated");
                copy_prepared_row(corpus, target, &replacements.corpus, source);
            } else {
                clear_prepared_row(corpus, target);
            }
        }
    }
}
