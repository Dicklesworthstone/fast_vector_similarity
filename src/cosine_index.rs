//! Cosine-specific convenience API backed by the shared prepared search engine.

use crate::search::{SearchError, SearchOptions};
use crate::{IndexEditError, SimilarityIndex, SimilarityMatch, SimilarityMeasure};
use ndarray::{Array1, Array2};
use std::io::{self, Read, Write};
use std::path::Path;

/// An immutable cosine index for repeatedly searching the same corpus.
///
/// Construction copies or takes ownership of logical candidate rows and caches
/// their independently scaled coordinates and compensated norms. Borrowed
/// construction does not modify the caller's matrix; [`Self::from_owned`]
/// prepares an owned matrix in place. The implementation shares its scoring
/// and bounded top-k selection with [`SimilarityIndex`], which additionally
/// supports the other measures.
///
/// Unfiltered searches examine every row and preserve original row indices. Undefined
/// scores from empty, zero, or non-finite rows/queries are NaN in full scores
/// and are omitted from top-k. Every method checks dimensions, including empty
/// corpora, empty query batches, and k = 0. All methods borrow immutably and
/// may be called concurrently.
pub struct CosineIndex {
    inner: SimilarityIndex,
}

/// Borrow the shared prepared corpus, for example to search saved cosine
/// shards with [`crate::StreamingTopK::add_index`]. No coordinates are copied
/// or normalized again, and the cosine index remains immutable.
impl AsRef<SimilarityIndex> for CosineIndex {
    fn as_ref(&self) -> &SimilarityIndex {
        &self.inner
    }
}

impl CosineIndex {
    /// Copy and prepare the matrix's logical rows, including nonstandard
    /// layouts. Storage is O(rows * dimensions), plus one norm per row.
    pub fn new(candidates: &Array2<f64>) -> Self {
        let owned = Array2::from_shape_vec(candidates.dim(), candidates.iter().copied().collect())
            .expect("logical coordinates retain the candidate matrix shape");
        Self::from_owned(owned)
    }

    /// Take ownership of a candidate matrix and prepare its rows in place.
    ///
    /// This avoids an additional full coordinate copy when the caller already
    /// owns data that it no longer needs. One norm per row is allocated. Logical
    /// row order is preserved for all ndarray layouts, including reversed and
    /// strided owned arrays. Unused elements of their backing storage are not
    /// scored, but remain owned by the index. Use [`Self::new`] to copy only the
    /// logical coordinates from a view with substantial unused backing storage.
    pub fn from_owned(candidates: Array2<f64>) -> Self {
        Self {
            inner: SimilarityIndex::new(candidates, SimilarityMeasure::CosineSimilarity),
        }
    }

    /// Append raw rows into a new immutable generation. Existing prepared
    /// coordinates and row IDs are preserved; only incoming rows are prepared.
    pub fn with_appended(&self, candidates: Array2<f64>) -> Result<Self, IndexEditError> {
        self.inner.with_appended(candidates).map(|inner| Self { inner })
    }

    /// Append a prepared cosine corpus without normalizing its rows again.
    /// Borrow another CosineIndex through as_ref(). Schemas must match even
    /// for an empty append; an empty edit shares the original corpus.
    pub fn with_appended_index(&self, candidates: &SimilarityIndex) -> Result<Self, IndexEditError> {
        self.inner.with_appended_index(candidates).map(|inner| Self { inner })
    }

    /// Replace distinct original IDs in the supplied order, preserving corpus
    /// length and every other row. Only incoming raw rows are normalized.
    pub fn with_replaced(&self, row_ids: &[usize], candidates: Array2<f64>) -> Result<Self, IndexEditError> {
        self.inner.with_replaced(row_ids, candidates).map(|inner| Self { inner })
    }

    /// Replace original IDs from a prepared cosine corpus, copying exact
    /// coordinate and norm bits without repeating normalization.
    pub fn with_replaced_index(&self, row_ids: &[usize], candidates: &SimilarityIndex) -> Result<Self, IndexEditError> {
        self.inner.with_replaced_index(row_ids, candidates).map(|inner| Self { inner })
    }

    /// Remove rows without compacting IDs. Removed rows are undefined both as
    /// candidates and as prepared queries, and can be revived by replacement.
    /// Repeated IDs are accepted; old generations and iterators remain valid.
    pub fn without_rows(&self, row_ids: &[usize]) -> Result<Self, IndexEditError> {
        self.inner.without_rows(row_ids).map(|inner| Self { inner })
    }

    /// Write the shared prepared-index format without normalizing again.
    pub fn write_to(&self, writer: impl Write) -> io::Result<()> {
        self.inner.write_to(writer)
    }

    /// Restore a prepared cosine index; other saved metrics are rejected.
    pub fn read_from(reader: impl Read) -> io::Result<Self> {
        let inner = SimilarityIndex::read_from(reader)?;
        if inner.measure() != SimilarityMeasure::CosineSimilarity {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "snapshot is not a cosine index"));
        }
        Ok(Self { inner })
    }

    /// Atomically save the prepared corpus using the shared snapshot format.
    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        self.inner.save(path)
    }

    /// Load a saved cosine corpus without repeating normalization.
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::read_from(std::fs::File::open(path)?)
    }

    /// Number of corpus rows, including rows with undefined cosine scores.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Whether the corpus contains no rows.
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Required number of coordinates in every query.
    pub fn dimensions(&self) -> usize {
        self.inner.dimensions()
    }

    /// Score all corpus rows in parallel, preserving original row order.
    pub fn scores(&self, query: &Array1<f64>) -> Vec<f64> {
        self.check_dimensions(query.len());
        self.inner.scores(query, None)
    }

    /// Return at most k finite matches, descending by score and then ascending
    /// by original row index. Temporary selection storage is
    /// O(workers * min(k, rows)); no full score vector is built.
    pub fn top_k(&self, query: &Array1<f64>, k: usize) -> Vec<SimilarityMatch> {
        self.check_dimensions(query.len());
        self.inner.top_k(query, k, None)
    }

    /// Rank eligible original corpus rows using the shared filtered engine.
    /// Errors are returned for invalid dimensions or filter options, even when
    /// k = 0. Undefined scores are excluded, and exact ties keep row-index order.
    pub fn top_k_filtered(
        &self,
        query: &Array1<f64>,
        k: usize,
        options: SearchOptions<'_>,
    ) -> Result<Vec<SimilarityMatch>, SearchError> {
        self.inner.top_k_filtered(query, k, None, options)
    }

    /// Score query rows against every corpus row, returning one score list per
    /// query in logical order. The output requires O(queries * rows) storage.
    pub fn scores_many(&self, queries: &Array2<f64>) -> Vec<Vec<f64>> {
        self.check_dimensions(queries.ncols());
        self.inner
            .scores_many(queries, None)
            .rows()
            .into_iter()
            .map(|row| row.to_vec())
            .collect()
    }

    /// Find up to k matches independently for each query, preserving query
    /// order. Multiple queries use bounded query chunks with one heap per
    /// active chunk. A single query parallelizes the corpus scan instead.
    /// Output storage is O(queries * min(k, rows)), with at most
    /// O(workers * min(k, rows)) temporary selection storage.
    pub fn top_k_many(&self, queries: &Array2<f64>, k: usize) -> Vec<Vec<SimilarityMatch>> {
        self.check_dimensions(queries.ncols());
        self.inner.top_k_many(queries, k, None)
    }

    /// Rank query rows with a common selection/threshold and optional original
    /// row exclusion per query. The exclusion list must match the query count;
    /// common and per-query exclusions both apply. All validation precedes
    /// early returns. No query-by-corpus score matrix is allocated.
    pub fn top_k_many_filtered(
        &self,
        queries: &Array2<f64>,
        k: usize,
        options: SearchOptions<'_>,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, SearchError> {
        self.inner
            .top_k_many_filtered(queries, k, None, options, exclude_indices)
    }

    /// Score a prepared cosine query corpus without normalizing its rows again.
    /// Borrow another CosineIndex through as_ref(). Metric and dimension errors
    /// are returned even for empty indexes. Undefined scores remain NaN.
    pub fn scores_index(&self, queries: &SimilarityIndex) -> Result<Vec<Vec<f64>>, SearchError> {
        self.inner.scores_index(queries, None).map(|scores| {
            scores.rows().into_iter().map(|row| row.to_vec()).collect()
        })
    }

    /// Rank every row of a prepared cosine query index using bounded heaps.
    /// The query corpus is borrowed and need not retain original raw vectors.
    pub fn top_k_index(
        &self,
        queries: &SimilarityIndex,
        k: usize,
    ) -> Result<Vec<Vec<SimilarityMatch>>, SearchError> {
        self.inner.top_k_index(queries, k, None)
    }

    /// Rank prepared query rows with candidate-local filters and one optional
    /// candidate exclusion per query. The same validation and tie rules apply
    /// as in top_k_many_filtered, without reconstructing query coordinates.
    pub fn top_k_index_filtered(
        &self,
        queries: &SimilarityIndex,
        k: usize,
        options: SearchOptions<'_>,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, SearchError> {
        self.inner.top_k_index_filtered(queries, k, None, options, exclude_indices)
    }

    fn check_dimensions(&self, dimensions: usize) {
        assert_eq!(
            dimensions,
            self.dimensions(),
            "Query dimensions must match the index"
        );
    }
}
