//! Cosine-specific convenience API backed by the shared prepared search engine.

use crate::{SimilarityIndex, SimilarityMatch, SimilarityMeasure};
use ndarray::{Array1, Array2};

/// An immutable cosine index for repeatedly searching the same corpus.
///
/// Construction copies logical candidate rows and caches their independently
/// scaled coordinates and compensated norms without modifying the caller's
/// matrix. The implementation shares its scoring and bounded top-k selection
/// with [`SimilarityIndex`], which additionally supports the other measures.
///
/// Search examines every row and preserves original row indices. Undefined
/// scores from empty, zero, or non-finite rows/queries are NaN in full scores
/// and are omitted from top-k. Every method checks dimensions, including empty
/// corpora, empty query batches, and k = 0. All methods borrow immutably and
/// may be called concurrently.
pub struct CosineIndex {
    inner: SimilarityIndex,
}

impl CosineIndex {
    /// Copy and prepare the matrix's logical rows, including nonstandard
    /// layouts. Storage is O(rows * dimensions), plus one norm per row.
    pub fn new(candidates: &Array2<f64>) -> Self {
        let owned = Array2::from_shape_vec(candidates.dim(), candidates.iter().copied().collect())
            .expect("logical coordinates retain the candidate matrix shape");
        Self {
            inner: SimilarityIndex::new(owned, SimilarityMeasure::CosineSimilarity),
        }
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

    fn check_dimensions(&self, dimensions: usize) {
        assert_eq!(
            dimensions,
            self.dimensions(),
            "Query dimensions must match the index"
        );
    }
}
