//! Reusable exact cosine search over an owned, preprocessed corpus.

use crate::cosine::{prepare_coordinates, PreparedCosine};
use crate::search::{select_top_k, SimilarityMatch};
use ndarray::{Array1, Array2, ArrayView1};
use rayon::prelude::*;

/// An immutable cosine index for repeatedly searching the same corpus.
///
/// Construction copies candidate rows in logical order, independently scales
/// each row by its largest absolute coordinate, and caches its compensated
/// norm. Later queries reuse this work without borrowing or modifying the
/// caller's matrix. Storage is O(rows * dimensions), plus one norm per row.
///
/// Searches still examine every row; this is exact search, not an approximate
/// nearest-neighbor index. Scores match [`crate::batch_similarity`] with cosine
/// for the same inputs. Keeping scaled coordinates and norms separate preserves
/// its floating-point arithmetic, including extreme and subnormal inputs.
///
/// Empty, zero, or non-finite rows retain their original indices but have an
/// undefined score. Full scores represent these as NaN; top-k excludes them.
/// Queries follow the same rule. All methods assert matching dimensions, even
/// for an empty corpus or zero requested matches. The index can be shared
/// safely by concurrent callers.
pub struct CosineIndex {
    coordinates: Vec<f64>,
    norms: Vec<f64>,
    dimensions: usize,
}

impl CosineIndex {
    /// Own and prepare the matrix's logical rows, including nonstandard layouts.
    pub fn new(candidates: &Array2<f64>) -> Self {
        let dimensions = candidates.ncols();
        let mut coordinates: Vec<f64> = candidates.iter().copied().collect();
        let mut norms = vec![f64::NAN; candidates.nrows()];
        if dimensions != 0 {
            coordinates
                .par_chunks_mut(dimensions)
                .zip(norms.par_iter_mut())
                .for_each(|(row, norm)| {
                    *norm = prepare_coordinates(row).unwrap_or(f64::NAN);
                });
        }
        Self {
            coordinates,
            norms,
            dimensions,
        }
    }

    /// Number of corpus rows, including rows with undefined cosine scores.
    pub fn len(&self) -> usize {
        self.norms.len()
    }

    /// Whether the corpus contains no rows.
    pub fn is_empty(&self) -> bool {
        self.norms.is_empty()
    }

    /// Required number of coordinates in every query.
    pub fn dimensions(&self) -> usize {
        self.dimensions
    }

    /// Score all corpus rows, preserving original row order and undefined rows.
    /// Corpus rows are evaluated in parallel after preparing the query once.
    pub fn scores(&self, query: &Array1<f64>) -> Vec<f64> {
        self.check_dimensions(query.len());
        self.scores_for(query.view(), true)
    }

    /// Return at most `k` finite matches, descending by score and then ascending
    /// by original row index. Selection uses bounded per-worker heaps, with
    /// O(workers * min(k, rows)) temporary result storage.
    pub fn top_k(&self, query: &Array1<f64>, k: usize) -> Vec<SimilarityMatch> {
        self.check_dimensions(query.len());
        self.top_k_for(query.view(), k, true)
    }

    /// Score a matrix of query rows, preserving query and corpus row order.
    ///
    /// Multiple queries run in parallel with sequential scans inside each query,
    /// avoiding nested parallel scans. A single query uses parallel corpus rows.
    /// The returned matrix uses O(queries * rows) storage.
    pub fn scores_many(&self, queries: &Array2<f64>) -> Vec<Vec<f64>> {
        self.check_dimensions(queries.ncols());
        let parallel_rows = queries.nrows() == 1;
        (0..queries.nrows())
            .into_par_iter()
            .map(|index| self.scores_for(queries.row(index), parallel_rows))
            .collect()
    }

    /// Find the top `k` matches independently for each query row.
    ///
    /// Multiple queries run in parallel, each retaining one bounded heap. The
    /// output uses O(queries * min(k, rows)) storage; temporary heaps use at most
    /// O(workers * min(k, rows)). A single query parallelizes corpus rows instead.
    pub fn top_k_many(&self, queries: &Array2<f64>, k: usize) -> Vec<Vec<SimilarityMatch>> {
        self.check_dimensions(queries.ncols());
        let parallel_rows = queries.nrows() == 1;
        (0..queries.nrows())
            .into_par_iter()
            .map(|index| self.top_k_for(queries.row(index), k, parallel_rows))
            .collect()
    }

    fn check_dimensions(&self, dimensions: usize) {
        assert_eq!(
            dimensions, self.dimensions,
            "Query dimensions must match the index"
        );
    }

    fn score_row(&self, query: &PreparedCosine, index: usize) -> f64 {
        let norm = self.norms[index];
        if !norm.is_finite() {
            return f64::NAN;
        }
        let start = index * self.dimensions;
        query.score_prepared(&self.coordinates[start..start + self.dimensions], norm)
    }

    fn scores_for(&self, query: ArrayView1<'_, f64>, parallel: bool) -> Vec<f64> {
        if self.is_empty() {
            return Vec::new();
        }
        let Some(query) = PreparedCosine::new(query.iter().copied()) else {
            return vec![f64::NAN; self.len()];
        };
        if parallel {
            (0..self.len())
                .into_par_iter()
                .map(|index| self.score_row(&query, index))
                .collect()
        } else {
            (0..self.len())
                .map(|index| self.score_row(&query, index))
                .collect()
        }
    }

    fn top_k_for(
        &self,
        query: ArrayView1<'_, f64>,
        k: usize,
        parallel: bool,
    ) -> Vec<SimilarityMatch> {
        if k == 0 || self.is_empty() {
            return Vec::new();
        }
        let Some(query) = PreparedCosine::new(query.iter().copied()) else {
            return Vec::new();
        };
        select_top_k(self.len(), k, parallel, |index| {
            self.score_row(&query, index)
        })
    }
}
