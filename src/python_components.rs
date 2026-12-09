//! Native connected-component labels for saved similarity-threshold graphs.

use crate::{python_index, python_score_file::{block_rows, score_error}, python_stats};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Group a saved index by transitive similarity-threshold connectivity.
///
/// Return one integer label per original row. Each label is the smallest row
/// ID in its connected component, so labels need not be consecutive. Distinct
/// rows are connected when their finite pairwise score is at least min_score.
/// Isolated rows, including rows with only undefined similarities, label
/// themselves. An empty snapshot returns an empty list.
///
/// Connectivity is transitive: A and C can share a component through B even
/// when their direct similarity is below the threshold. This is single linkage,
/// not a guarantee that every pair in a component meets the threshold.
/// All nine metrics and legacy snapshots are supported. Pass an explicit seed
/// to reproduce sampled pairwise scores across runs and block sizes.
///
/// The block size defaults to 128 and must be positive. Storage holds O(n)
/// union-find state and output labels, bounded input blocks and one score tile;
/// the complete corpus and edge graph are never retained. General-case pair
/// scoring remains quadratic. If every row becomes connected, further scoring
/// stops while the remaining source is still validated.
///
/// The complete snapshot must pass checksum, exact EOF and cross-pass checks
/// before any labels are returned. Storage grows from decoded edges, and the
/// final label list is allocated only after validation. Source identity stays
/// pinned; input contents must remain unchanged in place. File I/O, scoring,
/// and component construction release the GIL.
#[pyfunction]
#[pyo3(signature = (index_path, min_score, *, seed=None, block_rows=None))]
pub(crate) fn connected_components_file(
    py: Python<'_>,
    index_path: &PyAny,
    min_score: &PyAny,
    seed: Option<&PyAny>,
    block_rows: Option<&PyAny>,
) -> PyResult<Vec<usize>> {
    let minimum = python_index::minimum_score(Some(min_score))?
        .ok_or_else(|| PyValueError::new_err("min_score must be a finite real number"))?;
    let rows = self::block_rows(block_rows, "block_rows")?;
    if rows.checked_mul(rows).is_none_or(|count| count > isize::MAX as usize / 8) {
        return Err(PyValueError::new_err("block_rows exceeds addressable score tile size"));
    }
    let seed = python_stats::seed(seed)?;
    let path = python_index::snapshot_path(py, index_path)?;
    py.allow_threads(|| crate::connected_components_file(path, minimum, seed, rows))
        .map_err(score_error)
}

/// Immutable single-linkage forest built from a saved similarity index.
#[pyclass(name = "SingleLinkageForest", module = "fast_vector_similarity", frozen)]
pub(crate) struct PySingleLinkageForest {
    inner: crate::SingleLinkageForest,
}

#[pymethods]
impl PySingleLinkageForest {
    /// Row count including isolated rows.
    #[getter]
    fn total_rows(&self) -> usize { self.inner.total_rows() }

    /// Fewest clusters reachable through finite similarities, including isolated rows.
    #[getter]
    fn minimum_clusters(&self) -> usize { self.inner.minimum_clusters() }

    /// Actual pairwise seed used during construction.
    #[getter]
    fn seed(&self) -> u64 { self.inner.seed() }

    /// Forest edges as (row, column, similarity), ordered strongest first.
    fn edges(&self) -> Vec<(usize, usize, f64)> {
        self.inner.edges().iter().map(|e| (e.row, e.column, e.score)).collect()
    }

    /// Label the components linked at or above this finite score.
    fn cut(&self, py: Python<'_>, min_score: &PyAny) -> PyResult<Vec<usize>> {
        let score = python_index::minimum_score(Some(min_score))?
            .ok_or_else(|| PyValueError::new_err("min_score must be a finite real number"))?;
        py.allow_threads(|| self.inner.cut(score)).map_err(score_error)
    }

    /// Cut to exactly this many clusters (minimum_clusters through total_rows).
    /// Equal-score links are applied in ascending original endpoint order.
    fn cut_count(&self, py: Python<'_>, clusters: &PyAny) -> PyResult<Vec<usize>> {
        let clusters = python_index::nonnegative_size(clusters, "clusters")?;
        py.allow_threads(|| self.inner.cut_count(clusters)).map_err(score_error)
    }

    /// Return SciPy linkage rows [left child, right child, distance, leaf count].
    /// Leaves use original IDs; row i creates cluster total_rows + i. An empty
    /// or singleton forest gives []; disconnected forests raise ValueError.
    fn linkage_matrix(&self, py: Python<'_>) -> PyResult<PyObject> {
        let matrix = py.allow_threads(|| self.inner.linkage_matrix()).map_err(score_error)?;
        crate::python_pairwise::into_python(py, matrix)
    }
}

/// Build a maximum spanning forest once, then cut it at any similarity score.
/// Only finite distinct pairs participate. Ties favor smaller endpoint IDs.
/// The snapshot can be removed after construction. Scores and cuts reproduce
/// connected_components_file at the same seed and threshold.
#[pyfunction]
#[pyo3(signature = (index_path, *, seed=None, block_rows=None))]
pub(crate) fn single_linkage_file(
    py: Python<'_>, index_path: &PyAny, seed: Option<&PyAny>, block_rows: Option<&PyAny>,
) -> PyResult<PySingleLinkageForest> {
    let rows = self::block_rows(block_rows, "block_rows")?;
    let seed = python_stats::seed(seed)?;
    let path = python_index::snapshot_path(py, index_path)?;
    py.allow_threads(|| crate::single_linkage_file(path, seed, rows))
        .map(|inner| PySingleLinkageForest { inner })
        .map_err(score_error)
}
