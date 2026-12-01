//! Sparse threshold joins between two saved prepared indexes.

use crate::python_score_file::{block_rows, score_error};
use crate::{python_index, python_stats, ScoreFileEdges};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Stream every query-to-candidate match meeting a finite inclusive threshold.
///
/// Each item is a nonempty list of at most chunk_size (query_id, candidate_id,
/// score) tuples. Every qualifying matrix cell appears once. Equal row IDs are
/// eligible, including when both paths name one snapshot. Undefined scores are
/// omitted; there is no per-query k limit or triangular deduplication.
///
/// With an explicit seed, scores exactly match
/// candidate_index.scores_index(query_index, seed=seed). Original global
/// candidate IDs determine random streams independently of block sizes.
/// An omitted seed is chosen once and exposed through seed for replay.
/// Traversal is query-block outer, candidate-block inner, then row-major
/// within each tile. Both block sizes default to 128 and chunk_size to 4096.
///
/// Only bounded prepared input blocks, a score tile, and an output chunk are
/// retained. All selected pairs are evaluated even when few meet the threshold.
/// start_tile and stop_tile select whole tile ranges for independent partitions;
/// use the same block sizes, threshold, seed and immutable snapshots for each.
/// There is no allocation or collection length hint based on the total join.
///
/// Both sources remain pinned and must stay unchanged in place. Earlier chunks
/// are provisional until complete validation. The final selected chunk is
/// withheld until both complete snapshots validate, including skipped prefixes,
/// suffixes and empty trailing tiles. finish validates unread input while
/// skipping remaining edges; close releases it without validation. Normal
/// context exit finishes, exceptional exit closes. File I/O and numerical work
/// release the GIL. Retained chunks own their tuples independently.
#[pyclass(name = "ScoreFileEdges", module = "fast_vector_similarity")]
pub(crate) struct PyScoreFileEdges {
    inner: ScoreFileEdges,
}

#[pymethods]
impl PyScoreFileEdges {
    #[new]
    #[pyo3(signature = (query_path, candidate_path, min_score, *, seed=None, query_block_rows=None, candidate_block_rows=None, chunk_size=None, start_tile=None, stop_tile=None))]
    fn new(
        py: Python<'_>,
        query_path: &PyAny,
        candidate_path: &PyAny,
        min_score: &PyAny,
        seed: Option<&PyAny>,
        query_block_rows: Option<&PyAny>,
        candidate_block_rows: Option<&PyAny>,
        chunk_size: Option<&PyAny>,
        start_tile: Option<&PyAny>,
        stop_tile: Option<&PyAny>,
    ) -> PyResult<Self> {
        let minimum = python_index::minimum_score(Some(min_score))?
            .ok_or_else(|| PyValueError::new_err("min_score must be a finite real number"))?;
        let query_rows = block_rows(query_block_rows, "query_block_rows")?;
        let candidate_rows = block_rows(candidate_block_rows, "candidate_block_rows")?;
        if query_rows.checked_mul(candidate_rows)
            .is_none_or(|count| count > isize::MAX as usize / std::mem::size_of::<f64>())
        {
            return Err(PyValueError::new_err("block sizes exceed addressable score tile size"));
        }
        let chunk_size = chunk_size.map_or(Ok(4096), |value| {
            python_index::nonnegative_size(value, "chunk_size")
        })?;
        if chunk_size == 0 {
            return Err(PyValueError::new_err("chunk_size must be positive"));
        }
        let seed = python_stats::seed(seed)?;
        let start = start_tile.map(|value| python_index::nonnegative_u128(value, "start_tile"))
            .transpose()?.unwrap_or(0);
        let stop = stop_tile.map(|value| python_index::nonnegative_u128(value, "stop_tile"))
            .transpose()?;
        if stop.is_some_and(|stop| start > stop) {
            return Err(PyValueError::new_err("start_tile must not exceed stop_tile"));
        }
        let query_path = python_index::snapshot_path(py, query_path)?;
        let candidate_path = python_index::snapshot_path(py, candidate_path)?;
        let inner = py.allow_threads(|| match stop {
            Some(stop) => ScoreFileEdges::open_range(
                query_path, candidate_path, minimum, seed, query_rows, candidate_rows,
                chunk_size, start..stop,
            ),
            None => ScoreFileEdges::open_range(
                query_path, candidate_path, minimum, seed, query_rows, candidate_rows,
                chunk_size, start..,
            ),
        }).map_err(score_error)?;
        Ok(Self { inner })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> { slf }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Vec<(usize, usize, f64)>>> {
        py.allow_threads(|| self.inner.next().transpose())
            .map(|edges| edges.map(|edges| edges.into_iter()
                .map(|edge| (edge.row, edge.column, edge.score)).collect()))
            .map_err(score_error)
    }

    /// Validate both complete sources while skipping remaining edge calculations.
    fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| self.inner.finish()).map_err(score_error)
    }

    /// Release both sources immediately, without claiming validation.
    fn close(&mut self, py: Python<'_>) {
        py.allow_threads(|| self.inner.close());
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        if slf.inner.is_closed() {
            return Err(PyValueError::new_err("score edge iterator is closed"));
        }
        Ok(slf)
    }

    fn __exit__(
        &mut self,
        py: Python<'_>,
        exc_type: &PyAny,
        _exc_value: &PyAny,
        _traceback: &PyAny,
    ) -> PyResult<bool> {
        if exc_type.is_none() { self.finish(py)?; }
        else { self.close(py); }
        Ok(false)
    }

    #[getter]
    fn query_rows(&self) -> usize { self.inner.query_rows() }

    #[getter]
    fn candidate_rows(&self) -> usize { self.inner.candidate_rows() }

    #[getter]
    fn dimensions(&self) -> usize { self.inner.dimensions() }

    #[getter]
    fn similarity_measure(&self) -> &'static str { self.inner.measure().as_str() }

    #[getter]
    fn query_block_rows(&self) -> usize { self.inner.query_block_rows() }

    #[getter]
    fn candidate_block_rows(&self) -> usize { self.inner.candidate_block_rows() }

    #[getter]
    fn chunk_size(&self) -> usize { self.inner.chunk_size() }

    #[getter]
    fn min_score(&self) -> f64 { self.inner.min_score() }

    #[getter]
    fn seed(&self) -> u64 { self.inner.seed() }

    #[getter]
    fn total_tiles(&self) -> u128 { self.inner.total_tiles() }

    #[getter]
    fn start_tile(&self) -> u128 { self.inner.start_tile() }

    #[getter]
    fn stop_tile(&self) -> u128 { self.inner.stop_tile() }

    #[getter]
    fn closed(&self) -> bool { self.inner.is_closed() }

    #[getter]
    fn validated(&self) -> bool { self.inner.is_validated() }
}
