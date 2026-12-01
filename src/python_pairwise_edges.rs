//! Sparse, thresholded graph edges from a saved prepared index.

use crate::python_score_file::{block_rows, score_error};
use crate::{python_index, python_stats, PairwiseFileEdges};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Stream every unordered pair meeting a finite inclusive similarity threshold.
///
/// Each item is a nonempty list of at most chunk_size (row, column, score)
/// tuples, always with row < column. Every qualifying pair appears once.
/// Self pairs and undefined scores are omitted; there is no per-row k limit.
/// All metrics use the saved index's prepared representation and canonical
/// pairwise random streams. Explicit seeds preserve scores across block sizes.
/// Traversal is tile-major, then row-major within each tile; edge order may
/// change with block_rows. The default block size is 128 and chunk size 4096.
///
/// Only bounded input blocks, a score tile, and an output chunk are retained.
/// All pairs are evaluated, even when few meet the threshold. start_tile and
/// stop_tile select whole tile ranges for independent partitions; use the same
/// block size, threshold, seed and immutable snapshot for every partition.
/// There is no allocation or collection length hint based on the total graph.
///
/// The source remains pinned and must stay unchanged in place. Earlier chunks
/// are provisional until complete validation. The final selected chunk is
/// withheld until the complete snapshot validates, including skipped prefixes
/// and suffixes and empty trailing tiles. finish validates unread input while
/// skipping remaining edges; close releases it without validation. Normal
/// context exit finishes, exceptional exit closes. File I/O and numerical work
/// release the GIL. Retained chunks own their tuples independently.
#[pyclass(name = "PairwiseFileEdges", module = "fast_vector_similarity")]
pub(crate) struct PyPairwiseFileEdges {
    inner: PairwiseFileEdges,
}

#[pymethods]
impl PyPairwiseFileEdges {
    #[new]
    #[pyo3(signature = (path, min_score, *, seed=None, block_rows=None, chunk_size=None, start_tile=None, stop_tile=None))]
    fn new(
        py: Python<'_>,
        path: &PyAny,
        min_score: &PyAny,
        seed: Option<&PyAny>,
        block_rows: Option<&PyAny>,
        chunk_size: Option<&PyAny>,
        start_tile: Option<&PyAny>,
        stop_tile: Option<&PyAny>,
    ) -> PyResult<Self> {
        let minimum = python_index::minimum_score(Some(min_score))?
            .ok_or_else(|| PyValueError::new_err("min_score must be a finite real number"))?;
        let block_rows = self::block_rows(block_rows, "block_rows")?;
        if block_rows.checked_mul(block_rows)
            .is_none_or(|count| count > isize::MAX as usize / 8)
        {
            return Err(PyValueError::new_err("block_rows exceeds addressable score tile size"));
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
            return Err(PyValueError::new_err("tile range is out of bounds"));
        }
        let path = python_index::snapshot_path(py, path)?;
        let inner = py.allow_threads(|| match stop {
            Some(stop) => PairwiseFileEdges::open_range(
                path, minimum, seed, block_rows, chunk_size, start..stop,
            ),
            None => PairwiseFileEdges::open_range(
                path, minimum, seed, block_rows, chunk_size, start..,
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

    /// Validate the complete source while skipping remaining edge calculations.
    fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| self.inner.finish()).map_err(score_error)
    }

    /// Release the source immediately, without claiming validation.
    fn close(&mut self, py: Python<'_>) {
        py.allow_threads(|| self.inner.close());
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        if slf.inner.is_closed() {
            return Err(PyValueError::new_err("pairwise edge iterator is closed"));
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
    fn total_rows(&self) -> usize { self.inner.total_rows() }

    #[getter]
    fn dimensions(&self) -> usize { self.inner.dimensions() }

    #[getter]
    fn similarity_measure(&self) -> &'static str { self.inner.measure().as_str() }

    #[getter]
    fn block_rows(&self) -> usize { self.inner.block_rows() }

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
