//! Native Python access to exact top-k accumulation over successive blocks.

use crate::{python_index, python_stats, SearchOptions, SimilarityMeasure, StreamingTopK};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Keep the best k original row IDs while scanning a corpus in successive blocks.
///
/// The query and each supplied block are copied from finite real-number
/// sequences or float32/float64 buffers. Row IDs continue across blocks,
/// including rows with undefined scores. A fixed seed makes scores independent
/// of block boundaries. Numerical work releases the GIL; serialize add_block
/// calls to one instance. Independent instances can execute concurrently.
#[pyclass(name = "StreamingTopK", module = "fast_vector_similarity")]
pub(crate) struct PyStreamingTopK {
    inner: StreamingTopK,
}

#[pymethods]
impl PyStreamingTopK {
    #[new]
    #[pyo3(signature = (query, k, similarity_measure = "cosine_similarity", *, seed = None))]
    fn new(
        py: Python<'_>,
        query: &PyAny,
        k: &PyAny,
        similarity_measure: &str,
        seed: Option<&PyAny>,
    ) -> PyResult<Self> {
        let query = python_index::vector(py, query, "query")?;
        let k = python_index::nonnegative_size(k, "k")?;
        let measure = similarity_measure
            .parse::<SimilarityMeasure>()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let seed = python_stats::seed(seed)?;
        Ok(Self {
            inner: py.allow_threads(|| StreamingTopK::new(query, k, measure, seed)),
        })
    }

    /// Append candidate rows with the query's number of coordinates.
    ///
    /// Inputs are copied in logical order before computation. A rejected block
    /// leaves rows_seen and matches unchanged. An empty block is valid, and k=0
    /// still validates inputs and advances row IDs for nonempty blocks.
    /// Filters use block-local row indices and apply before top-k selection.
    /// Returned IDs and seeded streams use global positions; all rows consume
    /// IDs even when filtered out. min_score applies only to this block.
    #[pyo3(signature = (candidates, *, candidate_indices=None, exclude_index=None, min_score=None))]
    fn add_block(
        &mut self,
        py: Python<'_>,
        candidates: &PyAny,
        candidate_indices: Option<&PyAny>,
        exclude_index: Option<&PyAny>,
        min_score: Option<&PyAny>,
    ) -> PyResult<()> {
        let candidates = python_index::matrix(
            py,
            candidates,
            "candidates",
            Some(self.inner.dimensions()),
        )?;
        let selection = python_index::candidate_filter(candidate_indices, candidates.nrows())?;
        let options = SearchOptions {
            selection: selection.as_ref().map(python_index::CandidateFilter::selection),
            exclude_index: python_index::optional_index(exclude_index, "exclude_index")?,
            min_score: python_index::minimum_score(min_score)?,
        };
        py.allow_threads(|| self.inner.add_block_filtered(&candidates, options))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Return a snapshot of (original_row_id, score) pairs, best first.
    /// Equal scores use smaller row IDs; undefined scores are excluded.
    fn matches(&self, py: Python<'_>) -> Vec<(usize, f64)> {
        py.allow_threads(|| {
            self.inner
                .matches()
                .iter()
                .map(|entry| (entry.index, entry.score))
                .collect()
        })
    }

    #[getter]
    fn rows_seen(&self) -> usize {
        self.inner.rows_seen()
    }

    #[getter]
    fn dimensions(&self) -> usize {
        self.inner.dimensions()
    }

    #[getter]
    fn k(&self) -> usize {
        self.inner.k()
    }

    #[getter]
    fn similarity_measure(&self) -> &'static str {
        self.inner.measure().as_str()
    }
}
