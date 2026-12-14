//! Bounded angular retrieval and cross-measure ranking from four saved indexes.

use crate::python_cosine_lsh_file::{error, size};
use crate::python_index::{self, BatchOptions};
use crate::{python_stats, CosineLshFileRerankedTopK, SearchOptions};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Stream approximate retrieval and cross-measure reranking from saved corpora.
///
/// angular_query_path contains prepared cosine queries; scoring_query_path
/// contains the same query rows prepared for the target measure. candidate_path
/// is a saved .fvslsh angular index, and scoring_path is an aligned .fvs scoring
/// corpus. Query counts and dimensions must agree, as must the candidate counts
/// and dimensions; both scoring files must use the same measure. Semantic row
/// alignment is the caller's responsibility. Original raw embeddings are not
/// needed and saved ranks, histograms, coordinates and norms are reused.
///
/// Yields (first_query_row, match_lists), retaining at most one block from each
/// query representation, one scoring block, bounded bucket cursors and top-k
/// heaps. Complete candidate unions are never materialized. The default block
/// sizes are 128 query rows and 256 candidate rows, with one probe per table.
/// Returned scores, inclusive min_score and seeded streams belong to the target
/// measure. Ties favor lower candidate IDs. Probes restrict retrieval, so true
/// target-measure neighbors outside the angular shortlist can be missed.
///
/// start_row/stop_row select a half-open query range. Candidate filters use
/// original global IDs. candidate_indices_by_query and exclude_indices contain
/// one entry per selected query. None searches all candidates; an empty list
/// searches none. Shared and per-query candidate selections are mutually
/// exclusive. exclude_index, exclude_indices and exclude_self combine; self
/// exclusion removes the original query ID only when it exists in the corpus.
/// An omitted seed is chosen once and exposed by seed for reproducible replay.
///
/// All four opened generations stay pinned across pathname replacement. Keep
/// output provisional until exhaustion or finish() validates complete inputs,
/// including skipped prefixes and suffixes. The last selected block is withheld
/// until that validation succeeds. finish and normal context exit skip remaining
/// searches while validating unread input; close and exceptional exit release
/// the inputs without claiming validation. I/O and scoring release the GIL.
#[pyclass(name = "CosineLshFileRerankedTopK", module = "fast_vector_similarity")]
pub(crate) struct PyCosineLshFileRerankedTopK {
    inner: CosineLshFileRerankedTopK,
}

#[pymethods]
impl PyCosineLshFileRerankedTopK {
    #[new]
    #[pyo3(signature = (angular_query_path, scoring_query_path, candidate_path, scoring_path, k, *, probes_per_table=None, query_block_rows=None, candidate_block_rows=None, seed=None, min_score=None, candidate_indices=None, exclude_index=None, exclude_self=false, candidate_indices_by_query=None, exclude_indices=None, start_row=None, stop_row=None))]
    fn new(
        py: Python<'_>, angular_query_path: &PyAny, scoring_query_path: &PyAny,
        candidate_path: &PyAny, scoring_path: &PyAny, k: &PyAny,
        probes_per_table: Option<&PyAny>, query_block_rows: Option<&PyAny>,
        candidate_block_rows: Option<&PyAny>, seed: Option<&PyAny>, min_score: Option<&PyAny>,
        candidate_indices: Option<&PyAny>, exclude_index: Option<&PyAny>, exclude_self: bool,
        candidate_indices_by_query: Option<&PyAny>, exclude_indices: Option<&PyAny>,
        start_row: Option<&PyAny>, stop_row: Option<&PyAny>,
    ) -> PyResult<Self> {
        let k = python_index::nonnegative_size(k, "k")?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        let query_rows = size(query_block_rows, "query_block_rows", 128)?;
        let candidate_rows = size(candidate_block_rows, "candidate_block_rows", 256)?;
        let seed = python_stats::seed(seed)?;
        let minimum = python_index::minimum_score(min_score)?;
        let common_exclude = python_index::optional_index(exclude_index, "exclude_index")?;
        let start = python_index::optional_index(start_row, "start_row")?.unwrap_or(0);
        let stop = python_index::optional_index(stop_row, "stop_row")?;
        let angular_query_path = python_index::snapshot_path(py, angular_query_path)?;
        let scoring_query_path = python_index::snapshot_path(py, scoring_query_path)?;
        let candidate_path = python_index::snapshot_path(py, candidate_path)?;
        let scoring_path = python_index::snapshot_path(py, scoring_path)?;
        let options = SearchOptions { min_score: minimum, ..Default::default() };
        let mut inner = py.allow_threads(|| match stop {
            Some(stop) => CosineLshFileRerankedTopK::open_range_filtered(
                angular_query_path, scoring_query_path, candidate_path, scoring_path,
                k, probes, query_rows, candidate_rows, seed, options, false, start..stop,
            ),
            None => CosineLshFileRerankedTopK::open_range_filtered(
                angular_query_path, scoring_query_path, candidate_path, scoring_path,
                k, probes, query_rows, candidate_rows, seed, options, false, start..,
            ),
        }).map_err(error)?;
        let inner = python_index::with_batch_options(
            py, inner.candidate_rows(), inner.row_stop() - inner.row_start(),
            candidate_indices, candidate_indices_by_query, exclude_index, exclude_indices, min_score,
            move |filters, excluded| {
                let common = match filters {
                    BatchOptions::Shared(options) => options,
                    BatchOptions::PerQuery(_) => SearchOptions {
                        selection: None, exclude_index: common_exclude, min_score: minimum,
                    },
                };
                inner.configure_filters(common, exclude_self)?;
                let inner = match filters {
                    BatchOptions::Shared(_) => inner,
                    BatchOptions::PerQuery(options) => inner.with_query_selections(
                        options.iter().map(|option| option.selection.cloned()).collect(),
                    )?,
                };
                match excluded {
                    Some(excluded) => inner.with_exclude_indices(excluded.to_vec()),
                    None => Ok(inner),
                }
            },
        )?.map_err(error)?;
        Ok(Self { inner })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> { slf }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<(usize, Vec<Vec<(usize, f64)>>)>> {
        py.allow_threads(|| self.inner.next().transpose())
            .map(|batch| batch.map(|(offset, rows)|
                (offset, rows.into_iter().map(python_index::matches).collect())))
            .map_err(error)
    }

    /// Validate all unread input without performing remaining searches.
    fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| self.inner.finish()).map_err(error)
    }

    /// Release all pinned inputs without claiming complete validation.
    fn close(&mut self, py: Python<'_>) { py.allow_threads(|| self.inner.close()); }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        if slf.inner.is_closed() { return Err(PyValueError::new_err("angular reranking iterator is closed")); }
        Ok(slf)
    }

    fn __exit__(
        &mut self, py: Python<'_>, exc_type: &PyAny, _exc_value: &PyAny, _traceback: &PyAny,
    ) -> PyResult<bool> {
        if exc_type.is_none() { self.finish(py)?; } else { self.close(py); }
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
    fn k(&self) -> usize { self.inner.k() }
    #[getter]
    fn probes_per_table(&self) -> usize { self.inner.probes_per_table() }
    #[getter]
    fn seed(&self) -> u64 { self.inner.seed() }
    #[getter]
    fn min_score(&self) -> Option<f64> { self.inner.min_score() }
    #[getter]
    fn exclude_index(&self) -> Option<usize> { self.inner.exclude_index() }
    #[getter]
    fn exclude_self(&self) -> bool { self.inner.exclude_self() }
    #[getter]
    fn start_row(&self) -> usize { self.inner.row_start() }
    #[getter]
    fn stop_row(&self) -> usize { self.inner.row_stop() }
    #[getter]
    fn closed(&self) -> bool { self.inner.is_closed() }
    #[getter]
    fn validated(&self) -> bool { self.inner.is_validated() }
}
