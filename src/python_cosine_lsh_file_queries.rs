//! Bounded saved-query ANN retrieval with pinned source lifetimes.

use crate::python_cosine_lsh_file::{error, size};
use crate::python_index::{self, BatchOptions};
use crate::{CosineLshFileTopK, SearchOptions};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Stream approximate cosine top-k from a saved cosine query .fvs corpus
/// against an independent saved .fvslsh candidate index. Yields
/// (first_query_row, match_lists), with original candidate IDs and exact cosine
/// scores. Results match CosineLshIndex.top_k_index for the same probes and
/// filters. Only one query block and ranked output block are retained; the
/// candidate corpus, postings and complete shortlists stay on disk.
///
/// start_row/stop_row choose a half-open query range. Candidate filters use
/// global candidate IDs; candidate_indices_by_query and exclude_indices have
/// one entry per selected query, starting at start_row. A None candidate list
/// searches every candidate; an empty list yields no matches. Shared and
/// per-query candidate selections are mutually exclusive. exclude_index,
/// exclude_indices and exclude_self combine. Self exclusion uses the original
/// query row ID, and matching IDs are otherwise eligible. min_score is inclusive.
///
/// Both files remain pinned even if their pathnames are replaced. The angular
/// index validates fully on opening. Keep output provisional until the query
/// checksum and exact EOF validate at exhaustion or successful finish(). The
/// final selected batch is withheld until any skipped query suffix validates.
/// finish and normal context exit validate unread rows without ranking them;
/// close and exceptional exit release both files without claiming validation.
/// File I/O and numerical work release the GIL.
#[pyclass(name = "CosineLshFileTopK", module = "fast_vector_similarity")]
pub(crate) struct PyCosineLshFileTopK {
    inner: CosineLshFileTopK,
}

#[pymethods]
impl PyCosineLshFileTopK {
    #[new]
    #[pyo3(signature = (query_path, candidate_path, k, *, probes_per_table=None, query_block_rows=None, min_score=None, start_row=None, stop_row=None, candidate_indices=None, exclude_index=None, exclude_indices=None, exclude_self=false, candidate_indices_by_query=None))]
    fn new(
        py: Python<'_>, query_path: &PyAny, candidate_path: &PyAny, k: &PyAny,
        probes_per_table: Option<&PyAny>, query_block_rows: Option<&PyAny>, min_score: Option<&PyAny>,
        start_row: Option<&PyAny>, stop_row: Option<&PyAny>, candidate_indices: Option<&PyAny>,
        exclude_index: Option<&PyAny>, exclude_indices: Option<&PyAny>, exclude_self: bool,
        candidate_indices_by_query: Option<&PyAny>,
    ) -> PyResult<Self> {
        let k = python_index::nonnegative_size(k, "k")?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        let query_rows = size(query_block_rows, "query_block_rows", 128)?;
        let minimum = python_index::minimum_score(min_score)?;
        let common_exclude = python_index::optional_index(exclude_index, "exclude_index")?;
        let start = python_index::optional_index(start_row, "start_row")?.unwrap_or(0);
        let stop = python_index::optional_index(stop_row, "stop_row")?;
        let query_path = python_index::snapshot_path(py, query_path)?;
        let candidate_path = python_index::snapshot_path(py, candidate_path)?;
        let mut inner = py.allow_threads(|| match stop {
            Some(stop) => CosineLshFileTopK::open_range(
                query_path, candidate_path, k, probes, query_rows, minimum, start..stop,
            ),
            None => CosineLshFileTopK::open_range(
                query_path, candidate_path, k, probes, query_rows, minimum, start..,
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

    /// Validate unread input while skipping all remaining retrieval work.
    fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| self.inner.finish()).map_err(error)
    }

    /// Release both pinned inputs without validating unread query rows.
    fn close(&mut self, py: Python<'_>) { py.allow_threads(|| self.inner.close()); }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        if slf.inner.is_closed() { return Err(PyValueError::new_err("angular query iterator is closed")); }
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
    fn k(&self) -> usize { self.inner.k() }
    #[getter]
    fn probes_per_table(&self) -> usize { self.inner.probes_per_table() }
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
