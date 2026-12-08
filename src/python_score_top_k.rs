//! Native top-k retrieval between two saved indexes with bounded input batches.

use crate::python_score_file::{block_rows, score_error};
use crate::{python_index, python_stats, ScoreFileTopK, SearchOptions};
use crate::python_index::BatchOptions;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Retrieve the best k candidates for each selected row of a saved query index.
///
/// Yields (first_query_row, match_lists). Each match is a (candidate_id, score)
/// tuple with the original candidate row ID. Undefined scores are omitted.
/// min_score is inclusive and ties favor the smaller candidate ID. Equal query
/// and candidate row IDs are eligible by default, including for the same file.
/// candidate_indices accepts a sequence or CandidateSelection of original
/// candidate IDs. exclude_index removes one candidate for every query;
/// exclude_self=True removes candidate ID i for original query row i. Duplicate
/// vectors at other IDs remain eligible. These filters combine with min_score.
///
/// Query rows in [start_row, stop_row) use their original IDs for self exclusion.
/// candidate_indices_by_query accepts one shortlist for each selected query row,
/// starting at start_row. Each entry can be a sequence of IDs, CandidateSelection,
/// or None for all candidates. An empty shortlist yields no matches. Use this
/// in place of candidate_indices to rerank query-specific candidate sets.
/// Filters never bypass validation of the complete candidate snapshot.
/// An omitted seed is chosen once and exposed as seed so a run can be replayed.
/// Keep output provisional until both input checksums and exact EOF validate.
/// finish() and normal context exit validate unread input; close() and exceptional
/// exit release the inputs. File reads, scoring, and validation release the GIL.
#[pyclass(name = "ScoreFileTopK", module = "fast_vector_similarity")]
pub(crate) struct PyScoreFileTopK {
    inner: ScoreFileTopK,
}

#[pymethods]
impl PyScoreFileTopK {
    #[new]
    #[pyo3(signature = (query_path, candidate_path, k, *, seed=None, query_block_rows=None, candidate_block_rows=None, min_score=None, start_row=None, stop_row=None, candidate_indices=None, exclude_index=None, exclude_self=false, candidate_indices_by_query=None))]
    fn new(
        py: Python<'_>,
        query_path: &PyAny,
        candidate_path: &PyAny,
        k: &PyAny,
        seed: Option<&PyAny>,
        query_block_rows: Option<&PyAny>,
        candidate_block_rows: Option<&PyAny>,
        min_score: Option<&PyAny>,
        start_row: Option<&PyAny>,
        stop_row: Option<&PyAny>,
        candidate_indices: Option<&PyAny>,
        exclude_index: Option<&PyAny>,
        exclude_self: bool,
        candidate_indices_by_query: Option<&PyAny>,
    ) -> PyResult<Self> {
        let k = python_index::nonnegative_size(k, "k")?;
        let seed = python_stats::seed(seed)?;
        let query_rows = block_rows(query_block_rows, "query_block_rows")?;
        let candidate_rows = block_rows(candidate_block_rows, "candidate_block_rows")?;
        let min_score = python_index::minimum_score(min_score)?;
        let exclude_index = python_index::optional_index(exclude_index, "exclude_index")?;
        let start = python_index::optional_index(start_row, "start_row")?.unwrap_or(0);
        let stop = python_index::optional_index(stop_row, "stop_row")?;
        let query_path = python_index::snapshot_path(py, query_path)?;
        let candidate_path = python_index::snapshot_path(py, candidate_path)?;
        let mut inner = py.allow_threads(|| match stop {
            Some(stop) => ScoreFileTopK::open_range(
                query_path, candidate_path, k, seed, query_rows, candidate_rows, min_score, start..stop,
            ),
            None => ScoreFileTopK::open_range(
                query_path, candidate_path, k, seed, query_rows, candidate_rows, min_score, start..,
            ),
        }).map_err(score_error)?;
        let inner = python_index::with_batch_options(
            py, inner.candidate_rows(), inner.row_stop() - inner.row_start(),
            candidate_indices, candidate_indices_by_query, None, None, None,
            move |filters, _| {
                let shared = match filters {
                    BatchOptions::Shared(options) => options.selection,
                    BatchOptions::PerQuery(_) => None,
                };
                inner.configure_filters(
                    SearchOptions { selection: shared, exclude_index, min_score }, exclude_self,
                )?;
                match filters {
                    BatchOptions::Shared(_) => Ok(inner),
                    BatchOptions::PerQuery(options) => inner.with_query_selections(
                        options.iter().map(|option| option.selection.cloned()).collect(),
                    ),
                }
            },
        )?.map_err(score_error)?;
        Ok(Self { inner })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> { slf }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<(usize, Vec<Vec<(usize, f64)>>)>> {
        py.allow_threads(|| self.inner.next().transpose())
            .map(|batch| batch.map(|(offset, rows)| {
                (offset, rows.into_iter().map(python_index::matches).collect())
            }))
            .map_err(score_error)
    }

    /// Validate unread input and skip all remaining ranking work.
    fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        py.allow_threads(|| self.inner.finish()).map_err(score_error)
    }

    /// Release the pinned inputs immediately.
    fn close(&mut self, py: Python<'_>) {
        py.allow_threads(|| self.inner.close());
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        if slf.inner.is_closed() {
            return Err(PyValueError::new_err("score file iterator is closed"));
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
        if exc_type.is_none() {
            self.finish(py)?;
        } else {
            self.close(py);
        }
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
