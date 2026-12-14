//! Python access to approximate cosine search over a prepared corpus.
use crate::{python_index, python_stats, CosineLshError, CosineLshIndex, CosineLshTopKRows, SearchOptions};
use crate::python_index::{BatchOptions, CandidateFilter};
use pyo3::{exceptions::{PyMemoryError, PyValueError}, prelude::*, types::PyBytes};

fn size(value: Option<&PyAny>, name: &str, default: usize) -> PyResult<usize> {
    value.map_or(Ok(default), |value| python_index::nonnegative_size(value, name))
}

fn error(err: CosineLshError) -> PyErr {
    match err {
        CosineLshError::AppendCapacity | CosineLshError::EditCapacity =>
            PyMemoryError::new_err(err.to_string()),
        _ => PyValueError::new_err(err.to_string()),
    }
}

/// Build a random-hyperplane index over a CosineIndex or cosine SimilarityIndex.
/// Defaults to 8 tables, 12 bits per table and seed 0. Returned scores are
/// exact within the selected buckets. A true nearest neighbor can be missed.
#[pyclass(name = "CosineLshIndex", module = "fast_vector_similarity", frozen)]
pub(crate) struct PyCosineLshIndex {
    pub(crate) inner: CosineLshIndex,
}

#[pymethods]
impl PyCosineLshIndex {
    #[new]
    #[pyo3(signature = (index, *, tables=None, bits=None, seed=None))]
    fn new(py: Python<'_>, index: &PyAny, tables: Option<&PyAny>, bits: Option<&PyAny>,
           seed: Option<&PyAny>) -> PyResult<Self> {
        let index = python_index::prepared_index(index)?;
        let tables = size(tables, "tables", 8)?;
        let bits = size(bits, "bits", 12)?;
        let seed = python_stats::seed(seed)?.unwrap_or(0);
        py.allow_threads(|| CosineLshIndex::from_index(index, tables, bits, seed))
            .map(|inner| Self { inner }).map_err(error)
    }

    /// Atomically save the corpus, actual hyperplanes, and bucket postings.
    fn save(&self, py: Python<'_>, path: &PyAny) -> PyResult<()> {
        let path = python_index::snapshot_path(py, path)?;
        py.allow_threads(|| self.inner.save(path)).map_err(python_index::snapshot_error)
    }

    /// Load a self-contained LSH snapshot without regenerating its planes.
    #[staticmethod]
    fn load(py: Python<'_>, path: &PyAny) -> PyResult<Self> {
        let path = python_index::snapshot_path(py, path)?;
        py.allow_threads(|| CosineLshIndex::load(path))
            .map(|inner| Self { inner }).map_err(python_index::snapshot_error)
    }

    /// Return the complete versioned LSH snapshot as immutable bytes.
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<&'py PyBytes> {
        let bytes = py.allow_threads(|| {
            let mut bytes = Vec::new();
            self.inner.write_to(&mut bytes).map(|()| bytes)
        }).map_err(python_index::snapshot_error)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Restore an LSH snapshot, rejecting invalid, truncated, or trailing data.
    #[staticmethod]
    fn from_bytes(py: Python<'_>, data: &PyBytes) -> PyResult<Self> {
        let data = data.as_bytes();
        py.allow_threads(|| CosineLshIndex::read_from(data))
            .map(|inner| Self { inner }).map_err(python_index::snapshot_error)
    }

    /// Return a new index with additional raw rows, retaining old row IDs and
    /// actual hyperplanes. Only the new rows are normalized and hashed. The
    /// original index and any existing graph iterators remain unchanged.
    #[pyo3(signature = (candidates))]
    fn with_appended(&self, py: Python<'_>, candidates: &PyAny) -> PyResult<Self> {
        let rows = python_index::matrix(py, candidates, "candidates", Some(self.dimensions()))?;
        py.allow_threads(|| self.inner.with_appended(rows))
            .map(|inner| Self { inner }).map_err(error)
    }

    /// Append a prepared CosineIndex or cosine SimilarityIndex without
    /// renormalizing its rows. This returns a new immutable corpus snapshot;
    /// existing candidate filters must be rebuilt for its new corpus size.
    #[pyo3(signature = (index))]
    fn with_appended_index(&self, py: Python<'_>, index: &PyAny) -> PyResult<Self> {
        let rows = python_index::prepared_index(index)?;
        py.allow_threads(|| self.inner.with_appended_index(rows))
            .map(|inner| Self { inner }).map_err(error)
    }

    /// Return a new index with the supplied original row IDs replaced.
    /// Replacement rows correspond to row_ids in their supplied order.
    /// Duplicate IDs are rejected. Only replacements are normalized and
    /// hashed; unchanged prepared rows and actual hyperplanes are preserved.
    /// Original IDs, total length, metadata selections and existing readers
    /// remain valid. Numerical work releases the GIL.
    #[pyo3(signature = (row_ids, candidates))]
    fn with_replaced(&self, py: Python<'_>, row_ids: &PyAny, candidates: &PyAny) -> PyResult<Self> {
        let row_ids = python_index::row_indices(row_ids, "row_ids")?;
        let rows = python_index::matrix(py, candidates, "candidates", Some(self.dimensions()))?;
        py.allow_threads(|| self.inner.with_replaced(&row_ids, rows))
            .map(|inner| Self { inner }).map_err(error)
    }

    /// Replace original row slots from a prepared cosine index without
    /// repeating normalization. Its rows correspond to row_ids in order.
    /// Dimensions, measure, counts and IDs are validated even for empty edits.
    #[pyo3(signature = (row_ids, index))]
    fn with_replaced_index(&self, py: Python<'_>, row_ids: &PyAny, index: &PyAny) -> PyResult<Self> {
        let row_ids = python_index::row_indices(row_ids, "row_ids")?;
        let rows = python_index::prepared_index(index)?;
        py.allow_threads(|| self.inner.with_replaced_index(&row_ids, rows))
            .map(|inner| Self { inner }).map_err(error)
    }

    /// Return a new index with these row IDs deactivated as zero-vector slots.
    /// IDs are not compacted: len() and all remaining IDs stay unchanged.
    /// Removed rows disappear from candidate retrieval and ranking and have
    /// empty graph rows. Duplicate removal IDs are accepted. Replacements
    /// can reactivate the same slots. Actual planes survive deleting every
    /// valid row, saving/loading the empty generation, and refilling it.
    #[pyo3(signature = (row_ids))]
    fn without_rows(&self, py: Python<'_>, row_ids: &PyAny) -> PyResult<Self> {
        let row_ids = python_index::row_indices(row_ids, "row_ids")?;
        py.allow_threads(|| self.inner.without_rows(&row_ids))
            .map(|inner| Self { inner }).map_err(error)
    }

    fn __len__(&self) -> usize { self.inner.len() }
    #[getter]
    fn dimensions(&self) -> usize { self.inner.dimensions() }
    #[getter]
    fn tables(&self) -> usize { self.inner.tables() }
    #[getter]
    fn bits(&self) -> usize { self.inner.bits() }
    #[getter]
    fn seed(&self) -> u64 { self.inner.seed() }
    #[getter]
    fn max_probes_per_table(&self) -> usize { self.inner.max_probes_per_table() }

    /// Return a CandidateSelection with original corpus row IDs. Additional
    /// probes cross combinations of nearby hyperplane boundaries.
    #[pyo3(signature = (query, *, probes_per_table=None))]
    fn candidates(&self, py: Python<'_>, query: &PyAny, probes_per_table: Option<&PyAny>)
        -> PyResult<python_index::PyCandidateSelection> {
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        let query = python_index::vector(py, query, "query")?;
        py.allow_threads(|| self.inner.candidates(&query, probes))
            .map(python_index::PyCandidateSelection::from_inner).map_err(error)
    }

    /// Return one reusable shortlist per query, in input order.
    #[pyo3(signature = (queries, *, probes_per_table=None))]
    fn candidates_many(&self, py: Python<'_>, queries: &PyAny, probes_per_table: Option<&PyAny>)
        -> PyResult<Vec<python_index::PyCandidateSelection>> {
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        let queries = python_index::matrix(py, queries, "queries", Some(self.dimensions()))?;
        py.allow_threads(|| self.inner.candidates_many(&queries, probes))
            .map(|rows| rows.into_iter().map(python_index::PyCandidateSelection::from_inner).collect())
            .map_err(error)
    }

    /// Rank eligible shortlisted rows by exact cosine similarity. Metadata
    /// filters apply before ranking and retain original corpus row IDs.
    #[pyo3(signature = (query, k=None, *, probes_per_table=None, min_score=None, exclude_index=None, candidate_indices=None))]
    fn top_k(&self, py: Python<'_>, query: &PyAny, k: Option<&PyAny>, probes_per_table: Option<&PyAny>,
             min_score: Option<&PyAny>, exclude_index: Option<&PyAny>,
             candidate_indices: Option<&PyAny>) -> PyResult<Vec<(usize, f64)>> {
        let query = python_index::vector(py, query, "query")?;
        let k = size(k, "k", 10)?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        let minimum = python_index::minimum_score(min_score)?;
        let excluded = python_index::optional_index(exclude_index, "exclude_index")?;
        let filter = python_index::candidate_filter(candidate_indices, self.inner.len())?;
        let options = SearchOptions {
            selection: filter.as_ref().map(CandidateFilter::selection),
            exclude_index: excluded,
            min_score: minimum,
        };
        py.allow_threads(|| self.inner.top_k_filtered(&query, k, probes, options))
            .map(python_index::matches).map_err(error)
    }

    /// Rank a query batch without retaining a complete batch of shortlists.
    /// exclude_indices has one optional original corpus row ID per query.
    #[pyo3(signature = (queries, k=None, *, probes_per_table=None, min_score=None, exclude_indices=None, candidate_indices=None, exclude_index=None, candidate_indices_by_query=None))]
    fn top_k_many(&self, py: Python<'_>, queries: &PyAny, k: Option<&PyAny>,
                  probes_per_table: Option<&PyAny>, min_score: Option<&PyAny>,
                  exclude_indices: Option<&PyAny>, candidate_indices: Option<&PyAny>,
                  exclude_index: Option<&PyAny>, candidate_indices_by_query: Option<&PyAny>)
        -> PyResult<Vec<Vec<(usize, f64)>>> {
        let queries = python_index::matrix(py, queries, "queries", Some(self.dimensions()))?;
        let k = size(k, "k", 10)?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        python_index::with_batch_options(
            py, self.inner.len(), queries.nrows(), candidate_indices, candidate_indices_by_query,
            exclude_index, exclude_indices, min_score, |filters, excluded| match filters {
                BatchOptions::Shared(options) =>
                    self.inner.top_k_many_filtered(&queries, k, probes, options, excluded),
                BatchOptions::PerQuery(options) =>
                    self.inner.top_k_many_with_options(&queries, k, probes, options, excluded),
            },
        )?
            .map(|rows| rows.into_iter().map(python_index::matches).collect())
            .map_err(error)
    }

    /// Retrieve angular candidates and rerank them with a prepared scoring index.
    ///
    /// scoring_index must have the same original corpus rows, order and
    /// dimensions; its metric may be any supported measure. Shape is checked,
    /// while semantic row alignment is the caller's responsibility. min_score
    /// and returned scores use the reranking metric. Seeded results match the
    /// explicit candidates -> scoring_index.top_k pipeline. Candidate unions
    /// are streamed without materializing a shortlist. Angular-undefined rows
    /// remain ineligible even if another metric could score them.
    #[pyo3(signature = (query, scoring_index, k=None, *, probes_per_table=None, seed=None, min_score=None, exclude_index=None, candidate_indices=None))]
    fn top_k_reranked(&self, py: Python<'_>, query: &PyAny, scoring_index: &PyAny,
                      k: Option<&PyAny>, probes_per_table: Option<&PyAny>, seed: Option<&PyAny>,
                      min_score: Option<&PyAny>, exclude_index: Option<&PyAny>,
                      candidate_indices: Option<&PyAny>) -> PyResult<Vec<(usize, f64)>> {
        let query = python_index::vector(py, query, "query")?;
        let scoring_index = python_index::prepared_index(scoring_index)?;
        let k = size(k, "k", 10)?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        let seed = python_stats::seed(seed)?;
        let filter = python_index::candidate_filter(candidate_indices, self.inner.len())?;
        let options = SearchOptions {
            selection: filter.as_ref().map(CandidateFilter::selection),
            exclude_index: python_index::optional_index(exclude_index, "exclude_index")?,
            min_score: python_index::minimum_score(min_score)?,
        };
        py.allow_threads(|| self.inner.top_k_reranked_filtered(
            &query, scoring_index, k, probes, seed, options,
        )).map(python_index::matches).map_err(error)
    }

    /// Fused angular retrieval and target-metric reranking for a query batch.
    ///
    /// Shared/per-query metadata selections, both exclusions, and inclusive
    /// thresholds apply before ranking. Candidate IDs and seeds keep original
    /// corpus identity. At most active workers' query preparation and bucket
    /// streams are retained, plus the returned top-k lists. A batch does not
    /// materialize every angular shortlist. Numerical work releases the GIL.
    #[pyo3(signature = (queries, scoring_index, k=None, *, probes_per_table=None, seed=None, min_score=None, exclude_indices=None, candidate_indices=None, exclude_index=None, candidate_indices_by_query=None))]
    fn top_k_reranked_many(&self, py: Python<'_>, queries: &PyAny, scoring_index: &PyAny,
                           k: Option<&PyAny>, probes_per_table: Option<&PyAny>, seed: Option<&PyAny>,
                           min_score: Option<&PyAny>, exclude_indices: Option<&PyAny>,
                           candidate_indices: Option<&PyAny>, exclude_index: Option<&PyAny>,
                           candidate_indices_by_query: Option<&PyAny>) -> PyResult<Vec<Vec<(usize, f64)>>> {
        let queries = python_index::matrix(py, queries, "queries", Some(self.dimensions()))?;
        let scoring_index = python_index::prepared_index(scoring_index)?;
        let k = size(k, "k", 10)?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        let seed = python_stats::seed(seed)?;
        python_index::with_batch_options(
            py, self.inner.len(), queries.nrows(), candidate_indices, candidate_indices_by_query,
            exclude_index, exclude_indices, min_score, |filters, excluded| match filters {
                BatchOptions::Shared(options) => self.inner.top_k_reranked_many_filtered(
                    &queries, scoring_index, k, probes, seed, options, excluded,
                ),
                BatchOptions::PerQuery(options) => self.inner.top_k_reranked_many_with_options(
                    &queries, scoring_index, k, probes, seed, options, excluded,
                ),
            },
        )?.map(|rows| rows.into_iter().map(python_index::matches).collect()).map_err(error)
    }

    /// Retrieve with prepared cosine queries and rank using independently
    /// prepared target-metric queries. Both query indexes have corresponding
    /// rows; scoring_queries and scoring_index use the same measure. Shapes
    /// and measures validate even for k=0 or empty batches. Semantic row
    /// alignment remains the caller's responsibility.
    ///
    /// Cached coordinates, norms, ranks and histograms are reused directly.
    /// Shared/per-query candidate selections, exclusions and min_score apply
    /// to original candidate IDs and target-metric scores. Candidate unions
    /// stream into bounded top-k heaps; raw queries and complete shortlists
    /// are not reconstructed. Numerical work releases the GIL.
    #[pyo3(signature = (angular_queries, scoring_queries, scoring_index, k=None, *, probes_per_table=None, seed=None, min_score=None, exclude_indices=None, candidate_indices=None, exclude_index=None, candidate_indices_by_query=None))]
    fn top_k_reranked_index(
        &self, py: Python<'_>, angular_queries: &PyAny, scoring_queries: &PyAny,
        scoring_index: &PyAny, k: Option<&PyAny>, probes_per_table: Option<&PyAny>,
        seed: Option<&PyAny>, min_score: Option<&PyAny>, exclude_indices: Option<&PyAny>,
        candidate_indices: Option<&PyAny>, exclude_index: Option<&PyAny>,
        candidate_indices_by_query: Option<&PyAny>,
    ) -> PyResult<Vec<Vec<(usize, f64)>>> {
        let angular_queries = python_index::prepared_index(angular_queries)?;
        let scoring_queries = python_index::prepared_index(scoring_queries)?;
        let scoring_index = python_index::prepared_index(scoring_index)?;
        let k = size(k, "k", 10)?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        let seed = python_stats::seed(seed)?;
        python_index::with_batch_options(
            py, self.inner.len(), angular_queries.len(), candidate_indices, candidate_indices_by_query,
            exclude_index, exclude_indices, min_score, |filters, excluded| match filters {
                BatchOptions::Shared(options) => self.inner.top_k_reranked_index(
                    angular_queries, scoring_queries, scoring_index, k, probes, seed, options, excluded,
                ),
                BatchOptions::PerQuery(options) => self.inner.top_k_reranked_index_with_options(
                    angular_queries, scoring_queries, scoring_index, k, probes, seed, options, excluded,
                ),
            },
        )?.map(|rows| rows.into_iter().map(python_index::matches).collect()).map_err(error)
    }

    /// Return angular shortlists directly from a prepared cosine query index.
    #[pyo3(signature = (query_index, *, probes_per_table=None))]
    fn candidates_index(&self, py: Python<'_>, query_index: &PyAny,
                        probes_per_table: Option<&PyAny>)
        -> PyResult<Vec<python_index::PyCandidateSelection>> {
        let queries = python_index::prepared_index(query_index)?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        py.allow_threads(|| self.inner.candidates_index(queries, probes))
            .map(|rows| rows.into_iter().map(python_index::PyCandidateSelection::from_inner).collect())
            .map_err(error)
    }

    /// Rank prepared cosine query rows without repeating their normalization.
    /// Shared and per-query metadata filters use original candidate row IDs.
    #[pyo3(signature = (query_index, k=None, *, probes_per_table=None, min_score=None, exclude_indices=None, candidate_indices=None, exclude_index=None, candidate_indices_by_query=None))]
    fn top_k_index(&self, py: Python<'_>, query_index: &PyAny, k: Option<&PyAny>,
                   probes_per_table: Option<&PyAny>, min_score: Option<&PyAny>,
                   exclude_indices: Option<&PyAny>, candidate_indices: Option<&PyAny>,
                   exclude_index: Option<&PyAny>, candidate_indices_by_query: Option<&PyAny>)
        -> PyResult<Vec<Vec<(usize, f64)>>> {
        let queries = python_index::prepared_index(query_index)?;
        let k = size(k, "k", 10)?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        python_index::with_batch_options(
            py, self.inner.len(), queries.len(), candidate_indices, candidate_indices_by_query,
            exclude_index, exclude_indices, min_score, |filters, excluded| match filters {
                BatchOptions::Shared(options) =>
                    self.inner.top_k_index_filtered(queries, k, probes, options, excluded),
                BatchOptions::PerQuery(options) =>
                    self.inner.top_k_index_with_options(queries, k, probes, options, excluded),
            },
        )?
            .map(|rows| rows.into_iter().map(python_index::matches).collect())
            .map_err(error)
    }

    /// Build an approximate cosine neighbor graph from the stored corpus.
    /// Each row excludes its own ID while duplicate vectors remain eligible.
    #[pyo3(signature = (k=None, *, probes_per_table=None, min_score=None))]
    fn pairwise_top_k(&self, py: Python<'_>, k: Option<&PyAny>,
                      probes_per_table: Option<&PyAny>, min_score: Option<&PyAny>)
        -> PyResult<Vec<Vec<(usize, f64)>>> {
        let k = size(k, "k", 10)?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        let minimum = python_index::minimum_score(min_score)?;
        py.allow_threads(|| self.inner.pairwise_top_k(k, probes, minimum))
            .map(|rows| rows.into_iter().map(python_index::matches).collect())
            .map_err(error)
    }

    /// Stream bounded batches of approximate neighbor-graph rows. Each row
    /// searches the full indexed corpus; start_row and stop_row restrict only
    /// query rows. Skipped rows are never scored. The iterator shares this
    /// immutable index and remains usable after its original owner is dropped.
    #[pyo3(signature = (k=None, *, probes_per_table=None, min_score=None, batch_rows=None, start_row=None, stop_row=None))]
    fn pairwise_top_k_batches(&self, py: Python<'_>, k: Option<&PyAny>,
                             probes_per_table: Option<&PyAny>, min_score: Option<&PyAny>,
                             batch_rows: Option<&PyAny>, start_row: Option<&PyAny>,
                             stop_row: Option<&PyAny>) -> PyResult<PyCosineLshTopKRows> {
        PyCosineLshTopKRows::from_lookup(
            py, &self.inner, k, probes_per_table, min_score, batch_rows, start_row, stop_row,
        )
    }
}

/// Iterate over (first_row, neighbor_lists) batches of an approximate graph.
///
/// Each list contains (original_candidate_id, cosine_score) pairs. Self rows
/// are excluded, duplicate vectors stay eligible, and canonical score bits,
/// thresholds, and ties match pairwise_top_k. The half-open start_row/stop_row
/// range selects queries only. All rows still search the complete corpus.
///
/// row_offset names the next row to resume. seek_rows moves within the chosen
/// range without computing skipped rows. Each batch has at most batch_rows
/// rows (default 128). The immutable corpus and LSH tables are shared without
/// copying, while previous batches are not retained. Exhaustion, close(), and
/// either kind of context exit release the iterator's reference to the index.
/// Closing early skips all remaining scoring. Numerical work releases the GIL.
#[pyclass(name = "CosineLshTopKRows", module = "fast_vector_similarity")]
pub(crate) struct PyCosineLshTopKRows {
    inner: CosineLshTopKRows,
}

impl PyCosineLshTopKRows {
    fn from_lookup(
        py: Python<'_>, index: &CosineLshIndex, k: Option<&PyAny>,
        probes_per_table: Option<&PyAny>, min_score: Option<&PyAny>,
        batch_rows: Option<&PyAny>, start_row: Option<&PyAny>, stop_row: Option<&PyAny>,
    ) -> PyResult<Self> {
        let k = size(k, "k", 10)?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        let minimum = python_index::minimum_score(min_score)?;
        let batch = size(batch_rows, "batch_rows", 128)?;
        let start = python_index::optional_index(start_row, "start_row")?.unwrap_or(0);
        let stop = python_index::optional_index(stop_row, "stop_row")?.unwrap_or(index.len());
        py.allow_threads(|| index.pairwise_top_k_batches(k, probes, minimum, batch, start..stop))
            .map(|inner| Self { inner }).map_err(error)
    }
}

#[pymethods]
impl PyCosineLshTopKRows {
    #[new]
    #[pyo3(signature = (index, k=None, *, probes_per_table=None, min_score=None, batch_rows=None, start_row=None, stop_row=None))]
    fn new(
        py: Python<'_>, index: PyRef<'_, PyCosineLshIndex>, k: Option<&PyAny>,
        probes_per_table: Option<&PyAny>, min_score: Option<&PyAny>,
        batch_rows: Option<&PyAny>, start_row: Option<&PyAny>, stop_row: Option<&PyAny>,
    ) -> PyResult<Self> {
        Self::from_lookup(py, &index.inner, k, probes_per_table, min_score, batch_rows, start_row, stop_row)
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> { slf }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<(usize, Vec<Vec<(usize, f64)>>)>> {
        py.allow_threads(|| self.inner.next().transpose())
            .map(|batch| batch.map(|(offset, rows)| {
                (offset, rows.into_iter().map(python_index::matches).collect())
            })).map_err(error)
    }

    /// Move the next row within start_row..=stop_row, without scoring skipped
    /// rows. Invalid offsets and seeks on a closed iterator raise ValueError.
    fn seek_rows(&mut self, row: &PyAny) -> PyResult<()> {
        let row = python_index::nonnegative_size(row, "row_offset")?;
        self.inner.seek_rows(row).map_err(error)
    }

    fn close(&mut self, py: Python<'_>) {
        py.allow_threads(|| self.inner.close());
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        if slf.inner.is_closed() {
            return Err(error(CosineLshError::GraphIteratorClosed));
        }
        Ok(slf)
    }

    fn __exit__(
        &mut self, py: Python<'_>, _exc_type: &PyAny,
        _exc_value: &PyAny, _traceback: &PyAny,
    ) -> bool {
        self.close(py);
        false
    }

    #[getter]
    fn total_rows(&self) -> usize { self.inner.total_rows() }
    #[getter]
    fn dimensions(&self) -> usize { self.inner.dimensions() }
    #[getter]
    fn k(&self) -> usize { self.inner.k() }
    #[getter]
    fn probes_per_table(&self) -> usize { self.inner.probes_per_table() }
    #[getter]
    fn min_score(&self) -> Option<f64> { self.inner.min_score() }
    #[getter]
    fn batch_rows(&self) -> usize { self.inner.batch_rows() }
    #[getter]
    fn start_row(&self) -> usize { self.inner.start_row() }
    #[getter]
    fn stop_row(&self) -> usize { self.inner.stop_row() }
    #[getter]
    fn row_offset(&self) -> usize { self.inner.row_offset() }
    #[getter]
    fn seed(&self) -> u64 { self.inner.seed() }
    #[getter]
    fn closed(&self) -> bool { self.inner.is_closed() }
}
