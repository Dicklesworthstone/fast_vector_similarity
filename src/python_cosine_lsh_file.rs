//! Reusable bounded-memory ANN queries against a pinned saved index.

use crate::python_index::{self, BatchOptions, CandidateFilter};
use crate::{CosineLshFileIndex, SearchOptions};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::io;

pub(crate) fn error(error: io::Error) -> PyErr {
    if error.kind() == io::ErrorKind::InvalidInput {
        PyValueError::new_err(error.to_string())
    } else {
        python_index::snapshot_error(error)
    }
}

pub(crate) fn size(value: Option<&PyAny>, name: &str, default: usize) -> PyResult<usize> {
    value.filter(|value| !value.is_none())
        .map_or(Ok(default), |value| python_index::nonnegative_size(value, name))
}

/// Search a saved angular index without loading its corpus or postings into RAM.
///
/// Opening validates the complete snapshot and its saved bucket signatures.
/// Queries reuse the actual saved planes and read selected postings and rows
/// through the same opened file. Results match CosineLshIndex.load(...).top_k
/// exactly for the same probes and filters. The file must remain immutable;
/// atomically replacing its pathname leaves this handle on its original file.
/// Use a context manager or close() to release the file promptly. Concurrent
/// read-only searches share the handle; numerical and file work release the GIL.
#[pyclass(name = "CosineLshFileIndex", module = "fast_vector_similarity")]
pub(crate) struct PyCosineLshFileIndex {
    inner: Option<CosineLshFileIndex>,
    rows: usize,
    dimensions: usize,
    tables: usize,
    bits: usize,
    seed: u64,
    max_probes: usize,
}

impl PyCosineLshFileIndex {
    fn from_inner(inner: CosineLshFileIndex) -> Self {
        Self {
            rows: inner.len(), dimensions: inner.dimensions(), tables: inner.tables(),
            bits: inner.bits(), seed: inner.seed(), max_probes: inner.max_probes_per_table(),
            inner: Some(inner),
        }
    }

    pub(crate) fn require_open(&self) -> PyResult<&CosineLshFileIndex> {
        self.inner.as_ref().ok_or_else(|| PyValueError::new_err("saved angular index is closed"))
    }
}

#[pymethods]
impl PyCosineLshFileIndex {
    #[new]
    fn new(py: Python<'_>, path: &PyAny) -> PyResult<Self> {
        Self::open(py, path)
    }

    /// Build a self-contained .fvslsh snapshot from a saved prepared cosine .fvs
    /// corpus. block_rows bounds the row blocks and posting sort runs. Temporary
    /// runs sit beside destination, which is replaced atomically on success.
    #[staticmethod]
    #[pyo3(signature = (source, destination, *, tables=None, bits=None, seed=None, block_rows=None))]
    fn build_from_file(
        py: Python<'_>, source: &PyAny, destination: &PyAny, tables: Option<&PyAny>,
        bits: Option<&PyAny>, seed: Option<&PyAny>, block_rows: Option<&PyAny>,
    ) -> PyResult<()> {
        let source = python_index::snapshot_path(py, source)?;
        let destination = python_index::snapshot_path(py, destination)?;
        let tables = size(tables, "tables", 8)?;
        let bits = size(bits, "bits", 12)?;
        let seed = crate::python_stats::seed(seed)?.unwrap_or(0);
        let block_rows = size(block_rows, "block_rows", 1024)?;
        py.allow_threads(|| CosineLshFileIndex::build_from_file(
            source, destination, tables, bits, seed, block_rows,
        )).map_err(error)
    }

    /// Append a saved prepared cosine shard without loading or rehashing the
    /// existing corpus. New rows follow all original slots. The actual saved
    /// planes and old postings are reused, including retained empty generations.
    /// block_rows bounds decoded rows and posting sort runs. Temporary incoming
    /// data and runs sit beside destination, which is atomically replaced only
    /// after complete validation. This handle stays on its original generation;
    /// reopen destination to query the appended one, including same-path writes.
    #[pyo3(signature = (source, destination, *, block_rows=None))]
    fn append_from_file(
        &self, py: Python<'_>, source: &PyAny, destination: &PyAny, block_rows: Option<&PyAny>,
    ) -> PyResult<()> {
        let index = self.require_open()?;
        let source = python_index::snapshot_path(py, source)?;
        let destination = python_index::snapshot_path(py, destination)?;
        let block_rows = size(block_rows, "block_rows", 1024)?;
        py.allow_threads(|| index.append_from_file(source, destination, block_rows)).map_err(error)
    }

    /// Replace stable original IDs with rows from a saved prepared cosine shard.
    /// Incoming row i replaces row_ids[i]. IDs must be distinct and in bounds;
    /// the shard's row count, measure and dimensions are validated even for an
    /// empty edit. Only replacement rows are hashed, using the actual saved
    /// planes. Memory scales with edited IDs, planes and block_rows, not the
    /// complete original corpus. Both checksums are validated before atomically
    /// replacing destination. This handle remains on its original generation.
    #[pyo3(signature = (row_ids, source, destination, *, block_rows=None))]
    fn replace_from_file(
        &self, py: Python<'_>, row_ids: &PyAny, source: &PyAny, destination: &PyAny,
        block_rows: Option<&PyAny>,
    ) -> PyResult<()> {
        let index = self.require_open()?;
        let row_ids = python_index::row_indices(row_ids, "row_ids")?;
        let source = python_index::snapshot_path(py, source)?;
        let destination = python_index::snapshot_path(py, destination)?;
        let block_rows = size(block_rows, "block_rows", 1024)?;
        py.allow_threads(|| index.replace_from_file(&row_ids, source, destination, block_rows))
            .map_err(error)
    }

    /// Atomically remove original IDs without loading the saved corpus or
    /// postings. Removed slots become undefined zero-vector tombstones, keeping
    /// length and all other IDs stable. Duplicates are applied once. Actual
    /// planes survive deletion of all valid rows and later replacements can
    /// revive removed IDs. Reopen destination to query the new generation.
    #[pyo3(signature = (row_ids, destination))]
    fn remove_rows(&self, py: Python<'_>, row_ids: &PyAny, destination: &PyAny) -> PyResult<()> {
        let index = self.require_open()?;
        let row_ids = python_index::row_indices(row_ids, "row_ids")?;
        let destination = python_index::snapshot_path(py, destination)?;
        py.allow_threads(|| index.remove_rows(&row_ids, destination)).map_err(error)
    }

    /// Validate and open an existing v1 or v2 .fvslsh snapshot. This does not
    /// rewrite the file or regenerate its planes from the seed. Opening scans
    /// the complete snapshot; reuse the returned handle for repeated queries.
    #[staticmethod]
    fn open(py: Python<'_>, path: &PyAny) -> PyResult<Self> {
        let path = python_index::snapshot_path(py, path)?;
        py.allow_threads(|| CosineLshFileIndex::open(path))
            .map(Self::from_inner).map_err(error)
    }

    fn __len__(&self) -> usize { self.rows }
    #[getter]
    fn dimensions(&self) -> usize { self.dimensions }
    #[getter]
    fn tables(&self) -> usize { self.tables }
    #[getter]
    fn bits(&self) -> usize { self.bits }
    #[getter]
    fn seed(&self) -> u64 { self.seed }
    #[getter]
    fn max_probes_per_table(&self) -> usize { self.max_probes }
    #[getter]
    fn closed(&self) -> bool { self.inner.is_none() }

    fn __repr__(&self) -> String {
        format!("CosineLshFileIndex(rows={}, dimensions={}, tables={}, bits={}, closed={})",
                self.rows, self.dimensions, self.tables, self.bits, self.closed())
    }

    /// Release the pinned file. Repeated close calls are harmless. Header
    /// properties remain readable, while subsequent searches raise ValueError.
    fn close(&mut self) { self.inner = None; }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        slf.require_open()?;
        Ok(slf)
    }

    fn __exit__(&mut self, _exception_type: &PyAny, _exception: &PyAny, _traceback: &PyAny) -> bool {
        self.close();
        false
    }

    /// Return the probed original row IDs as a reusable CandidateSelection.
    #[pyo3(signature = (query, *, probes_per_table=None))]
    fn candidates(&self, py: Python<'_>, query: &PyAny, probes_per_table: Option<&PyAny>)
        -> PyResult<python_index::PyCandidateSelection> {
        let index = self.require_open()?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        let query = python_index::vector(py, query, "query")?;
        py.allow_threads(|| index.candidates(&query, probes))
            .map(python_index::PyCandidateSelection::from_inner).map_err(error)
    }

    /// Return one reusable CandidateSelection per query, in input order.
    #[pyo3(signature = (queries, *, probes_per_table=None))]
    fn candidates_many(&self, py: Python<'_>, queries: &PyAny, probes_per_table: Option<&PyAny>)
        -> PyResult<Vec<python_index::PyCandidateSelection>> {
        let index = self.require_open()?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        let queries = python_index::matrix(py, queries, "queries", Some(self.dimensions))?;
        py.allow_threads(|| index.candidates_many(&queries, probes))
            .map(|rows| rows.into_iter().map(python_index::PyCandidateSelection::from_inner).collect())
            .map_err(error)
    }

    /// Return angular shortlists from a prepared cosine query index. Saved
    /// coordinates and cached norms are reused without normalization.
    #[pyo3(signature = (query_index, *, probes_per_table=None))]
    fn candidates_index(&self, py: Python<'_>, query_index: &PyAny,
                        probes_per_table: Option<&PyAny>)
        -> PyResult<Vec<python_index::PyCandidateSelection>> {
        let index = self.require_open()?;
        let queries = python_index::prepared_index(query_index)?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        py.allow_threads(|| index.candidates_index(queries, probes))
            .map(|rows| rows.into_iter().map(python_index::PyCandidateSelection::from_inner).collect())
            .map_err(error)
    }

    /// Return exact cosine scores for the approximate retrieved set, ordered
    /// by descending score and then original row ID. Candidate filters apply
    /// before bounded ranking. No full corpus or candidate union is loaded.
    #[pyo3(signature = (query, k=None, *, probes_per_table=None, min_score=None, exclude_index=None, candidate_indices=None))]
    fn top_k(
        &self, py: Python<'_>, query: &PyAny, k: Option<&PyAny>,
        probes_per_table: Option<&PyAny>, min_score: Option<&PyAny>,
        exclude_index: Option<&PyAny>, candidate_indices: Option<&PyAny>,
    ) -> PyResult<Vec<(usize, f64)>> {
        let index = self.require_open()?;
        let query = python_index::vector(py, query, "query")?;
        let k = size(k, "k", 10)?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        let minimum = python_index::minimum_score(min_score)?;
        let excluded = python_index::optional_index(exclude_index, "exclude_index")?;
        let filter = python_index::candidate_filter(candidate_indices, self.rows)?;
        let options = SearchOptions {
            selection: filter.as_ref().map(CandidateFilter::selection),
            exclude_index: excluded, min_score: minimum,
        };
        py.allow_threads(|| index.top_k_filtered(&query, k, probes, options))
            .map(python_index::matches).map_err(error)
    }

    /// Query the saved corpus against itself for rows [start_row, stop_row).
    /// Each query searches the full index and excludes its own row ID.
    /// Scores and ties match the same slice of CosineLshIndex.pairwise_top_k.
    #[pyo3(signature = (start_row, stop_row, k=None, *, probes_per_table=None, min_score=None))]
    fn pairwise_top_k_rows(
        &self, py: Python<'_>, start_row: &PyAny, stop_row: &PyAny, k: Option<&PyAny>,
        probes_per_table: Option<&PyAny>, min_score: Option<&PyAny>,
    ) -> PyResult<Vec<Vec<(usize, f64)>>> {
        let index = self.require_open()?;
        let start = python_index::nonnegative_size(start_row, "start_row")?;
        let stop = python_index::nonnegative_size(stop_row, "stop_row")?;
        let k = size(k, "k", 10)?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        let minimum = python_index::minimum_score(min_score)?;
        py.allow_threads(|| index.pairwise_top_k_rows(k, probes, minimum, start..stop))
            .map(|rows| rows.into_iter().map(python_index::matches).collect()).map_err(error)
    }

    /// Search a query batch with shared or per-query metadata filters. Queries
    /// retain input order; exclude_indices contains original corpus IDs. Each
    /// active query has bounded I/O buffers and a top-k heap, with O(queries*k)
    /// returned results. Invalid options are rejected even for empty queries.
    #[pyo3(signature = (queries, k=None, *, probes_per_table=None, min_score=None, exclude_indices=None, candidate_indices=None, exclude_index=None, candidate_indices_by_query=None))]
    fn top_k_many(
        &self, py: Python<'_>, queries: &PyAny, k: Option<&PyAny>,
        probes_per_table: Option<&PyAny>, min_score: Option<&PyAny>,
        exclude_indices: Option<&PyAny>, candidate_indices: Option<&PyAny>,
        exclude_index: Option<&PyAny>, candidate_indices_by_query: Option<&PyAny>,
    ) -> PyResult<Vec<Vec<(usize, f64)>>> {
        let index = self.require_open()?;
        let queries = python_index::matrix(py, queries, "queries", Some(self.dimensions))?;
        let k = size(k, "k", 10)?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        python_index::with_batch_options(
            py, self.rows, queries.nrows(), candidate_indices, candidate_indices_by_query,
            exclude_index, exclude_indices, min_score, |filters, excluded| match filters {
                BatchOptions::Shared(options) =>
                    index.top_k_many_filtered(&queries, k, probes, options, excluded),
                BatchOptions::PerQuery(options) =>
                    index.top_k_many_with_options(&queries, k, probes, options, excluded),
            },
        )?.map(|rows| rows.into_iter().map(python_index::matches).collect()).map_err(error)
    }

    /// Search prepared cosine query rows without normalizing them again.
    /// Accepts CosineIndex or a cosine SimilarityIndex, including chunks from
    /// SimilarityIndexReader. Shared/per-query filters and exclusions refer to
    /// original candidate IDs. No complete angular shortlists are retained.
    #[pyo3(signature = (query_index, k=None, *, probes_per_table=None, min_score=None, exclude_indices=None, candidate_indices=None, exclude_index=None, candidate_indices_by_query=None))]
    fn top_k_index(
        &self, py: Python<'_>, query_index: &PyAny, k: Option<&PyAny>,
        probes_per_table: Option<&PyAny>, min_score: Option<&PyAny>,
        exclude_indices: Option<&PyAny>, candidate_indices: Option<&PyAny>,
        exclude_index: Option<&PyAny>, candidate_indices_by_query: Option<&PyAny>,
    ) -> PyResult<Vec<Vec<(usize, f64)>>> {
        let index = self.require_open()?;
        let queries = python_index::prepared_index(query_index)?;
        let k = size(k, "k", 10)?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        python_index::with_batch_options(
            py, self.rows, queries.len(), candidate_indices, candidate_indices_by_query,
            exclude_index, exclude_indices, min_score, |filters, excluded| match filters {
                BatchOptions::Shared(options) =>
                    index.top_k_index_filtered(queries, k, probes, options, excluded),
                BatchOptions::PerQuery(options) =>
                    index.top_k_index_with_options(queries, k, probes, options, excluded),
            },
        )?.map(|rows| rows.into_iter().map(python_index::matches).collect()).map_err(error)
    }

    /// Stream on-disk angular candidates and rerank with an in-memory scoring index.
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
        let index = self.require_open()?;
        let query = python_index::vector(py, query, "query")?;
        let scoring_index = python_index::prepared_index(scoring_index)?;
        let k = size(k, "k", 10)?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        let seed = crate::python_stats::seed(seed)?;
        let filter = python_index::candidate_filter(candidate_indices, self.rows)?;
        let options = SearchOptions {
            selection: filter.as_ref().map(CandidateFilter::selection),
            exclude_index: python_index::optional_index(exclude_index, "exclude_index")?,
            min_score: python_index::minimum_score(min_score)?,
        };
        py.allow_threads(|| index.top_k_reranked_filtered(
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
        let index = self.require_open()?;
        let queries = python_index::matrix(py, queries, "queries", Some(self.dimensions))?;
        let scoring_index = python_index::prepared_index(scoring_index)?;
        let k = size(k, "k", 10)?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        let seed = crate::python_stats::seed(seed)?;
        python_index::with_batch_options(
            py, self.rows, queries.nrows(), candidate_indices, candidate_indices_by_query,
            exclude_index, exclude_indices, min_score, |filters, excluded| match filters {
                BatchOptions::Shared(options) => index.top_k_reranked_many_filtered(
                    &queries, scoring_index, k, probes, seed, options, excluded,
                ),
                BatchOptions::PerQuery(options) => index.top_k_reranked_many_with_options(
                    &queries, scoring_index, k, probes, seed, options, excluded,
                ),
            },
        )?.map(|rows| rows.into_iter().map(python_index::matches).collect()).map_err(error)
    }

    /// Retrieve with prepared cosine queries and rerank with separately prepared
    /// queries for the scoring metric. Both query indexes must contain the same
    /// number of rows in corresponding order. scoring_queries and scoring_index
    /// must use the same measure; angular_queries must use cosine. CosineIndex
    /// and SimilarityIndex arguments retain their saved coordinates, ranks,
    /// histograms and validity without reconstructing raw observations.
    ///
    /// Both candidate indexes must contain corresponding rows. Shape and metric
    /// compatibility are checked even for k=0 or an empty query batch; semantic
    /// row alignment is the caller's responsibility. Filters and exclusions use
    /// original candidate IDs. Scores and min_score use the scoring metric.
    #[pyo3(signature = (angular_queries, scoring_queries, scoring_index, k=None, *, probes_per_table=None, seed=None, min_score=None, exclude_indices=None, candidate_indices=None, exclude_index=None, candidate_indices_by_query=None))]
    fn top_k_reranked_index(
        &self, py: Python<'_>, angular_queries: &PyAny, scoring_queries: &PyAny,
        scoring_index: &PyAny, k: Option<&PyAny>, probes_per_table: Option<&PyAny>,
        seed: Option<&PyAny>, min_score: Option<&PyAny>, exclude_indices: Option<&PyAny>,
        candidate_indices: Option<&PyAny>, exclude_index: Option<&PyAny>,
        candidate_indices_by_query: Option<&PyAny>,
    ) -> PyResult<Vec<Vec<(usize, f64)>>> {
        let index = self.require_open()?;
        let angular_queries = python_index::prepared_index(angular_queries)?;
        let scoring_queries = python_index::prepared_index(scoring_queries)?;
        let scoring_index = python_index::prepared_index(scoring_index)?;
        let k = size(k, "k", 10)?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        let seed = crate::python_stats::seed(seed)?;
        python_index::with_batch_options(
            py, self.rows, angular_queries.len(), candidate_indices, candidate_indices_by_query,
            exclude_index, exclude_indices, min_score, |filters, excluded| match filters {
                BatchOptions::Shared(options) => index.top_k_reranked_index(
                    angular_queries, scoring_queries, scoring_index, k, probes, seed, options, excluded,
                ),
                BatchOptions::PerQuery(options) => index.top_k_reranked_index_with_options(
                    angular_queries, scoring_queries, scoring_index, k, probes, seed, options, excluded,
                ),
            },
        )?.map(|rows| rows.into_iter().map(python_index::matches).collect()).map_err(error)
    }

    /// Rerank on-disk angular candidates by a second saved scoring index.
    /// The scoring snapshot is streamed and validated in full before return.
    #[pyo3(signature = (query, scoring_path, k=None, *, probes_per_table=None, seed=None, chunk_rows=None, min_score=None, exclude_index=None, candidate_indices=None))]
    fn top_k_reranked_file(
        &self, py: Python<'_>, query: &PyAny, scoring_path: &PyAny, k: Option<&PyAny>,
        probes_per_table: Option<&PyAny>, seed: Option<&PyAny>, chunk_rows: Option<&PyAny>,
        min_score: Option<&PyAny>, exclude_index: Option<&PyAny>, candidate_indices: Option<&PyAny>,
    ) -> PyResult<Vec<(usize, f64)>> {
        let index = self.require_open()?;
        let query = python_index::vector(py, query, "query")?;
        let path = python_index::snapshot_path(py, scoring_path)?;
        let k = size(k, "k", 10)?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        let seed = crate::python_stats::seed(seed)?;
        let chunk_rows = size(chunk_rows, "chunk_rows", 256)?;
        let filter = python_index::candidate_filter(candidate_indices, self.rows)?;
        let options = SearchOptions {
            selection: filter.as_ref().map(CandidateFilter::selection),
            min_score: python_index::minimum_score(min_score)?,
            exclude_index: python_index::optional_index(exclude_index, "exclude_index")?,
        };
        py.allow_threads(|| index.top_k_reranked_file(&query, path, k, probes, seed, chunk_rows, options))
            .map(python_index::matches).map_err(error)
    }

    /// Rerank a query batch in one sequential pass over a saved scoring index.
    /// chunk_rows bounds decoded target rows. Bucket cursors and top-k heaps
    /// are retained per input query. Both index files must have aligned rows.
    #[pyo3(signature = (queries, scoring_path, k=None, *, probes_per_table=None, seed=None, chunk_rows=None, min_score=None, exclude_indices=None, candidate_indices=None, exclude_index=None, candidate_indices_by_query=None))]
    fn top_k_reranked_file_many(
        &self, py: Python<'_>, queries: &PyAny, scoring_path: &PyAny, k: Option<&PyAny>,
        probes_per_table: Option<&PyAny>, seed: Option<&PyAny>, chunk_rows: Option<&PyAny>,
        min_score: Option<&PyAny>, exclude_indices: Option<&PyAny>, candidate_indices: Option<&PyAny>,
        exclude_index: Option<&PyAny>, candidate_indices_by_query: Option<&PyAny>,
    ) -> PyResult<Vec<Vec<(usize, f64)>>> {
        let index = self.require_open()?;
        let queries = python_index::matrix(py, queries, "queries", Some(self.dimensions))?;
        let path = python_index::snapshot_path(py, scoring_path)?;
        let k = size(k, "k", 10)?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        let seed = crate::python_stats::seed(seed)?;
        let chunk_rows = size(chunk_rows, "chunk_rows", 256)?;
        python_index::with_batch_options(
            py, self.rows, queries.nrows(), candidate_indices, candidate_indices_by_query,
            exclude_index, exclude_indices, min_score, |filters, excluded| match filters {
                BatchOptions::Shared(options) => index.top_k_reranked_file_many(
                    &queries, path, k, probes, seed, chunk_rows, options, excluded,
                ),
                BatchOptions::PerQuery(options) => index.top_k_reranked_file_many_with_options(
                    &queries, path, k, probes, seed, chunk_rows, options, excluded,
                ),
            },
        )?.map(|rows| rows.into_iter().map(python_index::matches).collect()).map_err(error)
    }

    /// Rerank prepared query indexes against a second saved candidate index.
    /// angular_queries supplies cosine bucket coordinates; scoring_queries
    /// supplies the matching target-metric preparation. The two query indexes
    /// have corresponding rows, and scoring_path has the same candidate row
    /// numbering as this angular index. No raw query vectors are required.
    ///
    /// One sequential pass over scoring_path serves the entire query batch.
    /// chunk_rows bounds decoded scoring rows, while bucket cursors and top-k
    /// heaps are retained per query. The complete scoring snapshot is validated
    /// before return, including when k=0 or the query batch is empty. Numerical
    /// and file work release the GIL.
    #[pyo3(signature = (angular_queries, scoring_queries, scoring_path, k=None, *, probes_per_table=None, seed=None, chunk_rows=None, min_score=None, exclude_indices=None, candidate_indices=None, exclude_index=None, candidate_indices_by_query=None))]
    fn top_k_reranked_file_index(
        &self, py: Python<'_>, angular_queries: &PyAny, scoring_queries: &PyAny,
        scoring_path: &PyAny, k: Option<&PyAny>, probes_per_table: Option<&PyAny>,
        seed: Option<&PyAny>, chunk_rows: Option<&PyAny>, min_score: Option<&PyAny>,
        exclude_indices: Option<&PyAny>, candidate_indices: Option<&PyAny>,
        exclude_index: Option<&PyAny>, candidate_indices_by_query: Option<&PyAny>,
    ) -> PyResult<Vec<Vec<(usize, f64)>>> {
        let index = self.require_open()?;
        let angular_queries = python_index::prepared_index(angular_queries)?;
        let scoring_queries = python_index::prepared_index(scoring_queries)?;
        let path = python_index::snapshot_path(py, scoring_path)?;
        let k = size(k, "k", 10)?;
        let probes = size(probes_per_table, "probes_per_table", 1)?;
        let seed = crate::python_stats::seed(seed)?;
        let chunk_rows = size(chunk_rows, "chunk_rows", 256)?;
        python_index::with_batch_options(
            py, self.rows, angular_queries.len(), candidate_indices, candidate_indices_by_query,
            exclude_index, exclude_indices, min_score, |filters, excluded| match filters {
                BatchOptions::Shared(options) => index.top_k_reranked_file_index(
                    angular_queries, scoring_queries, path, k, probes, seed, chunk_rows, options, excluded,
                ),
                BatchOptions::PerQuery(options) => index.top_k_reranked_file_index_with_options(
                    angular_queries, scoring_queries, path, k, probes, seed, chunk_rows, options, excluded,
                ),
            },
        )?.map(|rows| rows.into_iter().map(python_index::matches).collect()).map_err(error)
    }

}
