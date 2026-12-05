//! Native Python top-k accumulation over exact blocks or approximate LSH shards.

use crate::{
    python_index, python_stats, CosineLshFileIndex, SearchOptions, SimilarityMeasure, StreamingTopK, StreamingTopKMany,
};
use crate::python_cosine_lsh::PyCosineLshIndex;
use crate::python_cosine_lsh_file::PyCosineLshFileIndex;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use crate::index::persistence::SnapshotReader;
use std::fs::File;

fn streaming_snapshot_error(error: std::io::Error) -> PyErr {
    if error.kind() == std::io::ErrorKind::InvalidInput {
        PyValueError::new_err(error.to_string())
    } else {
        python_index::snapshot_error(error)
    }
}

fn snapshot_chunk_rows(value: Option<&PyAny>) -> PyResult<usize> {
    let rows = value
        .filter(|value| !value.is_none())
        .map(|value| python_index::nonnegative_size(value, "chunk_rows"))
        .transpose()?
        .unwrap_or(4096);
    if rows == 0 {
        return Err(PyValueError::new_err("chunk_rows must be greater than zero"));
    }
    Ok(rows)
}

fn lsh_probes(value: Option<&PyAny>) -> PyResult<usize> {
    value.filter(|value| !value.is_none())
        .map(|value| python_index::nonnegative_size(value, "probes_per_table"))
        .transpose().map(|value| value.unwrap_or(1))
}

fn lsh_index(value: &PyAny) -> PyResult<PyRef<'_, PyCosineLshIndex>> {
    value.extract::<PyRef<'_, PyCosineLshIndex>>()
        .map_err(|_| PyValueError::new_err("index must be a CosineLshIndex"))
}

fn with_open_lsh_file(
    py: Python<'_>, path: &PyAny, append: impl FnOnce(&CosineLshFileIndex) -> PyResult<()>,
) -> PyResult<()> {
    if let Ok(handle) = path.downcast::<pyo3::PyCell<PyCosineLshFileIndex>>() {
        let handle = handle.try_borrow()?;
        return append(handle.require_open()?);
    }
    let path = python_index::snapshot_path(py, path)?;
    let index = py.allow_threads(|| CosineLshFileIndex::open(path))
        .map_err(python_index::snapshot_error)?;
    append(&index)
}

/// Keep the best k original row IDs while scanning a corpus in successive blocks.
///
/// The query and each supplied block are copied from finite real-number
/// sequences or float32/float64 buffers. Row IDs continue across blocks,
/// including rows with undefined scores. A fixed seed makes scores independent
/// of block boundaries. add_index also accepts an immutable prepared index
/// without copying or preparing its corpus again. Numerical work releases the
/// GIL; serialize append calls to one instance. Independent instances can
/// execute concurrently.
/// Cosine streams also accept add_lsh_index/add_lsh_file for approximate shard
/// retrieval. Exact block methods keep exhaustive coverage; LSH methods merge
/// exact scores only for retrieved candidates. Saved shard embeddings and postings stay on disk.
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

    /// Start from one saved query row of a SimilarityIndex or CosineIndex.
    ///
    /// query_row defaults to the first row. The metric and dimensions are
    /// inferred from the index. Cached query data is copied once without
    /// repeating preparation; the source index is not retained. Numerical
    /// work releases the GIL. Row validation still runs for k=0.
    #[staticmethod]
    #[pyo3(signature = (index, k, query_row=None, *, seed=None))]
    fn from_index(
        py: Python<'_>,
        index: &PyAny,
        k: &PyAny,
        query_row: Option<&PyAny>,
        seed: Option<&PyAny>,
    ) -> PyResult<Self> {
        let index = python_index::prepared_index(index)?;
        let k = python_index::nonnegative_size(k, "k")?;
        let query_row = python_index::optional_index(query_row, "query_row")?.unwrap_or(0);
        let seed = python_stats::seed(seed)?;
        py.allow_threads(|| StreamingTopK::from_index(index, query_row, k, seed))
            .map(|inner| Self { inner })
            .map_err(|error| PyValueError::new_err(error.to_string()))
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

    /// Search a prepared SimilarityIndex or CosineIndex as the next block.
    ///
    /// The index must use this stream's metric and dimensions. Its cached
    /// representation is borrowed without copying or reconstructing raw rows.
    /// Filters use index-local positions; results and seeded streams use global
    /// row IDs after the preceding blocks. Every index row advances rows_seen.
    /// A rejected append changes neither progress nor matches. The stream does
    /// not retain the index, so a loaded shard can be released after this call.
    #[pyo3(signature = (index, *, candidate_indices=None, exclude_index=None, min_score=None))]
    fn add_index(
        &mut self,
        py: Python<'_>,
        index: &PyAny,
        candidate_indices: Option<&PyAny>,
        exclude_index: Option<&PyAny>,
        min_score: Option<&PyAny>,
    ) -> PyResult<()> {
        let index = python_index::prepared_index(index)?;
        let selection = python_index::candidate_filter(candidate_indices, index.len())?;
        let options = SearchOptions {
            selection: selection.as_ref().map(python_index::CandidateFilter::selection),
            exclude_index: python_index::optional_index(exclude_index, "exclude_index")?,
            min_score: python_index::minimum_score(min_score)?,
        };
        py.allow_threads(|| self.inner.add_index_filtered(index, options))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Search an independent CosineLshIndex as the next approximate shard.
    ///
    /// This stream must use cosine and matching dimensions. probes_per_table
    /// defaults to 1 and is validated against this shard. Independent seeds,
    /// planes, and table configurations are allowed. Shard-local filters apply
    /// before exact cosine ranking of retrieved candidates. All shard rows
    /// advance global IDs, including undefined or deleted rows. The index is
    /// borrowed only for this call; no full shortlist is retained. Probing all
    /// buckets of every shard recovers exhaustive eligible cosine results.
    #[pyo3(signature = (index, *, probes_per_table=None, candidate_indices=None, exclude_index=None, min_score=None))]
    fn add_lsh_index(
        &mut self,
        py: Python<'_>,
        index: &PyAny,
        probes_per_table: Option<&PyAny>,
        candidate_indices: Option<&PyAny>,
        exclude_index: Option<&PyAny>,
        min_score: Option<&PyAny>,
    ) -> PyResult<()> {
        let index_ref = lsh_index(index)?;
        let index = &index_ref.inner;
        let probes = lsh_probes(probes_per_table)?;
        let selection = python_index::candidate_filter(candidate_indices, index.len())?;
        let options = SearchOptions {
            selection: selection.as_ref().map(python_index::CandidateFilter::selection),
            exclude_index: python_index::optional_index(exclude_index, "exclude_index")?,
            min_score: python_index::minimum_score(min_score)?,
        };
        py.allow_threads(|| self.inner.add_lsh_index_filtered(index, probes, options))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Search a saved cosine LSH shard with bounded memory. Pass a path or
    /// an open CosineLshFileIndex to reuse its validation across calls.
    /// Actual saved planes and postings are fully validated before mutation,
    /// including checksum and EOF even for k=0 or an undefined query. Corrupt
    /// files and invalid probes, dimensions, or shard-local filters leave both
    /// matches and rows_seen unchanged. I/O and scoring release the GIL.
    #[pyo3(signature = (path, *, probes_per_table=None, candidate_indices=None, exclude_index=None, min_score=None))]
    fn add_lsh_file(
        &mut self,
        py: Python<'_>,
        path: &PyAny,
        probes_per_table: Option<&PyAny>,
        candidate_indices: Option<&PyAny>,
        exclude_index: Option<&PyAny>,
        min_score: Option<&PyAny>,
    ) -> PyResult<()> {
        let probes = lsh_probes(probes_per_table)?;
        with_open_lsh_file(py, path, |index| {
            let selection = python_index::candidate_filter(candidate_indices, index.len())?;
            let options = SearchOptions {
                selection: selection.as_ref().map(python_index::CandidateFilter::selection),
                exclude_index: python_index::optional_index(exclude_index, "exclude_index")?,
                min_score: python_index::minimum_score(min_score)?,
            };
            py.allow_threads(|| self.inner.add_open_lsh_file_filtered(index, probes, options))
                .map_err(streaming_snapshot_error)
        })
    }


    /// Search a saved prepared index with bounded resident candidate storage.
    ///
    /// chunk_rows defaults to 4096 and must be positive. The snapshot is read
    /// once, decoded without repeating corpus preparation, and fully validated.
    /// Its checksum, shape, metric, and filters are checked before any results
    /// or progress are committed. Corrupt or truncated files leave this stream
    /// unchanged. candidate_indices and exclude_index address the whole file;
    /// output row IDs include all preceding blocks. Disk I/O and scoring
    /// release the GIL. The file is closed when this call returns.
    #[pyo3(signature = (path, *, chunk_rows=None, candidate_indices=None, exclude_index=None, min_score=None))]
    fn add_file(
        &mut self,
        py: Python<'_>,
        path: &PyAny,
        chunk_rows: Option<&PyAny>,
        candidate_indices: Option<&PyAny>,
        exclude_index: Option<&PyAny>,
        min_score: Option<&PyAny>,
    ) -> PyResult<()> {
        let chunk_rows = snapshot_chunk_rows(chunk_rows)?;
        let path = python_index::snapshot_path(py, path)?;
        let snapshot = py
            .allow_threads(|| SnapshotReader::new(File::open(path)?))
            .map_err(python_index::snapshot_error)?;
        let selection = python_index::candidate_filter(candidate_indices, snapshot.len())?;
        let options = SearchOptions {
            selection: selection.as_ref().map(python_index::CandidateFilter::selection),
            exclude_index: python_index::optional_index(exclude_index, "exclude_index")?,
            min_score: python_index::minimum_score(min_score)?,
        };
        py.allow_threads(|| self.inner.add_snapshot_filtered(snapshot, chunk_rows, options))
            .map_err(streaming_snapshot_error)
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

/// Search a fixed query matrix while reading candidate blocks once.
///
/// Each query keeps its own best k original corpus row IDs. Query order is
/// preserved, and a fixed seed has the same meaning as in repeated single-query
/// searches. Python inputs are copied once per call before numerical work
/// releases the GIL. Each candidate block is shared across the queries and is
/// discarded after merging its results; the complete corpus is never retained.
/// Prepared indexes can be shared directly through add_index without another
/// corpus copy. Serialize append calls to an instance. Independent instances
/// may run concurrently.
/// Cosine streams may interleave exact blocks with approximate LSH shards via
/// add_lsh_index/add_lsh_file. They rank retrieved candidates with exact cosine
/// scores; exhaustive coverage requires probing every bucket. Saved LSH shards keep embeddings and postings on disk.
#[pyclass(name = "StreamingTopKMany", module = "fast_vector_similarity")]
pub(crate) struct PyStreamingTopKMany {
    inner: StreamingTopKMany,
}

#[pymethods]
impl PyStreamingTopKMany {
    #[new]
    #[pyo3(signature = (queries, k, similarity_measure = None, *, seed = None, dimensions = None))]
    fn new(
        py: Python<'_>,
        queries: &PyAny,
        k: &PyAny,
        similarity_measure: Option<&str>,
        seed: Option<&PyAny>,
        dimensions: Option<&PyAny>,
    ) -> PyResult<Self> {
        let dimensions = dimensions
            .filter(|value| !value.is_none())
            .map(|value| python_index::nonnegative_size(value, "dimensions"))
            .transpose()?;
        let queries = python_index::matrix(py, queries, "queries", dimensions)?;
        let k = python_index::nonnegative_size(k, "k")?;
        let measure = similarity_measure
            .unwrap_or("cosine_similarity")
            .parse::<SimilarityMeasure>()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let seed = python_stats::seed(seed)?;
        Ok(Self {
            inner: py.allow_threads(|| StreamingTopKMany::new(queries, k, measure, seed)),
        })
    }

    /// Start from every saved query row of a SimilarityIndex or CosineIndex.
    ///
    /// Query order, metric, and dimensions are inherited from the index,
    /// including for an empty query set. Cached coordinates, ranks, and
    /// histograms are copied once without repeating preparation. The source
    /// index may be released after this call; numerical work releases the GIL.
    #[staticmethod]
    #[pyo3(signature = (index, k, *, seed=None))]
    fn from_index(
        py: Python<'_>,
        index: &PyAny,
        k: &PyAny,
        seed: Option<&PyAny>,
    ) -> PyResult<Self> {
        let index = python_index::prepared_index(index)?;
        let k = python_index::nonnegative_size(k, "k")?;
        let seed = python_stats::seed(seed)?;
        Ok(Self {
            inner: py.allow_threads(|| StreamingTopKMany::from_index(index, k, seed)),
        })
    }

    /// The number of query rows, including queries whose scores are undefined.
    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Append one block to the corpus shared by every query.
    ///
    /// A rejected block leaves all matches and rows_seen unchanged. Empty
    /// blocks are valid. Validation and row counting still occur with k=0 or
    /// no query rows. The optional constructor dimensions retains the schema
    /// for an empty query list; a two-dimensional array carries its own shape.
    /// candidate_indices and exclude_index use block-local row positions.
    /// exclude_indices supplies one global row ID or None per query; IDs in
    /// other blocks are ignored. All exclusions combine before top-k selection.
    /// Filters affect only this append. Repeat global self IDs and min_score
    /// on every block to apply them throughout the stream.
    #[pyo3(signature = (candidates, *, candidate_indices=None, exclude_index=None, exclude_indices=None, min_score=None, candidate_indices_by_query=None))]
    fn add_block(
        &mut self,
        py: Python<'_>,
        candidates: &PyAny,
        candidate_indices: Option<&PyAny>,
        exclude_index: Option<&PyAny>,
        exclude_indices: Option<&PyAny>,
        min_score: Option<&PyAny>,
        candidate_indices_by_query: Option<&PyAny>,
    ) -> PyResult<()> {
        let candidates = python_index::matrix(
            py,
            candidates,
            "candidates",
            Some(self.inner.dimensions()),
        )?;
        python_index::with_batch_options(
            py, candidates.nrows(), self.inner.len(), candidate_indices, candidate_indices_by_query,
            exclude_index, exclude_indices, min_score, |filters, excluded| match filters {
                python_index::BatchOptions::Shared(options) =>
                    self.inner.add_block_filtered(&candidates, options, excluded),
                python_index::BatchOptions::PerQuery(options) =>
                    self.inner.add_block_with_options(&candidates, options, excluded),
            },
        )?.map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Search one prepared SimilarityIndex or CosineIndex for every query.
    ///
    /// The index's metric and dimensions must match. No corpus copy or
    /// re-preparation is needed, and this call retains no reference afterward.
    /// candidate_indices and exclude_index use index-local row positions;
    /// exclude_indices holds one global self ID or None per query. Filters
    /// apply before selection and only to this append. Validation precedes any
    /// mutation even with k=0, an empty index, or an empty query batch.
    #[pyo3(signature = (index, *, candidate_indices=None, exclude_index=None, exclude_indices=None, min_score=None, candidate_indices_by_query=None))]
    fn add_index(
        &mut self,
        py: Python<'_>,
        index: &PyAny,
        candidate_indices: Option<&PyAny>,
        exclude_index: Option<&PyAny>,
        exclude_indices: Option<&PyAny>,
        min_score: Option<&PyAny>,
        candidate_indices_by_query: Option<&PyAny>,
    ) -> PyResult<()> {
        let index = python_index::prepared_index(index)?;
        python_index::with_batch_options(
            py, index.len(), self.inner.len(), candidate_indices, candidate_indices_by_query,
            exclude_index, exclude_indices, min_score, |filters, excluded| match filters {
                python_index::BatchOptions::Shared(options) =>
                    self.inner.add_index_filtered(index, options, excluded),
                python_index::BatchOptions::PerQuery(options) =>
                    self.inner.add_index_with_options(index, options, excluded),
            },
        )?.map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Search an independent LSH shard for every owned cosine query.
    ///
    /// probes_per_table defaults to 1; shard planes/configurations may differ.
    /// candidate_indices, candidate_indices_by_query, and exclude_index use
    /// shard-local IDs. exclude_indices has one global stream ID or None per
    /// query, including future IDs. All filters combine before ranking and
    /// affect only this append. Every shard row advances progress, including
    /// undefined or deleted rows. Any validation failure preserves all state.
    #[pyo3(signature = (index, *, probes_per_table=None, candidate_indices=None, exclude_index=None, exclude_indices=None, min_score=None, candidate_indices_by_query=None))]
    fn add_lsh_index(
        &mut self,
        py: Python<'_>,
        index: &PyAny,
        probes_per_table: Option<&PyAny>,
        candidate_indices: Option<&PyAny>,
        exclude_index: Option<&PyAny>,
        exclude_indices: Option<&PyAny>,
        min_score: Option<&PyAny>,
        candidate_indices_by_query: Option<&PyAny>,
    ) -> PyResult<()> {
        let index_ref = lsh_index(index)?;
        let index = &index_ref.inner;
        let probes = lsh_probes(probes_per_table)?;
        python_index::with_batch_options(
            py, index.len(), self.inner.len(), candidate_indices, candidate_indices_by_query,
            exclude_index, exclude_indices, min_score, |filters, excluded| match filters {
                python_index::BatchOptions::Shared(options) =>
                    self.inner.add_lsh_index_filtered(index, probes, options, excluded),
                python_index::BatchOptions::PerQuery(options) =>
                    self.inner.add_lsh_index_with_options(index, probes, options, excluded),
            },
        )?.map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Search a saved LSH shard with bounded memory for every query.
    ///
    /// Supply a path or reuse an open CosineLshFileIndex. Filters address this shard,
    /// except exclude_indices which retains global stream numbering. Saved
    /// hyperplanes/postings are reused exactly. Opening validates the complete
    /// file, including with no queries or k=0. File or input errors leave all results and
    /// progress unchanged. Loading and scoring release the GIL.
    #[pyo3(signature = (path, *, probes_per_table=None, candidate_indices=None, exclude_index=None, exclude_indices=None, min_score=None, candidate_indices_by_query=None))]
    fn add_lsh_file(
        &mut self,
        py: Python<'_>,
        path: &PyAny,
        probes_per_table: Option<&PyAny>,
        candidate_indices: Option<&PyAny>,
        exclude_index: Option<&PyAny>,
        exclude_indices: Option<&PyAny>,
        min_score: Option<&PyAny>,
        candidate_indices_by_query: Option<&PyAny>,
    ) -> PyResult<()> {
        let probes = lsh_probes(probes_per_table)?;
        with_open_lsh_file(py, path, |index| {
            python_index::with_batch_options(
                py, index.len(), self.inner.len(), candidate_indices, candidate_indices_by_query,
                exclude_index, exclude_indices, min_score, |filters, excluded| match filters {
                    python_index::BatchOptions::Shared(options) =>
                        self.inner.add_open_lsh_file_filtered(index, probes, options, excluded),
                    python_index::BatchOptions::PerQuery(options) =>
                        self.inner.add_open_lsh_file_with_options(index, probes, options, excluded),
                },
            )?.map_err(streaming_snapshot_error)
        })
    }


    /// Search a saved prepared index for every query using bounded row chunks.
    ///
    /// chunk_rows defaults to 4096 and must be positive. Preparation is reused
    /// directly from the file. candidate_indices and exclude_index refer to
    /// rows of the whole snapshot; exclude_indices contains global self IDs,
    /// including preceding blocks, and may contain None. All file bytes and
    /// filters are validated even for k=0 or an empty query batch. An I/O,
    /// checksum, or validation failure leaves every query and rows_seen
    /// unchanged. Reading and numerical work release the GIL.
    #[pyo3(signature = (path, *, chunk_rows=None, candidate_indices=None, exclude_index=None, exclude_indices=None, min_score=None, candidate_indices_by_query=None))]
    fn add_file(
        &mut self,
        py: Python<'_>,
        path: &PyAny,
        chunk_rows: Option<&PyAny>,
        candidate_indices: Option<&PyAny>,
        exclude_index: Option<&PyAny>,
        exclude_indices: Option<&PyAny>,
        min_score: Option<&PyAny>,
        candidate_indices_by_query: Option<&PyAny>,
    ) -> PyResult<()> {
        let chunk_rows = snapshot_chunk_rows(chunk_rows)?;
        let path = python_index::snapshot_path(py, path)?;
        let snapshot = py
            .allow_threads(|| SnapshotReader::new(File::open(path)?))
            .map_err(python_index::snapshot_error)?;
        python_index::with_batch_options(
            py, snapshot.len(), self.inner.len(), candidate_indices, candidate_indices_by_query,
            exclude_index, exclude_indices, min_score, |filters, excluded| match filters {
                python_index::BatchOptions::Shared(options) =>
                    self.inner.add_snapshot_filtered(snapshot, chunk_rows, options, excluded),
                python_index::BatchOptions::PerQuery(options) =>
                    self.inner.add_snapshot_with_options(snapshot, chunk_rows, options, excluded),
            },
        )?.map_err(streaming_snapshot_error)
    }

    /// Return one best-first (original_row_id, score) list per query.
    ///
    /// The returned nested lists are independent snapshots. Exact ties prefer
    /// smaller global row IDs; undefined scores are omitted from each list.
    fn matches(&self, py: Python<'_>) -> Vec<Vec<(usize, f64)>> {
        py.allow_threads(|| {
            self.inner
                .matches()
                .iter()
                .map(|matches| {
                    matches
                        .iter()
                        .map(|entry| (entry.index, entry.score))
                        .collect()
                })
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
