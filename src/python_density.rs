//! Python exact density clustering over a saved index.
use crate::{python_index, python_score_file::{block_rows, score_error}, python_stats};
use pyo3::{exceptions::PyValueError, prelude::*};

pub(crate) struct MinSamples(usize);

impl<'py> FromPyObject<'py> for MinSamples {
    fn extract(value: &'py PyAny) -> PyResult<Self> {
        let count = python_index::nonnegative_size(value, "min_samples")?;
        if count == 0 { return Err(PyValueError::new_err("min_samples must be positive")); }
        Ok(Self(count))
    }
}

/// Return one DBSCAN cluster label per saved row, using an inclusive minimum
/// similarity and counting each row itself. Noise is -1. A border touching
/// multiple components joins the one with the smallest core row ID. Set
/// min_samples=1 for connected components. File reads and scoring release the GIL.
#[pyfunction]
#[pyo3(signature = (path, min_score, min_samples=MinSamples(5), *, seed=None, block_rows=None))]
#[pyo3(text_signature = "(path, min_score, min_samples=5, *, seed=None, block_rows=None)")]
pub(crate) fn dbscan_file(
    py: Python<'_>, path: &PyAny, min_score: &PyAny, min_samples: MinSamples,
    seed: Option<&PyAny>, block_rows: Option<&PyAny>,
) -> PyResult<Vec<isize>> {
    let threshold = python_index::minimum_score(Some(min_score))?
        .ok_or_else(|| PyValueError::new_err("min_score must be a finite real number"))?;
    let rows = self::block_rows(block_rows, "block_rows")?;
    let seed = python_stats::seed(seed)?;
    let path = python_index::snapshot_path(py, path)?;
    py.allow_threads(|| crate::dbscan_file(path, threshold, min_samples.0, seed, rows)).map_err(score_error)
}

/// Run exact DBSCAN for several similarity cutoffs with shared score tiles.
/// min_scores must be a nonempty sequence of finite numbers. Each returned
/// list follows original row order, and the lists follow the cutoff order.
/// All cutoffs share the same pair scores, including for sampled measures.
#[pyfunction]
#[pyo3(signature = (path, min_scores, min_samples=MinSamples(5), *, seed=None, block_rows=None))]
#[pyo3(text_signature = "(path, min_scores, min_samples=5, *, seed=None, block_rows=None)")]
pub(crate) fn dbscan_file_many(
    py: Python<'_>, path: &PyAny, min_scores: &PyAny, min_samples: MinSamples,
    seed: Option<&PyAny>, block_rows: Option<&PyAny>,
) -> PyResult<Vec<Vec<isize>>> {
    let cutoffs = python_index::vector(py, min_scores, "min_scores")?.into_raw_vec();
    let rows = self::block_rows(block_rows, "block_rows")?;
    let seed = python_stats::seed(seed)?;
    let path = python_index::snapshot_path(py, path)?;
    py.allow_threads(|| crate::dbscan_file_many(path, &cutoffs, min_samples.0, seed, rows))
        .map_err(score_error)
}
