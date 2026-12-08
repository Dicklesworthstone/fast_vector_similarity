mod cosine;
mod cosine_index;
mod distance_fast;
mod hoeffding;
mod histogram;
mod index;
mod kendall;
mod pairwise;
mod python_components;
mod python_cosine_lsh;
mod python_cosine_lsh_file;
mod python_density;
mod python_index;
mod python_index_reader;
mod python_index_writer;
mod python_matrix_npy;
mod python_pairwise;
mod python_pairwise_edges;
mod python_pairwise_file;
mod python_score_file;
mod python_score_edges;
mod python_score_top_k;
mod python_silhouette;
mod python_stats;
mod python_streaming;
mod query_batch;
mod search;
mod spearman;
mod stats;
mod streaming;

pub use cosine::{cosine_similarity, pearson_correlation};
pub use cosine_index::CosineIndex;
pub use index::{CosineLshError, CosineLshFileIndex, CosineLshIndex, CosineLshTopKRows, IndexEditError, SimilarityIndex};
pub use index::persistence::{
    connected_components_file,
    dbscan_file, dbscan_file_many, PairwiseFileEdges, ScoreFileEdges, SimilarityEdge,
    silhouette_samples_file, silhouette_samples_file_selected, silhouette_score_file, silhouette_scores_file, silhouette_scores_file_selected,
    write_pairwise_condensed_npy, write_pairwise_matrix_npy, write_score_matrix_npy,
    pairwise_top_k_file, PairwiseFileTiles, PairwiseFileTopK, ScoreFileTiles, ScoreFileTopK, SimilarityIndexReader, SimilarityIndexWriter,
};
pub use pairwise::{
    pairwise_distances, pairwise_distances_chunks, pairwise_distances_condensed,
    pairwise_similarity, pairwise_similarity_chunks, pairwise_similarity_condensed,
    pairwise_top_k, PairwiseChunks, PairwiseChunksError, PairwiseRangeError,
};
pub use streaming::{StreamingSearchError, StreamingTopK, StreamingTopKMany};
pub use search::{
    batch_similarity, top_k_similarity, top_k_similarity_filtered, CandidateSelection,
    SearchError, SearchOptions, SimilarityMatch,
};
pub use stats::{
    compute_bootstrapped_similarity_stats_with_intervals, score_similarity,
    BootstrapIntervalError, ParseSimilarityMeasureError, SimilarityMeasure,
};

use ndarray::prelude::*;
use ndarray::Array1;
use rayon::prelude::*;
use rand::seq::IteratorRandom;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::wrap_pyfunction;
use serde_json::Value;
use std::borrow::Cow;

fn has_non_finite<'a>(mut values: impl Iterator<Item = &'a f64>) -> bool {
    values.any(|value| !value.is_finite())
}

// A unit-interval coordinate system for nonempty, finite observations. Subtract
// before dividing to preserve nearby values at large offsets. Only halve when
// the range overflows; always halving would lose subnormal observations.
struct FiniteRange {
    minimum: f64,
    width: f64,
    halve: bool,
}

impl FiniteRange {
    fn new<S: ndarray::Data<Elem = f64>>(values: &ndarray::ArrayBase<S, Ix1>) -> Self {
        let (minimum, maximum) = values.iter().fold(
            (f64::INFINITY, f64::NEG_INFINITY),
            |(min, max), &value| (min.min(value), max.max(value)),
        );
        let width = maximum - minimum;
        if width.is_infinite() {
            Self {
                minimum: minimum * 0.5,
                width: maximum * 0.5 - minimum * 0.5,
                halve: true,
            }
        } else {
            Self { minimum, width, halve: false }
        }
    }

    fn position(&self, value: f64) -> f64 {
        if self.width == 0.0 {
            return 0.0;
        }
        let value = if self.halve { value * 0.5 } else { value };
        ((value - self.minimum) / self.width).clamp(0.0, 1.0)
    }

    fn bin(&self, value: f64, num_bins: usize) -> usize {
        ((self.position(value) * num_bins as f64) as usize).min(num_bins - 1)
    }
}

fn logical_values(values: &Array1<f64>) -> Cow<'_, [f64]> {
    match values.as_slice() {
        Some(slice) => Cow::Borrowed(slice),
        // Owned arrays may have negative or non-unit strides. Preserve logical
        // order so observations in the two vectors remain paired correctly.
        None => Cow::Owned(values.iter().copied().collect()),
    }
}

fn average_rank(data: &[f64]) -> Vec<f64> {
    average_rank_from_iter(data.iter().copied())
}

fn average_rank_from_iter(values: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut ranks: Vec<(usize, f64)> = values.enumerate().collect();
    ranks.par_sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut rank_values = vec![0.0; ranks.len()];
    let mut i = 0;
    while i < ranks.len() {
        let mut end = i + 1;
        while end < ranks.len() && ranks[i].1 == ranks[end].1 {
            end += 1;
        }
        let average_rank = (i as f64 + end as f64 + 1.0) / 2.0;
        for &(index, _) in &ranks[i..end] {
            rank_values[index] = average_rank;
        }
        i = end;
    }
    rank_values
}

/// Spearman correlation is Pearson correlation of average ranks, including ties.
/// Returns NaN for fewer than two observations, a constant vector, or any
/// non-finite observation. Inputs must have equal lengths.
pub fn spearman_rho(x: &[f64], y: &[f64]) -> f64 {
    spearman::correlation(x, y)
}

fn count_inversions(arr: &mut [f64]) -> u128 {
    fn merge_sort(arr: &mut [f64], temp: &mut [f64]) -> u128 {
        let n = arr.len();
        if n <= 1 {
            return 0;
        }
        let mid = n / 2;
        let mut inv_count = merge_sort(&mut arr[..mid], &mut temp[..mid]);
        inv_count += merge_sort(&mut arr[mid..], &mut temp[mid..]);
        inv_count += merge(arr, temp, mid);
        inv_count
    }

    fn merge(arr: &mut [f64], temp: &mut [f64], mid: usize) -> u128 {
        let mut i = 0;
        let mut j = mid;
        let mut k = 0;
        let mut inv_count = 0;

        while i < mid && j < arr.len() {
            if arr[i] <= arr[j] {
                temp[k] = arr[i];
                i += 1;
            } else {
                temp[k] = arr[j];
                inv_count += (mid - i) as u128;
                j += 1;
            }
            k += 1;
        }
        while i < mid {
            temp[k] = arr[i];
            i += 1;
            k += 1;
        }
        while j < arr.len() {
            temp[k] = arr[j];
            j += 1;
            k += 1;
        }
        arr.copy_from_slice(&temp[..arr.len()]);
        inv_count
    }

    let n = arr.len();
    let mut temp = vec![0.0; n];
    merge_sort(arr, &mut temp)
}

fn pair_count(n: usize) -> u128 {
    let n = n as u128;
    n * n.saturating_sub(1) / 2
}

fn count_tied_pairs<T>(values: &[T], equal: impl Fn(&T, &T) -> bool) -> u128 {
    let mut ties = 0;
    let mut start = 0;
    while start < values.len() {
        let mut end = start + 1;
        while end < values.len() && equal(&values[start], &values[end]) {
            end += 1;
        }
        ties += pair_count(end - start);
        start = end;
    }
    ties
}

/// Kendall's tau-b, correcting for ties in either or both coordinates.
/// Runs in O(n log n) time with O(n) auxiliary storage. Returns NaN for fewer
/// than two observations, a constant vector, or any non-finite observation.
pub fn kendall_tau(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    if x.len() < 2 || has_non_finite(x.iter().chain(y.iter())) {
        return f64::NAN;
    }
    let mut pairs: Vec<(f64, f64)> = x.iter().copied().zip(y.iter().copied()).collect();
    // Sorting by y within each x tie prevents those pairs from being counted as
    // discordant. Numeric comparison also keeps -0.0 and +0.0 in the same group.
    pairs.par_sort_unstable_by(|a, b| {
        a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    });
    let ties_x = count_tied_pairs(&pairs, |a, b| a.0 == b.0);
    let ties_xy = count_tied_pairs(&pairs, |a, b| a == b);
    let mut sorted_y: Vec<f64> = pairs.iter().map(|&(_, y)| y).collect();
    let discordant = count_inversions(&mut sorted_y);
    let ties_y = count_tied_pairs(&sorted_y, |a, b| a == b);

    let total_pairs = pair_count(x.len());
    let untied_x = total_pairs - ties_x;
    let untied_y = total_pairs - ties_y;
    let comparable = untied_x - (ties_y - ties_xy);
    kendall::tau_from_counts(comparable - discordant, discordant, untied_x, untied_y)
}

/// Returns NaN for empty inputs or any NaN or infinite observation.
pub fn jensen_shannon_dependency_measure(x: &Array1<f64>, y: &Array1<f64>) -> f64 {
    jensen_shannon_dependency_measure_with_rng(x, y, &mut rand::thread_rng())
}

/// Computes the dependency measure using the supplied RNG for its shuffled
/// independence baseline. Input validation and binning match the unseeded API.
pub fn jensen_shannon_dependency_measure_with_rng<R: rand::Rng + ?Sized>(
    x: &Array1<f64>,
    y: &Array1<f64>,
    rng: &mut R,
) -> f64 {
    assert_eq!(x.len(), y.len());
    match (
        histogram::PreparedHistogram::new(x.view()),
        histogram::PreparedHistogram::new(y.view()),
    ) {
        (Some(x), Some(y)) => x.jsd_with_rng(&y, rng),
        _ => f64::NAN,
    }
}

/// Full-data biased distance correlation in O(n log n) time and O(n) storage.
///
/// Every paired observation is used; this deterministic statistic has no
/// sampling cap. Independent scale/translation normalization protects finite
/// extremes, and high/low intermediate sums protect centered moments from
/// cancellation. The coefficient measures dependence, including inverse and
/// nonlinear relationships, rather than vector direction.
///
/// Returns zero if either vector is constant (including singleton inputs), and
/// NaN for empty inputs or any non-finite observation. Lengths must be equal.
/// All ndarray layouts are read in logical observation order.
pub fn distance_correlation(x: &Array1<f64>, y: &Array1<f64>) -> f64 {
    assert_eq!(x.len(), y.len());
    if x.is_empty() || has_non_finite(x.iter().chain(y.iter())) {
        return f64::NAN;
    }
    let x_range = FiniteRange::new(x);
    let y_range = FiniteRange::new(y);
    let x_values: Vec<_> = x.iter().map(|&value| x_range.position(value)).collect();
    let y_values: Vec<_> = y.iter().map(|&value| y_range.position(value)).collect();
    distance_fast::correlation(&x_values, &y_values)
}

const DISTANCE_SAMPLE_CAP: usize = 1000;

/// Returns NaN for empty inputs or any NaN or infinite observation, even outside
/// the randomly selected subset. Uses O(n + m log m) time and O(m) working
/// storage for m = min(n, 1000) paired observations. The sampled statistic is
/// the same biased distance correlation as the full-data API.
pub fn approximate_distance_correlation(x: &Array1<f64>, y: &Array1<f64>) -> f64 {
    approximate_distance_correlation_with_rng(x, y, &mut rand::thread_rng())
}

/// Computes distance correlation using the supplied RNG to choose paired
/// observations when the inputs exceed the 1000-observation sampling cap.
pub fn approximate_distance_correlation_with_rng<R: rand::Rng + ?Sized>(
    x: &Array1<f64>,
    y: &Array1<f64>,
    rng: &mut R,
) -> f64 {
    assert_eq!(x.len(), y.len());
    // A full reservoir retains the input order and consumes no random draws.
    if x.len() <= DISTANCE_SAMPLE_CAP {
        return distance_correlation(x, y);
    }
    if has_non_finite(x.iter()) {
        return f64::NAN;
    }
    sampled_distance_correlation_with_valid_query(x.view(), y.view(), rng)
}

/// Evaluate an above-cap sample without copying either complete input row.
/// The query must already be finite; reusable search scorers validate it once.
/// Every candidate observation is still checked before consuming random draws,
/// including observations that will not belong to the paired reservoir.
pub(crate) fn sampled_distance_correlation_with_valid_query<R: rand::Rng + ?Sized>(
    x: ArrayView1<'_, f64>,
    y: ArrayView1<'_, f64>,
    rng: &mut R,
) -> f64 {
    assert_eq!(x.len(), y.len());
    debug_assert!(x.len() > DISTANCE_SAMPLE_CAP);
    if has_non_finite(y.iter()) {
        return f64::NAN;
    }
    let subset_indices = (0..x.len()).choose_multiple(rng, DISTANCE_SAMPLE_CAP);
    let mut x_subset = x.select(Axis(0), &subset_indices);
    let mut y_subset = y.select(Axis(0), &subset_indices);
    // Distance correlation is invariant under independent translation and
    // positive rescaling. Bounded coordinates keep distances and their squares
    // finite without collapsing tiny, nonconstant vectors to zero variance.
    let x_range = FiniteRange::new(&x_subset);
    let y_range = FiniteRange::new(&y_subset);
    x_subset.mapv_inplace(|value| x_range.position(value));
    y_subset.mapv_inplace(|value| y_range.position(value));

    // Evaluate the selected observations with the full-data fast kernel. The
    // reservoir sample and RNG consumption stay unchanged; high/low moments
    // replace quadratic pair scans without changing the biased estimator.
    distance_fast::correlation(&logical_values(&x_subset), &logical_values(&y_subset))
}

/// Computes Hoeffding's D in O(n log n) time with O(n) storage.
/// Returns NaN for fewer than five observations or any NaN or infinite value.
pub fn exact_hoeffdings_d_func(x: &Array1<f64>, y: &Array1<f64>) -> f64 {
    assert_eq!(x.len(), y.len());
    if x.len() < 5 || has_non_finite(x.iter().chain(y.iter())) {
        return f64::NAN;
    }
    let r = Array1::from(average_rank(&logical_values(x)));
    let s = Array1::from(average_rank(&logical_values(y)));
    hoeffding::score_from_ranks(&r, &s)
}

/// Returns NaN for empty inputs, any NaN or infinite observation, or zero total
/// marginal entropy (both vectors constant). Inputs must have equal lengths.
pub fn normalized_mutual_information(x: &Array1<f64>, y: &Array1<f64>) -> f64 {
    histogram::nmi(x.view(), y.view())
}

/// Computes the requested measures, representing undefined results as JSON null.
/// Empty inputs or any non-finite observation make every requested measure null.
/// Use the seeded variant when repeated calls must use identical random samples.
pub fn compute_vector_similarity_stats(
    vector_1: &Array1<f64>,
    vector_2: &Array1<f64>,
    similarity_measure: Option<&str>,
) -> serde_json::Value {
    stats::vector_stats(vector_1, vector_2, similarity_measure, None)
}

/// Reproducible statistics with independent random streams for each measure.
/// For a fixed library version, results do not depend on Rayon thread count or
/// whether a measure is selected individually or as part of `all`.
pub fn compute_vector_similarity_stats_seeded(
    vector_1: &Array1<f64>,
    vector_2: &Array1<f64>,
    similarity_measure: Option<&str>,
    seed: u64,
) -> serde_json::Value {
    stats::vector_stats(vector_1, vector_2, similarity_measure, Some(seed))
}

fn compute_average_and_stdev_of_25th_to_75th_percentile_func(input_vector: &Array1<f64>) -> (f64, f64) {
    // Undefined replicates invalidate the summary; dropping or trimming them
    // would silently bias the estimate. Require at least two bootstrap replicates.
    if input_vector.len() < 2 || has_non_finite(input_vector.iter()) {
        return (f64::NAN, f64::NAN);
    }
    let mut sorted_vector = input_vector.to_vec();
    sorted_vector.par_sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    // Round the trim count down and remove the same count from each tail.
    // Computing 3 * len / 4 as an exclusive upper bound drops one extra high
    // score when len is not divisible by four, biasing the summary downward.
    let lower_idx = input_vector.len() / 4;
    let upper_idx = input_vector.len() - lower_idx;
    let trimmed_vector = &sorted_vector[lower_idx..upper_idx];
    let trimmed_array = Array1::from(trimmed_vector.to_vec());
    let trimmed_vector_avg = trimmed_array.mean().unwrap();
    let trimmed_vector_stdev = trimmed_array.std(0.);
    (trimmed_vector_avg, trimmed_vector_stdev)
}

/// Computes bootstrap summaries, using JSON null for undefined means and stdevs.
/// The complete inputs are validated before sampling; any non-finite observation
/// or undefined replicate invalidates the corresponding summary.
pub fn compute_bootstrapped_similarity_stats(
    x: &Array1<f64>,
    y: &Array1<f64>,
    sample_size: usize,
    number_of_bootstraps: usize,
    similarity_measure: Option<&str>,
) -> serde_json::Value {
    stats::bootstrap_stats(x, y, sample_size, number_of_bootstraps, similarity_measure, None)
}

/// Reproducible paired bootstrap, including every metric's internal randomness.
/// Each replicate has independent sampling and metric streams, so scheduling and
/// selecting additional measures do not change a requested measure's result.
pub fn compute_bootstrapped_similarity_stats_seeded(
    x: &Array1<f64>,
    y: &Array1<f64>,
    sample_size: usize,
    number_of_bootstraps: usize,
    similarity_measure: Option<&str>,
    seed: u64,
) -> serde_json::Value {
    stats::bootstrap_stats(
        x, y, sample_size, number_of_bootstraps, similarity_measure, Some(seed),
    )
}

fn parse_json_params(json_params: &str) -> PyResult<Value> {
    let params: Value = serde_json::from_str(json_params)
        .map_err(|error| PyValueError::new_err(format!("Invalid JSON parameters: {error}")))?;
    if !params.is_object() {
        return Err(PyValueError::new_err("JSON parameters must be an object"));
    }
    Ok(params)
}

fn parse_similarity_measure(params: &Value) -> PyResult<Option<&str>> {
    match params.get("similarity_measure") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(name)) if name == "all" => Ok(Some(name)),
        Some(Value::String(name)) => name.parse::<SimilarityMeasure>()
            .map(|_| Some(name.as_str()))
            .map_err(|error| PyValueError::new_err(error.to_string())),
        Some(_) => Err(PyValueError::new_err(
            "similarity_measure must be a supported measure name or 'all'",
        )),
    }
}

fn parse_seed(params: &Value) -> PyResult<Option<u64>> {
    match params.get("seed") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value.as_u64().map(Some).ok_or_else(|| {
            PyValueError::new_err("seed must be an unsigned 64-bit integer")
        }),
    }
}

fn parse_confidence_level(params: &Value) -> PyResult<Option<f64>> {
    match params.get("confidence_level") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value.as_f64()
            .filter(|level| level.is_finite() && *level > 0.0 && *level < 1.0)
            .map(Some)
            .ok_or_else(|| PyValueError::new_err(BootstrapIntervalError.to_string())),
    }
}

fn parse_vector(params: &Value, name: &str) -> PyResult<Array1<f64>> {
    let values = params[name].as_array().ok_or_else(|| {
        PyValueError::new_err(format!("{name} must be an array of finite numbers"))
    })?;
    values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            value
                .as_f64()
                .filter(|value| value.is_finite())
                .ok_or_else(|| {
                    PyValueError::new_err(format!("{name}[{index}] must be a finite number"))
                })
        })
        .collect()
}

fn parse_positive_size(params: &Value, name: &str) -> PyResult<usize> {
    params[name]
        .as_u64()
        .and_then(|value| usize::try_from(value).ok())
        .filter(|&value| value > 0)
        .ok_or_else(|| PyValueError::new_err(format!("{name} must be a positive integer")))
}

fn check_vector_lengths(x: &Array1<f64>, y: &Array1<f64>) -> PyResult<()> {
    if x.len() != y.len() {
        return Err(PyValueError::new_err("Input vectors must have equal lengths"));
    }
    Ok(())
}

fn parse_candidates(params: &Value, dimensions: usize) -> PyResult<Array2<f64>> {
    let rows = params["candidates"].as_array().ok_or_else(|| {
        PyValueError::new_err("candidates must be an array of finite-number arrays")
    })?;
    let capacity = rows.len().checked_mul(dimensions).ok_or_else(|| {
        PyValueError::new_err("candidate matrix exceeds addressable memory")
    })?;
    // Validate every row shape before reserving the dense matrix. A malformed
    // matrix with many short rows must not allocate rows * query dimensions.
    for (row_index, row) in rows.iter().enumerate() {
        let row = row.as_array().ok_or_else(|| {
            PyValueError::new_err(format!("candidates[{row_index}] must be an array"))
        })?;
        if row.len() != dimensions {
            return Err(PyValueError::new_err(format!(
                "candidates[{row_index}] has {} dimensions; query has {dimensions}",
                row.len(),
            )));
        }
    }
    let mut values = Vec::with_capacity(capacity);
    for (row_index, row) in rows.iter().enumerate() {
        let row = row.as_array().expect("candidate row shape was validated");
        for (column, value) in row.iter().enumerate() {
            values.push(value.as_f64().filter(|value| value.is_finite()).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "candidates[{row_index}][{column}] must be a finite number",
                ))
            })?);
        }
    }
    Array2::from_shape_vec((rows.len(), dimensions), values)
        .map_err(|error| PyValueError::new_err(format!("Invalid candidate matrix: {error}")))
}

fn parse_top_k(params: &Value) -> PyResult<Option<usize>> {
    match params.get("top_k") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value.as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .map(Some)
            .ok_or_else(|| PyValueError::new_err("top_k must be a non-negative integer")),
    }
}

fn parse_search_index(value: &Value, name: &str) -> PyResult<usize> {
    value
        .as_u64()
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| PyValueError::new_err(format!("{name} must be a non-negative integer")))
}

fn parse_candidate_selection(params: &Value, rows: usize) -> PyResult<Option<CandidateSelection>> {
    let Some(value) = params.get("candidate_indices").filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let values = value.as_array().ok_or_else(|| {
        PyValueError::new_err("candidate_indices must be an array of non-negative integers")
    })?;
    let indices = values
        .iter()
        .enumerate()
        .map(|(index, value)| parse_search_index(value, &format!("candidate_indices[{index}]")))
        .collect::<PyResult<Vec<_>>>()?;
    CandidateSelection::new(rows, indices)
        .map(Some)
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

fn parse_search_exclusion(params: &Value) -> PyResult<Option<usize>> {
    params
        .get("exclude_index")
        .filter(|value| !value.is_null())
        .map(|value| parse_search_index(value, "exclude_index"))
        .transpose()
}

fn parse_min_score(params: &Value) -> PyResult<Option<f64>> {
    params
        .get("min_score")
        .filter(|value| !value.is_null())
        .map(|value| {
            value
                .as_f64()
                .filter(|score| score.is_finite())
                .ok_or_else(|| PyValueError::new_err("min_score must be a finite real number"))
        })
        .transpose()
}

#[pyfunction]
fn py_compute_vector_similarity_stats(py: Python, json_params: &str) -> PyResult<String> {
    let params = parse_json_params(json_params)?;
    let vector_1 = parse_vector(&params, "vector_1")?;
    let vector_2 = parse_vector(&params, "vector_2")?;
    check_vector_lengths(&vector_1, &vector_2)?;
    let similarity_measure = parse_similarity_measure(&params)?;
    let seed = parse_seed(&params)?;

    Ok(py.allow_threads(|| {
        stats::vector_stats(&vector_1, &vector_2, similarity_measure, seed).to_string()
    }))
}

#[pyfunction]
fn py_compute_bootstrapped_similarity_stats(py: Python, json_params: &str) -> PyResult<String> {
    let params = parse_json_params(json_params)?;
    let x = parse_vector(&params, "x")?;
    let y = parse_vector(&params, "y")?;
    check_vector_lengths(&x, &y)?;
    let sample_size = parse_positive_size(&params, "sample_size")?;
    let number_of_bootstraps = parse_positive_size(&params, "number_of_bootstraps")?;
    let similarity_measure = parse_similarity_measure(&params)?;
    let seed = parse_seed(&params)?;
    let confidence_level = parse_confidence_level(&params)?;

    py.allow_threads(|| {
        match confidence_level {
            Some(level) => compute_bootstrapped_similarity_stats_with_intervals(
                &x, &y, sample_size, number_of_bootstraps, similarity_measure, seed, level,
            ).map(|result| result.to_string()),
            None => Ok(stats::bootstrap_stats(
                &x, &y, sample_size, number_of_bootstraps, similarity_measure, seed,
            ).to_string()),
        }
    }).map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Score a query against candidate rows in one Python/Rust call. An optional
/// top_k selects bounded-storage ranking instead of returning every score.
#[pyfunction]
fn py_compute_batch_similarity_stats(py: Python, json_params: &str) -> PyResult<String> {
    let params = parse_json_params(json_params)?;
    let query = parse_vector(&params, "query")?;
    let candidates = parse_candidates(&params, query.len())?;
    let measure = match params.get("similarity_measure") {
        None | Some(Value::Null) => SimilarityMeasure::CosineSimilarity,
        Some(Value::String(name)) => name.parse::<SimilarityMeasure>()
            .map_err(|error| PyValueError::new_err(error.to_string()))?,
        Some(_) => return Err(PyValueError::new_err(
            "similarity_measure must name one supported measure",
        )),
    };
    let seed = parse_seed(&params)?;
    let top_k = parse_top_k(&params)?;
    let selection = parse_candidate_selection(&params, candidates.nrows())?;
    let options = SearchOptions {
        selection: selection.as_ref(),
        exclude_index: parse_search_exclusion(&params)?,
        min_score: parse_min_score(&params)?,
    };
    if top_k.is_none()
        && (selection.is_some() || options.exclude_index.is_some() || options.min_score.is_some())
    {
        return Err(PyValueError::new_err(
            "candidate_indices, exclude_index, and min_score require top_k",
        ));
    }

    py.allow_threads(|| -> Result<String, SearchError> {
        let mut result = serde_json::json!({
            "input_vector_dimensions": query.len(),
            "number_of_candidates": candidates.nrows(),
            "similarity_measure": measure.as_str(),
        });
        if let Some(k) = top_k {
            let matches: Vec<_> = top_k_similarity_filtered(
                &query, &candidates, k, measure, seed, options,
            )?
                .into_iter()
                .map(|entry| serde_json::json!({ "index": entry.index, "score": entry.score }))
                .collect();
            result["top_k"] = serde_json::json!(k);
            result["matches"] = serde_json::json!(matches);
        } else {
            result["scores"] = serde_json::json!(batch_similarity(&query, &candidates, measure, seed));
        }
        Ok(result.to_string())
    })
    .map_err(|error| PyValueError::new_err(error.to_string()))
}

#[pymodule]
fn fast_vector_similarity(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(python_components::connected_components_file, m)?)?;
    m.add_function(wrap_pyfunction!(python_density::dbscan_file, m)?)?;
    m.add_function(wrap_pyfunction!(python_density::dbscan_file_many, m)?)?;
    m.add_class::<python_index::PyCandidateSelection>()?;
    m.add_class::<python_index::PyCosineIndex>()?;
    m.add_class::<python_cosine_lsh::PyCosineLshIndex>()?;
    m.add_class::<python_cosine_lsh_file::PyCosineLshFileIndex>()?;
    m.add_class::<python_cosine_lsh::PyCosineLshTopKRows>()?;
    m.add_class::<python_index::PySimilarityIndex>()?;
    m.add_class::<python_index_reader::PySimilarityIndexReader>()?;
    m.add_class::<python_index_writer::PySimilarityIndexWriter>()?;
    m.add_class::<python_streaming::PyStreamingTopK>()?;
    m.add_class::<python_streaming::PyStreamingTopKMany>()?;
    m.add_class::<python_pairwise::PyPairwiseChunks>()?;
    m.add_class::<python_pairwise_edges::PyPairwiseFileEdges>()?;
    m.add_function(wrap_pyfunction!(python_matrix_npy::write_score_matrix_npy, m)?)?;
    m.add_function(wrap_pyfunction!(python_matrix_npy::write_pairwise_matrix_npy, m)?)?;
    m.add_function(wrap_pyfunction!(python_matrix_npy::write_pairwise_condensed_npy, m)?)?;
    m.add_function(wrap_pyfunction!(python_silhouette::silhouette_samples_file, m)?)?;
    m.add_function(wrap_pyfunction!(python_silhouette::silhouette_score_file, m)?)?;
    m.add_function(wrap_pyfunction!(python_silhouette::silhouette_scores_file, m)?)?;
    m.add_class::<python_score_file::PyScoreFileTiles>()?;
    m.add_class::<python_score_top_k::PyScoreFileTopK>()?;
    m.add_class::<python_score_edges::PyScoreFileEdges>()?;
    m.add_class::<python_pairwise_file::PyPairwiseFileTiles>()?;
    m.add_function(wrap_pyfunction!(python_pairwise_file::pairwise_top_k_file, m)?)?;
    m.add_class::<python_pairwise_file::PyPairwiseFileTopK>()?;
    m.add_function(wrap_pyfunction!(python_pairwise::pairwise_top_k, m)?)?;
    m.add_function(wrap_pyfunction!(python_pairwise::pairwise_similarity, m)?)?;
    m.add_function(wrap_pyfunction!(python_pairwise::pairwise_distances, m)?)?;
    m.add_function(wrap_pyfunction!(python_pairwise::pairwise_similarity_condensed, m)?)?;
    m.add_function(wrap_pyfunction!(python_pairwise::pairwise_distances_condensed, m)?)?;
    m.add_function(wrap_pyfunction!(python_pairwise::pairwise_similarity_chunks, m)?)?;
    m.add_function(wrap_pyfunction!(python_pairwise::pairwise_distances_chunks, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_vector_similarity_stats, m)?)?;
    m.add_function(wrap_pyfunction!(python_stats::compute_vector_similarity_stats, m)?)?;
    m.add_function(wrap_pyfunction!(python_stats::compute_bootstrapped_similarity_stats, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_bootstrapped_similarity_stats, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_batch_similarity_stats, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{compute_average_and_stdev_of_25th_to_75th_percentile_func, FiniteRange};
    use ndarray::Array1;

    #[test]
    fn histogram_bins_preserve_scale_and_offset_invariance() {
        let offset = 1e300_f64.to_bits();
        let tiny = f64::MIN_POSITIVE;
        let fixtures = [
            Array1::from(vec![0.0, 1.0, 2.0, 3.0, 4.0]),
            Array1::from(vec![0.0, tiny, 2.0 * tiny, 3.0 * tiny, 4.0 * tiny]),
            Array1::from_iter((0..5).map(f64::from_bits)),
            Array1::from_iter((0..5).map(|i| f64::from_bits(offset + i))),
            Array1::from(vec![
                -f64::MAX, -f64::MAX / 2.0, 0.0, f64::MAX / 2.0, f64::MAX,
            ]),
        ];
        for values in fixtures {
            let range = FiniteRange::new(&values);
            let bins: Vec<_> = values.iter().map(|&value| range.bin(value, 20)).collect();
            assert_eq!(bins, [0, 5, 10, 15, 19], "values: {values:?}");
        }
    }

    #[test]
    fn json_input_preserves_finite_float_roundtrips() {
        let offset = 1e300_f64.to_bits();
        let mut values = vec![
            0.0, -0.0, f64::from_bits(1), f64::MIN_POSITIVE,
            f64::MAX, -f64::MAX, 3.9287532173373315e299,
        ];
        values.extend((0..8).map(|i| f64::from_bits(offset + i)));
        let encoded = serde_json::to_string(&values).unwrap();
        let decoded: serde_json::Value = serde_json::from_str(&encoded).unwrap();
        for (index, value) in values.iter().enumerate() {
            assert_eq!(decoded[index].as_f64().unwrap().to_bits(), value.to_bits());
        }
    }

    #[test]
    fn histogram_bins_handle_constant_values_and_signed_zero() {
        for values in [
            Array1::from(vec![-0.0, 0.0, -0.0, 0.0]),
            Array1::from_elem(4, f64::MAX),
            Array1::from_elem(4, f64::from_bits(1)),
        ] {
            let range = FiniteRange::new(&values);
            assert!(values.iter().all(|&value| range.bin(value, 20) == 0));
        }
    }

    #[test]
    fn bootstrap_summary_propagates_non_finite_replicates_before_trimming() {
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for index in 0..4 {
                let mut values = Array1::from(vec![0.25, 0.5, 0.75, 1.0]);
                values[index] = invalid;
                let (mean, stdev) =
                    compute_average_and_stdev_of_25th_to_75th_percentile_func(&values);
                assert!(mean.is_nan(), "non-finite replicate must invalidate the mean");
                assert!(
                    stdev.is_nan(),
                    "non-finite replicate must invalidate the stdev"
                );
            }
        }
    }

    fn bootstrap_summary_of(values: &[f64]) -> (f64, f64) {
        compute_average_and_stdev_of_25th_to_75th_percentile_func(&Array1::from(values.to_vec()))
    }

    fn assert_bootstrap_pair(actual: (f64, f64), expected: (f64, f64)) {
        assert!(
            actual.0.is_finite() && (actual.0 - expected.0).abs() <= 1e-12,
            "mean: expected {}, got {}",
            expected.0,
            actual.0
        );
        assert!(
            actual.1.is_finite() && (actual.1 - expected.1).abs() <= 1e-12,
            "population stdev: expected {}, got {}",
            expected.1,
            actual.1
        );
    }

    #[test]
    fn bootstrap_summary_trims_equal_numbers_from_both_tails() {
        // Expected retained samples are explicit, independent of index arithmetic.
        // Tuple entries are (input observations, expected mean, population variance).
        let cases: &[(&[f64], f64, f64)] = &[
            // B=2: retain [1, 3].
            (&[3.0, 1.0], 2.0, 1.0),
            // B=3: retain [1, 2, 3].
            (&[3.0, 1.0, 2.0], 2.0, 2.0 / 3.0),
            // B=5: retain [1, 2, 3].
            (&[40.0, 3.0, -20.0, 1.0, 2.0], 2.0, 2.0 / 3.0),
            // B=6: retain [0, 2, 4, 6].
            (&[70.0, 4.0, -50.0, 2.0, 6.0, 0.0], 3.0, 5.0),
            // B=7: retain [-2, -1, 0, 1, 2].
            (&[110.0, 1.0, -90.0, -1.0, 2.0, -2.0, 0.0], 0.0, 2.0),
            // B=4: retain [1, 3], preserving the existing divisible-by-four rule.
            (&[40.0, 3.0, -10.0, 1.0], 2.0, 1.0),
            // B=8: retain [0, 2, 4, 6].
            (&[90.0, 4.0, -100.0, 0.0, 70.0, 6.0, -80.0, 2.0], 3.0, 5.0),
            // B=12: retain [1, 2, 3, 4, 5, 6].
            (
                &[300.0, 3.0, -100.0, 5.0, 100.0, 1.0, -300.0, 6.0, 200.0, 2.0, -200.0, 4.0],
                3.5,
                35.0 / 12.0,
            ),
            // Ties at trim boundaries: retain [0, 1, 1, 1, 2].
            (&[2.0, 1.0, 0.0, 1.0, 2.0, 0.0, 1.0], 1.0, 2.0 / 5.0),
            // Constant observations retain their value and zero spread.
            (&[2.0; 7], 2.0, 0.0),
        ];
        for &(values, mean, variance) in cases {
            assert_bootstrap_pair(bootstrap_summary_of(values), (mean, variance.sqrt()));
        }
    }

    #[test]
    fn bootstrap_summary_sign_reversal_preserves_spread_and_reverses_mean() {
        for values in [
            vec![-1.0, 1.0],
            vec![-1.0, 0.0, 1.0],
            vec![101.0, -9.0, 1.0, 4.0, 8.0, -12.0, 17.0],
        ] {
            let (mean, stdev) = bootstrap_summary_of(&values);
            let reflected: Vec<f64> = values.iter().map(|&value| -value).collect();
            assert_bootstrap_pair(bootstrap_summary_of(&reflected), (-mean, stdev));
        }
    }

    #[test]
    fn bootstrap_summary_is_independent_of_observation_order() {
        let values = [101.0, -9.0, 1.0, 4.0, 8.0, -12.0, 17.0];
        // Retain [-9, 1, 4, 8, 17]: mean = 21/5, variance = 1814/25.
        let expected = (21.0 / 5.0, (1814.0_f64 / 25.0).sqrt());
        for shift in 0..values.len() {
            let mut permuted = values;
            permuted.rotate_left(shift);
            assert_bootstrap_pair(bootstrap_summary_of(&permuted), expected);
            permuted.reverse();
            assert_bootstrap_pair(bootstrap_summary_of(&permuted), expected);
        }
    }

    #[test]
    fn bootstrap_summary_respects_affine_changes_including_negative_scale() {
        let values = [101.0, -9.0, 1.0, 4.0, 8.0, -12.0, 17.0];
        // Explicit baseline moments of retained [-9, 1, 4, 8, 17].
        let expected_mean = 21.0 / 5.0;
        let expected_stdev = (1814.0_f64 / 25.0).sqrt();
        for (scale, offset) in [(3.0_f64, 11.0), (-2.0, 8.0), (1.0, -32.0)] {
            let transformed: Vec<f64> = values.iter().map(|&value| scale * value + offset).collect();
            assert_bootstrap_pair(
                bootstrap_summary_of(&transformed),
                (scale * expected_mean + offset, scale.abs() * expected_stdev),
            );
        }
    }

    #[test]
    fn bootstrap_summary_rejects_non_finite_values_even_in_trimmed_tails() {
        let original = [-100.0, -2.0, -1.0, 0.0, 1.0, 2.0, 100.0];
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for index in 0..original.len() {
                let mut values = original;
                values[index] = invalid;
                let (mean, stdev) = bootstrap_summary_of(&values);
                assert!(mean.is_nan(), "invalid replicate at {index} must invalidate the mean");
                assert!(stdev.is_nan(), "invalid replicate at {index} must invalidate the spread");
            }
        }
    }

    #[test]
    fn bootstrap_summary_requires_at_least_two_observations() {
        for values in [vec![], vec![7.0]] {
            let (mean, stdev) = bootstrap_summary_of(&values);
            assert!(mean.is_nan());
            assert!(stdev.is_nan());
        }
    }
}
