//! Shared metric dispatch and reproducible, numerical bootstrap evaluation.

use crate::{
    approximate_distance_correlation_with_rng, average_rank_from_iter,
    compute_average_and_stdev_of_25th_to_75th_percentile_func, cosine_similarity,
    distance_correlation, exact_hoeffdings_d_func, has_non_finite, histogram, hoeffding,
    jensen_shannon_dependency_measure_with_rng, kendall_tau, logical_values,
    normalized_mutual_information, spearman, spearman_rho,
};
use ndarray::Array1;
use rand::{
    distributions::{Distribution, Uniform},
    rngs::StdRng,
    SeedableRng,
};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::{error::Error, fmt, str::FromStr};

/// A supported similarity statistic, shared by scalar and bootstrap dispatch.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SimilarityMeasure {
    SpearmanRho,
    KendallTau,
    ApproximateDistanceCorrelation,
    JensenShannonDependencyMeasure,
    HoeffdingD,
    NormalizedMutualInformation,
    CosineSimilarity,
    DistanceCorrelation,
    PearsonCorrelation,
}

impl SimilarityMeasure {
    /// Every supported statistic, in a stable presentation order.
    pub const ALL: [Self; 9] = [
        Self::SpearmanRho,
        Self::KendallTau,
        Self::ApproximateDistanceCorrelation,
        Self::JensenShannonDependencyMeasure,
        Self::HoeffdingD,
        Self::NormalizedMutualInformation,
        Self::CosineSimilarity,
        Self::DistanceCorrelation,
        Self::PearsonCorrelation,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SpearmanRho => "spearman_rho",
            Self::KendallTau => "kendall_tau",
            Self::ApproximateDistanceCorrelation => "approximate_distance_correlation",
            Self::JensenShannonDependencyMeasure => "jensen_shannon_dependency_measure",
            Self::HoeffdingD => "hoeffding_d",
            Self::NormalizedMutualInformation => "normalized_mutual_information",
            Self::CosineSimilarity => "cosine_similarity",
            Self::DistanceCorrelation => "distance_correlation",
            Self::PearsonCorrelation => "pearson_correlation",
        }
    }
}

impl fmt::Display for SimilarityMeasure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// An unrecognized metric name. `all` selects a collection, not one metric.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParseSimilarityMeasureError {
    name: String,
}

impl fmt::Display for ParseSimilarityMeasureError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "Unknown similarity measure {:?}; expected ",
            self.name
        )?;
        for (index, measure) in SimilarityMeasure::ALL.iter().enumerate() {
            if index > 0 {
                formatter.write_str(", ")?;
            }
            formatter.write_str(measure.as_str())?;
        }
        Ok(())
    }
}

impl Error for ParseSimilarityMeasureError {}

impl FromStr for SimilarityMeasure {
    type Err = ParseSimilarityMeasureError;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|measure| measure.as_str() == name)
            .ok_or_else(|| ParseSimilarityMeasureError {
                name: name.to_owned(),
            })
    }
}

// Named streams, rather than enum ordinals or RNG consumption order, keep a
// metric's draws unchanged when another metric is selected or added later.
const DISTANCE_STREAM: u64 = 0x6469_7374_616e_6365;
const JSD_STREAM: u64 = 0x6a73_645f_7368_7566;
const BOOTSTRAP_STREAM: u64 = 0x626f_6f74_7374_7261;
const SAMPLE_STREAM: u64 = 0x7361_6d70_6c65_5f69;

/// Derives a deterministic stream seed without depending on Rayon task order.
/// This is a statistical stream separator, not a cryptographic construction.
pub(crate) fn derive_seed(seed: u64, stream: u64, index: u64) -> u64 {
    fn mix(mut value: u64) -> u64 {
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }
    mix(mix(seed ^ stream) ^ index.wrapping_add(0x9e37_79b9_7f4a_7c15))
}

// Keep scalar and prepared searches on exactly the same named random streams.
// The caller first derives a batch row seed when scoring a corpus candidate.
pub(crate) fn distance_rng(seed: Option<u64>) -> StdRng {
    let seed = seed.unwrap_or_else(rand::random);
    StdRng::seed_from_u64(derive_seed(seed, DISTANCE_STREAM, 0))
}

pub(crate) fn jsd_rng(seed: Option<u64>) -> StdRng {
    let seed = seed.unwrap_or_else(rand::random);
    StdRng::seed_from_u64(derive_seed(seed, JSD_STREAM, 0))
}

/// Evaluates one typed measure, with optional reproducible randomness.
///
/// The same seed gives the same sampling/permutation stream in this library
/// version, independently of thread count and other selected measures. RNG
/// algorithms may change across dependency or library versions. Undefined
/// statistics return NaN; the inputs must have equal lengths.
pub fn score_similarity(
    x: &Array1<f64>,
    y: &Array1<f64>,
    measure: SimilarityMeasure,
    seed: Option<u64>,
) -> f64 {
    match measure {
        SimilarityMeasure::SpearmanRho => spearman_rho(&logical_values(x), &logical_values(y)),
        SimilarityMeasure::KendallTau => kendall_tau(&logical_values(x), &logical_values(y)),
        SimilarityMeasure::ApproximateDistanceCorrelation => {
            approximate_distance_correlation_with_rng(x, y, &mut distance_rng(seed))
        }
        SimilarityMeasure::JensenShannonDependencyMeasure => {
            jensen_shannon_dependency_measure_with_rng(x, y, &mut jsd_rng(seed))
        }
        SimilarityMeasure::HoeffdingD => exact_hoeffdings_d_func(x, y),
        SimilarityMeasure::NormalizedMutualInformation => normalized_mutual_information(x, y),
        SimilarityMeasure::CosineSimilarity => {
            cosine_similarity(&logical_values(x), &logical_values(y))
        }
        SimilarityMeasure::DistanceCorrelation => distance_correlation(x, y),
        SimilarityMeasure::PearsonCorrelation => {
            crate::pearson_correlation(&logical_values(x), &logical_values(y))
        }
    }
}

fn selected_measures(selection: Option<&str>) -> Vec<SimilarityMeasure> {
    match selection {
        None | Some("all") => SimilarityMeasure::ALL.to_vec(),
        // Keep the old Rust string API's metadata-only response for unknown
        // names. Typed callers and the Python boundary can reject them instead.
        Some(name) => name.parse().into_iter().collect(),
    }
}

/// Compatible measures share preparation within one task. Keeping
/// each group together avoids retaining caches across unrelated metrics and
/// avoids locks between parallel metric tasks. Single-measure requests continue
/// to use the scalar kernels without allocating unused prepared data.
#[derive(Clone, Copy)]
enum ScoreTask {
    Single {
        slot: usize,
        measure: SimilarityMeasure,
    },
    Ranked { spearman: usize, hoeffding: usize, kendall: usize },
    Histogram { nmi: usize, jsd: usize },
    FullDistance { exact: usize, sampled: usize },
}

enum TaskScores {
    One((usize, f64)),
    Two([(usize, f64); 2]),
    Three([(usize, f64); 3]),
}

impl TaskScores {
    fn write(self, scores: &mut [f64]) {
        let entries: &[(usize, f64)] = match &self {
            Self::One(entry) => std::slice::from_ref(entry),
            Self::Two(entries) => entries,
            Self::Three(entries) => entries,
        };
        for &(slot, score) in entries {
            scores[slot] = score;
        }
    }
}

impl ScoreTask {
    /// The caller validates equal-length, nonempty, finite observations once
    /// before planning or resampling. Ranking and binning preserve logical
    /// array order; random metrics still use their existing named streams.
    fn evaluate(&self, x: &Array1<f64>, y: &Array1<f64>, seed: u64) -> TaskScores {
        match *self {
            Self::Single { slot, measure } => {
                TaskScores::One((slot, score_similarity(x, y, measure, Some(seed))))
            }
            Self::Ranked { spearman, hoeffding, kendall } => {
                let r = Array1::from(average_rank_from_iter(x.iter().copied()));
                let s = Array1::from(average_rank_from_iter(y.iter().copied()));
                let rho = spearman::correlation_from_average_ranks(
                    r.as_slice().unwrap(), s.as_slice().unwrap(),
                );
                let (d, tau) = hoeffding::hoeffding_and_kendall(&r, &s);
                TaskScores::Three([(spearman, rho), (hoeffding, d), (kendall, tau)])
            }
            Self::FullDistance { exact, sampled } => {
                let score = distance_correlation(x, y);
                TaskScores::Two([(exact, score), (sampled, score)])
            }
            Self::Histogram { nmi, jsd } => {
                let (nmi_score, jsd_score) = match (
                    histogram::PreparedHistogram::new(x.view()),
                    histogram::PreparedHistogram::new(y.view()),
                ) {
                    (Some(x), Some(y)) => {
                        (x.nmi(&y), x.jsd_with_rng(&y, &mut jsd_rng(Some(seed))))
                    }
                    _ => (f64::NAN, f64::NAN),
                };
                TaskScores::Two([(nmi, nmi_score), (jsd, jsd_score)])
            }
        }
    }
}

fn score_tasks(measures: &[SimilarityMeasure], observations: usize) -> Vec<ScoreTask> {
    use SimilarityMeasure::*;
    let position = |measure| measures.iter().position(|&selected| selected == measure);
    let ranks = position(SpearmanRho)
        .zip(position(HoeffdingD))
        .zip(position(KendallTau));
    let histograms =
        position(NormalizedMutualInformation).zip(position(JensenShannonDependencyMeasure));
    let distances = position(DistanceCorrelation)
        .zip(position(ApproximateDistanceCorrelation))
        .filter(|_| observations <= crate::DISTANCE_SAMPLE_CAP);
    measures
        .iter()
        .enumerate()
        .filter_map(|(slot, &measure)| match (measure, ranks, histograms, distances) {
            (SpearmanRho, Some(((spearman, hoeffding), kendall)), _, _) => {
                Some(ScoreTask::Ranked { spearman, hoeffding, kendall })
            }
            (HoeffdingD | KendallTau, Some(_), _, _) => None,
            (JensenShannonDependencyMeasure, _, Some((nmi, jsd)), _) => {
                Some(ScoreTask::Histogram { nmi, jsd })
            }
            (NormalizedMutualInformation, _, Some(_), _) => None,
            (DistanceCorrelation, _, _, Some((exact, sampled))) => {
                Some(ScoreTask::FullDistance { exact, sampled })
            }
            (ApproximateDistanceCorrelation, _, _, Some(_)) => None,
            _ => Some(ScoreTask::Single { slot, measure }),
        })
        .collect()
}

pub(crate) fn vector_stats(
    x: &Array1<f64>,
    y: &Array1<f64>,
    selection: Option<&str>,
    seed: Option<u64>,
) -> Value {
    assert_eq!(x.len(), y.len());
    let invalid = x.is_empty() || has_non_finite(x.iter().chain(y.iter()));
    let seed = seed.unwrap_or_else(rand::random);
    let measures = selected_measures(selection);
    let mut scores = vec![f64::NAN; measures.len()];
    if !invalid {
        let completed: Vec<_> = score_tasks(&measures, x.len())
            .par_iter()
            .map(|task| task.evaluate(x, y, seed))
            .collect();
        for task in completed {
            task.write(&mut scores);
        }
    }
    let mut result = json!({ "input_vector_dimensions": x.len() });
    for (measure, score) in measures.iter().zip(scores) {
        result[measure.as_str()] = json!(score);
    }
    result
}

pub(crate) fn bootstrap_stats(
    x: &Array1<f64>,
    y: &Array1<f64>,
    sample_size: usize,
    number_of_bootstraps: usize,
    selection: Option<&str>,
    seed: Option<u64>,
) -> Value {
    bootstrap_stats_impl(
        x, y, sample_size, number_of_bootstraps, selection, seed, None,
    )
}

/// The requested bootstrap confidence level is not a finite number strictly
/// between zero and one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BootstrapIntervalError;

impl fmt::Display for BootstrapIntervalError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("confidence_level must be a finite number strictly between 0 and 1")
    }
}

impl Error for BootstrapIntervalError {}

/// Computes the existing trimmed bootstrap summaries together with percentile
/// intervals from the complete, untrimmed paired-bootstrap distribution.
///
/// The result adds `confidence_level` and `bootstrap_intervals` to the usual
/// result. Each selected measure's interval contains `lower`, `upper`,
/// `finite_replicates`, and `undefined_replicates`. Bounds use linear
/// interpolation at probabilities `(1 - confidence_level) / 2` and
/// `1 - (1 - confidence_level) / 2`, with positions `p * (B - 1)` in the sorted
/// sample. A finite confidence level strictly between zero and one is required.
///
/// Any undefined replicate makes both bounds null; undefined scores are never
/// discarded before calculating an interval. Fewer than two replicates also
/// produce null bounds and summaries. A single requested replicate is evaluated
/// so its finite/undefined count is meaningful. Empty or non-finite source
/// vectors and a zero sample size cause all requested replicates to be treated
/// as undefined without evaluating them. Zero replicates produce zero counts.
/// Input vector lengths must match, as for the existing bootstrap APIs.
///
/// The seed, paired samples, metric streams, trimmed mean, and population
/// standard deviation match the existing seeded API. Intervals use the same
/// score matrix; they do not repeat resampling or metric evaluation. These are
/// ordinary percentile intervals for the sampled statistic, not intervals for
/// the trimmed mean, bias-corrected intervals, or a guarantee of coverage.
/// Use `sample_size == x.len()` for an ordinary n-out-of-n bootstrap; a different
/// size describes the statistic at that resample size and requires separate
/// inferential calibration.
/// Small or degenerate samples, small replicate counts, and metric-internal
/// random approximations can affect their interpretation and coverage.
pub fn compute_bootstrapped_similarity_stats_with_intervals(
    x: &Array1<f64>,
    y: &Array1<f64>,
    sample_size: usize,
    number_of_bootstraps: usize,
    similarity_measure: Option<&str>,
    seed: Option<u64>,
    confidence_level: f64,
) -> Result<Value, BootstrapIntervalError> {
    if !confidence_level.is_finite() || confidence_level <= 0.0 || confidence_level >= 1.0 {
        return Err(BootstrapIntervalError);
    }
    Ok(bootstrap_stats_impl(
        x,
        y,
        sample_size,
        number_of_bootstraps,
        similarity_measure,
        seed,
        Some(confidence_level),
    ))
}

// Values must be finite and sorted, with at least two observations. Interpolate
// between adjacent order statistics; never trim the sample used for an interval.
fn interpolated_quantile(sorted: &[f64], probability: f64) -> f64 {
    let position = probability * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let fraction = position - lower as f64;
    if fraction == 0.0 || lower + 1 == sorted.len() {
        return sorted[lower];
    }
    let left = sorted[lower];
    let right = sorted[lower + 1];
    if left.signum() == right.signum() {
        left + (right - left) * fraction
    } else {
        // Avoid overflowing the difference for finite values of opposite sign.
        left * (1.0 - fraction) + right * fraction
    }
}

fn percentile_interval(values: &Array1<f64>, confidence_level: f64) -> Value {
    let finite = values.iter().filter(|value| value.is_finite()).count();
    let undefined = values.len() - finite;
    let (lower, upper) = if undefined == 0 && values.len() >= 2 {
        let mut sorted = values.to_vec();
        sorted.par_sort_by(|left, right| left.partial_cmp(right).unwrap());
        let tail = (1.0 - confidence_level) / 2.0;
        (
            json!(interpolated_quantile(&sorted, tail)),
            json!(interpolated_quantile(&sorted, 1.0 - tail)),
        )
    } else {
        (Value::Null, Value::Null)
    };
    json!({
        "lower": lower,
        "upper": upper,
        "finite_replicates": finite,
        "undefined_replicates": undefined,
    })
}

fn bootstrap_stats_impl(
    x: &Array1<f64>,
    y: &Array1<f64>,
    sample_size: usize,
    number_of_bootstraps: usize,
    selection: Option<&str>,
    seed: Option<u64>,
    confidence_level: Option<f64>,
) -> Value {
    assert_eq!(x.len(), y.len());
    let measures = selected_measures(selection);
    let mut result = json!({
        "number_of_bootstraps": number_of_bootstraps,
        "sample_size": sample_size,
    });
    if let Some(confidence_level) = confidence_level {
        result["confidence_level"] = json!(confidence_level);
        result["bootstrap_intervals"] = json!({});
    }
    if measures.is_empty() {
        return result;
    }
    // Validate every source observation before sampling. The legacy API skips
    // evaluation with fewer than two replicates; the interval API evaluates a
    // single replicate to report its finite/undefined count truthfully.
    if x.is_empty()
        || sample_size == 0
        || number_of_bootstraps == 0
        || (number_of_bootstraps < 2 && confidence_level.is_none())
        || has_non_finite(x.iter().chain(y.iter()))
    {
        for measure in measures {
            result[measure.as_str()] = Value::Null;
            result[format!("stdev_{measure}")] = Value::Null;
            if confidence_level.is_some() {
                result["bootstrap_intervals"][measure.as_str()] = json!({
                    "lower": null,
                    "upper": null,
                    "finite_replicates": 0,
                    "undefined_replicates": number_of_bootstraps,
                });
            }
        }
        return result;
    }

    let seed = seed.unwrap_or_else(rand::random);
    let tasks = score_tasks(&measures, sample_size);
    // A compact numerical matrix replaces a JSON object (and its string keys)
    // for every replicate. Bound the number of outer tasks: metrics can invoke
    // nested Rayon sorting, so one task per replicate could keep many sampled
    // arrays alive while a worker helps execute other replicates.
    let slots = number_of_bootstraps
        .checked_mul(measures.len())
        .expect("bootstrap result size exceeds addressable memory");
    let mut scores = vec![f64::NAN; slots];
    let source_indices = Uniform::new(0, x.len());
    let workers = rayon::current_num_threads().min(number_of_bootstraps);
    let chunk_replicates =
        number_of_bootstraps / workers + usize::from(number_of_bootstraps % workers != 0);
    // This product cannot exceed slots, whose multiplication was checked above.
    let chunk_slots = chunk_replicates * measures.len();
    scores
        .par_chunks_mut(chunk_slots)
        .enumerate()
        .for_each(|(chunk, rows)| {
            // Each active chunk owns one reusable sample pair, independent of
            // the total bootstrap count or nested metric parallelism.
            let mut sampled_x = Array1::zeros(sample_size);
            let mut sampled_y = Array1::zeros(sample_size);
            for (offset, row) in rows.chunks_mut(measures.len()).enumerate() {
                let index = chunk * chunk_replicates + offset;
                let replicate_seed = derive_seed(seed, BOOTSTRAP_STREAM, index as u64);
                let mut rng = StdRng::seed_from_u64(derive_seed(replicate_seed, SAMPLE_STREAM, 0));
                for (sampled_x, sampled_y) in sampled_x.iter_mut().zip(sampled_y.iter_mut()) {
                    // One index for both coordinates preserves observation pairs.
                    let source = source_indices.sample(&mut rng);
                    *sampled_x = x[source];
                    *sampled_y = y[source];
                }
                for task in &tasks {
                    task.evaluate(&sampled_x, &sampled_y, replicate_seed)
                        .write(row);
                }
            }
        });

    for (column, measure) in measures.iter().enumerate() {
        let values = Array1::from_iter(scores.chunks_exact(measures.len()).map(|row| row[column]));
        let (mean, stdev) = compute_average_and_stdev_of_25th_to_75th_percentile_func(&values);
        result[measure.as_str()] = json!(mean);
        result[format!("stdev_{measure}")] = json!(stdev);
        if let Some(confidence_level) = confidence_level {
            result["bootstrap_intervals"][measure.as_str()] =
                percentile_interval(&values, confidence_level);
        }
    }
    result
}

#[cfg(test)]
mod interval_tests {
    use super::{interpolated_quantile, percentile_interval};
    use ndarray::Array1;
    use serde_json::json;

    #[test]
    fn percentile_bounds_interpolate_the_full_untrimmed_distribution() {
        // For B=8, the 25th and 75th percentile positions are 1.75 and 5.25;
        // the 5th and 95th positions are 0.35 and 6.65. These expectations are
        // calculated from fixed order statistics, independently of resampling.
        let values = Array1::from(vec![-100.0, -4.0, -1.0, 0.0, 2.0, 3.0, 5.0, 100.0]);
        for (confidence, lower, upper) in [(0.5, -1.75, 3.5), (0.9, -66.4, 66.75)] {
            let interval = percentile_interval(&values, confidence);
            assert!((interval["lower"].as_f64().unwrap() - lower).abs() < 1e-12);
            assert!((interval["upper"].as_f64().unwrap() - upper).abs() < 1e-12);
            assert_eq!(interval["finite_replicates"], 8);
            assert_eq!(interval["undefined_replicates"], 0);
            let reversed = Array1::from_iter(values.iter().rev().copied());
            assert_eq!(percentile_interval(&reversed, confidence), interval);
        }
        // Two replicates require interpolation, not selection of endpoint ranks.
        assert_eq!(
            percentile_interval(&Array1::from(vec![10.0, -10.0]), 0.5),
            json!({"lower": -5.0, "upper": 5.0, "finite_replicates": 2,
                   "undefined_replicates": 0}),
        );
    }

    #[test]
    fn an_undefined_tail_is_counted_and_invalidates_both_bounds() {
        for undefined in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let values = Array1::from(vec![undefined, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]);
            assert_eq!(
                percentile_interval(&values, 0.5),
                json!({"lower": null, "upper": null, "finite_replicates": 7,
                       "undefined_replicates": 1}),
            );
        }
    }

    #[test]
    fn endpoint_rounding_and_extreme_finite_values_keep_bounds_defined() {
        let sorted = [-f64::MAX, f64::MAX];
        assert_eq!(interpolated_quantile(&sorted, 0.0), -f64::MAX);
        assert_eq!(interpolated_quantile(&sorted, 1.0), f64::MAX);
        assert_eq!(interpolated_quantile(&sorted, 0.5), 0.0);

        // The smallest positive confidence rounds both probabilities to 0.5;
        // the largest confidence below 1 can round the upper probability to 1.
        // The median and last order statistic must remain valid in both cases.
        let values = Array1::from(vec![-1.0, 0.0, 1.0]);
        let narrow = percentile_interval(&values, f64::from_bits(1));
        assert_eq!(narrow["lower"], 0.0);
        assert_eq!(narrow["upper"], 0.0);
        let wide = percentile_interval(&values, f64::from_bits(1.0_f64.to_bits() - 1));
        assert!(wide["lower"].as_f64().unwrap() >= -1.0);
        assert!(wide["lower"].as_f64().unwrap() < 0.0);
        assert_eq!(wide["upper"], 1.0);
        assert_eq!(wide["finite_replicates"], 3);
        assert_eq!(wide["undefined_replicates"], 0);
    }
}

#[cfg(test)]
mod score_plan_tests {
    use super::{score_tasks, ScoreTask, SimilarityMeasure::*};

    #[test]
    fn distance_tasks_share_only_when_every_observation_is_used() {
        let measures = [ApproximateDistanceCorrelation, DistanceCorrelation];
        for n in [1, 999, 1000] {
            assert!(matches!(
                score_tasks(&measures, n).as_slice(),
                [ScoreTask::FullDistance { sampled: 0, exact: 1 }]
            ));
        }
        assert!(matches!(
            score_tasks(&measures, 1001).as_slice(),
            [ScoreTask::Single { measure: ApproximateDistanceCorrelation, .. },
             ScoreTask::Single { measure: DistanceCorrelation, .. }]
        ));
    }
}
