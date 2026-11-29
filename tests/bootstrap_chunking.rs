//! Compare chunked execution with an independent serial reconstruction of the
//! pre-chunking sampling contract. The oracle does not call any bootstrap API.

use fast_vector_similarity::{
    compute_bootstrapped_similarity_stats_seeded,
    compute_bootstrapped_similarity_stats_with_intervals, score_similarity, SimilarityMeasure,
};
use ndarray::{s, Array1};
use rand::{
    distributions::{Distribution, Uniform},
    rngs::StdRng,
    SeedableRng,
};
use rayon::ThreadPoolBuilder;
use serde_json::Value;

// Fixed stream identifiers and mixing constants deliberately pin existing
// seeded results. The oracle does not import the implementation's seed helper.
fn stream_seed(seed: u64, stream: u64, index: u64) -> u64 {
    fn mix(mut value: u64) -> u64 {
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }
    mix(mix(seed ^ stream) ^ index.wrapping_add(0x9e37_79b9_7f4a_7c15))
}

fn serial_scores(
    x: &Array1<f64>,
    y: &Array1<f64>,
    sample_size: usize,
    replicates: usize,
    measures: &[SimilarityMeasure],
    seed: u64,
) -> Vec<Vec<f64>> {
    let mut columns = vec![Vec::with_capacity(replicates); measures.len()];
    let source_indices = Uniform::new(0, x.len());
    for replicate in 0..replicates {
        let replicate_seed = stream_seed(seed, 0x626f_6f74_7374_7261, replicate as u64);
        let sample_seed = stream_seed(replicate_seed, 0x7361_6d70_6c65_5f69, 0);
        let mut rng = StdRng::seed_from_u64(sample_seed);
        let sources: Vec<usize> = (0..sample_size)
            .map(|_| source_indices.sample(&mut rng))
            .collect();
        let left = Array1::from_iter(sources.iter().map(|&index| x[index]));
        let right = Array1::from_iter(sources.iter().map(|&index| y[index]));
        for (column, &measure) in columns.iter_mut().zip(measures) {
            column.push(score_similarity(&left, &right, measure, Some(replicate_seed)));
        }
    }
    columns
}

fn assert_close(actual: &Value, expected: f64) {
    let actual = actual.as_f64().expect("expected a finite numerical field");
    let tolerance = 2e-12 * expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual:?} differs from serial expectation {expected:?}"
    );
}

fn quantile(sorted: &[f64], probability: f64) -> f64 {
    let position = probability * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    let weight = position - lower as f64;
    sorted[lower] * (1.0 - weight) + sorted[upper] * weight
}

fn assert_serial_summary(
    result: &Value,
    measure: SimilarityMeasure,
    values: &[f64],
    confidence: f64,
) {
    let name = measure.as_str();
    let stdev_name = format!("stdev_{measure}");
    let interval = &result["bootstrap_intervals"][name];
    let finite = values.iter().filter(|value| value.is_finite()).count();
    assert_eq!(interval["finite_replicates"].as_u64(), Some(finite as u64));
    assert_eq!(
        interval["undefined_replicates"].as_u64(),
        Some((values.len() - finite) as u64),
    );
    if finite != values.len() || values.len() < 2 {
        assert!(result[name].is_null());
        assert!(result[&stdev_name].is_null());
        assert!(interval["lower"].is_null());
        assert!(interval["upper"].is_null());
        return;
    }

    // Sort and aggregate directly, rather than invoking the production
    // percentile or trimmed-summary helpers.
    let mut sorted = values.to_vec();
    sorted.sort_by(|left, right| left.partial_cmp(right).unwrap());
    let trim = sorted.len() / 4;
    let central = &sorted[trim..sorted.len() - trim];
    let mean = central.iter().sum::<f64>() / central.len() as f64;
    let variance = central.iter().map(|value| (value - mean).powi(2)).sum::<f64>()
        / central.len() as f64;
    assert_close(&result[name], mean);
    assert_close(&result[&stdev_name], variance.sqrt());
    let tail = (1.0 - confidence) / 2.0;
    assert_close(&interval["lower"], quantile(&sorted, tail));
    assert_close(&interval["upper"], quantile(&sorted, 1.0 - tail));
}

fn fixture() -> (Array1<f64>, Array1<f64>) {
    let x = Array1::from_iter((0..47).map(|i| (i + 1) as f64));
    let y = Array1::from_iter((0..47).map(|i| (i / 3 + (i * i + 11 * i) % 31 + 1) as f64));
    (x, y)
}

#[test]
fn all_measures_match_serial_streams_across_worker_and_chunk_boundaries() {
    let (x, y) = fixture();
    let confidence = 0.9;
    let pools: Vec<_> = [1, 2, 4]
        .into_iter()
        .map(|threads| ThreadPoolBuilder::new().num_threads(threads).build().unwrap())
        .collect();
    for seed in [0, u64::MAX] {
        for count in [1, 2, 3, 4, 5, 7, 8, 17] {
            let expected = serial_scores(&x, &y, 31, count, &SimilarityMeasure::ALL, seed);
            let mut first: Option<Value> = None;
            for pool in &pools {
                let actual = pool.install(|| {
                    compute_bootstrapped_similarity_stats_with_intervals(
                        &x, &y, 31, count, None, Some(seed), confidence,
                    )
                    .unwrap()
                });
                assert_eq!(actual["number_of_bootstraps"].as_u64(), Some(count as u64));
                for (&measure, values) in SimilarityMeasure::ALL.iter().zip(&expected) {
                    assert_serial_summary(&actual, measure, values, confidence);
                }
                if let Some(first) = &first {
                    assert_eq!(&actual, first, "seed={seed}, replicates={count}");
                } else {
                    first = Some(actual);
                }
            }
        }
    }
}

#[test]
fn selected_measure_and_legacy_summaries_keep_the_same_seeded_samples() {
    let (x, y) = fixture();
    for threads in [1, 2, 4] {
        let pool = ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        for count in [1, 3, 7] {
            let all = pool.install(|| {
                compute_bootstrapped_similarity_stats_with_intervals(
                    &x, &y, 31, count, Some("all"), Some(42), 0.95,
                )
                .unwrap()
            });
            for measure in SimilarityMeasure::ALL {
                let name = measure.as_str();
                let (selected, legacy) = pool.install(|| {
                    (
                        compute_bootstrapped_similarity_stats_with_intervals(
                            &x, &y, 31, count, Some(name), Some(42), 0.95,
                        )
                        .unwrap(),
                        compute_bootstrapped_similarity_stats_seeded(
                            &x, &y, 31, count, Some(name), 42,
                        ),
                    )
                });
                assert_eq!(selected[name], all[name]);
                assert_eq!(legacy[name], all[name]);
                let stdev_name = format!("stdev_{measure}");
                assert_eq!(selected[&stdev_name], all[&stdev_name]);
                assert_eq!(legacy[&stdev_name], all[&stdev_name]);
                assert_eq!(
                    selected["bootstrap_intervals"][name],
                    all["bootstrap_intervals"][name],
                );
            }
        }
    }
}

#[test]
fn logical_source_order_and_undefined_replicates_survive_chunking() {
    let left = Array1::from(vec![1.0, 999.0, 2.0, 999.0, 3.0, 999.0, 4.0]);
    let right = Array1::from(vec![2.0, -999.0, 4.0, -999.0, 1.0, -999.0, 3.0]);
    let left = left.slice_move(s![..;-2]);
    let right = right.slice_move(s![..;-2]);
    let expected = serial_scores(&left, &right, 2, 17, &SimilarityMeasure::ALL, 5);
    for threads in [1, 2, 4] {
        let pool = ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let result = pool.install(|| {
            compute_bootstrapped_similarity_stats_with_intervals(
                &left, &right, 2, 17, None, Some(5), 0.9,
            )
            .unwrap()
        });
        for (&measure, values) in SimilarityMeasure::ALL.iter().zip(&expected) {
            assert_serial_summary(&result, measure, values, 0.9);
        }
        // Two observations cannot define Hoeffding's D, while positive cosine
        // samples remain defined. Neither case may leak another chunk's row.
        assert_eq!(result["bootstrap_intervals"]["hoeffding_d"]["undefined_replicates"], 17);
        assert_eq!(result["bootstrap_intervals"]["cosine_similarity"]["finite_replicates"], 17);
    }
}
