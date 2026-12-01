//! Compare grouped all-measure evaluation with independently dispatched scalar
//! kernels. The independent path never uses the shared-preparation score plan.

use fast_vector_similarity::{
    compute_bootstrapped_similarity_stats_with_intervals, compute_vector_similarity_stats_seeded,
    score_similarity, SimilarityMeasure,
};
use ndarray::{s, Array1};
use rayon::ThreadPoolBuilder;
use serde_json::Value;

fn compare_scalars(x: &Array1<f64>, y: &Array1<f64>, seed: u64) {
    let all = compute_vector_similarity_stats_seeded(x, y, None, seed);
    assert_eq!(all.as_object().unwrap().len(), SimilarityMeasure::ALL.len() + 1);
    for measure in SimilarityMeasure::ALL {
        let independent = score_similarity(x, y, measure, Some(seed));
        let actual = &all[measure.as_str()];
        if independent.is_finite() {
            assert_eq!(
                actual.as_f64().unwrap().to_bits(),
                independent.to_bits(),
                "{measure}, n={}, seed={seed}",
                x.len(),
            );
        } else {
            assert_eq!(actual, &Value::Null, "{measure}, n={}", x.len());
        }
    }
}

#[test]
fn shared_ranks_and_histograms_preserve_exact_scores_and_degenerate_conventions() {
    for n in 0..=9 {
        let x = Array1::from_iter((0..n).map(|i| (i % 3) as f64));
        let y = Array1::from_iter((0..n).map(|i| ((i * i + 2 * i + 1) % 5) as f64));
        let constant = Array1::from_elem(n, 1.0);
        for (left, right) in [
            (&x, &y),
            (&x, &constant),
            (&constant, &y),
            (&constant, &constant),
        ] {
            compare_scalars(left, right, 17);
        }
    }
    // Signed zero belongs to one rank group, even when its bit patterns differ.
    let x = Array1::from(vec![-0.0, 0.0, -3.0, 2.0, -0.0, 2.0, 5.0, 1.0]);
    let y = Array1::from(vec![0.0, -0.0, 3.0, -2.0, 0.0, -1.0, 7.0, 1.0]);
    compare_scalars(&x, &y, 17);
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut invalid_x = x.clone();
        invalid_x[7] = invalid;
        compare_scalars(&invalid_x, &y, 17);
        compare_scalars(&x, &invalid_x, 17);
    }
}

#[test]
fn shared_preparation_keeps_extreme_ranges_logical_layouts_and_metric_streams() {
    for n in [17, 1000, 1001, 4096] {
        let x = Array1::from_iter((0..n).map(|i| ((i * 71 + i * i) % 251) as f64));
        let y = Array1::from_iter((0..n).map(|i| ((i * 53 + i * i * 3) % 239) as f64));
        // Unused backing values must never enter shared ranking or histograms.
        let strided_x = Array1::from_iter(x.iter().flat_map(|&value| [value, f64::NAN]))
            .slice_move(s![..;2]);
        let reversed_y = Array1::from_iter(y.iter().rev().copied()).slice_move(s![..;-1]);
        for seed in [0, u64::MAX] {
            compare_scalars(&strided_x, &reversed_y, seed);
            assert_eq!(
                compute_vector_similarity_stats_seeded(&strided_x, &reversed_y, None, seed),
                compute_vector_similarity_stats_seeded(&x, &y, None, seed),
            );
        }
    }
    for magnitude in [f64::from_bits(1), 1e-300, 1.0, f64::MAX / 4.0] {
        let x = Array1::from(vec![-4.0, -2.0, -2.0, 0.0, 1.0, 2.0, 4.0]) * magnitude;
        let y = Array1::from(vec![4.0, 1.0, 1.0, 0.0, -2.0, 3.0, 2.0]) * magnitude;
        compare_scalars(&x, &y, 91);
    }
}

#[test]
fn shared_bootstrap_work_preserves_selected_summaries_intervals_and_scheduling() {
    let x = Array1::from_iter((0..43).map(|i| ((i * 7 + i * i) % 17) as f64));
    let y = Array1::from_iter((0..43).map(|i| ((i * 3 + i * i * 2) % 13) as f64));
    for sample_size in [1, 4, 5, 31, 1001] {
        let mut first = None;
        for workers in [1, 3] {
            let pool = ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
            let all = pool.install(|| {
                compute_bootstrapped_similarity_stats_with_intervals(
                    &x, &y, sample_size, 7, None, Some(83), 0.9,
                )
                .unwrap()
            });
            for measure in SimilarityMeasure::ALL {
                let selected = pool.install(|| {
                    compute_bootstrapped_similarity_stats_with_intervals(
                        &x, &y, sample_size, 7, Some(measure.as_str()), Some(83), 0.9,
                    )
                    .unwrap()
                });
                let name = measure.as_str();
                let stdev = format!("stdev_{name}");
                assert_eq!(all[name], selected[name], "{name}, sample={sample_size}");
                assert_eq!(all[&stdev], selected[&stdev], "{name}, sample={sample_size}");
                assert_eq!(
                    all["bootstrap_intervals"][name],
                    selected["bootstrap_intervals"][name],
                );
            }
            if let Some(previous) = &first {
                assert_eq!(&all, previous);
            } else {
                first = Some(all);
            }
        }
    }
}
