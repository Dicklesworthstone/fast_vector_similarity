use fast_vector_similarity::{
    compute_bootstrapped_similarity_stats_seeded,
    compute_bootstrapped_similarity_stats_with_intervals, BootstrapIntervalError,
    SimilarityMeasure,
};
use ndarray::{s, Array1};
use rayon::ThreadPoolBuilder;
use serde_json::{json, Value};
use std::error::Error;

fn fixture() -> (Array1<f64>, Array1<f64>) {
    let x = Array1::from_iter((0..73).map(|i| (i + 1) as f64));
    let y = Array1::from_iter((0..73).map(|i| (i / 3 + (i * i + 11 * i) % 43 + 1) as f64));
    (x, y)
}

fn legacy_fields(mut result: Value) -> Value {
    let object = result.as_object_mut().unwrap();
    object.remove("confidence_level");
    object.remove("bootstrap_intervals");
    result
}

fn assert_null_bounds(interval: &Value, finite: usize, undefined: usize) {
    assert_eq!(
        interval,
        &json!({
            "lower": null,
            "upper": null,
            "finite_replicates": finite,
            "undefined_replicates": undefined,
        }),
    );
}

#[test]
fn intervals_preserve_legacy_scores_and_independent_measure_streams() {
    let (x, y) = fixture();
    let all =
        compute_bootstrapped_similarity_stats_with_intervals(&x, &y, 51, 19, None, Some(91), 0.95)
            .unwrap();
    assert_eq!(all["confidence_level"], 0.95);
    assert_eq!(all["bootstrap_intervals"].as_object().unwrap().len(), SimilarityMeasure::ALL.len());
    assert_eq!(
        legacy_fields(all.clone()),
        compute_bootstrapped_similarity_stats_seeded(&x, &y, 51, 19, None, 91),
    );
    assert_eq!(
        all,
        compute_bootstrapped_similarity_stats_with_intervals(
            &x,
            &y,
            51,
            19,
            Some("all"),
            Some(91),
            0.95,
        )
        .unwrap(),
    );
    for measure in SimilarityMeasure::ALL {
        let selected = compute_bootstrapped_similarity_stats_with_intervals(
            &x,
            &y,
            51,
            19,
            Some(measure.as_str()),
            Some(91),
            0.95,
        )
        .unwrap();
        assert_eq!(selected.as_object().unwrap().len(), 6);
        assert_eq!(
            selected["bootstrap_intervals"].as_object().unwrap().len(),
            1
        );
        assert_eq!(selected[measure.as_str()], all[measure.as_str()]);
        let stdev = format!("stdev_{measure}");
        assert_eq!(selected[&stdev], all[&stdev]);
        let interval = &selected["bootstrap_intervals"][measure.as_str()];
        assert_eq!(interval, &all["bootstrap_intervals"][measure.as_str()]);
        assert_eq!(interval["finite_replicates"], 19);
        assert_eq!(interval["undefined_replicates"], 0);
        let lower = interval["lower"].as_f64().unwrap();
        let upper = interval["upper"].as_f64().unwrap();
        assert!(lower.is_finite() && upper.is_finite() && lower <= upper);
    }
}

#[test]
fn worker_count_logical_layout_and_call_order_leave_seeded_intervals_unchanged() {
    let (x, y) = fixture();
    let reversed_x = Array1::from_iter(x.iter().rev().copied()).slice_move(s![..;-1]);
    let strided_y =
        Array1::from_iter(y.iter().flat_map(|&value| [value, f64::NAN])).slice_move(s![..;2]);
    let compute = |x: &Array1<f64>, y: &Array1<f64>, confidence| {
        compute_bootstrapped_similarity_stats_with_intervals(
            x,
            y,
            43,
            13,
            None,
            Some(0),
            confidence,
        )
        .unwrap()
    };
    let serial = ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| compute(&x, &y, 0.9));
    let parallel = ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap()
        .install(|| compute(&reversed_x, &strided_y, 0.9));
    assert_eq!(serial, parallel);
    // A different confidence level or intervening seed must not consume or
    // otherwise alter the streams used by a later invocation.
    let narrower = compute(&x, &y, 0.5);
    let _ =
        compute_bootstrapped_similarity_stats_with_intervals(&x, &y, 43, 13, None, Some(14), 0.9)
            .unwrap();
    assert_eq!(serial, compute(&x, &y, 0.9));
    assert_eq!(
        legacy_fields(serial.clone()),
        legacy_fields(narrower.clone())
    );
    for measure in SimilarityMeasure::ALL {
        let wide = &serial["bootstrap_intervals"][measure.as_str()];
        let narrow = &narrower["bootstrap_intervals"][measure.as_str()];
        assert!(wide["lower"].as_f64().unwrap() <= narrow["lower"].as_f64().unwrap());
        assert!(wide["upper"].as_f64().unwrap() >= narrow["upper"].as_f64().unwrap());
    }
}

#[test]
fn paired_bootstrap_retains_perfect_direction_and_rank_intervals() {
    let x = Array1::from_iter((1..81).map(|i| i as f64));
    let y = x.mapv(|value| -2.0 * value);
    let result =
        compute_bootstrapped_similarity_stats_with_intervals(&x, &y, 71, 11, None, Some(7), 0.95)
            .unwrap();
    for name in ["cosine_similarity", "spearman_rho", "kendall_tau"] {
        let interval = &result["bootstrap_intervals"][name];
        assert!((interval["lower"].as_f64().unwrap() + 1.0).abs() < 1e-12);
        assert!((interval["upper"].as_f64().unwrap() + 1.0).abs() < 1e-12);
        assert_eq!(interval["finite_replicates"], 11);
        assert_eq!(interval["undefined_replicates"], 0);
    }
}

#[test]
fn mixed_undefined_replicates_are_counted_without_silently_dropping_them() {
    // A two-point Spearman bootstrap replicate is defined iff it draws both
    // source observations. With this seed the sample contains both defined and
    // constant replicates. Cosine stays defined for the same positive samples.
    let x = Array1::from(vec![1.0, 2.0]);
    let y = Array1::from(vec![2.0, 1.0]);
    let result =
        compute_bootstrapped_similarity_stats_with_intervals(&x, &y, 2, 32, None, Some(5), 0.95)
            .unwrap();
    for name in [
        "spearman_rho",
        "kendall_tau",
        "normalized_mutual_information",
    ] {
        let interval = &result["bootstrap_intervals"][name];
        let finite = interval["finite_replicates"].as_u64().unwrap() as usize;
        let undefined = interval["undefined_replicates"].as_u64().unwrap() as usize;
        assert!(finite > 0 && undefined > 0);
        assert_eq!(finite + undefined, 32);
        assert_null_bounds(interval, finite, undefined);
        assert_eq!(result[name], Value::Null);
        assert_eq!(result[format!("stdev_{name}")], Value::Null);
    }
    assert_null_bounds(&result["bootstrap_intervals"]["hoeffding_d"], 0, 32);
    let cosine = &result["bootstrap_intervals"]["cosine_similarity"];
    assert_eq!(cosine["finite_replicates"], 32);
    assert_eq!(cosine["undefined_replicates"], 0);
    assert!(cosine["lower"].as_f64().unwrap().is_finite());
    assert!(cosine["upper"].as_f64().unwrap().is_finite());
}

#[test]
fn invalid_sources_and_zero_sample_size_mark_every_requested_replicate_undefined() {
    let (x, y) = fixture();
    let empty = Array1::zeros(0);
    let mut cases = vec![(empty.clone(), empty, 5), (x.clone(), y.clone(), 0)];
    for non_finite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut invalid_x = x.clone();
        invalid_x[72] = non_finite;
        cases.push((invalid_x, y.clone(), 5));
    }
    for (x, y, sample_size) in cases {
        for count in [0, 1, 5] {
            let result = compute_bootstrapped_similarity_stats_with_intervals(
                &x,
                &y,
                sample_size,
                count,
                None,
                Some(0),
                0.95,
            )
            .unwrap();
            assert_eq!(
                legacy_fields(result.clone()),
                compute_bootstrapped_similarity_stats_seeded(&x, &y, sample_size, count, None, 0,),
            );
            for measure in SimilarityMeasure::ALL {
                assert_null_bounds(&result["bootstrap_intervals"][measure.as_str()], 0, count);
            }
        }
    }
}

#[test]
fn zero_and_one_replicate_have_null_bounds_but_truthful_counts() {
    let x = Array1::from(vec![1.0, 2.0, 3.0]);
    for count in [0, 1] {
        let result = compute_bootstrapped_similarity_stats_with_intervals(
            &x,
            &x,
            1,
            count,
            Some("cosine_similarity"),
            Some(0),
            0.95,
        )
        .unwrap();
        assert_null_bounds(
            &result["bootstrap_intervals"]["cosine_similarity"],
            count,
            0,
        );
        assert_eq!(result["cosine_similarity"], Value::Null);
        assert_eq!(result["stdev_cosine_similarity"], Value::Null);
    }
    let result = compute_bootstrapped_similarity_stats_with_intervals(
        &x,
        &x,
        1,
        1,
        Some("spearman_rho"),
        Some(0),
        0.95,
    )
    .unwrap();
    assert_null_bounds(&result["bootstrap_intervals"]["spearman_rho"], 0, 1);
}

#[test]
fn confidence_level_validation_is_explicit_and_precedes_sampling() {
    let x = Array1::from(vec![1.0]);
    for confidence in [
        0.0,
        -0.0,
        1.0,
        -0.1,
        1.1,
        f64::NAN,
        f64::NEG_INFINITY,
        f64::INFINITY,
    ] {
        let error = compute_bootstrapped_similarity_stats_with_intervals(
            &x,
            &x,
            usize::MAX,
            usize::MAX,
            None,
            Some(0),
            confidence,
        )
        .unwrap_err();
        assert_eq!(error, BootstrapIntervalError);
        assert!(error.to_string().contains("confidence_level"));
        assert!(error.source().is_none());
    }
    for confidence in [
        f64::from_bits(1),
        0.5,
        f64::from_bits(1.0_f64.to_bits() - 1),
    ] {
        assert!(compute_bootstrapped_similarity_stats_with_intervals(
            &x,
            &x,
            1,
            2,
            Some("cosine_similarity"),
            Some(0),
            confidence,
        )
        .is_ok());
    }
}

#[test]
#[should_panic]
fn interval_api_retains_the_equal_length_precondition() {
    let _ = compute_bootstrapped_similarity_stats_with_intervals(
        &Array1::from(vec![1.0]),
        &Array1::from(vec![1.0, 2.0]),
        2,
        5,
        None,
        Some(0),
        0.95,
    );
}
