use fast_vector_similarity::{
    compute_bootstrapped_similarity_stats, compute_bootstrapped_similarity_stats_seeded,
    compute_vector_similarity_stats, compute_vector_similarity_stats_seeded, score_similarity,
    SimilarityMeasure,
};
use ndarray::{s, Array1};
use rayon::ThreadPoolBuilder;
use serde_json::Value;

fn fixture(length: usize) -> (Array1<f64>, Array1<f64>) {
    let x = Array1::from_iter((0..length).map(|i| i as f64));
    let y =
        Array1::from_iter((0..length).map(|i| (i / 4) as f64 + ((i * 19 + i * i) % 113) as f64));
    (x, y)
}

fn assert_all_null(value: &Value, bootstrap: bool) {
    for measure in SimilarityMeasure::ALL {
        assert_eq!(value[measure.as_str()], Value::Null, "{measure}");
        assert!(value.get(measure.as_str()).is_some(), "missing {measure}");
        if bootstrap {
            let key = format!("stdev_{measure}");
            assert_eq!(value[&key], Value::Null, "{key}");
            assert!(value.get(&key).is_some(), "missing {key}");
        }
    }
}

#[test]
fn typed_measure_names_roundtrip_and_report_unknown_names() {
    for measure in SimilarityMeasure::ALL {
        assert_eq!(
            measure.as_str().parse::<SimilarityMeasure>().unwrap(),
            measure
        );
        assert_eq!(measure.to_string(), measure.as_str());
    }
    for name in ["", "all", "unknown", "Spearman_Rho"] {
        let error = name.parse::<SimilarityMeasure>().unwrap_err();
        let message = error.to_string();
        assert!(message.contains("Unknown similarity measure"));
        assert!(message.contains(name));
        for measure in SimilarityMeasure::ALL {
            assert!(message.contains(measure.as_str()));
        }
    }
}

#[test]
fn seeded_full_and_selected_scores_share_the_same_random_streams() {
    // Exceed the 1000-observation cap so this checks actual random subsampling,
    // rather than merely shuffling a complete observation set.
    let (x, y) = fixture(1201);
    let seed = 0x1234_5678_9abc_def0;
    let all = compute_vector_similarity_stats_seeded(&x, &y, Some("all"), seed);
    assert_eq!(
        all,
        compute_vector_similarity_stats_seeded(&x, &y, None, seed)
    );
    assert_eq!(
        all,
        compute_vector_similarity_stats_seeded(&x, &y, Some("all"), seed)
    );
    assert_eq!(all["input_vector_dimensions"], 1201);
    for measure in SimilarityMeasure::ALL {
        let selected = compute_vector_similarity_stats_seeded(&x, &y, Some(measure.as_str()), seed);
        assert_eq!(
            selected[measure.as_str()],
            all[measure.as_str()],
            "{measure}"
        );
        assert_eq!(selected.as_object().unwrap().len(), 2);
        assert_eq!(
            all[measure.as_str()].as_f64().unwrap().to_bits(),
            score_similarity(&x, &y, measure, Some(seed)).to_bits(),
            "typed dispatcher differs for {measure}",
        );
    }
}

#[test]
fn bootstrap_selection_does_not_change_samples_or_metric_randomness() {
    let (x, y) = fixture(83);
    let seed = 91;
    let all = compute_bootstrapped_similarity_stats_seeded(&x, &y, 79, 7, None, seed);
    let repeated = compute_bootstrapped_similarity_stats_seeded(&x, &y, 79, 7, Some("all"), seed);
    assert_eq!(all, repeated);
    assert_eq!(all["sample_size"], 79);
    assert_eq!(all["number_of_bootstraps"], 7);
    for measure in SimilarityMeasure::ALL {
        let selected = compute_bootstrapped_similarity_stats_seeded(
            &x,
            &y,
            79,
            7,
            Some(measure.as_str()),
            seed,
        );
        assert_eq!(
            selected[measure.as_str()],
            all[measure.as_str()],
            "{measure}"
        );
        let stdev = format!("stdev_{measure}");
        assert_eq!(selected[&stdev], all[&stdev], "{stdev}");
        assert_eq!(selected.as_object().unwrap().len(), 4);
    }
}

#[test]
fn bootstrap_controls_randomized_distance_samples_inside_each_replicate() {
    let (x, y) = fixture(1201);
    let measure = "approximate_distance_correlation";
    // Bootstrap samples also exceed the distance cap: both levels of sampling
    // must be seeded, including inside parallel all-metric evaluation.
    let all = compute_bootstrapped_similarity_stats_seeded(&x, &y, 1001, 2, None, 207);
    let selected =
        compute_bootstrapped_similarity_stats_seeded(&x, &y, 1001, 2, Some(measure), 207);
    assert_eq!(all[measure], selected[measure]);
    let key = format!("stdev_{measure}");
    assert_eq!(all[&key], selected[&key]);
    assert!(all[measure].as_f64().unwrap().is_finite());
}

#[test]
fn seeded_results_are_independent_of_rayon_thread_count() {
    let (x, y) = fixture(1201);
    let evaluate = || {
        (
            compute_vector_similarity_stats_seeded(&x, &y, None, 37),
            compute_bootstrapped_similarity_stats_seeded(&x, &y, 51, 9, None, 37),
        )
    };
    let single = ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(evaluate);
    let parallel = ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap()
        .install(evaluate);
    assert_eq!(single, parallel);
}

#[test]
fn changing_seed_changes_randomized_work_without_changing_exact_metrics() {
    let (x, y) = fixture(1201);
    let first = compute_vector_similarity_stats_seeded(&x, &y, None, 13);
    let second = compute_vector_similarity_stats_seeded(&x, &y, None, 29);
    for name in [
        "approximate_distance_correlation",
        "jensen_shannon_dependency_measure",
    ] {
        assert_ne!(
            first[name], second[name],
            "seed did not affect {name} on fixed fixture"
        );
    }
    for measure in [
        SimilarityMeasure::SpearmanRho,
        SimilarityMeasure::KendallTau,
        SimilarityMeasure::HoeffdingD,
        SimilarityMeasure::NormalizedMutualInformation,
    ] {
        assert_eq!(first[measure.as_str()], second[measure.as_str()]);
    }
    let first =
        compute_bootstrapped_similarity_stats_seeded(&x, &y, 51, 9, Some("spearman_rho"), 13);
    let second =
        compute_bootstrapped_similarity_stats_seeded(&x, &y, 51, 9, Some("spearman_rho"), 29);
    assert_ne!(first["spearman_rho"], second["spearman_rho"]);
}

#[test]
fn seeded_dispatch_preserves_logical_strides_and_pairs() {
    let (x, y) = fixture(37);
    let reversed_storage = Array1::from_iter(x.iter().rev().copied()).slice_move(s![..;-1]);
    let strided_storage =
        Array1::from_iter(y.iter().flat_map(|&v| [v, f64::NAN])).slice_move(s![..;2]);
    assert!(reversed_storage.as_slice().is_none());
    assert!(strided_storage.as_slice().is_none());
    assert_eq!(
        compute_vector_similarity_stats_seeded(&x, &y, None, 5),
        compute_vector_similarity_stats_seeded(&reversed_storage, &strided_storage, None, 5),
    );
    assert_eq!(
        compute_bootstrapped_similarity_stats_seeded(&x, &y, 31, 6, None, 5),
        compute_bootstrapped_similarity_stats_seeded(
            &reversed_storage,
            &strided_storage,
            31,
            6,
            None,
            5
        ),
    );

    let line = x.mapv(|value| 3.0 * value + 7.0);
    let paired = compute_bootstrapped_similarity_stats_seeded(&x, &line, 31, 6, None, 5);
    for name in [
        "spearman_rho",
        "kendall_tau",
        "approximate_distance_correlation",
    ] {
        assert!(
            (paired[name].as_f64().unwrap() - 1.0).abs() < 1e-12,
            "{name}"
        );
        assert!(paired[format!("stdev_{name}")].as_f64().unwrap().abs() < 1e-12);
    }
}

#[test]
fn seeded_dispatch_keeps_complete_input_validation_and_undefined_propagation() {
    let (x, y) = fixture(1201);
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut invalid_x = x.clone();
        invalid_x[1200] = invalid;
        assert_all_null(
            &compute_vector_similarity_stats_seeded(&invalid_x, &y, None, 3),
            false,
        );
        assert_all_null(
            &compute_bootstrapped_similarity_stats_seeded(&invalid_x, &y, 5, 4, None, 3),
            true,
        );
        for measure in SimilarityMeasure::ALL {
            assert!(score_similarity(&invalid_x, &y, measure, Some(3)).is_nan());
        }
    }
    let empty = Array1::zeros(0);
    assert_all_null(
        &compute_vector_similarity_stats_seeded(&empty, &empty, None, 0),
        false,
    );
    for (sample_size, count) in [(0, 4), (3, 0), (3, 1)] {
        assert_all_null(
            &compute_bootstrapped_similarity_stats_seeded(&x, &y, sample_size, count, None, 0),
            true,
        );
    }
    // A one-observation bootstrap replicate is always undefined for the rank
    // metrics and Hoeffding, regardless of seed; undefineds are not trimmed.
    let result = compute_bootstrapped_similarity_stats_seeded(&x, &y, 1, 8, None, 11);
    for name in [
        "spearman_rho",
        "kendall_tau",
        "hoeffding_d",
        "normalized_mutual_information",
    ] {
        assert_eq!(result[name], Value::Null);
        assert_eq!(result[format!("stdev_{name}")], Value::Null);
    }
}

#[test]
fn legacy_rust_unknown_selectors_remain_metadata_only() {
    let (x, y) = fixture(7);
    assert_eq!(
        compute_vector_similarity_stats(&x, &y, Some("unknown"))
            .as_object()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        compute_vector_similarity_stats_seeded(&x, &y, Some("unknown"), 1)
            .as_object()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        compute_bootstrapped_similarity_stats(&x, &y, 5, 4, Some("unknown"))
            .as_object()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        compute_bootstrapped_similarity_stats_seeded(&x, &y, 5, 4, Some("unknown"), 1)
            .as_object()
            .unwrap()
            .len(),
        2
    );
}
