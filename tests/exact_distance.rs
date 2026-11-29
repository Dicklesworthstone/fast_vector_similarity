use fast_vector_similarity::{
    batch_similarity, compute_bootstrapped_similarity_stats_seeded,
    compute_vector_similarity_stats_seeded, distance_correlation, score_similarity,
    top_k_similarity, SimilarityMeasure,
};
use ndarray::{s, Array1, Array2};

/// Dense double centering, deliberately independent of prefix sums, Fenwick
/// trees, and the production raw-moment identity. Use bounded fixtures here.
fn dense_reference(x: &[f64], y: &[f64]) -> f64 {
    fn centered(values: &[f64]) -> Vec<Vec<f64>> {
        let n = values.len();
        let mut distances: Vec<Vec<_>> = values
            .iter()
            .map(|&a| values.iter().map(|&b| (a - b).abs()).collect())
            .collect();
        let rows: Vec<_> = distances.iter().map(|row| row.iter().sum::<f64>() / n as f64).collect();
        let grand = rows.iter().sum::<f64>() / n as f64;
        for i in 0..n {
            for j in 0..n {
                distances[i][j] = distances[i][j] - rows[i] - rows[j] + grand;
            }
        }
        distances
    }
    let x = centered(x);
    let y = centered(y);
    let (mut covariance, mut variance_x, mut variance_y) = (0.0, 0.0, 0.0);
    for (a, b) in x.iter().flatten().zip(y.iter().flatten()) {
        covariance += a * b;
        variance_x += a * a;
        variance_y += b * b;
    }
    if variance_x == 0.0 || variance_y == 0.0 {
        return 0.0;
    }
    (covariance / variance_x.sqrt() / variance_y.sqrt()).clamp(0.0, 1.0).sqrt()
}

/// Exact integer moments of a weighted contingency table. Each tuple is an
/// (x, y, multiplicity) observation; no floating-point centering or sorting is
/// involved. Repetition permits an independent full-data oracle for large n.
fn integer_reference(observations: &[(i64, i64, usize)]) -> f64 {
    let n: i128 = observations.iter().map(|entry| entry.2 as i128).sum();
    let mut row_x = vec![0_i128; observations.len()];
    let mut row_y = vec![0_i128; observations.len()];
    let (mut raw_xy, mut raw_xx, mut raw_yy) = (0_i128, 0_i128, 0_i128);
    for (i, &(xi, yi, wi)) in observations.iter().enumerate() {
        for &(xj, yj, wj) in observations {
            let dx = (i128::from(xi) - i128::from(xj)).abs();
            let dy = (i128::from(yi) - i128::from(yj)).abs();
            let weight = wi as i128 * wj as i128;
            row_x[i] += dx * wj as i128;
            row_y[i] += dy * wj as i128;
            raw_xy += weight * dx * dy;
            raw_xx += weight * dx * dx;
            raw_yy += weight * dy * dy;
        }
    }
    let (mut total_x, mut total_y, mut rows_xy, mut rows_xx, mut rows_yy) = (0, 0, 0, 0, 0);
    for (i, &(_, _, weight)) in observations.iter().enumerate() {
        let weight = weight as i128;
        total_x += weight * row_x[i];
        total_y += weight * row_y[i];
        rows_xy += weight * row_x[i] * row_y[i];
        rows_xx += weight * row_x[i] * row_x[i];
        rows_yy += weight * row_y[i] * row_y[i];
    }
    let covariance = n * n * raw_xy - 2 * n * rows_xy + total_x * total_y;
    let variance_x = n * n * raw_xx - 2 * n * rows_xx + total_x * total_x;
    let variance_y = n * n * raw_yy - 2 * n * rows_yy + total_y * total_y;
    assert!(covariance >= 0 && variance_x >= 0 && variance_y >= 0);
    if variance_x == 0 || variance_y == 0 {
        return 0.0;
    }
    (covariance as f64 / (variance_x as f64).sqrt() / (variance_y as f64).sqrt()).sqrt()
}

fn coefficient(x: &[f64], y: &[f64]) -> f64 {
    distance_correlation(&Array1::from(x.to_vec()), &Array1::from(y.to_vec()))
}

fn assert_coefficient(actual: f64, expected: f64) {
    assert!(actual.is_finite() && (0.0..=1.0).contains(&actual), "invalid score {actual}");
    // Near zero, compare the squared statistic: square-root magnification of
    // last-bit error also affects the deliberately ordinary dense oracle.
    assert!(
        (actual * actual - expected * expected).abs() <= 2e-12,
        "expected {expected}, got {actual}",
    );
    if expected > 1e-6 {
        assert!((actual - expected).abs() <= 2e-11, "expected {expected}, got {actual}");
    }
}

#[test]
fn exhaustive_small_tied_inputs_match_independent_dense_centering() {
    for n in 1..=4 {
        let vectors: Vec<Vec<f64>> = (0..3_usize.pow(n as u32))
            .map(|mut code| {
                (0..n).map(|_| {
                    let value = (code % 3) as f64;
                    code /= 3;
                    value
                }).collect()
            })
            .collect();
        for x in &vectors {
            for y in &vectors {
                assert_coefficient(coefficient(x, y), dense_reference(x, y));
            }
        }
    }
}

#[test]
fn varied_integer_samples_match_exact_integer_moments() {
    for n in [2, 5, 8, 17, 31, 64] {
        for seed in 0..12 {
            let observations: Vec<_> = (0..n)
                .map(|i| (
                    ((i * 7 + i * i + seed * 3) % 19) as i64 - 9,
                    ((i * (seed + 1) + i * i * 3 + 7) % 17) as i64 - 8,
                    1,
                ))
                .collect();
            let x: Vec<_> = observations.iter().map(|&(value, _, _)| value as f64).collect();
            let y: Vec<_> = observations.iter().map(|&(_, value, _)| value as f64).collect();
            let expected = integer_reference(&observations);
            assert_coefficient(coefficient(&x, &y), expected);
            assert_coefficient(coefficient(&y, &x), expected);
        }
    }
}

#[test]
fn continuous_tied_and_highly_skewed_samples_match_dense_centering() {
    let mut state = 0x72eb_8f9a_613c_0429_u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    for case in 0..48 {
        let n = 8 + case * 3;
        let mut x: Vec<_> = (0..n).map(|_| next()).collect();
        let mut y: Vec<_> = (0..n).map(|_| next()).collect();
        match case % 4 {
            0 => {
                x.iter_mut().for_each(|value| *value = (*value * 7.0).floor());
                y.iter_mut().for_each(|value| *value = (*value * 5.0).floor());
            }
            1 => {
                x.iter_mut().for_each(|value| *value *= 1e-300);
                y.iter_mut().for_each(|value| *value *= 1e-200);
                x[0] = 1.0;
                y[n - 1] = 1.0;
            }
            2 => {
                x.iter_mut().for_each(|value| *value = 1.0 - *value * 1e-14);
                y.iter_mut().for_each(|value| *value = 1.0 - *value * 1e-14);
                x[0] = 0.0;
                y[n - 1] = 0.0;
            }
            _ => {}
        }
        assert_coefficient(coefficient(&x, &y), dense_reference(&x, &y));
        assert_coefficient(coefficient(&y, &x), dense_reference(&x, &y));
    }
}

#[test]
fn full_data_above_the_old_sampling_cap_matches_weighted_integer_oracle() {
    let observations = [
        (-4, 3, 1201), (-3, 1, 947), (-2, 0, 605), (-1, -2, 813),
        (0, 4, 1291), (1, -1, 719), (2, 2, 631), (3, 0, 1033), (4, 3, 977),
    ];
    let expected = integer_reference(&observations);
    let x: Vec<_> = observations.iter()
        .flat_map(|&(value, _, weight)| std::iter::repeat(value as f64).take(weight)).collect();
    let y: Vec<_> = observations.iter()
        .flat_map(|&(_, value, weight)| std::iter::repeat(value as f64).take(weight)).collect();
    assert!(x.len() > 4096);
    assert_coefficient(coefficient(&x, &y), expected);

    let mut paired: Vec<_> = x.into_iter().zip(y).collect();
    paired.rotate_left(1709);
    paired.reverse();
    let (x, y): (Vec<_>, Vec<_>) = paired.into_iter().unzip();
    assert_coefficient(coefficient(&x, &y), expected);
}

#[test]
fn rare_outliers_and_exact_independence_retain_small_centered_moments() {
    // For binary coordinates, distance correlation equals the absolute Pearson
    // correlation. Distinct single outliers therefore have score 1/(n - 1).
    for n in [4096, 65_537] {
        let mut x = vec![0.0; n];
        let mut y = vec![0.0; n];
        x[n - 1] = 1.0;
        y[n - 2] = 1.0;
        let expected = 1.0 / (n - 1) as f64;
        let actual = coefficient(&x, &y);
        assert!((actual / expected - 1.0).abs() < 2e-12, "n={n}: expected {expected}, got {actual}");
        assert_coefficient(coefficient(&x, &x), 1.0);
    }
    let x: Vec<_> = (0..4096).map(|i| ((i / 2) % 2) as f64).collect();
    let independent: Vec<_> = (0..4096).map(|i| (i % 2) as f64).collect();
    let actual = coefficient(&x, &independent);
    assert!(actual <= 1e-12, "expected independence, got {actual}");

    // Dependence is present only in a coordinate past the approximate cap.
    let mut late_outlier = vec![0.0; 4096];
    late_outlier[4095] = 1.0;
    assert_coefficient(coefficient(&late_outlier, &late_outlier), 1.0);
}

#[test]
fn independent_extreme_scaling_translation_and_reflection_preserve_scores() {
    let x = [0.0, 1.0, 2.0, 3.0, 4.0];
    let y = [4.0, 1.0, 0.0, 1.0, 4.0];
    let expected = integer_reference(&[(0, 4, 1), (1, 1, 1), (2, 0, 1), (3, 1, 1), (4, 4, 1)]);
    for x_scale in [f64::from_bits(1), f64::MIN_POSITIVE, 1e-300, 1.0, f64::MAX / 4.0] {
        for y_scale in [f64::from_bits(1), f64::MIN_POSITIVE, 1e-300, 1.0, f64::MAX / 4.0] {
            let scaled_x = x.map(|value| value * x_scale);
            let scaled_y = y.map(|value| -value * y_scale);
            assert_coefficient(coefficient(&scaled_x, &scaled_y), expected);
        }
    }
    let origin = 1e300_f64.to_bits();
    let translated_x = x.map(|value| f64::from_bits(origin + value as u64));
    let translated_y = y.map(|value| f64::from_bits(origin + value as u64));
    assert_coefficient(coefficient(&translated_x, &translated_y), expected);

    let extreme_x = [-f64::MAX, -f64::MAX / 2.0, 0.0, f64::MAX / 2.0, f64::MAX];
    let extreme_y = [f64::MAX, f64::MAX / 4.0, 0.0, f64::MAX / 4.0, f64::MAX];
    assert_coefficient(coefficient(&extreme_x, &extreme_y), expected);
}

#[test]
fn logical_strides_and_observation_permutations_preserve_pairing() {
    let x = [-3.0, 0.0, 1.0, -1.0, 0.0, 5.0, 2.0];
    let y = [2.0, 3.0, 0.0, 1.0, 4.0, 1.0, -2.0];
    let expected = dense_reference(&x, &y);
    let strided_x = Array1::from_iter(x.iter().flat_map(|&value| [value, f64::NAN])).slice_move(s![..;2]);
    let reversed_y = Array1::from_iter(y.iter().rev().copied()).slice_move(s![..;-1]);
    assert_coefficient(distance_correlation(&strided_x, &reversed_y), expected);
    let mut permuted_x = x;
    let mut permuted_y = y;
    for shift in 0..x.len() {
        permuted_x.rotate_left(shift);
        permuted_y.rotate_left(shift);
        assert_coefficient(coefficient(&permuted_x, &permuted_y), expected);
    }
}

#[test]
fn complete_validation_and_constant_conventions_match_distance_contract() {
    assert!(coefficient(&[], &[]).is_nan());
    assert_eq!(coefficient(&[1.0], &[2.0]), 0.0);
    for constant in [0.0, -0.0, f64::MAX, f64::from_bits(1)] {
        assert_eq!(coefficient(&[constant; 5], &[0.0, 1.0, 2.0, 3.0, 4.0]), 0.0);
        assert_eq!(coefficient(&[0.0, 1.0, 2.0, 3.0, 4.0], &[constant; 5]), 0.0);
        assert_eq!(coefficient(&[constant; 5], &[constant; 5]), 0.0);
    }
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let finite: Vec<_> = (0..4096).map(|i| (i % 17) as f64).collect();
        let mut contaminated = finite.clone();
        contaminated[4095] = invalid;
        assert!(coefficient(&contaminated, &finite).is_nan());
        assert!(coefficient(&finite, &contaminated).is_nan());
        assert!(coefficient(&contaminated, &vec![0.0; 4096]).is_nan());
    }
    assert!(std::panic::catch_unwind(|| coefficient(&[], &[1.0])).is_err());
    assert!(std::panic::catch_unwind(|| coefficient(&[f64::NAN], &[])).is_err());
}

#[test]
fn exact_metric_is_wired_through_scalar_json_bootstrap_and_search() {
    let measure = SimilarityMeasure::DistanceCorrelation;
    assert_eq!(measure.as_str(), "distance_correlation");
    let query = Array1::from(vec![-2.0, -1.0, 0.0, 1.0, 2.0]);
    let nonlinear = query.mapv(|value| value * value);
    let expected = dense_reference(query.as_slice().unwrap(), nonlinear.as_slice().unwrap());
    for seed in [0, 1, u64::MAX] {
        assert_coefficient(score_similarity(&query, &nonlinear, measure, Some(seed)), expected);
        let stats = compute_vector_similarity_stats_seeded(&query, &nonlinear, Some(measure.as_str()), seed);
        assert_coefficient(stats[measure.as_str()].as_f64().unwrap(), expected);
    }

    let candidates = Array2::from_shape_fn((3, query.len()), |(row, col)| match row {
        0 => nonlinear[col],
        1 => query[col],
        _ => 7.0,
    });
    let scores = batch_similarity(&query, &candidates, measure, Some(13));
    assert_coefficient(scores[0], expected);
    assert_coefficient(scores[1], 1.0);
    assert_eq!(scores[2], 0.0);
    let matches = top_k_similarity(&query, &candidates, 3, measure, Some(42));
    assert_eq!(matches.iter().map(|entry| entry.index).collect::<Vec<_>>(), [1, 0, 2]);
    for entry in matches {
        assert_eq!(entry.score, scores[entry.index]);
    }

    // Every paired bootstrap draw has a constant first marginal, so every
    // replicate and both summary moments are deterministically zero.
    let constant = Array1::from_elem(query.len(), 3.0);
    let bootstrap = compute_bootstrapped_similarity_stats_seeded(
        &constant, &query, 31, 7, Some(measure.as_str()), 17,
    );
    assert_eq!(bootstrap["distance_correlation"].as_f64(), Some(0.0));
    assert_eq!(bootstrap["stdev_distance_correlation"].as_f64(), Some(0.0));
}
