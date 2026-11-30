//! Independent oracles for the sampled fast distance-correlation path.

use fast_vector_similarity::{approximate_distance_correlation_with_rng, distance_correlation};
use ndarray::{s, Array1, Axis};
use rand::{rngs::StdRng, seq::IteratorRandom, RngCore, SeedableRng};

// Deliberately form complete matrices and double-center every entry. This does
// not share the production sorted prefixes, Fenwick sweep, or raw-moment
// identity. Fixtures passed to this oracle have moderate finite coordinates.
fn dense_reference(x: &[f64], y: &[f64]) -> f64 {
    fn centered(values: &[f64]) -> Vec<Vec<f64>> {
        let n = values.len();
        let mut matrix: Vec<Vec<f64>> = values
            .iter()
            .map(|&a| values.iter().map(|&b| (a - b).abs()).collect())
            .collect();
        let rows: Vec<f64> = matrix
            .iter()
            .map(|row| row.iter().sum::<f64>() / n as f64)
            .collect();
        let grand = rows.iter().sum::<f64>() / n as f64;
        for i in 0..n {
            for j in 0..n {
                matrix[i][j] = matrix[i][j] - rows[i] - rows[j] + grand;
            }
        }
        matrix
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
    (covariance / variance_x.sqrt() / variance_y.sqrt())
        .clamp(0.0, 1.0)
        .sqrt()
}

fn assert_coefficient(actual: f64, expected: f64) {
    assert!(actual.is_finite() && (0.0..=1.0).contains(&actual));
    // Near independence, a square root magnifies cancellation in the dense
    // oracle; compare squared coefficients as well as nonzero coefficients.
    assert!(
        (actual * actual - expected * expected).abs() < 2e-12,
        "expected {expected}, got {actual}",
    );
    if expected > 1e-6 {
        assert!(
            (actual - expected).abs() < 2e-12,
            "expected {expected}, got {actual}",
        );
    }
}

#[test]
fn seeded_subsets_match_dense_centering_and_preserve_rng_continuation() {
    for n in [1, 2, 5, 31, 999, 1000, 1001, 4096] {
        let x = Array1::from_iter((0..n).map(|i| ((i * 37 + i * i) % 541) as f64));
        let y = Array1::from_iter((0..n).map(|i| ((i * 29 + i * i * 3) % 521) as f64));
        for seed in [0, u64::MAX] {
            let mut reference_rng = StdRng::seed_from_u64(seed);
            let indices = (0..n).choose_multiple(&mut reference_rng, n.min(1000));
            let sampled_x = x.select(Axis(0), &indices);
            let sampled_y = y.select(Axis(0), &indices);
            let expected =
                dense_reference(sampled_x.as_slice().unwrap(), sampled_y.as_slice().unwrap());
            let mut actual_rng = StdRng::seed_from_u64(seed);
            let actual = approximate_distance_correlation_with_rng(&x, &y, &mut actual_rng);
            assert_coefficient(actual, expected);
            // The evaluator must use exactly the chosen observations. This
            // independently reconstructed selection also pins the cap at 1000.
            assert_eq!(
                actual.to_bits(),
                distance_correlation(&sampled_x, &sampled_y).to_bits()
            );
            for _ in 0..4 {
                assert_eq!(
                    actual_rng.next_u64(),
                    reference_rng.next_u64(),
                    "n={n}, seed={seed}"
                );
            }
        }
    }
}

#[test]
fn exhaustive_small_tied_samples_match_dense_centering() {
    for n in 1..=4 {
        let vectors: Vec<Vec<f64>> = (0..3_usize.pow(n as u32))
            .map(|mut code| {
                (0..n)
                    .map(|_| {
                        let value = (code % 3) as f64;
                        code /= 3;
                        value
                    })
                    .collect()
            })
            .collect();
        for x in &vectors {
            for y in &vectors {
                let actual = approximate_distance_correlation_with_rng(
                    &Array1::from(x.clone()),
                    &Array1::from(y.clone()),
                    &mut StdRng::seed_from_u64(17),
                );
                assert_coefficient(actual, dense_reference(x, y));
            }
        }
    }
}

fn padded_reverse(values: &Array1<f64>) -> Array1<f64> {
    let storage = Array1::from_iter(values.iter().rev().flat_map(|&value| [f64::NAN, value]));
    storage.slice_move(s![..;-2])
}

#[test]
fn tied_extreme_and_strided_samples_keep_the_same_paired_subset() {
    let n = 1201;
    let x = Array1::from_iter((0..n).map(|i| (i % 5) as f64));
    let y = Array1::from_iter((0..n).map(|i| [4.0, 1.0, 0.0, 1.0, 4.0][i % 5]));
    let seed = 719;
    let indices = (0..n).choose_multiple(&mut StdRng::seed_from_u64(seed), 1000);
    let sx = x.select(Axis(0), &indices);
    let sy = y.select(Axis(0), &indices);
    let expected = dense_reference(sx.as_slice().unwrap(), sy.as_slice().unwrap());
    let origin = 1e300_f64.to_bits();
    let variants = [
        (x.clone(), y.clone()),
        (
            x.mapv(|v| v * f64::from_bits(1)),
            y.mapv(|v| -v * f64::MIN_POSITIVE),
        ),
        (
            x.mapv(|v| (v / 2.0 - 1.0) * f64::MAX),
            y.mapv(|v| (v / 2.0 - 1.0) * f64::MAX),
        ),
        (
            x.mapv(|v| f64::from_bits(origin + v as u64)),
            y.mapv(|v| f64::from_bits(origin + v as u64)),
        ),
    ];
    for (left, right) in variants {
        for (left, right) in [
            (left.clone(), right.clone()),
            (padded_reverse(&left), padded_reverse(&right)),
        ] {
            assert_coefficient(
                approximate_distance_correlation_with_rng(
                    &left,
                    &right,
                    &mut StdRng::seed_from_u64(seed),
                ),
                expected,
            );
        }
    }
}

#[test]
fn invalid_observations_are_rejected_before_sampling_or_consuming_rng() {
    let valid = Array1::from_iter((0..4096).map(|i| i as f64));
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for position in [0, 1000, valid.len() - 1] {
            let mut values = valid.clone();
            values[position] = invalid;
            for (left, right) in [(&values, &valid), (&valid, &values)] {
                let mut rng = StdRng::seed_from_u64(42);
                assert!(approximate_distance_correlation_with_rng(left, right, &mut rng).is_nan());
                assert_eq!(rng.next_u64(), StdRng::seed_from_u64(42).next_u64());
            }
        }
    }
    let empty = Array1::zeros(0);
    let mut rng = StdRng::seed_from_u64(42);
    assert!(approximate_distance_correlation_with_rng(&empty, &empty, &mut rng).is_nan());
    assert_eq!(rng.next_u64(), StdRng::seed_from_u64(42).next_u64());
}

#[test]
fn rare_outliers_and_zero_variance_keep_their_defined_conventions() {
    for n in [5, 1000] {
        let mut x = Array1::zeros(n);
        let mut y = Array1::zeros(n);
        x[n - 1] = 1.0;
        y[n - 2] = 1.0;
        let actual =
            approximate_distance_correlation_with_rng(&x, &y, &mut StdRng::seed_from_u64(33));
        let expected = 1.0 / (n - 1) as f64;
        assert!((actual / expected - 1.0).abs() < 2e-12);
        assert_coefficient(
            approximate_distance_correlation_with_rng(&x, &x, &mut StdRng::seed_from_u64(33)),
            1.0,
        );
        assert_eq!(
            approximate_distance_correlation_with_rng(
                &x,
                &Array1::from_elem(n, f64::MAX),
                &mut StdRng::seed_from_u64(33),
            ),
            0.0,
        );
    }
}
