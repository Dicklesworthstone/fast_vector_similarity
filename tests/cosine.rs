use fast_vector_similarity::{cosine_similarity, score_similarity, SimilarityMeasure};
use ndarray::{s, Array1};

fn assert_close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 2e-14,
        "expected {expected}, got {actual}"
    );
}

fn ordinary_reference(x: &[f64], y: &[f64]) -> f64 {
    let dot: f64 = x.iter().zip(y).map(|(a, b)| a * b).sum();
    let x_norm = x.iter().map(|value| value * value).sum::<f64>().sqrt();
    let y_norm = y.iter().map(|value| value * value).sum::<f64>().sqrt();
    dot / x_norm / y_norm
}

#[test]
fn agrees_with_independent_dot_product_reference() {
    for n in 1..65 {
        for offset in 0..11 {
            let x: Vec<_> = (0..n).map(|i| ((i * 7 + 3) % 19) as f64 - 9.0).collect();
            let y: Vec<_> = (0..n)
                .map(|i| ((i * i + offset * 3 + 1) % 23) as f64 - 11.0)
                .collect();
            let expected = ordinary_reference(&x, &y);
            let actual = cosine_similarity(&x, &y);
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_close(actual, expected);
                assert_close(cosine_similarity(&y, &x), expected);
                assert!((-1.0..=1.0).contains(&actual));
            }
        }
    }
}

#[test]
fn distinguishes_aligned_opposite_and_orthogonal_directions() {
    assert_close(cosine_similarity(&[3.0, 4.0], &[6.0, 8.0]), 1.0);
    assert_close(cosine_similarity(&[3.0, 4.0], &[-6.0, -8.0]), -1.0);
    assert_close(cosine_similarity(&[3.0, 4.0], &[-4.0, 3.0]), 0.0);
    assert_close(cosine_similarity(&[1.0, 2.0], &[2.0, 1.0]), 0.8);
}

#[test]
fn preserves_independent_extreme_and_subnormal_scales() {
    let x = [1.0, -2.0, 3.0, -4.0];
    let y = [-3.0, 1.0, 4.0, 2.0];
    let expected = ordinary_reference(&x, &y);
    let scales = [f64::from_bits(1), f64::MIN_POSITIVE, 1.0, f64::MAX / 4.0];
    for x_scale in scales {
        for y_scale in scales {
            let scaled_x = x.map(|value| value * x_scale);
            let scaled_y = y.map(|value| value * y_scale);
            assert_close(cosine_similarity(&scaled_x, &scaled_y), expected);
        }
    }
    assert_close(cosine_similarity(&[f64::MAX; 4], &[f64::MAX; 4]), 1.0);
    assert_close(
        cosine_similarity(&[f64::MAX, f64::MAX], &[f64::MAX, -f64::MAX]),
        0.0,
    );
}

#[test]
fn compensated_products_retain_small_residual_after_cancellation() {
    let x = [1e16, 1.0, -1e16];
    let actual = cosine_similarity(&x, &[1.0, 1.0, 1.0]);
    let expected = 1e-16 / 6.0_f64.sqrt();
    assert!(actual > 0.0);
    assert!((actual / expected - 1.0).abs() < 1e-14);
}

#[test]
fn undefined_vectors_return_nan_and_lengths_are_checked() {
    assert!(cosine_similarity(&[], &[]).is_nan());
    for zero in [[0.0, 0.0, 0.0], [-0.0, 0.0, -0.0]] {
        assert!(cosine_similarity(&zero, &[1.0, 2.0, 3.0]).is_nan());
        assert!(cosine_similarity(&[1.0, 2.0, 3.0], &zero).is_nan());
    }
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for index in 0..3 {
            let mut values = [1.0, 2.0, 3.0];
            values[index] = invalid;
            assert!(cosine_similarity(&values, &[1.0, 2.0, 3.0]).is_nan());
            assert!(cosine_similarity(&[1.0, 2.0, 3.0], &values).is_nan());
        }
    }
    assert!(std::panic::catch_unwind(|| cosine_similarity(&[], &[1.0])).is_err());
}

#[test]
fn typed_dispatch_preserves_logical_strides() {
    let x_values = [1.0, -2.0, 3.0, -4.0, 2.0];
    let y_values = [2.0, 1.0, 0.0, 4.0, -3.0];
    let expected = ordinary_reference(&x_values, &y_values);
    let x = Array1::from_iter(x_values.iter().flat_map(|value| [*value, f64::NAN]))
        .slice_move(s![..;2]);
    let y = Array1::from_iter(y_values.iter().rev().copied()).slice_move(s![..;-1]);
    assert_close(
        score_similarity(&x, &y, SimilarityMeasure::CosineSimilarity, Some(17)),
        expected,
    );
}
