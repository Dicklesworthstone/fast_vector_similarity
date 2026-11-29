use fast_vector_similarity::{
    jensen_shannon_dependency_measure_with_rng, normalized_mutual_information,
};
use ndarray::{array, s, Array1, ArrayView1};
use rand::{rngs::StdRng, seq::SliceRandom, RngCore, SeedableRng};

const BINS: usize = 20;

// Keep the pre-cache binning contract independent of production FiniteRange.
// This exercises exact boundary placement, including overflowed widths,
// adjacent representable values, subnormals, and logical array order.
fn legacy_labels(values: ArrayView1<'_, f64>) -> Vec<usize> {
    let (mut low, high) = values.iter().fold(
        (f64::INFINITY, f64::NEG_INFINITY),
        |(low, high), &value| (low.min(value), high.max(value)),
    );
    let mut width = high - low;
    let halve = width.is_infinite();
    if halve {
        low *= 0.5;
        width = high * 0.5 - low;
    }
    values.iter().map(|&value| {
        let position = if width == 0.0 {
            0.0
        } else {
            let value = if halve { value * 0.5 } else { value };
            ((value - low) / width).clamp(0.0, 1.0)
        };
        ((position * BINS as f64) as usize).min(BINS - 1)
    }).collect()
}

fn count_entropy(counts: impl Iterator<Item = usize>, n: f64) -> f64 {
    counts.filter_map(|count| {
        if count == 0 { None } else {
            let probability = count as f64 / n;
            Some(-probability * probability.ln())
        }
    }).sum()
}

// Independently enumerate the membership of every contingency cell rather
// than using the production joint-count loop or its prepared marginals.
fn reference_nmi(x: &Array1<f64>, y: &Array1<f64>) -> f64 {
    let x = legacy_labels(x.view());
    let y = legacy_labels(y.view());
    let n = x.len() as f64;
    let h_x = count_entropy((0..BINS).map(|bin| x.iter().filter(|&&x| x == bin).count()), n);
    let h_y = count_entropy((0..BINS).map(|bin| y.iter().filter(|&&y| y == bin).count()), n);
    let h_xy = count_entropy((0..BINS * BINS).map(|cell| {
        x.iter().zip(&y).filter(|&(&x, &y)| x == cell / BINS && y == cell % BINS).count()
    }), n);
    if h_x + h_y == 0.0 {
        f64::NAN
    } else {
        ((h_x + h_y - h_xy) / ((h_x + h_y) / 2.0)).clamp(0.0, 1.0)
    }
}

// Freeze the former nested-vector JSD computation as a compatibility oracle.
// It recomputes both floating marginals on every call, including after the
// shuffle, whereas production now reuses cached probabilities and u8 labels.
fn legacy_js_divergence(x: &[usize], y: &[usize]) -> f64 {
    let n = x.len() as f64;
    let mut joint = vec![vec![0.0; BINS]; BINS];
    let mut x_counts = vec![0.0; BINS];
    let mut y_counts = vec![0.0; BINS];
    for (&x, &y) in x.iter().zip(y) {
        joint[x][y] += 1.0;
        x_counts[x] += 1.0;
        y_counts[y] += 1.0;
    }
    let p_x: Vec<_> = x_counts.iter().map(|&count| count / n).collect();
    let p_y: Vec<_> = y_counts.iter().map(|&count| count / n).collect();
    let joint: Vec<Vec<_>> = joint.iter().map(|row| row.iter().map(|&count| count / n).collect()).collect();
    let mut product = vec![vec![0.0; BINS]; BINS];
    let mut mixture = vec![vec![0.0; BINS]; BINS];
    for i in 0..BINS {
        for j in 0..BINS {
            product[i][j] = p_x[i] * p_y[j];
            mixture[i][j] = 0.5 * (joint[i][j] + product[i][j]);
        }
    }
    let mut kl1 = 0.0;
    let mut kl2 = 0.0;
    for i in 0..BINS {
        for j in 0..BINS {
            if joint[i][j] > 0.0 {
                kl1 += joint[i][j] * (joint[i][j] / mixture[i][j]).ln();
            }
            if product[i][j] > 0.0 {
                kl2 += product[i][j] * (product[i][j] / mixture[i][j]).ln();
            }
        }
    }
    0.5 * (kl1 + kl2) / std::f64::consts::LN_2
}

fn reference_jsd(x: &Array1<f64>, y: &Array1<f64>, rng: &mut StdRng) -> f64 {
    let x = legacy_labels(x.view());
    let mut y = legacy_labels(y.view());
    let observed = legacy_js_divergence(&x, &y);
    y.shuffle(rng);
    let independent = legacy_js_divergence(&x, &y);
    ((observed - independent) / (1.0 - independent)).max(0.0).min(1.0)
}

fn fixtures() -> Vec<(Array1<f64>, Array1<f64>)> {
    let mut fixtures = Vec::new();
    for n in [1, 2, 3, 4, 17, 43, 131, 257, 1_025] {
        let x = Array1::from_iter((0..n).map(|i| ((i * 13 + i * i) % 97) as f64));
        let y = Array1::from_iter((0..n).map(|i| ((i * 17 + i * i * i) % 113) as f64));
        fixtures.push((x.clone(), y.clone()));
        fixtures.push((x.clone(), x));
        fixtures.push((Array1::from_elem(n, -0.0), y));
    }
    fixtures.push((Array1::from_elem(23, 1e300), Array1::from_elem(23, -1e300)));

    let mut boundaries = vec![-0.0, 0.0, 1.0];
    for i in 1..BINS {
        let boundary = i as f64 / BINS as f64;
        boundaries.extend([
            f64::from_bits(boundary.to_bits() - 1), boundary,
            f64::from_bits(boundary.to_bits() + 1),
        ]);
    }
    let x = Array1::from(boundaries);
    let y = Array1::from_shape_fn(x.len(), |i| x[(i * 23 + 11) % x.len()]);
    fixtures.push((x, y));

    for values in [
        Array1::from_iter((0..71).map(f64::from_bits)),
        Array1::from_iter((0..71).map(|i| f64::from_bits(1e300_f64.to_bits() + i))),
        array![-f64::MAX, -f64::MAX / 2.0, -1.0, 0.0, 1.0, f64::MAX / 2.0, f64::MAX],
    ] {
        let y = Array1::from_shape_fn(values.len(), |i| values[(i * 3 + 2) % values.len()]);
        fixtures.push((values, y));
    }
    fixtures
}

fn assert_same(actual: f64, expected: f64, context: &str) {
    if expected.is_nan() {
        assert!(actual.is_nan(), "{context}: expected NaN, got {actual}");
    } else {
        assert_eq!(actual.to_bits(), expected.to_bits(), "{context}: {actual} != {expected}");
    }
}

#[test]
fn scalar_histograms_preserve_exact_scores_and_shuffle_rng_state() {
    for (fixture, (x, y)) in fixtures().into_iter().enumerate() {
        assert_same(normalized_mutual_information(&x, &y), reference_nmi(&x, &y),
                    &format!("NMI fixture {fixture}"));
        for seed in [0, 1, 82, u64::MAX] {
            let mut actual_rng = StdRng::seed_from_u64(seed);
            let mut expected_rng = actual_rng.clone();
            let expected = reference_jsd(&x, &y, &mut expected_rng);
            let actual = jensen_shannon_dependency_measure_with_rng(&x, &y, &mut actual_rng);
            assert_same(actual, expected, &format!("JSD fixture {fixture}, seed {seed}"));
            for _ in 0..8 {
                assert_eq!(actual_rng.next_u64(), expected_rng.next_u64(),
                           "shuffle draw consumption changed for fixture {fixture}, seed {seed}");
            }
        }
    }
}

#[test]
fn logical_views_preserve_pairing_without_reading_padding() {
    let x = Array1::from_iter((0..79).map(|i| ((i * 7 + i * i) % 31) as f64));
    let y = Array1::from_iter((0..79).map(|i| ((i * 11 + i * i) % 23) as f64));
    let mut padded_x = Array1::from_elem(2 * x.len(), f64::NAN);
    let mut padded_y = padded_x.clone();
    for i in 0..x.len() {
        padded_x[2 * i] = x[i];
        padded_y[2 * i] = y[i];
    }
    let strided_x = padded_x.slice_move(s![..;2]);
    let strided_y = padded_y.slice_move(s![..;2]);
    let reverse_x = Array1::from_iter(x.iter().rev().copied()).slice_move(s![..;-1]);
    let reverse_y = Array1::from_iter(y.iter().rev().copied()).slice_move(s![..;-1]);
    let expected_nmi = reference_nmi(&x, &y);
    let expected_jsd = reference_jsd(&x, &y, &mut StdRng::seed_from_u64(1729));
    for (x, y) in [(&strided_x, &y), (&x, &strided_y), (&reverse_x, &reverse_y)] {
        assert_same(normalized_mutual_information(x, y), expected_nmi, "layout NMI");
        assert_same(jensen_shannon_dependency_measure_with_rng(x, y, &mut StdRng::seed_from_u64(1729)),
                    expected_jsd, "layout JSD");
    }
}

#[test]
fn invalid_inputs_leave_the_callers_rng_untouched() {
    for (x, y) in [
        (Array1::zeros(0), Array1::zeros(0)),
        (array![0.0, f64::NAN], array![0.0, 1.0]),
        (array![0.0, 1.0], array![0.0, f64::INFINITY]),
        (array![f64::NEG_INFINITY, 1.0], array![0.0, 1.0]),
    ] {
        let mut rng = StdRng::seed_from_u64(517);
        let mut untouched = rng.clone();
        assert!(normalized_mutual_information(&x, &y).is_nan());
        assert!(jensen_shannon_dependency_measure_with_rng(&x, &y, &mut rng).is_nan());
        assert_eq!(rng.next_u64(), untouched.next_u64());
    }
}

#[test]
fn analytical_contingencies_retain_information_and_constant_conventions() {
    // Four equiprobable categories determine two equiprobable categories:
    // H(X)=ln(4), H(Y)=I(X;Y)=ln(2), so average-entropy NMI is exactly 2/3.
    let x = array![0., 0., 1., 1., 2., 2., 3., 3.];
    let dependent = array![0., 0., 0., 0., 1., 1., 1., 1.];
    let independent = array![0., 1., 0., 1., 0., 1., 0., 1.];
    let constant = Array1::from_elem(8, f64::MAX);
    assert!((normalized_mutual_information(&x, &dependent) - 2.0 / 3.0).abs() < 1e-15);
    assert!(normalized_mutual_information(&x, &independent).abs() < 1e-15);
    assert_eq!(normalized_mutual_information(&x, &constant), 0.0);
    assert!(normalized_mutual_information(&constant, &constant).is_nan());
    for candidate in [&x, &constant] {
        assert_eq!(jensen_shannon_dependency_measure_with_rng(
            &constant, candidate, &mut StdRng::seed_from_u64(72)), 0.0);
    }
}
