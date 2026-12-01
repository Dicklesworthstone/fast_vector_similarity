//! Full-data biased distance correlation in O(n log n) time and O(n) storage.
//!
//! Sorted prefix distances give every row sum of an absolute-distance matrix.
//! A weighted Fenwick sweep gives the mixed raw distance moment without forming
//! either matrix. Two-component floating-point arithmetic protects the final
//! centered moments from cancellation, including near-independent samples and
//! a large population with only a few outliers. No observations are sampled.

use ndarray::ArrayView1;
use std::borrow::Cow;
use std::ops::{Add, AddAssign, Mul, Sub};

/// A normalized high/low pair, keeping the rounding residual of sums and
/// products. This is extra working precision, not arbitrary-precision arithmetic.
#[derive(Clone, Copy, Default)]
struct Wide {
    high: f64,
    low: f64,
}

impl Wide {
    fn from(value: f64) -> Self {
        Self { high: value, low: 0.0 }
    }

    fn sum(a: f64, b: f64) -> Self {
        // Error-free two-sum, without an assumption about operand magnitudes.
        let high = a + b;
        let virtual_b = high - a;
        let low = (a - (high - virtual_b)) + (b - virtual_b);
        Self { high, low }
    }

    fn product(a: f64, b: f64) -> Self {
        let high = a * b;
        Self { high, low: a.mul_add(b, -high) }
    }

    fn scale(self, factor: f64) -> Self {
        let product = Self::product(self.high, factor);
        Self::sum(product.high, product.low + self.low * factor)
    }

    fn divide(self, denominator: f64) -> Self {
        let high = self.high / denominator;
        let remainder = self - Self::product(high, denominator);
        Self::sum(high, remainder.total() / denominator)
    }

    fn total(self) -> f64 {
        self.high + self.low
    }
}

impl Add for Wide {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        let high = Self::sum(self.high, other.high);
        let low = Self::sum(self.low, other.low);
        let combined = Self::sum(high.high, high.low + low.high);
        Self::sum(combined.high, combined.low + low.low)
    }
}

impl AddAssign for Wide {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl Sub for Wide {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self + Self { high: -other.high, low: -other.low }
    }
}

impl Mul for Wide {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        let product = Self::product(self.high, other.high);
        let cross = self.high * other.low + self.low * other.high;
        let combined = Self::sum(product.high, product.low + cross);
        Self::sum(combined.high, combined.low + self.low * other.low)
    }
}

/// Aggregates of already visited observations, optionally restricted by y rank.
#[derive(Clone, Copy, Default)]
struct Moments {
    count: usize,
    x: Wide,
    y: Wide,
    xy: Wide,
}

impl Moments {
    fn repeated(x: f64, y: f64, count: usize) -> Self {
        let weight = count as f64;
        Self {
            count,
            x: Wide::product(x, weight),
            y: Wide::product(y, weight),
            xy: Wide::product(x, y).scale(weight),
        }
    }

    // Sum (x - previous_x) * (y - previous_y), before taking y's absolute
    // value. Every previously inserted x is strictly less than the current x.
    fn signed_distances(self, x: f64, y: f64) -> Wide {
        Wide::product(x, y).scale(self.count as f64)
            - self.x.scale(y)
            - self.y.scale(x)
            + self.xy
    }
}

impl AddAssign for Moments {
    fn add_assign(&mut self, other: Self) {
        self.count += other.count;
        self.x += other.x;
        self.y += other.y;
        self.xy += other.xy;
    }
}

struct Fenwick {
    nodes: Vec<Moments>,
}

impl Fenwick {
    fn new(ranks: usize) -> Self {
        Self { nodes: vec![Moments::default(); ranks + 1] }
    }

    /// Aggregate ranks strictly below the zero-based end rank.
    fn prefix(&self, mut end: usize) -> Moments {
        let mut result = Moments::default();
        while end > 0 {
            result += self.nodes[end];
            end &= end - 1;
        }
        result
    }

    fn insert(&mut self, rank: usize, moments: Moments) {
        let mut index = rank + 1;
        while index < self.nodes.len() {
            self.nodes[index] += moments;
            index += index & index.wrapping_neg();
        }
    }
}

/// Sum of absolute distances from each observation to all observations.
/// Walking gaps avoids subtracting two large prefix sums for nearly tied data.
fn distance_rows(values: &[f64], order: &[usize]) -> Vec<Wide> {
    let n = values.len();
    let mut rows = vec![Wide::default(); n];
    let mut left = Wide::default();
    for rank in 1..n {
        let gap = Wide::from(values[order[rank]]) - Wide::from(values[order[rank - 1]]);
        left += gap.scale(rank as f64);
        rows[order[rank]] = left;
    }
    let mut right = Wide::default();
    for rank in (0..n.saturating_sub(1)).rev() {
        let gap = Wide::from(values[order[rank + 1]]) - Wide::from(values[order[rank]]);
        right += gap.scale((n - rank - 1) as f64);
        rows[order[rank]] += right;
    }
    rows
}

/// Sum of all squared raw distances, including both matrix triangles.
fn squared_distances(values: &[f64]) -> Wide {
    let mut sum = Wide::default();
    let mut squares = Wide::default();
    for &value in values {
        sum += Wide::from(value);
        squares += Wide::product(value, value);
    }
    (squares.scale(values.len() as f64) - sum * sum).scale(2.0)
}

/// Sum |x_i - x_j| |y_i - y_j| over both triangles of the raw matrices.
fn mixed_distances(x: &[f64], y: &[f64], order: &[usize], ranks: &[usize], rank_count: usize) -> Wide {
    let mut tree = Fenwick::new(rank_count);
    let mut all = Moments::default();
    let mut mixed = Wide::default();
    let mut start = 0;
    while start < order.len() {
        let current_x = x[order[start]];
        let mut end = start + 1;
        while end < order.len() && x[order[end]] == current_x {
            end += 1;
        }

        // Equal-x observations contribute zero to each other. Query the whole
        // group before inserting it. Identical pairs are evaluated just once.
        let mut group = start;
        while group < end {
            let index = order[group];
            let mut next = group + 1;
            while next < end && y[order[next]] == y[index] {
                next += 1;
            }
            let below = tree.prefix(ranks[index]);
            // Below y the signed distance is positive; above y it is negative.
            // Equal-y distances are zero and may remain in the all aggregate.
            let previous = below.signed_distances(current_x, y[index]).scale(2.0)
                - all.signed_distances(current_x, y[index]);
            mixed += previous.scale((next - group) as f64);
            group = next;
        }

        let mut group = start;
        while group < end {
            let index = order[group];
            let mut next = group + 1;
            while next < end && y[order[next]] == y[index] {
                next += 1;
            }
            let moments = Moments::repeated(current_x, y[index], next - group);
            tree.insert(ranks[index], moments);
            all += moments;
            group = next;
        }
        start = end;
    }
    mixed.scale(2.0)
}

/// The parts of double centering that depend on just one marginal. Keeping the
/// rows in observation order preserves the original high/low reduction order.
struct Marginal {
    order: Vec<usize>,
    ties: Vec<(usize, usize)>,
    rows: Vec<Wide>,
    mean: Wide,
    variance: f64,
}

impl Marginal {
    /// Values must be finite, nonempty, and already normalized to [0, 1].
    /// Constants need no marginal workspace and have a defined score of zero.
    fn new(values: &[f64], record_ties: bool) -> Option<Self> {
        if values.iter().all(|&value| value == values[0]) {
            return None;
        }
        let n = values.len();
        let mut order: Vec<_> = (0..n).collect();
        order.sort_unstable_by(|&a, &b| values[a].partial_cmp(&values[b]).unwrap());
        let mut ties = Vec::new();
        // Only the query needs tie ranges for pair-dependent refinement. A
        // candidate uses this order for rank compression and needs no ranges.
        if record_ties {
            let mut start = 0;
            while start < n {
                let mut end = start + 1;
                while end < n && values[order[end]] == values[order[start]] {
                    end += 1;
                }
                if end > start + 1 {
                    ties.push((start, end));
                }
                start = end;
            }
        }
        Some(Self::from_order(values, order, ties))
    }

    fn from_order(values: &[f64], order: Vec<usize>, ties: Vec<(usize, usize)>) -> Self {
        let rows = distance_rows(values, &order);
        let raw_squared = squared_distances(values);
        let mut total = Wide::default();
        let mut rows_squared = Wide::default();
        for &row in &rows {
            total += row;
            rows_squared += row * row;
        }
        let count = values.len() as f64;
        let mean = total.divide(count);
        let variance =
            (raw_squared - rows_squared.divide(count).scale(2.0) + mean * mean).total();
        Self { order, ties, rows, mean, variance }
    }
}

/// Owned finite coordinates with reusable normalization and marginal preparation.
/// Immutable preparations can be shared by workers and retained for a bounded
/// input block. Single-query searches still prepare candidates one at a time.
pub(crate) struct PreparedDistanceCorrelation {
    values: Vec<f64>,
    marginal: Option<Marginal>,
}

impl PreparedDistanceCorrelation {
    pub(crate) fn new(values: ArrayView1<'_, f64>) -> Option<Self> {
        let values = normalized_values(values)?;
        let marginal = Marginal::new(&values, true);
        Some(Self { values, marginal })
    }

    pub(crate) fn is_constant(&self) -> bool { self.marginal.is_none() }

    /// Reuse both finite marginals without changing the pair-dependent sweep
    /// or its floating-point reduction order. A prepared constant has a valid
    /// zero score; invalid/empty rows never produce a preparation in the first
    /// place and must remain undefined in the caller.
    pub(crate) fn score_prepared(&self, candidate: &Self) -> f64 {
        assert_eq!(self.values.len(), candidate.values.len());
        match (&self.marginal, &candidate.marginal) {
            (Some(query), Some(other)) => {
                correlation_prepared(&self.values, query, &candidate.values, other)
            }
            _ => 0.0,
        }
    }

    /// Prepare only the raw candidate, then evaluate the pair-dependent mixed
    /// moment. The complete candidate is validated even for a constant query.
    pub(crate) fn score(&self, candidate: ArrayView1<'_, f64>) -> f64 {
        assert_eq!(self.values.len(), candidate.len());
        let Some(query_marginal) = &self.marginal else {
            return if candidate.iter().all(|value| value.is_finite()) {
                0.0
            } else {
                f64::NAN
            };
        };
        let Some(candidate) = normalized_values(candidate) else {
            return f64::NAN;
        };
        let Some(candidate_marginal) = Marginal::new(&candidate, false) else {
            return 0.0;
        };
        correlation_prepared(
            &self.values,
            query_marginal,
            &candidate,
            &candidate_marginal,
        )
    }
}

fn normalized_values(values: ArrayView1<'_, f64>) -> Option<Vec<f64>> {
    if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let range = crate::FiniteRange::new(&values);
    Some(values.iter().map(|&value| range.position(value)).collect())
}

fn correlation_prepared(x: &[f64], marginal_x: &Marginal, y: &[f64], marginal_y: &Marginal) -> f64 {
    // The dominance sweep needs lexicographic (x, y) order. Its x order is
    // reusable; only the y order inside an x tie depends on this candidate.
    // With no x ties, borrow the saved ordering without copying or sorting.
    let mut order_x = Cow::Borrowed(marginal_x.order.as_slice());
    if !marginal_x.ties.is_empty() {
        let order = order_x.to_mut();
        for &(start, end) in &marginal_x.ties {
            order[start..end].sort_unstable_by(|&a, &b| y[a].partial_cmp(&y[b]).unwrap());
        }
    }

    let mut ranks = vec![0; y.len()];
    let mut rank = 0;
    for position in 1..y.len() {
        let current = marginal_y.order[position];
        if y[current] != y[marginal_y.order[position - 1]] {
            rank += 1;
        }
        ranks[current] = rank;
    }
    let raw_xy = mixed_distances(x, y, &order_x, &ranks, rank + 1);
    let mut rows_xy = Wide::default();
    for (&a, &b) in marginal_x.rows.iter().zip(&marginal_y.rows) {
        rows_xy += a * b;
    }

    // For symmetric raw distance matrices a and b, double centering gives:
    // sum(A_ij B_ij) = sum(a_ij b_ij) - 2/n sum(a_i. b_i.) + a_.. b_../n².
    // Retain the high/low residuals until after these cancelling operations.
    let covariance = (raw_xy - rows_xy.divide(x.len() as f64).scale(2.0)
        + marginal_x.mean * marginal_y.mean).total();
    if marginal_x.variance <= 0.0 || marginal_y.variance <= 0.0 {
        return 0.0;
    }
    (covariance / marginal_x.variance.sqrt() / marginal_y.variance.sqrt())
        .clamp(0.0, 1.0)
        .sqrt()
}

/// The caller validates equal-length finite inputs and independently normalizes
/// each coordinate to [0, 1]. Constants and singleton samples have score zero.
/// This shares the prepared-query kernel without copying normalized slices.
pub(crate) fn correlation(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    if x.is_empty() {
        return f64::NAN;
    }
    if x.iter().all(|&value| value == x[0]) || y.iter().all(|&value| value == y[0]) {
        return 0.0;
    }
    // One-off scalar/sampled calls have no saved query to reuse. Keep their
    // original single lexicographic sort instead of first sorting by x and
    // then re-sorting its ties by y. No further tie refinement is needed.
    let mut order_x: Vec<_> = (0..x.len()).collect();
    order_x.sort_unstable_by(|&a, &b| {
        x[a].partial_cmp(&x[b]).unwrap()
            .then_with(|| y[a].partial_cmp(&y[b]).unwrap())
    });
    let marginal_x = Marginal::from_order(x, order_x, Vec::new());
    let marginal_y = Marginal::new(y, false).expect("nonconstant input was checked");
    correlation_prepared(x, &marginal_x, y, &marginal_y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    // Pin the pre-cache calculation, including its joint (x, y) sort and the
    // interleaved observation-order accumulations. An independent dense oracle
    // tests the statistic elsewhere; this catches last-bit changes caused by
    // moving marginal arithmetic outside the candidate loop.
    fn original_correlation(x: &[f64], y: &[f64]) -> f64 {
        let n = x.len();
        if x.iter().all(|&value| value == x[0]) || y.iter().all(|&value| value == y[0]) {
            return 0.0;
        }
        let mut order_x: Vec<_> = (0..n).collect();
        order_x.sort_unstable_by(|&a, &b| {
            x[a].partial_cmp(&x[b]).unwrap()
                .then_with(|| y[a].partial_cmp(&y[b]).unwrap())
        });
        let rows_x = distance_rows(x, &order_x);
        let mut order_y: Vec<_> = (0..n).collect();
        order_y.sort_unstable_by(|&a, &b| y[a].partial_cmp(&y[b]).unwrap());
        let rows_y = distance_rows(y, &order_y);
        let mut ranks = vec![0; n];
        let mut rank = 0;
        for position in 1..n {
            if y[order_y[position]] != y[order_y[position - 1]] {
                rank += 1;
            }
            ranks[order_y[position]] = rank;
        }
        let raw_xy = mixed_distances(x, y, &order_x, &ranks, rank + 1);
        let raw_xx = squared_distances(x);
        let raw_yy = squared_distances(y);
        let mut total_x = Wide::default();
        let mut total_y = Wide::default();
        let mut rows_xy = Wide::default();
        let mut rows_xx = Wide::default();
        let mut rows_yy = Wide::default();
        for (&a, &b) in rows_x.iter().zip(&rows_y) {
            total_x += a;
            total_y += b;
            rows_xy += a * b;
            rows_xx += a * a;
            rows_yy += b * b;
        }
        let count = n as f64;
        let mean_x = total_x.divide(count);
        let mean_y = total_y.divide(count);
        let covariance = (raw_xy - rows_xy.divide(count).scale(2.0) + mean_x * mean_y).total();
        let variance_x = (raw_xx - rows_xx.divide(count).scale(2.0) + mean_x * mean_x).total();
        let variance_y = (raw_yy - rows_yy.divide(count).scale(2.0) + mean_y * mean_y).total();
        if variance_x <= 0.0 || variance_y <= 0.0 {
            return 0.0;
        }
        (covariance / variance_x.sqrt() / variance_y.sqrt()).clamp(0.0, 1.0).sqrt()
    }

    #[test]
    fn cached_marginals_preserve_original_floating_point_scores() {
        let mut state = 0x4e21_c9b8_073a_6d5f_u64;
        let mut random = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        for n in [2, 5, 17, 64, 257, 1001, 4096] {
            for shape in 0..5 {
                let mut x: Vec<_> = (0..n).map(|_| random()).collect();
                let mut y: Vec<_> = (0..n).map(|_| random()).collect();
                for values in [&mut x, &mut y] {
                    for value in values.iter_mut() {
                        *value = match shape {
                            1 => (*value * 5.0).floor() / 4.0,
                            2 => *value * 1e-300,
                            3 => 1.0 - *value * 1e-14,
                            4 => if *value < 0.5 { -0.0 } else { 0.0 },
                            _ => *value,
                        };
                    }
                    values[0] = 0.0;
                    values[n - 1] = 1.0;
                }
                y.rotate_left(n / 2);
                let original = original_correlation(&x, &y);
                assert_eq!(correlation(&x, &y).to_bits(), original.to_bits(), "n={n}, shape={shape}");
                let x_array = Array1::from(x);
                let y_array = Array1::from(y);
                let query = PreparedDistanceCorrelation::new(x_array.view()).unwrap();
                let candidate = PreparedDistanceCorrelation::new(y_array.view()).unwrap();
                assert_eq!(query.score(y_array.view()).to_bits(), original.to_bits(), "n={n}, shape={shape}");
                assert_eq!(query.score_prepared(&candidate).to_bits(), original.to_bits(), "prepared n={n}, shape={shape}");
                // Repeated candidate comparisons must not mutate the query's
                // saved ordering when different y values break its x ties.
                assert_eq!(query.score(x_array.view()).to_bits(), original_correlation(x_array.as_slice().unwrap(), x_array.as_slice().unwrap()).to_bits());
                assert_eq!(query.score(y_array.view()).to_bits(), original.to_bits());
                assert_eq!(query.score_prepared(&candidate).to_bits(), original.to_bits());
            }
        }
    }

    #[test]
    fn constant_preparation_still_validates_every_candidate_coordinate() {
        let constant = Array1::from_elem(4097, f64::MAX);
        let query = PreparedDistanceCorrelation::new(constant.view()).unwrap();
        let mut candidate = Array1::from_iter((0..4097).map(|i| i as f64));
        assert_eq!(query.score(candidate.view()), 0.0);
        let prepared_candidate = PreparedDistanceCorrelation::new(candidate.view()).unwrap();
        assert!(query.is_constant());
        assert!(!prepared_candidate.is_constant());
        assert_eq!(query.score_prepared(&prepared_candidate).to_bits(), 0.0_f64.to_bits());
        assert_eq!(prepared_candidate.score_prepared(&query).to_bits(), 0.0_f64.to_bits());
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            candidate[4096] = invalid;
            assert!(query.score(candidate.view()).is_nan());
            assert!(PreparedDistanceCorrelation::new(candidate.view()).is_none());
        }
        assert!(PreparedDistanceCorrelation::new(Array1::zeros(0).view()).is_none());
    }
}
