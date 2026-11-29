//! Full-data biased distance correlation in O(n log n) time and O(n) storage.
//!
//! Sorted prefix distances give every row sum of an absolute-distance matrix.
//! A weighted Fenwick sweep gives the mixed raw distance moment without forming
//! either matrix. Two-component floating-point arithmetic protects the final
//! centered moments from cancellation, including near-independent samples and
//! a large population with only a few outliers. No observations are sampled.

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

/// The caller validates equal-length finite inputs and independently normalizes
/// each coordinate to [0, 1]. Constants and singleton samples have score zero.
pub(crate) fn correlation(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    let n = x.len();
    if n == 0 {
        return f64::NAN;
    }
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
    drop(order_y);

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

    // For symmetric raw distance matrices a and b, double centering gives:
    // sum(A_ij B_ij) = sum(a_ij b_ij) - 2/n sum(a_i. b_i.) + a_.. b_../n².
    // Retain the high/low residuals until after these cancelling operations.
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
