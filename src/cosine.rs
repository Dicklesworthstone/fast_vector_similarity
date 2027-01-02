//! Scale-safe cosine similarity and reusable query preparation for batch search.

use ndarray::{ArrayView1, ArrayViewMut1};
use std::borrow::Cow;

#[derive(Default)]
pub(crate) struct CompensatedSum {
    sum: f64,
    correction: f64,
}

impl CompensatedSum {
    pub(crate) fn add(&mut self, value: f64) {
        // Neumaier summation retains small contributions even when a later
        // opposite-sign product cancels a much larger running sum.
        let next = self.sum + value;
        self.correction += if self.sum.abs() >= value.abs() {
            (self.sum - next) + value
        } else {
            (value - next) + self.sum
        };
        self.sum = next;
    }

    pub(crate) fn total(&self) -> f64 {
        self.sum + self.correction
    }
}

/// Cosine of the angle between two finite, nonzero vectors, in [-1, 1].
///
/// Each vector is independently scaled by its largest absolute component before
/// products are formed. This avoids overflow for finite extremes and preserves
/// vectors whose components are all subnormal. Signed products are accumulated
/// with compensation to limit cancellation. Returns NaN for an empty vector,
/// a zero vector, or any non-finite component. Lengths must be equal.
pub fn cosine_similarity(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len(), "Input vectors must have equal lengths");
    let (Some(x_scale), Some(y_scale)) = (
        finite_scale(x.iter().copied()),
        finite_scale(y.iter().copied()),
    ) else {
        return f64::NAN;
    };
    let mut products = CompensatedSum::default();
    let mut x_squares = CompensatedSum::default();
    let mut y_squares = CompensatedSum::default();
    for (&x, &y) in x.iter().zip(y) {
        let x = x / x_scale;
        let y = y / y_scale;
        products.add(x * y);
        x_squares.add(x * x);
        y_squares.add(y * y);
    }
    (products.total() / x_squares.total().sqrt() / y_squares.total().sqrt()).clamp(-1.0, 1.0)
}

/// Pearson's product-moment correlation of paired observations in [-1, 1].
/// Returns NaN for fewer than two observations, constant vectors, or any
/// non-finite value. Unequal lengths panic. Each vector is translated and
/// scaled before centering, retaining variation near large common offsets.
pub fn pearson_correlation(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len(), "Input vectors must have equal lengths");
    PreparedCosine::centered(ArrayView1::from(x))
        .map_or(f64::NAN, |query| query.score_centered(ArrayView1::from(y)))
}

struct Centering {
    range: crate::FiniteRange,
    mean: f64,
}

impl Centering {
    fn new(values: ArrayView1<'_, f64>) -> Option<Self> {
        if values.len() < 2 || values.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let range = crate::FiniteRange::new(&values);
        if range.width == 0.0 {
            return None;
        }
        let mut sum = CompensatedSum::default();
        for &value in &values {
            sum.add(range.position(value));
        }
        Some(Self { range, mean: sum.total() / values.len() as f64 })
    }

    fn center(&self, value: f64) -> f64 {
        self.range.position(value) - self.mean
    }
}

/// Replace a row with centered, range-scaled coordinates for Pearson scoring.
/// Undefined rows keep their original coordinates and a NaN norm.
pub(crate) fn prepare_centered_in_place(mut values: ArrayViewMut1<'_, f64>) -> f64 {
    let Some(centering) = Centering::new(values.view()) else {
        return f64::NAN;
    };
    let mut squares = CompensatedSum::default();
    for value in &mut values {
        *value = centering.center(*value);
        squares.add(*value * *value);
    }
    squares.total().sqrt()
}

/// Prepare a query once, sharing its scaled coordinates and norm across rows.
/// A candidate is scanned directly in logical order without allocating a copy.
pub(crate) struct PreparedCosine<'a> {
    coordinates: Cow<'a, [f64]>,
    norm: f64,
}

impl<'a> PreparedCosine<'a> {
    pub(crate) fn new(values: impl IntoIterator<Item = f64>) -> Option<Self> {
        let mut coordinates: Vec<f64> = values.into_iter().collect();
        let norm = prepare_in_place(ArrayViewMut1::from(&mut coordinates[..]));
        if !norm.is_finite() {
            return None;
        }
        Some(Self { coordinates: Cow::Owned(coordinates), norm })
    }

    pub(crate) fn centered(values: ArrayView1<'_, f64>) -> Option<Self> {
        let mut coordinates: Vec<_> = values.iter().copied().collect();
        let norm = prepare_centered_in_place(ArrayViewMut1::from(&mut coordinates[..]));
        norm.is_finite().then_some(Self { coordinates: Cow::Owned(coordinates), norm })
    }

    /// Borrow a row already normalized or centered by an index. Noncontiguous
    /// rows need only one logical-order copy; no arithmetic is repeated.
    pub(crate) fn from_prepared(values: ArrayView1<'a, f64>, norm: f64) -> Option<Self> {
        if !norm.is_finite() || norm <= 0.0 {
            return None;
        }
        let coordinates = values.to_slice().map_or_else(
            || Cow::Owned(values.iter().copied().collect()),
            Cow::Borrowed,
        );
        Some(Self { coordinates, norm })
    }

    /// Retain prepared coordinates after their source index is released.
    /// Already owned coordinates move without copying or normalization.
    pub(crate) fn into_owned(self) -> PreparedCosine<'static> {
        PreparedCosine {
            coordinates: Cow::Owned(self.coordinates.into_owned()),
            norm: self.norm,
        }
    }

    /// Borrow the exact prepared coordinates for angular bucket probing.
    pub(crate) fn coordinates(&self) -> ArrayView1<'_, f64> {
        ArrayView1::from(self.coordinates.as_ref())
    }

    pub(crate) fn score_centered(&self, values: ArrayView1<'_, f64>) -> f64 {
        let Some(centering) = Centering::new(values) else {
            return f64::NAN;
        };
        self.score_transformed(values.iter().map(|&value| centering.center(value)))
    }

    pub(crate) fn score<I>(&self, values: I) -> f64
    where
        I: Iterator<Item = f64> + Clone + ExactSizeIterator,
    {
        assert_eq!(self.coordinates.len(), values.len());
        let Some(scale) = finite_scale(values.clone()) else {
            return f64::NAN;
        };
        self.score_transformed(values.map(|value| value / scale))
    }

    fn score_transformed(&self, values: impl Iterator<Item = f64>) -> f64 {
        let mut products = CompensatedSum::default();
        let mut squares = CompensatedSum::default();
        for (&query, candidate) in self.coordinates.iter().zip(values) {
            products.add(query * candidate);
            squares.add(candidate * candidate);
        }
        (products.total() / self.norm / squares.total().sqrt()).clamp(-1.0, 1.0)
    }

    /// Score coordinates already scaled by `prepare_in_place`. Keep the same
    /// product and division order as `score`, so preparing a corpus does not
    /// change exact score ties or the last bits of a result.
    pub(crate) fn score_prepared<I>(&self, values: I, norm: f64) -> f64
    where
        I: Iterator<Item = f64> + ExactSizeIterator,
    {
        assert_eq!(self.coordinates.len(), values.len());
        if !norm.is_finite() || norm <= 0.0 {
            return f64::NAN;
        }
        let mut products = CompensatedSum::default();
        for (&query, candidate) in self.coordinates.iter().zip(values) {
            products.add(query * candidate);
        }
        (products.total() / self.norm / norm).clamp(-1.0, 1.0)
    }

    /// Score a single contiguous prepared row slice without generic iterator dispatch.
    pub(crate) fn score_prepared_slice(&self, values: &[f64], norm: f64) -> f64 {
        assert_eq!(self.coordinates.len(), values.len());
        if !norm.is_finite() || norm <= 0.0 {
            return f64::NAN;
        }
        let mut products = CompensatedSum::default();
        for (&query, &candidate) in self.coordinates.iter().zip(values) {
            products.add(query * candidate);
        }
        (products.total() / self.norm / norm).clamp(-1.0, 1.0)
    }

    /// Score a contiguous range of prepared rows `start..start + out.len()` from a
    /// standard row-major coordinate buffer.
    pub(crate) fn score_prepared_contiguous(
        &self,
        data: &[f64],
        norms: &[f64],
        dims: usize,
        start: usize,
        out: &mut [f64],
    ) {
        assert_eq!(self.coordinates.len(), dims);
        let end = start
            .checked_add(out.len())
            .expect("row range does not overflow");
        assert!(end <= norms.len());
        let required = end
            .checked_mul(dims)
            .expect("contiguous coordinate extent does not overflow");
        assert!(required <= data.len());

        #[cfg(target_arch = "x86_64")]
        if dims > 0 && out.len() >= 4 && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                self.score_prepared_range_avx2(data, norms, dims, start, out);
            }
            return;
        }

        for (offset, slot) in out.iter_mut().enumerate() {
            let row = start + offset;
            let base = row * dims;
            *slot = self.score_prepared_slice(&data[base..base + dims], norms[row]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn score_prepared_range_avx2(
        &self,
        data: &[f64],
        norms: &[f64],
        dims: usize,
        start: usize,
        out: &mut [f64],
    ) {
        let query = self.coordinates.as_ref();
        let mut offset = 0;

        while offset + 4 <= out.len() {
            let row = start + offset;
            let n0 = norms[row];
            let n1 = norms[row + 1];
            let n2 = norms[row + 2];
            let n3 = norms[row + 3];
            if n0.is_finite()
                && n0 > 0.0
                && n1.is_finite()
                && n1 > 0.0
                && n2.is_finite()
                && n2 > 0.0
                && n3.is_finite()
                && n3 > 0.0
            {
                let base = row * dims;
                let dots = neumaier_dot_batch4_avx2(query, &data[base..base + 4 * dims], dims);
                out[offset] = (dots[0] / self.norm / n0).clamp(-1.0, 1.0);
                out[offset + 1] = (dots[1] / self.norm / n1).clamp(-1.0, 1.0);
                out[offset + 2] = (dots[2] / self.norm / n2).clamp(-1.0, 1.0);
                out[offset + 3] = (dots[3] / self.norm / n3).clamp(-1.0, 1.0);
            } else {
                for lane in 0..4 {
                    let r = row + lane;
                    let base = r * dims;
                    out[offset + lane] =
                        self.score_prepared_slice(&data[base..base + dims], norms[r]);
                }
            }
            offset += 4;
        }

        while offset < out.len() {
            let row = start + offset;
            let base = row * dims;
            out[offset] = self.score_prepared_slice(&data[base..base + dims], norms[row]);
            offset += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn neumaier_step_avx2(
    sum: std::arch::x86_64::__m256d,
    corr: std::arch::x86_64::__m256d,
    val: std::arch::x86_64::__m256d,
    neg_zero: std::arch::x86_64::__m256d,
) -> (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d) {
    use std::arch::x86_64::*;
    let next = _mm256_add_pd(sum, val);
    let abs_sum = _mm256_andnot_pd(neg_zero, sum);
    let abs_val = _mm256_andnot_pd(neg_zero, val);
    // Ordered quiet >= matches Rust `sum.abs() >= val.abs()` for every f64 bit pattern.
    let mask = _mm256_cmp_pd::<_CMP_GE_OQ>(abs_sum, abs_val);
    let hi = _mm256_blendv_pd(val, sum, mask);
    let lo = _mm256_blendv_pd(sum, val, mask);
    let delta = _mm256_add_pd(_mm256_sub_pd(hi, next), lo);
    (next, _mm256_add_pd(corr, delta))
}

/// Bit-exact 4-row Neumaier compensated dot product on AVX2.
///
/// Each SIMD lane tracks one row's running sum and Neumaier correction in the
/// exact original coordinate order `0..dims`, without FMA contraction.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn neumaier_dot_batch4_avx2(query: &[f64], rows: &[f64], dims: usize) -> [f64; 4] {
    use std::arch::x86_64::*;
    debug_assert_eq!(query.len(), dims);
    debug_assert_eq!(rows.len(), 4 * dims);

    let q_ptr = query.as_ptr();
    let r0_ptr = rows.as_ptr();
    let r1_ptr = r0_ptr.add(dims);
    let r2_ptr = r1_ptr.add(dims);
    let r3_ptr = r2_ptr.add(dims);

    let neg_zero = _mm256_set1_pd(-0.0);
    let mut sum = _mm256_setzero_pd();
    let mut corr = _mm256_setzero_pd();

    let mut j = 0;
    while j + 4 <= dims {
        let r0 = _mm256_loadu_pd(r0_ptr.add(j));
        let r1 = _mm256_loadu_pd(r1_ptr.add(j));
        let r2 = _mm256_loadu_pd(r2_ptr.add(j));
        let r3 = _mm256_loadu_pd(r3_ptr.add(j));

        let t0 = _mm256_unpacklo_pd(r0, r1);
        let t1 = _mm256_unpackhi_pd(r0, r1);
        let t2 = _mm256_unpacklo_pd(r2, r3);
        let t3 = _mm256_unpackhi_pd(r2, r3);

        let c0 = _mm256_permute2f128_pd::<0x20>(t0, t2);
        let c1 = _mm256_permute2f128_pd::<0x20>(t1, t3);
        let c2 = _mm256_permute2f128_pd::<0x31>(t0, t2);
        let c3 = _mm256_permute2f128_pd::<0x31>(t1, t3);

        let q0 = _mm256_set1_pd(*q_ptr.add(j));
        (sum, corr) = neumaier_step_avx2(sum, corr, _mm256_mul_pd(q0, c0), neg_zero);
        let q1 = _mm256_set1_pd(*q_ptr.add(j + 1));
        (sum, corr) = neumaier_step_avx2(sum, corr, _mm256_mul_pd(q1, c1), neg_zero);
        let q2 = _mm256_set1_pd(*q_ptr.add(j + 2));
        (sum, corr) = neumaier_step_avx2(sum, corr, _mm256_mul_pd(q2, c2), neg_zero);
        let q3 = _mm256_set1_pd(*q_ptr.add(j + 3));
        (sum, corr) = neumaier_step_avx2(sum, corr, _mm256_mul_pd(q3, c3), neg_zero);

        j += 4;
    }

    while j < dims {
        let q = _mm256_set1_pd(*q_ptr.add(j));
        let col = _mm256_set_pd(
            *r3_ptr.add(j),
            *r2_ptr.add(j),
            *r1_ptr.add(j),
            *r0_ptr.add(j),
        );
        (sum, corr) = neumaier_step_avx2(sum, corr, _mm256_mul_pd(q, col), neg_zero);
        j += 1;
    }

    let mut out = [0.0_f64; 4];
    _mm256_storeu_pd(out.as_mut_ptr(), _mm256_add_pd(sum, corr));
    out
}

#[cfg(test)]
mod tests {
    use super::PreparedCosine;

    #[test]
    fn contiguous_batch_guard_rejects_invalid_norm_in_every_lane() {
        let query = PreparedCosine::new([1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        let data = [
            1.0, 2.0, 3.0, 4.0, 5.0,
            2.0, 1.0, 0.5, -1.0, 3.0,
            -1.0, 3.0, 2.0, 1.0, 4.0,
            0.5, -2.0, 1.5, 3.0, -1.0,
        ];
        for bad_lane in 0..4 {
            for bad_norm in [0.0, -0.0, -1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                let mut norms = [1.0; 4];
                norms[bad_lane] = bad_norm;
                let mut out = [0.0; 4];
                query.score_prepared_contiguous(&data, &norms, 5, 0, &mut out);
                for lane in 0..4 {
                    let expected = query
                        .score_prepared_slice(&data[lane * 5..(lane + 1) * 5], norms[lane]);
                    if lane == bad_lane {
                        assert!(
                            out[lane].is_nan(),
                            "lane {bad_lane} norm {bad_norm:?} must produce NaN, got {}",
                            out[lane]
                        );
                    } else {
                        assert_eq!(out[lane].to_bits(), expected.to_bits());
                    }
                }
            }
        }
    }
}

/// Scale a logical row in place and return its compensated norm. Invalid,
/// empty, and zero rows retain their coordinates and get a NaN norm, allowing
/// an index to preserve row positions without a second copy of the corpus.
pub(crate) fn prepare_in_place(mut values: ArrayViewMut1<'_, f64>) -> f64 {
    let Some(scale) = finite_scale(values.iter().copied()) else {
        return f64::NAN;
    };
    let mut squares = CompensatedSum::default();
    for value in values.iter_mut() {
        *value /= scale;
        squares.add(*value * *value);
    }
    squares.total().sqrt()
}

fn finite_scale(values: impl Iterator<Item = f64>) -> Option<f64> {
    let mut scale = 0.0_f64;
    for value in values {
        if !value.is_finite() {
            return None;
        }
        scale = scale.max(value.abs());
    }
    (scale > 0.0).then_some(scale)
}
