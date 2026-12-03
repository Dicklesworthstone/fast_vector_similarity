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
