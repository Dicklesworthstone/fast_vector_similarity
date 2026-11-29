//! Scale-safe cosine similarity and reusable query preparation for batch search.

use ndarray::ArrayViewMut1;

#[derive(Default)]
struct CompensatedSum {
    sum: f64,
    correction: f64,
}

impl CompensatedSum {
    fn add(&mut self, value: f64) {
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

    fn total(&self) -> f64 {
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

/// Prepare a query once, sharing its scaled coordinates and norm across rows.
/// A candidate is scanned directly in logical order without allocating a copy.
pub(crate) struct PreparedCosine {
    coordinates: Vec<f64>,
    norm: f64,
}

impl PreparedCosine {
    pub(crate) fn new(values: impl IntoIterator<Item = f64>) -> Option<Self> {
        let mut coordinates: Vec<f64> = values.into_iter().collect();
        let norm = prepare_in_place(ArrayViewMut1::from(&mut coordinates[..]));
        if !norm.is_finite() {
            return None;
        }
        Some(Self { coordinates, norm })
    }

    pub(crate) fn score<I>(&self, values: I) -> f64
    where
        I: Iterator<Item = f64> + Clone + ExactSizeIterator,
    {
        assert_eq!(self.coordinates.len(), values.len());
        let Some(scale) = finite_scale(values.clone()) else {
            return f64::NAN;
        };
        let mut products = CompensatedSum::default();
        let mut squares = CompensatedSum::default();
        for (&query, value) in self.coordinates.iter().zip(values) {
            let candidate = value / scale;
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
