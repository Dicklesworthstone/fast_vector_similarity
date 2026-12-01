//! Shared Spearman scoring with reusable centered average ranks.

use ndarray::{ArrayView1, ArrayViewMut1};
use std::borrow::Cow;

/// Score already-computed average ranks without allocating centered copies.
/// Callers validate the original observations before ranking. Each subtraction,
/// accumulation, square root, and division follows the prepared scalar path,
/// preserving its exact scores and undefined-constant convention.
pub(crate) fn correlation_from_average_ranks(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    if x.len() < 2 {
        return f64::NAN;
    }
    let mean_rank = (x.len() as f64 + 1.0) / 2.0;
    let mut variance_x = 0.0;
    let mut variance_y = 0.0;
    let mut covariance = 0.0;
    for (&x, &y) in x.iter().zip(y) {
        let x = x - mean_rank;
        let y = y - mean_rank;
        variance_x += x * x;
        variance_y += y * y;
        covariance += x * y;
    }
    if variance_x == 0.0 || variance_y == 0.0 {
        return f64::NAN;
    }
    (covariance / variance_x.sqrt() / variance_y.sqrt()).clamp(-1.0, 1.0)
}

/// Compute Pearson correlation of average ranks using the same preparation and
/// dot-product kernel as raw batch search and prepared indexes.
pub(crate) fn correlation(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    let Some(query) = PreparedSpearman::new(x.iter().copied()) else {
        return f64::NAN;
    };
    query.score(y.iter().copied())
}

/// Centered average ranks and their norm for one finite, nonconstant vector.
/// Ranking is performed once; comparisons against prepared rows are linear
/// scans with no ranking, coordinate copying, or candidate allocation.
pub(crate) struct PreparedSpearman<'a> {
    ranks: Cow<'a, [f64]>,
    norm: f64,
}

impl<'a> PreparedSpearman<'a> {
    pub(crate) fn new<I>(values: I) -> Option<Self>
    where
        I: Iterator<Item = f64> + Clone + ExactSizeIterator,
    {
        if values.len() < 2 || values.clone().any(|value| !value.is_finite()) {
            return None;
        }
        let mean_rank = (values.len() as f64 + 1.0) / 2.0;
        let mut ranks = crate::average_rank_from_iter(values);
        let mut variance = 0.0;
        for rank in &mut ranks {
            *rank -= mean_rank;
            variance += *rank * *rank;
        }
        if variance == 0.0 {
            return None;
        }
        Some(Self {
            ranks: Cow::Owned(ranks),
            norm: variance.sqrt(),
        })
    }

    /// Reuse centered average ranks and their stored norm as a query. Borrow
    /// standard rows and copy at most one logical row for strided layouts.
    pub(crate) fn from_prepared(values: ArrayView1<'a, f64>, norm: f64) -> Option<Self> {
        if !norm.is_finite() || norm <= 0.0 {
            return None;
        }
        let ranks = values.to_slice().map_or_else(
            || Cow::Owned(values.iter().copied().collect()),
            Cow::Borrowed,
        );
        Some(Self { ranks, norm })
    }

    /// Retain centered ranks after their source index is released, without
    /// ranking or centering again. Already owned ranks move without copying.
    pub(crate) fn into_owned(self) -> PreparedSpearman<'static> {
        PreparedSpearman {
            ranks: Cow::Owned(self.ranks.into_owned()),
            norm: self.norm,
        }
    }

    /// Rank a raw candidate once without copying its original coordinates.
    pub(crate) fn score<I>(&self, values: I) -> f64
    where
        I: Iterator<Item = f64> + Clone + ExactSizeIterator,
    {
        assert_eq!(self.ranks.len(), values.len());
        let Some(candidate) = Self::new(values) else {
            return f64::NAN;
        };
        self.score_prepared(candidate.ranks.iter().copied(), candidate.norm)
    }

    /// Score centered ranks produced by `prepare_in_place`. The coordinate,
    /// product, accumulation, and division order match the scalar API exactly;
    /// preparing a corpus must not change last bits or exact ranking ties.
    pub(crate) fn score_prepared<I>(&self, ranks: I, norm: f64) -> f64
    where
        I: Iterator<Item = f64> + ExactSizeIterator,
    {
        assert_eq!(self.ranks.len(), ranks.len());
        if !norm.is_finite() || norm <= 0.0 {
            return f64::NAN;
        }
        let mut covariance = 0.0;
        for (&query, candidate) in self.ranks.iter().zip(ranks) {
            covariance += query * candidate;
        }
        (covariance / self.norm / norm).clamp(-1.0, 1.0)
    }
}

/// Replace a logical row with its centered average ranks and return the norm.
/// Undefined rows keep their coordinates and receive a NaN norm, preserving
/// original row indices without retaining a second raw copy of the corpus.
pub(crate) fn prepare_in_place(mut values: ArrayViewMut1<'_, f64>) -> f64 {
    let Some(prepared) = PreparedSpearman::new(values.iter().copied()) else {
        return f64::NAN;
    };
    for (value, &rank) in values.iter_mut().zip(prepared.ranks.iter()) {
        *value = rank;
    }
    prepared.norm
}
