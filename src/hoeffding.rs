//! Joint midranks for Hoeffding's D, using an O(n log n) dominance-count sweep.

use ndarray::{Array1, ArrayView1, ArrayViewMut1};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::TryReserveError;

/// Average ranks for one finite vector with at least five observations.
///
/// An owned query is ranked once. A prepared corpus row can instead be borrowed
/// directly; strided query rows copy only their logical ranks. Unlike Spearman,
/// a constant row is valid for the existing Hoeffding statistic.
pub(crate) struct PreparedHoeffding<'a> {
    ranks: Cow<'a, [f64]>,
}

impl<'a> PreparedHoeffding<'a> {
    pub(crate) fn new<I>(values: I) -> Option<Self>
    where
        I: Iterator<Item = f64> + Clone + ExactSizeIterator,
    {
        if values.len() < 5 || values.clone().any(|value| !value.is_finite()) {
            return None;
        }
        Some(Self {
            ranks: Cow::Owned(crate::average_rank_from_iter(values)),
        })
    }

    /// Reuse ranks already validated during construction or snapshot loading.
    pub(crate) fn from_prepared(values: ArrayView1<'a, f64>, valid: bool) -> Option<Self> {
        if !valid || values.len() < 5 {
            return None;
        }
        let ranks = values.to_slice().map_or_else(
            || Cow::Owned(values.iter().copied().collect()),
            Cow::Borrowed,
        );
        Some(Self { ranks })
    }

    /// Retain average ranks independently of their source index. Copy borrowed
    /// ranks once; already owned ranks move without copying or re-ranking.
    pub(crate) fn into_owned(self) -> PreparedHoeffding<'static> {
        PreparedHoeffding { ranks: Cow::Owned(self.ranks.into_owned()) }
    }

    /// Rank one raw candidate without first copying its coordinates.
    pub(crate) fn score(&self, values: ArrayView1<'_, f64>) -> f64 {
        assert_eq!(self.ranks.len(), values.len());
        let Some(candidate) = Self::new(values.iter().copied()) else {
            return f64::NAN;
        };
        self.score_prepared(ArrayView1::from(candidate.ranks.as_ref()), true)
    }

    /// Score a prepared row without ranking or copying the candidate ranks.
    /// Joint dominance counts still require O(n log n) time and O(n) scratch.
    pub(crate) fn score_prepared(&self, ranks: ArrayView1<'_, f64>, valid: bool) -> f64 {
        assert_eq!(self.ranks.len(), ranks.len());
        if !valid {
            return f64::NAN;
        }
        score_from_rank_views(ArrayView1::from(self.ranks.as_ref()), ranks)
    }
}

/// Replace a valid row with its average ranks in logical observation order.
/// Undefined rows keep their coordinates and receive a false validity flag.
/// This preserves row identities without retaining a second raw corpus.
pub(crate) fn prepare_in_place(mut values: ArrayViewMut1<'_, f64>) -> bool {
    let Some(prepared) = PreparedHoeffding::new(values.iter().copied()) else {
        return false;
    };
    for (value, &rank) in values.iter_mut().zip(prepared.ranks.iter()) {
        *value = rank;
    }
    true
}

/// Check a stored row is exactly a possible set of average ranks.
///
/// Merely checking [1, n] would admit malformed tie groups. Count each rank's
/// integer part, check the implied group midpoints, and then check every rank
/// against its group's midpoint. Distinct legitimate groups never share an
/// integer part. This validation is O(n) and does not sort the row again.
pub(crate) fn valid_average_ranks(ranks: ArrayView1<'_, f64>) -> Result<bool, TryReserveError> {
    let n = ranks.len();
    if n < 5 {
        return Ok(false);
    }
    let mut groups = Vec::new();
    groups.try_reserve_exact(n + 1)?;
    groups.resize(n + 1, 0_usize);
    for &rank in ranks {
        if !rank.is_finite() || rank < 1.0 || rank > n as f64 || rank * 2.0 != (rank * 2.0).trunc() {
            return Ok(false);
        }
        groups[rank as usize] += 1;
    }
    let mut lower = 0;
    for (integer_rank, group) in groups.iter_mut().enumerate().skip(1) {
        let count = *group;
        if count == 0 {
            continue;
        }
        let expected = lower as f64 + (count as f64 + 1.0) / 2.0;
        if expected as usize != integer_rank {
            return Ok(false);
        }
        // Only the half-integer bit remains to be checked. Reuse the count
        // allocation: odd group size means an integer rank, even means .5.
        *group = count % 2;
        lower += count;
    }
    Ok(ranks.iter().all(|&rank| {
        let integer_rank = rank as usize;
        rank == integer_rank as f64 + if groups[integer_rank] == 0 { 0.5 } else { 0.0 }
    }))
}

/// Evaluate Hoeffding's D from validated average ranks in observation order.
pub(crate) fn score_from_ranks(r: &Array1<f64>, s: &Array1<f64>) -> f64 {
    score_from_rank_views(r.view(), s.view())
}

/// View form used by prepared queries and corpora. The arithmetic and ndarray
/// reduction order are the same as the scalar path, including exact ties.
fn score_from_rank_views(r: ArrayView1<'_, f64>, s: ArrayView1<'_, f64>) -> f64 {
    assert_eq!(r.len(), s.len());
    if r.len() < 5 {
        return f64::NAN;
    }
    let q = joint_rank_views(r, s, |_, _, _, _| {});
    hoeffding_from_joint_ranks(r, s, q)
}

/// Compute both rank statistics with one dominance sweep. For a group of
/// identical (x, y) pairs the tree already counts all earlier, lower-x
/// observations whose y is lower, equal or higher. Those are respectively
/// concordant, tied in y, and discordant for Kendall's tau-b.
pub(crate) fn hoeffding_and_kendall(r: &Array1<f64>, s: &Array1<f64>) -> (f64, f64) {
    let total = crate::pair_count(r.len());
    let mut concordant = 0u128;
    let mut discordant = 0u128;
    let mut untied_x = 0u128;
    let mut ties_y = 0u128;
    let q = joint_rank_views(r.view(), s.view(), |lower_x, lower, equal, count| {
        let multiplicity = count as u128;
        untied_x += lower_x as u128 * multiplicity;
        // Include ties with lower-x observations and ties within this joint group.
        ties_y += equal as u128 * multiplicity + crate::pair_count(count);
        concordant += lower as u128 * multiplicity;
        discordant += (lower_x - lower - equal) as u128 * multiplicity;
    });
    let kendall = crate::kendall::tau_from_counts(concordant, discordant, untied_x, total - ties_y);
    let hoeffding = if r.len() < 5 {
        f64::NAN
    } else {
        hoeffding_from_joint_ranks(r.view(), s.view(), q)
    };
    (hoeffding, kendall)
}

fn hoeffding_from_joint_ranks(
    r: ArrayView1<'_, f64>,
    s: ArrayView1<'_, f64>,
    mut q: Array1<f64>,
) -> f64 {
    let n = r.len() as f64;
    // Match the f64 Iterator::sum identity, including its sign for zero terms.
    let mut d2 = -0.0;
    let mut d3 = -0.0;
    for ((&r, &s), q) in r.iter().zip(s.iter()).zip(q.iter_mut()) {
        let r_minus = r - 1.0;
        let s_minus = s - 1.0;
        let q_minus = *q - 1.0;
        d2 += (r_minus * (r_minus - 1.0)) * (s_minus * (s_minus - 1.0));
        d3 += ((r - 2.0) * (s - 2.0)) * q_minus;
        *q = q_minus * (q_minus - 1.0);
    }
    // Reuse the joint ranks for D1 and preserve ndarray's summation order.
    let d1 = q.sum();
    let denom = n * (n - 1.0) * (n - 2.0) * (n - 3.0) * (n - 4.0);
    let numerator = 30.0 * ((n - 2.0) * (n - 3.0) * d1 + d2 - 2.0 * (n - 2.0) * d3);
    numerator / denom
}

struct Fenwick {
    counts: Vec<usize>,
}

impl Fenwick {
    fn new(max_rank: usize) -> Self {
        Self {
            counts: vec![0; max_rank + 1],
        }
    }

    /// Number of inserted observations whose integer rank is at most `rank`.
    fn prefix(&self, mut rank: usize) -> usize {
        let mut count = 0;
        while rank != 0 {
            count += self.counts[rank];
            rank &= rank - 1;
        }
        count
    }

    fn insert(&mut self, mut rank: usize, count: usize) {
        debug_assert!(rank > 0 && rank < self.counts.len());
        while rank < self.counts.len() {
            self.counts[rank] += count;
            rank += rank & rank.wrapping_neg();
        }
    }
}

/// Computes joint ranks from the average ranks of two equally sized vectors.
///
/// Each input must contain the finite average ranks of n observations, in their
/// original observation order. Average ranks lie in [1, n], and distinct rank
/// groups differ by at least one. Truncating a rank to usize therefore preserves
/// its strict order and tie groups, without an additional compression sort.
#[cfg(test)]
fn joint_ranks(r: &Array1<f64>, s: &Array1<f64>) -> Array1<f64> {
    joint_rank_views(r.view(), s.view(), |_, _, _, _| {})
}

// Visit each group with its lower-x count, strictly lower-in-both count,
// lower-x/equal-y count, and group size. The Hoeffding-only path supplies a
// no-op visitor, so it pays no cost for Kendall's pair counting.
fn joint_rank_views(
    r: ArrayView1<'_, f64>,
    s: ArrayView1<'_, f64>,
    mut visit_group: impl FnMut(usize, usize, usize, usize),
) -> Array1<f64> {
    assert_eq!(r.len(), s.len());
    let n = r.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.par_sort_unstable_by(|&left, &right| {
        r[left]
            .total_cmp(&r[right])
            .then_with(|| s[left].total_cmp(&s[right]))
    });

    let mut previous_x = Fenwick::new(n);
    let mut q = Array1::zeros(n);
    let mut group_start = 0;
    while group_start < n {
        let x_rank = r[order[group_start]];
        let mut group_end = group_start + 1;
        while group_end < n && r[order[group_end]] == x_rank {
            group_end += 1;
        }

        let mut joint_start = group_start;
        while joint_start < group_end {
            let y_rank = s[order[joint_start]];
            let mut joint_end = joint_start + 1;
            while joint_end < group_end && s[order[joint_end]] == y_rank {
                joint_end += 1;
            }

            let y_index = y_rank as usize;
            debug_assert!(y_rank.is_finite() && y_index > 0 && y_index <= n);
            let less_both = previous_x.prefix(y_index - 1);
            let lower_x_equal_y = previous_x.prefix(y_index) - less_both;
            visit_group(group_start, less_both, lower_x_equal_y, joint_end - joint_start);
            let equal_x_lower_y = joint_start - group_start;
            let equal_both_except_self = joint_end - joint_start - 1;

            // The tree contains only strictly smaller x ranks. Equal-x and
            // equal-(x,y) contributions come from this sorted group itself.
            let joint_rank = 1.0
                + less_both as f64
                + 0.25 * equal_both_except_self as f64
                + 0.5 * (equal_x_lower_y + lower_x_equal_y) as f64;
            for &index in &order[joint_start..joint_end] {
                q[index] = joint_rank;
            }
            joint_start = joint_end;
        }

        // Delay every insertion until the entire equal-x group has been
        // queried. Insert duplicates together to avoid redundant tree updates.
        let mut joint_start = group_start;
        while joint_start < group_end {
            let y_rank = s[order[joint_start]];
            let mut joint_end = joint_start + 1;
            while joint_end < group_end && s[order[joint_end]] == y_rank {
                joint_end += 1;
            }
            previous_x.insert(y_rank as usize, joint_end - joint_start);
            joint_start = joint_end;
        }
        group_start = group_end;
    }
    q
}

#[cfg(test)]
mod tests {
    use super::{joint_ranks, prepare_in_place, valid_average_ranks, PreparedHoeffding};
    use ndarray::{array, s, Array1};
    use std::borrow::Cow;

    fn quadratic_average_ranks(values: &[f64]) -> Array1<f64> {
        values
            .iter()
            .map(|&value| {
                let lower = values.iter().filter(|&&other| other < value).count();
                let equal = values.iter().filter(|&&other| other == value).count();
                lower as f64 + (equal + 1) as f64 / 2.0
            })
            .collect()
    }

    fn quadratic_joint_ranks(r: &Array1<f64>, s: &Array1<f64>) -> Array1<f64> {
        (0..r.len())
            .map(|i| {
                // Each earlier coordinate contributes weight 1, each equal
                // coordinate weight 1/2. Exclude the observation itself and
                // multiply the two weights, independently of the sweep logic.
                let mut quarter_units = 4_usize;
                for j in 0..r.len() {
                    if j == i {
                        continue;
                    }
                    let x_weight = if r[j] < r[i] {
                        2
                    } else if r[j] == r[i] {
                        1
                    } else {
                        0
                    };
                    let y_weight = if s[j] < s[i] {
                        2
                    } else if s[j] == s[i] {
                        1
                    } else {
                        0
                    };
                    quarter_units += x_weight * y_weight;
                }
                quarter_units as f64 / 4.0
            })
            .collect()
    }

    #[test]
    fn in_place_moments_match_the_separate_array_reductions_for_strided_ranks() {
        for len in [5_usize, 32, 16_385] {
            let r = Array1::from(crate::average_rank_from_iter(
                (0..len).map(|i| ((i * i + i * 13) % 30011) as f64),
            ));
            let s = Array1::from(crate::average_rank_from_iter(
                (0..len).map(|i| ((i * i * 3 + i * 7) % 20023) as f64),
            ));
            let q = joint_ranks(&r, &s);
            // Reconstruct the former reduction order on contiguous arrays.
            // The large fixture exercises rounding in the fifth-degree moments.
            let n = len as f64;
            let d1 = q.mapv(|v| (v - 1.0) * (v - 2.0)).sum();
            let r2 = r.mapv(|v| (v - 1.0) * (v - 2.0));
            let s2 = s.mapv(|v| (v - 1.0) * (v - 2.0));
            let d2 = r2.iter().zip(&s2).map(|(&a, &b)| a * b).sum::<f64>();
            let d3 = r.iter().zip(&s).zip(&q)
                .map(|((&a, &b), &c)| (a - 2.0) * (b - 2.0) * (c - 1.0))
                .sum::<f64>();
            let expected = 30.0 * ((n - 2.0) * (n - 3.0) * d1 + d2 - 2.0 * (n - 2.0) * d3)
                / (n * (n - 1.0) * (n - 2.0) * (n - 3.0) * (n - 4.0));
            let padded = Array1::from_iter(r.iter().flat_map(|&v| [v, f64::NAN]));
            let reversed = Array1::from_iter(s.iter().rev().copied());
            for (r, s) in [(r.view(), s.view()), (padded.slice(s![..;2]), reversed.slice(s![..;-1]))] {
                assert_eq!(
                    super::hoeffding_from_joint_ranks(r, s, q.clone()).to_bits(),
                    expected.to_bits(),
                );
            }
        }
    }

    #[test]
    fn joint_ranks_match_quadratic_weights_for_exhaustive_binary_pairs() {
        for n in 0..=5 {
            for x_bits in 0..(1_usize << n) {
                let x: Vec<f64> = (0..n).map(|i| ((x_bits >> i) & 1) as f64).collect();
                let r = quadratic_average_ranks(&x);
                for y_bits in 0..(1_usize << n) {
                    let y: Vec<f64> = (0..n).map(|i| ((y_bits >> i) & 1) as f64).collect();
                    let s = quadratic_average_ranks(&y);
                    // Compare the dominance-derived tau with the independent
                    // inversion-counting kernel, including constant marginals.
                    let (_, tau) = super::hoeffding_and_kendall(&r, &s);
                    assert_eq!(tau.to_bits(), crate::kendall_tau(&x, &y).to_bits());
                    assert_eq!(
                        joint_ranks(&r, &s),
                        quadratic_joint_ranks(&r, &s),
                        "x={x:?}, y={y:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn joint_ranks_batch_equal_x_groups_and_weight_joint_duplicates() {
        let r = quadratic_average_ranks(&[1.0, 1.0, 1.0, 2.0, 2.0, 3.0]);
        let s = quadratic_average_ranks(&[1.0, 2.0, 2.0, 1.0, 2.0, 2.0]);
        let expected = Array1::from(vec![1.0, 1.75, 1.75, 1.5, 3.5, 4.5]);
        assert_eq!(quadratic_joint_ranks(&r, &s), expected);
        assert_eq!(joint_ranks(&r, &s), expected);
    }

    #[test]
    fn rank_validation_accepts_independently_ranked_ties_and_rejects_malformed_groups() {
        for n in 5..=9 {
            for bits in 0..(1_usize << n) {
                let values: Vec<_> = (0..n).map(|i| ((bits >> i) & 1) as f64).collect();
                let ranks = quadratic_average_ranks(&values);
                assert!(valid_average_ranks(ranks.view()).unwrap(), "{ranks:?}");
                assert!(valid_average_ranks(ranks.slice(s![..;-1])).unwrap());
            }
        }
        for ranks in [
            array![0.0, 2.0, 3.0, 4.0, 5.0],
            array![1.0, 2.0, 3.0, 4.0, 6.0],
            array![1.0, 2.0, 3.0, 4.0, f64::NAN],
            array![1.0, 2.0, 3.0, 4.0, f64::INFINITY],
            array![1.5, 1.5, 3.25, 4.0, 5.0],
            array![1.0, 1.0, 3.0, 4.0, 5.0],
            array![1.0, 1.5, 3.0, 4.0, 5.0],
            array![1.5, 1.5, 3.5, 4.0, 5.0],
            array![1.5, 1.5, 3.5, 3.5, 4.5],
            array![2.0, 2.0, 2.0, 2.0, 2.0],
            array![1.0, 2.0, 3.0, 4.0],
            Array1::zeros(0),
        ] {
            assert!(!valid_average_ranks(ranks.view()).unwrap(), "{ranks:?}");
        }
        for ranks in [
            array![1.0, 2.0, 3.0, 4.0, 5.0],
            array![3.0, 3.0, 3.0, 3.0, 3.0],
            array![1.5, 1.5, 3.5, 3.5, 5.0],
            array![2.0, 2.0, 2.0, 4.5, 4.5],
        ] {
            assert!(valid_average_ranks(ranks.view()).unwrap(), "{ranks:?}");
        }
    }

    #[test]
    fn prepared_queries_borrow_contiguous_ranks_and_score_strided_candidates() {
        let raw = array![-0.0, 3.0, 3.0, 1.0, 0.0, 5.0, 4.0];
        let candidate = array![4.0, 0.0, -0.0, 2.0, 2.0, 3.0, 5.0];
        let expected = crate::exact_hoeffdings_d_func(&raw, &candidate);
        let mut ranks = raw.clone();
        let mut candidate_ranks = candidate.clone();
        assert!(prepare_in_place(ranks.view_mut()));
        assert!(prepare_in_place(candidate_ranks.view_mut()));
        let query = PreparedHoeffding::from_prepared(ranks.view(), true).unwrap();
        assert!(matches!(query.ranks, Cow::Borrowed(_)));
        assert_eq!(query.score(candidate.view()).to_bits(), expected.to_bits());

        let mut padded = Array1::from_elem(candidate.len() * 2, f64::NAN);
        padded.slice_mut(s![..;2]).assign(&candidate_ranks);
        assert_eq!(
            query.score_prepared(padded.slice(s![..;2]), true).to_bits(),
            expected.to_bits(),
        );
        let reversed_query = PreparedHoeffding::from_prepared(ranks.slice(s![..;-1]), true).unwrap();
        assert!(matches!(reversed_query.ranks, Cow::Owned(_)));
        assert_eq!(
            reversed_query.score_prepared(candidate_ranks.slice(s![..;-1]), true).to_bits(),
            expected.to_bits(),
        );
        assert!(query.score_prepared(candidate_ranks.view(), false).is_nan());
        assert!(PreparedHoeffding::from_prepared(ranks.view(), false).is_none());
    }

    #[test]
    fn preparation_keeps_constants_valid_and_preserves_every_undefined_row_bit() {
        let mut constant = Array1::from_elem(7, f64::MAX);
        assert!(prepare_in_place(constant.view_mut()));
        assert_eq!(constant, Array1::from_elem(7, 4.0));
        for mut values in [
            array![1.0, 2.0, 3.0, 4.0],
            array![1.0, 2.0, f64::INFINITY, 4.0, 5.0],
            array![1.0, 2.0, f64::from_bits(0x7ff8_0000_0000_0123), 4.0, -0.0],
            Array1::zeros(0),
        ] {
            let original: Vec<_> = values.iter().map(|value| value.to_bits()).collect();
            assert!(!prepare_in_place(values.view_mut()));
            assert_eq!(
                values.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                original,
            );
        }
    }
}
