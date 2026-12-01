//! Reusable query ordering for exact, tie-corrected Kendall tau-b searches.

use ndarray::ArrayView1;
use rayon::prelude::*;

/// The query's observation order and tie groups, without retaining its raw
/// coordinates. Comparisons gather a candidate in this order and refine only
/// the query ties before counting inversions. All pair counts remain integers.
pub(crate) struct PreparedKendall {
    order: Vec<usize>,
    ties: Vec<(usize, usize)>,
    untied_pairs: u128,
}

impl PreparedKendall {
    pub(crate) fn new(values: ArrayView1<'_, f64>) -> Option<Self> {
        if values.len() < 2 || values.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let mut order: Vec<_> = (0..values.len()).collect();
        // Numeric comparison treats signed zeros as one tie group, matching
        // the scalar kernel and the equality checks below.
        order.par_sort_unstable_by(|&a, &b| values[a].partial_cmp(&values[b]).unwrap());
        let mut ties = Vec::new();
        let mut tied_pairs = 0;
        let mut start = 0;
        while start < order.len() {
            let mut end = start + 1;
            while end < order.len() && values[order[start]] == values[order[end]] {
                end += 1;
            }
            if end > start + 1 {
                ties.push((start, end));
                tied_pairs += crate::pair_count(end - start);
            }
            start = end;
        }
        let untied_pairs = crate::pair_count(values.len()) - tied_pairs;
        (untied_pairs != 0).then_some(Self { order, ties, untied_pairs })
    }

    pub(crate) fn score(&self, candidate: ArrayView1<'_, f64>) -> f64 {
        assert_eq!(self.order.len(), candidate.len());
        if candidate.iter().any(|value| !value.is_finite()) {
            return f64::NAN;
        }
        let mut sorted_y: Vec<_> = self.order.iter().map(|&index| candidate[index]).collect();
        let mut ties_xy = 0;
        for &(start, end) in &self.ties {
            let group = &mut sorted_y[start..end];
            // Equal-x pairs must not be counted as discordant. This restores
            // the scalar kernel's lexicographic (x, y) groups without sorting
            // x again or allocating a vector of coordinate pairs.
            group.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
            ties_xy += crate::count_tied_pairs(group, |a, b| a == b);
        }
        let discordant = crate::count_inversions(&mut sorted_y);
        let ties_y = crate::count_tied_pairs(&sorted_y, |a, b| a == b);
        let untied_y = crate::pair_count(self.order.len()) - ties_y;
        let comparable = self.untied_pairs - (ties_y - ties_xy);
        tau_from_counts(comparable - discordant, discordant, self.untied_pairs, untied_y)
    }
}

/// Signed integer subtraction before conversion preserves small differences
/// between large pair counts and the arithmetic order used by all entry points.
pub(crate) fn tau_from_counts(
    concordant: u128,
    discordant: u128,
    untied_x: u128,
    untied_y: u128,
) -> f64 {
    if untied_x == 0 || untied_y == 0 {
        return f64::NAN;
    }
    let numerator = if concordant >= discordant {
        (concordant - discordant) as f64
    } else {
        -((discordant - concordant) as f64)
    };
    (numerator / (untied_x as f64).sqrt() / (untied_y as f64).sqrt()).clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::PreparedKendall;
    use ndarray::{array, Array1};

    #[test]
    fn invalid_and_constant_queries_have_no_preparation() {
        for values in [
            vec![], vec![1.0], vec![0.0, -0.0], vec![f64::MAX; 5],
            vec![1.0, f64::NAN], vec![1.0, f64::INFINITY],
        ] {
            assert!(PreparedKendall::new(Array1::from(values).view()).is_none());
        }
    }

    #[test]
    fn preparation_owns_ordering_after_raw_query_is_released() {
        let query = {
            let values = array![3.0, 1.0, 1.0, -0.0, 0.0, 5.0];
            PreparedKendall::new(values.view()).unwrap()
        };
        for candidate in [
            array![3.0, 1.0, 1.0, -0.0, 0.0, 5.0],
            array![2.0, 3.0, 1.0, 5.0, 5.0, 4.0],
            array![6.0, 1.0, 3.0, 5.0, 2.0, 4.0],
        ] {
            let expected = crate::kendall_tau(&[3.0, 1.0, 1.0, -0.0, 0.0, 5.0], candidate.as_slice().unwrap());
            assert_eq!(query.score(candidate.view()).to_bits(), expected.to_bits());
        }
        let mut invalid = Array1::from_elem(6, 1.0);
        invalid[5] = f64::NAN;
        assert!(query.score(invalid.view()).is_nan());
        assert!(query.score(Array1::from_elem(6, 7.0).view()).is_nan());
    }
}
