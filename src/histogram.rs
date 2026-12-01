//! Cached discretization for the two 20-bin dependency measures.

use crate::FiniteRange;
use ndarray::ArrayView1;
use rand::seq::SliceRandom;

const BINS: usize = 20;
const CELLS: usize = BINS * BINS;

/// Scalar NMI streams paired observations into fixed-size histograms without
/// allocating bin-label vectors. Binning, entropy, and normalization match the
/// prepared path, including logical array order and constant-input behavior.
pub(crate) fn nmi(x: ArrayView1<'_, f64>, y: ArrayView1<'_, f64>) -> f64 {
    assert_eq!(x.len(), y.len());
    if x.is_empty() || x.iter().chain(y.iter()).any(|value| !value.is_finite()) {
        return f64::NAN;
    }
    let x_range = FiniteRange::new(&x);
    let y_range = FiniteRange::new(&y);
    let mut x_counts = [0usize; BINS];
    let mut y_counts = [0usize; BINS];
    let mut joint_counts = [0usize; CELLS];
    for (&x, &y) in x.iter().zip(y.iter()) {
        let x_bin = x_range.bin(x, BINS);
        let y_bin = y_range.bin(y, BINS);
        joint_counts[x_bin * BINS + y_bin] += 1;
        x_counts[x_bin] += 1;
        y_counts[y_bin] += 1;
    }
    let n = x.len() as f64;
    let h_x = entropy(&x_counts, n);
    let h_y = entropy(&y_counts, n);
    let h_xy = entropy(&joint_counts, n);
    nmi_from_entropies(h_x, h_y, h_xy)
}

/// A finite, nonempty vector reduced to one byte per observation and cached
/// marginal statistics. Logical observation order is retained for joint counts.
/// Constants remain valid: NMI is undefined only when both entropies are zero,
/// while JSD returns zero for a constant marginal.
///
/// Owned storage is `len()` bytes for labels plus 20 probabilities, one entropy,
/// and the Vec header. No original f64 coordinates are retained. Pair evaluation
/// needs a fixed 20-by-20 stack histogram; JSD additionally copies the candidate
/// labels before shuffling, so concurrent searches never mutate cached data.
#[derive(Clone)]
pub(crate) struct PreparedHistogram {
    labels: Vec<u8>,
    probabilities: [f64; BINS],
    entropy: f64,
}

impl PreparedHistogram {
    pub(crate) fn new(values: ArrayView1<'_, f64>) -> Option<Self> {
        if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let range = FiniteRange::new(&values);
        let mut counts = [0usize; BINS];
        let mut float_counts = [0.0; BINS];
        let labels = values
            .iter()
            .map(|&value| {
                let bin = range.bin(value, BINS);
                counts[bin] += 1;
                // JSD historically accumulates floating counts, whereas NMI
                // accumulates integer counts. Preserve both arithmetic paths.
                float_counts[bin] += 1.0;
                bin as u8
            })
            .collect();
        let n = values.len() as f64;
        let probabilities = float_counts.map(|count| count / n);
        let entropy = entropy(&counts, n);
        Some(Self {
            labels,
            probabilities,
            entropy,
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.labels.len()
    }

    // Store prepared state directly, including cached floating-point values,
    // rather than binning an already binned vector when loading an index.
    pub(crate) fn stored_parts(&self) -> (&[u8], &[f64; BINS], f64) {
        (&self.labels, &self.probabilities, self.entropy)
    }

    pub(crate) fn from_stored_parts(
        labels: Vec<u8>,
        probabilities: [f64; BINS],
        stored_entropy: f64,
    ) -> Option<Self> {
        if labels.is_empty() || labels.iter().any(|&label| label as usize >= BINS) {
            return None;
        }
        let mut counts = [0usize; BINS];
        let mut float_counts = [0.0; BINS];
        for &label in &labels {
            counts[label as usize] += 1;
            float_counts[label as usize] += 1.0;
        }
        let n = labels.len() as f64;
        let expected_entropy = entropy(&counts, n);
        if probabilities.iter().zip(float_counts).any(|(&stored, count)| {
            stored.to_bits() != (count / n).to_bits()
        }) || !stored_entropy.is_finite()
            || (stored_entropy - expected_entropy).abs() > 32.0 * f64::EPSILON * expected_entropy.max(1.0) {
            return None;
        }
        Some(Self { labels, probabilities, entropy: stored_entropy })
    }

    pub(crate) fn nmi(&self, other: &Self) -> f64 {
        assert_eq!(self.len(), other.len());
        let mut joint_counts = [0usize; CELLS];
        for (&x, &y) in self.labels.iter().zip(&other.labels) {
            joint_counts[x as usize * BINS + y as usize] += 1;
        }
        // Flat row-major cell order and the entropy summation order are the
        // same as the original ndarray histogram implementation.
        let h_xy = entropy(&joint_counts, self.len() as f64);
        nmi_from_entropies(self.entropy, other.entropy, h_xy)
    }

    pub(crate) fn jsd_with_rng<R: rand::Rng + ?Sized>(&self, other: &Self, rng: &mut R) -> f64 {
        assert_eq!(self.len(), other.len());
        let observed = self.js_divergence(&other.labels, &other.probabilities);
        // SliceRandom chooses its draws from the slice length, independently
        // of element size. A fresh copy preserves the exact previous shuffle
        // stream on every call, rather than shuffling an earlier permutation.
        let mut shuffled = other.labels.clone();
        shuffled.shuffle(rng);
        let independent = self.js_divergence(&shuffled, &other.probabilities);
        let dependency = (observed - independent) / (1.0 - independent);
        dependency.max(0.0).min(1.0)
    }

    fn js_divergence(&self, y_labels: &[u8], y_probabilities: &[f64; BINS]) -> f64 {
        let mut joint_counts = [0.0; CELLS];
        for (&x, &y) in self.labels.iter().zip(y_labels) {
            joint_counts[x as usize * BINS + y as usize] += 1.0;
        }
        let n = self.len() as f64;
        let mut kl1 = 0.0;
        let mut kl2 = 0.0;
        for i in 0..BINS {
            for j in 0..BINS {
                let p_xy = joint_counts[i * BINS + j] / n;
                let p_x_p_y = self.probabilities[i] * y_probabilities[j];
                let m = 0.5 * (p_xy + p_x_p_y);
                if p_xy > 0.0 {
                    kl1 += p_xy * (p_xy / m).ln();
                }
                if p_x_p_y > 0.0 {
                    kl2 += p_x_p_y * (p_x_p_y / m).ln();
                }
            }
        }
        0.5 * (kl1 + kl2) / std::f64::consts::LN_2
    }
}

fn nmi_from_entropies(h_x: f64, h_y: f64, h_xy: f64) -> f64 {
    let mi = h_x + h_y - h_xy;
    if h_x + h_y == 0.0 {
        return f64::NAN;
    }
    (mi / ((h_x + h_y) / 2.0)).clamp(0.0, 1.0)
}

fn entropy(counts: &[usize], n: f64) -> f64 {
    counts
        .iter()
        .filter_map(|&count| {
            if count > 0 {
                let p = count as f64 / n;
                Some(-p * p.ln())
            } else {
                None
            }
        })
        .sum::<f64>()
}

#[cfg(test)]
mod tests {
    use super::PreparedHistogram;
    use ndarray::{array, s, Array1};
    use rand::{rngs::StdRng, RngCore, SeedableRng};

    #[test]
    fn preparation_owns_compact_labels_from_logical_views() {
        let mut storage = array![[0.0, 9.0], [1.0, 8.0], [2.0, 7.0], [3.0, 6.0], [4.0, 5.0],];
        let prepared = PreparedHistogram::new(storage.column(0)).unwrap();
        let reversed = PreparedHistogram::new(storage.column(0).slice_move(s![..;-1])).unwrap();
        storage.fill(f64::NAN);
        assert_eq!(prepared.labels, [0, 5, 10, 15, 19]);
        assert_eq!(reversed.labels, [19, 15, 10, 5, 0]);
        assert_eq!(prepared.len(), 5);
        assert_eq!(prepared.nmi(&reversed), 1.0);
        let constant = PreparedHistogram::new(Array1::from_elem(5, -0.0).view()).unwrap();
        assert_eq!(constant.labels, [0; 5]);
        assert!(constant.nmi(&constant).is_nan());
        assert!(PreparedHistogram::new(Array1::zeros(0).view()).is_none());
        assert!(PreparedHistogram::new(array![0.0, f64::NAN].view()).is_none());
    }

    #[test]
    fn repeated_prepared_jsd_calls_shuffle_a_fresh_copy() {
        let x = Array1::from_iter((0..137).map(|i| (i % 7) as f64));
        let y = Array1::from_iter((0..137).map(|i| ((i * i + i * 3) % 11) as f64));
        let x = PreparedHistogram::new(x.view()).unwrap();
        let y = PreparedHistogram::new(y.view()).unwrap();
        let labels_before = y.labels.clone();
        let mut first_rng = StdRng::seed_from_u64(101);
        let expected = x.jsd_with_rng(&y, &mut first_rng);
        let next_draw = first_rng.next_u64();
        for intervening_seed in [1, 23, 999] {
            x.jsd_with_rng(&y, &mut StdRng::seed_from_u64(intervening_seed));
            let mut replay = StdRng::seed_from_u64(101);
            assert_eq!(
                x.jsd_with_rng(&y, &mut replay).to_bits(),
                expected.to_bits()
            );
            assert_eq!(replay.next_u64(), next_draw);
            assert_eq!(y.labels, labels_before);
        }
    }
}
