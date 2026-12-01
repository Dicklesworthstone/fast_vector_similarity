"""Condensed pairs retain the square API's exact values without its output."""

import concurrent.futures
import math
import struct
import unittest

import fast_vector_similarity as fvs

try:
    import numpy as np
except ImportError:
    np = None

try:
    from scipy.spatial.distance import pdist, squareform
    from scipy.cluster.hierarchy import linkage
except ImportError:
    pdist = squareform = linkage = None


MEASURES = (
    "spearman_rho", "kendall_tau", "approximate_distance_correlation",
    "jensen_shannon_dependency_measure", "hoeffding_d",
    "normalized_mutual_information", "cosine_similarity", "distance_correlation",
)


def fixture(rows=7, dimensions=31):
    return [[float((c * c + (r + 3) * c + 7 * r) % 29 - 14)
             for c in range(dimensions)] for r in range(rows)]


def upper_triangle(matrix):
    return [matrix[i][j] for i in range(len(matrix)) for j in range(i + 1, len(matrix))]


class CondensedPairwiseTests(unittest.TestCase):
    def assert_bits(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for a, b in zip(actual, expected):
            if math.isnan(b):
                self.assertTrue(math.isnan(a))
            else:
                self.assertEqual(struct.pack("<d", a), struct.pack("<d", b))

    def test_all_metrics_match_square_outputs_bit_for_bit(self):
        rows = fixture()
        before = [row[:] for row in rows]
        for measure in MEASURES:
            for square, condensed in [
                (fvs.pairwise_similarity, fvs.pairwise_similarity_condensed),
                (fvs.pairwise_distances, fvs.pairwise_distances_condensed),
            ]:
                with self.subTest(measure=measure, function=condensed.__name__):
                    expected = upper_triangle(square(rows, measure, seed=42))
                    actual = condensed(rows, measure, seed=42)
                    self.assertIsInstance(actual, list)
                    self.assertEqual(len(actual), 21)
                    self.assert_bits(actual, expected)
        self.assertEqual(rows, before)

    def test_known_order_and_empty_undefined_shapes(self):
        self.assertEqual(fvs.pairwise_distances_condensed(
            [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]), [1.0, 2.0, 1.0])
        self.assertEqual(fvs.pairwise_similarity_condensed(
            [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]), [0.0, -1.0, 0.0])
        for measure in MEASURES:
            for rows in ([], [[]], [[1.0]], [[], [], []], [[0.0] * 6] * 3):
                for square, condensed in [
                    (fvs.pairwise_similarity, fvs.pairwise_similarity_condensed),
                    (fvs.pairwise_distances, fvs.pairwise_distances_condensed),
                ]:
                    self.assert_bits(condensed(rows, measure, seed=7),
                                     upper_triangle(square(rows, measure, seed=7)))

    def test_randomized_metrics_replay_large_samples_and_concurrent_calls(self):
        rows = fixture(4, 1013)
        for measure in ("approximate_distance_correlation", "jensen_shannon_dependency_measure"):
            for seed in (0, 17, 2**64 - 1):
                expected = upper_triangle(fvs.pairwise_similarity(rows, measure, seed=seed))
                with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
                    results = list(executor.map(
                        lambda _: fvs.pairwise_similarity_condensed(rows, measure, seed=seed),
                        range(4)))
                for result in results:
                    self.assert_bits(result, expected)

    def test_invalid_inputs_are_rejected_even_without_any_pairs(self):
        for function in (fvs.pairwise_similarity_condensed, fvs.pairwise_distances_condensed):
            for rows in ([[1.0, math.nan]], [[math.inf]], [[True]], [[1 + 0j]],
                         [[1.0, 2.0], [1.0]], [1.0, 2.0], "12"):
                with self.subTest(function=function.__name__, rows=rows):
                    with self.assertRaises(ValueError):
                        function(rows)
            for seed in (-1, True, 1.5, 2**64, "1"):
                with self.assertRaises(ValueError):
                    function([], seed=seed)
            for measure in ("all", "unknown"):
                with self.assertRaises(ValueError):
                    function([], measure)

    @unittest.skipIf(np is None or pdist is None, "NumPy/SciPy are not installed")
    def test_scipy_condensed_convention_and_hierarchical_clustering(self):
        rows = np.array([[1.0, 2.0, 3.0], [2.0, -1.0, 4.0], [-2.0, 3.0, 1.0], [3.0, 1.0, 2.0]])
        actual = np.asarray(fvs.pairwise_distances_condensed(rows))
        reference = pdist(rows, metric="cosine")
        np.testing.assert_allclose(actual, reference, atol=2e-15, rtol=0)
        np.testing.assert_array_equal(squareform(actual), fvs.pairwise_distances(rows))
        np.testing.assert_allclose(linkage(actual, method="average"),
                                   linkage(reference, method="average"), atol=2e-15, rtol=0)

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_logical_layouts_and_numeric_validation(self):
        rows = np.asarray(fixture())
        padded = np.full((14, 62), np.nan)
        padded[::2, ::2] = rows
        layouts = [np.asfortranarray(rows), rows.astype(np.float32),
                   rows[::-1, ::-1].copy()[::-1, ::-1], padded[::2, ::2],
                   rows.astype(">f8")]
        for measure in MEASURES:
            expected = fvs.pairwise_similarity_condensed(rows, measure, seed=31)
            for layout in layouts:
                before = layout.copy()
                self.assert_bits(fvs.pairwise_similarity_condensed(layout, measure, seed=31), expected)
                np.testing.assert_array_equal(layout, before)
        for function in (fvs.pairwise_similarity_condensed, fvs.pairwise_distances_condensed):
            for rows in (np.ones((1, 2), dtype=bool), np.ones((1, 2), dtype=complex)):
                with self.assertRaises(ValueError):
                    function(rows)
            self.assertEqual(function(np.zeros((0, 7))), [])


if __name__ == "__main__":
    unittest.main()
