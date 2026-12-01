"""Exact nearest-neighbor lists for a single corpus."""

import math
import unittest

import fast_vector_similarity as fvs

try:
    import numpy as np
except ImportError:
    np = None


class PairwiseTopKTests(unittest.TestCase):
    def test_ties_threshold_and_undefined_rows(self):
        rows = [[1, 0], [1, 0], [0, 1], [-1, 0], [0, 0]]
        self.assertEqual(fvs.pairwise_top_k(rows, 2, min_score=0), [
            [(1, 1.0), (2, 0.0)], [(0, 1.0), (2, 0.0)],
            [(0, 0.0), (1, 0.0)], [(2, 0.0)], [],
        ])
        self.assertEqual(fvs.pairwise_top_k(rows, 0), [[] for _ in rows])
        self.assertEqual(fvs.pairwise_top_k([], 3), [])
        self.assertEqual(fvs.pairwise_top_k([[0.0]], 3), [[]])

    def test_seeded_neighbors_agree_with_dense_matrix(self):
        rows = [[(a * b + b**2) % (11 + a) for b in range(1021)] for a in range(1, 6)]
        for measure in ("approximate_distance_correlation", "jensen_shannon_dependency_measure"):
            with self.subTest(measure=measure):
                matrix = fvs.pairwise_similarity(rows, measure, seed=17)
                expected = [
                    sorted(((j, score) for j, score in enumerate(row)
                            if j != i and math.isfinite(score)),
                           key=lambda pair: (-pair[1], pair[0]))
                    for i, row in enumerate(matrix)
                ]
                self.assertEqual(fvs.pairwise_top_k(rows, 9, measure, seed=17), expected)

    def test_validation_even_for_empty_work(self):
        for rows in ([[True]], [[1, math.nan]], [[1, 2], [3]], [1, 2]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                fvs.pairwise_top_k(rows, 0)
        for k in (True, -1, 3.5, 2**96):
            with self.subTest(k=k), self.assertRaises(ValueError):
                fvs.pairwise_top_k([], k)
        for options in ({"min_score": math.nan}, {"min_score": math.inf},
                        {"min_score": True}, {"seed": -1}, {"similarity_measure": "all"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                fvs.pairwise_top_k([], 0, **options)

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_strided_input_preserves_logical_row_ids(self):
        data = np.arange(60, dtype=np.float32).reshape(10, 6)[::-2, ::-2]
        expected = fvs.pairwise_top_k(data.tolist(), 2)
        self.assertEqual(fvs.pairwise_top_k(data, 2), expected)
        self.assertEqual(fvs.pairwise_top_k(np.empty((0, 3)), 1), [])


if __name__ == "__main__":
    unittest.main()
