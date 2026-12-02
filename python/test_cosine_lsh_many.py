import concurrent.futures
import unittest

import fast_vector_similarity as fvs

try:
    import numpy as np
except ImportError:
    np = None


class CosineLshManyTests(unittest.TestCase):
    def setUp(self):
        self.rows = [[(i * j + j * j) % (i + 7) - 3 for j in range(8)] for i in range(80)]
        self.rows += [self.rows[20], [0.] * 8]
        self.exact = fvs.CosineIndex(self.rows)
        self.lookup = fvs.CosineLshIndex(self.exact, tables=3, bits=6, seed=42)

    def test_batch_matches_single_queries_with_thresholds_exclusions_and_ties(self):
        indices = [20, 80, 31, 81, 0]
        queries = [self.rows[i] for i in indices]
        for probes in (1, 7, 16, 64):
            for k in (0, 1, 10, 1000):
                for minimum in (None, 0., 1., 1.1):
                    expected = [self.lookup.top_k(q, k, probes_per_table=probes,
                                                 min_score=minimum, exclude_index=i)
                                for q, i in zip(queries, indices)]
                    self.assertEqual(self.lookup.top_k_many(
                        queries, k, probes_per_table=probes,
                        min_score=minimum, exclude_indices=indices), expected)
        self.assertEqual(self.lookup.top_k_many(queries, 10, probes_per_table=64,
                                              exclude_indices=indices),
                         self.exact.top_k_many(queries, 10, exclude_indices=indices))
        self.assertEqual(self.lookup.top_k_many([self.rows[20]])[0],
                         self.lookup.top_k(self.rows[20]))

    def test_schema_and_options_validated_even_with_empty_results(self):
        for kwargs in (dict(k=-1), dict(k=True), dict(probes_per_table=True),
                       dict(probes_per_table=65), dict(min_score=float("nan")),
                       dict(exclude_indices=[82]), dict(exclude_indices=[]),
                       dict(exclude_indices=[True]), dict(exclude_indices=[1.5])):
            with self.assertRaises(ValueError):
                self.lookup.top_k_many([self.rows[0]], **kwargs)
        for kwargs in (dict(probes_per_table=0), dict(min_score=float("inf")),
                       dict(exclude_indices=[None])):
            with self.assertRaises(ValueError):
                self.lookup.top_k_many([], 0, **kwargs)
        for queries in ([[1.]], [[True] * 8], [[float("nan")] * 8], [[1j] * 8]):
            with self.assertRaises(ValueError):
                self.lookup.top_k_many(queries, 0)
        self.assertEqual(self.lookup.top_k_many([], 0, exclude_indices=[]), [])
        self.assertEqual(self.lookup.top_k_many([self.rows[0]], 0), [[]])
        self.assertEqual(self.lookup.top_k_many([[0.] * 8], 10), [[]])
        empty = fvs.CosineLshIndex(fvs.CosineIndex([], dimensions=8), bits=1)
        self.assertEqual(empty.top_k_many([self.rows[0]], 3), [[]])
        zero_width = fvs.CosineLshIndex(fvs.CosineIndex([[], []]), bits=1)
        self.assertEqual(zero_width.top_k_many([[], [], []], 3), [[], [], []])

    @unittest.skipIf(np is None, "NumPy is optional")
    def test_numpy_layouts_and_concurrent_batches_preserve_results(self):
        queries = np.asfortranarray(np.asarray(self.rows, dtype=np.float64))[::-3]
        for typed in (queries, queries.astype(np.float32), queries.astype(">f8")):
            expected = [self.lookup.top_k(q, 10, probes_per_table=12) for q in typed]
            self.assertEqual(self.lookup.top_k_many(typed, 10, probes_per_table=12), expected)
        expected = self.lookup.top_k_many(queries, 10, probes_per_table=12)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(self.lookup.top_k_many, queries, 10, probes_per_table=12)
                       for _ in range(8)]
            self.assertTrue(all(future.result() == expected for future in futures))
        with self.assertRaises(ValueError):
            self.lookup.top_k_many(np.empty((0, 9)), 0)


if __name__ == "__main__":
    unittest.main()
