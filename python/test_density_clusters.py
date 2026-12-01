"""Exact density clustering directly on a prepared snapshot."""

import inspect
from pathlib import Path
import tempfile
import unittest

import fast_vector_similarity as fvs


class DensityClusterTests(unittest.TestCase):
    def test_labels_in_row_order_inclusive_ties_and_components(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "points.fvs"
            fvs.SimilarityIndex([[1., 0.], [0., 1.], [1., 0.], [0., 1.], [0., 0.]],
                                "cosine_similarity").save(path)
            self.assertEqual(fvs.dbscan_file(path, 1, 2, block_rows=1), [0, 1, 0, 1, -1])
            self.assertEqual(fvs.dbscan_file(path, 1, 1, seed=42), [0, 1, 0, 1, 2])
            self.assertEqual(fvs.dbscan_file(path, 1), [-1] * 5)
            self.assertEqual(inspect.signature(fvs.dbscan_file).parameters["min_samples"].default, 5)

    def test_invalid_inputs_and_complete_checksum_even_without_possible_clusters(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "points.fvs"
            for threshold in (None, True, "0.8", float("nan"), float("inf"), -float("inf")):
                with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                    fvs.dbscan_file(path, threshold)
            for samples in (True, None, 0, -1, 2.5, "2"):
                with self.subTest(samples=samples), self.assertRaises(ValueError):
                    fvs.dbscan_file(path, 0, samples)
            with self.assertRaises(ValueError):
                fvs.dbscan_file(path, 0, block_rows=0)
            with self.assertRaises(FileNotFoundError):
                fvs.dbscan_file(path, 0)
            fvs.SimilarityIndex([[1.], [1.]], "cosine_similarity").save(path)
            path.write_bytes(path.read_bytes() + b"unexpected")
            with self.assertRaises(ValueError):
                fvs.dbscan_file(path, 0, 900)

    def test_matches_sklearn_on_precomputed_cosine_distances(self):
        try:
            import numpy as np
            from sklearn.cluster import DBSCAN
        except ImportError:
            self.skipTest("NumPy and scikit-learn are optional")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "points.fvs"
            rows = ([[1., x, 0.] for x in np.linspace(-.1, .1, 11)]
                    + [[0., 1., x] for x in np.linspace(-.1, .1, 9)] + [[-1., -1., -1.]])
            index = fvs.SimilarityIndex(rows, "cosine_similarity")
            index.save(path)
            dist = np.maximum(0, 1 - np.array(index.pairwise_similarity(seed=17)))
            np.fill_diagonal(dist, 0)
            expected = DBSCAN(eps=.1, min_samples=5, metric="precomputed").fit_predict(dist).tolist()
            self.assertEqual(expected, [0] * 11 + [1] * 9 + [-1])
            self.assertEqual(fvs.dbscan_file(path, .9, 5, seed=17, block_rows=3), expected)
