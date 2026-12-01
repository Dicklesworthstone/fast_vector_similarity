"""Cluster evaluation over a saved corpus follows its seeded distance matrix."""
import math
from pathlib import Path
import tempfile
import unittest

import fast_vector_similarity as fvs


def dense_silhouettes(distances, labels):
    groups = {}
    for row, label in enumerate(labels):
        groups.setdefault(label, []).append(row)
    samples = []
    for row, label in enumerate(labels):
        others = [i for i in groups[label] if i != row]
        if not others:
            samples.append(0.)
            continue
        within = math.fsum(distances[row][i] for i in others) / len(others)
        between = min(math.fsum(distances[row][i] for i in members) / len(members)
                      for other_label, members in groups.items() if other_label != label)
        samples.append((between - within) / max(between, within) if max(between, within) else 0.)
    return samples


class SilhouetteFileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "corpus.fvs"

    def test_all_measures_against_dense_definition_and_seeded_replay(self):
        labels = ["first", "first", ("singleton", 4), -7, -7, "first"]
        for metric in ("cosine_similarity", "pearson_correlation", "kendall_tau", "spearman_rho",
                       "hoeffding_d", "distance_correlation", "approximate_distance_correlation",
                       "jensen_shannon_dependency_measure", "normalized_mutual_information"):
            width = 1013 if metric == "approximate_distance_correlation" else 41
            rows = [[float((j*j + (r+2)*j + 3*r) % (31+r)) for j in range(width)]
                    for r in range(len(labels))]
            index = fvs.SimilarityIndex(rows, metric)
            index.save(self.path)
            expected = dense_silhouettes(index.pairwise_distances(seed=219), labels)
            first = fvs.silhouette_samples_file(self.path, labels, block_rows=1, seed=219)
            for block in (1, 4, 20):
                with self.subTest(metric=metric, block=block):
                    actual = fvs.silhouette_samples_file(self.path, labels, block_rows=block, seed=219)
                    self.assertEqual(actual, first)
                    self.assertEqual(len(actual), len(expected))
                    for got, want in zip(actual, expected):
                        self.assertAlmostEqual(got, want, places=12)
                    self.assertEqual(actual[2], 0.)
                    mean = fvs.silhouette_score_file(self.path, labels, block_rows=block, seed=219)
                    self.assertAlmostEqual(mean, math.fsum(expected) / len(expected), places=12)

    def test_sklearn_cosine_oracle_and_strided_numpy_integer_labels(self):
        try:
            import numpy as np
            from sklearn.metrics import silhouette_samples, silhouette_score
        except ImportError:
            self.skipTest("scikit-learn and NumPy are required for this oracle")
        rows = [[1., 0.], [.8, .2], [-1., 0.], [-.9, -.25], [0., 1.], [0., -1.]]
        labels = np.array([-7, 99, 13, 99, -7, 99, 13, 99, 240, 99, 240, 99], dtype=np.int64)[::2]
        fvs.CosineIndex(rows).save(self.path)
        expected = silhouette_samples(rows, labels, metric="cosine")
        np.testing.assert_allclose(fvs.silhouette_samples_file(self.path, labels), expected,
                                   rtol=0., atol=1e-13)
        self.assertAlmostEqual(fvs.silhouette_score_file(self.path, labels),
                               silhouette_score(rows, labels, metric="cosine"), places=13)
        self.assertLess(min(expected), 0.)

    def test_coincident_clusters_and_singletons_are_zero(self):
        fvs.CosineIndex([[1., 0.]] * 4).save(self.path)
        labels = [None, None, "other", b"one"]
        self.assertEqual(fvs.silhouette_samples_file(self.path, iter(labels)), [0.] * 4)
        self.assertEqual(fvs.silhouette_score_file(self.path, labels), 0.)

    def test_bad_labels_corruption_and_undefined_distances(self):
        fvs.CosineIndex([[1., 0.], [-1., 0.], [1., 1.], [1., 2.]]).save(self.path)
        for function in (fvs.silhouette_score_file, fvs.silhouette_samples_file):
            for invalid in ("aabb", b"aabb", 5, [8, 8, 8, 8], [1, 2, 3, 4],
                            [1, 1, 2], [1, [], 2, 2]):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    function(self.path, invalid)
            with self.assertRaises(ValueError):
                function(self.path, [1, 1, 2, 2], block_rows=0)
        original = self.path.read_bytes()
        self.path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        for function in (fvs.silhouette_score_file, fvs.silhouette_samples_file):
            with self.assertRaises(ValueError):
                function(self.path, [1, 1, 2, 2], block_rows=1)
        fvs.CosineIndex([[1., 0.], [0., 0.], [.5, .5], [-1., 0.]]).save(self.path)
        for function in (fvs.silhouette_score_file, fvs.silhouette_samples_file):
            with self.assertRaisesRegex(ValueError, r"rows (0 and 1|1 and 0)"):
                function(self.path, [1, 1, 2, 2], block_rows=2)
        try:
            import numpy as np
        except ImportError:
            return
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            fvs.silhouette_score_file(self.path, np.zeros((4, 1), dtype=int))
