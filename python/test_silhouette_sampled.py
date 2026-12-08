"""Selected silhouettes use the full clustering and original pair streams."""

import concurrent.futures
import tempfile
import unittest
from pathlib import Path

import fast_vector_similarity as fvs

try:
    import numpy as np
except ImportError:
    np = None


class SampledSilhouetteTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "corpus.fvs"
        self.labels = ["first", "first", ("singleton", 4), -7, -7, "first"]

    def save(self, measure="cosine_similarity"):
        width = 1013 if measure == "approximate_distance_correlation" else 41
        rows = [[float((j*j + (r+2)*j + 3*r) % (31+r)) for j in range(width)]
                for r in range(len(self.labels))]
        fvs.SimilarityIndex(rows, measure).save(self.path)

    def test_every_metric_preserves_full_coefficients_order_duplicates_and_seed(self):
        selected = [5, 0, 2, 5]
        for metric in ("cosine_similarity", "pearson_correlation", "kendall_tau", "spearman_rho",
                       "hoeffding_d", "distance_correlation", "approximate_distance_correlation",
                       "jensen_shannon_dependency_measure", "normalized_mutual_information"):
            self.save(metric)
            full = fvs.silhouette_samples_file(self.path, self.labels, block_rows=3, seed=219)
            expected = [full[i] for i in selected]
            # Match the requested-order Rust reduction across Python versions.
            expected_total = 0.0
            for coefficient in expected:
                expected_total += coefficient
            for block in (1, 2, 8):
                with self.subTest(metric=metric, block=block):
                    actual = fvs.silhouette_samples_file(
                        self.path, self.labels, sample_indices=selected, block_rows=block, seed=219)
                    self.assertEqual([x.hex() for x in actual], [x.hex() for x in expected])
                    mean = fvs.silhouette_score_file(
                        self.path, self.labels, sample_indices=selected, block_rows=block, seed=219)
                    self.assertEqual(mean, expected_total / len(expected))
            self.assertEqual(fvs.silhouette_samples_file(
                self.path, self.labels, seed=219, sample_indices=None), full)
            self.assertEqual(fvs.silhouette_score_file(
                self.path, self.labels, seed=219, sample_indices=list(range(6))),
                fvs.silhouette_score_file(self.path, self.labels, seed=219))

    def test_one_anchor_still_compares_with_every_member_of_every_cluster(self):
        self.save()
        full = fvs.silhouette_samples_file(self.path, self.labels)
        for selected in ([0], [2], [1, 5, 1]):
            self.assertEqual(fvs.silhouette_samples_file(
                self.path, self.labels, sample_indices=selected), [full[i] for i in selected])
        self.assertEqual(fvs.silhouette_score_file(self.path, self.labels, sample_indices=[0]), full[0])
        self.assertEqual(fvs.silhouette_samples_file(self.path, self.labels, sample_indices=[]), [])
        with self.assertRaisesRegex(ValueError, "at least one row"):
            fvs.silhouette_score_file(self.path, self.labels, sample_indices=[])

    def test_selection_schema_labels_and_complete_snapshot_validation(self):
        self.save()
        for function in (fvs.silhouette_samples_file, fvs.silhouette_score_file):
            for invalid in ([6], [-1], [True], [1.5], [[0]], 0, "0", [1j]):
                with self.subTest(function=function.__name__, invalid=invalid):
                    with self.assertRaises(ValueError):
                        function(self.path, self.labels, sample_indices=invalid)
            for labels in ([0] * 6, list(range(6)), [0, 0, 1]):
                with self.assertRaises(ValueError):
                    function(self.path, labels, sample_indices=[])
            with self.assertRaises(ValueError):
                function(self.path, self.labels, sample_indices=[0], block_rows=0)
        original = self.path.read_bytes()
        for bad in (original[:-1], original + b"trailing",
                    original[:-1] + bytes([original[-1] ^ 1])):
            self.path.write_bytes(bad)
            for selected in ([], [0], [5, 0, 5]):
                with self.assertRaises(ValueError):
                    fvs.silhouette_samples_file(self.path, self.labels, sample_indices=selected,
                                                block_rows=1)

    def test_undefined_unrequested_pairs_do_not_block_valid_anchors(self):
        rows = [[0.] * 6, [1.] * 6, [0., 1., 0., 1., 0., 1.], [1., 0., 1., 0., 1., 0.]]
        fvs.SimilarityIndex(rows, "normalized_mutual_information").save(self.path)
        labels = ["a", "a", "b", "b"]
        with self.assertRaises(ValueError):
            fvs.silhouette_samples_file(self.path, labels)
        self.assertEqual(fvs.silhouette_samples_file(self.path, labels, sample_indices=[3, 2, 3]),
                         [1., 1., 1.])
        with self.assertRaisesRegex(ValueError, "rows 0 and 1"):
            fvs.silhouette_samples_file(self.path, labels, sample_indices=[0])

    @unittest.skipIf(np is None, "NumPy is optional")
    def test_numpy_selection_layouts_and_concurrent_reads(self):
        self.save()
        ids = np.array([5, 99, 2, 99, 0, 99, 5, 99], dtype=np.int64)[::2]
        labels = np.asarray([0, 0, 1, 2, 2, 0], dtype=np.int64)
        expected = fvs.silhouette_samples_file(self.path, labels, sample_indices=ids.tolist())
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(fvs.silhouette_samples_file, self.path, labels,
                                   sample_indices=ids, block_rows=2) for _ in range(6)]
            self.assertTrue(all(f.result() == expected for f in futures))
        for invalid in (np.empty((0, 1), dtype=int), np.array([True]), np.array([1.5])):
            with self.assertRaises(ValueError):
                fvs.silhouette_samples_file(self.path, labels, sample_indices=invalid)


if __name__ == "__main__":
    unittest.main()
