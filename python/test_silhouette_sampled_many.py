"""Compare clusterings with shared exact silhouettes for selected original rows."""

import concurrent.futures
import tempfile
import unittest
from pathlib import Path

import fast_vector_similarity as fvs

try:
    import numpy as np
except ImportError:
    np = None


class SampledSilhouetteComparisonTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "corpus.fvs"
        self.labelings = [
            ["first", "first", ("singleton", 4), -7, -7, "first"],
            [0, 1, 0, 1, 0, 1],
            [None, None, None, "rest", "rest", "rest"],
        ]

    def save(self, measure="cosine_similarity", dimensions=31):
        rows = [[float((j*j + (r+2)*j + 3*r) % (31+r)) for j in range(dimensions)]
                for r in range(6)]
        fvs.SimilarityIndex(rows, measure).save(self.path)

    def assert_same_bits(self, actual, expected):
        self.assertEqual([x.hex() for x in actual], [x.hex() for x in expected])

    def test_all_measures_match_full_population_coefficients_and_keep_default_behavior(self):
        selected = [5, 0, 2, 5, 1]
        for metric in ("cosine_similarity", "pearson_correlation", "kendall_tau", "spearman_rho",
                       "hoeffding_d", "distance_correlation", "approximate_distance_correlation",
                       "jensen_shannon_dependency_measure", "normalized_mutual_information"):
            self.save(metric)
            expected = []
            for labels in self.labelings:
                full = fvs.silhouette_samples_file(self.path, labels, block_rows=3, seed=219)
                # Python 3.12's sum uses compensated float summation. The API
                # intentionally preserves its existing sequential Rust mean.
                total = 0.0
                for row in selected:
                    total += full[row]
                expected.append(total / len(selected))
            for block in (1, 2, 8):
                with self.subTest(metric=metric, block=block):
                    actual = fvs.silhouette_scores_file(
                        self.path, self.labelings, sample_indices=selected, block_rows=block, seed=219)
                    self.assert_same_bits(actual, expected)
            full_means = fvs.silhouette_scores_file(self.path, self.labelings, block_rows=2, seed=219)
            self.assert_same_bits(
                fvs.silhouette_scores_file(self.path, self.labelings, seed=219, sample_indices=None),
                full_means)
            self.assert_same_bits(
                fvs.silhouette_scores_file(self.path, self.labelings, seed=219, sample_indices=range(6)),
                full_means)

    def test_sampling_streams_share_one_seed_and_duplicate_weights_preserve_request_order(self):
        self.save("approximate_distance_correlation", dimensions=1037)
        partitions = [self.labelings[0], self.labelings[1], self.labelings[0]]
        for selected in ([5, 0, 5, 1, 4, 1], [1, 1, 4, 5, 0, 5], [5, 5, 5], [0]):
            expected = [fvs.silhouette_score_file(
                self.path, labels, sample_indices=selected, block_rows=3, seed=91)
                for labels in partitions]
            self.assert_same_bits(fvs.silhouette_scores_file(
                self.path, partitions, sample_indices=selected, block_rows=2, seed=91), expected)
        unseeded = fvs.silhouette_scores_file(
            self.path, partitions, sample_indices=[5, 1, 4, 5], block_rows=2)
        self.assertEqual(unseeded[0].hex(), unseeded[2].hex())

    def test_one_anchor_uses_every_original_cluster_member(self):
        fvs.SimilarityIndex([[1., 0.], [1., 1.], [0., 1.], [-1., 0.]],
                            "cosine_similarity").save(self.path)
        labelings = [[0, 0, 1, 1], [0, 1, 1, 1]]
        actual = fvs.silhouette_scores_file(self.path, labelings, sample_indices=[0])
        within = 1.0 - 1.0 / (2.0 ** 0.5)
        between = (1.0 + 2.0) / 2.0
        self.assertAlmostEqual(actual[0], (between - within) / between, places=14)
        self.assertEqual(actual[1], 0.0)

    def test_invalid_selections_and_invalid_partitions_fail_with_value_errors(self):
        self.save()
        for invalid in ([], [6], [-1], [True], [1.5], [[0]], 0, "0", [1j]):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    fvs.silhouette_scores_file(self.path, self.labelings, sample_indices=invalid)
        with self.assertRaisesRegex(ValueError, "at least one row"):
            fvs.silhouette_scores_file(self.path, self.labelings, sample_indices=[])
        for partitions in ([], [[0]*6], [list(range(6))], [[0, 0, 1]],
                           [self.labelings[0], [0]*6], [[0]*6, self.labelings[0]],
                           [[[], []]], 0):
            with self.subTest(partitions=partitions):
                with self.assertRaises(ValueError):
                    fvs.silhouette_scores_file(self.path, partitions, sample_indices=[0])
        for options in ({"block_rows": 0}, {"block_rows": True}, {"seed": -1}, {"seed": True}):
            with self.assertRaises(ValueError):
                fvs.silhouette_scores_file(self.path, self.labelings, sample_indices=[0], **options)

    def test_corrupt_unselected_input_fails_before_any_means_are_returned(self):
        self.save()
        original = self.path.read_bytes()
        for bad in (original[:40], original[:-1], original + b"trailing",
                    original[:-1] + bytes([original[-1] ^ 1])):
            self.path.write_bytes(bad)
            for selected in ([0], [5, 0, 5]):
                with self.assertRaises(ValueError):
                    fvs.silhouette_scores_file(
                        self.path, self.labelings, sample_indices=selected, block_rows=1)

    def test_undefined_unrequested_distances_do_not_block_any_partition(self):
        rows = [[0.] * 6, [1.] * 6, [0., 1., 0., 1., 0., 1.], [1., 0., 1., 0., 1., 0.]]
        fvs.SimilarityIndex(rows, "normalized_mutual_information").save(self.path)
        labelings = [["a", "a", "b", "b"], [0, 1, 0, 1]]
        with self.assertRaises(ValueError):
            fvs.silhouette_scores_file(self.path, labelings)
        selected = [3, 2, 3]
        expected = [fvs.silhouette_score_file(self.path, labels, sample_indices=selected)
                    for labels in labelings]
        self.assert_same_bits(fvs.silhouette_scores_file(
            self.path, labelings, sample_indices=selected), expected)
        with self.assertRaisesRegex(ValueError, "rows 0 and 1"):
            fvs.silhouette_scores_file(self.path, labelings, sample_indices=[0])

    @unittest.skipIf(np is None, "NumPy is optional")
    def test_numpy_layouts_iterable_partitions_and_concurrent_reads(self):
        self.save()
        ids = np.array([5, 99, 2, 99, 0, 99, 5, 99], dtype=np.int64)[::2]
        labelings = np.array([[0, 0, 1, 2, 2, 0], [0, 1, 0, 1, 0, 1]], dtype=np.int64)[:, ::-1]
        expected = fvs.silhouette_scores_file(
            self.path, labelings.tolist(), sample_indices=ids.tolist(), seed=6)
        self.assert_same_bits(fvs.silhouette_scores_file(
            self.path, (labels for labels in labelings), sample_indices=ids, seed=6), expected)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(
                fvs.silhouette_scores_file, self.path, labelings,
                sample_indices=ids, block_rows=2, seed=6) for _ in range(6)]
            for future in futures:
                self.assert_same_bits(future.result(), expected)
        for invalid in (np.empty((0, 1), dtype=int), np.array([True]), np.array([1.5])):
            with self.assertRaises(ValueError):
                fvs.silhouette_scores_file(self.path, labelings, sample_indices=invalid)


if __name__ == "__main__":
    unittest.main()
