"""Density parameter sweeps on a single pinned snapshot."""

from pathlib import Path
import tempfile
import unittest

import fast_vector_similarity as fvs


class CutoffSweepTests(unittest.TestCase):
    def test_order_noise_components_and_repeated_cutoffs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "embeddings.fvs"
            fvs.SimilarityIndex([[1., 0.], [1., 0.], [0., 1.], [0., 0.]],
                                "cosine_similarity").save(path)
            cutoffs = [1., 0., 2., 1.]
            labels = fvs.dbscan_file_many(path, cutoffs, 2, block_rows=1)
            self.assertEqual(labels, [[0, 0, -1, -1], [0, 0, 0, -1], [-1] * 4,
                                      [0, 0, -1, -1]])
            self.assertEqual(fvs.dbscan_file_many(path, cutoffs, 1, block_rows=3),
                             [fvs.dbscan_file(path, t, 1) for t in cutoffs])
            self.assertEqual(fvs.dbscan_file_many(path, cutoffs), [[-1] * 4] * 4)

    def test_invalid_cutoffs_fail_before_open(self):
        for cutoffs in ([], None, 1., [True], [[1.]], [float("nan")], [float("inf")]):
            with self.subTest(cutoffs=cutoffs), self.assertRaises(ValueError):
                fvs.dbscan_file_many("missing.fvs", cutoffs)
