"""SciPy-compatible packed pairwise files use the strict upper triangle."""
from pathlib import Path
import struct
import tempfile
import unittest

import fast_vector_similarity as fvs

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "NumPy is required to inspect the file")
class CondensedNpyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.index = Path(temp.name) / "index.fvs"
        self.output = Path(temp.name) / "pairs.npy"

    def check(self, expected):
        values = np.load(self.output, mmap_mode="r", allow_pickle=False)
        self.assertEqual(values.dtype, np.dtype("<f8"))
        self.assertEqual(values.shape, (len(expected),))
        self.assertEqual(self.output.stat().st_size, values.offset + 8 * len(expected))
        np.testing.assert_array_equal(values, expected)

    def test_all_metrics_modes_seeds_and_tile_boundaries(self):
        for metric in ("cosine_similarity", "pearson_correlation", "kendall_tau", "spearman_rho",
                       "hoeffding_d", "normalized_mutual_information", "jensen_shannon_dependency_measure",
                       "distance_correlation", "approximate_distance_correlation"):
            width = 1019 if metric == "approximate_distance_correlation" else 37
            rows = [[float((j*j + (i+2)*j + 3*i) % 29) for j in range(width)] for i in range(7)]
            rows[3] = [0.] * width
            index = fvs.SimilarityIndex(rows, metric)
            index.save(self.index)
            for block in (1, 3, 20):
                with self.subTest(metric=metric, block=block):
                    seed = fvs.write_pairwise_condensed_npy(self.index, self.output, block_rows=block)
                    self.check(index.pairwise_distances_condensed(seed=seed))
                    replay = fvs.write_pairwise_condensed_npy(self.index, self.output, seed=seed,
                                                               block_rows=block, distances=False)
                    self.assertEqual(replay, seed)
                    self.check(index.pairwise_similarity_condensed(seed=seed))

    def test_empty_singleton_and_validation_before_publication(self):
        for rows in ([], [[2., 3.]], [[2., 3.], [-1., 3.], [1., 1.]]):
            index = fvs.CosineIndex(rows, dimensions=2)
            index.save(self.index)
            fvs.write_pairwise_condensed_npy(self.index, self.output)
            self.check(index.pairwise_distances_condensed())
            before = self.output.read_bytes()
            self.index.write_bytes(self.index.read_bytes() + b"trailing")
            with self.assertRaises(ValueError):
                fvs.write_pairwise_condensed_npy(self.index, self.output, block_rows=1)
            self.assertEqual(self.output.read_bytes(), before)
            self.assertEqual(set(self.output.parent.iterdir()), {self.index, self.output})

    def test_extent_and_output_alias_validation(self):
        fvs.CosineIndex([[1., 2.]]).save(self.index)
        original = self.index.read_bytes()
        with self.assertRaises(ValueError):
            fvs.write_pairwise_condensed_npy(self.index, self.index)
        self.assertEqual(self.index.read_bytes(), original)
        with self.assertRaises(ValueError):
            fvs.write_pairwise_condensed_npy(self.index, self.output, block_rows=0)
        # A legal zero-width legacy Hoeffding header can describe more pairs
        # than fit a file, even though the snapshot has no coordinate payload.
        body = struct.pack("<8sI4BQQQ", b"FVSIDX\0\0", 1, 5, 0, 0, 0, 2**31, 0, 0)
        checksum = 0xcbf29ce484222325
        for byte in body:
            checksum = ((checksum ^ byte) * 0x100000001b3) & (2**64 - 1)
        self.index.write_bytes(body + struct.pack("<Q", checksum))
        with self.assertRaisesRegex(ValueError, "file offset limit"):
            fvs.write_pairwise_condensed_npy(self.index, self.output)
        self.assertFalse(self.output.exists())

    def test_scipy_linkage_accepts_exported_distances(self):
        try:
            from scipy.cluster.hierarchy import linkage
            from scipy.spatial.distance import squareform
        except ImportError:
            self.skipTest("SciPy is unavailable")
        rows = [[1., 1.], [3., 0.], [1., -1.], [0., 2.], [-1., 1.]]
        index = fvs.CosineIndex(rows)
        index.save(self.index)
        fvs.write_pairwise_condensed_npy(self.index, self.output, block_rows=2)
        mapped = np.load(self.output, mmap_mode="r", allow_pickle=False)
        expected = np.array(index.pairwise_distances())
        np.testing.assert_array_equal(squareform(mapped), expected)
        np.testing.assert_array_equal(linkage(mapped, method="average"),
                                      linkage(squareform(expected), method="average"))
