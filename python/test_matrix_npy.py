"""Validate the public NPY writers with NumPy's disk-backed reader."""

from pathlib import Path
import tempfile
import unittest

import fast_vector_similarity as fvs

try:
    import numpy as np
except ImportError:
    np = None


MEASURES = (
    "spearman_rho", "kendall_tau", "approximate_distance_correlation",
    "jensen_shannon_dependency_measure", "hoeffding_d", "normalized_mutual_information",
    "cosine_similarity", "distance_correlation", "pearson_correlation",
)


@unittest.skipIf(np is None, "NumPy is needed to read the exported arrays")
class NpyMatrixTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.queries, self.candidates, self.output = (
            Path(temp.name) / name for name in ("queries.fvs", "candidates.fvs", "scores.npy")
        )

    def assert_matrix(self, expected):
        mapped = np.load(self.output, mmap_mode="r", allow_pickle=False)
        self.assertEqual(mapped.dtype, np.dtype("<f8"))
        self.assertTrue(mapped.flags.c_contiguous)
        np.testing.assert_array_equal(mapped, np.asarray(expected, dtype="<f8"))

    def test_all_metrics_seed_and_unequal_final_blocks(self):
        for metric in MEASURES:
            with self.subTest(metric=metric):
                width = 1027 if metric == "approximate_distance_correlation" else 37
                rows = [[float((j * j + (i + 2) * j) % (i + 13) - 4)
                         for j in range(width)] for i in range(5)]
                rows[2] = [0.] * width
                queries = fvs.SimilarityIndex(rows[1:4], metric)
                candidates = fvs.SimilarityIndex(rows, metric)
                queries.save(self.queries)
                candidates.save(self.candidates)
                seed = fvs.write_score_matrix_npy(self.queries, self.candidates, self.output,
                                                  query_block_rows=2, candidate_block_rows=3)
                self.assert_matrix(candidates.scores_index(queries, seed=seed))
                for distances in (False, True):
                    used = fvs.write_pairwise_matrix_npy(self.candidates, self.output,
                                                         seed=seed, block_rows=2, distances=distances)
                    self.assertEqual(used, seed)
                    expected = (candidates.pairwise_distances if distances
                                else candidates.pairwise_similarity)(seed=seed)
                    self.assert_matrix(expected)

    def test_empty_axes_and_zero_dimensions(self):
        empty = fvs.CosineIndex([], dimensions=3)
        nonempty = fvs.CosineIndex([[1, 2, 3]])
        for q, c in ((empty, empty), (empty, nonempty), (nonempty, empty)):
            q.save(self.queries)
            c.save(self.candidates)
            fvs.write_score_matrix_npy(self.queries, self.candidates, self.output)
            self.assert_matrix(np.empty((len(q), len(c))))
        empty.save(self.queries)
        fvs.write_pairwise_matrix_npy(self.queries, self.output)
        self.assert_matrix(np.empty((0, 0)))
        zero = fvs.CosineIndex([[], []], dimensions=0)
        zero.save(self.queries)
        fvs.write_score_matrix_npy(self.queries, self.queries, self.output, seed=3)
        self.assert_matrix(zero.scores_index(zero))

    def test_publication_waits_for_both_checksums_even_with_an_empty_axis(self):
        for bad_path in (self.queries, self.candidates):
            for empty_opposite in (False, True):
                self.output.write_bytes(b"previous matrix")
                others = [] if empty_opposite else [[1, 2]]
                for path in (self.queries, self.candidates):
                    fvs.CosineIndex([[3, 4]] if path == bad_path else others, dimensions=2).save(path)
                data = bytearray(bad_path.read_bytes())
                data[-1] ^= 1
                bad_path.write_bytes(data)
                with self.assertRaises(ValueError):
                    fvs.write_score_matrix_npy(self.queries, self.candidates, self.output)
                with self.assertRaises(ValueError):
                    fvs.write_pairwise_matrix_npy(bad_path, self.output)
                self.assertEqual(self.output.read_bytes(), b"previous matrix")
                self.assertEqual(set(self.output.parent.iterdir()), {self.queries, self.candidates, self.output})

    def test_rejects_source_as_output_and_invalid_block_sizes(self):
        fvs.CosineIndex([[1, 2]]).save(self.queries)
        source = self.queries.read_bytes()
        with self.assertRaises(ValueError):
            fvs.write_score_matrix_npy(self.queries, self.queries, self.queries)
        with self.assertRaises(ValueError):
            fvs.write_pairwise_matrix_npy(self.queries, self.queries)
        self.assertEqual(self.queries.read_bytes(), source)
        for size in (True, 0, -1):
            with self.assertRaises(ValueError):
                fvs.write_pairwise_matrix_npy(self.queries, self.output, block_rows=size)
        self.assertFalse(self.output.exists())
