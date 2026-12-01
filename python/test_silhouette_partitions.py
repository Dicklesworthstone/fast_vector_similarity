import tempfile
import unittest
from pathlib import Path

import fast_vector_similarity as fvs


class PartitionComparisonTests(unittest.TestCase):
    def test_one_pass_matches_independent_cluster_evaluations(self):
        # Above the sampling cap so using a different stream per partition is detectable.
        rows = [[(j*j + r*j + r*r) % (39+r) for j in range(1013)] for r in range(7)]
        partitions = [["a", "a", "b", "b", "c", "c", "a"], [4, 4, 4, 4, 4, 4, 1]]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "corpus"
            for measure in ("cosine_similarity", "approximate_distance_correlation"):
                fvs.SimilarityIndex(rows, measure).save(path)
                expected = [fvs.silhouette_score_file(path, p, block_rows=2, seed=123) for p in partitions]
                for size in (1, 3, 9):
                    got = fvs.silhouette_scores_file(path, (iter(p) for p in partitions), block_rows=size, seed=123)
                    self.assertEqual(got, expected)
                self.assertEqual(fvs.silhouette_scores_file(path, partitions[::-1], seed=123), expected[::-1])

    def test_invalid_or_corrupt_inputs_return_no_partial_scores(self):
        labels = [0, 0, 1, 1]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "corpus"
            fvs.CosineIndex([[1, 0], [1, 1], [-1, 0], [-1, 1]]).save(path)
            for invalid in ([], [labels, [1, 2]], [labels, [0]*4], [labels, [0, 1, 2, 3]]):
                with self.assertRaises(ValueError):
                    fvs.silhouette_scores_file(path, invalid)
            path.write_bytes(path.read_bytes() + b"x")
            with self.assertRaises(ValueError):
                fvs.silhouette_scores_file(path, [labels, labels], block_rows=1)
