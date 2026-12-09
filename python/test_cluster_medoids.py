from pathlib import Path
import tempfile
import unittest

import fast_vector_similarity as fvs


class ClusterMedoidTests(unittest.TestCase):
    def test_hashable_labels_and_original_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.fvs"
            rows = [[1, 0], [0, 0], [0, 1], [1, 1], [1, 1]]
            fvs.SimilarityIndex(rows).save(path)
            group = ("topic", 7)
            labels = [group, None, group, group, group]
            self.assertEqual(list(fvs.cluster_medoids_file(
                path, iter(labels), seed=71, block_rows=2).items()), [(group, 3), (None, 1)])
            for invalid in ([0, 1], [[0]] * 5, "abcde"):
                with self.assertRaises(ValueError):
                    fvs.cluster_medoids_file(path, invalid)
            with self.assertRaisesRegex(ValueError, "rows 0 and 1"):
                fvs.cluster_medoids_file(path, [1, 1, 2, 2, 2])

    def test_empty_and_one_cluster(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.fvs"
            fvs.SimilarityIndex([], dimensions=2).save(path)
            self.assertEqual(fvs.cluster_medoids_file(path, []), {})
            fvs.SimilarityIndex([[1, 0], [0, 1]]).save(path)
            self.assertEqual(fvs.cluster_medoids_file(path, ["a", "a"]), {"a": 0})
