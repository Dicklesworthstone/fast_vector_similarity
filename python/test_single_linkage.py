"""Exact reusable single-linkage cuts over saved indexes."""

import math
from pathlib import Path
import tempfile
import unittest

import fast_vector_similarity as fvs


class SingleLinkageTests(unittest.TestCase):
    def test_chain_ties_and_isolates_with_detached_repeated_cuts(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vectors.fvs"
            rows = [[1., 0.], [1., 1.], [0., 1.], [1., 0.], [0., 0.]]
            fvs.SimilarityIndex(rows).save(path)
            forest = fvs.single_linkage_file(path, seed=17, block_rows=2)
            self.assertEqual(forest.total_rows, 5)
            self.assertEqual(forest.seed, 17)
            links = forest.edges()
            self.assertEqual([(i, j) for i, j, _ in links], [(0, 3), (0, 1), (1, 2)])
            for cutoff in [1.1, 1., links[1][2], 0., -2.]:
                self.assertEqual(forest.cut(cutoff), fvs.connected_components_file(
                    path, cutoff, seed=17, block_rows=3))
            path.unlink()
            self.assertEqual(forest.cut(1.), [0, 1, 2, 0, 4])
            self.assertEqual(forest.cut(0.70), [0, 0, 0, 0, 4])
            links.clear()
            self.assertEqual(len(forest.edges()), 3)
            self.assertEqual(forest.minimum_clusters, 2)
            self.assertEqual(forest.cut_count(3), [0, 0, 2, 0, 4])
            for count in [0, 1, 6, True, None, -1, 3.5]:
                with self.assertRaises(ValueError):
                    forest.cut_count(count)
            with self.assertRaisesRegex(ValueError, "connected"):
                forest.linkage_matrix()

    def test_tied_merges_split_by_cluster_count_and_form_internal_nodes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ties.fvs"
            fvs.SimilarityIndex([[1., 0.]] * 4).save(path)
            forest = fvs.single_linkage_file(path, block_rows=2)
            path.unlink()
            self.assertEqual(forest.minimum_clusters, 1)
            self.assertEqual(forest.cut(1.), [0, 0, 0, 0])
            self.assertEqual(forest.cut_count(3), [0, 0, 2, 3])
            self.assertEqual(forest.cut_count(2), [0, 0, 0, 3])
            self.assertEqual(forest.linkage_matrix(), [
                [0., 1., 0., 2.], [2., 4., 0., 3.], [3., 5., 0., 4.],
            ])

    def test_scipy_hierarchy_matches_dense_single_linkage(self):
        try:
            from scipy.cluster.hierarchy import is_valid_linkage, linkage, to_tree
        except ImportError:
            self.skipTest("SciPy is optional")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "hierarchy.fvs"
            rows = [[math.cos(t), math.sin(t)] for t in [0., .06, .5, .64, 1.8]]
            index = fvs.SimilarityIndex(rows)
            index.save(path)
            forest = fvs.single_linkage_file(path, seed=9, block_rows=2)
            actual = forest.linkage_matrix()
            self.assertTrue(is_valid_linkage(actual))
            self.assertEqual(to_tree(actual).count, len(rows))
            expected = linkage(index.pairwise_distances_condensed(seed=9), method="single")
            self.assertEqual(actual, expected.tolist())

    def test_validation_and_empty_graphs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "empty.fvs"
            fvs.SimilarityIndex([], dimensions=8).save(path)
            forest = fvs.single_linkage_file(path)
            self.assertEqual(forest.edges(), [])
            self.assertEqual(forest.cut(0.), [])
            self.assertEqual(forest.minimum_clusters, 0)
            self.assertEqual(forest.cut_count(0), [])
            self.assertEqual(forest.linkage_matrix(), [])
            for invalid in [None, True, math.nan, math.inf, -math.inf]:
                with self.assertRaises(ValueError):
                    forest.cut(invalid)
            with self.assertRaises(ValueError):
                fvs.single_linkage_file(path, block_rows=0)
            with self.assertRaises(ValueError):
                fvs.single_linkage_file(path, seed=-1)
            path.write_bytes(path.read_bytes() + b'x')
            with self.assertRaises(ValueError):
                fvs.single_linkage_file(path)
