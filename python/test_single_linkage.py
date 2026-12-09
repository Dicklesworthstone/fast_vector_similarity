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

    def test_validation_and_empty_graphs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "empty.fvs"
            fvs.SimilarityIndex([], dimensions=8).save(path)
            forest = fvs.single_linkage_file(path)
            self.assertEqual(forest.edges(), [])
            self.assertEqual(forest.cut(0.), [])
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
