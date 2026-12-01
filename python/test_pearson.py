import math
import unittest

import fast_vector_similarity as fvs


class PearsonTests(unittest.TestCase):
    def test_offset_and_degenerate_rows_in_native_search(self):
        x = [2.0**52 + i for i in range(4)]
        y = [0., 2., 1., 3.]
        name = "pearson_correlation"
        self.assertAlmostEqual(fvs.compute_vector_similarity_stats(x, y, name)[name], 0.8)
        rows = [y, [7.] * 4, [-v for v in x]]
        index = fvs.SimilarityIndex(rows, name)
        scores = index.scores(x)
        self.assertAlmostEqual(scores[0], 0.8)
        self.assertTrue(math.isnan(scores[1]))
        self.assertAlmostEqual(scores[2], -1.)
        self.assertEqual([i for i, _ in index.top_k(x, 3)], [0, 2])
