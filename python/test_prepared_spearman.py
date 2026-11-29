"""Prepared Spearman parity, tied-rank references, and native input snapshots."""

from array import array
import concurrent.futures
import json
import math
import sys
import unittest

import fast_vector_similarity as fvs

try:
    import numpy as np
except ImportError:
    np = None


MEASURE = "spearman_rho"


def reference(x, y):
    def midranks(values):
        return [sum(other < value for other in values)
                + (sum(other == value for other in values) + 1) / 2.0
                for value in values]

    if len(x) < 2:
        return math.nan
    rx, ry = midranks(x), midranks(y)
    mean = (len(x) + 1) / 2.0
    covariance = sum((a - mean) * (b - mean) for a, b in zip(rx, ry))
    vx = sum((rank - mean) ** 2 for rank in rx)
    vy = sum((rank - mean) ** 2 for rank in ry)
    if vx == 0.0 or vy == 0.0:
        return math.nan
    return max(-1.0, min(1.0, covariance / math.sqrt(vx) / math.sqrt(vy)))


def json_scores(query, rows):
    params = dict(query=query, candidates=rows, similarity_measure=MEASURE)
    return json.loads(fvs.py_compute_batch_similarity_stats(json.dumps(params)))["scores"]


def ranked(scores, k):
    return sorted(((i, score) for i, score in enumerate(scores) if math.isfinite(score)),
                  key=lambda match: (-match[1], match[0]))[:k]


class PreparedSpearmanTests(unittest.TestCase):
    def assert_scores(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for value, reference_score in zip(actual, expected):
            if reference_score is None or math.isnan(reference_score):
                self.assertTrue(value is None or math.isnan(value))
            else:
                # Finite results retain the exact scalar arithmetic order.
                self.assertEqual(value, reference_score)

    def test_scalar_batch_and_prepared_index_match_quadratic_tied_ranks(self):
        queries = [[float((i * 7 + i * i + j * 3) % 11) for i in range(29)]
                   for j in range(4)]
        rows = [[float((i * (j + 3) + i * i + j * 5) % 13) for i in range(29)]
                for j in range(9)]
        rows.append([2.0] * 29)
        index = fvs.SimilarityIndex(rows, MEASURE)
        expected_many = []
        for query in queries:
            expected = [reference(query, row) for row in rows]
            for row, score in zip(rows, expected):
                params = dict(vector_1=query, vector_2=row, similarity_measure=MEASURE)
                result = json.loads(fvs.py_compute_vector_similarity_stats(json.dumps(params)))
                self.assert_scores([result[MEASURE]], [score])
            self.assert_scores(json_scores(query, rows), expected)
            self.assert_scores(index.scores(query), expected)
            self.assertEqual(index.top_k(query, 5), ranked(expected, 5))
            expected_many.append(expected)
        for actual, expected in zip(index.scores_many(queries), expected_many):
            self.assert_scores(actual, expected)
        self.assertEqual(index.top_k_many(queries, 5), [ranked(scores, 5) for scores in expected_many])

    def test_ranked_snapshot_preserves_extreme_values_ties_and_source_ownership(self):
        query = [-3.0, -1.0, -0.0, 0.0, 1.0, 1.0, 3.0]
        base = [3.0, 0.0, -2.0, -2.0, 1.0, 0.0, -1.0]
        scales = [math.ulp(0.0), sys.float_info.min, 1.0, sys.float_info.max / 4.0]
        rows = [array("d", [value * scale for value in base]) for scale in scales]
        expected = [reference(query, base)] * len(rows)
        index = fvs.SimilarityIndex(rows, MEASURE)
        for row in rows:
            row[:] = array("d", [0.0] * len(row))
        for scale in scales:
            scaled_query = array("d", [value * scale for value in query])
            self.assert_scores(index.scores(scaled_query), expected)
            self.assertEqual(index.top_k(scaled_query, 10), ranked(expected, 10))

    def test_constant_and_too_short_inputs_remain_undefined(self):
        for rows, query in (([[], []], []), ([[1.0], [2.0]], [3.0]),
                            ([[0.0, 0.0], [2.0, 2.0]], [1.0, 3.0]),
                            ([[1.0, 2.0], [3.0, 1.0]], [7.0, 7.0])):
            index = fvs.SimilarityIndex(rows, MEASURE)
            self.assert_scores(index.scores(query), [math.nan] * len(rows))
            self.assertEqual(index.top_k(query, 10), [])
            self.assertEqual(json_scores(query, rows), [None] * len(rows))
        index = fvs.SimilarityIndex([[1.0, 2.0, 3.0]], MEASURE)
        for invalid in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                index.top_k([1.0, 2.0, invalid], 0)

    def test_one_prepared_index_supports_concurrent_and_regrouped_queries(self):
        rows = [[float((i * (j + 5) + i * i + j * 3) % 17) for i in range(41)]
                for j in range(11)]
        queries = [[float((i * 13 + j * 7) % 19) for i in range(41)] for j in range(5)]
        index = fvs.SimilarityIndex(rows, MEASURE)
        expected = [ranked([reference(query, row) for row in rows], 4) for query in queries]
        self.assertEqual(index.top_k_many(queries, 4, seed=17), expected)
        self.assertEqual(index.top_k_many(queries[::-1], 4, seed=0), expected[::-1])
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            self.assertEqual(list(executor.map(lambda query: index.top_k(query, 4), queries)), expected)


@unittest.skipIf(np is None, "NumPy optional; standard-library buffer coverage always runs")
class NumpyPreparedSpearmanTests(unittest.TestCase):
    assert_scores = PreparedSpearmanTests.assert_scores

    def test_ranking_preserves_strided_and_column_major_logical_coordinates(self):
        corpus = np.array([[3, 0, -1, 1, 0, 2], [0, 1, 1, -2, 3, 2],
                           [-3, 0, 1, -1, 0, -2], [1, 1, 1, 1, 1, 1]], dtype=np.float64)
        queries = np.array([[0, 1, 3, 1, -1, 2], [2, 0, -1, -1, 3, 1]], dtype=np.float64)
        expected = [[reference(query.tolist(), row.tolist()) for row in corpus] for query in queries]
        padded = np.full((8, 12), np.nan)
        padded[::2, ::2] = corpus
        layouts = [corpus, np.asfortranarray(corpus), padded[::2, ::2],
                   corpus[::-1, ::-1].copy()[::-1, ::-1], corpus.astype(np.float32)]
        for layout in layouts:
            with self.subTest(dtype=layout.dtype, strides=layout.strides):
                index = fvs.SimilarityIndex(layout, MEASURE)
                for query_layout in (queries, np.asfortranarray(queries), queries.astype(np.float32),
                                     queries[::-1, ::-1].copy()[::-1, ::-1]):
                    for actual, reference_scores in zip(index.scores_many(query_layout), expected):
                        self.assert_scores(actual, reference_scores)
                    self.assertEqual(index.top_k_many(query_layout, 4),
                                     [ranked(scores, 4) for scores in expected])


if __name__ == "__main__":
    unittest.main()
