"""Native reusable search against independent scores and the legacy JSON API."""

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


MEASURES = (
    "spearman_rho", "kendall_tau", "approximate_distance_correlation",
    "jensen_shannon_dependency_measure", "hoeffding_d",
    "normalized_mutual_information", "cosine_similarity", "distance_correlation",
)


def cosine_reference(query, candidate):
    sx = max(map(abs, query), default=0.0)
    sy = max(map(abs, candidate), default=0.0)
    if sx == 0.0 or sy == 0.0:
        return math.nan
    x = [value / sx for value in query]
    y = [value / sy for value in candidate]
    return max(-1.0, min(1.0, math.fsum(a * b for a, b in zip(x, y))
                        / math.sqrt(math.fsum(a * a for a in x))
                        / math.sqrt(math.fsum(b * b for b in y))))


def ranked(scores, k):
    return sorted(((i, score) for i, score in enumerate(scores) if math.isfinite(score)),
                  key=lambda match: (-match[1], match[0]))[:k]


class IndexTests(unittest.TestCase):
    def assert_scores(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for score, reference in zip(actual, expected):
            if reference is None or math.isnan(reference):
                self.assertTrue(math.isnan(score))
            else:
                self.assertAlmostEqual(score, reference, delta=2e-14)

    def test_native_search_snapshots_corpus_and_preserves_original_indices(self):
        rows = [[2.0, 0.0], [0.0, 1.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 0.0]]
        index = fvs.SimilarityIndex(rows)
        rows[0][0] = -100.0
        rows.append([10.0, 0.0])
        self.assertEqual(len(index), 5)
        self.assertEqual(index.dimensions, 2)
        self.assertEqual(index.similarity_measure, "cosine_similarity")
        scores = index.scores([1.0, 0.0])
        self.assert_scores(scores, [1.0, 0.0, 1.0, -1.0, math.nan])
        for k in (0, 1, 2, 4, 20):
            self.assertEqual(index.top_k((1.0, 0.0), k), ranked(scores, k))
        with self.assertRaises(AttributeError):
            index.dimensions = 9

    def test_all_measures_match_json_scoring_and_row_random_streams(self):
        queries = [[float((i * 7 + j * 11) % 17) for i in range(53)] for j in range(3)]
        rows = [[float((i * (j + 3) + i * i + j * 7) % 23)
                 for i in range(53)] for j in range(9)]
        for measure in MEASURES:
            with self.subTest(measure=measure):
                index = fvs.SimilarityIndex(rows, measure)
                references = []
                for query in queries:
                    params = dict(query=query, candidates=rows,
                                  similarity_measure=measure, seed=0)
                    reference = json.loads(fvs.py_compute_batch_similarity_stats(
                        json.dumps(params)))['scores']
                    references.append(reference)
                    self.assert_scores(index.scores(query, seed=0), reference)
                    finite_scores = [math.nan if score is None else score for score in reference]
                    self.assertEqual(index.top_k(query, 4, seed=0), ranked(finite_scores, 4))
                for actual, expected in zip(index.scores_many(queries, seed=0), references):
                    self.assert_scores(actual, expected)
                expected = [index.top_k(query, 4, seed=0) for query in queries]
                self.assertEqual(index.top_k_many(queries, 4, seed=0), expected)
                self.assertEqual(index.top_k_many(queries[::-1], 4, seed=0), expected[::-1])
                self.assertEqual(index.top_k_many(queries[:1], 4, seed=0)
                                 + index.top_k_many(queries[1:], 4, seed=0), expected)

    def test_native_float_buffers_preserve_extremes_and_subnormal_scales(self):
        x = [1.0, -2.0, 3.0, -4.0]
        rows = [[-3.0, 1.0, 4.0, 2.0], [4.0, 3.0, -2.0, -1.0]]
        scales = [math.ulp(0.0), sys.float_info.min, 1.0, sys.float_info.max / 4.0]
        for scale in scales:
            corpus = [array('d', [value * scale for value in row]) for row in rows]
            index = fvs.SimilarityIndex(corpus)
            for query_scale in scales:
                query = array('d', [value * query_scale for value in x])
                self.assert_scores(index.scores(query), [cosine_reference(x, row) for row in rows])
        single = fvs.SimilarityIndex([array('f', [1.0, 2.0, 3.0])])
        self.assert_scores(single.scores(memoryview(array('f', [3.0, 2.0, 1.0]))), [5.0 / 7.0])

    def test_empty_shapes_and_undefined_vectors(self):
        index = fvs.SimilarityIndex([], dimensions=3)
        self.assertEqual(index.dimensions, 3)
        self.assertEqual(index.scores([1.0, 2.0, 3.0]), [])
        self.assertEqual(index.top_k_many([[1.0, 2.0, 3.0]] * 2, 3), [[], []])
        self.assertEqual(index.scores_many([[1.0, 2.0, 3.0]] * 2), [[], []])
        self.assertEqual(index.top_k_many([], 1), [])
        self.assertEqual(index.scores_many([]), [])
        zeros = fvs.SimilarityIndex([[], []])
        self.assert_scores(zeros.scores([]), [math.nan, math.nan])
        self.assertEqual(zeros.top_k([], 10), [])
        self.assertEqual(zeros.top_k_many([[], [], []], 10), [[], [], []])
        normal = fvs.SimilarityIndex([[1.0, 0.0]])
        self.assertTrue(math.isnan(normal.scores([0.0, -0.0])[0]))

    def test_validation_rejects_malformed_shapes_numbers_and_options(self):
        for rows in (None, 1, "", {}, [None], [[1.0], [1.0, 2.0]],
                     [[True]], [["1.0"]], [[1j]], [[math.nan]], [[math.inf]], [[-math.inf]]):
            with self.subTest(rows=rows):
                with self.assertRaises(ValueError):
                    fvs.SimilarityIndex(rows)
        with self.assertRaises(ValueError):
            fvs.SimilarityIndex([[1.0, 2.0]], dimensions=3)
        for measure in ("all", "unknown", ""):
            with self.assertRaises(ValueError):
                fvs.SimilarityIndex([[1.0]], measure)
        index = fvs.SimilarityIndex([[1.0, 2.0]])
        for query in (None, "", [], [1.0], [[1.0, 2.0]], [True, 1.0],
                      [math.nan, 1.0], [math.inf, 1.0]):
            for k in (0, 1):
                with self.subTest(query=query, k=k):
                    with self.assertRaises(ValueError):
                        index.top_k(query, k)
        for queries in ([[1.0, 2.0], [1.0]], [[1.0, 2.0], [math.nan, 1.0]], [None]):
            with self.assertRaises(ValueError):
                index.top_k_many(queries, 0)
        for invalid in (True, -1, 1.0, 2**64, "1", [], {}):
            with self.assertRaises(ValueError):
                index.top_k([1.0, 2.0], invalid)
            with self.assertRaises(ValueError):
                index.scores([1.0, 2.0], seed=invalid)
            with self.assertRaises(ValueError):
                fvs.SimilarityIndex([], dimensions=invalid)

    def test_concurrent_searches_share_an_immutable_index(self):
        query = [float((i * 37 + i // 7) % 101) for i in range(1031)]
        rows = [[float((i * (j + 17) + i // 3) % 83) for i in range(1031)]
                for j in range(3)]
        for measure in ("cosine_similarity", "approximate_distance_correlation",
                        "jensen_shannon_dependency_measure"):
            index = fvs.SimilarityIndex(rows, measure)
            def search(_):
                return index.top_k(query, 3, seed=2**64 - 1)
            expected = search(None)
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
                self.assertEqual(list(executor.map(search, range(6))), [expected] * 6)


@unittest.skipIf(np is None, "NumPy optional; built-in float-buffer coverage always runs")
class NumpyIndexTests(unittest.TestCase):
    assert_scores = IndexTests.assert_scores

    def test_numpy_layouts_float32_float64_and_snapshot_ownership(self):
        rows = np.array([[3, 0, -5, 1, 4, 2], [2, 1, 0, 4, -3, 5],
                         [1, -4, 2, 3, 5, -6], [0, 0, 0, 0, 0, 0]], dtype=np.float64)
        queries = np.array([[2, -1, 3, -4, 5, 7], [-3, 0, 5, -1, -4, -2]], dtype=np.float64)
        padded = np.full((8, 12), np.nan)
        padded[::2, ::2] = rows
        layouts = [rows.copy(), np.asfortranarray(rows), padded[::2, ::2],
                   rows[::-1, ::-1].copy()[::-1, ::-1], rows.astype(np.float32)]
        expected = [[cosine_reference(query, row) for row in rows] for query in queries]
        for corpus in layouts:
            with self.subTest(dtype=corpus.dtype, strides=corpus.strides):
                index = fvs.SimilarityIndex(corpus)
                corpus[...] = 0.0  # The index must not observe later source writes.
                for query_layout in [queries, np.asfortranarray(queries),
                                     queries[::-1, ::-1].copy()[::-1, ::-1], queries.astype(np.float32)]:
                    for actual, reference in zip(index.scores_many(query_layout), expected):
                        self.assert_scores(actual, reference)
                    self.assertEqual(index.top_k_many(query_layout, 4),
                                     [index.top_k(query, 4) for query in query_layout])

    def test_numpy_empty_shapes_wrong_dimensions_and_buffer_types(self):
        index = fvs.SimilarityIndex(np.empty((0, 3), dtype=np.float64))
        self.assertEqual(index.dimensions, 3)
        self.assertEqual(index.top_k_many(np.empty((0, 3)), 1), [])
        self.assertEqual(index.scores_many(np.ones((2, 3))), [[], []])
        with self.assertRaises(ValueError):
            index.top_k_many(np.empty((0, 2)), 0)
        for value in (np.ones(3), np.ones((1, 1, 3)), np.array(1.0),
                      np.ones((2, 3), dtype=np.complex128),
                      np.ones((2, 3), dtype=np.complex64)):
            with self.subTest(shape=value.shape, dtype=value.dtype):
                with self.assertRaises(ValueError):
                    fvs.SimilarityIndex(value)
        for cls in (fvs.CosineIndex, fvs.SimilarityIndex):
            for dtype in (np.complex64, np.complex128, np.clongdouble):
                with self.assertRaises(ValueError):
                    cls([[dtype(1 + 2j), 1.0, 2.0]])
                with self.assertRaises(ValueError):
                    cls([[1.0, 2.0, 3.0]]).scores(np.ones(3, dtype=dtype))
        zero_columns = fvs.SimilarityIndex(np.empty((3, 0)))
        self.assert_scores(zero_columns.scores(np.empty(0)), [math.nan] * 3)
        self.assertEqual(zero_columns.top_k_many(np.empty((2, 0)), 5), [[], []])

    def test_numeric_fallback_preserves_byte_order_and_empty_schemas(self):
        for dtype in ('>f8', '<f8', '>f4', '<f4', 'int64'):
            corpus = np.array([[1, 2, -3], [5, -2, 1]], dtype=dtype)
            query = np.array([2, -4, 1], dtype=dtype)
            index = fvs.SimilarityIndex(corpus)
            self.assert_scores(index.scores(query),
                               [cosine_reference(query.tolist(), row.tolist()) for row in corpus])
            empty = fvs.SimilarityIndex(np.empty((0, 3), dtype=dtype))
            self.assertEqual(empty.dimensions, 3)
            self.assertEqual(empty.top_k_many(np.empty((0, 3), dtype=dtype), 0), [])
            with self.assertRaises(ValueError):
                empty.top_k_many(np.empty((0, 4), dtype=dtype), 0)


if __name__ == "__main__":
    unittest.main()
