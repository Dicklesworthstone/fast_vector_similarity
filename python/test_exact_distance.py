"""Full-data distance correlation through every compiled Python entry point."""

from array import array
import json
import math
import sys
import unittest

import fast_vector_similarity as fvs

try:
    import numpy as np
except ImportError:
    np = None


MEASURE = "distance_correlation"
ALL_MEASURES = {
    "spearman_rho", "kendall_tau", "approximate_distance_correlation",
    "jensen_shannon_dependency_measure", "hoeffding_d",
    "normalized_mutual_information", "cosine_similarity", "pearson_correlation", MEASURE,
}


def pair(x, y, **options):
    params = dict(vector_1=x, vector_2=y, **options)
    return json.loads(fvs.py_compute_vector_similarity_stats(json.dumps(params)))


def batch(query, candidates, **options):
    params = dict(query=query, candidates=candidates,
                  similarity_measure=MEASURE, **options)
    return json.loads(fvs.py_compute_batch_similarity_stats(json.dumps(params)))


def bootstrap(x, y, **options):
    params = dict(x=x, y=y, **options)
    return json.loads(fvs.py_compute_bootstrapped_similarity_stats(json.dumps(params)))


def dense_reference(x, y):
    """Explicit dense double centering; bounded inputs only, no sorted moments."""
    def centered(values):
        n = len(values)
        raw = [[abs(a - b) for b in values] for a in values]
        means = [math.fsum(row) / n for row in raw]
        grand = math.fsum(means) / n
        return [[value - means[i] - means[j] + grand
                 for j, value in enumerate(row)] for i, row in enumerate(raw)]

    a = centered(x)
    b = centered(y)
    covariance = math.fsum(a[i][j] * b[i][j] for i in range(len(x)) for j in range(len(x)))
    variance_x = math.fsum(value * value for row in a for value in row)
    variance_y = math.fsum(value * value for row in b for value in row)
    if variance_x == 0.0 or variance_y == 0.0:
        return 0.0
    return math.sqrt(max(0.0, min(1.0, covariance / math.sqrt(variance_x)
                                / math.sqrt(variance_y))))


class ExactDistanceTests(unittest.TestCase):
    def assert_coefficient(self, actual, expected):
        self.assertIsNotNone(actual)
        self.assertTrue(math.isfinite(actual))
        self.assertGreaterEqual(actual, 0.0)
        self.assertLessEqual(actual, 1.0)
        self.assertAlmostEqual(actual * actual, expected * expected, delta=2e-12)
        if expected > 1e-6:
            self.assertAlmostEqual(actual, expected, delta=2e-11)

    def test_selected_default_and_all_include_the_full_data_statistic(self):
        fixtures = [
            ([-2., -1., 0., 1., 2.], [4., 1., 0., 1., 4.]),
            ([0., 0., 1., 1., 2., 2.], [0., 1., 1., 0., 2., 0.]),
            ([0., 0., 1., 1.], [0., 1., 0., 1.]),
            ([3.] * 5, [0., 1., 2., 3., 4.]),
        ]
        for x, y in fixtures:
            expected = dense_reference(x, y)
            for selection in (None, "all", MEASURE):
                with self.subTest(x=x, y=y, selection=selection):
                    options = dict(seed=17)
                    if selection is not None:
                        options["similarity_measure"] = selection
                    result = pair(x, y, **options)
                    self.assertEqual(result["input_vector_dimensions"], len(x))
                    measures = {MEASURE} if selection == MEASURE else ALL_MEASURES
                    self.assertEqual(set(result), measures | {"input_vector_dimensions"})
                    self.assert_coefficient(result[MEASURE], expected)

    def test_exact_result_is_independent_of_seed_above_1000_coordinates(self):
        n = 1201
        x = [float((i * 19 + i // 7) % 73) for i in range(n)]
        y = [float((i * i + i * 5 + i // 3) % 101) for i in range(n)]
        expected = pair(x, y, similarity_measure=MEASURE, seed=0)[MEASURE]
        index = fvs.SimilarityIndex([y], MEASURE)
        self.assertEqual(index.similarity_measure, MEASURE)
        for seed in (None, 1, 41, 2**64 - 1):
            with self.subTest(seed=seed):
                self.assertEqual(pair(x, y, similarity_measure=MEASURE, seed=seed)[MEASURE], expected)
                self.assertEqual(batch(x, [y], seed=seed)["scores"], [expected])
                self.assertEqual(index.scores(array("d", x), seed=seed), [expected])
                self.assertEqual(index.top_k(x, 1, seed=seed), [(0, expected)])

    def test_all_4096_coordinates_contribute_and_top_k_preserves_ties(self):
        # The sole nonzero coordinates are beyond the approximate metric's
        # sampling cap. Binary distance correlation equals absolute Pearson rho.
        n = 4096
        query = [0.0] * n
        query[-1] = 1.0
        different_outlier = [0.0] * n
        different_outlier[-2] = 1.0
        rows = [query[:], different_outlier, [0.0] * n, query[:]]
        expected = [1.0, 1.0 / (n - 1), 0.0, 1.0]
        scores = batch(query, rows)["scores"]
        for actual, reference in zip(scores, expected):
            self.assert_coefficient(actual, reference)
        self.assertAlmostEqual(scores[1] / expected[1], 1.0, delta=2e-12)
        ranked = batch(query, rows, top_k=10)["matches"]
        self.assertEqual([entry["index"] for entry in ranked], [0, 3, 1, 2])
        self.assertEqual(batch(query, rows, top_k=2)["matches"], ranked[:2])

        index = fvs.SimilarityIndex([array("d", row) for row in rows], MEASURE)
        native = index.scores(query)
        self.assertEqual(native, scores)
        self.assertEqual(index.top_k(query, 10), [(entry["index"], entry["score"]) for entry in ranked])
        self.assertEqual(index.top_k_many([query, query], 2), [[(0, 1.0), (3, 1.0)]] * 2)
        self.assertEqual(index.scores_many([query, query]), [scores, scores])

    def test_batch_and_reusable_many_query_search_match_independent_dense_scores(self):
        rows = [[float((i * (j + 3) + i * i + j * 5) % 13)
                 for i in range(17)] for j in range(6)]
        rows.append([7.0] * 17)
        queries = [[float((i * 7 + j * 3 + i // 2) % 11)
                    for i in range(17)] for j in range(3)]
        index = fvs.SimilarityIndex(rows, MEASURE)
        expected_many = []
        ranked_many = []
        for query in queries:
            reference = [dense_reference(query, row) for row in rows]
            json_scores = batch(query, rows)["scores"]
            native_scores = index.scores(query)
            for actual, expected in zip(json_scores, reference):
                self.assert_coefficient(actual, expected)
            self.assertEqual(native_scores, json_scores)
            expected_many.append(json_scores)
            ranked = sorted(enumerate(json_scores), key=lambda entry: (-entry[1], entry[0]))
            self.assertEqual(index.top_k(query, 4), ranked[:4])
            ranked_many.append(ranked[:4])
        self.assertEqual(index.scores_many(queries), expected_many)
        self.assertEqual(index.top_k_many(queries, 4), ranked_many)
        self.assertEqual(index.top_k_many(queries[::-1], 4), ranked_many[::-1])

    def test_bootstrap_default_all_and_selected_share_exact_metric_results(self):
        x = [float(i) for i in range(13)]
        y = [float((i - 5) ** 2) for i in range(13)]
        options = dict(sample_size=31, number_of_bootstraps=7, seed=42)
        selected = bootstrap(x, y, similarity_measure=MEASURE, **options)
        self.assertEqual(set(selected), {MEASURE, "stdev_" + MEASURE,
                                         "sample_size", "number_of_bootstraps"})
        self.assertTrue(0.0 <= selected[MEASURE] <= 1.0)
        self.assertTrue(math.isfinite(selected["stdev_" + MEASURE]))
        for selection in (None, "all"):
            result = bootstrap(x, y, similarity_measure=selection, **options)
            self.assertEqual(set(result), ALL_MEASURES
                             | {"stdev_" + name for name in ALL_MEASURES}
                             | {"sample_size", "number_of_bootstraps"})
            self.assertEqual(result[MEASURE], selected[MEASURE])
            self.assertEqual(result["stdev_" + MEASURE], selected["stdev_" + MEASURE])

        # These expectations hold for every possible resample, rather than
        # assuming a random draw happens not to be constant.
        for sample_size, source_x in ((1, x), (31, [3.0] * len(x))):
            result = bootstrap(source_x, y, similarity_measure=MEASURE,
                               sample_size=sample_size, number_of_bootstraps=7, seed=3)
            self.assertEqual(result[MEASURE], 0.0)
            self.assertEqual(result["stdev_" + MEASURE], 0.0)

    def test_extreme_finite_and_subnormal_values_survive_json_and_native_buffers(self):
        x = [-2.0, -1.0, 0.0, 1.0, 2.0]
        y = [4.0, 1.0, 0.0, 1.0, 4.0]
        expected = dense_reference(x, y)
        scales = [math.ulp(0.0), sys.float_info.min, 1e-300, 1.0, sys.float_info.max / 4.0]
        for sx, sy in zip(scales, reversed(scales)):
            with self.subTest(x_scale=sx, y_scale=sy):
                scaled_x = [value * sx for value in x]
                scaled_y = [-value * sy for value in y]
                self.assert_coefficient(pair(scaled_x, scaled_y, similarity_measure=MEASURE)[MEASURE], expected)
                index = fvs.SimilarityIndex([array("d", scaled_y)], MEASURE)
                self.assert_coefficient(index.scores(array("d", scaled_x))[0], expected)

    def test_empty_and_constant_conventions_are_consistent_across_apis(self):
        self.assertIsNone(pair([], [], similarity_measure=MEASURE)[MEASURE])
        self.assertEqual(pair([1.0], [2.0], similarity_measure=MEASURE)[MEASURE], 0.0)
        self.assertEqual(batch([0.0, -0.0], [[1.0, 2.0], [0.0, 0.0]])["scores"], [0.0, 0.0])
        index = fvs.SimilarityIndex([[1.0, 2.0], [0.0, 0.0]], MEASURE)
        self.assertEqual(index.scores([0.0, -0.0]), [0.0, 0.0])
        self.assertEqual(index.top_k([0.0, -0.0], 2), [(0, 0.0), (1, 0.0)])
        self.assertEqual(batch([], [[], []])["scores"], [None, None])
        self.assertEqual(batch([], [[], []], top_k=2)["matches"], [])
        empty_dimensions = fvs.SimilarityIndex([[], []], MEASURE)
        self.assertTrue(all(math.isnan(score) for score in empty_dimensions.scores([])))
        self.assertEqual(empty_dimensions.top_k([], 2), [])
        empty_corpus = fvs.SimilarityIndex([], MEASURE, dimensions=3)
        self.assertEqual(empty_corpus.scores([1.0, 2.0, 3.0]), [])
        self.assertEqual(empty_corpus.top_k_many([[1.0, 2.0, 3.0]], 2), [[]])

    def test_validation_rejects_nonfinite_tail_coordinates_before_any_shortcut(self):
        finite = [float(i % 7) for i in range(1201)]
        index = fvs.SimilarityIndex([finite], MEASURE)
        for invalid in (math.nan, math.inf, -math.inf):
            contaminated = finite[:]
            contaminated[-1] = invalid
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    pair(contaminated, finite, similarity_measure=MEASURE)
                with self.assertRaises(ValueError):
                    batch(finite, [contaminated], top_k=0)
                with self.assertRaises(ValueError):
                    fvs.SimilarityIndex([contaminated], MEASURE)
                with self.assertRaises(ValueError):
                    index.top_k(contaminated, 0)
        with self.assertRaises(ValueError):
            pair([1.0], [], similarity_measure=MEASURE)
        with self.assertRaises(ValueError):
            index.top_k_many([finite, finite[:-1]], 0)


@unittest.skipIf(np is None, "NumPy optional; standard-library float buffers always tested")
class NumpyExactDistanceTests(unittest.TestCase):
    assert_coefficient = ExactDistanceTests.assert_coefficient

    def test_strided_column_major_and_float32_arrays_preserve_coordinate_pairing(self):
        corpus = np.array([[0, 3, -1, 4, 2, 0], [3, 1, 5, 0, 2, -2],
                           [1, 1, 1, 1, 1, 1]], dtype=np.float64)
        queries = np.array([[1, -2, 0, 3, 1, 4], [3, 0, -1, 2, -3, 1]], dtype=np.float64)
        padded = np.full((6, 12), np.nan)
        padded[::2, ::2] = corpus
        layouts = [corpus, np.asfortranarray(corpus), padded[::2, ::2],
                   corpus[::-1, ::-1].copy()[::-1, ::-1], corpus.astype(np.float32)]
        expected = [[dense_reference(query.tolist(), row.tolist()) for row in corpus]
                    for query in queries]
        for layout in layouts:
            with self.subTest(dtype=layout.dtype, strides=layout.strides):
                index = fvs.SimilarityIndex(layout, MEASURE)
                for query_layout in (queries, np.asfortranarray(queries),
                                     queries[::-1, ::-1].copy()[::-1, ::-1], queries.astype(np.float32)):
                    for actual_row, expected_row in zip(index.scores_many(query_layout), expected):
                        for actual, reference in zip(actual_row, expected_row):
                            self.assert_coefficient(actual, reference)
                    self.assertEqual(index.top_k_many(query_layout, 3),
                                     [index.top_k(query, 3) for query in query_layout])


if __name__ == "__main__":
    unittest.main()
