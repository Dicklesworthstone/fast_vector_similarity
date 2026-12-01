"""Compiled Python API coverage for cosine, batch scoring, and top-k search."""

import concurrent.futures
import json
import math
import sys
import unittest

import fast_vector_similarity as fvs

MEASURES = (
    "spearman_rho",
    "kendall_tau",
    "approximate_distance_correlation",
    "jensen_shannon_dependency_measure",
    "hoeffding_d",
    "normalized_mutual_information",
    "cosine_similarity",
    "distance_correlation",
    "pearson_correlation",
)


def batch(query, candidates, **options):
    params = dict(query=query, candidates=candidates, **options)
    return json.loads(fvs.py_compute_batch_similarity_stats(json.dumps(params)))


def pair(x, y, **options):
    return json.loads(fvs.py_compute_vector_similarity_stats(json.dumps(
        dict(vector_1=x, vector_2=y, **options)
    )))


class CosineTests(unittest.TestCase):
    def test_cosine_available_in_selected_default_and_all_statistics(self):
        for selector in [None, "all", "cosine_similarity"]:
            options = {} if selector is None else {"similarity_measure": selector}
            result = pair([1.0, 2.0], [2.0, 1.0], **options)
            self.assertAlmostEqual(result["cosine_similarity"], 0.8, places=14)
            self.assertEqual(len(result), 2 if selector == "cosine_similarity" else 10)

    def test_extreme_and_subnormal_finite_scales(self):
        scales = [math.ulp(0.0), sys.float_info.min, 1.0, sys.float_info.max / 4.0]
        expected = -1.0 / math.sqrt(30.0 * 30.0)
        for sx in scales:
            for sy in scales:
                x = [value * sx for value in [1.0, -2.0, 3.0, -4.0]]
                y = [value * sy for value in [-3.0, 1.0, 4.0, 2.0]]
                with self.subTest(x_scale=sx, y_scale=sy):
                    score = pair(x, y, similarity_measure="cosine_similarity")["cosine_similarity"]
                    self.assertIsNotNone(score)
                    self.assertAlmostEqual(score, expected, places=14)

    def test_undefined_cosine_and_bootstrap_propagate_null(self):
        for x, y in [([], []), ([0.0, -0.0], [1.0, 2.0]), ([1.0], [0.0])]:
            self.assertIsNone(pair(x, y, similarity_measure="cosine_similarity")["cosine_similarity"])
        for selection in ["all", "cosine_similarity"]:
            params = dict(x=[0.0] * 8, y=[1.0] * 8, sample_size=8,
                          number_of_bootstraps=5, seed=42, similarity_measure=selection)
            result = json.loads(fvs.py_compute_bootstrapped_similarity_stats(json.dumps(params)))
            self.assertIsNone(result["cosine_similarity"])
            self.assertIsNone(result["stdev_cosine_similarity"])

    def test_cosine_bootstrap_reuses_paired_observations(self):
        x = [float(i + 1) for i in range(12)]
        for direction in [1.0, -1.0]:
            params = dict(x=x, y=[direction * value * 2.0 for value in x],
                          sample_size=17, number_of_bootstraps=9, seed=42,
                          similarity_measure="cosine_similarity")
            result = json.loads(fvs.py_compute_bootstrapped_similarity_stats(json.dumps(params)))
            self.assertAlmostEqual(result["cosine_similarity"], direction, places=14)
            self.assertAlmostEqual(result["stdev_cosine_similarity"], 0.0, places=14)


class SearchTests(unittest.TestCase):
    def test_default_cosine_batch_and_stable_top_k(self):
        query = [1.0, 0.0]
        candidates = [[2.0, 0.0], [0.0, 1.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 0.0]]
        result = batch(query, candidates)
        self.assertEqual(result, {
            "input_vector_dimensions": 2,
            "number_of_candidates": 5,
            "similarity_measure": "cosine_similarity",
            "scores": [1.0, 0.0, 1.0, -1.0, None],
        })
        for k in [0, 1, 2, 3, 5, 100]:
            result = batch(query, candidates, top_k=k)
            self.assertEqual(result["top_k"], k)
            self.assertNotIn("scores", result)
            self.assertEqual(result["matches"], [
                {"index": 0, "score": 1.0},
                {"index": 2, "score": 1.0},
                {"index": 1, "score": 0.0},
                {"index": 3, "score": -1.0},
            ][:k])

    def test_all_metrics_rank_exactly_their_batch_scores(self):
        query = [float((i * 7 + 1) % 17) for i in range(53)]
        candidates = [[float((i * (row + 3) + i * i + row * 7) % 23)
                       for i in range(53)] for row in range(9)]
        for measure in MEASURES:
            options = dict(similarity_measure=measure, seed=91)
            with self.subTest(measure=measure):
                scores = batch(query, candidates, **options)["scores"]
                self.assertEqual(scores, batch(query, candidates, **options)["scores"])
                expected = [{"index": i, "score": score} for i, score in enumerate(scores)
                            if score is not None]
                expected.sort(key=lambda entry: (-entry["score"], entry["index"]))
                self.assertEqual(batch(query, candidates, top_k=4, **options)["matches"], expected[:4])

    def test_seed_replays_nested_distance_sampling(self):
        query = [float((i * 37 + i // 7) % 101) for i in range(1031)]
        candidates = [[float((i * (row + 17) + i // 3) % 83)
                       for i in range(1031)] for row in range(3)]
        options = dict(similarity_measure="approximate_distance_correlation", seed=918)
        scores = batch(query, candidates, **options)["scores"]
        self.assertEqual(scores, batch(query, candidates, **options)["scores"])
        ranked = batch(query, candidates, top_k=3, **options)["matches"]
        self.assertEqual([entry["score"] for entry in ranked], sorted(scores, reverse=True))

    def test_empty_corpus_and_undefined_query(self):
        self.assertEqual(batch([1.0, 2.0], [])["scores"], [])
        self.assertEqual(batch([1.0, 2.0], [], top_k=10)["matches"], [])
        self.assertEqual(batch([], [[], []])["scores"], [None, None])
        self.assertEqual(batch([], [[], []], top_k=2)["matches"], [])
        self.assertEqual(batch([0.0, 0.0], [[1.0, 0.0], [1.0, 1.0]])["scores"], [None, None])
        self.assertEqual(batch([0.0, 0.0], [[1.0, 0.0]], top_k=1)["matches"], [])

    def test_full_corpus_is_validated_even_when_k_is_zero(self):
        for candidates in [None, 1, {}, [None], [[1.0]], [[1.0, 2.0], [3.0]],
                           [[True, 2.0]], [[None, 2.0]], [[1.0, "2"]]]:
            for k in [None, 0, 1]:
                with self.subTest(candidates=candidates, top_k=k):
                    with self.assertRaisesRegex(ValueError, "candidates"):
                        batch([1.0, 2.0], candidates, top_k=k)
        for invalid in [float("nan"), float("inf"), float("-inf")]:
            with self.assertRaises(ValueError):
                batch([1.0, 2.0], [[invalid, 2.0]], top_k=0)

    def test_invalid_options_raise_descriptive_errors(self):
        for name, invalids in {
            "similarity_measure": ["all", "missing", 1, True, [], {}],
            "top_k": [-1, 1.0, 1.5, 2**64, "1", True, [], {}],
            "seed": [-1, 1.0, 2**64, "42", True, [], {}],
        }.items():
            for invalid in invalids:
                with self.subTest(option=name, value=invalid):
                    with self.assertRaises(ValueError):
                        batch([1.0, 2.0], [[2.0, 1.0]], **{name: invalid})
        expected = batch([1.0, 2.0], [[2.0, 1.0]])
        self.assertEqual(expected, batch([1.0, 2.0], [[2.0, 1.0]], top_k=None,
                                        seed=None, similarity_measure=None))

    def test_concurrent_batch_calls_are_reproducible(self):
        params = json.dumps(dict(query=[float(i) for i in range(47)],
                                 candidates=[[float((i * j) % 17) for i in range(47)]
                                             for j in range(1, 5)],
                                 similarity_measure="jensen_shannon_dependency_measure", seed=18,
                                 top_k=3))
        expected = fvs.py_compute_batch_similarity_stats(params)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            actual = list(executor.map(fvs.py_compute_batch_similarity_stats, [params] * 6))
        self.assertEqual(actual, [expected] * 6)


if __name__ == "__main__":
    unittest.main()
