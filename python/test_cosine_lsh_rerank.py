"""Fused ANN reranking preserves the explicit candidate-selection pipeline."""

from concurrent.futures import ThreadPoolExecutor
import unittest

import fast_vector_similarity as fvs

try:
    import numpy as np
except ImportError:
    np = None


MEASURES = (
    "cosine_similarity", "pearson_correlation", "spearman_rho", "kendall_tau",
    "hoeffding_d", "distance_correlation", "approximate_distance_correlation",
    "normalized_mutual_information", "jensen_shannon_dependency_measure",
)


def fixture(count=24, dimensions=19):
    return [[float((r * 17 + c * c + r * c * 3) % 43 - 21)
             for c in range(dimensions)] for r in range(count)]


def lookup(rows, dimensions=19):
    return fvs.CosineLshIndex(fvs.CosineIndex(rows, dimensions=dimensions),
                              tables=4, bits=4, seed=29)


def oracle(angular, target, query, k, probes, seed=73, allowed=None,
           exclude=None, query_exclude=None, minimum=None):
    ids = set(angular.candidates(query, probes_per_table=probes).indices)
    if allowed is not None:
        ids.intersection_update(allowed)
    ids.difference_update((exclude, query_exclude))
    return target.top_k(query, k, seed=seed, candidate_indices=sorted(ids), min_score=minimum)


class CosineLshRerankTests(unittest.TestCase):
    def assert_same_bits(self, actual, expected):
        self.assertEqual([(row, score.hex()) for row, score in actual],
                         [(row, score.hex()) for row, score in expected])

    def test_all_measures_single_and_many_match_materialized_pipeline(self):
        rows = fixture()
        rows[-3:] = [[1.0] * 19, [0.0] * 19, rows[0][:]]
        queries = [rows[i] for i in (0, 7, 21, 22, 23)]
        angular = fvs.CosineLshIndex.from_bytes(lookup(rows).to_bytes())
        for measure in MEASURES:
            target = fvs.SimilarityIndex(rows, measure)
            target = fvs.SimilarityIndex.from_bytes(target.to_bytes())
            for probes in (1, 5, 16):
                for k in (0, 5, 64):
                    with self.subTest(measure=measure, probes=probes, k=k):
                        expected = [oracle(angular, target, query, k, probes) for query in queries]
                        actual = angular.top_k_reranked_many(
                            queries, target, k, probes_per_table=probes, seed=73)
                        for query, actual_row, expected_row in zip(queries, actual, expected):
                            self.assert_same_bits(actual_row, expected_row)
                            self.assert_same_bits(angular.top_k_reranked(
                                query, target, k, probes_per_table=probes, seed=73), expected_row)

    def test_metadata_both_exclusions_and_target_score_thresholds(self):
        rows = fixture()
        queries = [rows[i] for i in (0, 7, 18)]
        angular = lookup(rows)
        allowed = [[0, 3, 7, 7, 18], None, []]
        excluded = [3, 7, None]
        shared = [0, 3, 7, 12, 18]
        selection = fvs.CandidateSelection(shared, corpus_size=len(rows))
        for measure in MEASURES:
            target = fvs.SimilarityIndex(rows, measure)
            boundary = oracle(angular, target, queries[0], 5, 16)[0][1]
            for minimum in (None, boundary):
                for per_query in (False, True):
                    with self.subTest(measure=measure, minimum=minimum, per_query=per_query):
                        options = dict(probes_per_table=16, seed=73, exclude_index=0,
                                       exclude_indices=excluded, min_score=minimum)
                        if per_query:
                            options["candidate_indices_by_query"] = allowed
                        else:
                            options["candidate_indices"] = selection
                        actual = angular.top_k_reranked_many(queries, target, 9, **options)
                        for row, (query, matches) in enumerate(zip(queries, actual)):
                            expected = oracle(angular, target, query, 9, 16,
                                              allowed=allowed[row] if per_query else shared,
                                              exclude=0, query_exclude=excluded[row], minimum=minimum)
                            self.assert_same_bits(matches, expected)
            expected = oracle(angular, target, queries[0], len(rows), 16, minimum=boundary)
            actual = angular.top_k_reranked(queries[0], target, len(rows),
                                           probes_per_table=16, seed=73, min_score=boundary)
            self.assert_same_bits(actual, expected)
            self.assertTrue(any(score.hex() == boundary.hex() for _, score in actual))

    def test_sampled_metric_keeps_original_ids_and_query_order_independence(self):
        rows = fixture(count=5, dimensions=1037)
        angular = lookup(rows, dimensions=1037)
        target = fvs.SimilarityIndex(rows, "approximate_distance_correlation")
        queries = [rows[i] for i in (3, 1)]
        for seed in (0, 219):
            expected = [oracle(angular, target, query, 3, 16, seed=seed, allowed=[0, 2, 4])
                        for query in queries]
            actual = angular.top_k_reranked_many(queries, target, 3, probes_per_table=16,
                                                seed=seed, candidate_indices=[4, 0, 2, 2])
            reordered = angular.top_k_reranked_many(queries[::-1], target, 3, probes_per_table=16,
                                                   seed=seed, candidate_indices=[0, 2, 4])
            for i, query in enumerate(queries):
                self.assert_same_bits(actual[i], expected[i])
                self.assert_same_bits(reordered[-1 - i], expected[i])
                self.assert_same_bits(angular.top_k_reranked(
                    query, target, 3, probes_per_table=16, seed=seed,
                    candidate_indices=[0, 2, 4]), expected[i])

    def test_angular_eligibility_remains_distinct_from_target_metric_validity(self):
        rows = [[0.0] * 5, [1.0] * 5, [1., 3., 2., 5., 4.], [4., 2., 5., 1., 3.]]
        angular = lookup(rows, dimensions=5)
        distance = fvs.SimilarityIndex(rows, "distance_correlation")
        self.assertTrue(distance.top_k(rows[0], 4))
        self.assertEqual(angular.top_k_reranked(rows[0], distance, 4, probes_per_table=16), [])
        actual = angular.top_k_reranked(rows[2], distance, 4, probes_per_table=16, seed=73)
        self.assert_same_bits(actual, oracle(angular, distance, rows[2], 4, 16))
        self.assertNotIn(0, [row for row, _ in actual])
        spearman = fvs.SimilarityIndex(rows, "spearman_rho")
        self.assertEqual(angular.top_k_reranked(rows[1], spearman, 4, probes_per_table=16), [])
        actual = angular.top_k_reranked(rows[2], spearman, 4, probes_per_table=16)
        self.assertNotIn(1, [row for row, _ in actual])

    def test_complete_validation_even_without_scoring_work(self):
        angular = lookup([[1., 2., 3.], [3., 2., 1.]], dimensions=3)
        target = fvs.SimilarityIndex([[1., 2., 3.], [3., 2., 1.]], "spearman_rho")
        invalid_targets = [fvs.CosineIndex([[1., 2., 3.]]),
                           fvs.CosineIndex([[1., 2.], [2., 1.]])]
        for k in (0, 3):
            for invalid in invalid_targets:
                with self.assertRaises(ValueError):
                    angular.top_k_reranked([1., 2., 3.], invalid, k)
                with self.assertRaises(ValueError):
                    angular.top_k_reranked_many([], invalid, k)
            with self.assertRaises(TypeError):
                angular.top_k_reranked([1., 2., 3.], object(), k)
            with self.assertRaises(TypeError):
                angular.top_k_reranked_many([], object(), k)
            for options in (dict(probes_per_table=0), dict(probes_per_table=17),
                            dict(seed=True), dict(seed=-1), dict(min_score=float("nan")),
                            dict(exclude_index=2), dict(candidate_indices=[2])):
                with self.subTest(k=k, options=options):
                    with self.assertRaises(ValueError):
                        angular.top_k_reranked([0., 0., 0.], target, k, **options)
                    with self.assertRaises(ValueError):
                        angular.top_k_reranked_many([], target, k, **options)
            with self.assertRaises(ValueError):
                angular.top_k_reranked([1., 2.], target, k)
            for invalid_query in ([float("nan"), 2., 3.], [1., float("inf"), 3.]):
                with self.assertRaises(ValueError):
                    angular.top_k_reranked(invalid_query, target, k)
                with self.assertRaises(ValueError):
                    angular.top_k_reranked_many([invalid_query], target, k)
            for options in (dict(exclude_indices=[]), dict(exclude_indices=[2]),
                            dict(candidate_indices_by_query=[]),
                            dict(candidate_indices=[], candidate_indices_by_query=[None])):
                with self.assertRaises(ValueError):
                    angular.top_k_reranked_many([[1., 2., 3.]], target, k, **options)
            self.assertEqual(angular.top_k_reranked_many([], target, k), [])
        empty = lookup([], dimensions=3)
        empty_target = fvs.SimilarityIndex([], "spearman_rho", dimensions=3)
        self.assertEqual(empty.top_k_reranked_many([[1., 2., 3.]], empty_target, 3), [[]])

    @unittest.skipIf(np is None, "NumPy is optional")
    def test_numpy_layouts_and_shared_indexes_are_safe_for_concurrent_queries(self):
        rows = np.asfortranarray(fixture(count=17, dimensions=11), dtype=np.float64)
        queries = rows[::-3, ::-1]
        angular = lookup(rows, dimensions=11)
        target = fvs.SimilarityIndex(rows, "spearman_rho")
        expected = [oracle(angular, target, query.tolist(), 7, 7) for query in queries]
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(angular.top_k_reranked_many, queries, target, 7,
                                   probes_per_table=7, seed=73) for _ in range(3)]
            for future in futures:
                for actual, wanted in zip(future.result(), expected):
                    self.assert_same_bits(actual, wanted)


if __name__ == "__main__":
    unittest.main()
