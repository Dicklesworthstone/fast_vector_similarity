"""Filtered retrieval against full-score oracles, including native NumPy inputs."""

import concurrent.futures
import json
import math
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


def oracle(scores, k, candidates=None, exclude=(), minimum=None):
    allowed = range(len(scores)) if candidates is None else set(candidates)
    matches = [(i, scores[i]) for i in allowed
               if i not in exclude and scores[i] is not None and math.isfinite(scores[i])
               and (minimum is None or scores[i] >= minimum)]
    return sorted(matches, key=lambda item: (-item[1], item[0]))[:k]


def batch(query, rows, **options):
    return json.loads(fvs.py_compute_batch_similarity_stats(json.dumps(
        dict(query=query, candidates=rows, **options))))


class FilteredSearchTests(unittest.TestCase):
    def test_every_measure_matches_unfiltered_scores_with_original_row_streams(self):
        query = [float((i * 7 + 1) % 17) for i in range(53)]
        rows = [[float((i * (j + 3) + i * i + j * 7) % 23)
                 for i in range(53)] for j in range(9)]
        allowed = [8, 3, 1, 6, 3, 0]
        selection = fvs.CandidateSelection(allowed, corpus_size=len(rows))
        for measure in MEASURES:
            with self.subTest(measure=measure):
                index = fvs.SimilarityIndex(rows, measure)
                scores = batch(query, rows, similarity_measure=measure, seed=918)["scores"]
                # An exact observed score exercises inclusive thresholding.
                minimum = scores[3]
                expected = oracle(scores, 5, allowed, (1,), minimum)
                for candidates in (allowed, selection):
                    self.assertEqual(index.top_k(
                        query, 5, seed=918, candidate_indices=candidates,
                        exclude_index=1, min_score=minimum), expected)
                result = batch(query, rows, top_k=5, similarity_measure=measure,
                               seed=918, candidate_indices=allowed,
                               exclude_index=1, min_score=minimum)
                self.assertEqual(result["matches"],
                                 [dict(index=i, score=score) for i, score in expected])
                self.assertEqual(result["number_of_candidates"], len(rows))

    def test_self_neighbor_exclusion_preserves_duplicates_ties_and_identity(self):
        rows = [[2.0, 0.0], [0.0, 1.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 0.0]]
        for cls in (fvs.CosineIndex, fvs.SimilarityIndex):
            index = cls(rows)
            self.assertEqual(index.top_k(rows[0], 8, exclude_index=0),
                             [(2, 1.0), (1, 0.0), (3, -1.0)])
            self.assertEqual(index.top_k(rows[0], 8, candidate_indices=[4, 3, 2, 0, 2],
                                         exclude_index=0, min_score=0.0), [(2, 1.0)])
            graph = index.top_k_many(rows, 2, exclude_indices=list(range(len(rows))))
            expected = [oracle(index.scores(query), 2, exclude=(i,))
                        for i, query in enumerate(rows)]
            self.assertEqual(graph, expected)
            self.assertTrue(all(i != j for i, neighbors in enumerate(graph)
                                for j, _ in neighbors))

    def test_many_query_filters_equal_repeated_calls_and_survive_regrouping(self):
        rows = [[float((i * (j + 3) + j * 7) % 23) for i in range(41)]
                for j in range(8)]
        queries = [rows[4], rows[1], rows[7]]
        exclusions = [4, None, 7]
        selection = fvs.CandidateSelection([7, 4, 1, 5, 2], corpus_size=len(rows))
        for measure in MEASURES:
            index = fvs.SimilarityIndex(rows, measure)
            options = dict(candidate_indices=selection, exclude_index=1, min_score=-0.2,
                           seed=42)
            expected = [oracle(index.scores(query, seed=42), 3, selection.indices,
                               (1, excluded), -0.2)
                        for query, excluded in zip(queries, exclusions)]
            self.assertEqual(index.top_k_many(queries, 3, exclude_indices=exclusions,
                                              **options), expected)
            self.assertEqual(index.top_k_many(queries[::-1], 3,
                                              exclude_indices=exclusions[::-1], **options),
                             expected[::-1])
            self.assertEqual(index.top_k_many(queries[:1], 3,
                                              exclude_indices=exclusions[:1], **options)
                             + index.top_k_many(queries[1:], 3,
                                                exclude_indices=exclusions[1:], **options), expected)

    def test_reusable_selection_is_immutable_and_safe_for_concurrent_queries(self):
        original = [3, 2, 0, 2]
        selection = fvs.CandidateSelection(original, corpus_size=4)
        original[:] = [1]
        self.assertEqual(selection.indices, [0, 2, 3])
        self.assertEqual(len(selection), 3)
        self.assertEqual(selection.corpus_size, 4)
        returned = selection.indices
        returned.clear()
        self.assertEqual(selection.indices, [0, 2, 3])
        with self.assertRaises(AttributeError):
            selection.corpus_size = 9
        index = fvs.SimilarityIndex([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0], [-1.0, 0.0]])

        def search(_):
            return index.top_k([1.0, 0.0], 10, candidate_indices=selection, exclude_index=0)

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            self.assertEqual(list(executor.map(search, range(9))), [[(2, 1.0), (3, -1.0)]] * 9)

    def test_empty_selections_and_empty_corpora(self):
        for cls in (fvs.CosineIndex, fvs.SimilarityIndex):
            index = cls([[1.0, 0.0], [0.0, 1.0]])
            self.assertEqual(index.top_k([1.0, 0.0], 5, candidate_indices=[]), [])
            self.assertEqual(index.top_k_many([[1.0, 0.0]] * 2, 5,
                                              candidate_indices=[], exclude_indices=[0, 1]),
                             [[], []])
            empty = cls([], dimensions=2)
            selection = fvs.CandidateSelection([], corpus_size=0)
            self.assertEqual(empty.top_k([1.0, 0.0], 4, candidate_indices=selection), [])
            self.assertEqual(empty.top_k_many([], 0, candidate_indices=selection,
                                              exclude_indices=[]), [])
            self.assertEqual(index.top_k([1.0, 0.0], 5, min_score=2.0), [])

    def test_filter_validation_runs_before_empty_and_zero_k_returns(self):
        invalid_ids = (True, -1, 1.0, 2**64, "1", [], {}, 2)
        for cls in (fvs.CosineIndex, fvs.SimilarityIndex):
            index = cls([[1.0, 0.0], [0.0, 1.0]])
            for invalid in invalid_ids:
                for k in (0, 1):
                    with self.subTest(cls=cls, invalid=invalid, k=k):
                        with self.assertRaises(ValueError):
                            index.top_k([1.0, 0.0], k, candidate_indices=[invalid])
                        with self.assertRaises(ValueError):
                            index.top_k([1.0, 0.0], k, exclude_index=invalid)
                        with self.assertRaises(ValueError):
                            index.top_k_many([[1.0, 0.0]], k, exclude_indices=[invalid])
            for invalid in (True, math.nan, math.inf, -math.inf, "0.1", [], {}):
                with self.assertRaises(ValueError):
                    index.top_k([1.0, 0.0], 0, min_score=invalid)
            for exclusions in ([], [None, None], "bad", 1):
                with self.assertRaises(ValueError):
                    index.top_k_many([[1.0, 0.0]], 0, exclude_indices=exclusions)
            with self.assertRaises(ValueError):
                index.top_k_many([], 0, exclude_indices=[None])
            wrong_corpus = fvs.CandidateSelection([], corpus_size=3)
            with self.assertRaises(ValueError):
                index.top_k([1.0, 0.0], 0, candidate_indices=wrong_corpus)
            with self.assertRaises(ValueError):
                index.top_k_many([], 0, candidate_indices=wrong_corpus)
            with self.assertRaises(ValueError):
                cls([], dimensions=2).top_k([1.0, 0.0], 0, exclude_index=0)

    def test_json_rejects_invalid_filters_and_filters_without_ranking(self):
        for options in (
            {"candidate_indices": [True]}, {"candidate_indices": [2]},
            {"candidate_indices": [-1]}, {"candidate_indices": [1.0]},
            {"candidate_indices": "1"}, {"candidate_indices": {}},
            {"exclude_index": True}, {"exclude_index": 2}, {"exclude_index": -1},
            {"exclude_index": 1.0}, {"min_score": True}, {"min_score": "0.1"},
        ):
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    batch([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0]], top_k=0, **options)
        for options in ({"candidate_indices": []}, {"exclude_index": 0}, {"min_score": 0.0}):
            with self.assertRaisesRegex(ValueError, "require top_k"):
                batch([1.0, 0.0], [[1.0, 0.0]], **options)
        self.assertEqual(batch([1.0, 0.0], [[1.0, 0.0]], candidate_indices=None,
                               exclude_index=None, min_score=None)["scores"], [1.0])

    def test_selection_constructor_rejects_invalid_corpus_and_rows(self):
        for invalid in (True, -1, 1.0, 2**64, "2"):
            with self.assertRaises(ValueError):
                fvs.CandidateSelection([], corpus_size=invalid)
        for invalid in (True, -1, 1.0, 2**64, "1", 2):
            with self.assertRaises(ValueError):
                fvs.CandidateSelection([invalid], corpus_size=2)


@unittest.skipIf(np is None, "NumPy is optional")
class NumpyFilteredSearchTests(unittest.TestCase):
    def test_strided_arrays_and_native_integer_filters(self):
        rows = np.array([[1., 0.], [0., 1.], [2., 0.], [-1., 0.]])
        indices = np.array([0, 99, 2, 99, 3, 99], dtype=np.int64)[::2]
        selection = fvs.CandidateSelection(indices[::-1], corpus_size=np.int64(4))
        for cls in (fvs.CosineIndex, fvs.SimilarityIndex):
            index = cls(np.asfortranarray(rows))
            self.assertEqual(index.top_k(rows[0], 5, candidate_indices=indices,
                                         exclude_index=np.int64(0), min_score=np.float32(0)),
                             [(2, 1.0)])
            self.assertEqual(index.top_k_many(rows[::-1], 2, candidate_indices=selection,
                                              exclude_indices=np.arange(4)[::-1]),
                             [oracle(index.scores(row), 2, indices, (source,))
                              for source, row in zip(range(3, -1, -1), rows[::-1])])

    def test_boolean_complex_and_multidimensional_filters_are_rejected(self):
        index = fvs.SimilarityIndex([[1.0, 0.0], [0.0, 1.0]])
        for value in (np.bool_(True), np.float64(1), np.complex64(1)):
            with self.assertRaises(ValueError):
                index.top_k([1.0, 0.0], 0, candidate_indices=[value])
            with self.assertRaises(ValueError):
                index.top_k([1.0, 0.0], 0, exclude_index=value)
        for value in (np.array([[0, 1]]), np.array(1), np.array([True, False])):
            with self.assertRaises(ValueError):
                index.top_k([1.0, 0.0], 0, candidate_indices=value)
        for value in (np.bool_(True), np.complex64(1)):
            with self.assertRaises(ValueError):
                index.top_k([1.0, 0.0], 0, min_score=value)


if __name__ == "__main__":
    unittest.main()
