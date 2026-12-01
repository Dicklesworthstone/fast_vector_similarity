"""Each query can rerank its own sparse list of original candidate IDs."""
import unittest

import fast_vector_similarity as fvs


class QueryShortlistTests(unittest.TestCase):
    def test_raw_prepared_and_cosine_facade_match_individual_filters(self):
        corpus = [[1., 2., 3.], [3., 2., 1.], [1., 2., 3.], [0., 1., 0.], [1., 0., 0.]]
        queries = [corpus[2], corpus[3], corpus[0], corpus[1]]
        selection = fvs.CandidateSelection([4, 3, 0], corpus_size=5)
        shortlists = [[2, 0, 2, 1, 4], [], None, selection]
        exclusions = [4, None, 1, 3]
        for make_index in (fvs.CosineIndex, lambda rows: fvs.SimilarityIndex(rows, "cosine_similarity")):
            index = make_index(corpus)
            expected = []
            for query, allowed, excluded in zip(queries, shortlists, exclusions):
                eligible = range(len(corpus)) if allowed is None else getattr(allowed, "indices", allowed)
                eligible = [row for row in eligible if row != excluded]
                expected.append(index.top_k(query, 2, candidate_indices=eligible, exclude_index=1, min_score=0.0))
            filters = dict(candidate_indices_by_query=shortlists, exclude_indices=exclusions, exclude_index=1, min_score=0.0)
            self.assertEqual(index.top_k_many(queries, 2, **filters), expected)
            self.assertEqual(index.top_k_index(make_index(queries), 2, **filters), expected)
            self.assertEqual([row for row, _ in expected[0]], [0, 2])

    def test_invalid_shortlists_are_checked_before_early_returns(self):
        rows = [[0., 1.], [1., 0.]]
        index = fvs.SimilarityIndex(rows, "cosine_similarity")
        for method, queries in ((index.top_k_many, rows), (index.top_k_index, index)):
            for bad in ([[]], [[], [], []], [[], [2]], [[], [-1]], [[], [True]],
                        [[], fvs.CandidateSelection([], corpus_size=3)]):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    method(queries, 0, candidate_indices_by_query=bad)
            with self.assertRaises(ValueError):
                method(queries, 0, candidate_indices_by_query=[[], []], candidate_indices=[])
        self.assertEqual(index.top_k_many([], 0, candidate_indices_by_query=[]), [])
        with self.assertRaises(ValueError):
            index.top_k_many([], 0, candidate_indices_by_query=[], exclude_index=2)

    def test_array_shortlists_follow_logical_rows_and_validate_empty_shapes(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is unavailable")
        index = fvs.CosineIndex([[1., 2.], [2., 1.], [1., 0.]])
        queries = [[1., 2.], [2., 1.]]
        shortlists = np.array([[1, 2], [0, 1]])[::-1, ::-1]
        self.assertEqual(index.top_k_many(queries, 2, candidate_indices_by_query=shortlists),
                         [index.top_k(q, 2, candidate_indices=ids) for q, ids in zip(queries, shortlists)])
        with self.assertRaises(ValueError):
            index.top_k_many([], 0, candidate_indices_by_query=np.empty((0, 2, 3), dtype=int))
