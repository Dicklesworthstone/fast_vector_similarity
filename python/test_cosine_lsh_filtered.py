"""Metadata-filtered angular search agrees with exact shortlist reranking."""

import concurrent.futures
import unittest

import fast_vector_similarity as fvs

try:
    import numpy as np
except ImportError:
    np = None


class CosineLshFilteredTests(unittest.TestCase):
    def setUp(self):
        self.rows = [[float((i * j + j * j) % (i + 7) - 3) for j in range(8)]
                     for i in range(80)]
        self.rows += [self.rows[20], [0.] * 8]
        self.exact = fvs.CosineIndex(self.rows)
        self.lookup = fvs.CosineLshIndex(self.exact, tables=3, bits=6, seed=42)

    def oracle(self, query, k, probes, allowed=None, excluded=(), minimum=None):
        retrieved = set(self.lookup.candidates(query, probes_per_table=probes).indices)
        if allowed is not None:
            retrieved.intersection_update(allowed)
        retrieved.difference_update(excluded)
        return self.exact.top_k(query, k, candidate_indices=sorted(retrieved),
                                min_score=minimum)

    def test_single_filters_before_ranking_and_preserves_original_ids(self):
        allowed = list(range(0, len(self.rows), 2)) + [3, 20, 20]
        selection = fvs.CandidateSelection(allowed, corpus_size=len(self.rows))
        for probes in (1, 7, 64):
            for k in (0, 1, 12, 1000):
                for minimum in (None, 0., 1.):
                    expected = self.oracle(self.rows[20], k, probes, allowed, (20,), minimum)
                    for candidates in (allowed, selection):
                        self.assertEqual(self.lookup.top_k(
                            self.rows[20], k, probes_per_table=probes,
                            candidate_indices=candidates, exclude_index=20,
                            min_score=minimum), expected)
        self.assertEqual(self.lookup.top_k(self.rows[20], 2, probes_per_table=64,
                                          candidate_indices=[80, 20], exclude_index=20),
                         self.exact.top_k(self.rows[20], 2, candidate_indices=[80]))

    def test_batch_shared_and_per_query_filters_combine_both_exclusions(self):
        queries = [self.rows[i] for i in (20, 31, 81, 80)]
        exclusions = [20, None, 81, 80]
        shared = fvs.CandidateSelection([0, 3, 20, 31, 80, 81],
                                        corpus_size=len(self.rows))
        filters = [shared, None, [], [20, 80, 31, 31]]
        for probes in (1, 9, 64):
            expected = [self.oracle(q, 5, probes, shared.indices, (31, excluded), 0.)
                        for q, excluded in zip(queries, exclusions)]
            self.assertEqual(self.lookup.top_k_many(
                queries, 5, probes_per_table=probes, candidate_indices=shared,
                exclude_index=31, exclude_indices=exclusions, min_score=0.), expected)
            expected = [self.oracle(q, 5, probes,
                                   ids.indices if isinstance(ids, fvs.CandidateSelection) else ids,
                                   (31, excluded), 0.)
                        for q, ids, excluded in zip(queries, filters, exclusions)]
            options = dict(k=5, probes_per_table=probes, exclude_index=31, min_score=0.)
            self.assertEqual(self.lookup.top_k_many(
                queries, candidate_indices_by_query=filters,
                exclude_indices=exclusions, **options), expected)
            self.assertEqual(self.lookup.top_k_many(
                queries[::-1], candidate_indices_by_query=filters[::-1],
                exclude_indices=exclusions[::-1], **options), expected[::-1])
            for i in range(len(queries)):
                self.assertEqual(self.lookup.top_k_many(
                    queries[i:i + 1], candidate_indices_by_query=filters[i:i + 1],
                    exclude_indices=exclusions[i:i + 1], **options), expected[i:i + 1])

    def test_empty_selection_is_distinct_from_no_filter(self):
        query = self.rows[20]
        self.assertTrue(self.lookup.top_k(query, 10, candidate_indices=None))
        self.assertEqual(self.lookup.top_k(query, 10, candidate_indices=[]), [])
        self.assertEqual(self.lookup.top_k_many([query, query], 10,
                                              candidate_indices_by_query=[[], None]),
                         [[], self.lookup.top_k(query, 10)])
        self.assertEqual(self.lookup.top_k_many([], 0, candidate_indices_by_query=[]), [])

    def test_all_filter_schemas_are_validated_even_when_k_is_zero(self):
        wrong = fvs.CandidateSelection([], corpus_size=len(self.rows) + 1)
        for candidates in (wrong, [len(self.rows)], [-1], [True], [1.5], [[0]], 0):
            with self.subTest(candidates=candidates):
                with self.assertRaises(ValueError):
                    self.lookup.top_k(self.rows[0], 0, candidate_indices=candidates)
                with self.assertRaises(ValueError):
                    self.lookup.top_k_many([self.rows[0]], 0,
                                          candidate_indices_by_query=[candidates])
        for options in (
            dict(candidate_indices=[], candidate_indices_by_query=[[]]),
            dict(candidate_indices_by_query=[]),
            dict(candidate_indices_by_query=[[], []]),
            dict(candidate_indices=[], exclude_index=len(self.rows)),
            dict(candidate_indices_by_query=[[]], exclude_indices=[len(self.rows)]),
            dict(candidate_indices_by_query=[[]], min_score=float("nan")),
            dict(candidate_indices_by_query=[[]], probes_per_table=0),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.lookup.top_k_many([self.rows[0]], 0, **options)
        with self.assertRaises(ValueError):
            self.lookup.top_k_many([], 0, candidate_indices=wrong)
        with self.assertRaises(ValueError):
            self.lookup.top_k_many([], 0, candidate_indices_by_query=[], exclude_index=999)

    @unittest.skipIf(np is None, "NumPy is optional")
    def test_numpy_saved_indexes_and_concurrent_filtered_queries(self):
        queries = np.asfortranarray(np.asarray(self.rows, dtype=np.float64))[::-7]
        ids = np.arange(len(self.rows), dtype=np.int64)[::-2]
        selection = fvs.CandidateSelection(ids, corpus_size=len(self.rows))
        options = dict(k=7, probes_per_table=9, candidate_indices=selection)
        expected = self.lookup.top_k_many(queries, **options)
        restored = fvs.CosineLshIndex.from_bytes(self.lookup.to_bytes())
        self.assertEqual(restored.top_k_many(queries, **options), expected)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(restored.top_k_many, queries, **options) for _ in range(8)]
            self.assertTrue(all(f.result() == expected for f in futures))


if __name__ == "__main__":
    unittest.main()
