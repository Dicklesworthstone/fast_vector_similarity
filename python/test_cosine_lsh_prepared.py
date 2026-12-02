"""Saved prepared queries and approximate graphs retain original row identity."""

import concurrent.futures
import tempfile
import unittest
from pathlib import Path

import fast_vector_similarity as fvs

try:
    import numpy as np
except ImportError:
    np = None


class CosineLshPreparedTests(unittest.TestCase):
    def setUp(self):
        self.rows = [[float((i * j + j * j) % (i + 7) - 3) for j in range(8)]
                     for i in range(40)]
        self.rows += [self.rows[20], [0.] * 8]
        self.exact = fvs.CosineIndex(self.rows)
        self.lookup = fvs.CosineLshIndex(self.exact, tables=3, bits=5, seed=42)

    def test_saved_query_indexes_match_raw_retrieval_and_ranking(self):
        queries = [self.rows[i] for i in (20, 41, 31, 40, 0)]
        queries += [[x * 1.e300 for x in self.rows[7]],
                    [x * 1.e-300 for x in self.rows[9]]]
        for cls in (fvs.CosineIndex, fvs.SimilarityIndex):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "queries.fvs"
                cls(queries).save(path)
                prepared = cls.load(path)
            restored = fvs.CosineLshIndex.from_bytes(self.lookup.to_bytes())
            for probes in (1, 7, 32):
                self.assertEqual(
                    [ids.indices for ids in restored.candidates_index(prepared, probes_per_table=probes)],
                    [ids.indices for ids in self.lookup.candidates_many(queries, probes_per_table=probes)],
                )
                for k in (0, 1, 10, 1000):
                    options = dict(k=k, probes_per_table=probes, min_score=0.)
                    self.assertEqual(restored.top_k_index(prepared, **options),
                                     self.lookup.top_k_many(queries, **options))
            self.assertEqual(restored.top_k_index(prepared), self.lookup.top_k_many(queries))

    def test_prepared_batches_support_shared_and_per_query_metadata(self):
        queries = [self.rows[i] for i in (20, 1, 41, 40)]
        prepared = fvs.CosineIndex(queries)
        selection = fvs.CandidateSelection([40, 20, 3, 7, 41], corpus_size=len(self.rows))
        for filters in (dict(candidate_indices=selection),
                        dict(candidate_indices_by_query=[selection, None, [], [20, 40]])):
            for probes in (1, 9, 32):
                options = dict(k=7, probes_per_table=probes, min_score=0., exclude_index=3,
                               exclude_indices=[20, None, 41, 40], **filters)
                self.assertEqual(self.lookup.top_k_index(prepared, **options),
                                 self.lookup.top_k_many(queries, **options))
        empty = fvs.CosineIndex([], dimensions=8)
        self.assertEqual(self.lookup.candidates_index(empty), [])
        self.assertEqual(self.lookup.top_k_index(empty, 0, candidate_indices_by_query=[]), [])

    def test_graph_matches_canonical_pairwise_scores_and_exhaustive_exact_graph(self):
        for probes in (1, 6, 32):
            retrieved = [set(ids.indices) for ids in self.lookup.candidates_many(
                self.rows, probes_per_table=probes)]
            for k in (0, 1, 7, 1000):
                for minimum in (None, 0., 1., 1.1):
                    graph = self.lookup.pairwise_top_k(k, probes_per_table=probes,
                                                      min_score=minimum)
                    complete = self.exact.pairwise_top_k(len(self.rows), min_score=minimum)
                    expected = [[(neighbor, score) for neighbor, score in neighbors
                                 if neighbor in retrieved[row]][:k]
                                for row, neighbors in enumerate(complete)]
                    self.assertEqual(graph, expected)
                    self.assertTrue(all(row != neighbor for row, neighbors in enumerate(graph)
                                        for neighbor, _ in neighbors))
                    if probes == 32:
                        self.assertEqual(graph, self.exact.pairwise_top_k(k, min_score=minimum))
        graph = self.lookup.pairwise_top_k(1)
        complete = self.exact.pairwise_top_k(1)
        self.assertEqual([neighbor for neighbor, _ in graph[20]], [40])
        self.assertEqual([neighbor for neighbor, _ in graph[40]], [20])
        self.assertEqual(graph[20], complete[20])
        self.assertEqual(graph[40], complete[40])
        self.assertEqual(graph[41], [])
        restored = fvs.CosineLshIndex.from_bytes(self.lookup.to_bytes())
        self.assertEqual(restored.pairwise_top_k(7, probes_per_table=8),
                         self.lookup.pairwise_top_k(7, probes_per_table=8))

    def test_graph_shapes_and_all_prepared_schemas_are_validated(self):
        for corpus, expected in ((fvs.CosineIndex([], dimensions=8), []),
                                 (fvs.CosineIndex([self.rows[0]]), [[]]),
                                 (fvs.CosineIndex([[], []]), [[], []])):
            lookup = fvs.CosineLshIndex(corpus, bits=2)
            self.assertEqual(lookup.pairwise_top_k(10), expected)
            for options in (dict(k=True), dict(probes_per_table=0), dict(probes_per_table=5),
                            dict(min_score=float("nan"))):
                with self.assertRaises(ValueError):
                    lookup.pairwise_top_k(**options)
        for queries in (fvs.SimilarityIndex([self.rows[0]], "pearson_correlation"),
                        fvs.SimilarityIndex([], "spearman_rho", dimensions=8),
                        fvs.CosineIndex([], dimensions=9)):
            with self.assertRaises(ValueError):
                self.lookup.top_k_index(queries, 0)
            with self.assertRaises(ValueError):
                self.lookup.candidates_index(queries)
        prepared = fvs.CosineIndex([self.rows[0]])
        for options in (dict(probes_per_table=0), dict(exclude_indices=[]),
                        dict(exclude_indices=[len(self.rows)]), dict(candidate_indices=[-1]),
                        dict(candidate_indices_by_query=[]), dict(min_score=float("inf"))):
            with self.assertRaises(ValueError):
                self.lookup.top_k_index(prepared, 0, **options)

    @unittest.skipIf(np is None, "NumPy is optional")
    def test_prepared_numpy_layouts_and_shared_concurrent_searches(self):
        queries = np.asfortranarray(np.asarray(self.rows, dtype=np.float64))[::-4, ::-1]
        prepared = fvs.CosineIndex(queries)
        expected = self.lookup.top_k_many(queries, 7, probes_per_table=9)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(self.lookup.top_k_index, prepared, 7, probes_per_table=9)
                       for _ in range(8)]
            self.assertTrue(all(f.result() == expected for f in futures))


if __name__ == "__main__":
    unittest.main()
