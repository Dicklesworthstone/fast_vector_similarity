"""Cross-metric ranking over a saved, pinned angular index."""

import tempfile
import unittest
from pathlib import Path

import fast_vector_similarity as fvs


class FileRerankingTests(unittest.TestCase):
    def test_sampling_above_cap_preserves_original_candidate_seeds(self):
        rows = [[float((j * j + i * 19 * j + i) % 151) for j in range(1031)]
                for i in range(8)]
        angular = fvs.CosineLshIndex(fvs.CosineIndex(rows), tables=2, bits=2, seed=8)
        target = fvs.SimilarityIndex(rows, "approximate_distance_correlation")
        allowed = [1, 3, 5, 6]
        queries = [rows[2], rows[7]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "angular.fvslsh"
            angular.save(path)
            with fvs.CosineLshFileIndex(path) as disk:
                for seed in (17, 83):
                    expected = [target.top_k(q, 3, seed=seed, candidate_indices=allowed)
                                for q in queries]
                    actual = disk.top_k_reranked_many(queries, target, 3, probes_per_table=4,
                                                      seed=seed, candidate_indices=allowed)
                    self.assertEqual(actual, expected)

    def test_per_query_filters_and_single_query_against_materialized_candidates(self):
        rows = [
            [float((i * j * j + j * 7 + i * 13) % 37) for j in range(11)]
            for i in range(20)
        ]
        rows[2] = rows[0][:]
        rows[5] = [0.0] * 11
        angular = fvs.CosineLshIndex(fvs.CosineIndex(rows), tables=3, bits=3, seed=17)
        queries = [rows[0], rows[5], rows[8]]
        allowed = [[0, 2, 3, 5, 8, 11], None, []]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "angular.fvslsh"
            angular.save(path)
            with fvs.CosineLshFileIndex(path) as disk:
                for measure in ("pearson_correlation", "hoeffding_d", "jensen_shannon_dependency_measure"):
                    target = fvs.SimilarityIndex(rows, measure)
                    for probes in (1, 8):
                        batch = disk.top_k_reranked_many(
                            queries, target, 5, probes_per_table=probes, seed=23,
                            candidate_indices_by_query=allowed, exclude_index=2,
                            exclude_indices=[3, None, None], min_score=0.0,
                        )
                        for i, query in enumerate(queries):
                            ids = set(angular.candidates(query, probes_per_table=probes).indices)
                            if allowed[i] is not None:
                                ids.intersection_update(allowed[i])
                            ids.discard(2)
                            if i == 0:
                                ids.discard(3)
                            expected = target.top_k(query, 5, seed=23,
                                                    candidate_indices=sorted(ids), min_score=0.0)
                            self.assertEqual(batch[i], expected)
                            single = disk.top_k_reranked(query, target, 5, probes_per_table=probes,
                                                         seed=23, candidate_indices=sorted(ids),
                                                         min_score=0.0)
                            self.assertEqual(single, expected)
                with self.assertRaises(ValueError):
                    disk.top_k_reranked_many([], fvs.CosineIndex(rows[:2]), 0)
            with self.assertRaises(ValueError):
                disk.top_k_reranked(queries[0], target)


if __name__ == "__main__":
    unittest.main()
