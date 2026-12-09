"""Fused retrieval from two saved indexes over sparse, overlapping angular buckets."""

import tempfile
import unittest
from pathlib import Path

import fast_vector_similarity as fvs


class FileTargetRerankTests(unittest.TestCase):
    def test_seeded_scores_keep_global_ids_across_chunks(self):
        rows = [[float((j * j + i * 19 * j + i) % 151) for j in range(1031)]
                for i in range(9)]
        rows[6] = rows[1][:]
        rows[8] = [0.0] * 1031
        queries = [rows[2], rows[7], rows[8]]
        target = fvs.SimilarityIndex(rows, "approximate_distance_correlation")
        angular = fvs.CosineLshIndex(fvs.CosineIndex(rows), tables=2, bits=2, seed=8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "angular.fvslsh"
            scoring_path = Path(directory) / "sampled.fvs"
            angular.save(path)
            target.save(scoring_path)
            with fvs.CosineLshFileIndex(path) as disk:
                for seed in (17, 83):
                    options = dict(probes_per_table=4, seed=seed, exclude_index=4,
                                   candidate_indices_by_query=[[1, 3, 4, 5, 6], None, []],
                                   exclude_indices=[3, 0, None], min_score=0.0)
                    expected = disk.top_k_reranked_many(queries, target, 4, **options)
                    for chunk in (1, 3, 99):
                        self.assertEqual(disk.top_k_reranked_file_many(
                            queries, scoring_path, 4, chunk_rows=chunk, **options), expected)
                    single = dict(probes_per_table=4, seed=seed, candidate_indices=[1, 5, 6])
                    self.assertEqual(disk.top_k_reranked_file(
                        queries[0], scoring_path, 3, chunk_rows=2, **single),
                        disk.top_k_reranked(queries[0], target, 3, **single))

    def test_closed_and_invalid_requests_and_corrupt_unused_target(self):
        rows = [[0.0, 1.0, 2.0], [1.0, 2.0, 0.0], [2.0, 0.0, 1.0]]
        with tempfile.TemporaryDirectory() as directory:
            angular = Path(directory) / "angular.fvslsh"
            scoring = Path(directory) / "pearson.fvs"
            fvs.CosineLshIndex(fvs.CosineIndex(rows), tables=2, bits=2).save(angular)
            fvs.SimilarityIndex(rows, "pearson_correlation").save(scoring)
            with fvs.CosineLshFileIndex(angular) as disk:
                self.assertEqual(disk.top_k_reranked_file_many([], scoring), [])
                for options in (dict(chunk_rows=0), dict(probes_per_table=0),
                                dict(candidate_indices_by_query=[[]]), dict(exclude_index=len(rows))):
                    with self.assertRaises(ValueError):
                        disk.top_k_reranked_file_many([], scoring, 0, **options)
                with self.assertRaises(FileNotFoundError):
                    disk.top_k_reranked_file(rows[0], scoring.with_suffix(".missing"))
                with scoring.open("ab") as file:
                    file.write(b"extra")
                for queries in ([], [rows[0]]):
                    with self.assertRaises(ValueError):
                        disk.top_k_reranked_file_many(queries, scoring, 0, chunk_rows=1)
            with self.assertRaises(ValueError):
                disk.top_k_reranked_file(rows[0], scoring)


if __name__ == "__main__":
    unittest.main()
