"""Use saved angular postings to rerank a separate saved scoring corpus."""
import math
from pathlib import Path
import tempfile
import unittest

import fast_vector_similarity as fvs


class DiskCandidates(unittest.TestCase):
    def test_two_saved_indexes_rerank_only_retrieved_ids(self):
        rows = [[float((r*r + c*c + 3*r*c) % 37 - 18) for c in range(11)] for r in range(23)]
        rows[2] = [0.0] * 11
        rows[15] = list(rows[1])
        queries = [rows[1], rows[2], rows[8], rows[9]]
        target = fvs.SimilarityIndex(rows, "pearson_correlation")
        angular = fvs.CosineLshIndex(fvs.CosineIndex(rows), tables=4, bits=3, seed=47)
        dense = target.scores_many(queries)
        with tempfile.TemporaryDirectory() as directory:
            angular_path, target_path, query_path = (Path(directory) / name for name in ("a", "t", "q"))
            angular.save(angular_path)
            target.save(target_path)
            fvs.SimilarityIndex(queries, "pearson_correlation").save(query_path)
            with fvs.CosineLshFileIndex(angular_path) as disk:
                for start in range(0, len(queries), 2):
                    stop = start + 2
                    lists = disk.candidates_many(queries[start:stop], probes_per_table=2)
                    expected = []
                    for position, selected in enumerate(lists, start=start):
                        ids = angular.candidates(queries[position], probes_per_table=2).indices
                        self.assertEqual(selected.indices, ids)
                        self.assertEqual(disk.candidates(queries[position], probes_per_table=2).indices, ids)
                        hits = [(i, dense[position][i]) for i in ids if math.isfinite(dense[position][i])]
                        expected.append(sorted(hits, key=lambda hit: (-hit[1], hit[0]))[:3])
                    with fvs.ScoreFileTopK(query_path, target_path, 3, start_row=start, stop_row=stop,
                                           candidate_indices_by_query=lists, candidate_block_rows=2) as scan:
                        self.assertEqual([row for _, batch in scan for row in batch], expected)
                        self.assertTrue(scan.validated)
            with self.assertRaises(ValueError):
                disk.candidates_many([])
