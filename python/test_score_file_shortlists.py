"""Rerank separate shortlists across two bounded saved-index scans."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import fast_vector_similarity as fvs


class FileShortlists(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "vectors"
        self.rows = [[float((i * 3 + j * i + j * j) % 17) for j in range(20)]
                     for i in range(7)]

    def test_range_self_exclusions_and_separate_shortlists(self):
        selections = [None, [1, 4, 4], [], [0, 3, 6], [0]]
        for measure in ["cosine_similarity", "distance_correlation", "hoeffding_d"]:
            index = fvs.SimilarityIndex(self.rows, measure)
            index.save(self.path)
            scores = index.scores_many(self.rows, seed=103)
            expected = []
            for query, selected in enumerate(selections, start=1):
                ids = range(7) if selected is None else set(selected)
                matches = [(i, scores[query][i]) for i in ids
                           if i != query and i != 6 and scores[query][i] >= 0]
                expected.append(sorted(matches, key=lambda m: (-m[1], m[0]))[:2])
            reusable = fvs.CandidateSelection(selections[1], corpus_size=7)
            for qb, cb in [(1, 3), (2, 1), (6, 9)]:
                lists = [None, reusable, [], list(selections[3]), [0]]
                with fvs.ScoreFileTopK(
                    self.path, self.path, 2, query_block_rows=qb, candidate_block_rows=cb,
                    seed=103, candidate_indices_by_query=lists, start_row=1, stop_row=6,
                    min_score=0.0, exclude_self=True, exclude_index=6,
                ) as scan:
                    lists[3].clear()  # The iterator owns its selections.
                    self.assertEqual([m for _, rows in scan for m in rows], expected)
                    self.assertTrue(scan.validated)

    def test_invalid_shortlists_and_empty_range(self):
        fvs.SimilarityIndex(self.rows, "cosine_similarity").save(self.path)
        for lists in [[], [None, None], [[7]], [[False]],
                      [fvs.CandidateSelection([], corpus_size=9)]]:
            with self.subTest(lists=lists), self.assertRaises(ValueError):
                fvs.ScoreFileTopK(self.path, self.path, 0, start_row=5, stop_row=6,
                                  candidate_indices_by_query=lists)
        with self.assertRaises(ValueError):
            fvs.ScoreFileTopK(self.path, self.path, 10, start_row=7,
                              candidate_indices=[], candidate_indices_by_query=[])
        with fvs.ScoreFileTopK(self.path, self.path, 10, start_row=7,
                               candidate_indices_by_query=[]) as scan:
            self.assertEqual(list(scan), [])
            self.assertTrue(scan.validated)

    def test_empty_shortlists_still_validate_unselected_candidate_payload(self):
        index = fvs.SimilarityIndex(self.rows, "cosine_similarity")
        index.save(self.path)
        bad = self.path.with_suffix(".corrupt")
        bad.write_bytes(self.path.read_bytes() + b"trailing bytes")
        scan = fvs.ScoreFileTopK(self.path, bad, 3, query_block_rows=7,
                                 candidate_indices_by_query=[[] for _ in self.rows])
        with self.assertRaises((ValueError, OSError)):
            next(scan)
        self.assertTrue(scan.closed)
        self.assertFalse(scan.validated)
        self.assertEqual(list(scan), [])

    def test_repeated_native_selection_outlives_its_python_owner(self):
        index = fvs.SimilarityIndex(self.rows, "cosine_similarity")
        index.save(self.path)
        shared = fvs.CandidateSelection([6, 0, 3], corpus_size=len(self.rows))
        lists = [shared, shared, [], shared]
        expected = [index.top_k(query, 2, candidate_indices=selection)
                    for query, selection in zip(self.rows[1:5], lists)]
        with fvs.ScoreFileTopK(self.path, self.path, 2, start_row=1, stop_row=5,
                               query_block_rows=2, candidate_block_rows=2,
                               candidate_indices_by_query=lists) as scan:
            del lists, shared
            self.assertEqual([row for _, batch in scan for row in batch], expected)
