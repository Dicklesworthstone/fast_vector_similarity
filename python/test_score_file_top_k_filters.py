"""Saved-file top-k filters retain original IDs, seeds, and full validation."""

import math
from pathlib import Path
import struct
import tempfile
import unittest

import fast_vector_similarity as fvs

try:
    import numpy as np
except ImportError:
    np = None


MEASURES = (
    "spearman_rho", "kendall_tau", "approximate_distance_correlation",
    "jensen_shannon_dependency_measure", "hoeffding_d", "normalized_mutual_information",
    "cosine_similarity", "distance_correlation", "pearson_correlation",
)


def fixture(rows, width=19, salt=3):
    return [[float((c*c + (r+salt)*c + 13*r + salt) % 43 - 21)
             for c in range(width)] for r in range(rows)]


def ranked(scores, k, selected=None, excluded=None, minimum=None, exclude_self=False):
    selected = None if selected is None else set(selected)
    output = []
    for query, row in enumerate(scores):
        matches = [(index, score) for index, score in enumerate(row)
                   if math.isfinite(score)
                   and (selected is None or index in selected)
                   and index != excluded
                   and (not exclude_self or index != query)
                   and (minimum is None or score >= minimum)]
        matches.sort(key=lambda match: (-match[1], match[0]))
        output.append(matches[:k])
    return output


class ScoreFileTopKFilterTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.qpath = Path(self.directory.name) / "queries.fvs"
        self.cpath = Path(self.directory.name) / "candidates.fvs"

    def assert_matches(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for actual_row, expected_row in zip(actual, expected):
            self.assertEqual(len(actual_row), len(expected_row))
            for (actual_id, actual_score), (expected_id, expected_score) in zip(actual_row, expected_row):
                self.assertEqual(actual_id, expected_id)
                self.assertEqual(struct.pack("<d", actual_score), struct.pack("<d", expected_score))

    def collect(self, search):
        output = []
        offset = search.start_row
        for first, rows in search:
            self.assertEqual(first, offset)
            self.assertTrue(0 < len(rows) <= search.query_block_rows)
            offset += len(rows)
            self.assertEqual(search.validated, offset == search.stop_row)
            output.extend(rows)
        self.assertEqual(offset, search.stop_row)
        self.assertTrue(search.closed and search.validated)
        search.finish()
        with self.assertRaises(StopIteration):
            next(search)
        return output

    def test_all_metrics_match_raw_dense_oracle_with_sparse_ids_and_resumed_query_rows(self):
        queries = fixture(9)
        candidates = fixture(7, salt=11)
        queries[0] = [0.0] * 19
        queries[5] = [7.0] * 19
        candidates[2] = [0.0] * 19
        candidates[5] = list(candidates[0])
        selected = [6, 0, 1, 3, 5, 3]
        for measure in MEASURES:
            with self.subTest(measure=measure):
                query_index = fvs.SimilarityIndex(queries, measure)
                candidate_index = fvs.SimilarityIndex(candidates, measure)
                query_index.save(self.qpath)
                candidate_index.save(self.cpath)
                scores = candidate_index.scores_many(queries, seed=197)
                reusable = fvs.CandidateSelection(selected, corpus_size=7)
                for k, minimum in ((0, None), (3, 0.0), (99, None)):
                    expected = ranked(scores, k, selected, 1, minimum, True)
                    for qb, cb, selection in ((1, 1, selected), (3, 2, reusable), (32, 32, selected)):
                        with fvs.ScoreFileTopK(
                            self.qpath, self.cpath, k, seed=197,
                            query_block_rows=qb, candidate_block_rows=cb,
                            candidate_indices=selection, exclude_index=1, min_score=minimum,
                            exclude_self=True, start_row=2, stop_row=9,
                        ) as search:
                            self.assertTrue(search.exclude_self)
                            self.assertEqual(search.exclude_index, 1)
                            self.assertEqual(search.min_score, minimum)
                            self.assert_matches(self.collect(search), expected[2:9])

    def test_sampled_cap_boundary_preserves_directed_candidate_seeds(self):
        selected = [4, 1, 3, 4]
        for width in (1000, 1001):
            queries = fixture(3, width, 7)
            candidates = fvs.SimilarityIndex(fixture(5, width, 17), "approximate_distance_correlation")
            fvs.SimilarityIndex(queries, "approximate_distance_correlation").save(self.qpath)
            candidates.save(self.cpath)
            for seed in (0, 2**64 - 1):
                expected = ranked(candidates.scores_many(queries, seed=seed), 3, selected, 4, None, True)
                for qb, cb in ((1, 1), (2, 3)):
                    with fvs.ScoreFileTopK(
                        self.qpath, self.cpath, 3, seed=seed,
                        query_block_rows=qb, candidate_block_rows=cb,
                        candidate_indices=selected, exclude_index=4, exclude_self=True,
                        start_row=1, stop_row=3,
                    ) as search:
                        self.assert_matches(self.collect(search), expected[1:3])

    def test_self_exclusion_is_opt_in_and_keeps_duplicate_vectors_at_other_ids(self):
        values = [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]
        index = fvs.SimilarityIndex(values, "cosine_similarity")
        index.save(self.qpath)
        with fvs.ScoreFileTopK(self.qpath, self.qpath, 2, min_score=1.0) as default:
            self.assertFalse(default.exclude_self)
            self.assertIsNone(default.exclude_index)
            self.assertEqual(self.collect(default), [[(0, 1.0), (1, 1.0)],
                                                     [(0, 1.0), (1, 1.0)],
                                                     [(2, 1.0)], [(3, 1.0)]])
        with fvs.ScoreFileTopK(self.qpath, self.qpath, 2, min_score=1.0, exclude_self=True,
                              query_block_rows=2, candidate_block_rows=1) as search:
            self.assertEqual(self.collect(search), [[(1, 1.0)], [(0, 1.0)], [], []])
        with fvs.ScoreFileTopK(self.qpath, self.qpath, 2, min_score=1.0, exclude_self=True,
                              exclude_index=1, query_block_rows=3, candidate_block_rows=2) as search:
            self.assertEqual(self.collect(search), [[], [(0, 1.0)], [], []])

        # The iterator owns a snapshot of the caller's IDs.
        selection = [3, 1, 0]
        search = fvs.ScoreFileTopK(self.qpath, self.qpath, 2, min_score=1.0, exclude_self=True,
                                  candidate_indices=selection, start_row=1, stop_row=4)
        selection.clear()
        self.assertEqual(self.collect(search), [[(0, 1.0)], [], []])

    def test_invalid_filters_are_checked_for_zero_k_and_empty_query_ranges(self):
        fvs.SimilarityIndex(fixture(3), "cosine_similarity").save(self.qpath)
        fvs.SimilarityIndex(fixture(4), "cosine_similarity").save(self.cpath)
        qbytes, cbytes = self.qpath.read_bytes(), self.cpath.read_bytes()
        invalid = [
            {"candidate_indices": [4]}, {"candidate_indices": [-1]},
            {"candidate_indices": [True]}, {"candidate_indices": [1.5]},
            {"candidate_indices": [[0]]},
            {"candidate_indices": fvs.CandidateSelection([], corpus_size=5)},
            {"candidate_indices": [], "exclude_index": 4},
            {"exclude_index": -1}, {"exclude_index": True},
            {"exclude_index": 1.5}, {"exclude_index": "1"},
            {"candidate_indices": [], "min_score": math.nan},
            {"min_score": math.inf},
        ]
        for filters in invalid:
            for k, start, stop in ((0, 0, 3), (3, 1, 1)):
                with self.subTest(filters=filters, k=k), self.assertRaises(ValueError):
                    fvs.ScoreFileTopK(self.qpath, self.cpath, k, start_row=start, stop_row=stop,
                                      exclude_self=True, **filters)
        self.assertEqual(self.qpath.read_bytes(), qbytes)
        self.assertEqual(self.cpath.read_bytes(), cbytes)
        with fvs.ScoreFileTopK(self.qpath, self.cpath, 3, candidate_indices=[], exclude_self=True) as search:
            self.assertEqual(self.collect(search), [[], [], []])
        with fvs.ScoreFileTopK(self.qpath, self.cpath, 3, start_row=1, stop_row=1,
                              candidate_indices=[], exclude_self=True) as search:
            self.assertEqual(self.collect(search), [])

    def test_filtered_and_empty_work_still_rejects_corruption_outside_requested_rows(self):
        qbytes = fvs.SimilarityIndex(fixture(5, 11), "kendall_tau").to_bytes()
        cbytes = fvs.SimilarityIndex(fixture(6, 11, 13), "kendall_tau").to_bytes()
        for bad_query in (False, True):
            original = qbytes if bad_query else cbytes
            bad_checksum = bytearray(original)
            bad_checksum[-1] ^= 1
            for bad in (bad_checksum, original[:-2], original + b"extra"):
                self.qpath.write_bytes(bad if bad_query else qbytes)
                self.cpath.write_bytes(cbytes if bad_query else bad)
                for selected in ([1], []):
                    for k in (0, 2):
                        for start, stop in ((1, 2), (2, 2)):
                            search = fvs.ScoreFileTopK(
                                self.qpath, self.cpath, k,
                                query_block_rows=2, candidate_block_rows=2,
                                candidate_indices=selected, exclude_self=True,
                                start_row=start, stop_row=stop,
                            )
                            with self.assertRaises(ValueError):
                                next(search)
                            self.assertTrue(search.closed)
                            self.assertFalse(search.validated)
                            with self.assertRaises(StopIteration):
                                next(search)
                            with self.assertRaises(ValueError):
                                search.finish()

    def test_failed_later_pass_does_not_publish_its_batch_or_mutate_retained_results(self):
        queries = fvs.SimilarityIndex(fixture(5, 13), "kendall_tau")
        candidates = fvs.SimilarityIndex(fixture(6, 13, 11), "kendall_tau")
        queries.save(self.qpath)
        candidates.save(self.cpath)
        expected = candidates.top_k_index(queries, 2, seed=3, candidate_indices=[0, 2, 5],
                                           exclude_indices=list(range(5)))
        search = fvs.ScoreFileTopK(
            self.qpath, self.cpath, 2, seed=3, candidate_indices=[0, 2, 5],
            exclude_self=True, query_block_rows=2, candidate_block_rows=2,
        )
        offset, retained = next(search)
        self.assertEqual(offset, 0)
        self.assert_matches(retained, expected[:2])
        self.assertFalse(search.validated)
        bad = bytearray(candidates.to_bytes())
        bad[-1] ^= 1
        # Write into the existing pinned inode.
        self.cpath.write_bytes(bad)
        with self.assertRaises(ValueError):
            next(search)
        self.assertTrue(search.closed)
        self.assertFalse(search.validated)
        with self.assertRaises(StopIteration):
            next(search)
        self.assert_matches(retained, expected[:2])

    @unittest.skipIf(np is None, "NumPy is optional")
    def test_numpy_sparse_ids_preserve_original_candidate_numbers(self):
        queries = fvs.SimilarityIndex(np.asarray(fixture(5)), "cosine_similarity")
        candidates = fvs.SimilarityIndex(np.asarray(fixture(7, salt=11)), "cosine_similarity")
        queries.save(self.qpath)
        candidates.save(self.cpath)
        selected = np.array([6, 0, 4, 1, 6], dtype=np.int64)[::-1]
        expected = candidates.top_k_index(queries, 3, candidate_indices=selected,
                                           exclude_index=np.int64(4), exclude_indices=list(range(5)))
        with fvs.ScoreFileTopK(
            self.qpath, self.cpath, np.int64(3), candidate_indices=selected,
            exclude_index=np.int64(4), exclude_self=True,
            query_block_rows=3, candidate_block_rows=2, start_row=1, stop_row=5,
        ) as search:
            self.assert_matches(self.collect(search), expected[1:5])


if __name__ == "__main__":
    unittest.main()
