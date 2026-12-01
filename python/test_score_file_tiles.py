"""Rectangular retrieval with independent query and candidate row identities."""

import math
from pathlib import Path
import tempfile
import unittest

import fast_vector_similarity as fvs


class ScoreFileTileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.qpath, self.cpath = Path(temp.name) / "queries", Path(temp.name) / "candidates"

    def test_rectangles_reconstruct_prepared_scores(self):
        for measure, width in (("cosine_similarity", 5), ("approximate_distance_correlation", 1025),
                               ("jensen_shannon_dependency_measure", 37)):
            with self.subTest(measure=measure):
                query = fvs.SimilarityIndex([[0] * width] + [
                    [(i * j + 3) % 37 for j in range(width)] for i in (4, 7)
                ], measure)
                candidate = fvs.SimilarityIndex([
                    [(i * j + j * j) % (i + 11) for j in range(width)] for i in range(5)
                ], measure)
                query.save(self.qpath)
                candidate.save(self.cpath)
                expected = candidate.scores_index(query, seed=19)
                with fvs.ScoreFileTiles(self.qpath, self.cpath, seed=19,
                                        query_block_rows=2, candidate_block_rows=3) as scores:
                    self.assertEqual((scores.query_rows, scores.candidate_rows, scores.dimensions,
                                      scores.similarity_measure), (3, 5, width, measure))
                    offsets = []
                    for q, c, block in scores:
                        offsets.append((q, c))
                        self.assertEqual(len(block), min(2, 3 - q))
                        for i, row in enumerate(block, q):
                            self.assertEqual(len(row), min(3, 5 - c))
                            for j, value in enumerate(row, c):
                                reference = expected[i][j]
                                if math.isnan(reference):
                                    self.assertTrue(math.isnan(value))
                                else:
                                    self.assertEqual(value, reference)
                    self.assertEqual(offsets, [(0, 0), (0, 3), (2, 0), (2, 3)])
                    self.assertTrue(scores.validated and scores.closed)

    def test_snapshot_integrity_even_with_empty_opposite_axis(self):
        for empty, nonempty in ((self.qpath, self.cpath), (self.cpath, self.qpath)):
            fvs.CosineIndex([], dimensions=2).save(empty)
            fvs.CosineIndex([[1, 3]]).save(nonempty)
            with fvs.ScoreFileTiles(self.qpath, self.cpath) as scores:
                self.assertEqual(list(scores), [])
                self.assertTrue(scores.validated)
            nonempty.write_bytes(nonempty.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                with fvs.ScoreFileTiles(self.qpath, self.cpath) as scores:
                    list(scores)

    def test_validation_and_lifetime(self):
        for options in ({"query_block_rows": 0}, {"candidate_block_rows": True},
                        {"query_block_rows": -1}, {"seed": -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                fvs.ScoreFileTiles(self.qpath, self.cpath, **options)
        fvs.CosineIndex([[1, 2], [3, 4]]).save(self.qpath)
        fvs.CosineIndex([[1, 2, 3]]).save(self.cpath)
        with self.assertRaises(ValueError):
            fvs.ScoreFileTiles(self.qpath, self.cpath)
        with fvs.ScoreFileTiles(self.qpath, self.qpath, query_block_rows=1) as scores:
            next(scores)
        self.assertTrue(scores.closed and scores.validated)
        scores = fvs.ScoreFileTiles(self.qpath, self.qpath)
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with scores:
                raise RuntimeError("abort")
        self.assertTrue(scores.closed)
        self.assertFalse(scores.validated)
