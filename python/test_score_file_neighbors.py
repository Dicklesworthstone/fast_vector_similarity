"""Directed nearest neighbors across two independently batched index files."""

from pathlib import Path
import tempfile
import unittest

import fast_vector_similarity as fvs

from test_score_file import MEASURES, fixture


class ScoreFileNeighborTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.queries = Path(folder.name) / "queries.fvs"
        self.candidates = Path(folder.name) / "candidates.fvs"

    def save(self, queries, candidates, measure="cosine_similarity", dimensions=None):
        query = fvs.SimilarityIndex(queries, measure, dimensions=dimensions)
        corpus = fvs.SimilarityIndex(candidates, measure, dimensions=dimensions)
        query.save(self.queries)
        corpus.save(self.candidates)
        return query, corpus

    def scan(self, k, **options):
        return fvs.ScoreFileTopK(self.queries, self.candidates, k, **options)

    def collect(self, scanner):
        rows = []
        self.assertIs(iter(scanner), scanner)
        for offset, matches in scanner:
            self.assertEqual(offset, scanner.start_row + len(rows))
            self.assertEqual(len(matches), min(scanner.query_block_rows, scanner.stop_row - offset))
            rows.extend(matches)
        self.assertEqual(len(rows), scanner.stop_row - scanner.start_row)
        self.assertTrue(scanner.closed and scanner.validated)
        return rows

    def test_all_metrics_match_directed_index_search_in_the_requested_range(self):
        for measure in MEASURES:
            with self.subTest(measure=measure):
                query, corpus = self.save(fixture(6, shift=3), fixture(7), measure)
                with self.scan(3, query_block_rows=2, candidate_block_rows=3,
                               min_score=0.0, start_row=1, stop_row=6) as scanner:
                    self.assertEqual((scanner.query_rows, scanner.candidate_rows, scanner.dimensions),
                                     (6, 7, 31))
                    self.assertEqual((scanner.start_row, scanner.stop_row, scanner.k,
                                      scanner.similarity_measure, scanner.min_score),
                                     (1, 6, 3, measure, 0.0))
                    seed = scanner.seed
                    expected = corpus.top_k_index(query, 3, seed=seed, min_score=0.0)
                    self.assertEqual(self.collect(scanner), expected[1:6])
                with self.scan(3, seed=seed, min_score=0.0,
                               query_block_rows=1, candidate_block_rows=5) as replay:
                    self.assertEqual(self.collect(replay), expected)

    def test_seeded_subsampling_uses_global_candidate_identity(self):
        query, corpus = self.save(fixture(4, 1027, 7), fixture(6, 1027),
                                  "approximate_distance_correlation")
        expected = corpus.top_k_index(query, 6, seed=2**64 - 1)
        with self.scan(6, seed=2**64 - 1, start_row=1, query_block_rows=2,
                       candidate_block_rows=2) as scanner:
            self.assertEqual(self.collect(scanner), expected[1:])

    def test_same_path_keeps_matching_ids_ties_and_inclusive_threshold(self):
        self.save([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 0.0]], [[1.0, 0.0]])
        with fvs.ScoreFileTopK(self.queries, self.queries, 9, min_score=1.0,
                               candidate_block_rows=1) as scanner:
            self.assertEqual(self.collect(scanner),
                             [[(0, 1.0), (1, 1.0)], [(0, 1.0), (1, 1.0)], [(2, 1.0)], []])

    def test_empty_sides_empty_range_and_zero_k_validate(self):
        for n, m, k in ((0, 4, 2), (4, 0, 2), (0, 0, 0), (4, 5, 0)):
            self.save(fixture(n), fixture(m), dimensions=31)
            with self.scan(k) as scanner:
                self.assertEqual(self.collect(scanner), [[] for _ in range(n)])
        with self.scan(3, start_row=2, stop_row=2) as scanner:
            self.assertEqual(self.collect(scanner), [])

    def test_lifecycle_and_unread_suffix_validation(self):
        self.save(fixture(6), fixture(5))
        with self.scan(2, query_block_rows=1) as finished:
            next(finished)
            self.assertFalse(finished.validated)
        self.assertTrue(finished.closed and finished.validated)
        finished.finish()
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with self.scan(2) as abandoned:
                raise RuntimeError("abort")
        self.assertTrue(abandoned.closed)
        self.assertFalse(abandoned.validated)
        with self.assertRaises(ValueError):
            abandoned.finish()
        for bad in (self.queries, self.candidates):
            original = bad.read_bytes()
            bad.write_bytes(original + b"x")
            scanner = self.scan(0, query_block_rows=1, start_row=1, stop_row=2)
            with self.assertRaises(ValueError):
                next(scanner)
            self.assertTrue(scanner.closed)
            self.assertFalse(scanner.validated)
            self.assertEqual(list(scanner), [])
            bad.write_bytes(original)

    def test_invalid_python_options_and_schema_mismatches(self):
        self.save(fixture(3), fixture(4))
        for options in ({"start_row": -1}, {"stop_row": 4}, {"start_row": 2, "stop_row": 1},
                        {"query_block_rows": 0}, {"candidate_block_rows": True},
                        {"seed": -1}, {"min_score": float("nan")}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.scan(1, **options)
        for k in (-1, True, 0.5):
            with self.assertRaises(ValueError):
                self.scan(k)
        fvs.SimilarityIndex([[1.0, 3.0]]).save(self.candidates)
        with self.assertRaises(ValueError):
            self.scan(2)
        fvs.SimilarityIndex(fixture(3), "kendall_tau").save(self.candidates)
        with self.assertRaises(ValueError):
            self.scan(2)
