"""Exact bounded retrieval between two saved corpora, with native Python results."""

from concurrent.futures import ThreadPoolExecutor
import math
import operator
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


def fixture(rows, dimensions=37, salt=0):
    values = [[float((j*j + (i+salt+3)*j + 7*i + salt) % 43 - 21)
               for j in range(dimensions)] for i in range(rows)]
    if rows > 2:
        values[1] = [0.0] * dimensions
        values[2] = list(values[0])
    return values


def checksum(body):
    digest = 0xcbf29ce484222325
    for byte in body:
        digest = ((digest ^ byte) * 0x100000001b3) & ((1 << 64) - 1)
    return bytes(body) + struct.pack("<Q", digest)


def legacy(rows):
    dimensions = len(rows[0]) if rows else 0
    body = struct.pack("<8sI4BQQQ", b"FVSIDX\0\0", 1, 5, 0, 0, 0,
                       len(rows), dimensions, 8 * len(rows) * dimensions)
    body += b"".join(struct.pack("<d", value) for row in rows for value in row)
    return checksum(body)


class ScoreFileTopKTests(unittest.TestCase):
    def collect(self, batches):
        self.assertIs(iter(batches), batches)
        self.assertEqual(operator.length_hint(batches), 0)
        output = []
        offset = batches.start_row
        for first, rows in batches:
            self.assertEqual(first, offset)
            self.assertTrue(0 < len(rows) <= batches.query_block_rows)
            self.assertIsInstance(rows, list)
            for matches in rows:
                self.assertIsInstance(matches, list)
                self.assertLessEqual(len(matches), batches.k)
                self.assertEqual(matches, sorted(matches, key=lambda value: (-value[1], value[0])))
                self.assertTrue(all(isinstance(index, int) and math.isfinite(score)
                                    for index, score in matches))
            output.extend(rows)
            offset += len(rows)
        self.assertEqual(offset, batches.stop_row)
        self.assertTrue(batches.closed and batches.validated)
        batches.finish()
        with self.assertRaises(StopIteration):
            next(batches)
        return output

    def test_every_metric_matches_full_index_across_blocks_thresholds_and_ties(self):
        with tempfile.TemporaryDirectory() as directory:
            qpath, cpath = Path(directory) / "queries.fvs", Path(directory) / "candidates.fvs"
            for measure in MEASURES:
                queries = fvs.SimilarityIndex(fixture(5, salt=4), measure)
                candidates = fvs.SimilarityIndex(fixture(8), measure)
                queries.save(qpath)
                candidates.save(cpath)
                for k, minimum in ((0, None), (3, None), (100, 0.0), (2, 2.0)):
                    expected = candidates.top_k_index(queries, k, seed=71, min_score=minimum)
                    for qb, cb in ((1, 3), (3, 2), (20, 20)):
                        with self.subTest(measure=measure, k=k, minimum=minimum, blocks=(qb, cb)):
                            with fvs.ScoreFileTopK(qpath, cpath, k, seed=71, min_score=minimum,
                                                   query_block_rows=qb, candidate_block_rows=cb) as batches:
                                self.assertEqual((batches.query_rows, batches.candidate_rows,
                                                  batches.dimensions, batches.similarity_measure),
                                                 (5, 8, 37, measure))
                                self.assertEqual((batches.k, batches.min_score, batches.seed),
                                                 (k, minimum, 71))
                                self.assertEqual(self.collect(batches), expected)

    def test_sampled_scores_ranges_seed_replay_and_concurrent_readers(self):
        with tempfile.TemporaryDirectory() as directory:
            qpath, cpath = Path(directory) / "q", Path(directory) / "c"
            for measure in ("approximate_distance_correlation", "jensen_shannon_dependency_measure"):
                queries = fvs.SimilarityIndex(fixture(6, 1003, 4), measure)
                candidates = fvs.SimilarityIndex(fixture(7, 1003), measure)
                queries.save(qpath)
                candidates.save(cpath)
                with fvs.ScoreFileTopK(qpath, cpath, 4, query_block_rows=2,
                                       candidate_block_rows=3) as original:
                    seed = original.seed
                    expected = self.collect(original)
                self.assertEqual(expected, candidates.top_k_index(queries, 4, seed=seed))

                def evaluate(bounds):
                    start, stop, qb, cb = bounds
                    with fvs.ScoreFileTopK(qpath, cpath, 4, seed=seed, start_row=start,
                                           stop_row=stop, query_block_rows=qb,
                                           candidate_block_rows=cb) as batches:
                        return self.collect(batches)

                bounds = ((0, 2, 1, 2), (2, 5, 2, 4), (5, 6, 4, 3))
                with ThreadPoolExecutor(max_workers=3) as executor:
                    parts = list(executor.map(evaluate, bounds))
                self.assertEqual([row for part in parts for row in part], expected)
                for start, stop in ((1, 5), (3, 3), (6, 6)):
                    self.assertEqual(evaluate((start, stop, 3, 2)), expected[start:stop])
                for seed in (0, 2**64 - 1):
                    with fvs.ScoreFileTopK(qpath, cpath, 4, seed=seed,
                                           query_block_rows=2, candidate_block_rows=2) as batches:
                        self.assertEqual(self.collect(batches), candidates.top_k_index(queries, 4, seed=seed))

    def test_same_path_preserves_directed_scoring_and_self_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shared.fvs"
            for measure in ("cosine_similarity", "jensen_shannon_dependency_measure"):
                index = fvs.SimilarityIndex(fixture(5), measure)
                index.save(path)
                with fvs.ScoreFileTopK(path, path, 5, seed=11, query_block_rows=2,
                                       candidate_block_rows=3) as batches:
                    actual = self.collect(batches)
                self.assertEqual(actual, index.top_k_index(index, 5, seed=11))
                self.assertTrue(any(candidate == 0 for candidate, _ in actual[0]))

    def test_empty_axes_zero_width_and_legacy_hoeffding(self):
        with tempfile.TemporaryDirectory() as directory:
            qpath, cpath = Path(directory) / "q", Path(directory) / "c"
            for measure in MEASURES:
                for q, c, dimensions in ((0, 0, 9), (0, 4, 9), (5, 0, 9), (4, 3, 0)):
                    queries = fvs.SimilarityIndex(fixture(q, dimensions), measure, dimensions=dimensions)
                    candidates = fvs.SimilarityIndex(fixture(c, dimensions), measure, dimensions=dimensions)
                    queries.save(qpath)
                    candidates.save(cpath)
                    with fvs.ScoreFileTopK(qpath, cpath, 3, seed=5, query_block_rows=2,
                                           candidate_block_rows=2) as batches:
                        self.assertEqual(self.collect(batches), candidates.top_k_index(queries, 3, seed=5))
            qrows, crows = fixture(4, 9, 3), fixture(6, 9)
            queries = fvs.SimilarityIndex(qrows, "hoeffding_d")
            candidates = fvs.SimilarityIndex(crows, "hoeffding_d")
            for old_query, old_candidate in ((True, False), (False, True), (True, True)):
                qpath.write_bytes(legacy(qrows) if old_query else queries.to_bytes())
                cpath.write_bytes(legacy(crows) if old_candidate else candidates.to_bytes())
                with fvs.ScoreFileTopK(qpath, cpath, 4, seed=5, query_block_rows=2,
                                       candidate_block_rows=2) as batches:
                    self.assertEqual(self.collect(batches), candidates.top_k_index(queries, 4, seed=5))

    def test_corruption_including_omitted_query_tails_withholds_final_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            qpath, cpath = Path(directory) / "q", Path(directory) / "c"
            qbytes = fvs.SimilarityIndex(fixture(5, 9, 3), "hoeffding_d").to_bytes()
            cbytes = fvs.SimilarityIndex(fixture(6, 9), "hoeffding_d").to_bytes()
            for query_bad in (False, True):
                saved = qbytes if query_bad else cbytes
                bad_checksum = bytearray(saved)
                bad_checksum[-1] ^= 1
                for bad in (bad_checksum, saved[:-3], saved + b"extra"):
                    for options in ({}, {"k": 0}, {"start_row": 1, "stop_row": 2},
                                    {"start_row": 2, "stop_row": 2}):
                        qpath.write_bytes(bad if query_bad else qbytes)
                        cpath.write_bytes(cbytes if query_bad else bad)
                        k = options.get("k", 3)
                        keywords = {name: value for name, value in options.items() if name != "k"}
                        batches = fvs.ScoreFileTopK(qpath, cpath, k, query_block_rows=2,
                                                    candidate_block_rows=2, **keywords)
                        emitted = []
                        with self.assertRaises(ValueError):
                            for first, rows in batches:
                                emitted.extend(rows)
                        expected_rows = keywords.get("stop_row", 5) - keywords.get("start_row", 0)
                        self.assertLess(len(emitted), max(1, expected_rows))
                        self.assertTrue(batches.closed)
                        self.assertFalse(batches.validated)
                        with self.assertRaises(StopIteration):
                            next(batches)
                        with self.assertRaises(ValueError):
                            batches.finish()
            for empty_query in (False, True):
                qpath.write_bytes(fvs.SimilarityIndex([] if empty_query else fixture(2), dimensions=37).to_bytes())
                cpath.write_bytes(fvs.SimilarityIndex(fixture(2) if empty_query else [], dimensions=37).to_bytes())
                bad_path = cpath if empty_query else qpath
                corrupt = bytearray(bad_path.read_bytes())
                corrupt[-1] ^= 1
                bad_path.write_bytes(corrupt)
                with self.assertRaises(ValueError):
                    list(fvs.ScoreFileTopK(qpath, cpath, 3))

    def test_lifecycle_and_pinned_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            qpath, cpath = Path(directory) / "q", Path(directory) / "c"
            queries, candidates = fvs.SimilarityIndex(fixture(5, salt=3)), fvs.SimilarityIndex(fixture(6))
            queries.save(qpath)
            candidates.save(cpath)
            batches = fvs.ScoreFileTopK(qpath, cpath, 3, seed=7, query_block_rows=2, candidate_block_rows=2)
            expected = candidates.top_k_index(queries, 3, seed=7)
            fvs.SimilarityIndex([[1.0, 2.0]]).save(qpath)
            fvs.SimilarityIndex([[2.0, 1.0]]).save(cpath)
            self.assertEqual(self.collect(batches), expected)
            queries.save(qpath)
            candidates.save(cpath)
            with fvs.ScoreFileTopK(qpath, cpath, 3, seed=7, query_block_rows=2) as early:
                first, retained = next(early)
                self.assertEqual(first, 0)
            self.assertTrue(early.closed and early.validated)
            self.assertEqual(retained, expected[:2])
            early.finish()
            with self.assertRaises(ValueError):
                with early:
                    pass
            closed = fvs.ScoreFileTopK(qpath, cpath, 3)
            closed.close()
            closed.close()
            self.assertFalse(closed.validated)
            self.assertEqual(list(closed), [])
            with self.assertRaises(ValueError):
                closed.finish()
            exceptional = fvs.ScoreFileTopK(qpath, cpath, 3)
            with self.assertRaisesRegex(RuntimeError, "consumer failed"):
                with exceptional:
                    raise RuntimeError("consumer failed")
            self.assertTrue(exceptional.closed)
            self.assertFalse(exceptional.validated)

    def test_strict_arguments_paths_and_schema_validation(self):
        missing = "/fvs-missing-query-for-validation.fvs"
        for name, values in (("k", (-1, True, 1.5, "2")),
                             ("query_block_rows", (0, -1, True, 2.5, "2")),
                             ("candidate_block_rows", (0, -1, True, 2.5, "2")),
                             ("seed", (-1, True, 2**64, 2.5)),
                             ("min_score", (math.nan, math.inf, True, "0")),
                             ("start_row", (-1, True, 1.5)),
                             ("stop_row", (-1, True, 1.5))):
            for value in values:
                keywords = {name: value} if name != "k" else {}
                with self.subTest(name=name, value=value), self.assertRaises((ValueError, OverflowError)):
                    fvs.ScoreFileTopK(missing, missing, value if name == "k" else 3, **keywords)
        with tempfile.TemporaryDirectory() as directory:
            qpath, cpath = Path(directory) / "q", Path(directory) / "c"
            fvs.SimilarityIndex(fixture(3)).save(qpath)
            for index in (fvs.SimilarityIndex([], dimensions=4),
                          fvs.SimilarityIndex([], "kendall_tau", dimensions=37)):
                index.save(cpath)
                with self.assertRaises(ValueError):
                    fvs.ScoreFileTopK(qpath, cpath, 0)
            fvs.SimilarityIndex(fixture(4)).save(cpath)
            for start, stop in ((2, 1), (0, 4), (4, None)):
                with self.assertRaises(ValueError):
                    fvs.ScoreFileTopK(qpath, cpath, 0, start_row=start, stop_row=stop)
            with fvs.ScoreFileTopK(qpath, cpath, 2, query_block_rows=None,
                                   candidate_block_rows=None) as defaults:
                self.assertEqual((defaults.query_block_rows, defaults.candidate_block_rows), (128, 128))
            with self.assertRaises(FileNotFoundError):
                fvs.ScoreFileTopK(missing, cpath, 3)
            if np is not None:
                with fvs.ScoreFileTopK(qpath, cpath, np.int64(2), seed=np.uint64(7),
                                       query_block_rows=np.int64(2), candidate_block_rows=np.int64(3),
                                       min_score=np.float64(-1)) as batches:
                    self.assertEqual(len(self.collect(batches)), 3)


if __name__ == "__main__":
    unittest.main()
