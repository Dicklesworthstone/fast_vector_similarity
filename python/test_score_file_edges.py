"""Complete, bounded threshold joins between two saved prepared corpora."""

from concurrent.futures import ThreadPoolExecutor
import inspect
import math
import operator
import os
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


def fixture(rows=7, dimensions=37, shift=0):
    result = [[float((j * j + (i + 3 + shift) * j + 7 * i + shift) % 31 - 15)
               for j in range(dimensions)] for i in range(rows)]
    if rows > 2:
        result[1] = [3.0] * dimensions
        result[2] = [0.0] * dimensions
    return result


def expected_edges(matrix, threshold):
    return {(query, candidate): struct.pack("<d", score)
            for query, row in enumerate(matrix) for candidate, score in enumerate(row)
            if score is not None and math.isfinite(score) and score >= threshold}


def checksum(body):
    value = 0xcbf29ce484222325
    for byte in body:
        value = ((value ^ byte) * 0x100000001b3) & ((1 << 64) - 1)
    return bytes(body) + struct.pack("<Q", value)


def legacy_hoeffding(rows):
    dimensions = len(rows[0]) if rows else 0
    body = struct.pack("<8sI4BQQQ", b"FVSIDX\0\0", 1, 5, 0, 0, 0,
                       len(rows), dimensions, len(rows) * dimensions * 8)
    body += b"".join(struct.pack("<d", value) for row in rows for value in row)
    return checksum(body)


class BytesPath:
    def __init__(self, path):
        self.path = path

    def __fspath__(self):
        return os.fsencode(self.path)


class ScoreFileEdgesTests(unittest.TestCase):
    def collect(self, edges):
        self.assertIs(iter(edges), edges)
        self.assertEqual(operator.length_hint(edges), 0)
        result = {}
        for chunk in edges:
            self.assertIsInstance(chunk, list)
            self.assertTrue(0 < len(chunk) <= edges.chunk_size)
            for edge in chunk:
                self.assertIsInstance(edge, tuple)
                self.assertEqual(len(edge), 3)
                query, candidate, score = edge
                self.assertTrue(0 <= query < edges.query_rows)
                self.assertTrue(0 <= candidate < edges.candidate_rows)
                self.assertTrue(math.isfinite(score) and score >= edges.min_score)
                self.assertNotIn((query, candidate), result)
                result[(query, candidate)] = struct.pack("<d", score)
        self.assertTrue(edges.closed and edges.validated)
        with self.assertRaises(StopIteration):
            next(edges)
        edges.finish()
        return result

    def assert_failed(self, edges):
        self.assertTrue(edges.closed)
        self.assertFalse(edges.validated)
        with self.assertRaises(StopIteration):
            next(edges)
        with self.assertRaises(ValueError):
            edges.finish()

    def test_every_metric_matches_directed_dense_oracle_bit_for_bit(self):
        with tempfile.TemporaryDirectory() as directory:
            qpath, cpath = Path(directory) / "queries.fvs", Path(directory) / "candidates.fvs"
            for measure in MEASURES:
                queries = fvs.SimilarityIndex(fixture(4, shift=5), measure)
                candidates = fvs.SimilarityIndex(fixture(), measure)
                queries.save(qpath)
                candidates.save(cpath)
                originals = (qpath.read_bytes(), cpath.read_bytes())
                matrix = candidates.scores_index(queries, seed=71)
                boundary = next(value for row in matrix for value in row if math.isfinite(value))
                for minimum in (-2.0, 0.0, boundary, 2.0):
                    expected = expected_edges(matrix, minimum)
                    for qb, cb, chunk in ((1, 1, 1), (2, 3, 3), (3, 2, 2), (20, 20, 100)):
                        with self.subTest(metric=measure, threshold=minimum, sizes=(qb, cb, chunk)):
                            with fvs.ScoreFileEdges(qpath, cpath, minimum, seed=71,
                                                    query_block_rows=qb, candidate_block_rows=cb,
                                                    chunk_size=chunk) as edges:
                                self.assertFalse(edges.closed or edges.validated)
                                self.assertEqual((edges.query_rows, edges.candidate_rows,
                                                  edges.dimensions, edges.similarity_measure,
                                                  edges.seed, edges.min_score), (4, 7, 37, measure, 71, minimum))
                                total = ((4 + qb - 1) // qb) * ((7 + cb - 1) // cb)
                                self.assertEqual((edges.total_tiles, edges.start_tile, edges.stop_tile),
                                                 (total, 0, total))
                                self.assertEqual(self.collect(edges), expected)
                self.assertEqual((qpath.read_bytes(), cpath.read_bytes()), originals)

    def test_same_path_preserves_self_cells_and_both_directions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shared.fvs"
            for measure in MEASURES:
                index = fvs.SimilarityIndex(fixture(5), measure)
                index.save(path)
                expected = expected_edges(index.scores_index(index, seed=19), -2.0)
                with fvs.ScoreFileEdges(path, path, -2.0, seed=19, query_block_rows=2,
                                       candidate_block_rows=3, chunk_size=2) as edges:
                    self.assertEqual(self.collect(edges), expected)
                self.assertIn((0, 0), expected)
                self.assertIn((0, 4), expected)
                self.assertIn((4, 0), expected)

    def test_dense_final_tile_drains_completely_without_top_k_truncation(self):
        with tempfile.TemporaryDirectory() as directory:
            qpath, cpath = Path(directory) / "q", Path(directory) / "c"
            fvs.SimilarityIndex([[1.0, 0.0]] * 5).save(qpath)
            fvs.SimilarityIndex([[1.0, 0.0]] * 7).save(cpath)
            for qb, cb in ((1, 1), (2, 3), (5, 7), (20, 20)):
                with fvs.ScoreFileEdges(qpath, cpath, 1.0, query_block_rows=qb,
                                       candidate_block_rows=cb, chunk_size=1) as edges:
                    actual = self.collect(edges)
                    self.assertEqual(set(actual), {(q, c) for q in range(5) for c in range(7)})
                    self.assertTrue(all(score == struct.pack("<d", 1.0) for score in actual.values()))

    def test_sampled_global_ids_seed_replay_and_independent_tile_partitions(self):
        with tempfile.TemporaryDirectory() as directory:
            qpath, cpath = Path(directory) / "q", Path(directory) / "c"
            for measure in ("approximate_distance_correlation", "jensen_shannon_dependency_measure"):
                queries = fvs.SimilarityIndex(fixture(4, 1003, 5), measure)
                candidates = fvs.SimilarityIndex(fixture(6, 1003), measure)
                queries.save(qpath)
                candidates.save(cpath)
                with fvs.ScoreFileEdges(qpath, cpath, -2.0, query_block_rows=2,
                                       candidate_block_rows=2, chunk_size=2) as original:
                    seed, total = original.seed, original.total_tiles
                    expected = self.collect(original)
                self.assertEqual(expected, expected_edges(candidates.scores_index(queries, seed=seed), -2.0))

                def partition(bounds):
                    start, stop = bounds
                    with fvs.ScoreFileEdges(qpath, cpath, -2.0, seed=seed, query_block_rows=2,
                                           candidate_block_rows=2, chunk_size=1,
                                           start_tile=start, stop_tile=stop) as selected:
                        self.assertEqual((selected.start_tile, selected.stop_tile), (start, stop))
                        return self.collect(selected)

                with ThreadPoolExecutor(max_workers=3) as executor:
                    parts = list(executor.map(partition, ((0, 1), (1, total - 1), (total - 1, total))))
                joined = {}
                for part in parts:
                    self.assertFalse(joined.keys() & part.keys())
                    joined.update(part)
                self.assertEqual(joined, expected)
                self.assertEqual(partition((total, total)), {})
                with fvs.ScoreFileEdges(qpath, cpath, -2.0, seed=seed, query_block_rows=3,
                                       candidate_block_rows=4, chunk_size=7) as replay:
                    self.assertEqual(self.collect(replay), expected)
                for explicit_seed in (0, 2**64 - 1):
                    with fvs.ScoreFileEdges(qpath, cpath, 0.1, seed=explicit_seed, query_block_rows=3,
                                           candidate_block_rows=2, chunk_size=3) as edges:
                        self.assertEqual(self.collect(edges),
                                         expected_edges(candidates.scores_index(queries, seed=explicit_seed), 0.1))

    def test_final_matching_chunk_waits_for_both_inputs_and_empty_trailing_tiles(self):
        with tempfile.TemporaryDirectory() as directory:
            qpath, cpath = Path(directory) / "q", Path(directory) / "c"
            qbytes = fvs.SimilarityIndex([[1.0, 0.0], [0.0, 1.0]]).to_bytes()
            cbytes = fvs.SimilarityIndex([[1.0, 0.0], [-1.0, 0.0]]).to_bytes()
            qpath.write_bytes(qbytes)
            cpath.write_bytes(cbytes)
            with fvs.ScoreFileEdges(qpath, cpath, 1.0, query_block_rows=1,
                                   candidate_block_rows=1, chunk_size=1) as valid:
                self.assertEqual(next(valid), [(0, 0, 1.0)])
                self.assertTrue(valid.validated and valid.closed)
            for corrupt_query in (False, True):
                saved = qbytes if corrupt_query else cbytes
                corrupt = bytearray(saved)
                corrupt[-1] ^= 1
                for bad in (corrupt, saved[:-3], saved + b"trailing bytes"):
                    for minimum, bounds in ((1.0, {}), (2.0, {}),
                                            (1.0, {"start_tile": 0, "stop_tile": 1}),
                                            (1.0, {"start_tile": 1, "stop_tile": 1}),
                                            (1.0, {"start_tile": 3, "stop_tile": 4})):
                        with self.subTest(query=corrupt_query, threshold=minimum, bounds=bounds):
                            qpath.write_bytes(bad if corrupt_query else qbytes)
                            cpath.write_bytes(cbytes if corrupt_query else bad)
                            edges = fvs.ScoreFileEdges(qpath, cpath, minimum, query_block_rows=1,
                                                      candidate_block_rows=1, chunk_size=1, **bounds)
                            with self.assertRaises(ValueError):
                                next(edges)
                            self.assert_failed(edges)

    def test_late_errors_fuse_after_provisional_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            qpath, cpath = Path(directory) / "q", Path(directory) / "c"
            saved = fvs.SimilarityIndex([[1.0, 0.0]] * 5).to_bytes()
            corrupt = bytearray(saved)
            corrupt[-1] ^= 1
            for corrupt_query in (False, True):
                qpath.write_bytes(corrupt if corrupt_query else saved)
                cpath.write_bytes(saved if corrupt_query else corrupt)
                edges = fvs.ScoreFileEdges(qpath, cpath, 1.0, query_block_rows=1,
                                          candidate_block_rows=1, chunk_size=2)
                retained = next(edges)
                self.assertEqual(retained, [(0, 0, 1.0), (0, 1, 1.0)])
                self.assertFalse(edges.validated)
                with self.assertRaises(ValueError):
                    list(edges)
                self.assertEqual(retained, [(0, 0, 1.0), (0, 1, 1.0)])
                self.assert_failed(edges)

    def test_empty_axes_zero_width_and_legacy_indexes_keep_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            qpath, cpath = Path(directory) / "q", Path(directory) / "c"
            for measure in MEASURES:
                for q, c, width in ((0, 0, 9), (0, 4, 9), (3, 0, 9), (3, 4, 0)):
                    queries = fvs.SimilarityIndex(fixture(q, width), measure, dimensions=width)
                    candidates = fvs.SimilarityIndex(fixture(c, width), measure, dimensions=width)
                    queries.save(qpath)
                    candidates.save(cpath)
                    with fvs.ScoreFileEdges(qpath, cpath, -2.0, seed=7, query_block_rows=2,
                                           candidate_block_rows=3, chunk_size=2) as edges:
                        self.assertEqual((edges.query_rows, edges.candidate_rows, edges.dimensions), (q, c, width))
                        self.assertEqual(self.collect(edges),
                                         expected_edges(candidates.scores_index(queries, seed=7), -2.0))
            for empty_query in (False, True):
                fvs.SimilarityIndex([] if empty_query else fixture(3), dimensions=37).save(qpath)
                fvs.SimilarityIndex(fixture(4) if empty_query else [], dimensions=37).save(cpath)
                corrupt_path = cpath if empty_query else qpath
                corrupt = bytearray(corrupt_path.read_bytes())
                corrupt[-1] ^= 1
                corrupt_path.write_bytes(corrupt)
                edges = fvs.ScoreFileEdges(qpath, cpath, -2.0)
                with self.assertRaises(ValueError):
                    next(edges)
                self.assert_failed(edges)
            qrows, crows = fixture(4, 9, 3), fixture(6, 9)
            queries, candidates = fvs.SimilarityIndex(qrows, "hoeffding_d"), fvs.SimilarityIndex(crows, "hoeffding_d")
            expected = expected_edges(candidates.scores_index(queries, seed=7), -2.0)
            for old_query, old_candidate in ((True, False), (False, True), (True, True)):
                qpath.write_bytes(legacy_hoeffding(qrows) if old_query else queries.to_bytes())
                cpath.write_bytes(legacy_hoeffding(crows) if old_candidate else candidates.to_bytes())
                with fvs.ScoreFileEdges(qpath, cpath, -2.0, seed=7, query_block_rows=2,
                                       candidate_block_rows=3, chunk_size=2) as edges:
                    self.assertEqual(self.collect(edges), expected)

    def test_pinned_paths_retained_chunks_finish_close_and_contexts(self):
        with tempfile.TemporaryDirectory() as directory:
            qpath, cpath = Path(directory) / "q", Path(directory) / "c"
            queries, candidates = fvs.SimilarityIndex(fixture(5, shift=3)), fvs.SimilarityIndex(fixture(6))
            queries.save(qpath)
            candidates.save(cpath)
            expected = expected_edges(candidates.scores_index(queries, seed=17), -2.0)
            pinned = fvs.ScoreFileEdges(qpath, cpath, -2.0, seed=17, query_block_rows=2,
                                       candidate_block_rows=2, chunk_size=2)
            fvs.SimilarityIndex([[1.0, 0.0]]).save(qpath)
            fvs.SimilarityIndex([[0.0, 1.0]]).save(cpath)
            self.assertEqual(self.collect(pinned), expected)
            queries.save(qpath)
            candidates.save(cpath)
            with fvs.ScoreFileEdges(qpath, cpath, -2.0, seed=17, query_block_rows=2,
                                   candidate_block_rows=2, chunk_size=2) as early:
                retained = next(early)
                saved_chunk = list(retained)
                self.assertFalse(early.validated)
            self.assertTrue(early.closed and early.validated)
            self.assertEqual(retained, saved_chunk)
            self.assertTrue(all(expected[(q, c)] == struct.pack("<d", score) for q, c, score in retained))
            early.finish()
            with self.assertRaises(ValueError):
                early.__enter__()
            unopened = fvs.ScoreFileEdges(qpath, cpath, -2.0)
            unopened.finish()
            unopened.finish()
            self.assertTrue(unopened.closed and unopened.validated)
            closed = fvs.ScoreFileEdges(qpath, cpath, -2.0)
            closed.close()
            closed.close()
            self.assertTrue(closed.closed)
            self.assertFalse(closed.validated)
            self.assertEqual(list(closed), [])
            with self.assertRaises(ValueError):
                closed.finish()
            with self.assertRaises(ValueError):
                closed.__enter__()
            exceptional = fvs.ScoreFileEdges(qpath, cpath, -2.0)
            with self.assertRaisesRegex(RuntimeError, "consumer stopped"):
                with exceptional:
                    raise RuntimeError("consumer stopped")
            self.assertTrue(exceptional.closed)
            self.assertFalse(exceptional.validated)
            corrupt = bytearray(cpath.read_bytes())
            corrupt[-1] ^= 1
            cpath.write_bytes(corrupt)
            with self.assertRaises(ValueError):
                with fvs.ScoreFileEdges(qpath, cpath, -2.0):
                    pass

    def test_strict_arguments_defaults_path_aliases_and_schema_errors(self):
        signature = inspect.signature(fvs.ScoreFileEdges).parameters
        self.assertEqual(signature["min_score"].default, inspect.Parameter.empty)
        for name in ("seed", "query_block_rows", "candidate_block_rows", "chunk_size", "start_tile", "stop_tile"):
            self.assertIsNone(signature[name].default)
            self.assertEqual(signature[name].kind, inspect.Parameter.KEYWORD_ONLY)
        missing = "/fvs-missing-score-edge-input.fvs"
        for minimum in (None, math.nan, math.inf, -math.inf, True, False, "0.5", 1j):
            with self.subTest(threshold=minimum), self.assertRaises(ValueError):
                fvs.ScoreFileEdges(missing, missing, minimum)
        for name, values in (("query_block_rows", (0, -1, True, 2.5, "2", 2**64 - 1)),
                             ("candidate_block_rows", (0, -1, True, 2.5, "2", 2**64 - 1)),
                             ("chunk_size", (0, -1, True, 2.5, "2", 2**100)),
                             ("seed", (-1, True, 1.5, "1", 2**64)),
                             ("start_tile", (-1, True, 1.5, "1", 1j, 2**128)),
                             ("stop_tile", (-1, True, 1.5, "1", 1j, 2**128))):
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    fvs.ScoreFileEdges(missing, missing, 0.0, **{name: value})
        with self.assertRaises(ValueError):
            fvs.ScoreFileEdges(missing, missing, 0.0, query_block_rows=2**32, candidate_block_rows=2**32)
        with self.assertRaises(ValueError):
            fvs.ScoreFileEdges(missing, missing, 0.0, start_tile=2, stop_tile=1)
        with self.assertRaises(FileNotFoundError):
            fvs.ScoreFileEdges(missing, missing, 0.0)
        with tempfile.TemporaryDirectory() as directory:
            qpath, cpath = Path(directory) / "q", Path(directory) / "c"
            queries = fvs.CosineIndex([[1.0, 0.0]] * 3)
            candidates = fvs.SimilarityIndex([[1.0, 0.0]] * 4)
            queries.save(qpath)
            candidates.save(cpath)
            with fvs.ScoreFileEdges(BytesPath(qpath), os.fsencode(cpath), 1.0, seed=None,
                                   query_block_rows=None, candidate_block_rows=None,
                                   chunk_size=None, start_tile=None, stop_tile=None) as defaults:
                self.assertEqual((defaults.query_block_rows, defaults.candidate_block_rows,
                                  defaults.chunk_size, defaults.start_tile, defaults.stop_tile),
                                 (128, 128, 4096, 0, 1))
                self.assertEqual(len(self.collect(defaults)), 12)
            maximum_chunk = 2**(struct.calcsize("P") * 8) - 1
            with fvs.ScoreFileEdges(qpath, cpath, 1.0, chunk_size=maximum_chunk) as huge_chunk:
                self.assertEqual(len(self.collect(huge_chunk)), 12)
            for start, stop in ((0, 2), (2, None), (2, 2), (2**100, 2**100 + 1)):
                with self.assertRaises(ValueError):
                    fvs.ScoreFileEdges(qpath, cpath, 1.0, start_tile=start, stop_tile=stop)
            for queries, candidates in ((fvs.SimilarityIndex([], dimensions=2),
                                         fvs.SimilarityIndex([], dimensions=3)),
                                        (fvs.SimilarityIndex([], dimensions=2),
                                         fvs.SimilarityIndex([], "pearson_correlation", dimensions=2))):
                queries.save(qpath)
                candidates.save(cpath)
                with self.assertRaises(ValueError):
                    fvs.ScoreFileEdges(qpath, cpath, 2.0, start_tile=0, stop_tile=0)

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_saved_strided_inputs_and_numpy_arguments(self):
        qrows = np.asarray(fixture(10, 74, 5), dtype=np.float32)[::2, ::-2]
        crows = np.asarray(fixture(12, 74), dtype=np.float64)[::-3, ::2]
        self.assertFalse(qrows.flags.c_contiguous)
        self.assertFalse(crows.flags.c_contiguous)
        with tempfile.TemporaryDirectory() as directory:
            qpath, cpath = Path(directory) / "q", Path(directory) / "c"
            for measure in MEASURES:
                queries, candidates = fvs.SimilarityIndex(qrows, measure), fvs.SimilarityIndex(crows, measure)
                queries.save(qpath)
                candidates.save(cpath)
                with fvs.ScoreFileEdges(qpath, cpath, np.float64(-2.0), seed=np.uint64(23),
                                       query_block_rows=np.int64(2), candidate_block_rows=np.int64(3),
                                       chunk_size=np.uint64(2), start_tile=np.int64(0)) as edges:
                    self.assertEqual(self.collect(edges),
                                     expected_edges(candidates.scores_index(queries, seed=23), -2.0))
            for name in ("query_block_rows", "candidate_block_rows", "chunk_size", "start_tile", "stop_tile", "seed"):
                for value in (np.bool_(True), np.float64(1), np.complex128(1)):
                    with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                        fvs.ScoreFileEdges(qpath, cpath, -2.0, **{name: value})
            for minimum in (np.bool_(True), np.complex128(1)):
                with self.assertRaises(ValueError):
                    fvs.ScoreFileEdges(qpath, cpath, minimum)

    def test_large_tile_ordinals_remain_exact_without_total_join_allocation(self):
        queries, candidates = 2**40 + 1, 2**41 + 2
        query_blocks, candidate_blocks = (queries + 1) // 2, (candidates + 2) // 3
        total = query_blocks * candidate_blocks
        with tempfile.TemporaryDirectory() as directory:
            qpath, cpath = Path(directory) / "q", Path(directory) / "c"
            body = fvs.SimilarityIndex([[]], "kendall_tau").to_bytes()[:-8]
            for path, rows in ((qpath, queries), (cpath, candidates)):
                modified = bytearray(body)
                modified[16:24] = struct.pack("<Q", rows)
                path.write_bytes(checksum(modified))
            with fvs.ScoreFileEdges(qpath, cpath, -2.0, query_block_rows=2,
                                   candidate_block_rows=3, chunk_size=1,
                                   start_tile=total - 1, stop_tile=total) as edges:
                self.assertGreater(edges.total_tiles, 2**64)
                self.assertEqual((edges.total_tiles, edges.start_tile, edges.stop_tile),
                                 (total, total - 1, total))
                self.assertEqual(self.collect(edges), {})


if __name__ == "__main__":
    unittest.main()
