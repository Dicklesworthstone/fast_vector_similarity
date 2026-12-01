"""Rectangular saved-corpus jobs resume and partition without rescoring prefixes."""

from concurrent.futures import ThreadPoolExecutor
import inspect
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


def fixture(rows, dimensions=31, shift=0):
    return [[float((c * c + (r + 3 + shift) * c + 11 * r + shift) % 29 - 14)
             for c in range(dimensions)] for r in range(rows)]


def checksum(body):
    value = 0xcbf29ce484222325
    for byte in body:
        value = ((value ^ byte) * 0x100000001b3) & ((1 << 64) - 1)
    return bytes(body) + struct.pack("<Q", value)


class ScoreFileRangeTests(unittest.TestCase):
    def assert_tiles(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for (i, j, values), (ei, ej, reference) in zip(actual, expected):
            self.assertEqual((i, j, len(values)), (ei, ej, len(reference)))
            for row, original in zip(values, reference):
                self.assertEqual(len(row), len(original))
                for value, wanted in zip(row, original):
                    if math.isnan(wanted):
                        self.assertTrue(math.isnan(value))
                    else:
                        self.assertEqual(struct.pack("<d", value), struct.pack("<d", wanted))

    def test_ranges_crossing_block_rows_equal_complete_rectangular_scores(self):
        queries, candidates = fixture(5, shift=3), fixture(7)
        queries[1] = [0.0] * 31
        with tempfile.TemporaryDirectory() as directory:
            query, candidate = Path(directory) / "queries.fvs", Path(directory) / "candidates.fvs"
            for measure in MEASURES:
                source = fvs.SimilarityIndex(queries, measure)
                target = fvs.SimilarityIndex(candidates, measure)
                source.save(query)
                target.save(candidate)
                expected = target.scores_index(source, seed=17)
                for qb, cb in ((2, 3), (3, 2), (20, 20)):
                    with fvs.ScoreFileTiles(query, candidate, seed=17,
                                           query_block_rows=qb, candidate_block_rows=cb) as full:
                        reference = list(full)
                        total = full.total_tiles
                        self.assertEqual(total, ((5 + qb - 1) // qb) * ((7 + cb - 1) // cb))
                        for i, j, values in reference:
                            wanted = [row[j:j + len(values[0])]
                                      for row in expected[i:i + len(values)]]
                            self.assert_tiles([(i, j, values)], [(i, j, wanted)])
                    boundaries = sorted({0, 1, total // 2, total - 1, total})
                    ranges = list(zip(boundaries, boundaries[1:])) + [(total // 2, total // 2)]
                    for start, stop in ranges:
                        with fvs.ScoreFileTiles(query, candidate, seed=17,
                                               query_block_rows=qb, candidate_block_rows=cb,
                                               start_tile=start, stop_tile=stop) as selected:
                            self.assertEqual((selected.start_tile, selected.stop_tile, selected.tile_offset),
                                             (start, stop, start))
                            self.assertEqual(selected.total_tiles, total)
                            self.assertEqual(operator.length_hint(selected), 0)
                            values = []
                            for tile in selected:
                                values.append(tile)
                                self.assertEqual(selected.tile_offset, start + len(values))
                            self.assertEqual(selected.tile_offset, stop)
                            self.assertTrue(selected.validated and selected.closed)
                        self.assert_tiles(values, reference[start:stop])

    def test_independent_partitions_preserve_global_random_streams_and_resume_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            query, candidate = Path(directory) / "queries.fvs", Path(directory) / "candidates.fvs"
            for measure in ("approximate_distance_correlation", "jensen_shannon_dependency_measure"):
                fvs.SimilarityIndex(fixture(4, 1031, 5), measure).save(query)
                fvs.SimilarityIndex(fixture(5, 1031), measure).save(candidate)
                for seed in (0, 2**64 - 1):
                    with fvs.ScoreFileTiles(query, candidate, seed=seed,
                                           query_block_rows=2, candidate_block_rows=2) as full:
                        expected = list(full)

                    def scan(bounds):
                        start, stop = bounds
                        with fvs.ScoreFileTiles(query, candidate, seed=seed,
                                               query_block_rows=2, candidate_block_rows=2,
                                               start_tile=start, stop_tile=stop) as selected:
                            return list(selected)

                    with ThreadPoolExecutor(max_workers=3) as executor:
                        parts = list(executor.map(scan, ((0, 1), (1, 4), (4, 6))))
                    self.assert_tiles([tile for part in parts for tile in part], expected)
                interrupted = fvs.ScoreFileTiles(query, candidate,
                                                 query_block_rows=2, candidate_block_rows=2)
                prefix = [next(interrupted), next(interrupted)]
                seed, resume = interrupted.seed, interrupted.tile_offset
                self.assertEqual(resume, 2)
                interrupted.close()
                self.assertFalse(interrupted.validated)
                with fvs.ScoreFileTiles(query, candidate, seed=seed, start_tile=resume,
                                       query_block_rows=2, candidate_block_rows=2) as rest:
                    self.assertEqual(rest.stop_tile, rest.total_tiles)
                    suffix = list(rest)
                with fvs.ScoreFileTiles(query, candidate, seed=seed,
                                       query_block_rows=2, candidate_block_rows=2) as full:
                    self.assert_tiles(prefix + suffix, list(full))
                early = fvs.ScoreFileTiles(query, candidate, seed=seed, start_tile=1, stop_tile=5,
                                          query_block_rows=2, candidate_block_rows=2)
                next(early)
                early.finish()
                self.assertTrue(early.validated)
                self.assertEqual(early.tile_offset, 2)

    def test_unscored_prefixes_suffixes_and_empty_ranges_validate_both_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            query, candidate = Path(directory) / "queries.fvs", Path(directory) / "candidates.fvs"
            saved_query = fvs.SimilarityIndex(fixture(5, 11, 3), "hoeffding_d").to_bytes()
            saved_candidate = fvs.SimilarityIndex(fixture(7, 11), "hoeffding_d").to_bytes()
            for corrupt_query in (False, True):
                saved = saved_query if corrupt_query else saved_candidate
                bad_checksum = bytearray(saved)
                bad_checksum[-1] ^= 1
                bad_prefix = bytearray(saved[:-8])
                bad_prefix[41:49] = struct.pack("<d", 0.0)
                for bad in (bytes(bad_checksum), saved[:-1], saved + b"x", checksum(bad_prefix)):
                    query.write_bytes(bad if corrupt_query else saved_query)
                    candidate.write_bytes(saved_candidate if corrupt_query else bad)
                    for start, stop in ((1, 2), (7, 8), (4, 4)):
                        selected = fvs.ScoreFileTiles(query, candidate, query_block_rows=2,
                                                     candidate_block_rows=3,
                                                     start_tile=start, stop_tile=stop)
                        with self.assertRaises(ValueError):
                            next(selected)
                        self.assertEqual(selected.tile_offset, start)
                        self.assertTrue(selected.closed)
                        self.assertFalse(selected.validated)
                        with self.assertRaises(StopIteration):
                            next(selected)
                        with self.assertRaises(ValueError):
                            selected.finish()

    def test_range_parameters_are_strict_and_empty_axes_still_validate(self):
        parameters = inspect.signature(fvs.ScoreFileTiles).parameters
        self.assertEqual(parameters["start_tile"].default, 0)
        self.assertIsNone(parameters["stop_tile"].default)
        with tempfile.TemporaryDirectory() as directory:
            query, candidate = Path(directory) / "queries.fvs", Path(directory) / "candidates.fvs"
            for invalid in (-1, True, False, 1.0, 1 + 0j, "1", 2**128):
                for name in ("start_tile", "stop_tile"):
                    with self.assertRaises(ValueError):
                        fvs.ScoreFileTiles(query, candidate, **{name: invalid})
            with self.assertRaises(ValueError):
                fvs.ScoreFileTiles(query, candidate, start_tile=None)
            with self.assertRaises(ValueError):
                fvs.ScoreFileTiles(query, candidate, start_tile=2, stop_tile=1)
            fvs.SimilarityIndex(fixture(3)).save(query)
            fvs.SimilarityIndex(fixture(2)).save(candidate)
            for start, stop in ((7, None), (0, 7), (7, 7)):
                with self.assertRaises(ValueError):
                    fvs.ScoreFileTiles(query, candidate, query_block_rows=1, candidate_block_rows=1,
                                       start_tile=start, stop_tile=stop)
            for q, c in ((0, 0), (3, 0), (0, 2)):
                fvs.SimilarityIndex(fixture(q), dimensions=31).save(query)
                fvs.SimilarityIndex(fixture(c), dimensions=31).save(candidate)
                with fvs.ScoreFileTiles(query, candidate, start_tile=0, stop_tile=0) as empty:
                    self.assertEqual(empty.total_tiles, 0)
                    self.assertEqual(list(empty), [])
                    self.assertTrue(empty.validated and empty.closed)
            if np is not None:
                for invalid in (np.bool_(True), np.float64(1), np.complex128(1)):
                    with self.assertRaises(ValueError):
                        fvs.ScoreFileTiles(query, candidate, start_tile=invalid)
                with fvs.ScoreFileTiles(query, candidate, start_tile=np.uint64(0),
                                       stop_tile=np.int64(0)) as empty:
                    self.assertEqual(list(empty), [])

    def test_large_rectangular_ordinals_remain_exact_for_payload_free_snapshots(self):
        queries, candidates = 2**40 + 1, 2**41 + 2
        query_blocks, candidate_blocks = (queries + 1) // 2, (candidates + 2) // 3
        total = query_blocks * candidate_blocks
        with tempfile.TemporaryDirectory() as directory:
            query, candidate = Path(directory) / "queries.fvs", Path(directory) / "candidates.fvs"
            body = fvs.SimilarityIndex([[]], "kendall_tau").to_bytes()[:-8]
            for path, rows in ((query, queries), (candidate, candidates)):
                modified = bytearray(body)
                modified[16:24] = struct.pack("<Q", rows)
                path.write_bytes(checksum(modified))
            i, j = 2**20 + 5, 2**21 + 12
            middle = i * candidate_blocks + j
            for start, expected in ((total - 1, ((query_blocks - 1) * 2, (candidate_blocks - 1) * 3)),
                                    (middle, (i * 2, j * 3))):
                with fvs.ScoreFileTiles(query, candidate, query_block_rows=2, candidate_block_rows=3,
                                       start_tile=start, stop_tile=start + 1) as selected:
                    self.assertGreater(selected.total_tiles, 2**64)
                    self.assertEqual(selected.total_tiles, total)
                    self.assertEqual(operator.length_hint(selected), 0)
                    row, column, values = next(selected)
                    self.assertEqual((row, column), expected)
                    self.assertEqual(len(values), min(2, queries - row))
                    self.assertEqual(len(values[0]), min(3, candidates - column))
                    self.assertTrue(all(math.isnan(value) for part in values for value in part))
                    self.assertEqual(selected.tile_offset, start + 1)
                    self.assertTrue(selected.validated and selected.closed)


if __name__ == "__main__":
    unittest.main()
