"""File-backed pairwise work can restart or partition by exact tile positions."""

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


def fixture(rows=7, dimensions=31):
    return [[float((c * c + (r + 3) * c + 11 * r) % 29 - 14)
             for c in range(dimensions)] for r in range(rows)]


def checksum(body):
    value = 0xcbf29ce484222325
    for byte in body:
        value = ((value ^ byte) * 0x100000001b3) & ((1 << 64) - 1)
    return bytes(body) + struct.pack("<Q", value)


class PairwiseFileRangeTests(unittest.TestCase):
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

    def test_ranges_inside_triangle_rows_equal_the_corresponding_full_tiles(self):
        rows = fixture()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.fvs"
            for measure in MEASURES:
                fvs.SimilarityIndex(rows, measure).save(path)
                for distances in (False, True):
                    with fvs.PairwiseFileTiles(path, block_rows=2, seed=17, distances=distances) as full:
                        reference = list(full)
                        self.assertEqual(full.total_tiles, 10)
                    for start, stop in ((0, 1), (1, 3), (3, 8), (8, 10), (4, 4), (10, 10)):
                        with fvs.PairwiseFileTiles(path, block_rows=2, seed=17, distances=distances,
                                                  start_tile=start, stop_tile=stop) as selected:
                            self.assertEqual((selected.start_tile, selected.stop_tile, selected.tile_offset),
                                             (start, stop, start))
                            self.assertEqual(selected.total_tiles, 10)
                            self.assertEqual(operator.length_hint(selected), 0)
                            values = []
                            for tile in selected:
                                values.append(tile)
                                self.assertEqual(selected.tile_offset, start + len(values))
                            self.assertTrue(selected.validated and selected.closed)
                            self.assertEqual(selected.tile_offset, stop)
                        self.assert_tiles(values, reference[start:stop])

    def test_independent_partitions_preserve_sampled_global_seed_streams(self):
        rows = fixture(5, 1013)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.fvs"
            for measure in ("approximate_distance_correlation", "jensen_shannon_dependency_measure"):
                fvs.SimilarityIndex(rows, measure).save(path)
                for seed in (0, 2**64 - 1):
                    with fvs.PairwiseFileTiles(path, block_rows=2, seed=seed) as full:
                        expected = list(full)

                    def scan(bounds):
                        start, stop = bounds
                        with fvs.PairwiseFileTiles(path, block_rows=2, seed=seed,
                                                  start_tile=start, stop_tile=stop) as selected:
                            return list(selected)

                    with ThreadPoolExecutor(max_workers=3) as executor:
                        parts = list(executor.map(scan, ((0, 1), (1, 4), (4, 6))))
                    self.assert_tiles([tile for part in parts for tile in part], expected)

    def test_actual_random_seed_and_next_position_replay_an_interrupted_job(self):
        rows = fixture(5, 1013)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.fvs"
            fvs.SimilarityIndex(rows, "jensen_shannon_dependency_measure").save(path)
            first = fvs.PairwiseFileTiles(path, block_rows=2)
            prefix = [next(first), next(first)]
            seed, resume = first.seed, first.tile_offset
            self.assertEqual(resume, 2)
            first.close()
            self.assertFalse(first.validated)
            with fvs.PairwiseFileTiles(path, block_rows=2, seed=seed, start_tile=resume) as rest:
                self.assertEqual(rest.stop_tile, rest.total_tiles)
                suffix = list(rest)
            with fvs.PairwiseFileTiles(path, block_rows=2, seed=seed) as full:
                self.assert_tiles(prefix + suffix, list(full))
            early = fvs.PairwiseFileTiles(path, block_rows=2, seed=seed, start_tile=1, stop_tile=5)
            next(early)
            early.finish()
            self.assertTrue(early.validated)
            self.assertEqual(early.tile_offset, 2)  # Validation does not claim omitted work was scored.

    def test_partial_and_empty_ranges_validate_unread_source_before_success(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corrupt.fvs"
            saved = fvs.SimilarityIndex(fixture(5, 6), "hoeffding_d").to_bytes()
            bad_checksum = bytearray(saved)
            bad_checksum[-1] ^= 1
            bad_prefix = bytearray(saved[:-8])
            bad_prefix[41:49] = struct.pack("<d", 0.0)
            for data in (bytes(bad_checksum), saved[:-2], saved + b"x", checksum(bad_prefix)):
                path.write_bytes(data)
                for start, stop in ((1, 2), (14, 15), (4, 4)):
                    tiles = fvs.PairwiseFileTiles(path, block_rows=1, start_tile=start, stop_tile=stop)
                    with self.assertRaises(ValueError):
                        next(tiles)
                    self.assertEqual(tiles.tile_offset, start)
                    self.assertTrue(tiles.closed)
                    self.assertFalse(tiles.validated)
                    with self.assertRaises(StopIteration):
                        next(tiles)
                    with self.assertRaises(ValueError):
                        tiles.finish()

    def test_bounds_and_numeric_types_are_strict_even_for_empty_work(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.fvs"
            for invalid in (-1, True, False, 1.0, 1 + 0j, "1", 2**128):
                for keyword in ("start_tile", "stop_tile"):
                    with self.assertRaises(ValueError):
                        fvs.PairwiseFileTiles(path, **{keyword: invalid})
            with self.assertRaises(ValueError):
                fvs.PairwiseFileTiles(path, start_tile=None)
            with self.assertRaises(ValueError):
                fvs.PairwiseFileTiles(path, start_tile=2, stop_tile=1)
            fvs.SimilarityIndex(fixture(3)).save(path)
            for bounds in ((7, None), (0, 7), (7, 7)):
                with self.assertRaises(ValueError):
                    fvs.PairwiseFileTiles(path, block_rows=1, start_tile=bounds[0], stop_tile=bounds[1])
            fvs.SimilarityIndex([], dimensions=31).save(path)
            with fvs.PairwiseFileTiles(path, start_tile=0, stop_tile=0) as empty:
                self.assertEqual(list(empty), [])
                self.assertEqual(empty.total_tiles, 0)
                self.assertTrue(empty.validated)
            if np is not None:
                for invalid in (np.bool_(True), np.float64(1), np.complex128(1)):
                    with self.assertRaises(ValueError):
                        fvs.PairwiseFileTiles(path, start_tile=invalid)
                with fvs.PairwiseFileTiles(path, start_tile=np.uint64(0), stop_tile=np.int64(0)) as empty:
                    self.assertEqual(list(empty), [])

    def test_large_tile_positions_do_not_round_or_loop_over_payload_free_rows(self):
        rows = 2**40
        total = rows * (rows + 1) // 2
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "logical.fvs"
            body = bytearray(fvs.SimilarityIndex([[]], "kendall_tau").to_bytes()[:-8])
            body[16:24] = struct.pack("<Q", rows)
            path.write_bytes(checksum(body))
            i, j = 2**20 + 5, 2**20 + 12
            middle = i * rows - i * (i - 1) // 2 + (j - i)
            for start, expected in ((total - 1, (rows - 1, rows - 1)), (middle, (i, j))):
                with fvs.PairwiseFileTiles(path, block_rows=1, start_tile=start, stop_tile=start + 1) as tiles:
                    self.assertGreater(tiles.total_tiles, 2**64)
                    self.assertEqual(tiles.total_tiles, total)
                    self.assertEqual(operator.length_hint(tiles), 0)
                    row, column, values = next(tiles)
                    self.assertEqual((row, column), expected)
                    self.assertTrue(math.isnan(values[0][0]))
                    self.assertEqual(tiles.tile_offset, start + 1)
                    self.assertTrue(tiles.validated and tiles.closed)


if __name__ == "__main__":
    unittest.main()
