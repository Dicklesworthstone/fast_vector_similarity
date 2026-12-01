"""Exhaustive pairwise results can be assembled from bounded saved-index tiles."""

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


def fixture(count=7, dimensions=31):
    rows = [[float((c * c + (r + 3) * c + 11 * r) % 29 - 14)
             for c in range(dimensions)] for r in range(count)]
    if count > 2:
        rows[1] = [3.0] * dimensions
        rows[2] = [0.0] * dimensions
    return rows


def with_checksum(body):
    value = 0xcbf29ce484222325
    for byte in body:
        value = ((value ^ byte) * 0x100000001b3) & ((1 << 64) - 1)
    return bytes(body) + struct.pack("<Q", value)


def legacy_hoeffding(rows):
    width = len(rows[0]) if rows else 0
    body = struct.pack("<8sI4BQQQ", b"FVSIDX\0\0", 1, 5, 0, 0, 0,
                       len(rows), width, len(rows) * width * 8)
    body += b"".join(struct.pack("<d", value) for row in rows for value in row)
    return with_checksum(body)


class PairwiseFileTests(unittest.TestCase):
    def assert_value(self, actual, expected):
        if math.isnan(expected):
            self.assertTrue(math.isnan(actual))
        else:
            self.assertEqual(struct.pack("<d", actual), struct.pack("<d", expected))

    def assert_matrix(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for row, reference in zip(actual, expected):
            self.assertEqual(len(row), len(reference))
            for value, original in zip(row, reference):
                self.assert_value(value, original)

    def assemble(self, tiles):
        n = tiles.total_rows
        output = [[None] * n for _ in range(n)]
        offsets = []
        self.assertIs(iter(tiles), tiles)
        for row, column, values in tiles:
            offsets.append((row, column))
            self.assertLessEqual(row, column)
            self.assertIsInstance(values, list)
            self.assertEqual(len(values), min(tiles.block_rows, n - row))
            for i, local_row in enumerate(values):
                self.assertIsInstance(local_row, list)
                self.assertEqual(len(local_row), min(tiles.block_rows, n - column))
                for j, value in enumerate(local_row):
                    self.assertIsNone(output[row + i][column + j])
                    output[row + i][column + j] = value
                    if row != column:
                        self.assertIsNone(output[column + j][row + i])
                        output[column + j][row + i] = value
            if row == column:
                for i in range(len(values)):
                    for j in range(i, len(values)):
                        self.assert_value(values[i][j], values[j][i])
        self.assertEqual(offsets, [(row, column)
                                  for row in range(0, n, tiles.block_rows)
                                  for column in range(row, n, tiles.block_rows)])
        self.assertTrue(tiles.closed and tiles.validated)
        with self.assertRaises(StopIteration):
            next(tiles)
        tiles.finish()
        return output

    def test_every_metric_and_block_size_reconstructs_complete_pairwise_outputs(self):
        rows = fixture()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.fvs"
            for measure in MEASURES:
                fvs.SimilarityIndex(rows, measure).save(path)
                encoded = path.read_bytes()
                for distances in (False, True):
                    method = fvs.pairwise_distances if distances else fvs.pairwise_similarity
                    expected = method(rows, measure, seed=71)
                    for size in (1, 3, 100):
                        with self.subTest(measure=measure, distances=distances, size=size):
                            with fvs.PairwiseFileTiles(path, block_rows=size, seed=71,
                                                      distances=distances) as tiles:
                                self.assertEqual((tiles.total_rows, tiles.dimensions, tiles.similarity_measure,
                                                  tiles.block_rows, tiles.distances),
                                                 (len(rows), 31, measure, size, distances))
                                self.assertFalse(tiles.closed or tiles.validated)
                                actual = self.assemble(tiles)
                            self.assert_matrix(actual, expected)
                self.assertEqual(path.read_bytes(), encoded)

    def test_global_pair_seeds_survive_block_boundaries_and_concurrent_scans(self):
        rows = fixture(5, 1013)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sampled.fvs"
            for measure in ("approximate_distance_correlation", "jensen_shannon_dependency_measure"):
                fvs.SimilarityIndex(rows, measure).save(path)
                for seed in (0, 2**64 - 1):
                    expected = fvs.pairwise_similarity(rows, measure, seed=seed)

                    def evaluate(size):
                        with fvs.PairwiseFileTiles(path, block_rows=size, seed=seed) as tiles:
                            return self.assemble(tiles)

                    with ThreadPoolExecutor(max_workers=3) as executor:
                        actual = list(executor.map(evaluate, (1, 2, 10)))
                    for matrix in actual:
                        self.assert_matrix(matrix, expected)

    def test_empty_singleton_zero_width_and_legacy_snapshots(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.fvs"
            for measure in MEASURES:
                for rows, width in (([], 17), ([[]], 0), ([[], [], []], 0), ([[3.0] * 7], 7)):
                    fvs.SimilarityIndex(rows, measure, dimensions=width).save(path)
                    for distances in (False, True):
                        expected = (fvs.pairwise_distances if distances else fvs.pairwise_similarity)(
                            rows, measure, seed=5)
                        with fvs.PairwiseFileTiles(path, block_rows=2, seed=5, distances=distances) as tiles:
                            self.assertEqual(tiles.dimensions, width)
                            self.assert_matrix(self.assemble(tiles), expected)
            rows = fixture(5, 17)
            path.write_bytes(legacy_hoeffding(rows))
            expected = fvs.pairwise_similarity(rows, "hoeffding_d", seed=19)
            with fvs.PairwiseFileTiles(path, block_rows=2, seed=19) as tiles:
                self.assert_matrix(self.assemble(tiles), expected)

    def test_late_corruption_withholds_final_tiles_and_fuses_errors(self):
        rows = fixture(3, 6)
        saved = fvs.SimilarityIndex(rows, "hoeffding_d").to_bytes()
        corrupt = bytearray(saved)
        corrupt[-1] ^= 1
        semantic = bytearray(saved[:-8])
        last = 40 + 2 * (1 + 6 * 8)
        semantic[last + 1:last + 9] = struct.pack("<d", 0.0)
        cases = (bytes(corrupt), saved[:-3], saved + b"x", with_checksum(semantic))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.fvs"
            for encoded in cases:
                path.write_bytes(encoded)
                tiles = fvs.PairwiseFileTiles(path, block_rows=1)
                self.assertEqual(next(tiles)[:2], (0, 0))
                self.assertEqual(next(tiles)[:2], (0, 1))
                self.assertFalse(tiles.validated)
                with self.assertRaises(ValueError):
                    next(tiles)
                self.assertTrue(tiles.closed)
                self.assertFalse(tiles.validated)
                with self.assertRaises(StopIteration):
                    next(tiles)
                with self.assertRaises(ValueError):
                    tiles.finish()
                single = fvs.PairwiseFileTiles(path, block_rows=100)
                with self.assertRaises(ValueError):
                    next(single)
                with self.assertRaises(StopIteration):
                    next(single)

    def test_finish_close_contexts_and_returned_tiles_have_explicit_lifetimes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.fvs"
            rows = fixture()
            fvs.SimilarityIndex(rows, "spearman_rho").save(path)
            with fvs.PairwiseFileTiles(path, block_rows=2) as tiles:
                _, _, retained = next(tiles)
                self.assertFalse(tiles.validated)
            self.assertTrue(tiles.closed and tiles.validated)
            tiles.finish()
            self.assert_matrix(retained, fvs.pairwise_similarity(rows[:2], "spearman_rho"))
            early = fvs.PairwiseFileTiles(path, block_rows=2)
            next(early)
            early.close()
            early.close()
            self.assertTrue(early.closed)
            self.assertFalse(early.validated)
            with self.assertRaises(StopIteration):
                next(early)
            with self.assertRaises(ValueError):
                early.finish()
            with self.assertRaises(ValueError):
                with fvs.PairwiseFileTiles(path) as closed:
                    closed.close()
            with self.assertRaisesRegex(RuntimeError, "consumer stopped"):
                with fvs.PairwiseFileTiles(path) as failed:
                    raise RuntimeError("consumer stopped")
            self.assertTrue(failed.closed)
            self.assertFalse(failed.validated)
            corrupt = bytearray(path.read_bytes())
            corrupt[-1] ^= 1
            path.write_bytes(corrupt)
            with self.assertRaises(ValueError):
                with fvs.PairwiseFileTiles(path, block_rows=2) as incomplete:
                    next(incomplete)
            self.assertTrue(incomplete.closed)
            self.assertFalse(incomplete.validated)

    def test_source_handle_survives_path_replacement_and_changed_passes_are_rejected(self):
        rows = fixture(5)
        replacement = [[value + r * c + 5 for c, value in enumerate(row)]
                       for r, row in enumerate(rows)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.fvs"
            original = fvs.SimilarityIndex(rows, "spearman_rho")
            original.save(path)
            tiles = fvs.PairwiseFileTiles(path, block_rows=2, seed=11)
            fvs.SimilarityIndex(replacement, "spearman_rho").save(path)
            self.assert_matrix(self.assemble(tiles), fvs.pairwise_similarity(rows, "spearman_rho", seed=11))

            original.save(path)
            changed = fvs.PairwiseFileTiles(path, block_rows=2, seed=11)
            self.assertEqual(next(changed)[:2], (0, 0))
            self.assertEqual(next(changed)[:2], (0, 2))
            self.assertEqual(next(changed)[:2], (0, 4))  # First candidate pass validated.
            path.write_bytes(fvs.SimilarityIndex(replacement, "spearman_rho").to_bytes())
            with self.assertRaises(ValueError):
                list(changed)
            self.assertTrue(changed.closed)
            self.assertFalse(changed.validated)
            with self.assertRaises(StopIteration):
                next(changed)

    def test_size_validation_header_claims_and_no_allocation_hint(self):
        self.assertEqual(inspect.signature(fvs.PairwiseFileTiles).parameters["block_rows"].default, 128)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "missing.fvs"
            for size in (0, -1, True, False, 1.0, 1 + 0j, None, "2", 2**32, 2**100):
                with self.assertRaises(ValueError):
                    fvs.PairwiseFileTiles(path, block_rows=size)
            for seed in (-1, True, 1.5, 2**64, "1"):
                with self.assertRaises(ValueError):
                    fvs.PairwiseFileTiles(path, seed=seed)
            with self.assertRaises(FileNotFoundError):
                fvs.PairwiseFileTiles(path)
            encoded = bytearray(fvs.SimilarityIndex([[]], "kendall_tau").to_bytes()[:-8])
            encoded[16:24] = struct.pack("<Q", 2**40)
            path.write_bytes(with_checksum(encoded))
            tiles = fvs.PairwiseFileTiles(path, block_rows=2)
            self.assertEqual(operator.length_hint(tiles), 0)
            with self.assertRaises(TypeError):
                len(tiles)
            self.assertEqual(tiles.total_rows, 2**40)
            self.assertEqual(next(tiles)[:2], (0, 0))
            tiles.finish()  # Must skip zero-payload rows, not calculate their pairs.
            self.assertTrue(tiles.closed and tiles.validated)

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_tiles_write_atomic_disk_backed_outputs_without_collecting_results(self):
        rows = fixture(9, 17)
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.fvs"
            target = Path(folder) / "distances.f64"
            stage = Path(folder) / "pending.f64"
            fvs.SimilarityIndex(np.asfortranarray(rows), "pearson_correlation").save(source)

            def export():
                with fvs.PairwiseFileTiles(os.fsencode(source), block_rows=np.int64(4),
                                          seed=np.uint64(17), distances=True) as tiles:
                    output = np.memmap(stage, mode="w+", dtype=np.float64,
                                       shape=(tiles.total_rows, tiles.total_rows))
                    try:
                        for i, j, values in tiles:
                            block = np.asarray(values)
                            height, width = block.shape
                            output[i:i + height, j:j + width] = block
                            if i != j:
                                output[j:j + width, i:i + height] = block.T
                        output.flush()
                    finally:
                        del output
                os.replace(stage, target)

            export()
            expected = fvs.pairwise_distances(rows, "pearson_correlation", seed=17)
            output = np.memmap(target, mode="r", dtype=np.float64, shape=(9, 9))
            self.assert_matrix(output.tolist(), expected)
            del output
            saved = target.read_bytes()
            corrupt = bytearray(source.read_bytes())
            corrupt[-1] ^= 1
            source.write_bytes(corrupt)
            with self.assertRaises(ValueError):
                export()
            self.assertEqual(target.read_bytes(), saved)


if __name__ == "__main__":
    unittest.main()
