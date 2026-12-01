"""Two saved corpora can stream every rectangular query-to-candidate score."""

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


def fixture(rows=7, dimensions=31, shift=0):
    result = [[float((c * c + (r + 3 + shift) * c + 11 * r + shift) % 29 - 14)
               for c in range(dimensions)] for r in range(rows)]
    if rows > 2:
        result[1] = [3.0] * dimensions
        result[2] = [0.0] * dimensions
    return result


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


class ScoreFileTests(unittest.TestCase):
    def assert_value(self, actual, expected):
        if expected is None or math.isnan(expected):
            self.assertTrue(math.isnan(actual))
        else:
            self.assertEqual(struct.pack("<d", actual), struct.pack("<d", expected))

    def assert_matrix(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for row, reference in zip(actual, expected):
            self.assertEqual(len(row), len(reference))
            for value, original in zip(row, reference):
                self.assert_value(value, original)

    def collect(self, tiles):
        result = [[None] * tiles.candidate_rows for _ in range(tiles.query_rows)]
        offsets = []
        self.assertIs(iter(tiles), tiles)
        self.assertEqual(operator.length_hint(tiles), 0)
        for query, candidate, values in tiles:
            offsets.append((query, candidate))
            self.assertIsInstance(values, list)
            self.assertEqual(len(values), min(tiles.query_block_rows, tiles.query_rows - query))
            for i, row in enumerate(values):
                self.assertIsInstance(row, list)
                self.assertEqual(len(row), min(tiles.candidate_block_rows, tiles.candidate_rows - candidate))
                for j, value in enumerate(row):
                    self.assertIsNone(result[query + i][candidate + j])
                    result[query + i][candidate + j] = value
        self.assertEqual(offsets, [(query, candidate)
                                  for query in range(0, tiles.query_rows, tiles.query_block_rows)
                                  for candidate in range(0, tiles.candidate_rows, tiles.candidate_block_rows)])
        self.assertTrue(tiles.closed and tiles.validated)
        with self.assertRaises(StopIteration):
            next(tiles)
        tiles.finish()
        return result

    def test_every_metric_and_unequal_blocks_match_prepared_query_scoring_exactly(self):
        queries, candidates = fixture(4, shift=3), fixture()
        with tempfile.TemporaryDirectory() as folder:
            query_path, candidate_path = Path(folder) / "queries.fvs", Path(folder) / "candidates.fvs"
            for measure in MEASURES:
                query_index = fvs.SimilarityIndex(queries, measure)
                candidate_index = fvs.SimilarityIndex(candidates, measure)
                query_index.save(query_path)
                candidate_index.save(candidate_path)
                before = (query_path.read_bytes(), candidate_path.read_bytes())
                expected = candidate_index.scores_index(query_index, seed=71)
                for query_rows, candidate_rows in ((1, 1), (2, 3), (3, 2), (20, 20)):
                    with self.subTest(measure=measure, blocks=(query_rows, candidate_rows)):
                        with fvs.ScoreFileTiles(query_path, candidate_path,
                                                query_block_rows=query_rows,
                                                candidate_block_rows=candidate_rows, seed=71) as tiles:
                            self.assertEqual((tiles.query_rows, tiles.candidate_rows, tiles.dimensions,
                                              tiles.similarity_measure, tiles.seed),
                                             (4, 7, 31, measure, 71))
                            self.assertFalse(tiles.closed or tiles.validated)
                            self.assert_matrix(self.collect(tiles), expected)
                self.assertEqual((query_path.read_bytes(), candidate_path.read_bytes()), before)

    def test_sampled_global_candidate_ids_and_automatic_seed_replay_survive_concurrent_blocks(self):
        queries, candidates = fixture(3, 1013, 5), fixture(5, 1013)
        with tempfile.TemporaryDirectory() as folder:
            query_path, candidate_path = Path(folder) / "queries.fvs", Path(folder) / "candidates.fvs"
            for measure in ("approximate_distance_correlation", "jensen_shannon_dependency_measure"):
                source, target = fvs.SimilarityIndex(queries, measure), fvs.SimilarityIndex(candidates, measure)
                source.save(query_path)
                target.save(candidate_path)
                for seed in (0, 2**64 - 1):
                    expected = target.scores_index(source, seed=seed)

                    def evaluate(sizes):
                        with fvs.ScoreFileTiles(query_path, candidate_path, seed=seed,
                                                query_block_rows=sizes[0], candidate_block_rows=sizes[1]) as tiles:
                            return self.collect(tiles)

                    with ThreadPoolExecutor(max_workers=3) as executor:
                        outputs = list(executor.map(evaluate, ((1, 2), (2, 3), (20, 20))))
                    for result in outputs:
                        self.assert_matrix(result, expected)
                with fvs.ScoreFileTiles(query_path, candidate_path, query_block_rows=1,
                                        candidate_block_rows=2) as automatic:
                    chosen_seed = automatic.seed
                    original = self.collect(automatic)
                self.assert_matrix(original, target.scores_index(source, seed=chosen_seed))
                with fvs.ScoreFileTiles(query_path, candidate_path, seed=chosen_seed,
                                        query_block_rows=3, candidate_block_rows=4) as replay:
                    self.assert_matrix(self.collect(replay), original)

    def test_same_path_scores_keep_query_streams_and_actual_self_statistics(self):
        rows = fixture(5, 31)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.fvs"
            for measure in MEASURES:
                index = fvs.SimilarityIndex(rows, measure)
                index.save(path)
                with fvs.ScoreFileTiles(path, path, query_block_rows=2,
                                        candidate_block_rows=3, seed=19) as tiles:
                    self.assert_matrix(self.collect(tiles), index.scores_index(index, seed=19))
            cosine = fvs.CosineIndex(rows)
            cosine.save(path)
            with fvs.ScoreFileTiles(path, path, seed=19) as tiles:
                values = self.collect(tiles)
            self.assert_matrix(values, cosine.scores_index(cosine))
            self.assertTrue(math.isnan(values[2][2]))  # Undefined cosine is not replaced by one or zero.

    def test_empty_zero_width_and_legacy_inputs_keep_schema_and_validate_both_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            query_path, candidate_path = Path(folder) / "queries.fvs", Path(folder) / "candidates.fvs"
            for measure in MEASURES:
                for query_count, candidate_count, width in ((0, 4, 17), (3, 0, 17), (0, 0, 17),
                                                           (1, 1, 0), (3, 4, 0)):
                    queries, candidates = fixture(query_count, width, 3), fixture(candidate_count, width)
                    source = fvs.SimilarityIndex(queries, measure, dimensions=width)
                    target = fvs.SimilarityIndex(candidates, measure, dimensions=width)
                    source.save(query_path)
                    target.save(candidate_path)
                    with fvs.ScoreFileTiles(query_path, candidate_path, seed=11,
                                            query_block_rows=2, candidate_block_rows=3) as tiles:
                        self.assertEqual((tiles.query_rows, tiles.candidate_rows, tiles.dimensions),
                                         (query_count, candidate_count, width))
                        self.assert_matrix(self.collect(tiles), target.scores_index(source, seed=11))
            queries, candidates = fixture(3, 7, 4), fixture(5, 7)
            source, target = fvs.SimilarityIndex(queries, "hoeffding_d"), fvs.SimilarityIndex(candidates, "hoeffding_d")
            expected = target.scores_index(source, seed=23)
            for legacy_query, legacy_candidate in ((True, False), (False, True), (True, True)):
                query_path.write_bytes(legacy_hoeffding(queries) if legacy_query else source.to_bytes())
                candidate_path.write_bytes(legacy_hoeffding(candidates) if legacy_candidate else target.to_bytes())
                with fvs.ScoreFileTiles(query_path, candidate_path, query_block_rows=2,
                                        candidate_block_rows=3, seed=23) as tiles:
                    self.assert_matrix(self.collect(tiles), expected)
            for empty_queries in (False, True):
                source = fvs.SimilarityIndex([] if empty_queries else fixture(3), dimensions=31)
                target = fvs.SimilarityIndex(fixture(4) if empty_queries else [], dimensions=31)
                source.save(query_path)
                target.save(candidate_path)
                corrupted_path = candidate_path if empty_queries else query_path
                corrupt = bytearray(corrupted_path.read_bytes())
                corrupt[-1] ^= 1
                corrupted_path.write_bytes(corrupt)
                tiles = fvs.ScoreFileTiles(query_path, candidate_path)
                with self.assertRaises(ValueError):
                    next(tiles)
                self.assertTrue(tiles.closed)
                self.assertFalse(tiles.validated)

    def test_corruption_of_either_input_withholds_final_results_and_fuses_the_iterator(self):
        queries, candidates = fixture(5, 6, 3), fixture(6, 6)
        encoded_query = fvs.SimilarityIndex(queries, "hoeffding_d").to_bytes()
        encoded_candidate = fvs.SimilarityIndex(candidates, "hoeffding_d").to_bytes()
        with tempfile.TemporaryDirectory() as folder:
            query_path, candidate_path = Path(folder) / "queries.fvs", Path(folder) / "candidates.fvs"
            for bad_query, saved, count in ((True, encoded_query, 5), (False, encoded_candidate, 6)):
                bad_checksum = bytearray(saved)
                bad_checksum[-1] ^= 1
                bad_rank = bytearray(saved[:-8])
                last_row = 40 + (count - 1) * (1 + 6 * 8)
                bad_rank[last_row + 1:last_row + 9] = struct.pack("<d", 0.0)
                for bad in (bad_checksum, saved[:-3], saved + b"x", checksum(bad_rank)):
                    query_path.write_bytes(bad if bad_query else encoded_query)
                    candidate_path.write_bytes(encoded_candidate if bad_query else bad)
                    tiles = fvs.ScoreFileTiles(query_path, candidate_path, query_block_rows=2,
                                              candidate_block_rows=2)
                    self.assertEqual(next(tiles)[:2], (0, 0))
                    with self.assertRaises(ValueError):
                        list(tiles)
                    self.assertTrue(tiles.closed)
                    self.assertFalse(tiles.validated)
                    with self.assertRaises(StopIteration):
                        next(tiles)
                    with self.assertRaises(ValueError):
                        tiles.finish()
                    one = fvs.ScoreFileTiles(query_path, candidate_path)
                    with self.assertRaises(ValueError):
                        next(one)

    def test_finish_close_contexts_and_retained_output_have_explicit_lifetimes(self):
        queries, candidates = fixture(4, shift=2), fixture(6)
        with tempfile.TemporaryDirectory() as folder:
            query_path, candidate_path = Path(folder) / "queries.fvs", Path(folder) / "candidates.fvs"
            source, target = fvs.SimilarityIndex(queries, "spearman_rho"), fvs.SimilarityIndex(candidates, "spearman_rho")
            source.save(query_path)
            target.save(candidate_path)
            expected = target.scores_index(source, seed=17)
            unopened = fvs.ScoreFileTiles(query_path, candidate_path)
            unopened.finish()
            unopened.finish()
            self.assertTrue(unopened.closed and unopened.validated)
            with fvs.ScoreFileTiles(query_path, candidate_path, query_block_rows=2,
                                    candidate_block_rows=3, seed=17) as tiles:
                _, _, retained = next(tiles)
                self.assertFalse(tiles.validated)
            self.assertTrue(tiles.closed and tiles.validated)
            self.assert_matrix(retained, [row[:3] for row in expected[:2]])
            early = fvs.ScoreFileTiles(query_path, candidate_path, query_block_rows=2, candidate_block_rows=3)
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
                with fvs.ScoreFileTiles(query_path, candidate_path) as closed:
                    closed.close()
            with self.assertRaisesRegex(RuntimeError, "consumer stopped"):
                with fvs.ScoreFileTiles(query_path, candidate_path) as failed:
                    raise RuntimeError("consumer stopped")
            self.assertTrue(failed.closed)
            self.assertFalse(failed.validated)
            corrupt = bytearray(candidate_path.read_bytes())
            corrupt[-1] ^= 1
            candidate_path.write_bytes(corrupt)
            with self.assertRaises(ValueError):
                with fvs.ScoreFileTiles(query_path, candidate_path, query_block_rows=2,
                                        candidate_block_rows=2) as unfinished:
                    next(unfinished)
            self.assertTrue(unfinished.closed)
            self.assertFalse(unfinished.validated)

    def test_original_file_handles_survive_replacements_and_changed_candidate_passes_fail(self):
        queries, candidates = fixture(5, shift=4), fixture(6)
        source, target = fvs.SimilarityIndex(queries, "spearman_rho"), fvs.SimilarityIndex(candidates, "spearman_rho")
        expected = target.scores_index(source, seed=29)
        with tempfile.TemporaryDirectory() as folder:
            query_path, candidate_path = Path(folder) / "queries.fvs", Path(folder) / "candidates.fvs"
            source.save(query_path)
            target.save(candidate_path)
            tiles = fvs.ScoreFileTiles(query_path, candidate_path, query_block_rows=2,
                                      candidate_block_rows=2, seed=29)
            fvs.SimilarityIndex([[1.0, 0.0]]).save(query_path)
            fvs.SimilarityIndex([[0.0, 1.0]]).save(candidate_path)
            self.assert_matrix(self.collect(tiles), expected)
            source.save(query_path)
            target.save(candidate_path)
            changed = fvs.ScoreFileTiles(query_path, candidate_path, query_block_rows=2,
                                        candidate_block_rows=2, seed=29)
            for column in (0, 2, 4):
                self.assertEqual(next(changed)[:2], (0, column))
            replacement = [[value + r * c + 5 for c, value in enumerate(row)]
                           for r, row in enumerate(candidates)]
            candidate_path.write_bytes(fvs.SimilarityIndex(replacement, "spearman_rho").to_bytes())
            with self.assertRaises(ValueError):
                list(changed)
            self.assertTrue(changed.closed)
            self.assertFalse(changed.validated)
            with self.assertRaises(StopIteration):
                next(changed)

    def test_strict_parameters_and_empty_schema_mismatches_fail_before_computation(self):
        parameters = inspect.signature(fvs.ScoreFileTiles).parameters
        self.assertIsNone(parameters["query_block_rows"].default)
        self.assertIsNone(parameters["candidate_block_rows"].default)
        with tempfile.TemporaryDirectory() as folder:
            query_path, candidate_path = Path(folder) / "queries.fvs", Path(folder) / "candidates.fvs"
            for name in ("query_block_rows", "candidate_block_rows"):
                for size in (0, -1, True, False, 1.0, 1 + 0j, "2", 2**100):
                    with self.assertRaises(ValueError):
                        fvs.ScoreFileTiles(query_path, candidate_path, **{name: size})
            with self.assertRaises(ValueError):
                fvs.ScoreFileTiles(query_path, candidate_path, query_block_rows=2**32,
                                   candidate_block_rows=2**32)
            for seed in (-1, True, 1.5, 2**64, "1"):
                with self.assertRaises(ValueError):
                    fvs.ScoreFileTiles(query_path, candidate_path, seed=seed)
            with self.assertRaises(FileNotFoundError):
                fvs.ScoreFileTiles(query_path, candidate_path)
            source = fvs.SimilarityIndex(fixture(2, 3, 1))
            target = fvs.SimilarityIndex(fixture(3, 3))
            source.save(query_path)
            target.save(candidate_path)
            for options in ({}, {"query_block_rows": None}, {"candidate_block_rows": None},
                            {"query_block_rows": None, "candidate_block_rows": None}):
                with fvs.ScoreFileTiles(query_path, candidate_path, seed=17, **options) as tiles:
                    self.assertEqual((tiles.query_block_rows, tiles.candidate_block_rows), (128, 128))
                    self.assert_matrix(self.collect(tiles), target.scores_index(source, seed=17))
            fvs.SimilarityIndex([], dimensions=3).save(query_path)
            fvs.SimilarityIndex([], dimensions=2).save(candidate_path)
            with self.assertRaises(ValueError):
                fvs.ScoreFileTiles(query_path, candidate_path)
            fvs.SimilarityIndex([], "pearson_correlation", dimensions=3).save(candidate_path)
            with self.assertRaises(ValueError):
                fvs.ScoreFileTiles(query_path, candidate_path)

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_rectangular_tiles_publish_disk_backed_output_only_after_complete_validation(self):
        queries, candidates = fixture(4, 17, 3), fixture(7, 17)
        with tempfile.TemporaryDirectory() as folder:
            query_path, candidate_path = Path(folder) / "queries.fvs", Path(folder) / "candidates.fvs"
            destination, staged = Path(folder) / "scores.f64", Path(folder) / "pending.f64"
            source = fvs.SimilarityIndex(np.asfortranarray(queries), "pearson_correlation")
            target = fvs.SimilarityIndex(np.asarray(candidates, dtype=np.float32), "pearson_correlation")
            source.save(query_path)
            target.save(candidate_path)

            def export():
                with fvs.ScoreFileTiles(os.fsencode(query_path), os.fsencode(candidate_path),
                                        query_block_rows=np.int64(3), candidate_block_rows=np.int64(2),
                                        seed=np.uint64(41)) as tiles:
                    output = np.memmap(staged, mode="w+", dtype=np.float64,
                                       shape=(tiles.query_rows, tiles.candidate_rows))
                    try:
                        for query, candidate, values in tiles:
                            block = np.asarray(values)
                            height, width = block.shape
                            output[query:query + height, candidate:candidate + width] = block
                        output.flush()
                    finally:
                        del output
                os.replace(staged, destination)

            export()
            expected = target.scores_index(source, seed=41)
            output = np.memmap(destination, mode="r", dtype=np.float64, shape=(4, 7))
            self.assert_matrix(output.tolist(), expected)
            del output
            published = destination.read_bytes()
            corrupt = bytearray(candidate_path.read_bytes())
            corrupt[-1] ^= 1
            candidate_path.write_bytes(corrupt)
            with self.assertRaises(ValueError):
                export()
            self.assertEqual(destination.read_bytes(), published)


if __name__ == "__main__":
    unittest.main()
