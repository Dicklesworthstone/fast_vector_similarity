"""Saved corpora stream exact pairwise neighbors with bounded active row batches."""

from concurrent.futures import ThreadPoolExecutor
import inspect
import math
import operator
import os
from pathlib import Path
import struct
import sys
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


def fixture(count=7, dimensions=31, constants=True):
    rows = [[float((c * c + (r + 3) * c + 11 * r) % 29 - 14)
             for c in range(dimensions)] for r in range(count)]
    if constants and count > 2:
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


def ranked(matrix, k, minimum=None):
    return [sorted(((j, score) for j, score in enumerate(row)
                    if j != i and math.isfinite(score)
                    and (minimum is None or score >= minimum)),
                   key=lambda match: (-match[1], match[0]))[:k]
            for i, row in enumerate(matrix)]


class PairwiseFileTopKTests(unittest.TestCase):
    def assert_neighbors(self, actual, expected, row_offset=0, minimum=None):
        self.assertEqual(len(actual), len(expected))
        for local_row, (neighbors, reference) in enumerate(zip(actual, expected)):
            self.assertIsInstance(neighbors, list)
            self.assertEqual(len(neighbors), len(reference))
            self.assertEqual(neighbors, sorted(neighbors, key=lambda match: (-match[1], match[0])))
            seen = set()
            for match, original in zip(neighbors, reference):
                self.assertIsInstance(match, tuple)
                self.assertEqual(len(match), 2)
                neighbor, score = match
                self.assertIsInstance(neighbor, int)
                self.assertNotEqual(neighbor, row_offset + local_row)
                self.assertNotIn(neighbor, seen)
                seen.add(neighbor)
                self.assertTrue(math.isfinite(score))
                if minimum is not None:
                    self.assertGreaterEqual(score, minimum)
                self.assertEqual(neighbor, original[0])
                self.assertEqual(struct.pack("<d", score), struct.pack("<d", original[1]))

    def collect(self, graph):
        result = []
        self.assertIs(iter(graph), graph)
        self.assertEqual(operator.length_hint(graph), 0)
        for offset, neighbors in graph:
            self.assertEqual(offset, len(result))
            self.assertIsInstance(neighbors, list)
            self.assertEqual(len(neighbors), min(graph.block_rows, graph.total_rows - offset))
            self.assertTrue(all(len(row) <= min(graph.k, graph.total_rows - 1) for row in neighbors))
            result.extend(neighbors)
            self.assertEqual(graph.validated, len(result) == graph.total_rows)
        self.assertEqual(len(result), graph.total_rows)
        self.assertTrue(graph.closed and graph.validated)
        with self.assertRaises(StopIteration):
            next(graph)
        graph.finish()
        return result

    def assert_failed(self, graph):
        self.assertTrue(graph.closed)
        self.assertFalse(graph.validated)
        with self.assertRaises(StopIteration):
            next(graph)
        with self.assertRaises(ValueError):
            graph.finish()

    def test_every_metric_block_size_k_and_threshold_match_prepared_graphs_exactly(self):
        rows = fixture()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.fvs"
            for measure in MEASURES:
                index = fvs.SimilarityIndex(rows, measure)
                index.save(path)
                encoded = path.read_bytes()
                for k, minimum in ((0, None), (1, None), (3, 0.0), (100, None), (3, 1.1)):
                    expected = index.pairwise_top_k(k, seed=71, min_score=minimum)
                    for size in (1, 3, 100):
                        with self.subTest(measure=measure, k=k, minimum=minimum, block_rows=size):
                            with fvs.PairwiseFileTopK(path, k, block_rows=size, seed=71,
                                                     min_score=minimum) as graph:
                                self.assertEqual((graph.total_rows, graph.dimensions, graph.similarity_measure,
                                                  graph.k, graph.block_rows, graph.seed),
                                                 (len(rows), 31, measure, k, size, 71))
                                self.assertFalse(graph.closed or graph.validated)
                                self.assert_neighbors(self.collect(graph), expected, minimum=minimum)
                self.assertEqual(path.read_bytes(), encoded)

    def test_ties_self_exclusion_and_inclusive_threshold_use_original_neighbor_ids(self):
        rows = [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [-1.0, 0.0]]
        expected = [
            [(1, 1.0), (2, 0.0)],
            [(0, 1.0), (2, 0.0)],
            [(0, 0.0), (1, 0.0)],
            [],
            [(2, 0.0)],
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cosine.fvs"
            index = fvs.CosineIndex(rows)
            index.save(path)
            for block_rows in (1, 2, 20):
                with fvs.PairwiseFileTopK(path, 2, block_rows=block_rows, min_score=0.0) as graph:
                    self.assert_neighbors(self.collect(graph), expected, minimum=0.0)
            # The public k is the request; a huge request must only retain N-1 neighbors.
            requested = 2 * sys.maxsize + 1
            with fvs.PairwiseFileTopK(path, requested, block_rows=2) as graph:
                self.assertEqual(graph.k, requested)
                self.assert_neighbors(self.collect(graph), index.pairwise_top_k(requested))

    def test_sampled_pairs_keep_canonical_orientation_global_seeds_and_concurrent_replay(self):
        rows = fixture(6, 1031, constants=False)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sampled.fvs"
            for measure in ("approximate_distance_correlation", "jensen_shannon_dependency_measure"):
                index = fvs.SimilarityIndex(rows, measure)
                index.save(path)
                for seed in (0, 2**64 - 1):
                    matrix = index.pairwise_similarity(seed=seed)
                    expected = ranked(matrix, 4)
                    self.assert_neighbors(index.pairwise_top_k(4, seed=seed), expected)

                    def evaluate(size):
                        with fvs.PairwiseFileTopK(path, 4, block_rows=size, seed=seed) as graph:
                            return self.collect(graph)

                    with ThreadPoolExecutor(max_workers=3) as executor:
                        outputs = list(executor.map(evaluate, (1, 2, 20)))
                    for output in outputs:
                        # Includes neighbors below the query ID, which must use the
                        # same lower-ID-first random stream as the upper triangle.
                        self.assert_neighbors(output, expected)
                with fvs.PairwiseFileTopK(path, 3, block_rows=2) as automatic:
                    seed = automatic.seed
                    output = self.collect(automatic)
                self.assert_neighbors(output, index.pairwise_top_k(3, seed=seed))
                with fvs.PairwiseFileTopK(path, 3, block_rows=1, seed=seed) as replay:
                    self.assert_neighbors(self.collect(replay), output)

    def test_empty_singleton_zero_width_and_legacy_inputs_preserve_row_batches(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.fvs"
            for measure in MEASURES:
                for rows, width in (([], 17), ([[]], 0), ([[], [], []], 0), ([[3.0] * 7], 7)):
                    index = fvs.SimilarityIndex(rows, measure, dimensions=width)
                    index.save(path)
                    for k in (0, 4):
                        with fvs.PairwiseFileTopK(path, k, block_rows=2, seed=11) as graph:
                            self.assertEqual((graph.total_rows, graph.dimensions), (len(rows), width))
                            self.assert_neighbors(self.collect(graph), index.pairwise_top_k(k, seed=11))
            rows = fixture(5, 17)
            expected = fvs.SimilarityIndex(rows, "hoeffding_d").pairwise_top_k(3, seed=19)
            path.write_bytes(legacy_hoeffding(rows))
            with fvs.PairwiseFileTopK(path, 3, block_rows=2, seed=19) as graph:
                self.assert_neighbors(self.collect(graph), expected)

    def test_corruption_in_either_scan_withholds_batches_and_fuses_errors(self):
        rows = fixture(7, 6)
        saved = fvs.SimilarityIndex(rows, "hoeffding_d").to_bytes()
        bad_checksum = bytearray(saved)
        bad_checksum[-1] ^= 1
        bad_rank = bytearray(saved[:-8])
        last_row = 40 + (len(rows) - 1) * (1 + 6 * 8)
        bad_rank[last_row + 1:last_row + 9] = struct.pack("<d", 0.0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "corrupt.fvs"
            for bad in (bad_checksum, saved[:-3], saved + b"x", with_checksum(bad_rank)):
                path.write_bytes(bad)
                # Small batches expose a corrupt candidate pass; one whole-source
                # batch reaches corruption in the sequential query pass first.
                for size in (2, 100):
                    graph = fvs.PairwiseFileTopK(path, 3, block_rows=size)
                    with self.assertRaises(ValueError):
                        next(graph)
                    self.assert_failed(graph)
                unfinished = fvs.PairwiseFileTopK(path, 3, block_rows=2)
                with self.assertRaises(ValueError):
                    unfinished.finish()
                self.assert_failed(unfinished)

    def test_score_free_traversals_still_validate_all_input_and_late_unread_tails(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.fvs"
            for rows, width, k in (([], 17, 3), ([[], [], []], 0, 3),
                                   (fixture(), 31, 0), ([[1.0] * 7], 7, 3)):
                index = fvs.SimilarityIndex(rows, "kendall_tau", dimensions=width)
                corrupt = bytearray(index.to_bytes())
                corrupt[-1] ^= 1
                path.write_bytes(corrupt)
                graph = fvs.PairwiseFileTopK(path, k, block_rows=2)
                with self.assertRaises(ValueError):
                    list(graph)
                self.assert_failed(graph)
            # This payload exceeds the decoder buffer. A k=0 prefix has no
            # candidate scans; finish must still inspect the untouched tail.
            index = fvs.SimilarityIndex(fixture(80, 31), "kendall_tau")
            saved = index.to_bytes()
            path.write_bytes(saved)
            graph = fvs.PairwiseFileTopK(path, 0, block_rows=2)
            self.assertEqual(next(graph), (0, [[], []]))
            self.assertFalse(graph.closed or graph.validated)
            corrupt = bytearray(saved)
            corrupt[-1] ^= 1
            path.write_bytes(corrupt)
            with self.assertRaises(ValueError):
                graph.finish()
            self.assert_failed(graph)

    def test_finish_close_contexts_and_retained_neighbor_lists_have_independent_lifetimes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.fvs"
            index = fvs.SimilarityIndex(fixture(), "spearman_rho")
            index.save(path)
            expected = index.pairwise_top_k(3, seed=17)
            unopened = fvs.PairwiseFileTopK(path, 3)
            unopened.finish()
            unopened.finish()
            self.assertTrue(unopened.closed and unopened.validated)
            with fvs.PairwiseFileTopK(path, 3, block_rows=2, seed=17) as graph:
                offset, retained = next(graph)
                self.assertEqual(offset, 0)
                self.assertFalse(graph.closed or graph.validated)
            self.assertTrue(graph.closed and graph.validated)
            del graph
            self.assert_neighbors(retained, expected[:2])
            early = fvs.PairwiseFileTopK(path, 3, block_rows=2)
            next(early)
            early.close()
            early.close()
            self.assert_failed(early)
            with self.assertRaises(ValueError):
                with fvs.PairwiseFileTopK(path, 3) as closed:
                    closed.close()
            with self.assertRaisesRegex(RuntimeError, "consumer stopped"):
                with fvs.PairwiseFileTopK(path, 3) as failed:
                    raise RuntimeError("consumer stopped")
            self.assertTrue(failed.closed)
            self.assertFalse(failed.validated)
            corrupt = bytearray(path.read_bytes())
            corrupt[-1] ^= 1
            path.write_bytes(corrupt)
            with self.assertRaises(ValueError):
                with fvs.PairwiseFileTopK(path, 0, block_rows=2) as omitted:
                    next(omitted)
            self.assert_failed(omitted)

    def test_pinned_source_survives_replacement_and_changed_candidate_passes_are_rejected(self):
        rows = fixture()
        index = fvs.SimilarityIndex(rows, "spearman_rho")
        expected = index.pairwise_top_k(3, seed=29)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.fvs"
            index.save(path)
            graph = fvs.PairwiseFileTopK(path, 3, block_rows=2, seed=29)
            # Save replaces the pathname atomically with a different schema.
            fvs.SimilarityIndex([[1.0, 0.0]]).save(path)
            self.assert_neighbors(self.collect(graph), expected)
            index.save(path)
            changed = fvs.PairwiseFileTopK(path, 3, block_rows=2, seed=29)
            offset, prefix = next(changed)
            self.assertEqual(offset, 0)
            self.assert_neighbors(prefix, expected[:2])
            replacement = [[value + r * c + 5 for c, value in enumerate(row)]
                           for r, row in enumerate(rows)]
            path.write_bytes(fvs.SimilarityIndex(replacement, "spearman_rho").to_bytes())
            with self.assertRaises(ValueError):
                next(changed)
            self.assert_failed(changed)
            self.assert_neighbors(prefix, expected[:2])

    def test_huge_zero_width_headers_return_bounded_prefixes_without_global_allocation_hints(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "huge.fvs"
            encoded = bytearray(fvs.SimilarityIndex([[]], "kendall_tau").to_bytes()[:-8])
            encoded[16:24] = struct.pack("<Q", 2**40)
            path.write_bytes(with_checksum(encoded))
            for k in (0, 2 * sys.maxsize + 1):
                graph = fvs.PairwiseFileTopK(path, k, block_rows=2)
                self.assertEqual((graph.total_rows, graph.k), (2**40, k))
                self.assertEqual(operator.length_hint(graph), 0)
                with self.assertRaises(TypeError):
                    len(graph)
                self.assertEqual(next(graph), (0, [[], []]))
                self.assertEqual(next(graph), (2, [[], []]))
                self.assertFalse(graph.closed or graph.validated)
                graph.finish()  # Must skip payload-free rows without a corpus-sized loop.
                self.assertTrue(graph.closed and graph.validated)
            # A huge nonempty-payload claim must fail through bounded decoding,
            # without allocating a corpus-sized matrix or a heap for every row.
            encoded[24:32] = struct.pack("<Q", 3)
            encoded[32:40] = struct.pack("<Q", 2**40 * 3 * 8)
            path.write_bytes(with_checksum(encoded))
            graph = fvs.PairwiseFileTopK(path, 3, block_rows=2)
            self.assertEqual(operator.length_hint(graph), 0)
            with self.assertRaises(ValueError):
                next(graph)
            self.assert_failed(graph)

    def test_strict_parameters_are_validated_before_opening_missing_paths(self):
        parameters = inspect.signature(fvs.PairwiseFileTopK).parameters
        self.assertEqual(parameters["block_rows"].default, 128)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "missing.fvs"
            for k in (-1, True, False, 1.0, 1 + 0j, None, "2", 2**100):
                with self.assertRaises(ValueError):
                    fvs.PairwiseFileTopK(path, k)
            for size in (0, -1, True, False, 1.0, 1 + 0j, None, "2", 2**32, 2**100):
                with self.assertRaises(ValueError):
                    fvs.PairwiseFileTopK(path, 3, block_rows=size)
            for seed in (-1, True, 1.5, 2**64, "1"):
                with self.assertRaises(ValueError):
                    fvs.PairwiseFileTopK(path, 3, seed=seed)
            for minimum in (True, 1 + 0j, "0", math.nan, math.inf, -math.inf):
                with self.assertRaises(ValueError):
                    fvs.PairwiseFileTopK(path, 0, min_score=minimum)
            with self.assertRaises(FileNotFoundError):
                fvs.PairwiseFileTopK(path, 0)

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_native_arrays_bytes_paths_and_numpy_scalars_preserve_saved_graphs(self):
        rows = np.asarray(fixture(7, 17), dtype=np.float32)[::-1, ::-1]
        index = fvs.SimilarityIndex(rows, "pearson_correlation")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "native.fvs"
            index.save(path)
            with fvs.PairwiseFileTopK(os.fsencode(path), np.int64(3), block_rows=np.int64(2),
                                     seed=np.uint64(41), min_score=np.float32(0)) as graph:
                self.assert_neighbors(self.collect(graph), index.pairwise_top_k(3, seed=41, min_score=0))


if __name__ == "__main__":
    unittest.main()
