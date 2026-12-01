"""Stream complete threshold graphs without per-row top-k truncation."""

from concurrent.futures import ThreadPoolExecutor
import math
import operator
from pathlib import Path
import struct
import tempfile
import unittest

import fast_vector_similarity as fvs


MEASURES = (
    "spearman_rho", "kendall_tau", "approximate_distance_correlation",
    "jensen_shannon_dependency_measure", "hoeffding_d", "normalized_mutual_information",
    "cosine_similarity", "distance_correlation", "pearson_correlation",
)


def fixture(rows=7, dimensions=37):
    result = [[float((j*j + (i+3)*j + 7*i) % 31 - 15)
               for j in range(dimensions)] for i in range(rows)]
    if rows > 2:
        result[1] = list(result[0])
        result[2] = [0.0] * dimensions
    return result


def expected_edges(matrix, threshold):
    return {(i, j): struct.pack("<d", score)
            for i, row in enumerate(matrix) for j, score in enumerate(row)
            if i < j and score is not None and math.isfinite(score) and score >= threshold}


class PairwiseFileEdgesTests(unittest.TestCase):
    def collect(self, edges):
        self.assertIs(iter(edges), edges)
        self.assertEqual(operator.length_hint(edges), 0)
        output = {}
        for chunk in edges:
            self.assertIsInstance(chunk, list)
            self.assertTrue(0 < len(chunk) <= edges.chunk_size)
            for row, column, score in chunk:
                self.assertTrue(0 <= row < column < edges.total_rows)
                self.assertTrue(math.isfinite(score) and score >= edges.min_score)
                self.assertNotIn((row, column), output)
                output[(row, column)] = struct.pack("<d", score)
        self.assertTrue(edges.closed and edges.validated)
        edges.finish()
        with self.assertRaises(StopIteration):
            next(edges)
        return output

    def test_all_metrics_match_pairwise_oracle_without_top_k_truncation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.fvs"
            for measure in MEASURES:
                index = fvs.SimilarityIndex(fixture(), measure)
                index.save(path)
                matrix = index.pairwise_similarity(seed=71)
                boundary = next(value for row in matrix for value in row if math.isfinite(value))
                for minimum in (-2.0, 0.0, boundary, 2.0):
                    expected = expected_edges(matrix, minimum)
                    for block, chunk in ((1, 1), (2, 3), (4, 2), (20, 100)):
                        with self.subTest(metric=measure, threshold=minimum, sizes=(block, chunk)):
                            with fvs.PairwiseFileEdges(path, minimum, seed=71, block_rows=block,
                                                      chunk_size=chunk) as edges:
                                self.assertEqual((edges.total_rows, edges.dimensions,
                                                  edges.similarity_measure, edges.seed),
                                                 (7, 37, measure, 71))
                                self.assertEqual(self.collect(edges), expected)

    def test_sampled_seeds_and_tile_partitions_match_whole_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.fvs"
            for measure in ("approximate_distance_correlation", "jensen_shannon_dependency_measure"):
                index = fvs.SimilarityIndex(fixture(6, 1003), measure)
                index.save(path)
                with fvs.PairwiseFileEdges(path, 0.1, block_rows=2, chunk_size=2) as original:
                    seed, total = original.seed, original.total_tiles
                    expected = self.collect(original)
                self.assertEqual(expected, expected_edges(index.pairwise_similarity(seed=seed), 0.1))

                def partition(bounds):
                    start, stop = bounds
                    with fvs.PairwiseFileEdges(path, 0.1, seed=seed, block_rows=2,
                                              chunk_size=1, start_tile=start, stop_tile=stop) as edges:
                        self.assertEqual((edges.start_tile, edges.stop_tile), (start, stop))
                        return self.collect(edges)

                with ThreadPoolExecutor(max_workers=3) as executor:
                    parts = list(executor.map(partition, ((0, 1), (1, total - 1), (total - 1, total))))
                joined = {}
                for part in parts:
                    self.assertFalse(joined.keys() & part.keys())
                    joined.update(part)
                self.assertEqual(joined, expected)
                self.assertEqual(partition((total, total)), {})
                for seed in (0, 2**64 - 1):
                    with fvs.PairwiseFileEdges(path, 0.1, seed=seed, block_rows=3, chunk_size=7) as edges:
                        self.assertEqual(self.collect(edges), expected_edges(index.pairwise_similarity(seed=seed), 0.1))

    def test_dense_last_tile_is_fully_drained_across_small_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "all_equal.fvs"
            fvs.SimilarityIndex([[1.0, 0.0]] * 8).save(path)
            for block in (2, 3, 8, 16):
                with fvs.PairwiseFileEdges(path, 1.0, block_rows=block, chunk_size=1) as edges:
                    result = self.collect(edges)
                    self.assertEqual(len(result), 28)
                    self.assertEqual(set(result), {(i, j) for i in range(8) for j in range(i + 1, 8)})
                    self.assertTrue(all(score == struct.pack("<d", 1.0) for score in result.values()))

    def test_final_matching_chunk_waits_for_empty_and_corrupt_trailing_tiles(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tail.fvs"
            index = fvs.SimilarityIndex([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
            index.save(path)
            with fvs.PairwiseFileEdges(path, 1.0, block_rows=2, chunk_size=1) as valid:
                self.assertEqual(next(valid), [(0, 1, 1.0)])
                self.assertTrue(valid.validated)
            good = index.to_bytes()
            corrupt = bytearray(good)
            corrupt[-1] ^= 1
            for bad in (corrupt, good[:-3], good + b"trailing bytes"):
                path.write_bytes(bad)
                for minimum, bounds in ((1.0, {}), (2.0, {}),
                                        (1.0, {"start_tile": 0, "stop_tile": 1}),
                                        (1.0, {"start_tile": 1, "stop_tile": 1})):
                    edges = fvs.PairwiseFileEdges(path, minimum, block_rows=2, chunk_size=1, **bounds)
                    with self.assertRaises(ValueError):
                        next(edges)
                    self.assertTrue(edges.closed)
                    self.assertFalse(edges.validated)
                    with self.assertRaises(StopIteration):
                        next(edges)
                    with self.assertRaises(ValueError):
                        edges.finish()

    def test_empty_singleton_and_zero_width_graphs_still_validate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "small.fvs"
            for measure in MEASURES:
                for rows, width in ((0, 9), (1, 9), (5, 0)):
                    index = fvs.SimilarityIndex(fixture(rows, width), measure, dimensions=width)
                    index.save(path)
                    with fvs.PairwiseFileEdges(path, -2.0, block_rows=2, chunk_size=2) as edges:
                        self.assertEqual(self.collect(edges), {})
                    bad = bytearray(path.read_bytes())
                    bad[-1] ^= 1
                    path.write_bytes(bad)
                    with self.assertRaises(ValueError):
                        list(fvs.PairwiseFileEdges(path, -2.0))

    def test_pinned_snapshot_retained_results_and_lifecycle(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.fvs"
            index = fvs.SimilarityIndex(fixture())
            index.save(path)
            edges = fvs.PairwiseFileEdges(path, -1.0, seed=17, block_rows=2, chunk_size=2)
            fvs.SimilarityIndex([[1.0, 0.0]]).save(path)
            self.assertEqual(self.collect(edges), expected_edges(index.pairwise_similarity(seed=17), -1.0))
            index.save(path)
            with fvs.PairwiseFileEdges(path, -1.0, block_rows=2, chunk_size=1) as early:
                retained = next(early)
            self.assertTrue(early.closed and early.validated)
            self.assertEqual(len(retained), 1)
            early.finish()
            closed = fvs.PairwiseFileEdges(path, 0.0)
            closed.close()
            closed.close()
            self.assertFalse(closed.validated)
            self.assertEqual(list(closed), [])
            with self.assertRaises(ValueError):
                closed.finish()
            exceptional = fvs.PairwiseFileEdges(path, 0.0)
            with self.assertRaisesRegex(RuntimeError, "consumer stopped"):
                with exceptional:
                    raise RuntimeError("consumer stopped")
            self.assertTrue(exceptional.closed)
            self.assertFalse(exceptional.validated)

    def test_strict_arguments_and_large_chunk_limits_do_not_preallocate(self):
        missing = "/fvs-missing-edge-input.fvs"
        for minimum in (None, math.nan, math.inf, -math.inf, True, "0.5", 1j):
            with self.subTest(threshold=minimum), self.assertRaises(ValueError):
                fvs.PairwiseFileEdges(missing, minimum)
        for name, values in (("block_rows", (0, -1, True, 2.5, 2**64 - 1)),
                             ("chunk_size", (0, -1, True, 2.5)),
                             ("seed", (-1, True, 2**64)),
                             ("start_tile", (-1, True, 1.5, 2**128)),
                             ("stop_tile", (-1, True, 1.5, 2**128))):
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    fvs.PairwiseFileEdges(missing, 0.0, **{name: value})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.fvs"
            fvs.SimilarityIndex([[1.0, 0.0]] * 3).save(path)
            with fvs.PairwiseFileEdges(path, 1.0, chunk_size=2**64 - 1) as edges:
                self.assertEqual(len(self.collect(edges)), 3)
            for start, stop in ((1, 0), (0, 2), (2, None)):
                with self.assertRaises(ValueError):
                    fvs.PairwiseFileEdges(path, 0.0, start_tile=start, stop_tile=stop)
            with fvs.PairwiseFileEdges(path, 0.0, chunk_size=None, block_rows=None) as defaults:
                self.assertEqual((defaults.chunk_size, defaults.block_rows), (4096, 128))
            with self.assertRaises(FileNotFoundError):
                fvs.PairwiseFileEdges(missing, 0.0)


if __name__ == "__main__":
    unittest.main()
