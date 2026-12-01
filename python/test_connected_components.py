"""Native threshold components use bounded graph storage and canonical row IDs."""

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import struct
import sys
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


def graph_labels(matrix, threshold):
    """Independent breadth-first traversal of the finite threshold graph."""
    labels = [None] * len(matrix)
    for start in range(len(matrix)):
        if labels[start] is not None:
            continue
        frontier = [start]
        labels[start] = start
        for vertex in frontier:
            for neighbor in range(len(matrix)):
                if labels[neighbor] is not None or vertex == neighbor:
                    continue
                score = matrix[min(vertex, neighbor)][max(vertex, neighbor)]
                if score is not None and math.isfinite(score) and score >= threshold:
                    labels[neighbor] = start
                    frontier.append(neighbor)
    return labels


def checksum(body):
    value = 0xcbf29ce484222325
    for byte in body:
        value = ((value ^ byte) * 0x100000001b3) & ((1 << 64) - 1)
    return bytes(body) + struct.pack("<Q", value)


class ConnectedComponentsTests(unittest.TestCase):
    def test_transitive_connectivity_is_canonical_and_keeps_isolated_rows(self):
        rows = [[1.0, 0.0], [0.8, 0.6], [0.28, 0.96],
                [-1.0, 0.0], [-0.8, -0.6], [0.0, 0.0],
                [0.0, 0.0], [0.0, -1.0]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chain.fvs"
            index = fvs.SimilarityIndex(rows)
            index.save(path)
            matrix = index.pairwise_similarity(seed=17)
            self.assertGreater(matrix[0][1], 0.75)
            self.assertGreater(matrix[1][2], 0.75)
            self.assertLess(matrix[0][2], 0.75)
            for block in (1, 2, 3, 20):
                labels = fvs.connected_components_file(path, 0.75, seed=17, block_rows=block)
                self.assertIsInstance(labels, list)
                self.assertTrue(all(type(label) is int for label in labels))
                self.assertEqual(labels, [0, 0, 0, 3, 3, 5, 6, 7])
                self.assertEqual(fvs.dbscan_file(path, 0.75, min_samples=1, seed=17,
                                                block_rows=block), [0, 0, 0, 1, 1, 2, 3, 4])

    def test_every_metric_matches_dense_graph_traversal_and_boundary_edges(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.fvs"
            for measure in MEASURES:
                index = fvs.SimilarityIndex(fixture(), measure)
                index.save(path)
                original = path.read_bytes()
                matrix = index.pairwise_similarity(seed=71)
                boundary = next(score for i, row in enumerate(matrix) for j, score in enumerate(row)
                                if i < j and math.isfinite(score))
                for minimum in (-2.0, 0.7, boundary, 2.0):
                    expected = graph_labels(matrix, minimum)
                    for block in (1, 2, 4, 20):
                        with self.subTest(metric=measure, threshold=minimum, block=block):
                            self.assertEqual(fvs.connected_components_file(path, minimum, seed=71,
                                                                           block_rows=block), expected)
                self.assertEqual(path.read_bytes(), original)

    def test_sampled_statistics_replay_across_threads_blocks_and_legacy_hoeffding(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.fvs"
            for measure in ("approximate_distance_correlation", "jensen_shannon_dependency_measure"):
                index = fvs.SimilarityIndex(fixture(6, 1013), measure)
                index.save(path)
                for seed in (0, 2**64 - 1):
                    matrix = index.pairwise_similarity(seed=seed)
                    for minimum in (0.1, 0.75):
                        expected = graph_labels(matrix, minimum)

                        def evaluate(block):
                            return fvs.connected_components_file(path, minimum, seed=seed, block_rows=block)

                        with ThreadPoolExecutor(max_workers=3) as executor:
                            outputs = list(executor.map(evaluate, (1, 2, 20)))
                        self.assertEqual(outputs, [expected] * 3)
            rows = fixture(7, 11)
            index = fvs.SimilarityIndex(rows, "hoeffding_d")
            body = struct.pack("<8sI4BQQQ", b"FVSIDX\0\0", 1, 5, 0, 0, 0, 7, 11, 7 * 11 * 8)
            body += b"".join(struct.pack("<d", value) for row in rows for value in row)
            path.write_bytes(checksum(body))
            expected = graph_labels(index.pairwise_similarity(seed=7), 0.2)
            self.assertEqual(fvs.connected_components_file(path, 0.2, seed=7, block_rows=3), expected)

    def test_empty_singleton_and_zero_width_inputs_return_row_ordered_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "small.fvs"
            for measure in MEASURES:
                for count, width in ((0, 9), (1, 9), (0, 0), (5, 0)):
                    index = fvs.SimilarityIndex(fixture(count, width), measure, dimensions=width)
                    index.save(path)
                    self.assertEqual(fvs.connected_components_file(path, -2.0, block_rows=2), list(range(count)))
                    bad = bytearray(path.read_bytes())
                    bad[-1] ^= 1
                    path.write_bytes(bad)
                    with self.assertRaises(ValueError):
                        fvs.connected_components_file(path, -2.0, block_rows=2)

    def test_corrupt_sources_never_return_partial_groups_even_for_dense_or_empty_graphs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corrupt.fvs"
            index = fvs.SimilarityIndex([[1.0, 0.0]] * 100)
            index.save(path)
            self.assertEqual(fvs.connected_components_file(path, 1.0, block_rows=3), [0] * 100)
            good = path.read_bytes()
            corrupt = bytearray(good)
            corrupt[-1] ^= 1
            for bad in (corrupt, good[:-3], good + b"trailing bytes"):
                path.write_bytes(bad)
                for minimum in (1.0, 2.0):
                    with self.subTest(threshold=minimum), self.assertRaises(ValueError):
                        fvs.connected_components_file(path, minimum, block_rows=3)

    def test_huge_zero_width_headers_validate_before_fallible_label_allocation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "huge.fvs"
            for measure in ("kendall_tau", "hoeffding_d"):
                body = bytearray(fvs.SimilarityIndex([], measure, dimensions=0).to_bytes()[:-8])
                body[16:24] = struct.pack("<Q", sys.maxsize)
                good = checksum(body)
                bad = bytearray(good)
                bad[-1] ^= 1
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    fvs.connected_components_file(path, 0.0, block_rows=1)
                path.write_bytes(good)
                # A usize label per row exceeds the platform's addressable
                # allocation size, so this cannot rely on OS overcommit behavior.
                with self.assertRaises(MemoryError):
                    fvs.connected_components_file(path, 0.0, block_rows=1)

    def test_strict_arguments_defaults_and_existing_cluster_evaluation_workflow(self):
        missing = "/fvs-missing-components-input.fvs"
        for minimum in (None, math.nan, math.inf, -math.inf, True, "0.5", 1j):
            with self.subTest(threshold=minimum), self.assertRaises(ValueError):
                fvs.connected_components_file(missing, minimum)
        for name, values in (("block_rows", (0, -1, True, 2.5, 2**64 - 1)),
                             ("seed", (-1, True, 2**64))):
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    fvs.connected_components_file(missing, 0.0, **{name: value})
        with self.assertRaises(FileNotFoundError):
            fvs.connected_components_file(missing, 0.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clusters.fvs"
            rows = [[1.0, 0.0], [0.8, 0.6], [0.28, 0.96],
                    [-1.0, 0.0], [-0.8, -0.6], [-0.28, -0.96]]
            fvs.SimilarityIndex(rows).save(path)
            labels = fvs.connected_components_file(path, 0.75, seed=17, block_rows=None)
            self.assertEqual(labels, [0, 0, 0, 3, 3, 3])
            score = fvs.silhouette_score_file(path, labels, seed=17, block_rows=2)
            self.assertTrue(math.isfinite(score))
            self.assertGreater(score, 0.5)


if __name__ == "__main__":
    unittest.main()
