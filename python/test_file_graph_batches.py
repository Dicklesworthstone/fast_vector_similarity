"""File-backed exact neighbor graphs keep global pairwise identities."""

from pathlib import Path
import tempfile
import unittest

import fast_vector_similarity as fvs


class FileGraphTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "index.fvs"

    def test_batches_match_full_graph_including_randomized_scores(self):
        rows = [[(i * j + j * j) % (i + 11) for j in range(1021)] for i in range(5)]
        rows[3] = rows[0][:]
        for measure in ("cosine_similarity", "approximate_distance_correlation",
                        "jensen_shannon_dependency_measure"):
            index = fvs.SimilarityIndex(rows, measure)
            index.save(self.path)
            expected = index.pairwise_top_k(2, seed=17, min_score=0)
            for size in (1, 3, 10):
                with self.subTest(measure=measure, block_rows=size):
                    with fvs.PairwiseFileTopK(self.path, 2, block_rows=size, seed=17,
                                              min_score=0) as graph:
                        self.assertEqual((graph.dimensions, graph.total_rows, graph.k,
                                          graph.block_rows, graph.similarity_measure, graph.min_score),
                                         (1021, len(rows), 2, size, measure, 0.0))
                        result = []
                        for first_row, batch in graph:
                            self.assertEqual(first_row, len(result))
                            self.assertEqual(len(batch), min(size, len(rows) - first_row))
                            result.extend(batch)
                        self.assertEqual(result, expected)
                        self.assertTrue(graph.validated and graph.closed)

    def test_validation_close_and_argument_handling(self):
        index = fvs.CosineIndex([[1, 2], [0, 0], [3, 4]])
        index.save(self.path)
        for args in ({"k": True}, {"k": -1}, {"k": 2, "block_rows": 0},
                     {"k": 0, "min_score": float("nan")}, {"k": 3, "seed": -1}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                fvs.PairwiseFileTopK(self.path, **args)
        with fvs.PairwiseFileTopK(self.path, 0, block_rows=1) as graph:
            self.assertEqual(next(graph), (0, [[]]))
        self.assertTrue(graph.validated)
        graph = fvs.PairwiseFileTopK(self.path, 2)
        with self.assertRaisesRegex(RuntimeError, "cancel"):
            with graph:
                raise RuntimeError("cancel")
        self.assertTrue(graph.closed)
        self.assertFalse(graph.validated)
        with self.assertRaises(ValueError):
            graph.finish()
        self.path.write_bytes(self.path.read_bytes()[:-1])
        graph = fvs.PairwiseFileTopK(self.path, 2, block_rows=1)
        with self.assertRaises(ValueError):
            next(graph)
        with self.assertRaises(StopIteration):
            next(graph)
        self.assertFalse(graph.validated)
