"""Bounded, seekable access to the condensed pairwise stream."""

import math
import unittest

import fast_vector_similarity as fvs


class PairRangeTests(unittest.TestCase):
    def test_random_reads_match_seeded_scores_without_moving_the_cursor(self):
        rows = [[float((j*j + (i+1)*j + i) % 47) for j in range(1013)] for i in range(7)]
        for chunks, condensed in (
            (fvs.pairwise_similarity_chunks, fvs.pairwise_similarity_condensed),
            (fvs.pairwise_distances_chunks, fvs.pairwise_distances_condensed),
        ):
            for measure in ("approximate_distance_correlation", "jensen_shannon_dependency_measure"):
                with self.subTest(mode=chunks.__name__, measure=measure):
                    expected = condensed(rows, measure, seed=42)
                    stream = chunks(rows, measure, seed=42, chunk_size=5)
                    self.assertEqual(next(stream), (0, expected[:5]))
                    for a, b in [(15, 19), (20, 21), (4, 9), (0, 0), (21, 21)]:
                        self.assertEqual(stream.read_range(a, b), expected[a:b])
                    self.assertEqual(stream.offset, 5)
                    self.assertEqual(next(stream), (5, expected[5:10]))

    def test_seek_after_exhaustion_replays_without_an_explicit_seed(self):
        rows = [[(j*j + i*j + i) % 13 for j in range(37)] for i in range(6)]
        stream = fvs.pairwise_similarity_chunks(
            rows, "jensen_shannon_dependency_measure", chunk_size=4)
        expected = [score for _, scores in stream for score in scores]
        stream.seek(stream.total_pairs)
        with self.assertRaises(StopIteration):
            next(stream)
        stream.seek(3)
        self.assertEqual(stream.offset, 3)
        self.assertEqual(next(stream), (3, expected[3:7]))
        stream.seek(0)
        self.assertEqual([score for _, scores in stream for score in scores], expected)

    def test_invalid_offsets_and_oversized_reads_preserve_progress(self):
        stream = fvs.pairwise_similarity_chunks([[0, 0], [1, 0], [0, 1]], chunk_size=2)
        stream.seek(1)
        for a, b in [(-1, 0), (2, 1), (1, 4), (0, 3), (True, 2), (0, 1.5)]:
            with self.subTest(start=a, stop=b), self.assertRaises(ValueError):
                stream.read_range(a, b)
            self.assertEqual(stream.offset, 1)
        for value in [True, 2.5, -1, 4, 2**100]:
            with self.subTest(offset=value), self.assertRaises(ValueError):
                stream.seek(value)
            self.assertEqual(stream.offset, 1)
        values = stream.read_range(0, 2)
        self.assertTrue(all(math.isnan(v) for v in values))
        self.assertEqual(stream.offset, 1)
        empty = fvs.pairwise_distances_chunks([])
        empty.seek(0)
        self.assertEqual(empty.read_range(0, 0), [])
        with self.assertRaises(StopIteration):
            next(empty)


if __name__ == "__main__":
    unittest.main()
