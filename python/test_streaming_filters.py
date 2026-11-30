"""Streaming filters must run before truncation and preserve global RNG streams."""

import json
import math
import unittest

import fast_vector_similarity as fvs

try:
    import numpy as np
except ImportError:
    np = None


MEASURES = [
    "spearman_rho", "kendall_tau", "approximate_distance_correlation",
    "jensen_shannon_dependency_measure", "hoeffding_d",
    "normalized_mutual_information", "cosine_similarity", "distance_correlation",
]


def full_scores(query, rows, measure, seed=42):
    params = dict(query=query, candidates=rows, similarity_measure=measure, seed=seed)
    return json.loads(fvs.py_compute_batch_similarity_stats(json.dumps(params)))["scores"]


def ranked(scores, eligible, threshold, k):
    return sorted(
        [(row, score) for row, score in enumerate(scores)
         if eligible[row] and score is not None and math.isfinite(score) and score >= threshold],
        key=lambda hit: (-hit[1], hit[0]),
    )[:k]


class StreamingFilterTests(unittest.TestCase):
    def test_all_metrics_match_full_score_filtering_across_block_boundaries(self):
        query = [float((i * i + 5 * i) % 19) for i in range(31)]
        rows = [[float((i * i + (row + 2) * i + 3 * row) % 31) for i in range(31)]
                for row in range(11)]
        eligible = [row % 3 != 1 and row != 6 for row in range(11)]
        for measure in MEASURES:
            scores = full_scores(query, rows, measure)
            for sizes in [[11], [1] * 11, [0, 2, 0, 5, 4, 0]]:
                for k in [0, 1, 5, 20]:
                    with self.subTest(measure=measure, sizes=sizes, k=k):
                        stream = fvs.StreamingTopK(query, k, measure, seed=42)
                        start = 0
                        for size in sizes:
                            end = start + size
                            indices = [row - start for row in reversed(range(start, end))
                                       if row % 3 != 1]
                            # Exercise immutable selections and duplicate sequences.
                            if start % 2 == 0:
                                indices = fvs.CandidateSelection(indices, corpus_size=size)
                            else:
                                indices += indices
                            stream.add_block(
                                rows[start:end], candidate_indices=indices,
                                exclude_index=6 - start if start <= 6 < end else None,
                                min_score=0.0,
                            )
                            self.assertEqual(stream.rows_seen, end)
                            self.assertEqual(stream.matches(), ranked(scores[:end], eligible, 0.0, k))
                            start = end

    def test_ineligible_top_hits_never_displace_eligible_rows(self):
        stream = fvs.StreamingTopK([1.0, 0.0], 2)
        rows = [[1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]
        stream.add_block(rows, candidate_indices=[2, 3], min_score=0.0)
        self.assertEqual(stream.matches(), [(2, 0.0)])
        stream.add_block(rows, candidate_indices=[])
        self.assertEqual(stream.rows_seen, 8)
        stream.add_block(rows, exclude_index=0, min_score=1.0)
        self.assertEqual(stream.matches(), [(9, 1.0), (2, 0.0)])
        self.assertEqual(stream.rows_seen, 12)

    def test_invalid_filters_leave_results_and_global_row_count_unchanged(self):
        rows = [[1.0, 0.0], [0.0, 1.0]]
        bad_filters = [
            dict(candidate_indices=[2]), dict(candidate_indices=[-1]),
            dict(candidate_indices=[True]), dict(candidate_indices=[0.5]),
            dict(candidate_indices=[[0]]), dict(candidate_indices="0"),
            dict(candidate_indices=fvs.CandidateSelection([0], corpus_size=3)),
            dict(exclude_index=2), dict(exclude_index=-1), dict(exclude_index=True),
            dict(exclude_index=0.5), dict(min_score=math.nan), dict(min_score=math.inf),
            dict(min_score=True), dict(min_score=1 + 0j),
            dict(candidate_indices=[], min_score=math.nan),
        ]
        for query, k in [([1.0, 0.0], 3), ([1.0, 0.0], 0), ([0.0, 0.0], 3)]:
            stream = fvs.StreamingTopK(query, k)
            stream.add_block(rows)
            before = stream.matches()
            for options in bad_filters:
                with self.subTest(query=query, k=k, options=options):
                    with self.assertRaises(ValueError):
                        stream.add_block(rows, **options)
                    self.assertEqual(stream.rows_seen, 2)
                    self.assertEqual(stream.matches(), before)
            with self.assertRaises(ValueError):
                stream.add_block([], exclude_index=0)
            self.assertEqual(stream.rows_seen, 2)
            # No-op selection must not bypass Python's full coordinate validation.
            with self.assertRaises(ValueError):
                stream.add_block([[math.nan, 0.0]], candidate_indices=[])
            self.assertEqual(stream.rows_seen, 2)
            stream.add_block(rows)
            self.assertEqual(stream.rows_seen, 4)

    def test_sampled_distance_filtering_keeps_original_global_row_seeds(self):
        query = [float((i * i + 7 * i) % 41) for i in range(1013)]
        rows = [[float((i * i + (row + 3) * i + 5 * row) % 47) for i in range(1013)]
                for row in range(5)]
        eligible = [False, True, False, True, True]
        for measure in ["approximate_distance_correlation", "jensen_shannon_dependency_measure"]:
            scores = full_scores(query, rows, measure)
            stream = fvs.StreamingTopK(query, 5, measure, seed=42)
            stream.add_block(rows[:2], candidate_indices=[1])
            stream.add_block(rows[2:], candidate_indices=[2, 1])
            self.assertEqual(stream.matches(), ranked(scores, eligible, -2.0, 5))

    @unittest.skipIf(np is None, "NumPy is optional")
    def test_numpy_block_layouts_and_selection_validation(self):
        query = np.array([1.0, 2.0, -1.0, 3.0])
        rows = np.array([[1.0, 2.0, -1.0, 3.0], [2.0, 4.0, -2.0, 6.0],
                         [-1.0, -2.0, 1.0, -3.0], [1.0, 0.0, 1.0, 0.0]])
        expected = ranked(full_scores(query.tolist(), rows.tolist(), "cosine_similarity"),
                          [False, True, False, True], -2.0, 2)
        padded = np.zeros((8, 8))
        padded[::2, ::2] = rows
        for block in [rows, np.asfortranarray(rows), padded[::2, ::2],
                      rows[::-1, ::-1].copy()[::-1, ::-1]]:
            stream = fvs.StreamingTopK(query, 2)
            stream.add_block(block, candidate_indices=np.array([3, 1], dtype=np.int64))
            self.assertEqual(stream.matches(), expected)
            for bad in [np.array([True]), np.array([0.5]), np.array([[0]])]:
                with self.assertRaises(ValueError):
                    stream.add_block(block, candidate_indices=bad)
                self.assertEqual(stream.rows_seen, 4)


if __name__ == "__main__":
    unittest.main()
