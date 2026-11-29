"""Prepared histogram search preserves scalar arithmetic and seeded row streams."""

import json
import math
import struct
import sys
import unittest

import fast_vector_similarity as fvs

try:
    import numpy as np
except ImportError:
    np = None


MEASURES = ("normalized_mutual_information", "jensen_shannon_dependency_measure")


def batch(query, rows, measure, seed):
    return json.loads(fvs.py_compute_batch_similarity_stats(json.dumps(dict(
        query=query, candidates=rows, similarity_measure=measure, seed=seed))))["scores"]


def scalar(query, row, measure, seed):
    return json.loads(fvs.py_compute_vector_similarity_stats(json.dumps(dict(
        vector_1=query, vector_2=row, similarity_measure=measure, seed=seed))))[measure]


def row_seed(seed, row):
    # Batch streams intentionally use original corpus row IDs. Reconstruct the
    # existing scalar-call seed independently in Python for cross-API parity.
    mask = (1 << 64) - 1

    def mix(value):
        value = ((value ^ (value >> 30)) * 0xbf58476d1ce4e5b9) & mask
        value = ((value ^ (value >> 27)) * 0x94d049bb133111eb) & mask
        return value ^ (value >> 31)

    return mix(mix(seed ^ 0x42415443485f524f) ^ ((row + 0x9e3779b97f4a7c15) & mask))


def ranked(scores, k, allowed, excluded=(), minimum=None):
    return sorted(((i, scores[i]) for i in set(allowed)
                   if i not in excluded and scores[i] is not None and math.isfinite(scores[i])
                   and (minimum is None or scores[i] >= minimum)),
                  key=lambda hit: (-hit[1], hit[0]))[:k]


class PreparedHistogramTests(unittest.TestCase):
    def assert_bits(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for result, reference in zip(actual, expected):
            if reference is None or math.isnan(reference):
                self.assertTrue(result is None or math.isnan(result))
            else:
                self.assertEqual(float(result).hex(), float(reference).hex())

    def assert_matches(self, actual, expected):
        self.assertEqual([i for i, _ in actual], [i for i, _ in expected])
        self.assert_bits([score for _, score in actual], [score for _, score in expected])

    def test_scalar_raw_and_compact_scores_are_bit_identical(self):
        rows = [[float((i * (j + 3) + i * i + j * 7) % 61)
                 for i in range(137)] for j in range(7)]
        queries = [rows[2], [float((i * 13 + i * i) % 43) for i in range(137)]]
        for measure in MEASURES:
            index = fvs.SimilarityIndex(rows, measure)
            for seed in (0, 918, 2**64 - 1):
                references = []
                for query in queries:
                    reference = batch(query, rows, measure, seed)
                    references.append(reference)
                    self.assert_bits(index.scores(query, seed=seed), reference)
                    self.assert_bits([scalar(query, row, measure, row_seed(seed, i))
                                      for i, row in enumerate(rows)], reference)
                for actual, reference in zip(index.scores_many(queries, seed=seed), references):
                    self.assert_bits(actual, reference)

    def test_cached_rows_own_the_snapshot_and_replay_fresh_shuffle_baselines(self):
        original = [[float((i * (j + 5) + i * i) % 29)
                     for i in range(97)] for j in range(5)]
        query = [float((i * 11 + i // 3) % 31) for i in range(97)]
        for measure in MEASURES:
            mutable = [row[:] for row in original]
            index = fvs.SimilarityIndex(mutable, measure)
            mutable[0][:] = [math.nan] * len(query)
            mutable[1] = []
            mutable.append(query)
            self.assertEqual(len(index), 5)
            self.assertEqual(index.dimensions, len(query))
            for seed in (17, 93, 0, 17):
                self.assert_bits(index.scores(query, seed=seed),
                                 batch(query, original, measure, seed))

    def test_filtered_many_search_keeps_original_rows_and_observed_thresholds(self):
        rows = [[float((i * (j + 3) + i * i + j * 11) % 47)
                 for i in range(113)] for j in range(8)]
        queries = [rows[6], rows[2], rows[0]]
        allowed = [7, 6, 2, 0, 6, 4]
        excluded = [6, 2, 0]
        selection = fvs.CandidateSelection(allowed, corpus_size=len(rows))
        for measure in MEASURES:
            index = fvs.SimilarityIndex(rows, measure)
            scores = [batch(query, rows, measure, 199) for query in queries]
            minimum = scores[0][4]
            expected = [ranked(values, 3, allowed, (7, excluded[i]), minimum)
                        for i, values in enumerate(scores)]
            options = dict(seed=199, candidate_indices=selection,
                           exclude_index=7, min_score=minimum)
            actual = index.top_k_many(queries, 3, exclude_indices=excluded, **options)
            for result, reference in zip(actual, expected):
                self.assert_matches(result, reference)
            self.assert_matches(index.top_k(queries[0], 8, seed=199,
                                            candidate_indices=selection, exclude_index=6,
                                            min_score=minimum),
                                ranked(scores[0], 8, allowed, (6,), minimum))
            reordered = index.top_k_many(queries[::-1], 3,
                                         exclude_indices=excluded[::-1], **options)
            for result, reference in zip(reordered, expected[::-1]):
                self.assert_matches(result, reference)

    def test_empty_and_constant_histograms_keep_metric_specific_conventions(self):
        constant = [sys.float_info.max] * 4
        varying = [0.0, 0.0, 1.0, 1.0]
        for measure in MEASURES:
            index = fvs.SimilarityIndex([constant, varying, [-0.0] * 4], measure)
            expected = [None, 0.0, None] if measure == MEASURES[0] else [0.0] * 3
            self.assert_bits(index.scores(constant, seed=9), expected)
            self.assert_matches(index.top_k(constant, 9, seed=9, min_score=0.0),
                                ranked(expected, 9, range(3), minimum=0.0))
            empty = fvs.SimilarityIndex([], measure, dimensions=4)
            self.assertEqual(empty.scores(constant, seed=9), [])
            self.assertEqual(empty.scores_many([constant, varying], seed=9), [[], []])
            no_coordinates = fvs.SimilarityIndex([[], []], measure)
            self.assert_bits(no_coordinates.scores([], seed=9), [None, None])
            self.assertEqual(no_coordinates.top_k_many([[], []], 3, seed=9,
                                                       exclude_indices=[0, 1]), [[], []])


@unittest.skipIf(np is None, "NumPy is optional")
class NumpyPreparedHistogramTests(unittest.TestCase):
    assert_bits = PreparedHistogramTests.assert_bits

    def test_numpy_bin_boundaries_logical_layouts_and_snapshot_ownership(self):
        boundaries = [0.0, -0.0, 1.0]
        for i in range(1, 20):
            boundary = i / 20.0
            boundaries.extend([math.nextafter(boundary, 0.0), boundary,
                               math.nextafter(boundary, 1.0)])
        values = np.array(boundaries)
        rows = np.array([values, values[::-1], np.roll(values, 7), np.zeros(len(values))])
        queries = np.array([values, np.roll(values, 11)])
        for measure in MEASURES:
            padded = np.full((rows.shape[0] * 2, rows.shape[1] * 2), np.nan)
            padded[::2, ::2] = rows
            layouts = [np.asfortranarray(rows), padded[::2, ::2],
                       rows[::-1, ::-1].copy()[::-1, ::-1], rows.astype('>f8'),
                       rows.astype(np.float32)]
            for corpus in layouts:
                # Compute references from the represented coordinates, including
                # float32 rounding, rather than the original float64 values.
                represented = corpus.tolist()
                index = fvs.SimilarityIndex(corpus, measure)
                for query_layout in (np.asfortranarray(queries),
                                     queries[::-1, ::-1].copy()[::-1, ::-1]):
                    expected = [batch(query.tolist(), represented, measure, 477)
                                for query in query_layout]
                    for actual, reference in zip(index.scores_many(query_layout, seed=477), expected):
                        self.assert_bits(actual, reference)
                before = index.scores(queries[0], seed=477)
                corpus[...] = -5.0
                self.assert_bits(index.scores(queries[0], seed=477), before)

    def test_extreme_subnormal_and_adjacent_large_ranges_match_raw_json(self):
        large_bits = struct.unpack('>Q', struct.pack('>d', 1e300))[0]
        from_bits = lambda value: struct.unpack('>d', struct.pack('>Q', value))[0]
        fixtures = [
            [i * math.ulp(0.0) for i in range(71)],
            [from_bits(large_bits + i) for i in range(71)],
            [-sys.float_info.max, -sys.float_info.max / 2, -1.0, -0.0, 0.0,
             1.0, sys.float_info.max / 2, sys.float_info.max],
        ]
        for values in fixtures:
            rows = np.array([values, values[::-1], np.roll(values, 3), [values[0]] * len(values)])
            queries = rows[:3, ::-1]
            for measure in MEASURES:
                index = fvs.SimilarityIndex(np.asfortranarray(rows), measure)
                for query in queries:
                    self.assert_bits(index.scores(query, seed=19),
                                     batch(query.tolist(), rows.tolist(), measure, 19))


if __name__ == "__main__":
    unittest.main()
