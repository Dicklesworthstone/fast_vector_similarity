"""Bucket-union top-k keeps the public materialized-shortlist results exactly."""

import unittest

import fast_vector_similarity as fvs


class BoundedCosineLshTopKTests(unittest.TestCase):
    def assert_same_bits(self, actual, expected):
        self.assertEqual([(row, score.hex()) for row, score in actual],
                         [(row, score.hex()) for row, score in expected])

    def test_large_duplicate_buckets_keep_unique_ties_and_both_exclusions(self):
        count, positive = 4099, 3073
        rows = [[1.0]] * positive + [[-1.0]] * (count - positive)
        exact = fvs.CosineIndex(rows)
        lookup = fvs.CosineLshIndex(exact, tables=16, bits=1, seed=77)
        prepared = fvs.CosineIndex([[1.0], [-1.0], [0.0]])
        for probes in (1, 2):
            shortlist = lookup.candidates([1.0], probes_per_table=probes).indices
            self.assertEqual(shortlist, list(range(positive if probes == 1 else count)))
            self.assertEqual(lookup.top_k([1.0], 7, probes_per_table=probes,
                                         min_score=1.0, exclude_index=0),
                             [(row, 1.0) for row in range(1, 8)])
            allowed = [0, 3, positive - 1, positive, count - 1]
            options = dict(k=7, probes_per_table=probes, min_score=1.0,
                           candidate_indices=allowed, exclude_index=0,
                           exclude_indices=[3, positive, None])
            expected = [[(positive - 1, 1.0)], [(count - 1, 1.0)], []]
            self.assertEqual(lookup.top_k_many([[1.0], [-1.0], [0.0]], **options), expected)
            self.assertEqual(lookup.top_k_index(prepared, **options), expected)
            batches = lookup.pairwise_top_k_batches(
                7, probes_per_table=probes, min_score=1.0, batch_rows=2, start_row=0, stop_row=3)
            graph = [neighbors for _, batch in batches for neighbors in batch]
            for row, neighbors in enumerate(graph):
                self.assertEqual(neighbors, [(i, 1.0) for i in range(8) if i != row][:7])

    def test_probes_filters_prepared_queries_and_graphs_match_materialized_oracles(self):
        rows = [[float((r * 17 + c*c + r*c*3) % 43 - 21) for c in range(11)]
                for r in range(79)]
        rows += [rows[4], rows[4], [0.0] * 11]
        exact = fvs.CosineIndex(rows)
        lookup = fvs.CosineLshIndex(exact, tables=8, bits=5, seed=93)
        lookup = fvs.CosineLshIndex.from_bytes(lookup.to_bytes())
        queries = [rows[i] for i in (4, 30, 81, 79)]
        prepared = fvs.CosineIndex(queries)
        filters = [[0, 4, 17, 70, 79, 80], None, [], [4, 70, 79, 80]]
        exclusions = [79, None, None, 0]
        for probes in (1, 5, 32):
            for k in (0, 7, 1000):
                expected = []
                for query, allowed, excluded in zip(queries, filters, exclusions):
                    ids = set(lookup.candidates(query, probes_per_table=probes).indices)
                    if allowed is not None:
                        ids.intersection_update(allowed)
                    ids.difference_update((4, excluded))
                    expected.append(exact.top_k(
                        query, k, candidate_indices=sorted(ids), min_score=-0.25))
                options = dict(k=k, probes_per_table=probes, min_score=-0.25,
                               candidate_indices_by_query=filters, exclude_index=4,
                               exclude_indices=exclusions)
                for actual in (lookup.top_k_many(queries, **options),
                               lookup.top_k_index(prepared, **options)):
                    for actual_row, expected_row in zip(actual, expected):
                        self.assert_same_bits(actual_row, expected_row)

            retrieved = [set(ids.indices) for ids in lookup.candidates_many(
                rows, probes_per_table=probes)]
            complete = exact.pairwise_top_k(len(rows), min_score=0.0)
            expected = [[item for item in neighbors if item[0] in retrieved[row]][:9]
                        for row, neighbors in enumerate(complete)]
            actual = lookup.pairwise_top_k(9, probes_per_table=probes, min_score=0.0)
            for actual_row, expected_row in zip(actual, expected):
                self.assert_same_bits(actual_row, expected_row)
            self.assertTrue(all(row != neighbor for row, neighbors in enumerate(actual)
                                for neighbor, _ in neighbors))

    def test_zero_work_paths_still_validate_and_undefined_queries_return_empty(self):
        for exact in (fvs.CosineIndex([], dimensions=3), fvs.CosineIndex([[0.0] * 3] * 3)):
            lookup = fvs.CosineLshIndex(exact, tables=4, bits=3, seed=17)
            query = [1.0, 0.0, 0.0]
            prepared = fvs.CosineIndex([query])
            for k in (0, 7):
                self.assertEqual(lookup.top_k(query, k), [])
                self.assertEqual(lookup.top_k_many([query], k), [[]])
                self.assertEqual(lookup.top_k_index(prepared, k), [[]])
                for options in (dict(probes_per_table=0), dict(min_score=float("nan")),
                                dict(candidate_indices=[len(exact)])):
                    with self.assertRaises(ValueError):
                        lookup.top_k(query, k, **options)
                with self.assertRaises(ValueError):
                    lookup.top_k_index(prepared, k, exclude_indices=[])
        lookup = fvs.CosineLshIndex(fvs.CosineIndex([[1.0, 0.0, 0.0]]), bits=2)
        self.assertEqual(lookup.top_k([0.0, 0.0, 0.0], 7), [])
        self.assertEqual(lookup.top_k([1.0, 0.0, 0.0], 7, candidate_indices=[]), [])


if __name__ == "__main__":
    unittest.main()
