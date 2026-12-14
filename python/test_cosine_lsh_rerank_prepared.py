"""Resident ANN reranking accepts cached angular and target query indexes."""

from concurrent.futures import ThreadPoolExecutor
import struct
import unittest

import fast_vector_similarity as fvs


MEASURES = (
    "cosine_similarity", "pearson_correlation", "spearman_rho", "kendall_tau",
    "hoeffding_d", "normalized_mutual_information", "jensen_shannon_dependency_measure",
    "distance_correlation", "approximate_distance_correlation",
)


def fixture(count=16, dimensions=13):
    rows = [[float((i * j * j + 7 * j + 13 * i) % 37 - 18)
             for j in range(dimensions)] for i in range(count)]
    rows[2] = rows[0][:]
    rows[5] = [0.] * dimensions
    return rows


def bits(rows):
    return [[(index, struct.pack("<d", score)) for index, score in row] for row in rows]


class PreparedResidentRerankingTests(unittest.TestCase):
    def setUp(self):
        self.rows = fixture()
        self.angular = fvs.CosineLshIndex(fvs.CosineIndex(self.rows), tables=3, bits=3, seed=17)

    def test_every_measure_matches_raw_reranking_and_reuses_saved_preparation(self):
        queries = [self.rows[i] for i in (0, 5, 8, 2)]
        angular_queries = fvs.SimilarityIndex.from_bytes(fvs.CosineIndex(queries).to_bytes())
        selection = fvs.CandidateSelection([0, 2, 3, 5, 8, 11], corpus_size=len(self.rows))
        for measure in MEASURES:
            target = fvs.SimilarityIndex(self.rows, measure)
            scoring_queries = fvs.SimilarityIndex.from_bytes(
                fvs.SimilarityIndex(queries, measure).to_bytes())
            before = scoring_queries.to_bytes()
            for probes in (1, 8):
                options = dict(probes_per_table=probes, seed=23, min_score=0.0,
                               candidate_indices=selection, exclude_index=3,
                               exclude_indices=[0, None, 8, 2])
                for k in (0, 1, 4, 99):
                    with self.subTest(measure=measure, probes=probes, k=k):
                        expected = self.angular.top_k_reranked_many(queries, target, k, **options)
                        result = self.angular.top_k_reranked_index(
                            angular_queries, scoring_queries, target, k, **options)
                        self.assertEqual(bits(result), bits(expected))
            self.assertEqual(scoring_queries.to_bytes(), before)

    def test_independent_query_views_and_mixed_metadata_match_the_shortlist_oracle(self):
        angular_queries = fvs.CosineIndex([self.rows[i] for i in (0, 7, 5, 4)])
        scoring_rows = [self.rows[i] for i in (9, 3, 1, 6)]
        allowed = [[0, 2, 3, 8, 11], None, None, []]
        excluded = [0, 7, None, None]
        for measure in MEASURES:
            target = fvs.SimilarityIndex(self.rows, measure)
            scoring_queries = fvs.SimilarityIndex(scoring_rows, measure)
            for probes in (1, 8):
                retrieved = self.angular.candidates_index(angular_queries, probes_per_table=probes)
                selected = []
                for row, shortlist in enumerate(retrieved):
                    ids = set(shortlist.indices)
                    if allowed[row] is not None:
                        ids.intersection_update(allowed[row])
                    ids.discard(2)
                    ids.discard(excluded[row])
                    selected.append(sorted(ids))
                expected = target.top_k_index(scoring_queries, 5, seed=101,
                                              candidate_indices_by_query=selected, min_score=0.0)
                result = self.angular.top_k_reranked_index(
                    angular_queries, scoring_queries, target, 5, probes_per_table=probes,
                    seed=101, min_score=0.0, candidate_indices_by_query=allowed,
                    exclude_index=2, exclude_indices=excluded)
                self.assertEqual(bits(result), bits(expected), measure)
                self.assertEqual(result[2:], [[], []])

    def test_sampled_scores_keep_original_ids_when_query_batches_are_reordered(self):
        rows = fixture(9, 1031)
        angular = fvs.CosineLshIndex(fvs.CosineIndex(rows), tables=2, bits=2, seed=8)
        queries = [rows[i] for i in (2, 7, 5)]
        angular_queries = fvs.CosineIndex(queries)
        allowed = [1, 3, 4, 5, 6, 8]
        for measure in ("approximate_distance_correlation", "jensen_shannon_dependency_measure"):
            target = fvs.SimilarityIndex(rows, measure)
            scoring_queries = fvs.SimilarityIndex.from_bytes(
                fvs.SimilarityIndex(queries, measure).to_bytes())
            for seed in (17, 83):
                options = dict(probes_per_table=4, seed=seed, exclude_index=4,
                               candidate_indices=allowed, min_score=0.0)
                expected = angular.top_k_reranked_many(queries, target, 4, **options)
                actual = angular.top_k_reranked_index(
                    angular_queries, scoring_queries, target, 4, **options)
                self.assertEqual(bits(actual), bits(expected))
                for row in (2, 0, 1):
                    single = angular.top_k_reranked_index(
                        fvs.CosineIndex([queries[row]]), fvs.SimilarityIndex([queries[row]], measure),
                        target, 4, **options)
                    self.assertEqual(bits(single), bits([expected[row]]))

    def test_cached_cosine_inputs_defaults_and_concurrent_searches(self):
        queries = [self.rows[i] for i in (0, 8, 4, 5, 7)]
        cosine_queries = fvs.CosineIndex(queries)
        cosine_target = fvs.CosineIndex(self.rows)
        self.assertEqual(self.angular.top_k_reranked_index(
            cosine_queries, cosine_queries, cosine_target, probes_per_table=8),
            self.angular.top_k_many(queries, probes_per_table=8))
        target = fvs.SimilarityIndex(self.rows, "normalized_mutual_information")
        scoring_queries = fvs.SimilarityIndex(queries, "normalized_mutual_information")
        expected = self.angular.top_k_reranked_many(queries, target, 4, probes_per_table=8)
        restored = fvs.CosineLshIndex.from_bytes(self.angular.to_bytes())
        with ThreadPoolExecutor(max_workers=3) as workers:
            pending = [workers.submit(restored.top_k_reranked_index,
                                      cosine_queries, scoring_queries, target, 4,
                                      probes_per_table=8) for _ in range(6)]
            self.assertTrue(all(bits(result.result()) == bits(expected) for result in pending))

    def test_empty_queries_still_reject_invalid_schemas_filters_and_argument_types(self):
        angular_queries = fvs.CosineIndex([], dimensions=13)
        scoring_queries = fvs.SimilarityIndex([], "spearman_rho", dimensions=13)
        target = fvs.SimilarityIndex(self.rows, "spearman_rho")
        self.assertEqual(self.angular.top_k_reranked_index(
            angular_queries, scoring_queries, target, 0), [])
        self.assertEqual(self.angular.top_k_reranked_index(
            angular_queries, scoring_queries, target, 0, candidate_indices_by_query=[]), [])
        bad_schemas = (
            (scoring_queries, scoring_queries, target),
            (fvs.CosineIndex([], dimensions=12), scoring_queries, target),
            (angular_queries, fvs.SimilarityIndex([], "spearman_rho", dimensions=12), target),
            (angular_queries, angular_queries, target),
            (angular_queries, fvs.SimilarityIndex([self.rows[0]], "spearman_rho"), target),
            (angular_queries, scoring_queries, fvs.SimilarityIndex(self.rows[:-1], "spearman_rho")),
            (angular_queries, scoring_queries,
             fvs.SimilarityIndex([row[:-1] for row in self.rows], "spearman_rho")),
        )
        for args in bad_schemas:
            with self.assertRaises(ValueError):
                self.angular.top_k_reranked_index(*args, 0)
        for options in (dict(probes_per_table=0), dict(probes_per_table=9),
                        dict(candidate_indices=[len(self.rows)]), dict(candidate_indices=[-1]),
                        dict(candidate_indices_by_query=[[]]), dict(exclude_indices=[None]),
                        dict(exclude_index=len(self.rows)), dict(min_score=float("nan")),
                        dict(candidate_indices=[], candidate_indices_by_query=[]),
                        dict(seed=True), dict(seed=-1), dict(k=True), dict(k=-1)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.angular.top_k_reranked_index(
                    angular_queries, scoring_queries, target, **{"k": 0, **options})
        for args in (([], scoring_queries, target), (angular_queries, [], target),
                     (angular_queries, scoring_queries, [])):
            with self.assertRaises(TypeError):
                self.angular.top_k_reranked_index(*args)


if __name__ == "__main__":
    unittest.main()
