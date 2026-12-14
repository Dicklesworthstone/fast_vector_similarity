"""Prepared angular and scoring queries compose with saved ANN reranking."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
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
    rows[5] = [0.0] * dimensions
    return rows


class PreparedFileRerankingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.folder = Path(self.directory.name)
        self.rows = fixture()
        self.angular_path = self.folder / "angular.fvslsh"
        self.target_path = self.folder / "scoring.fvs"
        fvs.CosineLshIndex(fvs.CosineIndex(self.rows), tables=3, bits=3, seed=17).save(
            self.angular_path)
        self.disk = fvs.CosineLshFileIndex(self.angular_path)
        self.addCleanup(self.disk.close)

    def test_every_metric_reuses_saved_prepared_queries(self):
        queries = [self.rows[i] for i in (0, 5, 8, 2)]
        angular_path = self.folder / "angular-queries.fvs"
        fvs.CosineIndex(queries).save(angular_path)
        angular_queries = fvs.SimilarityIndex.load(angular_path)
        selection = fvs.CandidateSelection([0, 2, 3, 5, 8, 11], corpus_size=len(self.rows))
        for measure in MEASURES:
            with self.subTest(measure=measure):
                target = fvs.SimilarityIndex(self.rows, measure)
                target.save(self.target_path)
                query_path = self.folder / "scoring-queries.fvs"
                fvs.SimilarityIndex(queries, measure).save(query_path)
                scoring_queries = fvs.SimilarityIndex.load(query_path)
                before = scoring_queries.to_bytes()
                for probes in (1, 8):
                    options = dict(probes_per_table=probes, seed=23, min_score=0.0,
                                   candidate_indices=selection, exclude_index=3,
                                   exclude_indices=[0, None, 8, 2])
                    expected = self.disk.top_k_reranked_many(queries, target, 4, **options)
                    self.assertEqual(self.disk.top_k_reranked_index(
                        angular_queries, scoring_queries, target, 4, **options), expected)
                    for chunk_rows in (1, 5, 99):
                        self.assertEqual(self.disk.top_k_reranked_file_index(
                            angular_queries, scoring_queries, self.target_path, 4,
                            chunk_rows=chunk_rows, **options), expected)
                self.assertEqual(scoring_queries.to_bytes(), before)

    def test_distinct_query_views_use_the_supplied_scoring_preparation(self):
        angular_queries = fvs.CosineIndex([self.rows[i] for i in (0, 7, 5, 4)])
        scoring_rows = [self.rows[i] for i in (9, 3, 1, 6)]
        allowed = [[0, 2, 3, 8, 11], None, None, []]
        excluded = [0, 7, None, None]
        for measure in MEASURES:
            target = fvs.SimilarityIndex(self.rows, measure)
            scoring_queries = fvs.SimilarityIndex(scoring_rows, measure)
            target.save(self.target_path)
            for probes in (1, 8):
                with self.subTest(measure=measure, probes=probes):
                    shortlists = self.disk.candidates_index(
                        angular_queries, probes_per_table=probes)
                    selected = []
                    for row, shortlist in enumerate(shortlists):
                        ids = set(shortlist.indices)
                        if allowed[row] is not None:
                            ids.intersection_update(allowed[row])
                        ids.discard(2)
                        ids.discard(excluded[row])
                        selected.append(sorted(ids))
                    expected = target.top_k_index(
                        scoring_queries, 5, seed=101, candidate_indices_by_query=selected,
                        min_score=0.0)
                    options = dict(probes_per_table=probes, seed=101, min_score=0.0,
                                   candidate_indices_by_query=allowed,
                                   exclude_index=2, exclude_indices=excluded)
                    self.assertEqual(self.disk.top_k_reranked_index(
                        angular_queries, scoring_queries, target, 5, **options), expected)
                    self.assertEqual(self.disk.top_k_reranked_file_index(
                        angular_queries, scoring_queries, self.target_path, 5,
                        chunk_rows=3, **options), expected)
                    self.assertEqual(expected[2:], [[], []])

    def test_above_cap_sampling_preserves_global_candidate_seeds(self):
        rows = fixture(9, 1031)
        angular_path = self.folder / "large-angular.fvslsh"
        fvs.CosineLshIndex(fvs.CosineIndex(rows), tables=2, bits=2, seed=8).save(angular_path)
        queries = [rows[i] for i in (2, 7, 5)]
        angular_queries = fvs.CosineIndex(queries)
        for measure in ("approximate_distance_correlation", "jensen_shannon_dependency_measure"):
            target = fvs.SimilarityIndex(rows, measure)
            scoring_queries = fvs.SimilarityIndex.from_bytes(
                fvs.SimilarityIndex(queries, measure).to_bytes())
            target.save(self.target_path)
            with fvs.CosineLshFileIndex(angular_path) as disk:
                for seed in (17, 83):
                    options = dict(probes_per_table=4, seed=seed, exclude_index=4,
                                   exclude_indices=[3, 0, None], min_score=0.0,
                                   candidate_indices_by_query=[[1, 3, 4, 5, 6], None, []])
                    expected = disk.top_k_reranked_many(queries, target, 4, **options)
                    self.assertEqual(disk.top_k_reranked_index(
                        angular_queries, scoring_queries, target, 4, **options), expected)
                    for chunk_rows in (1, 4):
                        self.assertEqual(disk.top_k_reranked_file_index(
                            angular_queries, scoring_queries, self.target_path, 4,
                            chunk_rows=chunk_rows, **options), expected)

    def test_reader_chunks_and_concurrent_searches_retain_cached_representations(self):
        queries = [self.rows[i] for i in (0, 8, 4, 5, 7)]
        angular_path = self.folder / "angular-queries.fvs"
        scoring_path = self.folder / "scoring-queries.fvs"
        fvs.CosineIndex(queries).save(angular_path)
        fvs.SimilarityIndex(queries, "normalized_mutual_information").save(scoring_path)
        target = fvs.SimilarityIndex(self.rows, "normalized_mutual_information")
        target.save(self.target_path)
        expected = self.disk.top_k_reranked_many(queries, target, 4, probes_per_table=8)
        with fvs.SimilarityIndexReader(angular_path, 2) as angular_reader:
            with fvs.SimilarityIndexReader(scoring_path, 2) as scoring_reader:
                pairs = list(zip(angular_reader, scoring_reader))
        for (offset, angular_queries), (scoring_offset, scoring_queries) in pairs:
            self.assertEqual(offset, scoring_offset)
            wanted = expected[offset:offset + len(angular_queries)]
            with ThreadPoolExecutor(max_workers=2) as workers:
                memory = workers.submit(self.disk.top_k_reranked_index,
                                        angular_queries, scoring_queries, target, 4,
                                        probes_per_table=8)
                saved = workers.submit(self.disk.top_k_reranked_file_index,
                                       angular_queries, scoring_queries, self.target_path, 4,
                                       probes_per_table=8, chunk_rows=2)
                self.assertEqual(memory.result(), wanted)
                self.assertEqual(saved.result(), wanted)
        cosine_target = fvs.CosineIndex(self.rows)
        cosine_queries = fvs.CosineIndex(queries)
        self.assertEqual(self.disk.top_k_reranked_index(
            cosine_queries, cosine_queries, cosine_target, probes_per_table=8),
            self.disk.top_k_many(queries, probes_per_table=8))

    def test_empty_requests_still_validate_schemas_and_filters(self):
        angular = fvs.CosineIndex([], dimensions=13)
        scoring = fvs.SimilarityIndex([], "spearman_rho", dimensions=13)
        target = fvs.SimilarityIndex(self.rows, "spearman_rho")
        target.save(self.target_path)
        self.assertEqual(self.disk.top_k_reranked_index(angular, scoring, target, 0), [])
        self.assertEqual(self.disk.top_k_reranked_file_index(
            angular, scoring, self.target_path, 0, candidate_indices_by_query=[]), [])
        invalid_schemas = (
            (scoring, scoring, target),
            (fvs.CosineIndex([], dimensions=12), scoring, target),
            (angular, fvs.SimilarityIndex([], "spearman_rho", dimensions=12), target),
            (angular, fvs.CosineIndex([], dimensions=13), target),
            (angular, fvs.SimilarityIndex([self.rows[0]], "spearman_rho"), target),
            (angular, scoring, fvs.SimilarityIndex(self.rows[:-1], "spearman_rho")),
            (angular, scoring, fvs.SimilarityIndex([row[:-1] for row in self.rows], "spearman_rho")),
        )
        for angular_queries, scoring_queries, scoring_index in invalid_schemas:
            with self.subTest(schema=(angular_queries, scoring_queries, scoring_index)):
                with self.assertRaises(ValueError):
                    self.disk.top_k_reranked_index(angular_queries, scoring_queries, scoring_index, 0)
                scoring_index.save(self.target_path)
                with self.assertRaises(ValueError):
                    self.disk.top_k_reranked_file_index(
                        angular_queries, scoring_queries, self.target_path, 0)
        target.save(self.target_path)
        for options in (dict(probes_per_table=0), dict(probes_per_table=9),
                        dict(candidate_indices=[len(self.rows)]), dict(candidate_indices=[-1]),
                        dict(candidate_indices_by_query=[[]]), dict(exclude_indices=[None]),
                        dict(exclude_index=len(self.rows)), dict(min_score=float("nan")),
                        dict(candidate_indices=[], candidate_indices_by_query=[]),
                        dict(seed=True), dict(k=True), dict(k=-1)):
            with self.subTest(options=options):
                arguments = {"k": 0, **options}
                with self.assertRaises(ValueError):
                    self.disk.top_k_reranked_index(angular, scoring, target, **arguments)
                with self.assertRaises(ValueError):
                    self.disk.top_k_reranked_file_index(
                        angular, scoring, self.target_path, **arguments)
        for values in (([], scoring, target), (angular, [], target), (angular, scoring, [])):
            with self.assertRaises(TypeError):
                self.disk.top_k_reranked_index(*values)
        with self.assertRaises(ValueError):
            self.disk.top_k_reranked_file_index(angular, scoring, self.target_path, 0, chunk_rows=0)

    def test_unused_scoring_snapshot_is_validated_and_closed_handles_reject_searches(self):
        angular = fvs.CosineIndex([], dimensions=13)
        scoring = fvs.SimilarityIndex([], "pearson_correlation", dimensions=13)
        target = fvs.SimilarityIndex(self.rows, "pearson_correlation")
        with self.assertRaises(FileNotFoundError):
            self.disk.top_k_reranked_file_index(angular, scoring, self.target_path, 0)
        saved = target.to_bytes()
        for damaged in (saved[:-1], saved + b"extra"):
            self.target_path.write_bytes(damaged)
            with self.assertRaises(ValueError):
                self.disk.top_k_reranked_file_index(
                    angular, scoring, self.target_path, 0, chunk_rows=1)
        target.save(self.target_path)
        self.disk.close()
        with self.assertRaises(ValueError):
            self.disk.top_k_reranked_index(angular, scoring, target, 0)
        with self.assertRaises(ValueError):
            self.disk.top_k_reranked_file_index(angular, scoring, self.target_path, 0)


if __name__ == "__main__":
    unittest.main()
