"""Prepared query corpora stream through angular retrieval and target reranking."""

import os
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


def fixture(rows, dimensions=31):
    return [[float((r * 19 + c * c + r * c * 7) % 43 - 21)
             for c in range(dimensions)] for r in range(rows)]


def bits(rows):
    return [[(row, struct.pack("<d", score)) for row, score in matches] for matches in rows]


class CosineLshFileRerankedTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.paths = [Path(self.directory.name) / name for name in (
            "angular_queries.fvs", "scoring_queries.fvs", "candidates.fvslsh", "scoring.fvs",
        )]
        self.rows = fixture(11)
        self.rows[3] = self.rows[1][:]
        self.rows[5] = [0.] * 31
        self.rows[6] = [3.] * 31
        self.raw_queries = fixture(13)
        self.raw_queries[2] = self.rows[1][:]
        self.raw_queries[4] = [0.] * 31
        self.raw_queries[7] = [3.] * 31
        self.angular_queries = fvs.CosineIndex(self.raw_queries)
        self.angular_queries.save(self.paths[0])
        self.angular = fvs.CosineLshIndex(fvs.CosineIndex(self.rows), tables=3, bits=3, seed=31)
        self.angular.save(self.paths[2])
        self.prepare("pearson_correlation")

    def prepare(self, measure):
        self.scoring_queries = fvs.SimilarityIndex(self.raw_queries, measure)
        self.scoring = fvs.SimilarityIndex(self.rows, measure)
        self.scoring_queries.save(self.paths[1])
        self.scoring.save(self.paths[3])

    def open(self, k=5, **options):
        return fvs.CosineLshFileRerankedTopK(*self.paths, k, **options)

    def expected(self, probes=5, seed=47):
        shortlists = self.angular.candidates_many(self.raw_queries, probes_per_table=probes)
        return self.scoring.top_k_index(
            self.scoring_queries, len(self.rows), seed=seed, candidate_indices_by_query=shortlists,
        )

    def collect(self, search):
        rows = []
        offset = search.start_row
        for start, batch in search:
            self.assertEqual(start, offset)
            self.assertTrue(0 < len(batch) <= search.query_block_rows)
            offset += len(batch)
            self.assertEqual(search.validated, offset == search.stop_row)
            rows.extend(batch)
        self.assertEqual(offset, search.stop_row)
        self.assertTrue(search.closed and search.validated)
        search.finish()
        search.close()
        self.assertTrue(search.validated)
        self.assertEqual(list(search), [])
        return rows

    def test_all_measures_match_prepared_shortlist_oracle_across_block_sizes(self):
        for measure in MEASURES:
            self.prepare(measure)
            for probes in (1, 8):
                expected = [row[:4] for row in self.expected(probes=probes)]
                for query_rows, candidate_rows in ((1, 3), (4, 1), (30, 30)):
                    with self.subTest(measure=measure, probes=probes, blocks=(query_rows, candidate_rows)):
                        with self.open(4, probes_per_table=probes, seed=47,
                                       query_block_rows=query_rows, candidate_block_rows=candidate_rows) as search:
                            self.assertEqual((search.query_rows, search.candidate_rows, search.dimensions), (13, 11, 31))
                            self.assertEqual(search.similarity_measure, measure)
                            self.assertEqual((search.k, search.probes_per_table, search.seed), (4, probes, 47))
                            self.assertEqual((search.query_block_rows, search.candidate_block_rows),
                                             (query_rows, candidate_rows))
                            self.assertEqual(bits(self.collect(search)), bits(expected))

    def test_shared_and_query_filters_keep_global_ids_through_ranges(self):
        start, stop = 2, 13
        reusable = fvs.CandidateSelection([10, 0, 1, 3, 7, 9], corpus_size=11)
        per_query = [None if r % 3 == 0 else ([] if r % 3 == 1 else reusable)
                     for r in range(start, stop)]
        excluded = [(r + 3) % 11 for r in range(start, stop)]
        full = self.expected()
        for filter_option in (dict(candidate_indices=reusable),
                              dict(candidate_indices_by_query=per_query)):
            expected = []
            for local, row in enumerate(range(start, stop)):
                allowed = (per_query[local] if "candidate_indices_by_query" in filter_option
                           else reusable)
                ids = allowed.indices if isinstance(allowed, fvs.CandidateSelection) else allowed
                expected.append([(i, score) for i, score in full[row]
                                 if score >= -0.15 and i not in (1, row, excluded[local])
                                 and (ids is None or i in ids)][:3])
            for qb, cb in ((1, 3), (4, 2)):
                with self.open(3, probes_per_table=5, seed=47, query_block_rows=qb,
                               candidate_block_rows=cb, start_row=start, stop_row=stop,
                               min_score=-0.15, exclude_index=1, exclude_self=True,
                               exclude_indices=excluded, **filter_option) as search:
                    self.assertEqual((search.start_row, search.stop_row), (start, stop))
                    self.assertEqual((search.min_score, search.exclude_index, search.exclude_self),
                                     (-0.15, 1, True))
                    self.assertEqual(bits(self.collect(search)), bits(expected))

    def test_sampled_target_seed_and_partition_replay_preserve_score_bits(self):
        self.rows = fixture(9, dimensions=1031)
        self.rows[6] = self.rows[1][:]
        self.raw_queries = [self.rows[i][:] for i in (2, 7, 1, 6, 8)]
        self.angular_queries = fvs.CosineIndex(self.raw_queries)
        self.angular_queries.save(self.paths[0])
        self.angular = fvs.CosineLshIndex(fvs.CosineIndex(self.rows), tables=2, bits=2, seed=8)
        self.angular.save(self.paths[2])
        self.prepare("approximate_distance_correlation")
        unseeded = self.open(4, probes_per_table=4, query_block_rows=2, candidate_block_rows=3)
        seed = unseeded.seed
        full = self.collect(unseeded)
        expected = [row[:4] for row in self.expected(probes=4, seed=seed)]
        self.assertEqual(bits(full), bits(expected))
        partitions = []
        for start, stop in ((0, 1), (1, 4), (4, 5)):
            with self.open(4, probes_per_table=4, query_block_rows=1, candidate_block_rows=1,
                           seed=seed, start_row=start, stop_row=stop) as partition:
                partitions.extend(self.collect(partition))
        self.assertEqual(bits(partitions), bits(full))

    def test_saved_preparation_retains_extreme_cosine_score_bits(self):
        self.rows = [[1.e300 * (i + 1) for i in range(31)],
                     [5.e-324 * (i + 1) for i in range(31)],
                     [float(i % 7 - 3) for i in range(31)], [0.] * 31]
        self.raw_queries = self.rows[:]
        self.angular_queries = fvs.CosineIndex(self.raw_queries)
        self.angular_queries.save(self.paths[0])
        self.angular = fvs.CosineLshIndex(fvs.CosineIndex(self.rows), tables=2, bits=2, seed=9)
        self.angular.save(self.paths[2])
        self.prepare("cosine_similarity")
        expected = self.expected(probes=4)
        with self.open(99, probes_per_table=4, seed=47, query_block_rows=1,
                       candidate_block_rows=2) as search:
            self.assertEqual(bits(self.collect(search)), bits(expected))

    def test_query_suffix_corruption_withholds_last_selected_batch(self):
        originals = [path.read_bytes() for path in self.paths[:2]]
        for path, original in zip(self.paths[:2], originals):
            damaged_checksum = bytearray(original)
            damaged_checksum[-1] ^= 1
            for damaged in (damaged_checksum, original[:-1], original + b"trailing"):
                with self.subTest(path=path.name, size=len(damaged)):
                    path.write_bytes(damaged)
                    search = self.open(query_block_rows=2, start_row=1, stop_row=5)
                    self.assertEqual(next(search)[0], 1)
                    with self.assertRaises(ValueError):
                        next(search)
                    self.assertTrue(search.closed and not search.validated)
                    self.assertEqual(list(search), [])
                    with self.assertRaises(ValueError):
                        search.finish()
                path.write_bytes(original)

    def test_zero_work_and_finish_validate_every_input(self):
        original = self.paths[1].read_bytes()
        self.paths[1].write_bytes(original + b"unread suffix")
        for options in (dict(k=0), dict(start_row=3, stop_row=3),
                        dict(start_row=1, stop_row=2, candidate_indices=[])):
            with self.subTest(options=options):
                scan = self.open(**options)
                with self.assertRaises(ValueError):
                    self.collect(scan)
                self.assertTrue(scan.closed and not scan.validated)
        with self.assertRaises(ValueError):
            with self.open(query_block_rows=1) as scan:
                next(scan)
        self.assertTrue(scan.closed and not scan.validated)
        self.paths[1].write_bytes(original)
        for which in (2, 3):
            path = self.paths[which]
            original = path.read_bytes()
            path.write_bytes(original + b"unused data")
            for options in (dict(k=0), dict(start_row=0, stop_row=0), dict(candidate_indices=[])):
                with self.subTest(path=path.name, options=options), self.assertRaises(ValueError):
                    scan = self.open(**options)
                    scan.finish()
            path.write_bytes(original)

    def test_filters_schema_and_integer_arguments_validate_even_for_zero_k(self):
        for options in (dict(query_block_rows=0), dict(candidate_block_rows=0),
                        dict(query_block_rows=True), dict(candidate_block_rows=-1),
                        dict(probes_per_table=0), dict(probes_per_table=9),
                        dict(seed=True), dict(seed=-1), dict(seed=2**64),
                        dict(start_row=5, stop_row=3), dict(stop_row=14), dict(start_row=True),
                        dict(min_score=float("nan")), dict(exclude_index=11),
                        dict(exclude_indices=[]), dict(exclude_indices=[11] * 13),
                        dict(candidate_indices_by_query=[]), dict(candidate_indices=[11]),
                        dict(candidate_indices=[], candidate_indices_by_query=[None] * 13)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.open(0, **options)
        bad_path = Path(self.directory.name) / "bad.fvs"
        wrong_inputs = (
            (0, fvs.SimilarityIndex(self.raw_queries, "pearson_correlation")),
            (1, fvs.SimilarityIndex(self.raw_queries[:-1], "pearson_correlation")),
            (1, fvs.SimilarityIndex([[1., 2.]] * 13, "pearson_correlation")),
            (1, fvs.SimilarityIndex(self.raw_queries, "spearman_rho")),
            (3, fvs.SimilarityIndex(self.rows[:-1], "pearson_correlation")),
            (3, fvs.SimilarityIndex([[1., 2.]] * 11, "pearson_correlation")),
        )
        for position, index in wrong_inputs:
            index.save(bad_path)
            paths = self.paths[:]
            paths[position] = bad_path
            with self.subTest(position=position), self.assertRaises(ValueError):
                fvs.CosineLshFileRerankedTopK(*paths, 0)
        with self.assertRaises(FileNotFoundError):
            fvs.CosineLshFileRerankedTopK(self.paths[0].with_suffix(".missing"), *self.paths[1:], 0)

    def test_empty_ranges_corpora_and_owned_filter_storage(self):
        with self.open(0, start_row=3, stop_row=3, candidate_indices_by_query=[],
                       exclude_indices=[], exclude_index=4) as search:
            self.assertEqual(search.exclude_index, 4)
            self.assertEqual(self.collect(search), [])
        selection = [0, 1, 3, 7, 9]
        expected = [[pair for pair in row if pair[0] in selection][:3]
                    for row in self.expected()]
        search = self.open(3, probes_per_table=5, seed=47, candidate_indices=selection)
        selection.clear()
        self.assertEqual(bits(self.collect(search)), bits(expected))
        fvs.CosineIndex([], dimensions=31).save(self.paths[0])
        fvs.SimilarityIndex([], "pearson_correlation", dimensions=31).save(self.paths[1])
        with self.open() as empty:
            self.assertEqual((empty.query_rows, empty.query_block_rows, empty.candidate_block_rows,
                              empty.probes_per_table), (0, 128, 256, 1))
            self.assertEqual(self.collect(empty), [])
        self.angular_queries.save(self.paths[0])
        self.scoring_queries.save(self.paths[1])
        fvs.CosineLshIndex(fvs.CosineIndex([], dimensions=31), tables=1, bits=1).save(self.paths[2])
        fvs.SimilarityIndex([], "pearson_correlation", dimensions=31).save(self.paths[3])
        with self.open() as empty:
            self.assertEqual(self.collect(empty), [[] for _ in self.raw_queries])

    def test_finish_close_and_context_exit_distinguish_validation(self):
        search = self.open(query_block_rows=2)
        self.assertFalse(search.closed or search.validated)
        next(search)
        search.finish()
        search.finish()
        self.assertTrue(search.closed and search.validated)
        search.close()
        self.assertTrue(search.validated)
        self.assertEqual(list(search), [])
        with self.assertRaises(ValueError):
            search.__enter__()
        aborted = self.open()
        aborted.close()
        aborted.close()
        self.assertTrue(aborted.closed and not aborted.validated)
        self.assertEqual(list(aborted), [])
        with self.assertRaises(ValueError):
            aborted.finish()
        with self.open(query_block_rows=2) as normal:
            next(normal)
        self.assertTrue(normal.closed and normal.validated)
        with self.assertRaisesRegex(RuntimeError, "cancel"):
            with self.open() as exceptional:
                raise RuntimeError("cancel")
        self.assertTrue(exceptional.closed and not exceptional.validated)

    def test_scoring_snapshot_change_between_query_batches_is_rejected(self):
        search = self.open(query_block_rows=1, candidate_block_rows=2)
        self.assertEqual(next(search)[0], 0)
        replacement = fvs.SimilarityIndex(fixture(11), "pearson_correlation").to_bytes()
        with self.paths[3].open("r+b") as file:
            file.write(replacement)
            file.truncate()
        with self.assertRaises(ValueError):
            next(search)
        self.assertTrue(search.closed and not search.validated)
        self.assertEqual(list(search), [])
        with self.assertRaises(ValueError):
            search.finish()

    @unittest.skipIf(os.name == "nt", "open files cannot be replaced on Windows")
    def test_all_four_input_generations_stay_pinned_across_path_replacement(self):
        expected = [row[:4] for row in self.expected()]
        paths = [os.fsencode(self.paths[0]), *self.paths[1:]]
        search = fvs.CosineLshFileRerankedTopK(*paths, 4, probes_per_table=5, seed=47,
                                             query_block_rows=2, candidate_block_rows=3)
        fvs.CosineIndex([[1., 0.]]).save(self.paths[0])
        fvs.SimilarityIndex([[1., 0.]], "pearson_correlation").save(self.paths[1])
        fvs.CosineLshIndex(fvs.CosineIndex([[0., 1.]]), tables=1, bits=1).save(self.paths[2])
        fvs.SimilarityIndex([[0., 1.]], "pearson_correlation").save(self.paths[3])
        self.assertEqual(bits(self.collect(search)), bits(expected))


if __name__ == "__main__":
    unittest.main()
