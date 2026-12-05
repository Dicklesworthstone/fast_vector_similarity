"""Independent approximate shards compose with exact streams and global IDs."""

from concurrent.futures import ThreadPoolExecutor
import gc
import math
from pathlib import Path
import tempfile
import unittest

import fast_vector_similarity as fvs


def fixture():
    rows = [[float((r * 17 + c * c + r * c * 3) % 43 - 21) for c in range(9)]
            for r in range(81)]
    rows[5] = [1e308 if c % 2 == 0 else -1e307 for c in range(9)]
    rows[6] = [float.fromhex("0x0.0000000000001p-1022") * (c + 1) for c in range(9)]
    rows[30] = rows[0][:]
    rows[63] = rows[0][:]
    rows[79] = [0.0] * 9
    return [rows[r][:] for r in (0, 5, 6, 17, 79)], rows


def lookup(rows, tables=3, bits=4, seed=17, dimensions=9):
    return fvs.CosineLshIndex(fvs.CosineIndex(rows, dimensions=dimensions),
                              tables=tables, bits=bits, seed=seed)


def ranked(scores, eligible, k):
    return sorted(((row, score) for row, score in enumerate(scores)
                   if row in eligible and score is not None and math.isfinite(score)),
                  key=lambda item: (-item[1], item[0]))[:k]


class StreamingLshTests(unittest.TestCase):
    def assert_same_bits(self, actual, expected):
        self.assertEqual([(row, score.hex()) for row, score in actual],
                         [(row, score.hex()) for row, score in expected])

    def test_independent_shards_and_exact_blocks_match_materialized_candidate_oracle(self):
        queries, rows = fixture()
        scores = fvs.CosineIndex(rows).scores_many(queries)
        a = lookup(rows[3:28], tables=2, bits=4, seed=17)
        empty = lookup([], tables=1, bits=1, seed=0)
        b = lookup(rows[32:], tables=5, bits=5, seed=2**64 - 1)
        for exhaustive in (False, True):
            for k in (0, 1, 9, 1000):
                with self.subTest(exhaustive=exhaustive, k=k):
                    prepared = fvs.SimilarityIndex.from_bytes(fvs.CosineIndex(queries).to_bytes())
                    many = fvs.StreamingTopKMany.from_index(prepared, k)
                    raw = fvs.StreamingTopKMany(queries, k)
                    singles = [fvs.StreamingTopK.from_index(prepared, k, r)
                               for r in range(len(queries))]
                    del prepared
                    streams = [many, raw] + singles
                    eligible = [set(range(3)) for _ in queries]
                    for stream in streams:
                        stream.add_block(rows[:3])
                    for shard, start, end, budget in ((a, 3, 28, 2), (empty, 28, 28, 1),
                                                      (b, 32, 81, 3)):
                        if start == 32:
                            middle = fvs.CosineIndex(rows[28:32])
                            for stream in streams:
                                stream.add_index(middle)
                            for allowed in eligible:
                                allowed.update(range(28, 32))
                        probes = shard.max_probes_per_table if exhaustive else budget
                        for q, query in enumerate(queries):
                            eligible[q].update(start + local for local in shard.candidates(
                                query, probes_per_table=probes).indices)
                        for stream in streams:
                            stream.add_lsh_index(shard, probes_per_table=probes)
                            self.assertEqual(stream.rows_seen, end)
                        expected = [ranked(values, allowed, k)
                                    for values, allowed in zip(scores, eligible)]
                        for actual in (many.matches(), raw.matches(), [s.matches() for s in singles]):
                            for actual_row, expected_row in zip(actual, expected):
                                self.assert_same_bits(actual_row, expected_row)
                    if exhaustive:
                        for actual, values in zip(many.matches(), scores):
                            self.assert_same_bits(actual, ranked(values, set(range(len(rows))), k))

    def test_shared_and_per_query_filters_are_local_with_global_self_exclusions(self):
        queries, rows = fixture()
        scores = fvs.CosineIndex(rows).scores_many(queries)
        global_ids = [0, 35, 2**63, 50, None]
        for per_query in (False, True):
            many = fvs.StreamingTopKMany(queries, 7)
            single = fvs.StreamingTopK(queries[2], 7)
            allowed = [set() for _ in queries]
            single_allowed = set()
            for part, (start, end) in enumerate(((0, 17), (17, 41), (41, 81))):
                shard = lookup(rows[start:end], tables=part + 1, bits=part + 2, seed=part + 71)
                dense = [i for i in range(end - start) if i % 3 != 1]
                filters = [[0, 3, 3, end - start - 1], dense, None, [], dense]
                selections = filters if per_query else [dense] * len(queries)
                options = dict(probes_per_table=part + 2, exclude_index=3, min_score=-0.25)
                many_options = dict(options, exclude_indices=global_ids)
                if per_query:
                    many_options["candidate_indices_by_query"] = filters
                else:
                    many_options["candidate_indices"] = fvs.CandidateSelection(dense, corpus_size=end - start)
                many.add_lsh_index(shard, **many_options)
                single.add_lsh_index(shard, candidate_indices=dense, **options)
                for q, query in enumerate(queries):
                    ids = set(shard.candidates(query, probes_per_table=part + 2).indices)
                    selection = selections[q]
                    if selection is not None:
                        ids.intersection_update(selection)
                    for local in ids - {3}:
                        global_row = start + local
                        if scores[q][global_row] is not None and scores[q][global_row] >= -0.25:
                            if global_row != global_ids[q]:
                                allowed[q].add(global_row)
                    if q == 2:
                        retrieved = shard.candidates(query, probes_per_table=part + 2).indices
                        single_allowed.update(start + local for local in retrieved
                                              if local in dense and local != 3
                                              and scores[q][start + local] >= -0.25)
                for actual, values, eligible in zip(many.matches(), scores, allowed):
                    self.assert_same_bits(actual, ranked(values, eligible, 7))
                self.assert_same_bits(single.matches(), ranked(scores[2], single_allowed, 7))
                self.assertEqual(many.rows_seen, end)
            before = many.matches()
            many.add_lsh_index(shard, min_score=2.0)
            self.assertEqual(many.matches(), before)
            self.assertEqual(many.rows_seen, len(rows) + len(shard))

    def test_files_reuse_saved_shards_and_match_index_appends_with_every_filter_mode(self):
        queries, rows = fixture()
        shard = lookup(rows, tables=5, bits=5)
        filters = [[0, 5, 6, 30, 63], None, [], [17, 30, 63], None]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shard.fvslsh"
            shard.save(path)
            many = fvs.StreamingTopKMany(queries, 9)
            expected = fvs.StreamingTopKMany(queries, 9)
            single = fvs.StreamingTopK(queries[0], 9)
            one_expected = fvs.StreamingTopK(queries[0], 9)
            for options in ({}, dict(probes_per_table=7, candidate_indices=[0, 5, 30, 63],
                                    exclude_index=0, min_score=-0.5)):
                for actual, reference in ((many, expected), (single, one_expected)):
                    actual.add_lsh_file(path, **options)
                    reference.add_lsh_index(shard, **options)
            options = dict(probes_per_table=32, candidate_indices_by_query=filters,
                           exclude_indices=[None, 170, 2000, 175, 0], min_score=0.0)
            many.add_lsh_file(path, **options)
            expected.add_lsh_index(shard, **options)
            path.unlink()
            del shard
            gc.collect()
            for actual, reference in zip(many.matches(), expected.matches()):
                self.assert_same_bits(actual, reference)
            self.assert_same_bits(single.matches(), one_expected.matches())
            self.assertEqual((many.rows_seen, single.rows_seen), (len(rows) * 3, len(rows) * 2))

    def test_corrupt_and_invalid_files_roll_back_even_without_query_work(self):
        shard = lookup([[1.0, 2.0], [0.0, 0.0]], dimensions=2, bits=3)
        with tempfile.TemporaryDirectory() as directory:
            valid = Path(directory) / "valid.fvslsh"
            bad = Path(directory) / "bad.fvslsh"
            wrong = Path(directory) / "wrong.fvslsh"
            shard.save(valid)
            lookup([], dimensions=3).save(wrong)
            data = valid.read_bytes()
            corruptions = (b"", data[:len(data) // 2], data[:-1] + bytes([data[-1] ^ 1]), data + b"x")
            for k in (0, 3):
                for queries in ([[1.0, 2.0], [0.0, 0.0]], [], [[0.0, 0.0]]):
                    many = fvs.StreamingTopKMany(queries, k, dimensions=2)
                    single = fvs.StreamingTopK([0.0, 0.0], k)
                    for stream in (many, single):
                        stream.add_lsh_index(shard)
                        before = stream.matches()
                        for corrupt in corruptions:
                            bad.write_bytes(corrupt)
                            with self.assertRaises(ValueError):
                                stream.add_lsh_file(bad)
                        for options in (dict(probes_per_table=0), dict(probes_per_table=9),
                                        dict(candidate_indices=[2]), dict(min_score=math.nan)):
                            with self.assertRaises(ValueError):
                                stream.add_lsh_file(valid, **options)
                        with self.assertRaises(ValueError):
                            stream.add_lsh_file(wrong)
                        with self.assertRaises(FileNotFoundError):
                            stream.add_lsh_file(Path(directory) / "missing")
                        self.assertEqual(stream.matches(), before)
                        self.assertEqual(stream.rows_seen, len(shard))

    def test_open_handle_pins_generation_and_rejects_changed_or_closed_sources(self):
        original = lookup([[1.0, 0.0]], dimensions=2, bits=1)
        replacement = lookup([[-1.0, 0.0]], dimensions=2, bits=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shard.fvslsh"
            original.save(path)
            one = fvs.StreamingTopK([1.0, 0.0], 2)
            many = fvs.StreamingTopKMany([[1.0, 0.0]], 2)
            with fvs.CosineLshFileIndex.open(path) as disk:
                replacement.save(path)
                one.add_lsh_file(disk, probes_per_table=2)
                many.add_lsh_file(disk, probes_per_table=2, candidate_indices_by_query=[[0]])
            for stream in (one, many):
                with self.assertRaises(ValueError):
                    stream.add_lsh_file(disk)
                self.assertEqual(stream.rows_seen, 1)
            self.assertEqual(one.matches(), [(0, 1.0)])
            self.assertEqual(many.matches(), [[(0, 1.0)]])
            with fvs.CosineLshFileIndex.open(path) as changed:
                with path.open("ab") as writer:
                    writer.write(b"x")
                empty = fvs.StreamingTopKMany([], 0, dimensions=2)
                for stream in (one, many, empty):
                    before = stream.matches(), stream.rows_seen
                    with self.assertRaises(ValueError):
                        stream.add_lsh_file(changed)
                    self.assertEqual((stream.matches(), stream.rows_seen), before)

    def test_file_identity_is_pinned_before_python_filter_conversion(self):
        original = lookup([[1.0, 0.0]], dimensions=2, bits=1)
        replacement = lookup([[-1.0, 0.0]], dimensions=2, bits=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pinned.fvslsh"

            class ReplacingSelection:
                def __init__(self):
                    self.called = False

                def __len__(self):
                    return 1

                def __getitem__(self, position):
                    if position != 0:
                        raise IndexError(position)
                    self.called = True
                    replacement.save(path)
                    return 0

            for stream in (fvs.StreamingTopK([1.0, 0.0], 1),
                           fvs.StreamingTopKMany([[1.0, 0.0]], 1)):
                original.save(path)
                selection = ReplacingSelection()
                stream.add_lsh_file(path, probes_per_table=2, candidate_indices=selection)
                self.assertTrue(selection.called)
                actual = stream.matches()
                if isinstance(stream, fvs.StreamingTopKMany):
                    actual = actual[0]
                self.assertEqual(actual, [(0, 1.0)])
                self.assertEqual(fvs.CosineLshIndex.load(path).top_k([1.0, 0.0], 1,
                                                                  probes_per_table=2), [(0, -1.0)])

    def test_bad_schemas_filter_types_and_counts_validate_all_fast_paths(self):
        for rows in ([], [[0.0, 0.0]], [[1.0, 2.0]]):
            shard = lookup(rows, bits=3, dimensions=2)
            bad_options = (
                dict(probes_per_table=0), dict(probes_per_table=9),
                dict(probes_per_table=True), dict(probes_per_table=1.5),
                dict(candidate_indices=[len(rows)]), dict(candidate_indices=[True]),
                dict(candidate_indices=fvs.CandidateSelection([], corpus_size=99)),
                dict(exclude_index=len(rows)), dict(exclude_index=-1),
                dict(min_score=math.nan), dict(min_score=math.inf), dict(min_score=True),
            )
            for k in (0, 3):
                many = fvs.StreamingTopKMany([], k, dimensions=2)
                single = fvs.StreamingTopK([0.0, 0.0], k)
                for stream in (many, single):
                    for options in bad_options:
                        with self.assertRaises(ValueError):
                            stream.add_lsh_index(shard, **options)
                    for wrong in (None, object(), fvs.CosineIndex(rows, dimensions=2),
                                  lookup([], dimensions=3)):
                        with self.assertRaises(ValueError):
                            stream.add_lsh_index(wrong)
                    self.assertEqual(stream.rows_seen, 0)
                for options in (dict(exclude_indices=[None]),
                                dict(candidate_indices_by_query=[[]]),
                                dict(candidate_indices=[], candidate_indices_by_query=[])):
                    with self.assertRaises(ValueError):
                        many.add_lsh_index(shard, **options)
                many.add_lsh_index(shard, probes_per_table=8, candidate_indices_by_query=[],
                                   exclude_indices=[])
                single.add_lsh_index(shard, probes_per_table=None)
                self.assertEqual((many.rows_seen, single.rows_seen), (len(rows), len(rows)))
        shard = lookup([], dimensions=2)
        for stream in (fvs.StreamingTopK([0.0, 0.0], 0, "pearson_correlation"),
                       fvs.StreamingTopKMany([], 0, "spearman_rho", dimensions=2)):
            with self.assertRaises(ValueError):
                stream.add_lsh_index(shard)
        empty_coordinates = lookup([[], [], []], dimensions=0)
        stream = fvs.StreamingTopKMany([[]], 3)
        stream.add_lsh_index(empty_coordinates)
        self.assertEqual((stream.rows_seen, stream.matches()), (3, [[]]))

    def test_edited_generations_and_shared_shards_remain_independent_across_threads(self):
        rows = [[1.0, 2.0], [2.0, 1.0], [-1.0, -2.0], [0.0, 0.0]]
        original = lookup(rows, dimensions=2, bits=3)
        edited = original.without_rows([0, 2, 2]).with_replaced([3], [[1.0, 2.0]])
        prepared = fvs.CosineIndex([[1.0, 2.0], [-1.0, -2.0]])
        expected = fvs.CosineIndex(rows + [[0.0, 0.0], rows[1], [0.0, 0.0], rows[0]]).top_k_index(prepared, 8)

        def search(_):
            stream = fvs.StreamingTopKMany.from_index(prepared, 8)
            stream.add_lsh_index(original, probes_per_table=8)
            stream.add_lsh_index(edited, probes_per_table=8)
            return stream.rows_seen, stream.matches()

        with ThreadPoolExecutor(max_workers=3) as executor:
            for count, actual in executor.map(search, range(6)):
                self.assertEqual(count, 8)
                for actual_row, expected_row in zip(actual, expected):
                    self.assert_same_bits(actual_row, expected_row)


if __name__ == "__main__":
    unittest.main()
