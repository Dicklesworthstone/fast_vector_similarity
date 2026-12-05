"""Saved ANN indexes retain retrieval semantics with bounded file-backed state."""

import concurrent.futures
import os
from pathlib import Path
import struct
import tempfile
import unittest

import fast_vector_similarity as fvs
import numpy as np


def ranked_bits(rows):
    return [[(row, struct.pack("<d", score)) for row, score in matches] for matches in rows]


def fixture(rows=73, dimensions=11):
    values = np.array([[float((i * 13 + j * j * 3 + i * j * 7) % 101 - 50)
                        for j in range(dimensions)] for i in range(rows)])
    values[5] = 0.
    values[-1] = values[0]
    return values


def rechecksum(data):
    data = bytearray(data)
    checksum = 0xcbf29ce484222325
    for byte in data[:-8]:
        checksum = ((checksum ^ byte) * 0x100000001b3) & ((1 << 64) - 1)
    struct.pack_into("<Q", data, len(data) - 8, checksum)
    return bytes(data)


class CosineLshFileTests(unittest.TestCase):
    def test_build_from_prepared_file_matches_in_memory_and_preserves_destination(self):
        rows = fixture()
        memory = fvs.CosineIndex(rows)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.fvs"
            destination = Path(directory) / "disk.fvslsh"
            memory.save(source)
            fvs.CosineLshFileIndex.build_from_file(
                os.fsencode(source), destination, tables=3, bits=5, seed=42, block_rows=2,
            )
            oracle = fvs.CosineLshIndex(memory, tables=3, bits=5, seed=42)
            self.assertEqual(destination.read_bytes(), oracle.to_bytes())
            with fvs.CosineLshFileIndex.open(destination) as disk:
                self.assertEqual(disk.top_k(rows[0], 10), oracle.top_k(rows[0], 10))
            for invalid in (0, -1, True, 1.5):
                with self.assertRaises(ValueError):
                    fvs.CosineLshFileIndex.build_from_file(source, destination, block_rows=invalid)
            with self.assertRaises(FileNotFoundError):
                fvs.CosineLshFileIndex.build_from_file(source.with_suffix(".missing"), destination)
            source.write_bytes(source.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                fvs.CosineLshFileIndex.build_from_file(source, destination)
            self.assertEqual(destination.read_bytes(), oracle.to_bytes())

    def test_scalar_batch_and_filters_match_saved_in_memory_index_bitwise(self):
        rows = fixture()
        queries = rows[[2, 0, 5, 19]]
        selection = fvs.CandidateSelection([0, 2, 5, 8, 11, 19, 42, 70, 72], corpus_size=73)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.fvslsh"
            for width in (4, 64):
                original = fvs.CosineLshIndex(fvs.CosineIndex(rows), tables=3, bits=width, seed=17)
                original.save(path)
                with fvs.CosineLshFileIndex.open(path) as disk:
                    self.assertEqual((len(disk), disk.dimensions, disk.tables, disk.bits,
                                      disk.seed, disk.max_probes_per_table),
                                     (73, 11, 3, width, 17, original.max_probes_per_table))
                    self.assertFalse(disk.closed)
                    for probes in (1, 5, 16):
                        with self.subTest(width=width, probes=probes):
                            options = dict(probes_per_table=probes, min_score=-0.3,
                                           candidate_indices=selection, exclude_index=8,
                                           exclude_indices=[2, 0, None, 19])
                            expected = original.top_k_many(queries, 7, **options)
                            self.assertEqual(ranked_bits(disk.top_k_many(queries, 7, **options)),
                                             ranked_bits(expected))
                            separate = dict(probes_per_table=probes, min_score=-0.3,
                                            candidate_indices=selection)
                            for query in queries:
                                self.assertEqual(ranked_bits([disk.top_k(query, 7, **separate)]),
                                                 ranked_bits([original.top_k(query, 7, **separate)]))
                            per_query = dict(probes_per_table=probes, exclude_index=8,
                                             exclude_indices=[2, 0, None, 19],
                                             candidate_indices_by_query=[selection, None, [], [0, 2, 72]])
                            self.assertEqual(disk.top_k_many(queries, 5, **per_query),
                                             original.top_k_many(queries, 5, **per_query))
                    if width == 4:
                        self.assertEqual(ranked_bits(disk.top_k_many(queries, 73, probes_per_table=16)),
                                         ranked_bits(fvs.CosineIndex(rows).top_k_many(queries, 73)))
                    boundary = original.top_k(rows[0], 73, probes_per_table=16)[-1][1]
                    self.assertEqual(disk.top_k(rows[0], 73, probes_per_table=16, min_score=boundary),
                                     original.top_k(rows[0], 73, probes_per_table=16, min_score=boundary))
                self.assertTrue(disk.closed)

    def test_graph_ranges_recover_original_row_ids_and_canonical_scores(self):
        rows = fixture()
        memory = fvs.CosineLshIndex(fvs.CosineIndex(rows), tables=3, bits=4, seed=19)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graph.fvslsh"
            memory.save(path)
            with fvs.CosineLshFileIndex.open(path) as disk:
                for probes in (1, 16):
                    options = dict(probes_per_table=probes, min_score=0.0)
                    expected = memory.pairwise_top_k(5, **options)
                    actual = []
                    for start in range(0, len(disk), 11):
                        stop = min(start + 11, len(disk))
                        actual.extend(disk.pairwise_top_k_rows(start, stop, 5, **options))
                    self.assertEqual(ranked_bits(actual), ranked_bits(expected))
                self.assertEqual(disk.pairwise_top_k_rows(17, 17), [])
                for start, stop in ((-1, 0), (3, 2), (0, len(disk) + 1), (True, 5)):
                    with self.assertRaises(ValueError):
                        disk.pairwise_top_k_rows(start, stop, 0)
            with self.assertRaises(ValueError):
                disk.pairwise_top_k_rows(0, 0)

    def test_source_layouts_and_concurrent_queries_share_one_pinned_file(self):
        rows = fixture()
        original = fvs.CosineLshIndex(fvs.CosineIndex(rows), tables=5, bits=5, seed=8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "concurrent.fvslsh"
            original.save(path)
            with fvs.CosineLshFileIndex(path) as disk:
                query_rows = rows[::7, ::-1]
                layouts = [query_rows, np.asfortranarray(query_rows), query_rows.astype(np.float32),
                           query_rows.astype(">f8")]
                expected = original.top_k_many(query_rows, 9, probes_per_table=11)
                for queries in layouts:
                    self.assertEqual(ranked_bits(disk.top_k_many(queries, 9, probes_per_table=11)),
                                     ranked_bits(expected))
                jobs = [(rows[i], 1 + (i % 16)) for i in range(24)]
                def query(job):
                    values, probes = job
                    return disk.top_k(values, 8, probes_per_table=probes)
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                    actual = list(pool.map(query, jobs))
                reference = [original.top_k(values, 8, probes_per_table=probes)
                             for values, probes in jobs]
                self.assertEqual(ranked_bits(actual), ranked_bits(reference))

    def test_edits_v2_empty_generations_and_actual_saved_planes(self):
        rows = fixture(23)
        source = fvs.CosineLshIndex(fvs.CosineIndex(rows), tables=3, bits=4, seed=19)
        changed_seed = bytearray(source.to_bytes())
        struct.pack_into("<Q", changed_seed, 32, 912345)
        source = fvs.CosineLshIndex.from_bytes(rechecksum(changed_seed))
        self.assertEqual(source.seed, 912345)
        deleted = source.without_rows(range(len(source)))
        self.assertEqual(struct.unpack_from("<I", deleted.to_bytes(), 8)[0], 2)
        revived = deleted.with_replaced([22, 1], [rows[0], rows[7]])
        edited = source.with_appended(rows[:2]).with_replaced([2, 20], rows[8:10]).without_rows([0, 12])
        empty = fvs.CosineLshIndex(fvs.CosineIndex([], dimensions=11), tables=3, bits=4)
        zero_width = fvs.CosineLshIndex(fvs.CosineIndex([[], []]), tables=3, bits=4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "edits.fvslsh"
            for current in (source, deleted, revived, edited, empty, zero_width):
                with self.subTest(rows=len(current), dimensions=current.dimensions):
                    current.save(path)
                    with fvs.CosineLshFileIndex(path) as disk:
                        queries = rows[:3] if current.dimensions else [[], [], []]
                        for probes in (1, 5, 16):
                            self.assertEqual(ranked_bits(disk.top_k_many(queries, 7, probes_per_table=probes)),
                                             ranked_bits(current.top_k_many(queries, 7, probes_per_table=probes)))

    @unittest.skipUnless(os.name == "posix", "open-file unlink semantics require POSIX")
    def test_atomic_path_replacement_and_unlink_preserve_the_opened_generation(self):
        old = fvs.CosineLshIndex(fvs.CosineIndex([[1., 0.], [0., 1.], [1., 0.]]), bits=3, seed=5)
        new = fvs.CosineLshIndex(fvs.CosineIndex([[-1., 0.], [0., -1.]]), bits=3, seed=6)
        query = [1., 0.]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "active.fvslsh"
            old.save(path)
            class NamedPath:
                def __fspath__(self):
                    return os.fsencode(path)
            with fvs.CosineLshFileIndex.open(NamedPath()) as disk:
                new.save(path)
                self.assertEqual(disk.top_k(query, 4, probes_per_table=8),
                                 old.top_k(query, 4, probes_per_table=8))
                with fvs.CosineLshFileIndex(path) as replaced:
                    self.assertEqual(replaced.top_k(query, 4, probes_per_table=8),
                                     new.top_k(query, 4, probes_per_table=8))
                path.unlink()
                self.assertEqual(disk.top_k_many([query], 4, probes_per_table=8),
                                 old.top_k_many([query], 4, probes_per_table=8))

    def test_modified_open_file_and_corrupt_snapshots_are_rejected(self):
        original = fvs.CosineLshIndex(fvs.CosineIndex(fixture(19)), tables=2, bits=3, seed=3)
        snapshot = original.to_bytes()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "damaged.fvslsh"
            altered = bytearray(snapshot)
            altered[90] ^= 1
            for data in (b"", snapshot[:47], snapshot[:-1], snapshot + b"extra", bytes(altered)):
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    fvs.CosineLshFileIndex(path)
            for header_offset, invalid_value in ((16, 0), (24, 65), (40, 1)):
                data = bytearray(snapshot)
                struct.pack_into("<Q", data, header_offset, invalid_value)
                path.write_bytes(rechecksum(data))
                with self.assertRaises(ValueError):
                    fvs.CosineLshFileIndex.open(path)
            path.write_bytes(snapshot)
            with fvs.CosineLshFileIndex(path) as disk:
                stat = path.stat()
                with path.open("r+b") as output:
                    output.seek(90)
                    output.write(bytes([snapshot[90] ^ 1]))
                os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
                with self.assertRaises(ValueError):
                    disk.top_k(fixture(19)[0], 3)
                with self.assertRaises(ValueError):
                    disk.top_k(fixture(19)[0], 0)
                with self.assertRaises(ValueError):
                    disk.top_k_many([], 0)
            with self.assertRaises(FileNotFoundError):
                fvs.CosineLshFileIndex(Path(directory) / "missing.fvslsh")

    def test_zero_work_validation_close_and_context_lifetime(self):
        rows = fixture(19)
        source = fvs.CosineLshIndex(fvs.CosineIndex(rows), tables=2, bits=3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "validation.fvslsh"
            source.save(path)
            with fvs.CosineLshFileIndex(path) as disk:
                for query in ([1., 2.], [True] * 11, [float("nan")] * 11, [1j] * 11):
                    with self.assertRaises(ValueError):
                        disk.top_k(query, 0)
                for invalid in (-1, True, 1.5, 10 ** 100, "3"):
                    with self.assertRaises(ValueError):
                        disk.top_k(rows[0], invalid)
                    with self.assertRaises(ValueError):
                        disk.top_k_many([], invalid)
                for invalid in (0, 9, -1, True, 1.5):
                    with self.assertRaises(ValueError):
                        disk.top_k(rows[0], 0, probes_per_table=invalid)
                    with self.assertRaises(ValueError):
                        disk.top_k_many([], 0, probes_per_table=invalid)
                for options in (dict(candidate_indices=[19]), dict(exclude_index=19),
                                dict(candidate_indices=fvs.CandidateSelection([], corpus_size=18)),
                                dict(min_score=float("nan")), dict(min_score=float("inf"))):
                    with self.assertRaises(ValueError):
                        disk.top_k(rows[0], 0, **options)
                    with self.assertRaises(ValueError):
                        disk.top_k_many([], 0, **options)
                for options in (dict(exclude_indices=[None]), dict(candidate_indices_by_query=[[]]),
                                dict(candidate_indices=[], candidate_indices_by_query=[])):
                    with self.assertRaises(ValueError):
                        disk.top_k_many([], 0, **options)
                self.assertEqual(disk.top_k_many([], 0), [])
                self.assertEqual(disk.top_k([0.] * 11, 5), [])
                self.assertEqual(disk.top_k(rows[0], 5, candidate_indices=[]), [])
            self.assertTrue(disk.closed)
            self.assertEqual((len(disk), disk.dimensions), (19, 11))
            disk.close()
            with self.assertRaises(ValueError):
                disk.top_k(rows[0])
            with self.assertRaises(ValueError):
                disk.top_k_many([])
            with self.assertRaises(ValueError):
                disk.__enter__()
            with self.assertRaisesRegex(RuntimeError, "caller failed"):
                with fvs.CosineLshFileIndex(path) as exceptional:
                    raise RuntimeError("caller failed")
            self.assertTrue(exceptional.closed)


if __name__ == "__main__":
    unittest.main()
