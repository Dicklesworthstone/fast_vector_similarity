"""Edit saved ANN generations in bounded memory without changing original IDs."""

import os
from pathlib import Path
import struct
import tempfile
import unittest

import fast_vector_similarity as fvs
import numpy as np


def fixture(rows, dimensions=7):
    values = np.array([[float((i * 13 + j * j * 3 + i * j * 7) % 101 - 50)
                        for j in range(dimensions)] for i in range(rows)])
    values[::11] = 0.0
    return values


def changed_seed(index):
    data = bytearray(index.to_bytes())
    struct.pack_into("<Q", data, 32, (1 << 64) - 1)
    checksum = 0xcbf29ce484222325
    for byte in data[:-8]:
        checksum = ((checksum ^ byte) * 0x100000001b3) & ((1 << 64) - 1)
    struct.pack_into("<Q", data, len(data) - 8, checksum)
    return fvs.CosineLshIndex.from_bytes(bytes(data))


def score_bits(matches):
    return [(row, struct.pack("<d", score)) for row, score in matches]


class CosineLshFileEditTests(unittest.TestCase):
    def test_arbitrary_replacements_match_snapshot_and_filtered_scores(self):
        original = fvs.CosineLshIndex(fvs.CosineIndex(fixture(401)), tables=3, bits=5, seed=42)
        rows = np.asfortranarray(fixture(333))[::-1]
        rows[7] = 0.0
        incoming = fvs.CosineIndex(rows)
        ids = [(i * 73 + 27) % 401 for i in range(len(incoming))]
        expected = original.with_replaced_index(ids, incoming)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            old, source, output = (directory / name for name in ("old.fvslsh", "rows.fvs", "result.fvslsh"))
            original.save(old)
            incoming.save(source)
            with fvs.CosineLshFileIndex(old) as disk:
                for block in (1, 7, 128):
                    disk.replace_from_file(np.array(ids, dtype=np.int64), os.fsencode(source),
                                           output, block_rows=block)
                    self.assertEqual(output.read_bytes(), expected.to_bytes())
                    with fvs.CosineLshFileIndex(output) as edited:
                        self.assertEqual(len(edited), len(original))
                        options = dict(probes_per_table=32, min_score=-0.3,
                                       candidate_indices=[1, 17, 46, 47, 58, 100, 379], exclude_index=47)
                        self.assertEqual(score_bits(edited.top_k(rows[1], 10, **options)),
                                         score_bits(expected.top_k(rows[1], 10, **options)))
                    self.assertEqual(len(list(directory.iterdir())), 3)

    def test_retained_planes_empty_edits_and_first_valid_replacements(self):
        original = changed_seed(fvs.CosineLshIndex(fvs.CosineIndex(fixture(31)), tables=3, bits=4, seed=19))
        deleted = original.without_rows(range(len(original)))
        never_populated = fvs.CosineLshIndex(fvs.CosineIndex(np.zeros((31, 7))), tables=3, bits=4, seed=19)
        self.assertEqual(struct.unpack_from("<I", deleted.to_bytes(), 8)[0], 2)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            old, source, output = (directory / name for name in ("old.fvslsh", "rows.fvs", "result.fvslsh"))
            for index in (original, deleted, never_populated):
                index.save(old)
                with fvs.CosineLshFileIndex(old) as disk:
                    for ids, rows in (([30, 0, 5, 3, 18], fixture(5)),
                                      ([0, 20, 9], np.zeros((3, 7))), ([], np.zeros((0, 7)))):
                        incoming = fvs.CosineIndex(rows)
                        incoming.save(source)
                        disk.replace_from_file(ids, source, output, block_rows=2)
                        self.assertEqual(output.read_bytes(), index.with_replaced_index(ids, incoming).to_bytes())
                    for ids in ([], [1, 29, 1, 0], list(range(len(index)))):
                        disk.remove_rows(ids, output)
                        self.assertEqual(output.read_bytes(), index.without_rows(ids).to_bytes())
            zero_width = fvs.CosineLshIndex(fvs.CosineIndex([[], [], []]), tables=1, bits=64)
            zero_width.save(old)
            incoming = fvs.CosineIndex([[], []])
            incoming.save(source)
            with fvs.CosineLshFileIndex(old) as disk:
                disk.replace_from_file([2, 0], source, output)
                self.assertEqual(output.read_bytes(), zero_width.with_replaced_index([2, 0], incoming).to_bytes())
                disk.remove_rows([2, 0], output)
                self.assertEqual(output.read_bytes(), zero_width.without_rows([2, 0]).to_bytes())

    def test_same_path_replacement_deletion_and_refill_keep_pinned_readers(self):
        original = changed_seed(fvs.CosineLshIndex(fvs.CosineIndex(fixture(23)), tables=3, bits=4, seed=19))
        incoming = fvs.CosineIndex(fixture(5)[::-1])
        ids = [22, 0, 7, 3, 9]
        query = fixture(3)[1]
        expected = original.with_replaced_index(ids, incoming)
        with tempfile.TemporaryDirectory() as directory:
            path, source = Path(directory) / "index.fvslsh", Path(directory) / "rows.fvs"
            original.save(path)
            incoming.save(source)
            with fvs.CosineLshFileIndex(path) as old:
                old.replace_from_file(ids, source, os.fsencode(path), block_rows=1)
                self.assertEqual(path.read_bytes(), expected.to_bytes())
                self.assertEqual(old.top_k(query, 10, probes_per_table=16),
                                 original.top_k(query, 10, probes_per_table=16))
                with fvs.CosineLshFileIndex(path) as edited:
                    edited.remove_rows(range(len(edited)), path)
                    deleted = expected.without_rows(range(len(expected)))
                    self.assertEqual(path.read_bytes(), deleted.to_bytes())
                    self.assertEqual(edited.top_k(query, 10, probes_per_table=16),
                                     expected.top_k(query, 10, probes_per_table=16))
                with fvs.CosineLshFileIndex(path) as removed:
                    self.assertEqual(removed.top_k(query, 10, probes_per_table=16), [])
                    removed.replace_from_file(ids, source, path, block_rows=2)
                    refilled = deleted.with_replaced_index(ids, incoming)
                    self.assertEqual(path.read_bytes(), refilled.to_bytes())
                # The input shard may also be the publication destination.
                old.replace_from_file(ids, source, source)
                self.assertEqual(source.read_bytes(), expected.to_bytes())
            with self.assertRaises(ValueError):
                old.replace_from_file(ids, source, path)
            with self.assertRaises(ValueError):
                old.remove_rows(ids, path)

    def test_invalid_ids_and_schema_preserve_destination(self):
        original = fvs.CosineLshIndex(fvs.CosineIndex(fixture(29)), tables=3, bits=4, seed=19)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            old, source, output = (directory / name for name in ("old.fvslsh", "rows.fvs", "result"))
            original.save(old)
            fvs.CosineIndex(fixture(3)).save(source)
            output.write_bytes(b"previous generation")
            with fvs.CosineLshFileIndex(old) as disk:
                for ids in ([1, 1, 2], [0, 1], [0, 1, 29], [-1, 1, 2], [False, 1, 2], [0., 1, 2]):
                    with self.subTest(ids=ids), self.assertRaises(ValueError):
                        disk.replace_from_file(ids, source, output)
                    self.assertEqual(output.read_bytes(), b"previous generation")
                for ids in ([29], [-1], [True], [1.5]):
                    with self.subTest(ids=ids), self.assertRaises(ValueError):
                        disk.remove_rows(ids, output)
                    self.assertEqual(output.read_bytes(), b"previous generation")
                for bad in (0, -1, True, 1.5):
                    with self.assertRaises(ValueError):
                        disk.replace_from_file([0, 1, 2], source, output, block_rows=bad)
                for wrong in (fvs.CosineIndex([], dimensions=9),
                              fvs.SimilarityIndex([], "pearson_correlation", dimensions=7)):
                    wrong.save(source)
                    with self.assertRaises(ValueError):
                        disk.replace_from_file([], source, output)
                    self.assertEqual(output.read_bytes(), b"previous generation")
                with self.assertRaises(FileNotFoundError):
                    disk.replace_from_file([], directory / "missing", output)
                self.assertEqual(len(list(directory.iterdir())), 3)

    def test_late_input_corruption_and_output_errors_are_atomic(self):
        original = fvs.CosineLshIndex(fvs.CosineIndex(fixture(401)), tables=3, bits=4, seed=19)
        incoming = fvs.CosineIndex(fixture(333))
        ids = list(reversed(range(len(incoming))))
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            old, source, output = (directory / name for name in ("old.fvslsh", "rows.fvs", "result"))
            original.save(old)
            incoming.save(source)
            output.write_bytes(b"previous generation")
            good = source.read_bytes()
            corrupt = bytearray(good)
            corrupt[-1] ^= 1
            with fvs.CosineLshFileIndex(old) as disk:
                for data in (bytes(corrupt), good[:-1], good + b"extra"):
                    source.write_bytes(data)
                    for target in (output, old, source):
                        with self.assertRaises(ValueError):
                            disk.replace_from_file(ids, source, target, block_rows=2)
                    self.assertEqual(output.read_bytes(), b"previous generation")
                    self.assertEqual(old.read_bytes(), original.to_bytes())
                    self.assertEqual(source.read_bytes(), data)
                    self.assertEqual(len(list(directory.iterdir())), 3)
                source.write_bytes(good)
                bad_destination = directory / "is-directory"
                bad_destination.mkdir()
                with self.assertRaises(OSError):
                    disk.replace_from_file(ids, source, bad_destination, block_rows=2)
                with self.assertRaises(OSError):
                    disk.remove_rows(ids, bad_destination)
                self.assertEqual(len(list(directory.iterdir())), 4)


if __name__ == "__main__":
    unittest.main()
