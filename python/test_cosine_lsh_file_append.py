"""Append saved ANN corpora without loading or rehashing existing embeddings."""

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


def bits(matches):
    return [(row, struct.pack("<d", score)) for row, score in matches]


class CosineLshFileAppendTests(unittest.TestCase):
    def test_external_merge_matches_complete_snapshot_and_filtered_search(self):
        original = fvs.CosineLshIndex(fvs.CosineIndex(fixture(47)), tables=3, bits=5, seed=42)
        incoming_rows = np.asfortranarray(fixture(333))[::-1]
        incoming = fvs.CosineIndex(incoming_rows)
        expected = original.with_appended_index(incoming)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            old, source, output = (directory / name for name in ("old.fvslsh", "new.fvs", "result.fvslsh"))
            original.save(old)
            incoming.save(source)
            with fvs.CosineLshFileIndex.open(old) as disk:
                for block in (1, 5, 128):
                    disk.append_from_file(os.fsencode(source), output, block_rows=block)
                    self.assertEqual(output.read_bytes(), expected.to_bytes())
                    with fvs.CosineLshFileIndex(output) as grown:
                        self.assertEqual(len(grown), len(expected))
                        options = dict(probes_per_table=32, min_score=-0.3,
                                       candidate_indices=[1, 17, 46, 47, 58, 100, 379], exclude_index=47)
                        self.assertEqual(bits(grown.top_k(incoming_rows[1], 10, **options)),
                                         bits(expected.top_k(incoming_rows[1], 10, **options)))
                    self.assertEqual(len(list(directory.iterdir())), 3)

    def test_saved_planes_empty_appends_and_retained_deleted_generations(self):
        original = changed_seed(fvs.CosineLshIndex(fvs.CosineIndex(fixture(31)), tables=3, bits=4, seed=19))
        deleted = original.without_rows(range(len(original)))
        self.assertEqual(struct.unpack_from("<I", deleted.to_bytes(), 8)[0], 2)
        never_populated = fvs.CosineLshIndex(fvs.CosineIndex(np.zeros((11, 7))), tables=3, bits=4, seed=19)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            old, source, output = (directory / name for name in ("old.fvslsh", "new.fvs", "result.fvslsh"))
            for index in (original, deleted, never_populated):
                index.save(old)
                with fvs.CosineLshFileIndex(old) as disk:
                    for rows in (fixture(23), np.zeros((9, 7)), np.zeros((0, 7))):
                        incoming = fvs.CosineIndex(rows)
                        incoming.save(source)
                        disk.append_from_file(source, output, block_rows=2)
                        self.assertEqual(output.read_bytes(), index.with_appended_index(incoming).to_bytes())
            zero_width = fvs.CosineLshIndex(fvs.CosineIndex([[], []]), tables=1, bits=64)
            zero_width.save(old)
            incoming = fvs.CosineIndex([[], [], []])
            incoming.save(source)
            with fvs.CosineLshFileIndex(old) as disk:
                disk.append_from_file(source, output)
            self.assertEqual(output.read_bytes(), zero_width.with_appended_index(incoming).to_bytes())

    def test_same_path_atomic_update_keeps_reader_on_original_generation(self):
        original = fvs.CosineLshIndex(fvs.CosineIndex([[1., 0.], [0., 0.], [0., 1.]]), tables=2, bits=3)
        incoming = fvs.CosineIndex([[1., 0.], [-1., 0.], [0., 0.], [0., 1.]])
        expected = original.with_appended_index(incoming)
        with tempfile.TemporaryDirectory() as directory:
            path, source = Path(directory) / "index.fvslsh", Path(directory) / "incoming.fvs"
            original.save(path)
            incoming.save(source)
            with fvs.CosineLshFileIndex(path) as disk:
                disk.append_from_file(source, os.fsencode(path), block_rows=1)
                self.assertEqual(path.read_bytes(), expected.to_bytes())
                self.assertEqual(len(disk), len(original))
                self.assertEqual(disk.top_k([1., 0.], 20, probes_per_table=8),
                                 original.top_k([1., 0.], 20, probes_per_table=8))
                with fvs.CosineLshFileIndex(path) as grown:
                    self.assertEqual([row for row, _ in grown.top_k(
                        [1., 0.], 20, probes_per_table=8, candidate_indices=[3, 4, 5, 6])], [3, 6, 4])
            with self.assertRaises(ValueError):
                disk.append_from_file(source, path)

    def test_invalid_and_corrupt_sources_leave_destination_unchanged(self):
        original = fvs.CosineLshIndex(fvs.CosineIndex(fixture(29)), tables=3, bits=4, seed=19)
        incoming = fvs.CosineIndex(fixture(317))
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            old, source, output = (directory / name for name in ("old.fvslsh", "new.fvs", "result"))
            original.save(old)
            incoming.save(source)
            output.write_bytes(b"previous generation")
            with fvs.CosineLshFileIndex(old) as disk:
                for bad in (0, -1, True, 1.5):
                    with self.assertRaises(ValueError):
                        disk.append_from_file(source, output, block_rows=bad)
                with self.assertRaises(FileNotFoundError):
                    disk.append_from_file(directory / "missing", output)
                good = source.read_bytes()
                corrupted = bytearray(good)
                corrupted[-1] ^= 1
                for bad in (bytes(corrupted), good[:-1], good + b"extra"):
                    source.write_bytes(bad)
                    with self.assertRaises(ValueError):
                        disk.append_from_file(source, output, block_rows=2)
                    self.assertEqual(output.read_bytes(), b"previous generation")
                    self.assertEqual(len(list(directory.iterdir())), 3)
                for wrong_schema in (fvs.CosineIndex([], dimensions=9),
                                     fvs.SimilarityIndex([], "pearson_correlation", dimensions=7)):
                    wrong_schema.save(source)
                    with self.assertRaises(ValueError):
                        disk.append_from_file(source, output)
                    self.assertEqual(output.read_bytes(), b"previous generation")
                    self.assertEqual(len(list(directory.iterdir())), 3)


if __name__ == "__main__":
    unittest.main()
