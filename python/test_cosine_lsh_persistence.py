import os
import tempfile
import unittest
from pathlib import Path

import fast_vector_similarity as fvs


class PathLike:
    def __init__(self, path):
        self.path = path

    def __fspath__(self):
        return self.path


class CosineLshPersistenceTests(unittest.TestCase):
    def test_file_and_bytes_roundtrip_preserve_buckets_and_batched_rankings(self):
        rows = [[(i * j + j * j) % (i + 7) - 3 for j in range(8)] for i in range(40)]
        rows += [rows[7], [0.] * 8]
        queries = [rows[7], rows[20], rows[-1]]
        lookup = fvs.CosineLshIndex(fvs.CosineIndex(rows), tables=3, bits=6, seed=2**64 - 1)
        saved = lookup.to_bytes()
        self.assertIsInstance(saved, bytes)
        restored = fvs.CosineLshIndex.from_bytes(saved)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "angular.fvslsh"
            lookup.save(PathLike(os.fsencode(path)))
            loaded = fvs.CosineLshIndex.load(PathLike(str(path)))
            path.unlink()
            for index in (restored, loaded):
                self.assertEqual(index.to_bytes(), saved)
                self.assertEqual((len(index), index.dimensions, index.tables, index.bits,
                                  index.seed, index.max_probes_per_table),
                                 (42, 8, 3, 6, 2**64 - 1, 64))
                for probes in (1, 7, 16, 64):
                    self.assertEqual([s.indices for s in index.candidates_many(
                        queries, probes_per_table=probes)],
                        [s.indices for s in lookup.candidates_many(queries, probes_per_table=probes)])
                    self.assertEqual(index.top_k_many(
                        queries, 10, probes_per_table=probes, min_score=0., exclude_indices=[7, 20, None]),
                        lookup.top_k_many(queries, 10, probes_per_table=probes,
                                          min_score=0., exclude_indices=[7, 20, None]))

    def test_corruption_wrong_format_and_trailing_bytes_raise_value_error(self):
        exact = fvs.CosineIndex([[1., 0.], [0., 1.], [0., 0.]])
        saved = fvs.CosineLshIndex(exact, tables=2, bits=3).to_bytes()
        bad = [b"", saved[:47], saved[:-1], saved + b"\0", exact.to_bytes()]
        for offset in (0, 8, 12, 16, 24, 32, 40, 48, len(saved) // 2, len(saved) - 1):
            changed = bytearray(saved)
            changed[offset] ^= 1
            bad.append(bytes(changed))
        for data in bad:
            with self.assertRaises(ValueError):
                fvs.CosineLshIndex.from_bytes(data)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.fvslsh"
            path.write_bytes(saved[:-3])
            with self.assertRaises(ValueError):
                fvs.CosineLshIndex.load(path)
            with self.assertRaises(FileNotFoundError):
                fvs.CosineLshIndex.load(Path(directory) / "missing")

    def test_empty_and_undefined_shapes_survive_snapshots(self):
        for rows, dimensions in (([], 0), ([], 768), ([[], [], []], 0), ([[0., 0.]], 2)):
            lookup = fvs.CosineLshIndex(fvs.CosineIndex(rows, dimensions=dimensions),
                                       tables=2, bits=64, seed=3)
            restored = fvs.CosineLshIndex.from_bytes(lookup.to_bytes())
            self.assertEqual((len(restored), restored.dimensions), (len(rows), dimensions))
            self.assertEqual(restored.to_bytes(), lookup.to_bytes())
            self.assertEqual(restored.top_k_many([[0.] * dimensions], 5), [[]])

    def test_save_replaces_files_and_keeps_previous_destination_on_failure(self):
        first = fvs.CosineLshIndex(fvs.CosineIndex([[1., 0.], [0., 1.]]), tables=2, bits=4)
        second = fvs.CosineLshIndex(fvs.CosineIndex([[3., -2.]]), tables=1, bits=2, seed=27)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.fvslsh"
            first.save(path)
            second.save(path)
            self.assertEqual(fvs.CosineLshIndex.load(path).to_bytes(), second.to_bytes())
            destination = Path(directory) / "directory"
            destination.mkdir()
            with self.assertRaises(OSError):
                first.save(destination)
            self.assertTrue(destination.is_dir())
            self.assertEqual(set(Path(directory).iterdir()), {path, destination})
            self.assertEqual(fvs.CosineLshIndex.load(path).to_bytes(), second.to_bytes())


if __name__ == "__main__":
    unittest.main()
