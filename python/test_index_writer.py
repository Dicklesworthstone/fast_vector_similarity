"""Incremental construction produces ordinary prepared snapshots atomically."""

import concurrent.futures
import gc
import math
import os
from pathlib import Path
import struct
import tempfile
import unittest

import fast_vector_similarity as fvs

try:
    import numpy as np
except ImportError:
    np = None


MEASURES = (
    "spearman_rho", "kendall_tau", "approximate_distance_correlation",
    "jensen_shannon_dependency_measure", "hoeffding_d",
    "normalized_mutual_information", "cosine_similarity", "distance_correlation",
    "pearson_correlation",
)


def fixture(rows=13, dimensions=31):
    data = [[float((i * i + (row + 3) * i + 7 * row) % 29 - 14)
             for i in range(dimensions)] for row in range(rows)]
    if rows > 4:
        data[4] = [0.0] * dimensions
    if rows > 9:
        data[9] = data[0][:]
    return data


class IndexWriterTests(unittest.TestCase):
    def test_add_file_is_transactional_and_preserves_every_representation(self):
        rows = fixture()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "merged.fvs"
            shard = Path(directory) / "incoming.fvs"
            for measure in MEASURES:
                with self.subTest(measure=measure):
                    expected = fvs.SimilarityIndex(rows, measure)
                    saved = fvs.SimilarityIndex(rows[2:], measure).to_bytes()
                    with fvs.SimilarityIndexWriter(output, 31, measure) as writer:
                        writer.add_block(rows[:2])
                        # Both errors occur after several chunks were written.
                        for invalid in (saved[:-1], saved + b"trailing"):
                            shard.write_bytes(invalid)
                            with self.assertRaises(ValueError):
                                writer.add_file(shard, chunk_rows=2)
                            self.assertEqual(writer.rows_written, 2)
                            self.assertFalse(writer.closed)
                        shard.write_bytes(saved)
                        writer.add_file(os.fsencode(shard), chunk_rows=2)
                    self.assertEqual(output.read_bytes(), expected.to_bytes())

    def test_add_file_validates_empty_and_zero_width_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "merged.fvs"
            shard = Path(directory) / "incoming.fvs"
            for measure in MEASURES:
                with self.subTest(measure=measure):
                    expected = fvs.SimilarityIndex([[], [], []], measure)
                    expected.save(shard)
                    with fvs.SimilarityIndexWriter(output, 0, measure) as writer:
                        writer.add_file(shard, chunk_rows=1)
                        self.assertEqual(writer.rows_written, 3)
                        fvs.SimilarityIndex([], measure, dimensions=2).save(shard)
                        with self.assertRaises(ValueError):
                            writer.add_file(shard)
                        fvs.SimilarityIndex([], measure, dimensions=0).save(shard)
                        shard.write_bytes(shard.read_bytes()[:-1])
                        with self.assertRaises(ValueError):
                            writer.add_file(shard)
                        self.assertEqual(writer.rows_written, 3)
                    self.assertEqual(output.read_bytes(), expected.to_bytes())

    def test_every_metric_mixes_raw_and_restored_blocks_into_identical_snapshot(self):
        rows = fixture()
        queries = [rows[0], rows[8], rows[4]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.fvs"
            for measure in MEASURES:
                expected = fvs.SimilarityIndex(rows, measure)
                with fvs.SimilarityIndexWriter(path, 31, measure) as writer:
                    self.assertEqual(writer.rows_written, 0)
                    self.assertEqual(writer.dimensions, 31)
                    self.assertEqual(writer.similarity_measure, measure)
                    self.assertFalse(writer.closed)
                    self.assertFalse(writer.finished)
                    writer.add_block([])
                    writer.add_block(rows[:3])
                    prepared = fvs.SimilarityIndex(rows[3:10], measure)
                    snapshot = prepared.to_bytes()
                    restored = fvs.SimilarityIndex.from_bytes(snapshot)
                    writer.add_index(restored)
                    self.assertEqual(restored.to_bytes(), snapshot)
                    writer.add_index(fvs.SimilarityIndex([], measure, dimensions=31))
                    writer.add_block(rows[10:])
                    self.assertEqual(writer.rows_written, len(rows))
                with self.subTest(measure=measure):
                    self.assertTrue(writer.closed)
                    self.assertTrue(writer.finished)
                    self.assertEqual(path.read_bytes(), expected.to_bytes())
                    loaded = fvs.SimilarityIndex.load(path)
                    self.assertEqual(loaded.top_k_many(queries, 5, seed=42),
                                     expected.top_k_many(queries, 5, seed=42))
                    stream = fvs.StreamingTopKMany(queries, 5, measure, seed=42)
                    stream.add_file(path, chunk_rows=2)
                    self.assertEqual(stream.matches(), expected.top_k_many(queries, 5, seed=42))

    def test_known_v1_cosine_encoding_is_unchanged(self):
        # Explicit independent wire fixture: [3,4] scales to [.75,1], norm1.25.
        header = (b"FVSIDX\0\0" + struct.pack("<I", 1) + bytes([7, 1, 0, 0])
                  + struct.pack("<QQQ", 1, 2, 24))
        body = struct.pack("<ddd", 1.25, 0.75, 1.0)
        checksum = 0xCBF29CE484222325
        for byte in header + body:
            checksum = ((checksum ^ byte) * 0x100000001B3) & ((1 << 64) - 1)
        expected = header + body + struct.pack("<Q", checksum)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "known.fvs"
            with fvs.SimilarityIndexWriter(path, 2) as writer:
                writer.add_block([[3.0, 4.0]])
            self.assertEqual(path.read_bytes(), expected)
            self.assertEqual(fvs.CosineIndex.load(path).top_k([3.0, 4.0]), [(0, 1.0)])

    def test_destination_changes_only_after_finish_and_closed_state_is_consistent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "target.fvs"
            old = fvs.CosineIndex([[1.0, 0.0]])
            old.save(path)
            previous = path.read_bytes()
            writer = fvs.SimilarityIndexWriter(path, 2)
            writer.add_block([[0.0, 1.0]])
            self.assertEqual(path.read_bytes(), previous)
            self.assertEqual(fvs.CosineIndex.load(path).top_k([1.0, 0.0]), [(0, 1.0)])
            writer.finish()
            self.assertTrue(writer.finished)
            self.assertTrue(writer.closed)
            published = path.read_bytes()
            self.assertNotEqual(published, previous)
            self.assertEqual(fvs.CosineIndex.load(path).top_k([1.0, 0.0]), [(0, 0.0)])
            writer.finish()
            writer.abort()
            self.assertEqual(path.read_bytes(), published)
            self.assertTrue(writer.finished)
            with self.assertRaises(ValueError):
                writer.add_block([[1.0, 0.0]])
            with self.assertRaises(ValueError):
                writer.add_index(old)
            with self.assertRaises(ValueError):
                writer.__enter__()
            self.assertEqual([p.name for p in Path(directory).iterdir()], ["target.fvs"])

    def test_abort_exception_and_abandonment_preserve_destination_and_clean_tempfiles(self):
        class UserFailure(Exception):
            pass

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing.fvs"
            fvs.CosineIndex([[1.0, 0.0]]).save(path)
            previous = path.read_bytes()

            writer = fvs.SimilarityIndexWriter(path, 2)
            writer.add_block([[0.0, 1.0]])
            writer.abort()
            writer.abort()
            self.assertTrue(writer.closed)
            self.assertFalse(writer.finished)
            with self.assertRaises(ValueError):
                writer.finish()
            self.assertEqual(path.read_bytes(), previous)

            with self.assertRaises(UserFailure):
                with fvs.SimilarityIndexWriter(path, 2) as writer:
                    writer.add_block([[0.0, 1.0]])
                    raise UserFailure("source ingestion failed")
            self.assertTrue(writer.closed)
            self.assertFalse(writer.finished)
            self.assertEqual(path.read_bytes(), previous)

            abandoned = fvs.SimilarityIndexWriter(path, 2)
            abandoned.add_block([[0.0, 1.0]])
            del abandoned
            gc.collect()
            self.assertEqual(path.read_bytes(), previous)

            missing = Path(directory) / "never-published.fvs"
            with fvs.SimilarityIndexWriter(missing, 2) as writer:
                writer.add_block([[1.0, 0.0]])
                writer.abort()
            self.assertFalse(missing.exists())
            self.assertEqual([p.name for p in Path(directory).iterdir()], ["existing.fvs"])

    def test_invalid_blocks_are_recoverable_and_do_not_consume_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "recover.fvs"
            writer = fvs.SimilarityIndexWriter(path, 2)
            writer.add_block([[1.0, 0.0]])
            for bad in ([[1.0]], [[1.0, 2.0], [3.0]], [[math.nan, 0.0]],
                        [[math.inf, 0.0]], [[True, 0.0]], [[1 + 0j, 0.0]], [1.0, 2.0]):
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        writer.add_block(bad)
                    self.assertEqual(writer.rows_written, 1)
                    self.assertFalse(writer.closed)
            for wrong in (fvs.SimilarityIndex([], "spearman_rho", dimensions=2),
                          fvs.CosineIndex([], dimensions=3)):
                with self.assertRaises(ValueError):
                    writer.add_index(wrong)
                self.assertEqual(writer.rows_written, 1)
                self.assertFalse(writer.closed)
            with self.assertRaises(TypeError):
                writer.add_index(object())
            writer.add_index(fvs.CosineIndex([[0.0, 1.0]]))
            writer.finish()
            self.assertEqual(writer.rows_written, 2)
            self.assertEqual(path.read_bytes(), fvs.CosineIndex([[1.0, 0.0], [0.0, 1.0]]).to_bytes())

    def test_empty_shapes_and_empty_blocks_keep_the_declared_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.fvs"
            for measure in MEASURES:
                for rows, dimensions in (([], 0), ([], 7), ([[], [], []], 0)):
                    with self.subTest(measure=measure, dimensions=dimensions, rows=len(rows)):
                        with fvs.SimilarityIndexWriter(path, dimensions, measure) as writer:
                            writer.add_block([])
                            writer.add_block(rows)
                        expected = fvs.SimilarityIndex(rows, measure, dimensions=dimensions)
                        self.assertEqual(path.read_bytes(), expected.to_bytes())
                        loaded = fvs.SimilarityIndex.load(path)
                        self.assertEqual((len(loaded), loaded.dimensions), (len(rows), dimensions))
            never_appended = Path(directory) / "no-blocks.fvs"
            with fvs.SimilarityIndexWriter(never_appended, 17):
                pass
            self.assertEqual(fvs.SimilarityIndex.load(never_appended).dimensions, 17)

    def test_path_protocol_permissions_and_constructor_validation(self):
        class CustomPath:
            def __init__(self, path):
                self.path = path
            def __fspath__(self):
                return self.path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index é.fvs"
            supplied = [path, str(path), os.fsencode(path), CustomPath(str(path)),
                        CustomPath(os.fsencode(path))]
            for value in supplied:
                with fvs.SimilarityIndexWriter(value, 2) as writer:
                    writer.add_block([[1.0, 0.0]])
                self.assertEqual(len(fvs.SimilarityIndex.load(path)), 1)
            if os.name == "posix":
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                path.chmod(0o640)
                with fvs.SimilarityIndexWriter(path, 2) as writer:
                    temporary = [p for p in Path(directory).iterdir() if p != path]
                    self.assertEqual(len(temporary), 1)
                    self.assertEqual(temporary[0].stat().st_mode & 0o777, 0o600)
                    writer.add_block([[0.0, 1.0]])
                self.assertEqual(path.stat().st_mode & 0o777, 0o640)
            for dimensions in (-1, True, 2.0, 2 + 0j, "2", 2**100):
                with self.assertRaises(ValueError):
                    fvs.SimilarityIndexWriter(path, dimensions)
            with self.assertRaises(ValueError):
                fvs.SimilarityIndexWriter(path, 2, "all")
            with self.assertRaises(FileNotFoundError):
                fvs.SimilarityIndexWriter(Path(directory) / "missing" / "index.fvs", 2)
            self.assertEqual([p.name for p in Path(directory).iterdir()], [path.name])

    def test_final_publication_failure_closes_writer_without_partial_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "blocked.fvs"
            writer = fvs.SimilarityIndexWriter(path, 2)
            writer.add_block([[1.0, 0.0]])
            path.mkdir()  # Deterministically prevent replacing it with a file.
            with self.assertRaises(OSError):
                writer.finish()
            self.assertTrue(writer.closed)
            self.assertFalse(writer.finished)
            self.assertTrue(path.is_dir())
            self.assertEqual(list(path.iterdir()), [])
            with self.assertRaises(ValueError):
                writer.finish()
            self.assertEqual([p.name for p in Path(directory).iterdir()], ["blocked.fvs"])

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_array_layouts_and_caller_mutation_preserve_written_values(self):
        rows = np.asarray(fixture(7, 11))
        padded = np.full((14, 22), np.nan)
        padded[::2, ::2] = rows
        layouts = [np.asfortranarray(rows), rows.astype(np.float32), padded[::2, ::2],
                   rows[::-1, ::-1].copy()[::-1, ::-1], rows.astype(">f8")]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "layouts.fvs"
            for measure in MEASURES:
                expected = fvs.SimilarityIndex(rows, measure).to_bytes()
                for layout in layouts:
                    with fvs.SimilarityIndexWriter(path, np.int64(11), measure) as writer:
                        writer.add_block(layout[:3])
                        writer.add_block(layout[3:])
                    self.assertEqual(path.read_bytes(), expected)
            mutable = rows.copy()
            expected = fvs.SimilarityIndex(mutable, "pearson_correlation").to_bytes()
            with fvs.SimilarityIndexWriter(path, 11, "pearson_correlation") as writer:
                writer.add_block(mutable)
                mutable.fill(np.nan)
            self.assertEqual(path.read_bytes(), expected)


    def test_relative_paths_keep_their_creation_directory_after_cwd_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first"
            second = Path(directory) / "second"
            first.mkdir()
            second.mkdir()
            original = os.getcwd()
            try:
                os.chdir(first)
                complete = fvs.SimilarityIndexWriter("complete.fvs", 2)
                complete.add_block([[1.0, 0.0]])
                os.chdir(second)
                complete.finish()
                self.assertTrue((first / "complete.fvs").is_file())
                self.assertFalse((second / "complete.fvs").exists())

                os.chdir(first)
                canceled = fvs.SimilarityIndexWriter("canceled.fvs", 2)
                canceled.add_block([[0.0, 1.0]])
                abandoned = fvs.SimilarityIndexWriter("abandoned.fvs", 2)
                abandoned.add_block([[1.0, 0.0]])
                os.chdir(second)
                canceled.abort()
                del abandoned
                gc.collect()
            finally:
                os.chdir(original)
            self.assertEqual([path.name for path in first.iterdir()], ["complete.fvs"])
            self.assertEqual(list(second.iterdir()), [])


    def test_independent_writers_can_build_concurrently(self):
        rows = fixture()
        with tempfile.TemporaryDirectory() as directory:
            def write(item):
                number, measure = item
                path = Path(directory) / f"index-{number}.fvs"
                with fvs.SimilarityIndexWriter(path, 31, measure) as writer:
                    for start in range(0, len(rows), 3):
                        writer.add_block(rows[start:start + 3])
                return path.read_bytes()

            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
                actual = list(executor.map(write, enumerate(MEASURES)))
            expected = [fvs.SimilarityIndex(rows, measure).to_bytes() for measure in MEASURES]
            self.assertEqual(actual, expected)
            self.assertEqual(len(list(Path(directory).iterdir())), len(MEASURES))


if __name__ == "__main__":
    unittest.main()

