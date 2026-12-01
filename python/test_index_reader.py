"""Bounded prepared-index reading composes with saved-query search and writers."""

from concurrent.futures import ThreadPoolExecutor
import gc
import operator
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import fast_vector_similarity as fvs


MEASURES = (
    "spearman_rho", "kendall_tau", "approximate_distance_correlation",
    "jensen_shannon_dependency_measure", "hoeffding_d", "normalized_mutual_information",
    "cosine_similarity", "distance_correlation", "pearson_correlation",
)


def fixture(count=8, dimensions=31):
    rows = [[float((c * c + (r + 3) * c + 11 * r) % 29 - 14)
             for c in range(dimensions)] for r in range(count)]
    if count > 1:
        rows[1] = [3.] * dimensions
    return rows


def with_checksum(body):
    value = 0xcbf29ce484222325
    for byte in body:
        value = ((value ^ byte) * 0x100000001b3) & ((1 << 64) - 1)
    return bytes(body) + struct.pack("<Q", value)


def legacy_hoeffding(rows):
    width = len(rows[0]) if rows else 0
    body = struct.pack("<8sI4BQQQ", b"FVSIDX\0\0", 1, 5, 0, 0, 0,
                       len(rows), width, len(rows) * width * 8)
    body += b"".join(struct.pack("<d", v) for row in rows for v in row)
    return with_checksum(body)


class IndexReaderTests(unittest.TestCase):
    def test_every_metric_chunks_reconstruct_bytes_and_search_candidate_files(self):
        queries, candidates = fixture(), fixture(11)
        with tempfile.TemporaryDirectory() as folder:
            query_path = Path(folder) / "queries.fvs"
            candidate_path = Path(folder) / "candidates.fvs"
            copy_path = Path(folder) / "copy.fvs"
            for measure in MEASURES:
                source = fvs.SimilarityIndex(queries, measure)
                target = fvs.SimilarityIndex(candidates, measure)
                source.save(query_path)
                target.save(candidate_path)
                expected = target.top_k_index(source, 4, seed=817)
                for chunk_rows in (1, 3, 100):
                    with self.subTest(measure=measure, chunk_rows=chunk_rows):
                        seen = 0
                        # The reader validates before the writer publishes.
                        with fvs.SimilarityIndexWriter(copy_path, 31, measure) as writer:
                            with fvs.SimilarityIndexReader(query_path, chunk_rows) as reader:
                                self.assertIs(iter(reader), reader)
                                self.assertEqual((reader.total_rows, reader.rows_read, reader.dimensions,
                                                  reader.similarity_measure, reader.chunk_rows),
                                                 (8, 0, 31, measure, chunk_rows))
                                self.assertFalse(reader.closed)
                                self.assertFalse(reader.validated)
                                self.assertEqual(operator.length_hint(reader), 0)
                                with self.assertRaises(TypeError):
                                    len(reader)
                                for offset, index in reader:
                                    self.assertIsInstance(index, fvs.SimilarityIndex)
                                    self.assertEqual(offset, seen)
                                    self.assertLessEqual(len(index), chunk_rows)
                                    seen += len(index)
                                    self.assertEqual(reader.rows_read, seen)
                                    self.assertEqual(reader.validated, seen == reader.total_rows)
                                    self.assertEqual(index.to_bytes(), fvs.SimilarityIndex(
                                        queries[offset:seen], measure).to_bytes())
                                    writer.add_index(index)
                                    search = fvs.StreamingTopKMany.from_index(index, 4, seed=817)
                                    del index
                                    search.add_file(candidate_path, chunk_rows=2)
                                    self.assertEqual(search.matches(), expected[offset:seen])
                        self.assertEqual(seen, len(queries))
                        self.assertTrue(reader.closed and reader.validated)
                        reader.finish()
                        self.assertEqual(copy_path.read_bytes(), source.to_bytes())

    def test_query_offsets_keep_seeded_self_search_correct_above_sampling_cap(self):
        rows = fixture(6, 1031)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "corpus.fvs"
            for measure in ("approximate_distance_correlation", "jensen_shannon_dependency_measure"):
                index = fvs.SimilarityIndex(rows, measure)
                index.save(path)
                expected = index.top_k_index(index, 4, seed=2**64-1, exclude_indices=list(range(len(rows))))
                for chunk_rows in (1, 4):
                    with fvs.SimilarityIndexReader(path, chunk_rows) as reader:
                        for offset, queries in reader:
                            search = fvs.StreamingTopKMany.from_index(queries, 4, seed=2**64-1)
                            search.add_file(path, chunk_rows=2,
                                            exclude_indices=list(range(offset, offset + len(queries))))
                            self.assertEqual(search.matches(), expected[offset:offset + len(queries)])

    def test_final_chunk_is_withheld_and_late_errors_are_fused(self):
        rows = fixture(3, 6)
        saved = fvs.SimilarityIndex(rows, "hoeffding_d").to_bytes()
        corrupt = bytearray(saved)
        corrupt[-1] ^= 1
        semantic = bytearray(saved[:-8])
        last = 40 + 2 * (1 + 6 * 8)
        semantic[last + 1:last + 9] = struct.pack("<d", 0.)
        cases = (bytes(corrupt), saved[:-3], saved + b"x", with_checksum(semantic))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.fvs"
            for data in cases:
                path.write_bytes(data)
                reader = fvs.SimilarityIndexReader(path, 1)
                self.assertEqual(next(reader)[0], 0)
                self.assertEqual(next(reader)[0], 1)
                self.assertFalse(reader.validated)
                with self.assertRaises(ValueError):
                    next(reader)
                self.assertTrue(reader.closed)
                self.assertFalse(reader.validated)
                with self.assertRaises(StopIteration):
                    next(reader)
                with self.assertRaises(ValueError):
                    reader.finish()
                one = fvs.SimilarityIndexReader(path, 100)
                with self.assertRaises(ValueError):
                    next(one)
                with self.assertRaises(StopIteration):
                    next(one)

    def test_context_finish_validates_unread_tail_before_atomic_writer_publication(self):
        rows = fixture()
        saved = fvs.SimilarityIndex(rows, "spearman_rho").to_bytes()
        corrupt = bytearray(saved)
        corrupt[-1] ^= 1
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.fvs"
            target = Path(folder) / "target.fvs"
            source.write_bytes(corrupt)
            old = fvs.CosineIndex([[1., 0.]])
            old.save(target)
            previous = target.read_bytes()
            with self.assertRaises(ValueError):
                with fvs.SimilarityIndexWriter(target, 31, "spearman_rho") as writer:
                    with fvs.SimilarityIndexReader(source, 2) as reader:
                        _, index = next(reader)
                        writer.add_index(index)
                        # Unread corrupt suffix is checked on reader exit.
            self.assertTrue(reader.closed)
            self.assertFalse(reader.validated)
            self.assertEqual(target.read_bytes(), previous)
            self.assertFalse(any(p.name.startswith(".fvs-index-") for p in Path(folder).iterdir()))

            source.write_bytes(saved)
            with fvs.SimilarityIndexWriter(target, 31, "spearman_rho") as writer:
                with fvs.SimilarityIndexReader(source, 2) as reader:
                    _, index = next(reader)
                    writer.add_index(index)
            self.assertEqual(reader.rows_read, len(rows))
            self.assertTrue(reader.validated)
            self.assertEqual(target.read_bytes(), fvs.SimilarityIndex(rows[:2], "spearman_rho").to_bytes())

    def test_early_close_exception_and_retained_chunks_have_explicit_lifetimes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.fvs"
            rows = fixture(5)
            fvs.SimilarityIndex(rows, "spearman_rho").save(path)
            reader = fvs.SimilarityIndexReader(path, 2)
            offset, retained = next(reader)
            self.assertEqual(offset, 0)
            reader.close()
            reader.close()
            self.assertTrue(reader.closed)
            self.assertFalse(reader.validated)
            self.assertEqual(reader.rows_read, 2)
            with self.assertRaises(ValueError):
                reader.finish()
            with self.assertRaises(ValueError):
                reader.__enter__()
            with self.assertRaises(StopIteration):
                next(reader)
            del reader
            gc.collect()
            self.assertEqual(retained.to_bytes(), fvs.SimilarityIndex(rows[:2], "spearman_rho").to_bytes())

            corrupt = bytearray(path.read_bytes())
            corrupt[-1] ^= 1
            path.write_bytes(corrupt)
            with self.assertRaisesRegex(RuntimeError, "consumer failed"):
                with fvs.SimilarityIndexReader(path, 1) as reader:
                    next(reader)
                    raise RuntimeError("consumer failed")
            self.assertTrue(reader.closed)
            self.assertFalse(reader.validated)
            with self.assertRaises(ValueError):
                with fvs.SimilarityIndexReader(path, 1) as reader:
                    reader.close()

    def test_legacy_empty_and_huge_zero_width_files_keep_schema_without_size_hints(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.fvs"
            rows = fixture(5, 6)
            path.write_bytes(legacy_hoeffding(rows))
            with fvs.SimilarityIndexReader(path, 2) as reader:
                for offset, block in reader:
                    self.assertEqual(block.to_bytes(), fvs.SimilarityIndex(
                        rows[offset:offset + len(block)], "hoeffding_d").to_bytes())
            for measure in MEASURES:
                empty = fvs.SimilarityIndex([], measure, dimensions=13)
                empty.save(path)
                reader = fvs.SimilarityIndexReader(path, 1)
                self.assertFalse(reader.validated)
                with self.assertRaises(StopIteration):
                    next(reader)
                self.assertTrue(reader.validated)
                self.assertEqual((reader.total_rows, reader.dimensions), (0, 13))

            # No payload exists for zero-width raw/prepared Hoeffding rows.
            huge = bytearray(fvs.SimilarityIndex([], "hoeffding_d", dimensions=0).to_bytes()[:-8])
            count = sys.maxsize
            huge[16:24] = struct.pack("<Q", count)
            path.write_bytes(with_checksum(huge))
            reader = fvs.SimilarityIndexReader(path, 2)
            self.assertEqual(reader.total_rows, count)
            self.assertEqual(operator.length_hint(reader), 0)
            offset, block = next(reader)
            self.assertEqual((offset, len(block), block.dimensions), (0, 2, 0))
            reader.finish()
            self.assertEqual(reader.rows_read, count)
            self.assertTrue(reader.validated)

    def test_argument_validation_paths_and_missing_payload_do_not_trust_header_size(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.fvs"
            fvs.CosineIndex([[1., 0.], [0., 1.]]).save(path)
            for supplied in (str(path), os.fsencode(path), path):
                with fvs.SimilarityIndexReader(supplied) as reader:
                    self.assertEqual(reader.chunk_rows, 4096)
                    self.assertEqual(next(reader)[1].top_k([1., 0.], 1), [(0, 1.)])
            for bad in (0, -1, True, 1.5, 2**100):
                with self.subTest(value=bad), self.assertRaises(ValueError):
                    fvs.SimilarityIndexReader(Path(folder) / "missing", bad)
            with self.assertRaises(FileNotFoundError):
                fvs.SimilarityIndexReader(Path(folder) / "missing")
            huge = bytearray(fvs.SimilarityIndex([], "kendall_tau", dimensions=1).to_bytes()[:40])
            claimed_rows = min(100_000_000_000, sys.maxsize // 16)
            huge[16:24] = struct.pack("<Q", claimed_rows)
            huge[32:40] = struct.pack("<Q", claimed_rows * 8)
            path.write_bytes(huge)
            reader = fvs.SimilarityIndexReader(path, 2 * sys.maxsize + 1)
            self.assertEqual(operator.length_hint(reader), 0)
            with self.assertRaises(ValueError):
                next(reader)
            self.assertTrue(reader.closed)

    def test_open_handle_and_concurrent_readers_preserve_source_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.fvs"
            rows = fixture(5)
            source = fvs.SimilarityIndex(rows, "spearman_rho")
            source.save(path)

            def read(_):
                with fvs.SimilarityIndexReader(path, 2) as reader:
                    return [(offset, block.to_bytes()) for offset, block in reader]

            expected = [(i, fvs.SimilarityIndex(rows[i:i + 2], "spearman_rho").to_bytes())
                        for i in range(0, len(rows), 2)]
            with ThreadPoolExecutor(max_workers=3) as pool:
                self.assertEqual(list(pool.map(read, range(6))), [expected] * 6)
            reader = fvs.SimilarityIndexReader(path, 1)
            first = next(reader)[1]
            fvs.CosineIndex([[1., 0.]]).save(path)
            rest = [(offset, block.to_bytes()) for offset, block in reader]
            self.assertTrue(reader.validated)
            self.assertEqual(rest, [(i, fvs.SimilarityIndex(rows[i:i + 1], "spearman_rho").to_bytes())
                                    for i in range(1, len(rows))])
            self.assertEqual(first.to_bytes(), fvs.SimilarityIndex(rows[:1], "spearman_rho").to_bytes())
            self.assertEqual(fvs.SimilarityIndex.load(path).similarity_measure, "cosine_similarity")


if __name__ == "__main__":
    unittest.main()
