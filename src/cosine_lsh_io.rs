//! Self-contained persistence for the actual angular buckets and their corpus.

use super::{CosineLshIndex, Table, MAX_BITS, MAX_COEFFICIENTS, MAX_TABLES};
use crate::index::{persistence, Corpus};
use crate::SimilarityMeasure;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

// Version 1: 48-byte header, one complete prepared-cosine snapshot, each
// table's normals in bit order followed by sorted (signature, row) u64 pairs,
// then an FNV-1a checksum covering everything except the checksum itself.
// Version 2 gives header flag bit 0 an explicit plane-presence meaning, so
// all-undefined corpora can retain planes from an earlier generation. Writers
// continue emitting version 1 unless that extra state is needed. The embedded
// corpus determines posting counts; header counts never preallocate bodies.
pub(super) const MAGIC: &[u8; 8] = b"FVSLSH\0\0";
pub(super) const VERSION: u32 = 1;
pub(super) const VERSION_WITH_PLANE_FLAGS: u32 = 2;
pub(super) const HAS_PLANES: u32 = 1;
const HASH_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const HASH_PRIME: u64 = 0x0000_0100_0000_01b3;

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn allocation(error: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::OutOfMemory, error.to_string())
}

fn hash_bytes(hash: &mut u64, bytes: &[u8]) {
    for &byte in bytes {
        *hash = (*hash ^ u64::from(byte)).wrapping_mul(HASH_PRIME);
    }
}

pub(super) struct Encoder<W: Write> {
    inner: BufWriter<W>,
    hash: u64,
}

impl<W: Write> Encoder<W> {
    // Both the angular container and its embedded prepared corpus use the
    // same streaming FNV-1a checksum, with the checksum excluded from itself.
    pub(super) fn new(output: W) -> Self {
        Self { inner: BufWriter::new(output), hash: HASH_OFFSET }
    }

    pub(super) fn start(
        output: W, tables: usize, bits: usize, seed: u64, corpus_bytes: u64, retained_planes: bool,
    ) -> io::Result<Self> {
        let version = if retained_planes { VERSION_WITH_PLANE_FLAGS } else { VERSION };
        let flags = if retained_planes { HAS_PLANES } else { 0 };
        let mut writer = Self::new(output);
        writer.write_all(MAGIC)?;
        writer.write_all(&version.to_le_bytes())?;
        writer.write_all(&flags.to_le_bytes())?;
        writer.write_all(&(tables as u64).to_le_bytes())?;
        writer.write_all(&(bits as u64).to_le_bytes())?;
        writer.write_all(&seed.to_le_bytes())?;
        writer.write_all(&corpus_bytes.to_le_bytes())?;
        Ok(writer)
    }

    pub(super) fn finish(mut self) -> io::Result<()> {
        self.inner.write_all(&self.hash.to_le_bytes())?;
        self.flush()
    }
}

impl<W: Write> Write for Encoder<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let count = self.inner.write(bytes)?;
        hash_bytes(&mut self.hash, &bytes[..count]);
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> { self.inner.flush() }
}

pub(super) struct Decoder<R: Read> {
    inner: BufReader<R>,
    hash: u64,
}

impl<R: Read> Read for Decoder<R> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let count = self.inner.read(bytes)?;
        hash_bytes(&mut self.hash, &bytes[..count]);
        Ok(count)
    }
}

impl<R: Read> Decoder<R> {
    pub(super) fn new(reader: R) -> Self {
        Self { inner: BufReader::new(reader), hash: HASH_OFFSET }
    }

    pub(super) fn read_array<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut bytes = [0; N];
        self.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    pub(super) fn number(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.read_array()?))
    }

    pub(super) fn planes(&mut self, mut count: usize) -> io::Result<Vec<f64>> {
        let mut planes = Vec::new();
        let mut buffer = [0u8; 8192];
        while count != 0 {
            let chunk = count.min(buffer.len() / 8);
            self.read_exact(&mut buffer[..chunk * 8])?;
            planes.try_reserve(chunk).map_err(allocation)?;
            for bytes in buffer[..chunk * 8].chunks_exact(8) {
                let value = f64::from_bits(u64::from_le_bytes(bytes.try_into().expect("eight bytes")));
                if !value.is_finite() || value.abs() > 1.0 {
                    return Err(invalid("invalid LSH hyperplane coefficient"));
                }
                planes.push(value);
            }
            count -= chunk;
        }
        Ok(planes)
    }

    pub(super) fn finish(mut self) -> io::Result<()> {
        let mut checksum = [0; 8];
        self.inner.read_exact(&mut checksum)?;
        if u64::from_le_bytes(checksum) != self.hash {
            return Err(invalid("LSH index checksum mismatch"));
        }
        let mut trailing = [0];
        if self.inner.read(&mut trailing)? != 0 {
            return Err(invalid("trailing bytes after LSH index snapshot"));
        }
        Ok(())
    }
}

impl CosineLshIndex {
    /// Write a self-contained versioned snapshot of the prepared corpus,
    /// hyperplanes, and sorted bucket postings. Loading retains their exact
    /// floating-point bits; it never regenerates planes from the saved seed.
    /// The checksum detects accidental corruption and is not authentication.
    /// A failed stream write may be partial; use [`Self::save`] for replacement.
    pub fn write_to(&self, writer: impl Write) -> io::Result<()> {
        let rows = u64::try_from(self.len()).map_err(|_| invalid("too many LSH rows"))?;
        let dimensions = u64::try_from(self.dimensions())
            .map_err(|_| invalid("too many LSH dimensions"))?;
        // The existing cosine format has a 40-byte header, an f64 norm and
        // D f64 coordinates per row, and an eight-byte checksum.
        let corpus_bytes = dimensions.checked_add(1)
            .and_then(|count| count.checked_mul(rows))
            .and_then(|count| count.checked_mul(8))
            .and_then(|count| count.checked_add(48))
            .ok_or_else(|| invalid("LSH corpus payload size overflows"))?;
        // Every table shares the same plane/posting shape. Ordinary snapshots
        // remain byte-for-byte v1; only retained planes with zero valid rows
        // need v2's explicit presence flag.
        let retained_planes = self.tables[0].postings.is_empty() && !self.tables[0].planes.is_empty();
        let mut writer = Encoder::start(writer, self.tables.len(), self.bits, self.seed,
            corpus_bytes, retained_planes)?;
        self.index.write_to(&mut writer)?;
        for table in self.tables.iter() {
            for &coefficient in &table.planes {
                writer.write_all(&coefficient.to_bits().to_le_bytes())?;
            }
            for &(signature, row) in &table.postings {
                writer.write_all(&signature.to_le_bytes())?;
                writer.write_all(&(row as u64).to_le_bytes())?;
            }
        }
        writer.finish()
    }

    /// Restore an angular index without re-preparing the corpus, drawing
    /// random planes, or sorting postings. The complete stream is validated
    /// before the index is returned, including every posting's signature and
    /// its original row. Unknown formats, invalid shapes, duplicate/missing
    /// postings, corruption, truncation, and trailing bytes are rejected.
    /// Allocation grows only after input bytes have been read, and retains
    /// the loaded index plus bounded I/O buffers without a second corpus copy.
    /// Signature validation costs O(tables * bits * dimensions * valid rows).
    pub fn read_from(reader: impl Read) -> io::Result<Self> {
        let mut reader = Decoder::new(reader);
        if &reader.read_array::<8>()? != MAGIC { return Err(invalid("invalid LSH index magic")); }
        let version = u32::from_le_bytes(reader.read_array()?);
        if version != VERSION && version != VERSION_WITH_PLANE_FLAGS {
            return Err(invalid("unsupported LSH index format version"));
        }
        let flags = u32::from_le_bytes(reader.read_array()?);
        if (version == VERSION && flags != 0) || flags & !HAS_PLANES != 0 {
            return Err(invalid("invalid LSH index reserved flags"));
        }
        let tables = usize::try_from(reader.number()?).map_err(|_| invalid("LSH table count overflows"))?;
        let bits = usize::try_from(reader.number()?).map_err(|_| invalid("LSH bit count overflows"))?;
        if !(1..=MAX_TABLES).contains(&tables) || !(1..=MAX_BITS).contains(&bits) {
            return Err(invalid("invalid LSH table or bit count"));
        }
        let seed = reader.number()?;
        let corpus_bytes = reader.number()?;
        if corpus_bytes < 48 { return Err(invalid("invalid LSH corpus payload length")); }
        let index = {
            let mut bounded = (&mut reader).take(corpus_bytes);
            let mut snapshot = persistence::SnapshotReader::new(&mut bounded)?;
            if snapshot.measure() != SimilarityMeasure::CosineSimilarity {
                return Err(invalid("LSH snapshot requires a prepared cosine corpus"));
            }
            if snapshot.dimensions() > MAX_COEFFICIENTS / (tables * bits) {
                return Err(invalid("LSH snapshot has too many hyperplane coefficients"));
            }
            let index = snapshot.read_chunk(snapshot.len())?;
            snapshot.finish()?;
            if bounded.limit() != 0 {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated LSH corpus payload"));
            }
            index
        };
        let Corpus::Coordinates { candidates, prepared_norms: Some(norms) } = index.corpus.as_ref()
            else { unreachable!("validated cosine snapshots contain prepared coordinates") };
        let valid_rows = norms.iter().filter(|&&norm| norm.is_finite() && norm > 0.0).count();
        let dimensions = index.dimensions();
        let has_planes = if version == VERSION { valid_rows != 0 } else { flags & HAS_PLANES != 0 };
        if (valid_rows != 0 && !has_planes) || (has_planes && dimensions == 0) {
            return Err(invalid("LSH plane flags do not match the corpus shape"));
        }
        let plane_count = if has_planes { bits * dimensions } else { 0 };
        let mut restored = Vec::new();
        for _ in 0..tables {
            let planes = reader.planes(plane_count)?;
            if plane_count != 0 {
                for plane in planes.chunks_exact(dimensions) {
                    let squared_norm: f64 = plane.iter().map(|&value| value * value).sum();
                    let tolerance = 8.0 * f64::EPSILON * dimensions as f64;
                    if (squared_norm - 1.0).abs() > tolerance {
                        return Err(invalid("LSH hyperplane is not unit length"));
                    }
                }
            }
            let mut table = Table { planes, postings: Vec::new() };
            for _ in 0..valid_rows {
                let signature = reader.number()?;
                let row = usize::try_from(reader.number()?).map_err(|_| invalid("LSH posting row overflows"))?;
                if row >= index.len() || !norms[row].is_finite() || norms[row] <= 0.0 {
                    return Err(invalid("LSH posting refers to an invalid corpus row"));
                }
                let posting = (signature, row);
                if table.postings.last().is_some_and(|&last| last >= posting) {
                    return Err(invalid("LSH postings are not strictly ordered"));
                }
                if table.signature(candidates.row(row), |_, _| {}) != signature {
                    return Err(invalid("LSH posting signature does not match its corpus row"));
                }
                // A valid row has exactly one signature. Strict lexicographic
                // ordering plus signature verification disallows duplicates;
                // exactly valid_rows entries therefore also proves coverage.
                table.postings.try_reserve(1).map_err(allocation)?;
                table.postings.push(posting);
            }
            restored.try_reserve(1).map_err(allocation)?;
            restored.push(table);
        }
        reader.finish()?;
        Ok(Self { index, tables: std::sync::Arc::new(restored), bits, seed })
    }

    /// Sync a private sibling temporary file, then atomically replace the
    /// destination. Failed saves preserve the existing file and clean up the
    /// temporary. Existing permission bits are preserved; new Unix files use
    /// mode 0600. The parent directory must already exist.
    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        persistence::write_atomically(path.as_ref(), |file| self.write_to(file))
    }

    /// Load a self-contained angular-index snapshot from a file.
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::read_from(File::open(path)?)
    }
}
