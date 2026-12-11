//! Portable fitted medoids with exact prepared values and original row identities.

use super::{
    allocation, hash_bytes, index_payload, invalid, medoid_model::MedoidModel, write_atomically,
    SnapshotReader, HASH_OFFSET, HEADER_BYTES,
};
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

// Version 1: magic, version, reserved flags, metric seed, original training
// row count, medoid count, embedded-index byte count (48 bytes altogether),
// the medoid IDs in cluster-slot order, a complete prepared FVS snapshot,
// and an FNV-1a checksum of everything before that final checksum. The
// embedded snapshot owns the metric and dimensions, avoiding two conflicting
// descriptions of the same representatives. Counts never preallocate reads.
const MAGIC: &[u8; 8] = b"FVSMED\0\0";
const VERSION: u32 = 1;
const MODEL_HEADER_BYTES: u64 = 48;

struct ModelWriter<W: Write> {
    inner: BufWriter<W>,
    hash: u64,
}

impl<W: Write> Write for ModelWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let count = self.inner.write(bytes)?;
        hash_bytes(&mut self.hash, &bytes[..count]);
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

struct ModelReader<R: Read> {
    inner: BufReader<R>,
    hash: u64,
}

impl<R: Read> Read for ModelReader<R> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let count = self.inner.read(bytes)?;
        hash_bytes(&mut self.hash, &bytes[..count]);
        Ok(count)
    }
}

impl<R: Read> ModelReader<R> {
    fn read_array<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut bytes = [0; N];
        self.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn number(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.read_array()?))
    }

    fn finish(mut self) -> io::Result<()> {
        let mut checksum = [0; 8];
        self.inner.read_exact(&mut checksum)?;
        if u64::from_le_bytes(checksum) != self.hash {
            return Err(invalid("medoid model checksum mismatch"));
        }
        let mut trailing = [0];
        if self.inner.read(&mut trailing)? != 0 {
            return Err(invalid("trailing bytes after medoid model"));
        }
        Ok(())
    }
}

fn snapshot_bytes(model: &MedoidModel) -> io::Result<u64> {
    index_payload(model.representatives())?
        .checked_add(HEADER_BYTES + 8)
        .ok_or_else(|| invalid("medoid representative payload overflows"))
}

fn model_bytes(count: u64, snapshot: u64) -> io::Result<u64> {
    count
        .checked_mul(8)
        .and_then(|bytes| bytes.checked_add(MODEL_HEADER_BYTES + 8))
        .and_then(|bytes| bytes.checked_add(snapshot))
        .ok_or_else(|| invalid("medoid model size overflows"))
}

impl MedoidModel {
    /// Write a portable fitted model, including prepared representative rows,
    /// their original IDs and cluster-slot order, the training row count, and
    /// the metric seed. The original training file is not needed to load it.
    ///
    /// Prepared values retain their exact bits; loading never re-normalizes,
    /// re-ranks, or re-bins the representatives. This streams the existing
    /// representation with bounded I/O buffers. The checksum detects accidental
    /// corruption, not malicious tampering. A failed writer may contain partial
    /// output; use [`Self::save`] for atomic file replacement.
    pub fn write_to(&self, output: impl Write) -> io::Result<()> {
        let count = u64::try_from(self.medoids().len())
            .map_err(|_| invalid("too many medoid representatives"))?;
        let training_rows = u64::try_from(self.training_rows())
            .map_err(|_| invalid("medoid training row count overflows"))?;
        let snapshot = snapshot_bytes(self)?;
        model_bytes(count, snapshot)?;
        let mut writer = ModelWriter {
            inner: BufWriter::new(output),
            hash: HASH_OFFSET,
        };
        writer.write_all(MAGIC)?;
        writer.write_all(&VERSION.to_le_bytes())?;
        writer.write_all(&0u32.to_le_bytes())?;
        writer.write_all(&self.seed().to_le_bytes())?;
        writer.write_all(&training_rows.to_le_bytes())?;
        writer.write_all(&count.to_le_bytes())?;
        writer.write_all(&snapshot.to_le_bytes())?;
        for &id in self.medoids() {
            let id = u64::try_from(id).map_err(|_| invalid("medoid row ID overflows"))?;
            writer.write_all(&id.to_le_bytes())?;
        }
        self.representatives().write_to(&mut writer)?;
        writer.inner.write_all(&writer.hash.to_le_bytes())?;
        writer.inner.flush()
    }

    /// Load and fully validate one portable fitted model.
    ///
    /// Rejects unknown formats, invalid or duplicate original IDs, inconsistent
    /// representative counts, overflowing lengths, invalid prepared rows,
    /// truncation, either checksum mismatch, and trailing bytes. Untrusted
    /// header counts do not reserve memory before their bytes are read.
    /// Working storage is proportional to the loaded model, not the original
    /// training corpus. The input must end immediately after the model.
    pub fn read_from(input: impl Read) -> io::Result<Self> {
        let mut reader = ModelReader {
            inner: BufReader::new(input),
            hash: HASH_OFFSET,
        };
        if &reader.read_array::<8>()? != MAGIC {
            return Err(invalid("invalid medoid model magic"));
        }
        if u32::from_le_bytes(reader.read_array()?) != VERSION {
            return Err(invalid("unsupported medoid model version"));
        }
        if reader.read_array::<4>()? != [0; 4] {
            return Err(invalid("invalid medoid model reserved flags"));
        }
        let seed = reader.number()?;
        let training_rows = usize::try_from(reader.number()?)
            .map_err(|_| invalid("medoid training row count overflows"))?;
        let count_u64 = reader.number()?;
        let count = usize::try_from(count_u64)
            .map_err(|_| invalid("medoid representative count overflows"))?;
        let snapshot_bytes = reader.number()?;
        if training_rows == 0 || training_rows > isize::MAX as usize {
            return Err(invalid("invalid medoid training row count"));
        }
        if count == 0 || count > training_rows || count > isize::MAX as usize / 8 {
            return Err(invalid("invalid medoid representative count"));
        }
        if snapshot_bytes < HEADER_BYTES + 8 {
            return Err(invalid("invalid medoid representative payload length"));
        }
        model_bytes(count_u64, snapshot_bytes)?;

        let mut ids = Vec::new();
        let mut remaining = count;
        let mut buffer = [0; 8192];
        while remaining != 0 {
            let chunk = remaining.min(buffer.len() / 8);
            reader.read_exact(&mut buffer[..chunk * 8])?;
            ids.try_reserve(chunk).map_err(allocation)?;
            for encoded in buffer[..chunk * 8].chunks_exact(8) {
                let id =
                    usize::try_from(u64::from_le_bytes(encoded.try_into().expect("eight bytes")))
                        .map_err(|_| invalid("medoid row ID overflows"))?;
                if id >= training_rows {
                    return Err(invalid("medoid row ID is outside the training corpus"));
                }
                ids.push(id);
            }
            remaining -= chunk;
        }
        // Check identity metadata before loading the representative body. The
        // model constructor repeats its public invariants when making scorers.
        let mut sorted = Vec::new();
        sorted.try_reserve_exact(ids.len()).map_err(allocation)?;
        sorted.extend_from_slice(&ids);
        sorted.sort_unstable();
        if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(invalid("duplicate medoid row ID"));
        }
        drop(sorted);

        let representatives = {
            let mut bounded = (&mut reader).take(snapshot_bytes);
            let mut snapshot = SnapshotReader::new(&mut bounded)?;
            if snapshot.len() != count {
                return Err(invalid("medoid count does not match representative rows"));
            }
            let representatives = snapshot.read_chunk(count)?;
            snapshot.finish()?;
            if bounded.limit() != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated medoid representative payload",
                ));
            }
            representatives
        };
        reader.finish()?;
        Self::from_prepared(representatives, ids, training_rows, seed).map_err(|error| match error
            .kind()
        {
            io::ErrorKind::InvalidInput => invalid(&error.to_string()),
            _ => error,
        })
    }

    /// Serialize the complete model into a portable byte vector.
    /// For file output, [`Self::save`] avoids allocating this second copy.
    pub fn to_bytes(&self) -> io::Result<Vec<u8>> {
        let count = u64::try_from(self.medoids().len())
            .map_err(|_| invalid("too many medoid representatives"))?;
        let bytes = model_bytes(count, snapshot_bytes(self)?)?;
        let capacity = usize::try_from(bytes)
            .map_err(|_| invalid("medoid model exceeds addressable memory"))?;
        let mut output = Vec::new();
        output.try_reserve_exact(capacity).map_err(allocation)?;
        self.write_to(&mut output)?;
        Ok(output)
    }

    /// Restore a complete portable model from bytes, validating its whole body.
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        Self::read_from(bytes)
    }

    /// Sync a private sibling temporary file, then atomically replace the
    /// destination. Failed writes preserve the previous destination and clean
    /// up temporary files. Existing permissions are retained. New files are
    /// private on Unix. Parent directories must already exist.
    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        write_atomically(path.as_ref(), |file| self.write_to(file))
    }

    /// Load a fitted model independently of its original training snapshot.
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::read_from(File::open(path)?)
    }
}
