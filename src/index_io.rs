//! Versioned persistence for prepared corpora, without re-preparation.

use super::{Corpus, SimilarityIndex};
use crate::{histogram::PreparedHistogram, SimilarityMeasure};
use ndarray::Array2;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;

#[path = "index_writer.rs"]
mod writer;
pub use writer::SimilarityIndexWriter;

#[path = "index_reader.rs"]
mod reader;
pub use reader::SimilarityIndexReader;

#[path = "score_file.rs"]
mod score_file;
pub use score_file::{ScoreFileTiles, ScoreFileTopK};

#[path = "density_clusters.rs"]
mod density_clusters;
pub use density_clusters::{dbscan_file, dbscan_file_many};

#[path = "cluster_medoids.rs"]
mod cluster_medoids;
pub use cluster_medoids::{cluster_medoids_file, k_medoids_file, k_medoids_file_with_k,
    k_medoids_file_with_init, KMedoidsResult};

#[path = "k_medoids_build.rs"]
mod k_medoids_build;
pub use k_medoids_build::{k_medoids_build_file, MedoidBuildResult, MedoidInitialization};

#[path = "k_medoids_pam.rs"]
mod k_medoids_pam;
pub use k_medoids_pam::{k_medoids_pam_file, k_medoids_pam_file_with_k, k_medoids_pam_file_with_init};

#[path = "k_medoids_clara.rs"]
mod k_medoids_clara;
pub use k_medoids_clara::{k_medoids_clara_file, k_medoids_clara_file_with_init, ClaraResult};

#[path = "medoid_model.rs"]
mod medoid_model;
pub use medoid_model::{MedoidFilePredictions, MedoidModel, MedoidPrediction};

#[path = "medoid_model_io.rs"]
mod medoid_model_io;

#[path = "pairwise_anchors.rs"]
mod anchors;

#[path = "silhouette.rs"]
mod silhouette;
pub use silhouette::{silhouette_samples_file, silhouette_samples_file_selected, silhouette_score_file_selected,
    silhouette_score_file, silhouette_scores_file, silhouette_scores_file_selected};

#[path = "matrix_npy.rs"]
mod matrix_npy;
pub use matrix_npy::{write_pairwise_condensed_npy, write_pairwise_matrix_npy, write_score_matrix_npy};

#[path = "pinned_snapshot.rs"]
pub(crate) mod pinned;

#[path = "pairwise_file.rs"]
mod file_tiles;
pub use file_tiles::{PairwiseFileTiles, PairwiseFileTopK};

#[path = "pairwise_file_top_k.rs"]
mod file_top_k;
pub use file_top_k::pairwise_top_k_file;

#[path = "pairwise_file_edges.rs"]
mod file_edges;
pub use file_edges::{PairwiseFileEdges, SimilarityEdge};

#[path = "connected_components.rs"]
mod components;
pub use components::{connected_components_file, single_linkage_file, SingleLinkageForest};

#[path = "threshold_edges.rs"]
mod threshold_edges;

#[path = "score_file_edges.rs"]
mod score_file_edges;
pub use score_file_edges::ScoreFileEdges;

const MAGIC: &[u8; 8] = b"FVSIDX\0\0";
const LEGACY_VERSION: u32 = 1;
const RANK_VERSION: u32 = 2;
const HASH_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const HASH_PRIME: u64 = 0x0000_0100_0000_01b3;
const HISTOGRAM_METADATA: u64 = 21 * 8;
const HEADER_BYTES: u64 = 40;
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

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

// Explicit format identifiers never depend on enum declaration order.
fn metric_id(measure: SimilarityMeasure) -> u8 {
    match measure {
        SimilarityMeasure::SpearmanRho => 1,
        SimilarityMeasure::KendallTau => 2,
        SimilarityMeasure::ApproximateDistanceCorrelation => 3,
        SimilarityMeasure::JensenShannonDependencyMeasure => 4,
        SimilarityMeasure::HoeffdingD => 5,
        SimilarityMeasure::NormalizedMutualInformation => 6,
        SimilarityMeasure::CosineSimilarity => 7,
        SimilarityMeasure::DistanceCorrelation => 8,
        SimilarityMeasure::PearsonCorrelation => 9,
    }
}

fn measure(id: u8) -> io::Result<SimilarityMeasure> {
    SimilarityMeasure::ALL.into_iter().find(|&value| metric_id(value) == id)
        .ok_or_else(|| invalid("unknown index similarity measure"))
}

fn representation(measure: SimilarityMeasure) -> u8 {
    match measure {
        SimilarityMeasure::CosineSimilarity | SimilarityMeasure::SpearmanRho
        | SimilarityMeasure::PearsonCorrelation => 1,
        SimilarityMeasure::NormalizedMutualInformation
        | SimilarityMeasure::JensenShannonDependencyMeasure => 2,
        SimilarityMeasure::HoeffdingD => 3,
        _ => 0,
    }
}

fn coordinate_payload(rows: u64, dimensions: u64, metadata_bytes: u64) -> io::Result<u64> {
    if rows == 0 { return Ok(0); }
    dimensions.checked_mul(8)
        .and_then(|bytes| bytes.checked_add(metadata_bytes))
        .and_then(|bytes| bytes.checked_mul(rows))
        .ok_or_else(|| invalid("index payload size overflows"))
}

fn index_payload(index: &SimilarityIndex) -> io::Result<u64> {
    let rows = u64::try_from(index.len()).map_err(|_| invalid("too many index rows"))?;
    let dimensions = u64::try_from(index.dimensions())
        .map_err(|_| invalid("too many index dimensions"))?;
    match index.corpus.as_ref() {
        Corpus::Coordinates { .. } => {
            coordinate_payload(rows, dimensions, if representation(index.measure) == 1 { 8 } else { 0 })
        }
        // Zero-width Hoeffding rows are necessarily undefined; their shape
        // fully describes them, so no per-row flag or coordinates are needed.
        Corpus::Ranks { .. } => coordinate_payload(rows, dimensions, u64::from(dimensions != 0)),
        Corpus::Histograms { rows, .. } => rows.iter().try_fold(0u64, |total, row| {
            let length = if row.is_some() {
                dimensions.checked_add(HISTOGRAM_METADATA + 1)
            } else { Some(1) };
            length.and_then(|length| total.checked_add(length))
                .ok_or_else(|| invalid("index payload size overflows"))
        }),
    }
}

fn write_header<W: Write>(
    writer: &mut Encoder<W>,
    measure: SimilarityMeasure,
    rows: u64,
    dimensions: u64,
    payload: u64,
) -> io::Result<()> {
    writer.bytes(MAGIC)?;
    let version = if measure == SimilarityMeasure::HoeffdingD { RANK_VERSION } else { LEGACY_VERSION };
    writer.bytes(&version.to_le_bytes())?;
    writer.bytes(&[metric_id(measure), representation(measure), 0, 0])?;
    writer.bytes(&rows.to_le_bytes())?;
    writer.bytes(&dimensions.to_le_bytes())?;
    writer.bytes(&payload.to_le_bytes())
}

fn write_records<W: Write>(index: &SimilarityIndex, writer: &mut Encoder<W>) -> io::Result<()> {
    match index.corpus.as_ref() {
        Corpus::Coordinates { candidates, prepared_norms } => {
            // Raw zero-coordinate rows have no records. Do not walk a huge
            // logical zero-sized matrix merely to write an empty payload.
            if candidates.ncols() == 0 && prepared_norms.is_none() {
                return Ok(());
            }
            for (index, row) in candidates.rows().into_iter().enumerate() {
                if let Some(norms) = prepared_norms { writer.number(norms[index])?; }
                for &value in row { writer.number(value)?; }
            }
        }
        Corpus::Ranks { ranks, valid } => {
            if ranks.ncols() == 0 { return Ok(()); }
            for (index, row) in ranks.rows().into_iter().enumerate() {
                writer.bytes(&[u8::from(valid.as_ref().is_some_and(|valid| valid[index]))])?;
                for &value in row { writer.number(value)?; }
            }
        }
        Corpus::Histograms { rows, .. } => {
            for row in rows {
                if let Some(row) = row {
                    let (labels, probabilities, entropy) = row.stored_parts();
                    writer.bytes(&[1])?;
                    writer.bytes(labels)?;
                    for &probability in probabilities { writer.number(probability)?; }
                    writer.number(entropy)?;
                } else { writer.bytes(&[0])?; }
            }
        }
    }
    Ok(())
}

// Save and incremental construction use the same private sibling files and
// replacement permissions. The incremental writer also reads its final body
// to checksum the completed header without retaining the serialized corpus.
fn create_temporary(
    path: &Path,
    readable: bool,
) -> io::Result<(PathBuf, File, Option<fs::Permissions>)> {
    if path.file_name().is_none() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "index path must name a file"));
    }
    let parent = path.parent().filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let permissions = match fs::metadata(path) {
        Ok(metadata) => Some(metadata.permissions()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => return Err(error),
    };
    for _ in 0..128 {
        let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let temporary = parent.join(format!(".fvs-index-{}-{sequence}.tmp", std::process::id()));
        let mut options = OpenOptions::new();
        options.read(readable).write(true).create_new(true);
        #[cfg(unix)]
        options.mode(0o600);
        match options.open(&temporary) {
            Ok(file) => return Ok((temporary, file, permissions)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::new(io::ErrorKind::AlreadyExists, "could not create temporary index file"))
}

pub(super) fn write_atomically(path: &Path, write: impl FnOnce(&mut File) -> io::Result<()>) -> io::Result<()> {
    let (temporary, mut file, permissions) = create_temporary(path, false)?;
    let result = (|| {
        write(&mut file)?;
        if let Some(permissions) = permissions {
            file.set_permissions(permissions)?;
        }
        file.sync_all()?;
        drop(file);
        fs::rename(&temporary, path)
    })();
    if result.is_err() { let _ = fs::remove_file(&temporary); }
    result
}

impl SimilarityIndex {
    /// Write a versioned little-endian snapshot of the prepared index.
    /// Coordinates, norms, labels and marginals retain their exact float bits.
    /// No raw corpus is reconstructed and no second corpus copy is allocated.
    /// A checksum detects accidental corruption, without authenticating data.
    /// Write errors may leave a partial stream; use save for atomic replacement.
    pub fn write_to(&self, writer: impl Write) -> io::Result<()> {
        let rows = u64::try_from(self.len()).map_err(|_| invalid("too many index rows"))?;
        let dimensions = u64::try_from(self.dimensions())
            .map_err(|_| invalid("too many index dimensions"))?;
        let payload = index_payload(self)?;
        let mut writer = Encoder { inner: BufWriter::new(writer), hash: Some(HASH_OFFSET) };
        write_header(&mut writer, self.measure, rows, dimensions, payload)?;
        write_records(self, &mut writer)?;
        writer.inner.write_all(&writer.hash.expect("snapshot hashing is enabled").to_le_bytes())?;
        writer.inner.flush()
    }

    /// Restore a complete prepared snapshot without normalizing or ranking it
    /// again. Scores, seeded streams, row IDs and empty shapes are preserved.
    /// Legacy version-1 raw Hoeffding rows are ranked once while loading;
    /// subsequent saves write the version-2 prepared-rank representation.
    /// Rejects unknown formats, inconsistent data, overflow, truncation,
    /// checksum failures and trailing bytes. Allocation grows only after bytes
    /// are read; a bogus header cannot reserve a nonexistent huge corpus.
    /// Memory is proportional to the loaded representation plus a bounded
    /// input buffer and one histogram row. The stream must end after the index.
    pub fn read_from(reader: impl Read) -> io::Result<Self> {
        let mut snapshot = SnapshotReader::new(reader)?;
        let index = snapshot.read_chunk(snapshot.len())?;
        snapshot.finish()?;
        Ok(index)
    }

    /// Write and sync a sibling temporary file, then atomically replace the
    /// destination. A failed write leaves an existing file unchanged. Parent
    /// directories must exist; temporary files use exclusive creation and are
    /// removed on reported errors. New Unix snapshots are private (0600);
    /// replacing an existing file preserves its permission bits.
    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let path = path.as_ref();
        write_atomically(path, |file| self.write_to(file))
    }

    /// Load a prepared index from a snapshot file.
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::read_from(File::open(path)?)
    }
}

/// Incremental decoding of the same prepared snapshot format used by load.
/// A chunk owns only its decoded rows; header claims never preallocate storage.
/// Callers must finish validation before adopting results computed from chunks.
pub(crate) struct SnapshotReader<R: Read> {
    decoder: Decoder<R>,
    measure: SimilarityMeasure,
    storage: u8,
    rows: usize,
    dimensions: usize,
    rows_read: usize,
}

impl<R: Read> SnapshotReader<R> {
    pub(crate) fn new(reader: R) -> io::Result<Self> {
        let mut reader = Decoder {
            inner: BufReader::new(reader), hash: HASH_OFFSET, remaining: None,
        };
        if &reader.bytes::<8>()? != MAGIC { return Err(invalid("invalid index magic")); }
        let version = u32::from_le_bytes(reader.bytes()?);
        if !matches!(version, LEGACY_VERSION | RANK_VERSION) {
            return Err(invalid("unsupported index format version"));
        }
        let flags = reader.bytes::<4>()?;
        let measure = measure(flags[0])?;
        let storage = match (version, measure) {
            (LEGACY_VERSION, SimilarityMeasure::HoeffdingD) => 0,
            (LEGACY_VERSION, _) => representation(measure),
            (RANK_VERSION, SimilarityMeasure::HoeffdingD) => 3,
            _ => return Err(invalid("unsupported measure for index format version")),
        };
        if flags[1] != storage || flags[2..] != [0, 0] {
            return Err(invalid("invalid index representation or reserved flags"));
        }
        let rows_u64 = u64::from_le_bytes(reader.bytes()?);
        let dimensions_u64 = u64::from_le_bytes(reader.bytes()?);
        let payload = u64::from_le_bytes(reader.bytes()?);
        let rows = usize::try_from(rows_u64).map_err(|_| invalid("index row count overflows"))?;
        let dimensions = usize::try_from(dimensions_u64)
            .map_err(|_| invalid("index dimensions overflow"))?;
        let _coordinates = rows.checked_mul(dimensions)
            .filter(|&count| count <= isize::MAX as usize / 8)
            .ok_or_else(|| invalid("index shape overflows"))?;
        if rows > isize::MAX as usize || dimensions > isize::MAX as usize {
            return Err(invalid("index axis overflows"));
        }
        if storage != 2 {
            let metadata_bytes = match storage { 1 => 8, 3 => u64::from(dimensions != 0), _ => 0 };
            if payload != coordinate_payload(rows_u64, dimensions_u64, metadata_bytes)? {
                return Err(invalid("index payload length does not match its shape"));
            }
        } else {
            let maximum = dimensions_u64.checked_add(HISTOGRAM_METADATA + 1)
                .and_then(|per_row| per_row.checked_mul(rows_u64))
                .ok_or_else(|| invalid("histogram payload size overflows"))?;
            if payload < rows_u64 || payload > maximum {
                return Err(invalid("histogram payload length does not match its shape"));
            }
        }
        reader.remaining = Some(payload);
        Ok(Self {
            decoder: reader, measure, storage, rows, dimensions, rows_read: 0,
        })
    }

    pub(crate) fn len(&self) -> usize { self.rows }

    pub(crate) fn dimensions(&self) -> usize { self.dimensions }

    pub(crate) fn measure(&self) -> SimilarityMeasure { self.measure }

    pub(crate) fn remaining_rows(&self) -> usize { self.rows - self.rows_read }

    // Raw and Hoeffding zero-coordinate rows contain no payload or metadata.
    // Streaming queries of that dimension are always undefined. Consume their
    // shape at once rather than looping over an arbitrarily large row header.
    pub(crate) fn skip_empty_raw_rows(&mut self) {
        if matches!(self.storage, 0 | 3) && self.dimensions == 0 {
            self.rows_read = self.rows;
        }
    }

    pub(crate) fn read_chunk(&mut self, limit: usize) -> io::Result<SimilarityIndex> {
        let rows = limit.min(self.remaining_rows());
        let dimensions = self.dimensions;
        let measure = self.measure;
        let storage = self.storage;
        // The complete product was checked in new, so every chunk fits too.
        let coordinates = rows * dimensions;
        let reader = &mut self.decoder;
        let corpus = if storage < 2 {
            let mut values = Vec::new();
            let mut norms = (storage == 1).then(Vec::new);
            if let Some(norms) = &mut norms {
                for _ in 0..rows {
                    let norm = reader.number()?;
                    let start = values.len();
                    reader.numbers_into(dimensions, &mut values)?;
                    validate_prepared(measure, &values[start..], norm)?;
                    norms.try_reserve(1).map_err(allocation)?;
                    norms.push(norm);
                }
            } else { reader.numbers_into(coordinates, &mut values)?; }
            let candidates = Array2::from_shape_vec((rows, dimensions), values)
                .map_err(|_| invalid("invalid index matrix shape"))?;
            Corpus::Coordinates { candidates, prepared_norms: norms }
        } else if storage == 3 {
            let mut values = Vec::new();
            let mut valid = (dimensions >= 5).then(Vec::new);
            for _ in 0..if dimensions == 0 { 0 } else { rows } {
                let is_valid = match reader.bytes::<1>()?[0] {
                    0 => false,
                    1 => true,
                    _ => return Err(invalid("invalid Hoeffding row tag")),
                };
                let start = values.len();
                reader.numbers_into(dimensions, &mut values)?;
                let row = &values[start..];
                if is_valid {
                    if !crate::hoeffding::valid_average_ranks(ndarray::ArrayView1::from(row)).map_err(allocation)? {
                        return Err(invalid("invalid prepared Hoeffding ranks"));
                    }
                } else if dimensions >= 5 && row.iter().all(|value| value.is_finite()) {
                    return Err(invalid("invalid undefined Hoeffding row"));
                }
                if let Some(valid) = &mut valid {
                    valid.try_reserve(1).map_err(allocation)?;
                    valid.push(is_valid);
                }
            }
            let ranks = Array2::from_shape_vec((rows, dimensions), values)
                .map_err(|_| invalid("invalid index matrix shape"))?;
            Corpus::Ranks { ranks, valid }
        } else {
            let mut prepared = Vec::new();
            for _ in 0..rows {
                let row = match reader.bytes::<1>()?[0] {
                    0 => None,
                    1 => {
                        let labels = reader.labels(dimensions)?;
                        let mut probabilities = [0.0; 20];
                        for probability in &mut probabilities { *probability = reader.number()?; }
                        let entropy = reader.number()?;
                        Some(PreparedHistogram::from_stored_parts(labels, probabilities, entropy)
                            .ok_or_else(|| invalid("inconsistent prepared histogram"))?)
                    }
                    _ => return Err(invalid("invalid histogram row tag")),
                };
                prepared.try_reserve(1).map_err(allocation)?;
                prepared.push(row);
            }
            Corpus::Histograms { rows: prepared, dimensions }
        };
        self.rows_read += rows;
        if storage == 0 && measure == SimilarityMeasure::HoeffdingD {
            let Corpus::Coordinates { candidates, .. } = corpus else { unreachable!() };
            return Ok(SimilarityIndex::new(candidates, measure));
        }
        Ok(SimilarityIndex { corpus: std::sync::Arc::new(corpus), measure })
    }

    pub(crate) fn finish(self) -> io::Result<()> {
        if self.rows_read != self.rows {
            return Err(invalid("unread rows in index snapshot"));
        }
        let mut reader = self.decoder;
        if reader.remaining != Some(0) { return Err(invalid("unused bytes in index payload")); }
        let mut checksum = [0; 8];
        reader.inner.read_exact(&mut checksum)?;
        if u64::from_le_bytes(checksum) != reader.hash {
            return Err(invalid("index checksum mismatch"));
        }
        let mut trailing = [0];
        if reader.inner.read(&mut trailing)? != 0 {
            return Err(invalid("trailing bytes after index snapshot"));
        }
        Ok(())
    }
}

struct Encoder<W: Write> {
    inner: BufWriter<W>,
    // Incremental construction hashes the finalized header and body together
    // on its bounded reread, so it need not hash discarded per-block streams.
    hash: Option<u64>,
}

impl<W: Write> Encoder<W> {
    fn bytes(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.inner.write_all(bytes)?;
        if let Some(hash) = &mut self.hash { hash_bytes(hash, bytes); }
        Ok(())
    }

    fn number(&mut self, value: f64) -> io::Result<()> {
        self.bytes(&value.to_bits().to_le_bytes())
    }
}

struct Decoder<R: Read> {
    inner: BufReader<R>,
    hash: u64,
    remaining: Option<u64>,
}

impl<R: Read> Decoder<R> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<()> {
        if let Some(remaining) = &mut self.remaining {
            *remaining = remaining.checked_sub(bytes.len() as u64)
                .ok_or_else(|| invalid("index record exceeds declared payload"))?;
        }
        self.inner.read_exact(bytes)?;
        hash_bytes(&mut self.hash, bytes);
        Ok(())
    }

    fn bytes<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut bytes = [0; N];
        self.read(&mut bytes)?;
        Ok(bytes)
    }

    fn number(&mut self) -> io::Result<f64> {
        Ok(f64::from_bits(u64::from_le_bytes(self.bytes()?)))
    }

    fn numbers_into(&mut self, mut count: usize, values: &mut Vec<f64>) -> io::Result<()> {
        let mut buffer = [0u8; 8192];
        while count != 0 {
            let chunk = count.min(buffer.len() / 8);
            self.read(&mut buffer[..chunk * 8])?;
            values.try_reserve(chunk).map_err(allocation)?;
            values.extend(buffer[..chunk * 8].chunks_exact(8).map(|bytes| {
                f64::from_bits(u64::from_le_bytes(bytes.try_into().expect("eight bytes")))
            }));
            count -= chunk;
        }
        Ok(())
    }

    fn labels(&mut self, mut count: usize) -> io::Result<Vec<u8>> {
        let mut labels = Vec::new();
        let mut buffer = [0u8; 8192];
        while count != 0 {
            let chunk = count.min(buffer.len());
            self.read(&mut buffer[..chunk])?;
            if buffer[..chunk].iter().any(|&label| label >= 20) {
                return Err(invalid("histogram label is out of bounds"));
            }
            labels.try_reserve(chunk).map_err(allocation)?;
            labels.extend_from_slice(&buffer[..chunk]);
            count -= chunk;
        }
        Ok(labels)
    }
}

pub(crate) fn validate_prepared(measure: SimilarityMeasure, row: &[f64], norm: f64) -> io::Result<()> {
    // Undefined Rust rows keep original coordinates and a NaN norm.
    if norm.is_nan() {
        let invalid_row = row.is_empty() || row.iter().any(|value| !value.is_finite())
            || if measure == SimilarityMeasure::CosineSimilarity {
                row.iter().all(|&value| value == 0.0)
            } else {
                row.len() < 2 || row.iter().all(|&value| value == row[0])
            };
        return if invalid_row { Ok(()) } else { Err(invalid("invalid undefined prepared row")) };
    }
    if !norm.is_finite() || norm <= 0.0 || row.is_empty()
        || row.iter().any(|value| !value.is_finite()) {
        return Err(invalid("invalid prepared row or norm"));
    }
    let expected = if matches!(measure, SimilarityMeasure::CosineSimilarity | SimilarityMeasure::PearsonCorrelation) {
        if measure == SimilarityMeasure::PearsonCorrelation {
            // Unit-range, centered coordinates span one and sum to zero up to
            // floating-point error. The stored norm uses the cosine kernel.
            let (min, max) = row.iter().fold((1.0_f64, -1.0_f64), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
            let tolerance = 4.0 * f64::EPSILON;
            let mut sum = crate::cosine::CompensatedSum::default();
            for &v in row { sum.add(v); }
            if (max - min - 1.0).abs() > tolerance || min < -1.0 || max > 1.0
                || sum.total().abs() > tolerance * row.len() as f64 {
                return Err(invalid("invalid centered Pearson coordinates"));
            }
        } else if row.iter().fold(0.0_f64, |max, &value| max.max(value.abs())) != 1.0 {
            return Err(invalid("prepared cosine row is not scaled"));
        }
        // The same compensated squares as preparation, without dividing or
        // mutating stored coordinates (which could change score bits).
        let mut squares = crate::cosine::CompensatedSum::default();
        for &value in row { squares.add(value * value); }
        squares.total().sqrt()
    } else {
        let bound = (row.len() as f64 - 1.0) / 2.0;
        if row.iter().any(|&value| value.abs() > bound || (value * 2.0).fract() != 0.0) {
            return Err(invalid("invalid prepared Spearman ranks"));
        }
        let mut variance = 0.0;
        for &value in row { variance += value * value; }
        variance.sqrt()
    };
    if expected.to_bits() != norm.to_bits() {
        return Err(invalid("prepared norm does not match its coordinates"));
    }
    Ok(())
}
