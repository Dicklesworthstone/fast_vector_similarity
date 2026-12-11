//! Reusable prepared medoids and bounded prediction over incoming corpora.

use super::{allocation, anchors::Anchor, pinned::PinnedSnapshot, SimilarityIndexReader};
use crate::{
    index::Corpus, pairwise::prepare_pairwise_queries, SimilarityIndex, SimilarityMeasure,
};
use ndarray::Array2;
use rayon::prelude::*;
use std::{fs::File, io, iter::FusedIterator, path::Path, sync::Arc};

fn input(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

fn block_size(rows: usize) -> io::Result<()> {
    if rows == 0 {
        Err(input("block_rows must be positive"))
    } else {
        Ok(())
    }
}

fn filled<T: Clone>(count: usize, value: T) -> io::Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(allocation)?;
    values.resize(count, value);
    Ok(values)
}

// Allocate only the selected rows after validating the source. Row copying
// uses the ordinary prepared-edit path; norms, ranks and histograms are never
// reconstructed from already prepared coordinates.
fn representative_storage(
    rows: usize,
    dimensions: usize,
    measure: SimilarityMeasure,
) -> io::Result<SimilarityIndex> {
    let matrix = || {
        let cells = rows
            .checked_mul(dimensions)
            .filter(|&cells| cells <= isize::MAX as usize / std::mem::size_of::<f64>())
            .filter(|_| rows <= isize::MAX as usize && dimensions <= isize::MAX as usize)
            .ok_or_else(|| allocation("medoid representation is too large"))?;
        Array2::from_shape_vec((rows, dimensions), filled(cells, 0.0)?).map_err(allocation)
    };
    let corpus = match measure {
        SimilarityMeasure::NormalizedMutualInformation
        | SimilarityMeasure::JensenShannonDependencyMeasure => Corpus::Histograms {
            rows: filled(rows, None)?,
            dimensions,
        },
        SimilarityMeasure::HoeffdingD => Corpus::Ranks {
            ranks: matrix()?,
            valid: (dimensions >= 5).then(|| filled(rows, false)).transpose()?,
        },
        _ => Corpus::Coordinates {
            candidates: matrix()?,
            prepared_norms: matches!(
                measure,
                SimilarityMeasure::CosineSimilarity
                    | SimilarityMeasure::SpearmanRho
                    | SimilarityMeasure::PearsonCorrelation
            )
            .then(|| filled(rows, f64::NAN))
            .transpose()?,
        },
    };
    Ok(SimilarityIndex {
        corpus: Arc::new(corpus),
        measure,
    })
}

fn ordered_medoids(medoids: &[usize], training_rows: usize) -> io::Result<Vec<(usize, usize)>> {
    if medoids.is_empty() {
        return Err(input(
            "medoids must contain distinct, in-bounds training row IDs and cannot be empty",
        ));
    }
    let mut ordered = Vec::new();
    ordered
        .try_reserve_exact(medoids.len())
        .map_err(allocation)?;
    ordered.extend(
        medoids
            .iter()
            .copied()
            .enumerate()
            .map(|(slot, id)| (id, slot)),
    );
    ordered.sort_unstable();
    if ordered.last().is_some_and(|&(id, _)| id >= training_rows)
        || ordered.windows(2).any(|pair| pair[0].0 == pair[1].0)
    {
        return Err(input(
            "medoids must contain distinct, in-bounds training row IDs",
        ));
    }
    Ok(ordered)
}

struct ModelData {
    representatives: SimilarityIndex,
    medoids: Vec<usize>,
    // Sorted original IDs determine ties; the slot remains in caller order.
    anchors: Vec<(usize, Anchor)>,
    training_rows: usize,
    seed: u64,
}

/// Assignments to one immutable set of medoids, in query row order.
#[derive(Debug, Clone, PartialEq)]
pub struct MedoidPrediction {
    /// Each label indexes [`MedoidModel::medoids`] in its original cluster order.
    pub labels: Vec<usize>,
    /// Score-complement distance to the assigned representative for each row.
    pub distances: Vec<f64>,
    /// Sum of `distances`, accumulated in query row order.
    pub inertia: f64,
}

/// A reusable fitted medoid set owning only its prepared representatives.
///
/// Construct from the medoid IDs and seed returned by any saved-index fit.
/// The complete training snapshot validates before construction succeeds;
/// afterwards no source file, unselected vectors or training labels are held.
/// Clones and prediction iterators share the immutable O(k*d) representation
/// and owned metric preparations rather than copying or preparing it again.
///
/// Pair distances use the training fit's unordered-pair seed convention and
/// original row IDs. Query IDs are a contiguous range starting at `row_offset`.
/// An omitted offset starts at `training_rows`, treating the input as new data
/// appended after the training corpus. For later batches or separate shards,
/// pass their actual global offsets so distinct rows retain distinct streams.
///
/// Passing an offset inside the training range asserts those original row
/// identities; use zero to predict the original training snapshot. A medoid
/// owns its original row with distance zero, even for undefined or duplicate
/// vectors. This is an identity assertion, not a check that the supplied row
/// has the same coordinates. Other ties favor the lowest original medoid ID.
/// Non-medoid queries must have finite distances to every representative.
#[derive(Clone)]
pub struct MedoidModel {
    inner: Arc<ModelData>,
}

impl MedoidModel {
    /// Extract distinct training medoids without retaining the full corpus.
    ///
    /// IDs keep the supplied cluster-slot order. The source is pinned and
    /// completely validated before and after extraction; selected prepared
    /// rows are copied exactly, including legacy representations and undefined
    /// rows. A random seed is chosen once if omitted and exposed by `seed()`;
    /// pass the original fit's seed to reproduce its assignments.
    /// Peak memory is O(k*d + b*d + k) plus metric working storage.
    pub fn from_file(
        path: impl AsRef<Path>,
        medoids: &[usize],
        seed: Option<u64>,
        block_rows: usize,
    ) -> io::Result<Self> {
        block_size(block_rows)?;
        let (mut source, reader) = PinnedSnapshot::open(path)?;
        let ordered = ordered_medoids(medoids, source.len())?;
        source.drain_pass(reader, block_rows)?;
        let mut representatives =
            representative_storage(medoids.len(), source.dimensions(), source.measure())?;
        let mut reader = source.reader()?;
        let mut selected = ordered.as_slice();
        while let Some(&(first, _)) = selected.first() {
            let next = reader.len() - reader.remaining_rows();
            PinnedSnapshot::skip_rows(&mut reader, first - next, block_rows)?;
            let count = selected
                .windows(2)
                .take(block_rows - 1)
                .take_while(|pair| pair[1].0 == pair[0].0 + 1)
                .count()
                + 1;
            let rows = reader.read_chunk(count)?;
            let edits: Vec<_> = selected[..count]
                .iter()
                .enumerate()
                .map(|(local, &(_, slot))| (slot, Some(local)))
                .collect();
            representatives.edit_decoded_chunk(0, &edits, Some(&rows));
            selected = &selected[count..];
        }
        source.drain_pass(reader, block_rows)?;
        Self::from_prepared(
            representatives,
            medoids.to_vec(),
            source.len(),
            seed.unwrap_or_else(rand::random),
        )
    }

    // Used by persistence after its complete nested snapshot and outer metadata
    // have validated. All invariants are checked again before creating scorers.
    pub(super) fn from_prepared(
        representatives: SimilarityIndex,
        medoids: Vec<usize>,
        training_rows: usize,
        seed: u64,
    ) -> io::Result<Self> {
        if representatives.len() != medoids.len() {
            return Err(input("representative count does not match the medoid IDs"));
        }
        let ordered = ordered_medoids(&medoids, training_rows)?;
        let anchors = ordered
            .into_iter()
            .map(|(id, slot)| {
                (
                    slot,
                    Anchor::from_prepared(&representatives, slot, id, seed),
                )
            })
            .collect();
        Ok(Self {
            inner: Arc::new(ModelData {
                representatives,
                medoids,
                anchors,
                training_rows,
                seed,
            }),
        })
    }

    pub(super) fn representatives(&self) -> &SimilarityIndex {
        &self.inner.representatives
    }

    /// Original training row IDs in cluster-slot order.
    pub fn medoids(&self) -> &[usize] {
        &self.inner.medoids
    }

    pub fn training_rows(&self) -> usize {
        self.inner.training_rows
    }

    pub fn dimensions(&self) -> usize {
        self.inner.representatives.dimensions()
    }

    pub fn measure(&self) -> SimilarityMeasure {
        self.inner.representatives.measure()
    }

    pub fn seed(&self) -> u64 {
        self.inner.seed
    }

    fn query_offset(&self, offset: Option<usize>, count: usize) -> io::Result<usize> {
        let offset = offset.unwrap_or(self.training_rows());
        offset
            .checked_add(count)
            .ok_or_else(|| input("query row IDs overflow usize"))?;
        Ok(offset)
    }

    fn validate_schema(&self, dimensions: usize, measure: SimilarityMeasure) -> io::Result<()> {
        if dimensions != self.dimensions() {
            return Err(input(format!(
                "query index has {dimensions} coordinates; model expects {}",
                self.dimensions()
            )));
        }
        if measure != self.measure() {
            return Err(input(format!(
                "query index uses {measure}; model uses {}",
                self.measure()
            )));
        }
        Ok(())
    }

    /// Prepare raw rows once and predict their cluster slots and distances.
    /// Use `predict_index` to reuse a prepared query corpus.
    pub fn predict(
        &self,
        queries: Array2<f64>,
        row_offset: Option<usize>,
    ) -> io::Result<MedoidPrediction> {
        self.validate_schema(queries.ncols(), self.measure())?;
        let offset = self.query_offset(row_offset, queries.nrows())?;
        self.predict_index(&SimilarityIndex::new(queries, self.measure()), Some(offset))
    }

    /// Assign prepared queries without constructing an n-by-k score matrix.
    ///
    /// Metrics and dimensions must match, including empty inputs. IDs are
    /// `row_offset + local_row`; the default is `training_rows`. Distances are
    /// max(0, 1 - similarity), with original medoid rows owning themselves.
    /// Every other row must have a finite distance to every medoid or the
    /// complete call fails with the offending original IDs. Results match a
    /// fit's assignment when both inputs carry the original row identities.
    /// At most n*k pair distances are scored. Additional memory is O(n*d + n) in the worst
    /// case for owned lower-endpoint query preparations, plus metric scratch.
    /// The medoid model itself is shared unchanged across calls and threads.
    pub fn predict_index(
        &self,
        queries: &SimilarityIndex,
        row_offset: Option<usize>,
    ) -> io::Result<MedoidPrediction> {
        self.validate_schema(queries.dimensions(), queries.measure())?;
        let offset = self.query_offset(row_offset, queries.len())?;
        let last_medoid = self
            .inner
            .anchors
            .last()
            .expect("nonempty medoids")
            .1
            .original;
        let scorers =
            (offset < last_medoid).then(|| prepare_pairwise_queries(queries, offset, self.seed()));
        let mut labels = filled(queries.len(), 0)?;
        let mut distances = filled(queries.len(), 0.0)?;
        labels
            .par_iter_mut()
            .zip(distances.par_iter_mut())
            .enumerate()
            .try_for_each(|(local, (label, nearest))| {
                let row = offset + local;
                if let Ok(position) = self
                    .inner
                    .anchors
                    .binary_search_by_key(&row, |(_, anchor)| anchor.original)
                {
                    *label = self.inner.anchors[position].0;
                    return Ok(());
                }
                *nearest = f64::INFINITY;
                for (slot, anchor) in &self.inner.anchors {
                    let distance = anchor.distance(queries, local, row, scorers.as_deref());
                    if !distance.is_finite() {
                        return Err(super::invalid(&format!(
                            "undefined medoid prediction distance for rows {} and {}",
                            row.min(anchor.original),
                            row.max(anchor.original)
                        )));
                    }
                    if distance < *nearest {
                        *label = *slot;
                        *nearest = distance;
                    }
                }
                Ok(())
            })?;
        let inertia = distances
            .iter()
            .fold(0.0, |total, &distance| total + distance);
        Ok(MedoidPrediction {
            labels,
            distances,
            inertia,
        })
    }

    /// Predict a saved prepared corpus in bounded batches.
    ///
    /// The iterator owns a shared model and one pinned file handle. Each item
    /// is `(local_file_row_offset, prediction)`; metric IDs begin at the
    /// chosen global `row_offset`, defaulting to `training_rows`. Internal
    /// batches automatically advance that global offset. Working memory is
    /// O(k*d + b*d + b), plus metric scratch, with no full query result held.
    /// Stage outputs until exhaustion or a successful `finish()` validates
    /// the complete file. Opening reads only its header and never allocates
    /// by the declared total row count.
    pub fn predict_file(
        &self,
        path: impl AsRef<Path>,
        row_offset: Option<usize>,
        block_rows: usize,
    ) -> io::Result<MedoidFilePredictions> {
        block_size(block_rows)?;
        let reader = SimilarityIndexReader::open(path, block_rows)?;
        self.validate_schema(reader.dimensions(), reader.measure())?;
        let row_offset = self.query_offset(row_offset, reader.total_rows())?;
        Ok(MedoidFilePredictions {
            model: Some(self.clone()),
            reader,
            row_offset,
            state: State::Open,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Open,
    Validated,
    Closed,
    Failed,
}

/// Bounded predictions from a saved corpus, retaining only the current batch.
///
/// The file handle stays pinned across pathname replacement. Its contents
/// must remain unchanged while read. Each result owns its labels/distances;
/// no earlier results are retained. Earlier batches are provisional until
/// exhaustion or `finish` validates every record, checksum and exact EOF.
/// The last batch is withheld on late validation failure. Errors are yielded
/// once and fuse iteration. `close` and Drop release resources without reading
/// unread rows, and never claim validation. There is no header-based size hint.
pub struct MedoidFilePredictions {
    model: Option<MedoidModel>,
    reader: SimilarityIndexReader<File>,
    row_offset: usize,
    state: State,
}

impl MedoidFilePredictions {
    pub fn total_rows(&self) -> usize {
        self.reader.total_rows()
    }

    pub fn rows_read(&self) -> usize {
        self.reader.rows_read()
    }

    pub fn row_offset(&self) -> usize {
        self.row_offset
    }

    pub fn block_rows(&self) -> usize {
        self.reader.chunk_rows()
    }

    pub fn dimensions(&self) -> usize {
        self.reader.dimensions()
    }

    pub fn measure(&self) -> SimilarityMeasure {
        self.reader.measure()
    }

    pub fn is_closed(&self) -> bool {
        self.state != State::Open
    }

    pub fn is_validated(&self) -> bool {
        self.state == State::Validated
    }

    /// Validate unread input without computing any remaining predictions.
    /// Success is idempotent and releases the source and shared model.
    /// A previous close or error cannot later claim successful validation.
    pub fn finish(&mut self) -> io::Result<()> {
        match self.state {
            State::Validated => return Ok(()),
            State::Closed | State::Failed => {
                return Err(input(
                    "medoid prediction iterator is closed without complete validation",
                ));
            }
            State::Open => {}
        }
        match self.reader.finish() {
            Ok(()) => {
                self.model = None;
                self.state = State::Validated;
                Ok(())
            }
            Err(error) => {
                self.fail();
                Err(error)
            }
        }
    }

    /// Release the source and model without consuming unread rows.
    pub fn close(&mut self) {
        self.reader.close();
        self.model = None;
        if self.state == State::Open {
            self.state = State::Closed;
        }
    }

    fn fail(&mut self) {
        self.close();
        self.state = State::Failed;
    }
}

impl Iterator for MedoidFilePredictions {
    type Item = io::Result<(usize, MedoidPrediction)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.state != State::Open {
            return None;
        }
        let (offset, index) = match self.reader.next() {
            Some(Ok(batch)) => batch,
            Some(Err(error)) => {
                self.fail();
                return Some(Err(error));
            }
            None => {
                debug_assert!(self.reader.is_validated());
                self.model = None;
                self.state = State::Validated;
                return None;
            }
        };
        let prediction = self
            .model
            .as_ref()
            .expect("open predictions retain their model")
            .predict_index(&index, Some(self.row_offset + offset));
        match prediction {
            Ok(prediction) => {
                if self.reader.is_validated() {
                    self.model = None;
                    self.state = State::Validated;
                }
                Some(Ok((offset, prediction)))
            }
            Err(error) => {
                self.fail();
                Some(Err(error))
            }
        }
    }
}

impl FusedIterator for MedoidFilePredictions {}
