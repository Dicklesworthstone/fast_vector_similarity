//! Angular candidate retrieval over a shared, prepared cosine corpus.

use super::{Corpus, SimilarityIndex};
use crate::cosine::prepare_in_place;
use crate::search::validate_dimensions;
use crate::{CandidateSelection, SearchError, SearchOptions, SimilarityMatch, SimilarityMeasure};
use ndarray::{Array1, Array2, ArrayView1, Axis};
use rand::{distributions::Open01, rngs::StdRng, Rng, SeedableRng};
use rayon::prelude::*;
use std::{cmp::Ordering, collections::{BinaryHeap, HashSet}, error::Error, fmt, sync::Arc};

const MAX_TABLES: usize = 64;
const MAX_BITS: usize = 64;
const MAX_COEFFICIENTS: usize = 8_388_608;
const MAX_PROBES_PER_TABLE: usize = 65_536;
const LSH_STREAM: u64 = 0x434f_5349_4e45_4c53;

#[path = "cosine_lsh_many.rs"]
mod many;

#[path = "cosine_lsh_io.rs"]
mod persistence;

#[path = "cosine_lsh_file.rs"]
mod file;
pub use file::{CosineLshFileIndex, CosineLshFileRerankedTopK, CosineLshFileTopK};

#[path = "cosine_lsh_build_file.rs"]
mod build_file;

#[path = "cosine_lsh_prepared.rs"]
mod prepared;

#[path = "cosine_lsh_append.rs"]
mod append;

#[path = "cosine_lsh_edits.rs"]
mod edits;

#[path = "cosine_lsh_rerank.rs"]
mod rerank;

#[path = "cosine_lsh_rerank_prepared.rs"]
mod prepared_rerank;

#[path = "cosine_lsh_union.rs"]
mod union;

#[path = "cosine_lsh_batches.rs"]
mod batches;
pub use batches::CosineLshTopKRows;

/// Invalid angular-index configuration, search dimensions, or filters.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CosineLshError {
    RequiresCosine(SimilarityMeasure),
    InvalidTableCount(usize),
    InvalidBitCount(usize),
    TooManyCoefficients,
    AppendCapacity,
    EditCapacity,
    ReplacementCountMismatch { indices: usize, rows: usize },
    DuplicateReplacementIndex(usize),
    RowIndexOutOfBounds { index: usize, rows: usize },
    RerankRowCountMismatch { expected: usize, actual: usize },
    RerankQueryCountMismatch { expected: usize, actual: usize },
    InvalidProbeCount { probes: usize, maximum: usize },
    InvalidRowRange { start: usize, stop: usize, rows: usize },
    InvalidBatchRows(usize),
    RowOffsetOutOfBounds { offset: usize, start: usize, stop: usize },
    GraphIteratorClosed,
    Search(SearchError),
}

impl fmt::Display for CosineLshError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RequiresCosine(actual) => write!(f, "LSH requires a cosine index, received {actual}"),
            Self::InvalidTableCount(count) => write!(f, "tables must be in 1..={MAX_TABLES}, received {count}"),
            Self::InvalidBitCount(count) => write!(f, "bits must be in 1..={MAX_BITS}, received {count}"),
            Self::TooManyCoefficients => write!(f, "tables * bits * dimensions exceeds {MAX_COEFFICIENTS} hyperplane coefficients"),
            Self::AppendCapacity => write!(f, "appended index exceeds addressable or available memory"),
            Self::EditCapacity => write!(f, "edited index exceeds addressable or available memory"),
            Self::ReplacementCountMismatch { indices, rows } => write!(f, "replacement row count {rows} does not match {indices} row IDs"),
            Self::DuplicateReplacementIndex(index) => write!(f, "replacement row ID {index} occurs more than once"),
            Self::RowIndexOutOfBounds { index, rows } => write!(f, "row ID {index} is outside the corpus of {rows} rows"),
            Self::RerankRowCountMismatch { expected, actual } => write!(f, "reranking index has {actual} rows; expected {expected} rows in the same original order"),
            Self::RerankQueryCountMismatch { expected, actual } => write!(f, "scoring query index has {actual} rows; expected {expected} rows aligned with angular queries"),
            Self::InvalidProbeCount { probes, maximum } => write!(f, "probes_per_table must be in 1..={maximum}, received {probes}"),
            Self::InvalidRowRange { start, stop, rows } => write!(f, "row range {start}..{stop} must satisfy start <= stop <= {rows}"),
            Self::InvalidBatchRows(rows) => write!(f, "batch_rows must be positive and fit an addressable row batch, received {rows}"),
            Self::RowOffsetOutOfBounds { offset, start, stop } => write!(f, "row offset {offset} must be in {start}..={stop}"),
            Self::GraphIteratorClosed => write!(f, "approximate graph iterator is closed"),
            Self::Search(error) => fmt::Display::fmt(error, f),
        }
    }
}

impl Error for CosineLshError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Search(error) => Some(error),
            _ => None,
        }
    }
}

impl From<SearchError> for CosineLshError {
    fn from(error: SearchError) -> Self { Self::Search(error) }
}

/// One nonempty subset of hyperplanes to cross. `last` is a position in the
/// sorted margin array, while `mask` uses the original signature bit numbers.
/// Keeping the prefix cost avoids subtracting nearly equal floating-point
/// sums when replacing the last bit with the next one.
struct Probe {
    cost: f64,
    prefix_cost: f64,
    mask: u64,
    last: usize,
}

impl PartialEq for Probe {
    fn eq(&self, other: &Self) -> bool { self.cmp(other) == Ordering::Equal }
}
impl Eq for Probe {}
impl PartialOrd for Probe {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
}
impl Ord for Probe {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap is a max heap; reverse both keys for cheapest-first
        // traversal and a deterministic original-bit tie break.
        other.cost.total_cmp(&self.cost).then_with(|| other.mask.cmp(&self.mask))
    }
}

#[derive(Default)]
struct Table {
    // Unit-length Gaussian normals stored in bit order, one contiguous row per bit.
    planes: Vec<f64>,
    // Sorted by signature then row ID. Storage scales with rows even for 64-bit keys.
    postings: Vec<(u64, usize)>,
}

impl Table {
    fn with_planes(dimensions: usize, bits: usize, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut planes = vec![0.0; bits * dimensions];
        // Box-Muller generates two independent standard normal coordinates per draw.
        for pair in planes.chunks_mut(2) {
            let u: f64 = rng.sample(Open01);
            let radius = (-2.0 * u.ln()).sqrt();
            let angle = std::f64::consts::TAU * rng.gen::<f64>();
            let (sin, cos) = angle.sin_cos();
            pair[0] = radius * cos;
            if pair.len() == 2 { pair[1] = radius * sin; }
        }
        for plane in planes.chunks_exact_mut(dimensions) {
            let norm = plane.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm == 0.0 {
                // A finite RNG can draw a zero component for a one-dimensional plane.
                plane[0] = 1.0;
            } else {
                for x in plane { *x /= norm; }
            }
        }
        Self { planes, postings: Vec::new() }
    }

    fn build(candidates: &Array2<f64>, norms: &[f64], bits: usize, seed: u64) -> Self {
        let mut table = Self::with_planes(candidates.ncols(), bits, seed);
        for (row, &norm) in norms.iter().enumerate() {
            if norm.is_finite() && norm > 0.0 {
                let signature = table.signature(candidates.row(row), |_, _| {});
                table.postings.push((signature, row));
            }
        }
        table.postings.sort_unstable();
        table
    }

    fn signature(&self, row: ArrayView1<'_, f64>, mut projection: impl FnMut(usize, f64)) -> u64 {
        let mut key = 0;
        for (bit, plane) in self.planes.chunks_exact(row.len()).enumerate() {
            let dot: f64 = row.iter().zip(plane).map(|(&x, &p)| x * p).sum();
            if dot >= 0.0 { key |= 1 << bit; }
            projection(bit, dot);
        }
        key
    }

    fn collect_bucket(
        &self, key: u64, found: &mut HashSet<usize>, options: SearchOptions<'_>,
        query_exclusion: Option<usize>,
    ) {
        let start = self.postings.partition_point(|&(signature, _)| signature < key);
        if let Some(selection) = options.selection {
            let remaining = &self.postings[start..];
            let end = remaining.partition_point(|&(signature, _)| signature == key);
            let bucket = &remaining[..end];
            if bucket.is_empty() { return; }
            let selected = selection.indices();
            let first = selected.partition_point(|&row| row < bucket[0].1);
            let last = selected.partition_point(|&row| row <= bucket[bucket.len() - 1].1);
            let selected = &selected[first..last];
            // Posting IDs and selections are both sorted. Search the smaller
            // side in the larger one, so a sparse metadata filter need not
            // walk a large bucket. Ineligible IDs never enter dedup storage.
            if selected.len() < bucket.len() {
                for &row in selected {
                    if Some(row) != options.exclude_index && Some(row) != query_exclusion
                        && bucket.binary_search_by_key(&row, |&(_, id)| id).is_ok()
                    {
                        found.insert(row);
                    }
                }
            } else {
                for &(_, row) in bucket {
                    if Some(row) != options.exclude_index && Some(row) != query_exclusion
                        && selected.binary_search(&row).is_ok()
                    {
                        found.insert(row);
                    }
                }
            }
            return;
        }
        for &(signature, row) in &self.postings[start..] {
            if signature != key { break; }
            if Some(row) != options.exclude_index && Some(row) != query_exclusion {
                found.insert(row);
            }
        }
    }

    fn probe(&self, query: ArrayView1<'_, f64>, probes: usize, found: &mut HashSet<usize>) {
        self.probe_filtered(query, probes, found, SearchOptions::default(), None);
    }

    fn probe_filtered(
        &self, query: ArrayView1<'_, f64>, probes: usize, found: &mut HashSet<usize>,
        options: SearchOptions<'_>, query_exclusion: Option<usize>,
    ) {
        self.probe_keys(query, probes, |key| {
            self.collect_bucket(key, found, options, query_exclusion);
        });
    }

    fn bucket(&self, key: u64) -> &[(u64, usize)] {
        let start = self.postings.partition_point(|&(signature, _)| signature < key);
        let remaining = &self.postings[start..];
        let end = remaining.partition_point(|&(signature, _)| signature == key);
        &remaining[..end]
    }

    // Shared probe traversal keeps materialized candidate retrieval and
    // streaming ranking on exactly the same angular buckets.
    fn probe_keys(&self, query: ArrayView1<'_, f64>, probes: usize, mut visit: impl FnMut(u64)) {
        if probes == 1 {
            let key = self.signature(query, |_, _| {});
            visit(key);
            return;
        }

        let mut margins = Vec::with_capacity(self.planes.len() / query.len());
        let key = self.signature(query, |bit, dot| margins.push((dot * dot, bit)));
        visit(key);
        // Sum squared projection margins as a bucket-priority heuristic.
        // Hyperplanes need not be orthogonal, so this is not an exact angular
        // distance. Close combinations can precede a distant single-bit flip.
        margins.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut frontier = BinaryHeap::new();
        frontier.push(Probe {
            cost: margins[0].0, prefix_cost: 0.0, mask: 1 << margins[0].1, last: 0,
        });
        for _ in 1..probes {
            let Some(probe) = frontier.pop() else { break; };
            visit(key ^ probe.mask);
            let next = probe.last + 1;
            if next < margins.len() {
                let next_mask = 1 << margins[next].1;
                // Every nonempty subset has exactly one parent: append the
                // next bit, or replace its largest sorted bit by the next.
                // This visits each bucket once without an exponential table
                // or a set of previously visited masks. At most O(probes)
                // frontier entries are live, including for 64-bit keys.
                frontier.push(Probe {
                    cost: probe.cost + margins[next].0,
                    prefix_cost: probe.cost,
                    mask: probe.mask | next_mask,
                    last: next,
                });
                frontier.push(Probe {
                    cost: probe.prefix_cost + margins[next].0,
                    prefix_cost: probe.prefix_cost,
                    mask: (probe.mask ^ (1 << margins[probe.last].1)) | next_mask,
                    last: next,
                });
            }
        }
    }
}

fn validate_configuration(
    measure: SimilarityMeasure, dimensions: usize, tables: usize, bits: usize,
) -> Result<(), CosineLshError> {
    if measure != SimilarityMeasure::CosineSimilarity {
        return Err(CosineLshError::RequiresCosine(measure));
    }
    if !(1..=MAX_TABLES).contains(&tables) { return Err(CosineLshError::InvalidTableCount(tables)); }
    if !(1..=MAX_BITS).contains(&bits) { return Err(CosineLshError::InvalidBitCount(bits)); }
    if dimensions > MAX_COEFFICIENTS / (tables * bits) {
        return Err(CosineLshError::TooManyCoefficients);
    }
    Ok(())
}

/// An immutable random-hyperplane LSH index for cosine nearest-neighbor search.
///
/// Independent tables hash each finite, nonzero corpus row by its side of each
/// random hyperplane. Queries visit a bounded number of buckets per table and
/// return a reusable shortlist or exactly ranked matches within that shortlist.
/// A closer neighbor can be missed. Increasing the probe count for the same
/// index only adds candidates. Identical vectors retain their original row IDs.
///
/// With T tables, B bits, D dimensions, and N corpus rows, construction uses
/// O(T * B * D + T * N) auxiliary storage. Building signatures costs O(T * B * D * N)
/// and sorting bucket entries costs O(T * N log N). The prepared corpus is shared.
/// Cloning shares both the corpus and every table without copying either.
#[derive(Clone)]
pub struct CosineLshIndex {
    index: SimilarityIndex,
    tables: Arc<Vec<Table>>,
    bits: usize,
    seed: u64,
}

impl CosineLshIndex {
    /// Build T tables of B random hyperplanes over a prepared cosine index.
    /// Both counts must be in 1..=64. At most 8,388,608 f64 plane coefficients
    /// (64 MiB) are allowed, and postings need one entry per valid row per table.
    /// Reusing the same seed and settings replays the same angular buckets.
    pub fn from_index(index: &SimilarityIndex, tables: usize, bits: usize, seed: u64) -> Result<Self, CosineLshError> {
        validate_configuration(index.measure(), index.dimensions(), tables, bits)?;

        let Corpus::Coordinates { candidates, prepared_norms: Some(norms) } = index.corpus.as_ref()
            else { unreachable!("cosine indexes own scaled coordinates and cached norms") };
        let has_candidates = norms.iter().any(|&norm| norm.is_finite() && norm > 0.0);
        let tables = (0..tables).into_par_iter().map(|table| {
            if !has_candidates { return Table::default(); }
            let seed = crate::stats::derive_seed(seed, LSH_STREAM, table as u64);
            Table::build(candidates, norms, bits, seed)
        }).collect();
        Ok(Self { index: index.clone(), tables: Arc::new(tables), bits, seed })
    }

    /// Number of original corpus rows, including rows with undefined cosine.
    pub fn len(&self) -> usize { self.index.len() }
    pub fn is_empty(&self) -> bool { self.index.is_empty() }
    pub fn dimensions(&self) -> usize { self.index.dimensions() }
    pub fn tables(&self) -> usize { self.tables.len() }
    pub fn bits(&self) -> usize { self.bits }
    pub fn seed(&self) -> u64 { self.seed }

    /// Largest accepted bucket budget for one table: min(2^bits, 65,536).
    /// The fixed cap bounds probe work and the best-first frontier even for
    /// 64-bit signatures. Tables with at most 16 bits can be exhausted.
    pub fn max_probes_per_table(&self) -> usize {
        1_usize.checked_shl(self.bits as u32).unwrap_or(usize::MAX).min(MAX_PROBES_PER_TABLE)
    }

    fn validate_query(&self, dimensions: usize, probes: usize) -> Result<(), CosineLshError> {
        validate_dimensions(dimensions, self.dimensions())?;
        let maximum = self.max_probes_per_table();
        if !(1..=maximum).contains(&probes) {
            return Err(CosineLshError::InvalidProbeCount { probes, maximum });
        }
        Ok(())
    }

    fn prepare_query(&self, query: ArrayView1<'_, f64>) -> Option<(Array1<f64>, f64)> {
        if self.tables[0].postings.is_empty() { return None; }
        let mut scaled = Array1::from_iter(query.iter().copied());
        let norm = prepare_in_place(scaled.view_mut());
        norm.is_finite().then_some((scaled, norm))
    }

    fn shortlist(&self, scaled: ArrayView1<'_, f64>, probes: usize) -> Result<CandidateSelection, SearchError> {
        let mut found = HashSet::new();
        for table in self.tables.iter() { table.probe(scaled, probes, &mut found); }
        CandidateSelection::new(self.len(), found)
    }


    /// Return unique original row IDs in ascending order. One probe visits
    /// only the exact bucket. Additional buckets flip one or more signature
    /// bits in best-first order by summed squared projection margins. This
    /// deterministic heuristic visits up to min(2^bits, 65,536) buckets per
    /// table with O(probes) frontier storage, without enumerating all masks.
    /// Exhausting a table retrieves every valid corpus row. An undefined query
    /// or a corpus with no valid rows returns an empty selection.
    pub fn candidates(&self, query: &Array1<f64>, probes_per_table: usize) -> Result<CandidateSelection, CosineLshError> {
        self.validate_query(query.len(), probes_per_table)?;
        Ok(self.candidates_for_row(query.view(), probes_per_table)?)
    }

    /// Generate a shortlist for each logical query row in order. The query
    /// width and probe budget must be valid even for a zero-row batch.
    pub fn candidates_many(&self, queries: &Array2<f64>, probes_per_table: usize) -> Result<Vec<CandidateSelection>, CosineLshError> {
        self.validate_query(queries.ncols(), probes_per_table)?;
        Ok(queries.axis_iter(Axis(0)).into_par_iter()
            .map(|row| self.candidates_for_row(row, probes_per_table))
            .collect::<Result<Vec<_>, _>>()?)
    }

    fn candidates_for_row(&self, row: ArrayView1<'_, f64>, probes: usize) -> Result<CandidateSelection, SearchError> {
        let Some((scaled, _)) = self.prepare_query(row) else {
            return CandidateSelection::new(self.len(), []);
        };
        self.shortlist(scaled.view(), probes)
    }

    /// Rank shortlisted rows by their exact cosine, breaking ties by lower
    /// original row ID. A finite minimum is inclusive. Exclusion removes a
    /// single original row. Dimensions, probes, and filters are validated even
    /// for k = 0 or an empty corpus.
    pub fn top_k(&self, query: &Array1<f64>, k: usize, probes_per_table: usize, min_score: Option<f64>, exclude_index: Option<usize>) -> Result<Vec<SimilarityMatch>, CosineLshError> {
        self.top_k_filtered(query, k, probes_per_table, SearchOptions {
            selection: None, min_score, exclude_index,
        })
    }

    /// Rank the intersection of angular candidates and a metadata selection.
    /// Selection and exclusion use original corpus row IDs. They are applied
    /// while collecting buckets, before deduplication, scoring, or top-k
    /// selection, so ineligible matches cannot displace eligible neighbors.
    /// Probe ordering is unchanged by filters; increasing probes can only add
    /// eligible candidates. A finite score threshold is inclusive. All schema
    /// and filter checks run even for k = 0, empty selections, or empty corpora.
    pub fn top_k_filtered(
        &self, query: &Array1<f64>, k: usize, probes_per_table: usize,
        options: SearchOptions<'_>,
    ) -> Result<Vec<SimilarityMatch>, CosineLshError> {
        self.validate_query(query.len(), probes_per_table)?;
        options.validate(self.len())?;
        self.top_k_row(query.view(), k, probes_per_table, options, None, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn three_bit_table() -> Table {
        Table {
            planes: vec![1., 0., 0., 0., 1., 0., 0., 0., 1.],
            postings: (0..8).map(|key| (key, key as usize)).collect(),
        }
    }

    #[test]
    fn multibit_probe_prioritizes_nearby_combinations_over_distant_planes() {
        let table = three_bit_table();
        let query = array![0.1, 0.2, 0.8];
        // Squared margins are .01, .04, .64. Crossing the two nearby
        // hyperplanes together is cheaper than crossing the distant third.
        let expected_masks = [0, 1, 2, 3, 4, 5, 6, 7];
        for probes in 1..=8 {
            let mut found = HashSet::new();
            table.probe(query.view(), probes, &mut found);
            let expected: HashSet<_> = expected_masks[..probes].iter().map(|mask| 7 ^ mask).collect();
            assert_eq!(found, expected);
        }
    }

    #[test]
    fn zero_and_equal_margins_visit_unique_buckets_deterministically() {
        let table = three_bit_table();
        for (query, expected_masks) in [
            (array![0., 0., 1.], [0, 1, 2, 3, 4, 5, 6, 7]),
            (array![1., 1., 1.], [0, 1, 2, 4, 3, 5, 6, 7]),
            // The bit tie break follows signature bits, not sorted positions.
            (array![1., 0., 0.], [0, 2, 4, 6, 1, 3, 5, 7]),
        ] {
            for probes in 1..=8 {
                let mut found = HashSet::new();
                table.probe(query.view(), probes, &mut found);
                let expected: HashSet<_> = expected_masks[..probes].iter().map(|mask| 7 ^ mask).collect();
                assert_eq!(found, expected);
                assert_eq!(found.len(), probes);
            }
        }
    }

    #[test]
    fn probes_can_flip_the_highest_signature_bit() {
        let table = Table {
            planes: vec![1.; 64],
            postings: vec![(u64::MAX ^ (1 << 63), 1), (u64::MAX, 0)],
        };
        let mut found = HashSet::new();
        table.probe(array![1.].view(), 64, &mut found);
        assert_eq!(found, HashSet::from([0]));
        table.probe(array![1.].view(), 65, &mut found);
        assert_eq!(found, HashSet::from([0, 1]));
    }

    #[test]
    fn sparse_bucket_filters_allocate_dedup_storage_only_for_eligible_rows() {
        let table = Table {
            planes: Vec::new(),
            postings: (0..50_000).map(|row| (3, row)).collect(),
        };
        let eligible = CandidateSelection::new(50_000, [2, 25_000, 49_999]).unwrap();
        let options = SearchOptions {
            selection: Some(&eligible), exclude_index: Some(2), min_score: None,
        };
        let mut found = HashSet::new();
        table.collect_bucket(3, &mut found, options, Some(25_000));
        assert_eq!(found, HashSet::from([49_999]));
        assert!(found.capacity() <= 4, "ineligible rows enlarged dedup storage");
        table.collect_bucket(4, &mut found, options, None);
        assert_eq!(found, HashSet::from([49_999]));
    }
}
