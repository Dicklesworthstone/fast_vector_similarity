//! Angular candidate retrieval over a shared, prepared cosine corpus.

use super::{Corpus, SimilarityIndex};
use crate::cosine::prepare_in_place;
use crate::search::{validate_dimensions, QueryScorer};
use crate::{CandidateSelection, SearchError, SearchOptions, SimilarityMatch, SimilarityMeasure};
use ndarray::{Array1, Array2, ArrayView1, Axis};
use rand::{distributions::Open01, rngs::StdRng, Rng, SeedableRng};
use rayon::prelude::*;
use std::{collections::HashSet, error::Error, fmt};

const MAX_TABLES: usize = 64;
const MAX_BITS: usize = 64;
const MAX_COEFFICIENTS: usize = 8_388_608;
const LSH_STREAM: u64 = 0x434f_5349_4e45_4c53;

/// Invalid angular-index configuration, search dimensions, or filters.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CosineLshError {
    RequiresCosine(SimilarityMeasure),
    InvalidTableCount(usize),
    InvalidBitCount(usize),
    TooManyCoefficients,
    InvalidProbeCount { probes: usize, maximum: usize },
    Search(SearchError),
}

impl fmt::Display for CosineLshError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RequiresCosine(actual) => write!(f, "LSH requires a cosine index, received {actual}"),
            Self::InvalidTableCount(count) => write!(f, "tables must be in 1..={MAX_TABLES}, received {count}"),
            Self::InvalidBitCount(count) => write!(f, "bits must be in 1..={MAX_BITS}, received {count}"),
            Self::TooManyCoefficients => write!(f, "tables * bits * dimensions exceeds {MAX_COEFFICIENTS} hyperplane coefficients"),
            Self::InvalidProbeCount { probes, maximum } => write!(f, "probes_per_table must be in 1..={maximum}, received {probes}"),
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

#[derive(Default)]
struct Table {
    // Unit-length Gaussian normals stored in bit order, one contiguous row per bit.
    planes: Vec<f64>,
    // Sorted by signature then row ID. Storage scales with rows even for 64-bit keys.
    postings: Vec<(u64, usize)>,
}

impl Table {
    fn build(candidates: &Array2<f64>, norms: &[f64], bits: usize, seed: u64) -> Self {
        let dimensions = candidates.ncols();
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
        let mut table = Self { planes, postings: Vec::new() };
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

    fn collect_bucket(&self, key: u64, found: &mut HashSet<usize>) {
        let start = self.postings.partition_point(|&(signature, _)| signature < key);
        for &(signature, row) in &self.postings[start..] {
            if signature != key { break; }
            found.insert(row);
        }
    }

    fn probe(&self, query: ArrayView1<'_, f64>, probes: usize, found: &mut HashSet<usize>) {
        if probes == 1 {
            let key = self.signature(query, |_, _| {});
            self.collect_bucket(key, found);
            return;
        }

        let mut margins = Vec::with_capacity(self.planes.len() / query.len());
        let key = self.signature(query, |bit, dot| margins.push((dot.abs(), bit)));
        self.collect_bucket(key, found);
        // Flip exactly one bit in each additional bucket. Closest planes first,
        // then bit number so ties retain the same probe order in every query.
        margins.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, bit) in &margins[..probes - 1] {
            self.collect_bucket(key ^ (1 << bit), found);
        }
    }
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
pub struct CosineLshIndex {
    index: SimilarityIndex,
    tables: Vec<Table>,
    bits: usize,
    seed: u64,
}

impl CosineLshIndex {
    /// Build T tables of B random hyperplanes over a prepared cosine index.
    /// Both counts must be in 1..=64. At most 8,388,608 f64 plane coefficients
    /// (64 MiB) are allowed, and postings need one entry per valid row per table.
    /// Reusing the same seed and settings replays the same angular buckets.
    pub fn from_index(index: &SimilarityIndex, tables: usize, bits: usize, seed: u64) -> Result<Self, CosineLshError> {
        if index.measure() != SimilarityMeasure::CosineSimilarity {
            return Err(CosineLshError::RequiresCosine(index.measure()));
        }
        if !(1..=MAX_TABLES).contains(&tables) { return Err(CosineLshError::InvalidTableCount(tables)); }
        if !(1..=MAX_BITS).contains(&bits) { return Err(CosineLshError::InvalidBitCount(bits)); }
        if index.dimensions() > MAX_COEFFICIENTS / (tables * bits) {
            return Err(CosineLshError::TooManyCoefficients);
        }

        let Corpus::Coordinates { candidates, prepared_norms: Some(norms) } = index.corpus.as_ref()
            else { unreachable!("cosine indexes own scaled coordinates and cached norms") };
        let has_candidates = norms.iter().any(|&norm| norm.is_finite() && norm > 0.0);
        let tables = (0..tables).into_par_iter().map(|table| {
            if !has_candidates { return Table::default(); }
            let seed = crate::stats::derive_seed(seed, LSH_STREAM, table as u64);
            Table::build(candidates, norms, bits, seed)
        }).collect();
        Ok(Self { index: index.clone(), tables, bits, seed })
    }

    /// Number of original corpus rows, including rows with undefined cosine.
    pub fn len(&self) -> usize { self.index.len() }
    pub fn is_empty(&self) -> bool { self.index.is_empty() }
    pub fn dimensions(&self) -> usize { self.index.dimensions() }
    pub fn tables(&self) -> usize { self.tables.len() }
    pub fn bits(&self) -> usize { self.bits }
    pub fn seed(&self) -> u64 { self.seed }

    fn validate_query(&self, dimensions: usize, probes: usize) -> Result<(), CosineLshError> {
        validate_dimensions(dimensions, self.dimensions())?;
        let maximum = self.bits + 1;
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
        for table in &self.tables { table.probe(scaled, probes, &mut found); }
        CandidateSelection::new(self.len(), found)
    }

    /// Return unique original row IDs in ascending order. One probe visits
    /// only the exact bucket. Every additional probe flips the bit for the
    /// next nearest hyperplane, up to B + 1 buckets per table. An undefined
    /// query or a corpus with no valid rows returns an empty selection.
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
        self.validate_query(query.len(), probes_per_table)?;
        let mut options = SearchOptions { selection: None, min_score, exclude_index };
        options.validate(self.len())?;
        if k == 0 { return Ok(Vec::new()); }
        let Some((scaled, norm)) = self.prepare_query(query.view()) else { return Ok(Vec::new()); };
        let selection = self.shortlist(scaled.view(), probes_per_table)?;
        options.selection = Some(&selection);
        let scorer = QueryScorer::from_prepared_coordinates(scaled.view(), norm, SimilarityMeasure::CosineSimilarity, None);
        Ok(self.index.top_k_scorer(&scorer, k, true, options, None))
    }
}
