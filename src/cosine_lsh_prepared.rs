//! Angular retrieval directly from prepared query rows and their cached norms.

use super::{CosineLshError, CosineLshIndex};
use crate::index::Corpus;
use crate::search::{select_top_k_filtered, validate_many_exclusions};
use crate::{CandidateSelection, SearchError, SearchOptions, SimilarityIndex, SimilarityMatch, SimilarityMeasure};
use ndarray::{Array2, Axis};
use rayon::prelude::*;

fn cosine_rows(queries: &SimilarityIndex) -> (&Array2<f64>, &[f64]) {
    let Corpus::Coordinates { candidates, prepared_norms: Some(norms) } = queries.corpus.as_ref()
        else { unreachable!("validated cosine indexes own prepared coordinates and norms") };
    (candidates, norms)
}

impl CosineLshIndex {
    fn validate_prepared_queries(&self, queries: &SimilarityIndex, probes: usize) -> Result<(), CosineLshError> {
        if queries.measure() != SimilarityMeasure::CosineSimilarity {
            return Err(SearchError::IndexMeasureMismatch {
                expected: SimilarityMeasure::CosineSimilarity, actual: queries.measure(),
            }.into());
        }
        self.validate_query(queries.dimensions(), probes)
    }

    /// Generate angular shortlists from a prepared cosine query index.
    ///
    /// Coordinates and cached norms are borrowed directly, including from
    /// restored snapshots. No query row is copied or normalized again. Output
    /// follows query row order; all IDs refer to this candidate corpus. An
    /// undefined query produces an empty selection. Metric, dimensions, and
    /// probe budget are checked even for an empty query index.
    pub fn candidates_index(
        &self, queries: &SimilarityIndex, probes_per_table: usize,
    ) -> Result<Vec<CandidateSelection>, CosineLshError> {
        self.validate_prepared_queries(queries, probes_per_table)?;
        let (rows, norms) = cosine_rows(queries);
        rows.axis_iter(Axis(0)).into_par_iter().enumerate().map(|(row, values)| {
            if !norms[row].is_finite() || norms[row] <= 0.0 || self.tables[0].postings.is_empty() {
                return Ok(CandidateSelection::new(self.len(), [])?);
            }
            Ok(self.shortlist(values, probes_per_table)?)
        }).collect()
    }

    /// Rank a prepared cosine query index without reconstructing raw queries.
    ///
    /// Results and exact score bits match separate raw-query angular searches.
    /// Exclusions contain one optional original candidate row ID per query;
    /// passing the candidate index as queries does not implicitly exclude self.
    /// Use [`Self::pairwise_top_k`] to build a graph with self rows excluded.
    pub fn top_k_index(
        &self, queries: &SimilarityIndex, k: usize, probes_per_table: usize,
        min_score: Option<f64>, exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, CosineLshError> {
        self.top_k_index_filtered(queries, k, probes_per_table,
            SearchOptions { min_score, ..SearchOptions::default() }, exclude_indices)
    }

    /// Apply a shared candidate selection and score threshold to prepared queries.
    ///
    /// The selection intersects each angular shortlist before bounded ranking.
    /// Both the shared exclusion and each query's optional exclusion apply.
    /// All schemas and filters are validated before k = 0 or empty shortcuts.
    /// Contiguous query coordinates and norms are borrowed. A noncontiguous
    /// row needs one logical-order copy per active worker, without repeating
    /// normalization. Each active worker retains one shortlist, and results
    /// occupy O(queries * min(k, eligible rows)).
    pub fn top_k_index_filtered(
        &self, queries: &SimilarityIndex, k: usize, probes_per_table: usize,
        options: SearchOptions<'_>, exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, CosineLshError> {
        self.validate_prepared_queries(queries, probes_per_table)?;
        options.validate(self.len())?;
        validate_many_exclusions(exclude_indices, queries.len(), self.len())?;
        self.rank_prepared_rows(queries, k, probes_per_table, |_| options,
            |row| exclude_indices.and_then(|ids| ids[row]))
    }

    /// Rank prepared queries with separate candidate selections and thresholds.
    ///
    /// Every query has one SearchOptions entry. Its exclusion combines with
    /// the optional entry in exclude_indices. Selections always reference
    /// candidate corpus IDs, including when the query index has another size.
    /// A complete batch of angular shortlists is never retained during ranking.
    pub fn top_k_index_with_options(
        &self, queries: &SimilarityIndex, k: usize, probes_per_table: usize,
        query_options: &[SearchOptions<'_>], exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, CosineLshError> {
        self.validate_prepared_queries(queries, probes_per_table)?;
        if query_options.len() != queries.len() {
            return Err(SearchError::QueryOptionsCountMismatch {
                expected: queries.len(), actual: query_options.len(),
            }.into());
        }
        for option in query_options { option.validate(self.len())?; }
        validate_many_exclusions(exclude_indices, queries.len(), self.len())?;
        self.rank_prepared_rows(queries, k, probes_per_table, |row| query_options[row],
            |row| exclude_indices.and_then(|ids| ids[row]))
    }

    /// Build an approximate directed cosine nearest-neighbor graph.
    ///
    /// Each original corpus row queries this index using its stored coordinates
    /// and norm. Only its own row ID is excluded; duplicate vectors in other
    /// rows remain eligible. Undefined rows have empty neighbor lists. Angular
    /// bucket selection can miss true neighbors and need not be symmetric.
    /// Every retrieved pair uses its lower original row ID as the scoring
    /// query, matching the exact pairwise APIs' floating-point reduction and
    /// division order in either edge direction. This may differ in the last
    /// bits from an independently directed top_k call. Exhaustive probes give
    /// exactly the existing cosine pairwise_top_k graph, including inclusive
    /// thresholds and ties favoring lower original IDs. The full graph needs
    /// O(rows * min(k, rows - 1)) output; no dense score matrix is allocated.
    /// Active shortlists are bounded by worker count. Noncontiguous corpus
    /// layouts may need at most two transient row copies per active worker;
    /// cached norms are reused and no normalization is repeated.
    pub fn pairwise_top_k(
        &self, k: usize, probes_per_table: usize, min_score: Option<f64>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, CosineLshError> {
        self.pairwise_top_k_rows(k, probes_per_table, min_score, 0..self.len())
    }

    /// Rank a half-open range of original graph rows against the full corpus.
    ///
    /// Only the selected query rows are scored. Results exactly match that
    /// slice of [`Self::pairwise_top_k`], including canonical pairwise score
    /// bits, self exclusions, inclusive thresholds, and original candidate IDs.
    /// No work or output is allocated for the skipped prefix or suffix. Range,
    /// threshold, and probe validation also apply to empty ranges and k = 0.
    pub fn pairwise_top_k_rows(
        &self, k: usize, probes_per_table: usize, min_score: Option<f64>,
        rows: std::ops::Range<usize>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, CosineLshError> {
        self.validate_graph_rows(probes_per_table, min_score, &rows)?;
        self.graph_rows(k, probes_per_table, min_score, rows)
    }

    pub(super) fn validate_graph_rows(
        &self, probes: usize, min_score: Option<f64>,
        rows: &std::ops::Range<usize>,
    ) -> Result<(), CosineLshError> {
        self.validate_query(self.dimensions(), probes)?;
        SearchOptions { min_score, ..SearchOptions::default() }.validate(self.len())?;
        if rows.start > rows.end || rows.end > self.len() {
            return Err(CosineLshError::InvalidRowRange {
                start: rows.start, stop: rows.end, rows: self.len(),
            });
        }
        Ok(())
    }

    // The range, probe budget, and threshold have already been validated.
    pub(super) fn graph_rows(
        &self, k: usize, probes: usize, min_score: Option<f64>,
        selected_rows: std::ops::Range<usize>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, CosineLshError> {
        let k = k.min(self.len().saturating_sub(1));
        if k == 0 || self.tables[0].postings.is_empty() {
            return Ok(vec![Vec::new(); selected_rows.len()]);
        }
        let (rows, norms) = cosine_rows(&self.index);
        selected_rows.into_par_iter().map(|row| {
            if !norms[row].is_finite() || norms[row] <= 0.0 { return Ok(Vec::new()); }
            let options = SearchOptions {
                exclude_index: Some(row), min_score, ..SearchOptions::default()
            };
            let shortlist = self.shortlist_filtered(rows.row(row), probes, options, None)?;
            if shortlist.is_empty() { return Ok(Vec::new()); }
            let options = SearchOptions { selection: Some(&shortlist), ..options };
            let scorer = self.index.query_scorer(row, None);
            Ok(select_top_k_filtered(self.len(), k, false, options, None, |candidate| {
                if candidate < row {
                    // Canonical lower-ID query order preserves the exact
                    // pair's norm-division rounding at threshold boundaries.
                    let lower = self.index.query_scorer(candidate, None);
                    self.index.score(&lower, row)
                } else {
                    self.index.score(&scorer, candidate)
                }
            }))
        }).collect()
    }

    fn rank_prepared_rows<'a>(
        &self, queries: &SimilarityIndex, k: usize, probes: usize,
        options: impl Fn(usize) -> SearchOptions<'a> + Sync,
        exclusion: impl Fn(usize) -> Option<usize> + Sync,
    ) -> Result<Vec<Vec<SimilarityMatch>>, CosineLshError> {
        if k == 0 { return Ok(vec![Vec::new(); queries.len()]); }
        let (rows, norms) = cosine_rows(queries);
        let parallel_candidates = queries.len() == 1;
        rows.axis_iter(Axis(0)).into_par_iter().enumerate().map(|(row, values)| {
            self.top_k_prepared_row(values, norms[row], k, probes,
                options(row), exclusion(row), parallel_candidates)
        }).collect()
    }
}
