//! Fused angular retrieval and prepared cross-metric ranking.

use super::{CosineLshError, CosineLshIndex};
use crate::search::{validate_dimensions, validate_many_exclusions, QueryScorer};
use crate::{SearchError, SearchOptions, SimilarityIndex, SimilarityMatch, SimilarityMeasure};
use ndarray::{Array1, Array2, ArrayView1, Axis};
use rayon::prelude::*;

impl CosineLshIndex {
    pub(super) fn validate_rerank_index(
        &self, query_dimensions: usize, scoring_index: &SimilarityIndex, probes: usize,
    ) -> Result<(), CosineLshError> {
        self.validate_query(query_dimensions, probes)?;
        validate_dimensions(scoring_index.dimensions(), self.dimensions())?;
        if scoring_index.len() != self.len() {
            return Err(CosineLshError::RerankRowCountMismatch {
                expected: self.len(), actual: scoring_index.len(),
            });
        }
        Ok(())
    }

    /// Retrieve angular candidates and rank them using another prepared metric.
    ///
    /// The scoring index must represent the same original corpus rows, in the
    /// same order and dimension. Shape is checked; semantic row alignment is
    /// the caller's responsibility. The returned scores, minimum and seeded
    /// streams belong to the scoring index's measure. Candidate eligibility is
    /// still determined by this cosine index and its probe budget.
    ///
    /// The bucket union is streamed into a bounded ranking heap, without a
    /// materialized candidate selection. Actual scores, original IDs and ties
    /// match scoring_index.top_k on the materialized angular selection for a
    /// fixed seed or deterministic measure. Undefined angular queries and rows
    /// remain ineligible even if the reranking measure could score them.
    pub fn top_k_reranked(
        &self, query: &Array1<f64>, scoring_index: &SimilarityIndex, k: usize,
        probes_per_table: usize, seed: Option<u64>, min_score: Option<f64>,
        exclude_index: Option<usize>,
    ) -> Result<Vec<SimilarityMatch>, CosineLshError> {
        self.top_k_reranked_filtered(query, scoring_index, k, probes_per_table, seed,
            SearchOptions { selection: None, min_score, exclude_index })
    }

    /// Apply original-row metadata filters before cross-metric scoring.
    /// All schemas, probe limits and filters are checked even for k = 0,
    /// empty corpora/selections, and undefined queries. The prepared scoring
    /// corpus is borrowed without copying or rebuilding its representation.
    pub fn top_k_reranked_filtered(
        &self, query: &Array1<f64>, scoring_index: &SimilarityIndex, k: usize,
        probes_per_table: usize, seed: Option<u64>, options: SearchOptions<'_>,
    ) -> Result<Vec<SimilarityMatch>, CosineLshError> {
        self.validate_rerank_index(query.len(), scoring_index, probes_per_table)?;
        options.validate(self.len())?;
        Ok(self.rerank_row(query.view(), scoring_index, k, probes_per_table, seed,
            options, None, true))
    }

    /// Fused angular retrieval and reranking for a batch of raw query rows.
    /// Results match independent single-query rerankings with the same seed.
    /// A batch retains at most one angular union and metric query preparation
    /// per active worker, plus O(queries * min(k, corpus rows)) returned matches.
    /// No complete batch of candidate selections or score matrix is allocated.
    pub fn top_k_reranked_many(
        &self, queries: &Array2<f64>, scoring_index: &SimilarityIndex, k: usize,
        probes_per_table: usize, seed: Option<u64>, min_score: Option<f64>,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, CosineLshError> {
        self.top_k_reranked_many_filtered(queries, scoring_index, k, probes_per_table, seed,
            SearchOptions { selection: None, min_score, exclude_index: None }, exclude_indices)
    }

    /// Rank angular candidates using a shared metadata selection and threshold.
    /// The common excluded row and each query's optional exclusion both apply.
    /// Metadata is intersected with buckets before deduplication and scoring;
    /// the threshold applies to the requested reranking measure, not cosine.
    pub fn top_k_reranked_many_filtered(
        &self, queries: &Array2<f64>, scoring_index: &SimilarityIndex, k: usize,
        probes_per_table: usize, seed: Option<u64>, options: SearchOptions<'_>,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, CosineLshError> {
        self.validate_rerank_index(queries.ncols(), scoring_index, probes_per_table)?;
        options.validate(self.len())?;
        validate_many_exclusions(exclude_indices, queries.nrows(), self.len())?;
        if k == 0 || options.candidate_count(self.len()) == 0 {
            return Ok(vec![Vec::new(); queries.nrows()]);
        }
        let parallel_candidates = queries.nrows() == 1;
        Ok(queries.axis_iter(Axis(0)).into_par_iter().enumerate().map(|(row, query)| {
            self.rerank_row(query, scoring_index, k, probes_per_table, seed, options,
                exclude_indices.and_then(|excluded| excluded[row]), parallel_candidates)
        }).collect())
    }

    /// Rank each query with its own original-row selection, threshold and
    /// excluded row. All options and additional per-query exclusions are
    /// validated before work begins, including every empty/zero-k path.
    pub fn top_k_reranked_many_with_options(
        &self, queries: &Array2<f64>, scoring_index: &SimilarityIndex, k: usize,
        probes_per_table: usize, seed: Option<u64>, options: &[SearchOptions<'_>],
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, CosineLshError> {
        self.validate_rerank_index(queries.ncols(), scoring_index, probes_per_table)?;
        if options.len() != queries.nrows() {
            return Err(SearchError::QueryOptionsCountMismatch {
                expected: queries.nrows(), actual: options.len(),
            }.into());
        }
        for option in options { option.validate(self.len())?; }
        validate_many_exclusions(exclude_indices, queries.nrows(), self.len())?;
        if k == 0 { return Ok(vec![Vec::new(); queries.nrows()]); }
        let parallel_candidates = queries.nrows() == 1;
        Ok(options.par_iter().enumerate().map(|(row, &option)| {
            self.rerank_row(queries.row(row), scoring_index, k, probes_per_table, seed, option,
                exclude_indices.and_then(|excluded| excluded[row]), parallel_candidates)
        }).collect())
    }

    fn rerank_row(
        &self, query: ArrayView1<'_, f64>, scoring_index: &SimilarityIndex, k: usize,
        probes: usize, seed: Option<u64>, options: SearchOptions<'_>,
        query_exclusion: Option<usize>, parallel: bool,
    ) -> Vec<SimilarityMatch> {
        if k == 0 || options.candidate_count(self.len()) == 0 { return Vec::new(); }
        let Some((scaled, norm)) = self.prepare_query(query) else { return Vec::new(); };
        let scorer = if scoring_index.measure() == SimilarityMeasure::CosineSimilarity {
            QueryScorer::from_prepared_coordinates(scaled.view(), norm,
                SimilarityMeasure::CosineSimilarity, seed)
        } else {
            QueryScorer::from_owned(query.to_owned(), scoring_index.measure(), seed)
        };
        if !scorer.valid_query { return Vec::new(); }
        self.rank_angular_candidates(scaled.view(), k, probes, options, query_exclusion, parallel,
            |row| scoring_index.score(&scorer, row))
    }
}
