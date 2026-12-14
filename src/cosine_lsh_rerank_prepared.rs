//! Reuse separate angular and target query preparations for resident ANN search.

use super::{CosineLshError, CosineLshIndex};
use crate::search::{validate_dimensions, validate_many_exclusions};
use crate::{SearchError, SearchOptions, SimilarityIndex, SimilarityMatch, SimilarityMeasure};
use rayon::prelude::*;

impl CosineLshIndex {
    fn validate_prepared_rerank_index(
        &self, angular_queries: &SimilarityIndex, scoring_queries: &SimilarityIndex,
        scoring_index: &SimilarityIndex, probes: usize,
    ) -> Result<(), CosineLshError> {
        if angular_queries.measure() != SimilarityMeasure::CosineSimilarity {
            return Err(SearchError::IndexMeasureMismatch {
                expected: SimilarityMeasure::CosineSimilarity, actual: angular_queries.measure(),
            }.into());
        }
        self.validate_rerank_index(angular_queries.dimensions(), scoring_index, probes)?;
        validate_dimensions(scoring_queries.dimensions(), self.dimensions())?;
        if scoring_queries.measure() != scoring_index.measure() {
            return Err(SearchError::IndexMeasureMismatch {
                expected: scoring_index.measure(), actual: scoring_queries.measure(),
            }.into());
        }
        if scoring_queries.len() != angular_queries.len() {
            return Err(CosineLshError::RerankQueryCountMismatch {
                expected: angular_queries.len(), actual: scoring_queries.len(),
            });
        }
        Ok(())
    }

    /// Retrieve with prepared cosine queries and rank using separately prepared
    /// queries for the scoring index's measure. Cached norms, ranks and histogram
    /// labels are reused directly; raw-only measures retain their usual
    /// worker-local query preparation.
    /// Angular/scoring query rows must correspond in order, as must both
    /// candidate indexes. Shapes and measures are checked; semantic row identity
    /// is the caller's responsibility.
    ///
    /// Candidate IDs, seeded scores and tie order match an explicit angular
    /// shortlist followed by prepared target scoring. Undefined angular queries
    /// and candidates remain ineligible. Scores and the inclusive minimum belong
    /// to the target measure; the probe budget can miss true target neighbors.
    /// Shared and per-query exclusions combine. Every argument validates before
    /// zero-k and empty-input shortcuts.
    pub fn top_k_reranked_index(
        &self, angular_queries: &SimilarityIndex, scoring_queries: &SimilarityIndex,
        scoring_index: &SimilarityIndex, k: usize, probes: usize, seed: Option<u64>,
        options: SearchOptions<'_>, exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, CosineLshError> {
        self.validate_prepared_rerank_index(angular_queries, scoring_queries, scoring_index, probes)?;
        options.validate(self.len())?;
        validate_many_exclusions(exclude_indices, angular_queries.len(), self.len())?;
        Ok(self.rerank_prepared_rows(angular_queries, scoring_queries, scoring_index,
            k, probes, seed, |_| options, exclude_indices))
    }

    /// Prepared-query reranking with one selection, minimum and exclusion per
    /// query. Each exclusion combines with the corresponding exclude_indices
    /// entry. Candidate unions stream through bounded heaps rather than a
    /// materialized batch of shortlists. Only active workers' query preparation
    /// and bucket cursors are retained, plus the returned top-k lists.
    pub fn top_k_reranked_index_with_options(
        &self, angular_queries: &SimilarityIndex, scoring_queries: &SimilarityIndex,
        scoring_index: &SimilarityIndex, k: usize, probes: usize, seed: Option<u64>,
        options: &[SearchOptions<'_>], exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, CosineLshError> {
        self.validate_prepared_rerank_index(angular_queries, scoring_queries, scoring_index, probes)?;
        if options.len() != angular_queries.len() {
            return Err(SearchError::QueryOptionsCountMismatch {
                expected: angular_queries.len(), actual: options.len(),
            }.into());
        }
        for option in options { option.validate(self.len())?; }
        validate_many_exclusions(exclude_indices, angular_queries.len(), self.len())?;
        Ok(self.rerank_prepared_rows(angular_queries, scoring_queries, scoring_index,
            k, probes, seed, |row| options[row], exclude_indices))
    }

    fn rerank_prepared_rows<'a>(
        &self, angular_queries: &SimilarityIndex, scoring_queries: &SimilarityIndex,
        scoring_index: &SimilarityIndex, k: usize, probes: usize, seed: Option<u64>,
        options: impl Fn(usize) -> SearchOptions<'a> + Sync,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Vec<Vec<SimilarityMatch>> {
        if k == 0 || self.tables[0].postings.is_empty() {
            return vec![Vec::new(); angular_queries.len()];
        }
        let parallel_candidates = angular_queries.len() == 1;
        (0..angular_queries.len()).into_par_iter().map(|row| {
            let option = options(row);
            if option.candidate_count(self.len()) == 0 { return Vec::new(); }
            let angular = angular_queries.query_scorer(row, None);
            let Some(values) = angular.cosine_coordinates() else { return Vec::new(); };
            let scorer = scoring_queries.query_scorer(row, seed);
            if !scorer.valid_query { return Vec::new(); }
            self.rank_angular_candidates(values, k, probes, option,
                exclude_indices.and_then(|ids| ids[row]), parallel_candidates,
                |candidate| scoring_index.score(&scorer, candidate))
        }).collect()
    }
}
