//! Rerank the union of saved LSH postings against an aligned prepared corpus.

use super::{input, retain_score, BucketUnion, CosineLshError, CosineLshFileIndex};
use crate::cosine::prepare_in_place;
use crate::search::{sorted_matches, validate_dimensions, validate_many_exclusions, QueryScorer};
use crate::{SearchError, SearchOptions, SimilarityIndex, SimilarityMatch, SimilarityMeasure};
use ndarray::{Array1, Array2, ArrayView1, Axis};
use rayon::prelude::*;
use std::collections::BinaryHeap;
use std::io;

impl CosineLshFileIndex {
    fn validate_rerank(
        &self, dimensions: usize, scoring_index: &SimilarityIndex, probes: usize,
    ) -> io::Result<()> {
        self.validate_query(dimensions, probes)?;
        validate_dimensions(scoring_index.dimensions(), self.dimensions()).map_err(input)?;
        if scoring_index.len() != self.len() {
            return Err(input(CosineLshError::RerankRowCountMismatch {
                expected: self.len(), actual: scoring_index.len(),
            }));
        }
        Ok(())
    }

    /// Probe the saved angular index and rank the retrieved IDs by a prepared
    /// scoring index's metric. Both indexes must represent the same original
    /// rows in the same order. Shape is checked; row alignment is up to the caller.
    /// Only the scoring index needs to be resident. The saved bucket union is
    /// streamed without reading saved embedding rows or materializing a shortlist.
    pub fn top_k_reranked(
        &self, query: &Array1<f64>, scoring_index: &SimilarityIndex, k: usize,
        probes: usize, seed: Option<u64>, min_score: Option<f64>, exclude_index: Option<usize>,
    ) -> io::Result<Vec<SimilarityMatch>> {
        self.top_k_reranked_filtered(query, scoring_index, k, probes, seed,
            SearchOptions { selection: None, min_score, exclude_index })
    }

    /// Apply candidate filters to original corpus IDs and an inclusive minimum
    /// to target-metric scores. A fixed seed uses the original row IDs.
    pub fn top_k_reranked_filtered(
        &self, query: &Array1<f64>, scoring_index: &SimilarityIndex, k: usize,
        probes: usize, seed: Option<u64>, options: SearchOptions<'_>,
    ) -> io::Result<Vec<SimilarityMatch>> {
        self.validate_rerank(query.len(), scoring_index, probes)?;
        options.validate(self.len()).map_err(input)?;
        self.check_source()?;
        let result = self.rerank_row(query.view(), scoring_index, k, probes, seed, options, None)?;
        self.check_source()?;
        Ok(result)
    }

    /// Rerank a batch in input order with optional per-query excluded row IDs.
    pub fn top_k_reranked_many(
        &self, queries: &Array2<f64>, scoring_index: &SimilarityIndex, k: usize,
        probes: usize, seed: Option<u64>, min_score: Option<f64>,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<Vec<Vec<SimilarityMatch>>> {
        self.top_k_reranked_many_filtered(queries, scoring_index, k, probes, seed,
            SearchOptions { selection: None, min_score, exclude_index: None }, exclude_indices)
    }

    /// Rerank using a shared metadata selection, minimum and exclusion.
    pub fn top_k_reranked_many_filtered(
        &self, queries: &Array2<f64>, scoring_index: &SimilarityIndex, k: usize,
        probes: usize, seed: Option<u64>, options: SearchOptions<'_>,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<Vec<Vec<SimilarityMatch>>> {
        self.validate_rerank(queries.ncols(), scoring_index, probes)?;
        options.validate(self.len()).map_err(input)?;
        self.rerank_batch(queries, scoring_index, k, probes, seed, |_| options, exclude_indices)
    }

    /// Rerank using distinct selections, minima and exclusions per query.
    /// All options are checked before scoring. A failed read discards the batch.
    pub fn top_k_reranked_many_with_options(
        &self, queries: &Array2<f64>, scoring_index: &SimilarityIndex, k: usize,
        probes: usize, seed: Option<u64>, options: &[SearchOptions<'_>],
        exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<Vec<Vec<SimilarityMatch>>> {
        self.validate_rerank(queries.ncols(), scoring_index, probes)?;
        if options.len() != queries.nrows() {
            return Err(input(SearchError::QueryOptionsCountMismatch {
                expected: queries.nrows(), actual: options.len(),
            }));
        }
        for option in options { option.validate(self.len()).map_err(input)?; }
        self.rerank_batch(queries, scoring_index, k, probes, seed, |row| options[row], exclude_indices)
    }

    fn rerank_batch<'a>(
        &self, queries: &Array2<f64>, scoring_index: &SimilarityIndex, k: usize,
        probes: usize, seed: Option<u64>, options: impl Fn(usize) -> SearchOptions<'a> + Sync,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<Vec<Vec<SimilarityMatch>>> {
        validate_many_exclusions(exclude_indices, queries.nrows(), self.len()).map_err(input)?;
        self.check_source()?;
        let result = queries.axis_iter(Axis(0)).into_par_iter().enumerate().map(|(row, query)| {
            self.rerank_row(query, scoring_index, k, probes, seed, options(row),
                exclude_indices.and_then(|ids| ids[row]))
        }).collect::<io::Result<Vec<_>>>()?;
        self.check_source()?;
        Ok(result)
    }

    fn rerank_row(
        &self, query: ArrayView1<'_, f64>, scoring_index: &SimilarityIndex, k: usize,
        probes: usize, seed: Option<u64>, options: SearchOptions<'_>,
        query_exclusion: Option<usize>,
    ) -> io::Result<Vec<SimilarityMatch>> {
        let k = k.min(options.candidate_count(self.len())).min(self.valid_rows);
        if k == 0 { return Ok(Vec::new()); }
        let mut scaled = Array1::from_iter(query.iter().copied());
        let norm = prepare_in_place(scaled.view_mut());
        if !norm.is_finite() { return Ok(Vec::new()); }

        let measure = scoring_index.measure();
        let scorer = if measure == SimilarityMeasure::CosineSimilarity {
            QueryScorer::from_prepared_coordinates(scaled.view(), norm, measure, seed)
        } else {
            QueryScorer::from_owned(query.to_owned(), measure, seed)
        };
        if !scorer.valid_query { return Ok(Vec::new()); }
        let mut candidates = BucketUnion::new(self, scaled.view(), probes, options, query_exclusion)?;
        let mut best = BinaryHeap::new();
        while let Some(row) = candidates.next_row()? {
            let score = scoring_index.score(&scorer, row);
            retain_score(&mut best, k, options.min_score, row, score)?;
        }
        Ok(sorted_matches(best))
    }
}
