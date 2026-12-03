//! Bounded many-query ranking over angular shortlists.

use super::{CosineLshError, CosineLshIndex};
use crate::search::{validate_many_exclusions, QueryScorer};
use crate::{SearchError, SearchOptions, SimilarityMatch, SimilarityMeasure};
use ndarray::{Array2, ArrayView1, Axis};
use rayon::prelude::*;

impl CosineLshIndex {
    // Streaming callers validate schemas, probes, filters, and exclusions
    // before ranking. Reuse the stream's owned query preparation directly;
    // cosine scores do not depend on local versus global candidate row IDs.
    pub(crate) fn top_k_cosine_scorer(
        &self,
        scorer: &QueryScorer<'_>,
        k: usize,
        probes: usize,
        options: SearchOptions<'_>,
        query_exclusion: Option<usize>,
        parallel: bool,
    ) -> Vec<SimilarityMatch> {
        if k == 0 || options.candidate_count(self.len()) == 0
            || self.tables[0].postings.is_empty()
        {
            return Vec::new();
        }
        let Some(scaled) = scorer.cosine_coordinates() else { return Vec::new(); };
        self.rank_angular_candidates(scaled, k, probes, options, query_exclusion, parallel,
            |candidate| self.index.score(scorer, candidate))
    }

    /// Rank each logical query row within its own angular shortlist.
    ///
    /// Results preserve query order and exactly match separate [`Self::top_k`]
    /// calls with the same probe budget, inclusive minimum, and row exclusion.
    /// `exclude_indices`, when supplied, has one optional original corpus row
    /// ID per query. All dimensions, probe limits, and exclusions are checked
    /// before returning, including for empty batches and k = 0.
    ///
    /// Queries run in parallel, merging borrowed bucket postings per worker
    /// without materializing complete shortlists. No query-by-corpus score
    /// matrix is retained. A single query parallelizes candidate scoring in
    /// fixed-size blocks instead. Output storage is
    /// O(queries * min(k, corpus rows)).
    pub fn top_k_many(
        &self,
        queries: &Array2<f64>,
        k: usize,
        probes_per_table: usize,
        min_score: Option<f64>,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, CosineLshError> {
        self.top_k_many_filtered(queries, k, probes_per_table, SearchOptions {
            selection: None, min_score, exclude_index: None,
        }, exclude_indices)
    }

    /// Rank a query batch with a common metadata selection, inclusive score
    /// threshold, and optional common excluded row. Each per-query exclusion
    /// is applied in addition to the common exclusion. All eligible IDs remain
    /// original corpus IDs. Filters apply during bucket collection, before
    /// deduplication and scoring; only retrieved eligible rows are ranked.
    /// Schema, filters, and every exclusion are checked before parallel work,
    /// including when k = 0 or a query batch or selection is empty.
    pub fn top_k_many_filtered(
        &self,
        queries: &Array2<f64>,
        k: usize,
        probes_per_table: usize,
        options: SearchOptions<'_>,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, CosineLshError> {
        self.validate_query(queries.ncols(), probes_per_table)?;
        options.validate(self.len())?;
        validate_many_exclusions(exclude_indices, queries.nrows(), self.len())?;
        if k == 0 || options.candidate_count(self.len()) == 0 {
            return Ok(vec![Vec::new(); queries.nrows()]);
        }
        let parallel_candidates = queries.nrows() == 1;
        queries.axis_iter(Axis(0)).into_par_iter().enumerate()
            .map(|(row_index, row)| {
                self.top_k_row(row, k, probes_per_table, options,
                    exclude_indices.and_then(|indices| indices[row_index]), parallel_candidates)
            })
            .collect()
    }

    /// Rank each query against its own metadata selection, threshold, and
    /// excluded row. There must be exactly one option per logical query row;
    /// optional per-query exclusions combine with each option's exclusion.
    /// An absent selection admits all angular candidates, while an empty one
    /// admits none. Validation covers all options before any query is scored.
    /// Borrowed bucket streams and bounded ranking heaps are worker-local;
    /// complete angular shortlists are never allocated during ranking.
    pub fn top_k_many_with_options(
        &self,
        queries: &Array2<f64>,
        k: usize,
        probes_per_table: usize,
        options: &[SearchOptions<'_>],
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, CosineLshError> {
        self.validate_query(queries.ncols(), probes_per_table)?;
        if options.len() != queries.nrows() {
            return Err(SearchError::QueryOptionsCountMismatch {
                expected: queries.nrows(), actual: options.len(),
            }.into());
        }
        for option in options { option.validate(self.len())?; }
        validate_many_exclusions(exclude_indices, queries.nrows(), self.len())?;
        if k == 0 { return Ok(vec![Vec::new(); queries.nrows()]); }
        let parallel_candidates = queries.nrows() == 1;
        options.par_iter().enumerate().map(|(row, &option)| {
            self.top_k_row(queries.row(row), k, probes_per_table, option,
                exclude_indices.and_then(|indices| indices[row]), parallel_candidates)
        }).collect()
    }

    pub(super) fn top_k_row(
        &self,
        query: ArrayView1<'_, f64>,
        k: usize,
        probes: usize,
        options: SearchOptions<'_>,
        query_exclusion: Option<usize>,
        parallel: bool,
    ) -> Result<Vec<SimilarityMatch>, CosineLshError> {
        if k == 0 || options.candidate_count(self.len()) == 0 { return Ok(Vec::new()); }
        let Some((scaled, norm)) = self.prepare_query(query) else { return Ok(Vec::new()); };
        self.top_k_prepared_row(scaled.view(), norm, k, probes, options, query_exclusion, parallel)
    }

    // Callers validate dimensions, probe budgets, options, and exclusions.
    // The norm and coordinates are borrowed from a validated prepared row or
    // produced once by prepare_query; no row copy or normalization is needed.
    pub(super) fn top_k_prepared_row(
        &self,
        scaled: ArrayView1<'_, f64>,
        norm: f64,
        k: usize,
        probes: usize,
        options: SearchOptions<'_>,
        query_exclusion: Option<usize>,
        parallel: bool,
    ) -> Result<Vec<SimilarityMatch>, CosineLshError> {
        if k == 0 || !norm.is_finite() || norm <= 0.0 || scaled.is_empty()
            || options.candidate_count(self.len()) == 0 || self.tables[0].postings.is_empty()
        {
            return Ok(Vec::new());
        }
        let scorer = QueryScorer::from_prepared_coordinates(
            scaled, norm, SimilarityMeasure::CosineSimilarity, None,
        );
        Ok(self.rank_angular_candidates(scaled, k, probes, options, query_exclusion, parallel,
            |candidate| self.index.score(&scorer, candidate)))
    }
}
