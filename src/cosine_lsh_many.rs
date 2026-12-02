//! Bounded many-query ranking over angular shortlists.

use super::{CosineLshError, CosineLshIndex};
use crate::search::{validate_many_exclusions, QueryScorer};
use crate::{SearchOptions, SimilarityMatch, SimilarityMeasure};
use ndarray::{Array2, ArrayView1, Axis};
use rayon::prelude::*;

impl CosineLshIndex {
    /// Rank each logical query row within its own angular shortlist.
    ///
    /// Results preserve query order and exactly match separate [`Self::top_k`]
    /// calls with the same probe budget, inclusive minimum, and row exclusion.
    /// `exclude_indices`, when supplied, has one optional original corpus row
    /// ID per query. All dimensions, probe limits, and exclusions are checked
    /// before returning, including for empty batches and k = 0.
    ///
    /// Queries run in parallel, with at most one active shortlist per worker;
    /// shortlists are released after ranking each row. No query-by-corpus
    /// score matrix or complete batch of shortlists is retained. A single
    /// query parallelizes candidate scoring instead. Output storage is
    /// O(queries * min(k, corpus rows)).
    pub fn top_k_many(
        &self,
        queries: &Array2<f64>,
        k: usize,
        probes_per_table: usize,
        min_score: Option<f64>,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<Vec<Vec<SimilarityMatch>>, CosineLshError> {
        self.validate_query(queries.ncols(), probes_per_table)?;
        let options = SearchOptions { selection: None, min_score, exclude_index: None };
        options.validate(self.len())?;
        validate_many_exclusions(exclude_indices, queries.nrows(), self.len())?;
        if k == 0 {
            return Ok(vec![Vec::new(); queries.nrows()]);
        }
        let parallel_candidates = queries.nrows() == 1;
        queries.axis_iter(Axis(0)).into_par_iter().enumerate()
            .map(|(row_index, row)| {
                let options = SearchOptions {
                    exclude_index: exclude_indices.and_then(|indices| indices[row_index]),
                    ..options
                };
                self.top_k_row(row, k, probes_per_table, options, parallel_candidates)
            })
            .collect()
    }

    pub(super) fn top_k_row(
        &self,
        query: ArrayView1<'_, f64>,
        k: usize,
        probes: usize,
        options: SearchOptions<'_>,
        parallel: bool,
    ) -> Result<Vec<SimilarityMatch>, CosineLshError> {
        let Some((scaled, norm)) = self.prepare_query(query) else { return Ok(Vec::new()); };
        let selection = self.shortlist(scaled.view(), probes)?;
        let options = SearchOptions { selection: Some(&selection), ..options };
        let scorer = QueryScorer::from_prepared_coordinates(
            scaled.view(), norm, SimilarityMeasure::CosineSimilarity, None,
        );
        Ok(self.index.top_k_scorer(&scorer, k, parallel, options, None))
    }
}
