//! Join sorted angular bucket postings with a sequential pass over a saved target.

use super::{input, invalid, retain_score, BucketUnion, CosineLshError, CosineLshFileIndex};
use crate::cosine::prepare_in_place;
use crate::search::{sorted_matches, validate_dimensions, validate_many_exclusions, QueryScorer, RankedMatch};
use crate::{SearchError, SearchOptions, SimilarityIndex, SimilarityIndexReader, SimilarityMatch, SimilarityMeasure};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rayon::prelude::*;
use std::{collections::BinaryHeap, io, path::Path};

struct Query<'a> {
    candidates: BucketUnion<'a>,
    next: Option<usize>,
    scorer: QueryScorer<'static>,
    best: BinaryHeap<RankedMatch>,
    k: usize,
    minimum: Option<f64>,
}

impl Query<'_> {
    fn score_chunk(&mut self, offset: usize, chunk: &SimilarityIndex) -> io::Result<()> {
        let end = offset + chunk.len();
        while let Some(row) = self.next {
            if row >= end { break; }
            let local = row.checked_sub(offset).ok_or_else(|| invalid("angular postings are out of order"))?;
            let score = chunk.score_with_row_id(&self.scorer, local, row);
            retain_score(&mut self.best, self.k, self.minimum, row, score)?;
            self.next = self.candidates.next_row()?;
        }
        Ok(())
    }
}

impl CosineLshFileIndex {
    /// Rerank streamed angular postings using an aligned prepared snapshot of any
    /// measure. Scores use original row IDs. At most `chunk_rows` scoring rows
    /// are resident; the complete target is validated before matches are returned.
    pub fn top_k_reranked_file(
        &self, query: &Array1<f64>, scoring_path: impl AsRef<Path>, k: usize, probes: usize,
        seed: Option<u64>, chunk_rows: usize, options: SearchOptions<'_>,
    ) -> io::Result<Vec<SimilarityMatch>> {
        options.validate(self.len()).map_err(input)?;
        let rows = self.rerank_file_batch(query.view().insert_axis(Axis(0)), scoring_path.as_ref(),
            k, probes, seed, chunk_rows, |_| options, None)?;
        Ok(rows.into_iter().next().expect("one input query"))
    }

    /// Rerank a batch using a single sequential pass over the target. All queries
    /// share search options and may additionally exclude one row each.
    pub fn top_k_reranked_file_many(
        &self, queries: &Array2<f64>, scoring_path: impl AsRef<Path>, k: usize, probes: usize,
        seed: Option<u64>, chunk_rows: usize, options: SearchOptions<'_>,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<Vec<Vec<SimilarityMatch>>> {
        options.validate(self.len()).map_err(input)?;
        self.rerank_file_batch(queries.view(), scoring_path.as_ref(), k, probes, seed, chunk_rows,
            |_| options, exclude_indices)
    }

    /// Rerank a batch with a distinct metadata selection, minimum and exclusion
    /// for each query. Result order follows query order. Empty batches also
    /// validate the scoring snapshot.
    pub fn top_k_reranked_file_many_with_options(
        &self, queries: &Array2<f64>, scoring_path: impl AsRef<Path>, k: usize, probes: usize,
        seed: Option<u64>, chunk_rows: usize, options: &[SearchOptions<'_>],
        exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<Vec<Vec<SimilarityMatch>>> {
        if options.len() != queries.nrows() {
            return Err(input(SearchError::QueryOptionsCountMismatch {
                expected: queries.nrows(), actual: options.len(),
            }));
        }
        for option in options { option.validate(self.len()).map_err(input)?; }
        self.rerank_file_batch(queries.view(), scoring_path.as_ref(), k, probes, seed, chunk_rows,
            |row| options[row], exclude_indices)
    }

    fn rerank_file_batch<'a>(
        &'a self, queries: ArrayView2<'_, f64>, scoring_path: &Path, k: usize, probes: usize,
        seed: Option<u64>, chunk_rows: usize, options: impl Fn(usize) -> SearchOptions<'a> + Sync,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<Vec<Vec<SimilarityMatch>>> {
        self.validate_query(queries.ncols(), probes)?;
        validate_many_exclusions(exclude_indices, queries.nrows(), self.len()).map_err(input)?;
        self.check_source()?;
        let mut reader = SimilarityIndexReader::open(scoring_path, chunk_rows)?;
        validate_dimensions(reader.dimensions(), self.dimensions()).map_err(input)?;
        if reader.total_rows() != self.len() {
            return Err(input(CosineLshError::RerankRowCountMismatch {
                expected: self.len(), actual: reader.total_rows(),
            }));
        }
        let measure = reader.measure();
        let mut states = queries.axis_iter(Axis(0)).into_par_iter().enumerate().map(|(row, query)| {
            self.saved_target_query(query, measure, k, probes, seed, options(row),
                exclude_indices.and_then(|excluded| excluded[row]))
        }).collect::<io::Result<Vec<_>>>()?;

        while states.iter().flatten().any(|state| state.next.is_some()) {
            let (offset, chunk) = reader.next().transpose()?
                .ok_or_else(|| invalid("angular posting falls outside scoring snapshot"))?;
            states.par_iter_mut().flatten().try_for_each(|state| state.score_chunk(offset, &chunk))?;
        }
        // This also verifies corrupt or trailing data beyond the last eligible row.
        reader.finish()?;
        self.check_source()?;
        Ok(states.into_iter().map(|state| state.map_or_else(Vec::new, |q| sorted_matches(q.best))).collect())
    }

    fn saved_target_query<'a>(
        &'a self, query: ArrayView1<'_, f64>, measure: SimilarityMeasure, k: usize,
        probes: usize, seed: Option<u64>, options: SearchOptions<'a>, exclusion: Option<usize>,
    ) -> io::Result<Option<Query<'a>>> {
        let k = k.min(options.candidate_count(self.len())).min(self.valid_rows);
        if k == 0 { return Ok(None); }
        let mut scaled = query.to_owned();
        let norm = prepare_in_place(scaled.view_mut());
        if !norm.is_finite() { return Ok(None); }
        let mut candidates = BucketUnion::new(self, scaled.view(), probes, options, exclusion)?;
        let next = candidates.next_row()?;
        if next.is_none() { return Ok(None); }
        let scorer = if measure == SimilarityMeasure::CosineSimilarity {
            QueryScorer::from_prepared_coordinates(scaled.view(), norm, measure, seed).into_owned()
        } else {
            QueryScorer::from_owned(query.to_owned(), measure, seed)
        };
        Ok(scorer.valid_query.then(|| Query {
            candidates, next, scorer, best: BinaryHeap::new(), k, minimum: options.min_score,
        }))
    }
}
