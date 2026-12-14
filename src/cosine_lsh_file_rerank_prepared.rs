//! Fused angular retrieval and reranking with independently prepared queries.

use super::{input, invalid, retain_score, BucketUnion, CosineLshError, CosineLshFileIndex};
use crate::index::persistence::SnapshotReader;
use crate::search::{sorted_matches, validate_dimensions, validate_many_exclusions, QueryScorer, RankedMatch};
use crate::{SearchError, SearchOptions, SimilarityIndex, SimilarityMatch, SimilarityMeasure};
use rayon::prelude::*;
use std::{collections::BinaryHeap, fs::File, io::{self, Read}, path::Path};

fn validate_chunk_rows(rows: usize) -> io::Result<()> {
    if rows == 0 {
        Err(io::Error::new(io::ErrorKind::InvalidInput, "chunk_rows must be positive"))
    } else {
        Ok(())
    }
}

struct PreparedQuery<'a, 'q> {
    candidates: BucketUnion<'a>,
    next: Option<usize>,
    scorer: QueryScorer<'q>,
    best: BinaryHeap<RankedMatch>,
    k: usize,
    minimum: Option<f64>,
    extra_exclusion: Option<usize>,
}

impl PreparedQuery<'_, '_> {
    fn score_chunk(&mut self, offset: usize, chunk: &SimilarityIndex) -> io::Result<()> {
        let end = offset + chunk.len();
        while let Some(row) = self.next {
            if row >= end { break; }
            let local = row.checked_sub(offset)
                .ok_or_else(|| invalid("angular postings are out of order"))?;
            if Some(row) != self.extra_exclusion {
                let score = chunk.score_with_row_id(&self.scorer, local, row);
                retain_score(&mut self.best, self.k, self.minimum, row, score)?;
            }
            self.next = self.candidates.next_row()?;
        }
        Ok(())
    }
}

impl CosineLshFileIndex {
    fn validate_prepared_rerank(
        &self, angular_queries: &SimilarityIndex, scoring_queries: &SimilarityIndex,
        target_rows: usize, target_dimensions: usize, target_measure: SimilarityMeasure,
        probes: usize,
    ) -> io::Result<()> {
        if angular_queries.measure() != SimilarityMeasure::CosineSimilarity {
            return Err(input(SearchError::IndexMeasureMismatch {
                expected: SimilarityMeasure::CosineSimilarity, actual: angular_queries.measure(),
            }));
        }
        self.validate_query(angular_queries.dimensions(), probes)?;
        validate_dimensions(scoring_queries.dimensions(), self.dimensions()).map_err(input)?;
        validate_dimensions(target_dimensions, self.dimensions()).map_err(input)?;
        if scoring_queries.len() != angular_queries.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!(
                "scoring query index has {} rows; expected {} rows aligned with angular queries",
                scoring_queries.len(), angular_queries.len(),
            )));
        }
        if scoring_queries.measure() != target_measure {
            return Err(input(SearchError::IndexMeasureMismatch {
                expected: target_measure, actual: scoring_queries.measure(),
            }));
        }
        if target_rows != self.len() {
            return Err(input(CosineLshError::RerankRowCountMismatch {
                expected: self.len(), actual: target_rows,
            }));
        }
        Ok(())
    }

    /// Retrieve with prepared cosine queries and rerank with independently
    /// prepared target-metric queries. No query is normalized, ranked or binned
    /// again. Angular/scoring query rows must describe the same queries in the
    /// same order; angular/scoring candidate rows must likewise be aligned.
    /// Shapes and measures are checked, but document identity is caller-owned.
    ///
    /// Original candidate IDs determine seeded target scores and tie order.
    /// The bucket union streams into bounded top-k heaps, without a complete
    /// shortlist or score matrix. Shared and per-query exclusions both apply.
    /// All arguments and source identity validate even for empty input or k = 0.
    pub fn top_k_reranked_index(
        &self, angular_queries: &SimilarityIndex, scoring_queries: &SimilarityIndex,
        scoring_index: &SimilarityIndex, k: usize, probes: usize, seed: Option<u64>,
        options: SearchOptions<'_>, exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<Vec<Vec<SimilarityMatch>>> {
        options.validate(self.len()).map_err(input)?;
        self.rerank_prepared_batch(angular_queries, scoring_queries, scoring_index,
            k, probes, seed, |_| options, exclude_indices)
    }

    /// Prepared-query reranking with one metadata selection, threshold and
    /// exclusion per query. Each exclusion combines with exclude_indices.
    pub fn top_k_reranked_index_with_options(
        &self, angular_queries: &SimilarityIndex, scoring_queries: &SimilarityIndex,
        scoring_index: &SimilarityIndex, k: usize, probes: usize, seed: Option<u64>,
        options: &[SearchOptions<'_>], exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<Vec<Vec<SimilarityMatch>>> {
        if options.len() != angular_queries.len() {
            return Err(input(SearchError::QueryOptionsCountMismatch {
                expected: angular_queries.len(), actual: options.len(),
            }));
        }
        self.rerank_prepared_batch(angular_queries, scoring_queries, scoring_index,
            k, probes, seed, |row| options[row], exclude_indices)
    }

    fn rerank_prepared_batch<'a>(
        &'a self, angular_queries: &SimilarityIndex, scoring_queries: &SimilarityIndex,
        scoring_index: &SimilarityIndex, k: usize, probes: usize, seed: Option<u64>,
        options: impl Fn(usize) -> SearchOptions<'a> + Sync,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<Vec<Vec<SimilarityMatch>>> {
        self.validate_prepared_rerank(angular_queries, scoring_queries, scoring_index.len(),
            scoring_index.dimensions(), scoring_index.measure(), probes)?;
        validate_many_exclusions(exclude_indices, angular_queries.len(), self.len()).map_err(input)?;
        for row in 0..angular_queries.len() { options(row).validate(self.len()).map_err(input)?; }
        self.check_source()?;
        let result = (0..angular_queries.len()).into_par_iter().map(|row| {
            let Some(mut query) = self.prepared_rerank_query(angular_queries, scoring_queries,
                row, k, probes, seed, options(row), exclude_indices.and_then(|ids| ids[row]), None)?
                else { return Ok(Vec::new()); };
            query.score_chunk(0, scoring_index)?;
            Ok(sorted_matches(query.best))
        }).collect::<io::Result<Vec<_>>>()?;
        self.check_source()?;
        Ok(result)
    }

    /// Rerank prepared queries against a saved target without loading its full
    /// corpus. At most chunk_rows target rows are decoded at once. The complete
    /// target schema, rows, checksum and EOF validate before results return,
    /// including empty query batches, empty selections and k = 0.
    ///
    /// Query and candidate alignment requirements, scores, filters and ties
    /// match [`Self::top_k_reranked_index`]. Every query retains bounded bucket
    /// cursors and top-k state while all queries share one target-file pass.
    pub fn top_k_reranked_file_index(
        &self, angular_queries: &SimilarityIndex, scoring_queries: &SimilarityIndex,
        scoring_path: impl AsRef<Path>, k: usize, probes: usize, seed: Option<u64>,
        chunk_rows: usize, options: SearchOptions<'_>, exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<Vec<Vec<SimilarityMatch>>> {
        validate_chunk_rows(chunk_rows)?;
        options.validate(self.len()).map_err(input)?;
        let reader = SnapshotReader::new(File::open(scoring_path)?)?;
        let (result, reader) = self.rerank_prepared_snapshot(angular_queries, scoring_queries,
            reader, k, probes, seed, chunk_rows, |_| options, exclude_indices, None)?;
        reader.finish()?;
        self.check_source()?;
        Ok(result)
    }

    /// Saved-target prepared reranking with distinct per-query filters.
    pub fn top_k_reranked_file_index_with_options(
        &self, angular_queries: &SimilarityIndex, scoring_queries: &SimilarityIndex,
        scoring_path: impl AsRef<Path>, k: usize, probes: usize, seed: Option<u64>,
        chunk_rows: usize, options: &[SearchOptions<'_>], exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<Vec<Vec<SimilarityMatch>>> {
        validate_chunk_rows(chunk_rows)?;
        if options.len() != angular_queries.len() {
            return Err(input(SearchError::QueryOptionsCountMismatch {
                expected: angular_queries.len(), actual: options.len(),
            }));
        }
        for option in options { option.validate(self.len()).map_err(input)?; }
        let reader = SnapshotReader::new(File::open(scoring_path)?)?;
        let (result, reader) = self.rerank_prepared_snapshot(angular_queries, scoring_queries,
            reader, k, probes, seed, chunk_rows, |row| options[row], exclude_indices, None)?;
        reader.finish()?;
        self.check_source()?;
        Ok(result)
    }

    // Return the consumed reader rather than finishing it so a pinned owner can
    // verify the pass against its previous content hash. Results must not be
    // published until the caller finishes or validates that returned reader.
    // Options supplied by a closure have one entry per local query; callers
    // with a shared option must also validate it when the batch is empty.
    pub(crate) fn rerank_prepared_snapshot<'a, R: Read>(
        &'a self, angular_queries: &SimilarityIndex, scoring_queries: &SimilarityIndex,
        mut reader: SnapshotReader<R>, k: usize, probes: usize, seed: Option<u64>,
        chunk_rows: usize, options: impl Fn(usize) -> SearchOptions<'a> + Sync,
        exclude_indices: Option<&[Option<usize>]>, extra_exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<(Vec<Vec<SimilarityMatch>>, SnapshotReader<R>)> {
        validate_chunk_rows(chunk_rows)?;
        self.validate_prepared_rerank(angular_queries, scoring_queries, reader.len(),
            reader.dimensions(), reader.measure(), probes)?;
        if reader.remaining_rows() != reader.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,
                "prepared reranking requires an unread scoring snapshot"));
        }
        validate_many_exclusions(exclude_indices, angular_queries.len(), self.len()).map_err(input)?;
        validate_many_exclusions(extra_exclude_indices, angular_queries.len(), self.len()).map_err(input)?;
        for row in 0..angular_queries.len() { options(row).validate(self.len()).map_err(input)?; }
        self.check_source()?;
        let mut states = (0..angular_queries.len()).into_par_iter().map(|row| {
            self.prepared_rerank_query(angular_queries, scoring_queries, row, k, probes,
                seed, options(row), exclude_indices.and_then(|ids| ids[row]),
                extra_exclude_indices.and_then(|ids| ids[row]))
        }).collect::<io::Result<Vec<_>>>()?;

        while states.iter().flatten().any(|state| state.next.is_some()) {
            if reader.remaining_rows() == 0 {
                return Err(invalid("angular posting falls outside scoring snapshot"));
            }
            let offset = reader.len() - reader.remaining_rows();
            let chunk = reader.read_chunk(chunk_rows)?;
            states.par_iter_mut().flatten().try_for_each(|state| state.score_chunk(offset, &chunk))?;
        }
        // Every row still validates even when no query can return a result or
        // all eligible postings occurred near the beginning of the snapshot.
        reader.skip_empty_raw_rows();
        while reader.remaining_rows() != 0 { drop(reader.read_chunk(chunk_rows)?); }
        self.check_source()?;
        let result = states.into_iter()
            .map(|state| state.map_or_else(Vec::new, |query| sorted_matches(query.best)))
            .collect();
        Ok((result, reader))
    }

    fn prepared_rerank_query<'a, 'q>(
        &'a self, angular_queries: &SimilarityIndex, scoring_queries: &'q SimilarityIndex,
        row: usize, k: usize, probes: usize, seed: Option<u64>, options: SearchOptions<'a>,
        exclusion: Option<usize>, extra_exclusion: Option<usize>,
    ) -> io::Result<Option<PreparedQuery<'a, 'q>>> {
        let k = k.min(options.candidate_count(self.len())).min(self.valid_rows);
        if k == 0 { return Ok(None); }
        let angular = angular_queries.query_scorer(row, None);
        let Some(values) = angular.cosine_coordinates() else { return Ok(None); };
        let scorer = scoring_queries.query_scorer(row, seed);
        if !scorer.valid_query { return Ok(None); }
        let mut candidates = BucketUnion::new(self, values, probes, options, exclusion)?;
        let next = candidates.next_row()?;
        if next.is_none() { return Ok(None); }
        Ok(Some(PreparedQuery { candidates, next, scorer, best: BinaryHeap::new(),
            k, minimum: options.min_score, extra_exclusion }))
    }
}
