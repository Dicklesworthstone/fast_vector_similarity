//! Transactional cosine ANN shard appends using the existing streaming heaps.

use super::{merge_best, snapshot_input, validate_row_count};
use crate::{
    CosineLshIndex, SearchError, SearchOptions, SimilarityMeasure, StreamingSearchError,
    StreamingTopK, StreamingTopKMany,
};
use crate::search::QueryScorer;
use crate::{CosineLshFileIndex, SimilarityMatch};
use rayon::prelude::*;
use std::{io, path::Path};

fn validate_shard(
    shard_dimensions: usize,
    maximum: usize,
    dimensions: usize,
    measure: SimilarityMeasure,
    probes: usize,
) -> Result<(), StreamingSearchError> {
    if shard_dimensions != dimensions {
        return Err(StreamingSearchError::BlockDimensionMismatch {
            expected: dimensions, actual: shard_dimensions,
        });
    }
    if measure != SimilarityMeasure::CosineSimilarity {
        return Err(StreamingSearchError::IndexMeasureMismatch {
            expected: measure, actual: SimilarityMeasure::CosineSimilarity,
        });
    }
    if probes == 0 || probes > maximum {
        return Err(StreamingSearchError::InvalidLshProbeCount { probes, maximum });
    }
    Ok(())
}

fn merge_shard_matches(
    previous: &[SimilarityMatch], mut incoming: Vec<SimilarityMatch>, offset: usize, k: usize,
) -> Vec<SimilarityMatch> {
    for entry in &mut incoming { entry.index += offset; }
    merge_best(previous, &incoming, k)
}

impl StreamingTopK {
    /// Retrieve approximate cosine neighbors from the next independent LSH shard.
    ///
    /// This stream must use cosine and the shard's dimension. The cached query
    /// is reused without copying or normalizing it again. Each shard may use
    /// different hyperplanes, seeds, table counts, and signature widths; the
    /// probe budget is checked against this shard. Retrieved candidates receive
    /// exact cosine scores, and the best k join the existing global results.
    /// This retrieves a union of shard shortlists, not the buckets of a newly
    /// built monolithic index. Probing every bucket of each shard gives exact
    /// concatenated cosine results for all its eligible active rows.
    ///
    /// All shard rows consume global IDs, including undefined or deleted rows.
    /// Exact raw/prepared blocks and LSH shards may be interleaved. No shard or
    /// full shortlist is retained. Schema, probes, and row-count overflow are
    /// checked before any mutation, even with k = 0 or an undefined query.
    pub fn add_lsh_index(
        &mut self,
        index: &CosineLshIndex,
        probes_per_table: usize,
    ) -> Result<(), StreamingSearchError> {
        self.add_lsh_index_filtered(index, probes_per_table, SearchOptions::default())
    }

    /// Append an LSH shard using shard-local metadata and exclusion filters.
    ///
    /// Filters intersect the retrieved candidates before bounded top-k ranking.
    /// `selection` must have this shard's corpus length; `exclude_index` is a
    /// local row ID. The finite minimum is inclusive and applies only to this
    /// append. Every supplied row advances `rows_seen`, even if ineligible.
    /// Invalid schema, probes, filters, or counts leave all state unchanged.
    pub fn add_lsh_index_filtered(
        &mut self,
        index: &CosineLshIndex,
        probes_per_table: usize,
        options: SearchOptions<'_>,
    ) -> Result<(), StreamingSearchError> {
        validate_shard(index.dimensions(), index.max_probes_per_table(),
            self.dimensions, self.measure, probes_per_table)?;
        options.validate(index.len()).map_err(StreamingSearchError::InvalidFilter)?;
        let next_rows = validate_row_count(index.len(), self.rows_seen)?;
        let matches = index.top_k_cosine_scorer(
            &self.scorer, self.k, probes_per_table, options, None, true,
        );
        self.best = merge_shard_matches(&self.best, matches, self.rows_seen, self.k);
        self.rows_seen = next_rows;
        Ok(())
    }

    /// Validate and search one saved LSH shard with bounded memory.
    ///
    /// The saved planes stay in memory while postings and corpus rows are read
    /// from one pinned file. Even a single shard may exceed available RAM.
    /// Checksum, structure, and trailing EOF validation complete before any
    /// stream mutation, including for k = 0 or an undefined query. Invalid
    /// schema, filters, or probes report `io::ErrorKind::InvalidInput`; any
    /// rejected file leaves both matches and progress unchanged.
    pub fn add_lsh_file(
        &mut self,
        path: impl AsRef<Path>,
        probes_per_table: usize,
    ) -> io::Result<()> {
        self.add_lsh_file_filtered(path, probes_per_table, SearchOptions::default())
    }

    /// Search a complete saved LSH shard with shard-local filters.
    ///
    /// The file is opened once and the fully validated shard is borrowed only
    /// for this append. Filters have the same meaning as `add_lsh_index_filtered`.
    pub fn add_lsh_file_filtered(
        &mut self,
        path: impl AsRef<Path>,
        probes_per_table: usize,
        options: SearchOptions<'_>,
    ) -> io::Result<()> {
        let index = CosineLshFileIndex::open(path)?;
        self.add_open_lsh_file_filtered(&index, probes_per_table, options)
    }

    /// Search an already validated, pinned LSH shard with shard-local filters.
    pub fn add_open_lsh_file_filtered(
        &mut self, index: &CosineLshFileIndex, probes_per_table: usize, options: SearchOptions<'_>,
    ) -> io::Result<()> {
        validate_shard(index.dimensions(), index.max_probes_per_table(),
            self.dimensions, self.measure, probes_per_table).map_err(snapshot_input)?;
        let next_rows = validate_row_count(index.len(), self.rows_seen).map_err(snapshot_input)?;
        let matches = index.top_k_cosine_scorer(&self.scorer, self.k, probes_per_table, options, None)?;
        self.best = merge_shard_matches(&self.best, matches, self.rows_seen, self.k);
        self.rows_seen = next_rows;
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum ShardOptions<'a, 'b> {
    Shared(SearchOptions<'a>),
    PerQuery(&'b [SearchOptions<'a>]),
}

impl<'a> ShardOptions<'a, '_> {
    fn for_query(self, query: usize) -> SearchOptions<'a> {
        match self {
            Self::Shared(option) => option,
            Self::PerQuery(options) => options[query],
        }
    }
}

impl StreamingTopKMany {
    /// Retrieve approximate neighbors for every query from one LSH shard.
    ///
    /// Requires a cosine stream with matching dimensions. Independent shard
    /// hyperplanes/configurations are allowed; `probes_per_table` applies to
    /// this append. Exact scores for retrieved candidates merge into the same
    /// global top k used by exact raw/prepared blocks. Probing every bucket in
    /// every shard recovers exact cosine search over all eligible active rows.
    /// Shard storage is borrowed only for this call. Queries reuse their owned
    /// preparation and rank bounded bucket streams without a full shortlist.
    pub fn add_lsh_index(
        &mut self,
        index: &CosineLshIndex,
        probes_per_table: usize,
    ) -> Result<(), StreamingSearchError> {
        self.add_lsh_index_filtered(index, probes_per_table, SearchOptions::default(), None)
    }

    /// Append an LSH shard with shared local filters and global query exclusions.
    ///
    /// Selection and `options.exclude_index` use shard-local IDs. Additional
    /// `exclude_indices` has one optional global stream row ID per query; IDs
    /// outside this shard (including future rows) are ignored. Both exclusion
    /// kinds apply before ranking. All shard rows consume global positions,
    /// including unselected, undefined, and deleted rows. Options affect this
    /// append only; earlier results keep their original eligibility rules.
    /// Validation precedes any mutation even for k = 0, empty queries/shards,
    /// empty selections, and undefined queries.
    pub fn add_lsh_index_filtered(
        &mut self,
        index: &CosineLshIndex,
        probes_per_table: usize,
        options: SearchOptions<'_>,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<(), StreamingSearchError> {
        self.add_lsh_inner(index, probes_per_table, ShardOptions::Shared(options), exclude_indices)
    }

    /// Append an LSH shard with one local filter per query.
    ///
    /// Per-query selections, thresholds, and local exclusions combine with
    /// optional global `exclude_indices`. Every option and count is validated
    /// before ranking any query or adopting any shard results.
    pub fn add_lsh_index_with_options(
        &mut self,
        index: &CosineLshIndex,
        probes_per_table: usize,
        options: &[SearchOptions<'_>],
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<(), StreamingSearchError> {
        self.add_lsh_inner(index, probes_per_table, ShardOptions::PerQuery(options), exclude_indices)
    }

    fn add_lsh_inner(
        &mut self,
        index: &CosineLshIndex,
        probes: usize,
        options: ShardOptions<'_, '_>,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<(), StreamingSearchError> {
        validate_shard(index.dimensions(), index.max_probes_per_table(),
            self.dimensions, self.measure, probes)?;
        let next_rows = self.validate_lsh_options(index.len(), options, exclude_indices)?;
        let parallel_candidates = self.len() == 1;
        let best = self.stage_lsh_matches(index.len(), exclude_indices, |query, scorer, excluded| {
            Ok::<_, StreamingSearchError>(index.top_k_cosine_scorer(
                scorer, self.k, probes, options.for_query(query), excluded, parallel_candidates,
            ))
        })?;
        self.best = best;
        self.rows_seen = next_rows;
        Ok(())
    }

    fn validate_lsh_options(
        &self, shard_rows: usize, options: ShardOptions<'_, '_>, exclude_indices: Option<&[Option<usize>]>,
    ) -> Result<usize, StreamingSearchError> {
        match options {
            ShardOptions::Shared(option) => {
                option.validate(shard_rows).map_err(StreamingSearchError::InvalidFilter)?;
                if let Some(excluded) = exclude_indices {
                    if excluded.len() != self.len() {
                        return Err(StreamingSearchError::InvalidFilter(
                            SearchError::ExclusionCountMismatch {
                                expected: self.len(), actual: excluded.len(),
                            },
                        ));
                    }
                }
            }
            ShardOptions::PerQuery(options) =>
                self.validate_query_options(shard_rows, options, exclude_indices)?,
        }
        validate_row_count(shard_rows, self.rows_seen)
    }

    fn stage_lsh_matches<E: Send>(
        &self, shard_rows: usize, exclude_indices: Option<&[Option<usize>]>,
        rank: impl Fn(usize, &QueryScorer<'_>, Option<usize>) -> Result<Vec<SimilarityMatch>, E> + Sync,
    ) -> Result<Vec<Vec<SimilarityMatch>>, E> {
        self.scorers.par_iter().zip(&self.best).enumerate()
            .map(|(query, (scorer, previous))| {
                let excluded = exclude_indices.and_then(|ids| ids[query])
                    .and_then(|global| global.checked_sub(self.rows_seen))
                    .filter(|&local| local < shard_rows);
                let matches = rank(query, scorer, excluded)?;
                Ok(merge_shard_matches(previous, matches, self.rows_seen, self.k))
            }).collect()
    }

    /// Search every query against one pinned, disk-backed LSH shard.
    ///
    /// Postings and corpus rows stay on disk throughout the append. The
    /// snapshot's full format, checksum, and EOF are validated even with k = 0
    /// or no queries. Errors leave every query's matches and progress unchanged.
    pub fn add_lsh_file(
        &mut self,
        path: impl AsRef<Path>,
        probes_per_table: usize,
    ) -> io::Result<()> {
        self.add_lsh_file_filtered(path, probes_per_table, SearchOptions::default(), None)
    }

    /// Load an LSH shard with shared local filters and global query exclusions.
    pub fn add_lsh_file_filtered(
        &mut self,
        path: impl AsRef<Path>,
        probes_per_table: usize,
        options: SearchOptions<'_>,
        exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<()> {
        let index = CosineLshFileIndex::open(path)?;
        self.add_open_lsh_file_filtered(&index, probes_per_table, options, exclude_indices)
    }

    /// Load an LSH shard with distinct local filters and global exclusions.
    pub fn add_lsh_file_with_options(
        &mut self,
        path: impl AsRef<Path>,
        probes_per_table: usize,
        options: &[SearchOptions<'_>],
        exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<()> {
        let index = CosineLshFileIndex::open(path)?;
        self.add_open_lsh_file_with_options(&index, probes_per_table, options, exclude_indices)
    }

    /// Append an already validated disk-backed index using shared local filters.
    pub fn add_open_lsh_file_filtered(
        &mut self, index: &CosineLshFileIndex, probes: usize,
        options: SearchOptions<'_>, exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<()> {
        self.add_open_lsh_inner(index, probes, ShardOptions::Shared(options), exclude_indices)
    }

    /// Append an already validated disk-backed index with per-query local filters.
    pub fn add_open_lsh_file_with_options(
        &mut self, index: &CosineLshFileIndex, probes: usize,
        options: &[SearchOptions<'_>], exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<()> {
        self.add_open_lsh_inner(index, probes, ShardOptions::PerQuery(options), exclude_indices)
    }

    fn add_open_lsh_inner(
        &mut self, index: &CosineLshFileIndex, probes: usize,
        options: ShardOptions<'_, '_>, exclude_indices: Option<&[Option<usize>]>,
    ) -> io::Result<()> {
        validate_shard(index.dimensions(), index.max_probes_per_table(),
            self.dimensions, self.measure, probes).map_err(snapshot_input)?;
        let next_rows = self.validate_lsh_options(index.len(), options, exclude_indices)
            .map_err(snapshot_input)?;
        index.check_source()?;
        let best = self.stage_lsh_matches(index.len(), exclude_indices, |query, scorer, excluded| {
            index.rank_scorer(scorer, self.k, probes, options.for_query(query), excluded)
        })?;
        index.check_source()?;
        self.best = best;
        self.rows_seen = next_rows;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array2};

    #[test]
    fn lsh_row_count_overflow_preserves_single_and_many_results() {
        let prepared = crate::SimilarityIndex::new(array![[1.0, 2.0]], SimilarityMeasure::CosineSimilarity);
        let shard = CosineLshIndex::from_index(&prepared, 2, 3, 41).unwrap();
        for (query, k) in [(array![1.0, 2.0], 1), (array![1.0, 2.0], 0), (array![0.0, 0.0], 1)] {
            let mut single = StreamingTopK::new(query.clone(), k, SimilarityMeasure::CosineSimilarity, None);
            single.add_lsh_index(&shard, 1).unwrap();
            single.rows_seen = usize::MAX;
            let before = single.matches().to_vec();
            assert_eq!(single.add_lsh_index(&shard, 1).unwrap_err(),
                StreamingSearchError::RowCountOverflow { rows_seen: usize::MAX, block_rows: 1 });
            assert_eq!(single.rows_seen(), usize::MAX);
            assert_eq!(single.matches(), before);

            for count in [0, 1, 3] {
                let queries = Array2::from_shape_fn((count, 2), |(_, column)| query[column]);
                let mut many = StreamingTopKMany::new(queries, k, SimilarityMeasure::CosineSimilarity, None);
                many.add_lsh_index(&shard, 1).unwrap();
                many.rows_seen = usize::MAX;
                let before = many.matches().to_vec();
                let options = vec![SearchOptions::default(); count];
                assert!(matches!(many.add_lsh_index(&shard, 1),
                    Err(StreamingSearchError::RowCountOverflow { .. })));
                assert!(matches!(many.add_lsh_index_with_options(&shard, 1, &options, None),
                    Err(StreamingSearchError::RowCountOverflow { .. })));
                assert_eq!(many.rows_seen(), usize::MAX);
                assert_eq!(many.matches(), before);
            }
        }
    }
}
