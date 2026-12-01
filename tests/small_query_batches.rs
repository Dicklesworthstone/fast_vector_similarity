use fast_vector_similarity::{
    exact_hoeffdings_d_func, CandidateSelection, SearchOptions, SimilarityIndex,
    SimilarityMatch, SimilarityMeasure, StreamingTopKMany,
};
use ndarray::{Array2, ShapeBuilder};
use rayon::ThreadPoolBuilder;

fn ranked(
    scores: impl IntoIterator<Item = f64>,
    k: usize,
    eligible: impl Fn(usize) -> bool,
    minimum: Option<f64>,
) -> Vec<SimilarityMatch> {
    let mut matches: Vec<_> = scores.into_iter().enumerate()
        .filter(|&(row, score)| {
            eligible(row) && score.is_finite() && minimum.map_or(true, |floor| score >= floor)
        })
        .map(|(index, score)| SimilarityMatch { index, score })
        .collect();
    matches.sort_by(|a, b| {
        b.score.partial_cmp(&a.score).unwrap().then_with(|| a.index.cmp(&b.index))
    });
    matches.truncate(k);
    matches
}

#[test]
fn raw_hoeffding_batches_reuse_ranked_blocks_without_changing_filtered_prefixes() {
    // Ties, undefined observations, and small widths exercise the semantics
    // that a shared candidate preparation must preserve for every query.
    for dimensions in [0, 4, 37] {
        let mut corpus = Array2::from_shape_fn((19, dimensions), |(row, column)| {
            ((column * column + (row % 7 + 3) * column + row % 5) % 11) as f64
        });
        corpus.row_mut(7).fill(-0.0);
        if dimensions != 0 {
            corpus[(8, dimensions - 1)] = f64::NAN;
            corpus[(10, 0)] = f64::INFINITY;
            let extremes = [-f64::MAX, f64::MAX, -0.0, 0.0, f64::from_bits(1)];
            for (column, value) in corpus.row_mut(12).iter_mut().enumerate() {
                *value = extremes[column % extremes.len()];
            }
        }
        let queries = Array2::from_shape_fn((3, dimensions), |(row, column)| {
            corpus[([1, 7, 8][row], column)]
        });
        let exclusions = [Some(1), Some(7), Some(18)];
        let scores: Vec<Vec<_>> = queries.outer_iter().map(|query| {
            corpus.outer_iter().map(|candidate| {
                exact_hoeffdings_d_func(&query.to_owned(), &candidate.to_owned())
            }).collect()
        }).collect();
        for workers in [1, 4] {
            ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(|| {
                let mut raw = StreamingTopKMany::new(
                    queries.clone(), 5, SimilarityMeasure::HoeffdingD, Some(891),
                );
                let mut prepared = StreamingTopKMany::new(
                    queries.clone(), 5, SimilarityMeasure::HoeffdingD, Some(891),
                );
                for (start, end) in [(0, 6), (6, 6), (6, 13), (13, 19)] {
                    let block = Array2::from_shape_fn((end - start, dimensions).f(), |(r, c)| {
                        corpus[(start + r, c)]
                    });
                    let selection = CandidateSelection::new(
                        end - start,
                        (start..end).filter(|row| row % 3 != 2).map(|row| row - start),
                    ).unwrap();
                    let options = SearchOptions {
                        selection: Some(&selection),
                        exclude_index: (start..end).contains(&4).then(|| 4 - start),
                        min_score: Some(-0.5),
                    };
                    raw.add_block_filtered(&block, options, Some(&exclusions)).unwrap();
                    let index = SimilarityIndex::new(block, SimilarityMeasure::HoeffdingD);
                    prepared.add_index_filtered(&index, options, Some(&exclusions)).unwrap();
                    let expected: Vec<_> = scores.iter().zip(exclusions).map(|(scores, excluded)| {
                        ranked(scores[..end].iter().copied(), 5, |row| {
                            row % 3 != 2 && row != 4 && excluded != Some(row)
                        }, Some(-0.5))
                    }).collect();
                    assert_eq!(raw.rows_seen(), end);
                    assert_eq!(raw.matches(), expected, "dimensions={dimensions}, workers={workers}");
                    assert_eq!(prepared.matches(), expected);
                }
            });
        }
    }
}
