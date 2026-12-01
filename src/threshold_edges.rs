//! Shared bounded extraction of threshold matches from validated score tiles.

use super::{PairwiseFileTiles, ScoreFileTiles};
use ndarray::Array2;
use std::io;
use std::iter::FusedIterator;

/// One finite similarity between two original row IDs.
///
/// [`crate::PairwiseFileEdges`] emits unordered pairs from one corpus with
/// `row < column`. [`crate::ScoreFileEdges`] uses `row` for the query corpus
/// and `column` for the candidate corpus; these independent IDs may be equal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimilarityEdge {
    pub row: usize,
    pub column: usize,
    pub score: f64,
}

/// The source owns its snapshot handles and complete-input validation. The
/// adapter owns only the output cursor and final-chunk publication lifecycle.
pub(super) trait EdgeTileSource:
    Iterator<Item = io::Result<(usize, usize, Array2<f64>)>>
{
    fn finish(&mut self) -> io::Result<()>;
    fn close(&mut self);
}

impl EdgeTileSource for PairwiseFileTiles {
    fn finish(&mut self) -> io::Result<()> { PairwiseFileTiles::finish(self) }
    fn close(&mut self) { PairwiseFileTiles::close(self); }
}

impl EdgeTileSource for ScoreFileTiles {
    fn finish(&mut self) -> io::Result<()> { ScoreFileTiles::finish(self) }
    fn close(&mut self) { ScoreFileTiles::close(self); }
}

pub(super) fn validate_parameters(min_score: f64, chunk_size: usize) -> io::Result<()> {
    if !min_score.is_finite() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "min_score must be finite"));
    }
    if chunk_size == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "chunk_size must be positive"));
    }
    Ok(())
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum State { Open, Validated, Closed, Failed }

struct TileCursor {
    row: usize,
    column: usize,
    values: Array2<f64>,
    offset: usize,
}

// Canonical-pair filtering is selected at compile time. Rectangular scans
// retain every directed cell, including equal IDs, without a per-cell mode
// dispatch. The source need not remain open while a final tile is consumed.
pub(super) struct ThresholdEdges<S: EdgeTileSource, const UPPER_TRIANGLE: bool> {
    scan: S,
    current: Option<TileCursor>,
    pending: Option<SimilarityEdge>,
    min_score: f64,
    chunk_size: usize,
    known_empty: bool,
    state: State,
}

impl<S: EdgeTileSource, const UPPER_TRIANGLE: bool> ThresholdEdges<S, UPPER_TRIANGLE> {
    // Wrappers validate parameters before opening source files. A shape known
    // to have no finite qualifying cells still requires complete validation.
    pub(super) fn new(scan: S, min_score: f64, chunk_size: usize, known_empty: bool) -> Self {
        debug_assert!(min_score.is_finite() && chunk_size != 0);
        Self {
            scan, current: None, pending: None, min_score, chunk_size, known_empty,
            state: State::Open,
        }
    }

    pub(super) fn source(&self) -> &S { &self.scan }
    pub(super) fn chunk_size(&self) -> usize { self.chunk_size }
    pub(super) fn min_score(&self) -> f64 { self.min_score }
    pub(super) fn is_closed(&self) -> bool { self.state != State::Open }
    pub(super) fn is_validated(&self) -> bool { self.state == State::Validated }

    pub(super) fn finish(&mut self) -> io::Result<()> {
        match self.state {
            State::Validated => return Ok(()),
            State::Closed | State::Failed => return Err(io::Error::new(
                io::ErrorKind::InvalidInput, "edge iterator is closed without complete validation",
            )),
            State::Open => {}
        }
        self.current = None;
        self.pending = None;
        match self.scan.finish() {
            Ok(()) => { self.state = State::Validated; Ok(()) }
            Err(error) => { self.fail(); Err(error) }
        }
    }

    pub(super) fn close(&mut self) {
        self.current = None;
        self.pending = None;
        self.scan.close();
        if self.state == State::Open { self.state = State::Closed; }
    }

    fn fail(&mut self) {
        self.close();
        self.state = State::Failed;
    }

    fn next_edge(&mut self) -> io::Result<Option<SimilarityEdge>> {
        if let Some(edge) = self.pending.take() { return Ok(Some(edge)); }
        loop {
            if let Some(tile) = &mut self.current {
                while tile.offset < tile.values.len() {
                    let i = tile.offset / tile.values.ncols();
                    let j = tile.offset % tile.values.ncols();
                    tile.offset += 1;
                    let row = tile.row + i;
                    let column = tile.column + j;
                    if UPPER_TRIANGLE && row >= column { continue; }
                    let score = tile.values[(i, j)];
                    if score.is_finite() && score >= self.min_score {
                        return Ok(Some(SimilarityEdge { row, column, score }));
                    }
                }
                self.current = None;
            }
            match self.scan.next() {
                Some(Ok((row, column, values))) => {
                    self.current = Some(TileCursor { row, column, values, offset: 0 });
                }
                Some(Err(error)) => return Err(error),
                None => { self.scan.finish()?; return Ok(None); }
            }
        }
    }

    fn next_chunk(&mut self) -> io::Result<Option<Vec<SimilarityEdge>>> {
        if self.known_empty {
            // In particular, huge payload-free zero-width snapshots must not
            // cause a quadratic walk over logical rows or empty score tiles.
            self.finish()?;
            return Ok(None);
        }
        let mut edges = Vec::new();
        while edges.len() < self.chunk_size {
            match self.next_edge()? {
                Some(edge) => {
                    edges.try_reserve(1).map_err(super::allocation)?;
                    edges.push(edge);
                }
                None => {
                    self.state = State::Validated;
                    return Ok((!edges.is_empty()).then_some(edges));
                }
            }
        }
        // A following match proves this filled chunk is not final. Without
        // one, withhold it until every trailing nonmatching tile and complete
        // input pass validates. One lookahead edge bounds the extra storage.
        match self.next_edge()? {
            Some(edge) => self.pending = Some(edge),
            None => self.state = State::Validated,
        }
        Ok(Some(edges))
    }
}

impl<S: EdgeTileSource, const UPPER_TRIANGLE: bool> Iterator for ThresholdEdges<S, UPPER_TRIANGLE> {
    type Item = io::Result<Vec<SimilarityEdge>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.is_closed() { return None; }
        match self.next_chunk() {
            Ok(chunk) => chunk.map(Ok),
            Err(error) => { self.fail(); Some(Err(error)) }
        }
    }
}

impl<S: EdgeTileSource, const UPPER_TRIANGLE: bool> FusedIterator for ThresholdEdges<S, UPPER_TRIANGLE> {}
