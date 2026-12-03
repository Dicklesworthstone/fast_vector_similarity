//! Paged posting reads and a bounded k-way union over on-disk angular buckets.

use super::{allocation, invalid, CosineLshFileIndex, Reverse, Source, POSTING_BYTES};
use crate::SearchOptions;
use ndarray::ArrayView1;
use std::{collections::BinaryHeap, io, ops::Range};

const PAGE_BYTES: u64 = 4096;
const CACHE_PAGES: usize = 16;

struct Page { offset: u64, bytes: Vec<u8>, used: u64 }

// One cache serves all bucket cursors in a query. A large buffer per bucket
// would multiply I/O scratch by tables * probes, even with a tiny shortlist.
#[derive(Default)]
struct PostingCache { pages: Vec<Page>, clock: u64 }

impl PostingCache {
    fn page(&mut self, source: &Source, offset: u64) -> io::Result<usize> {
        self.clock = self.clock.wrapping_add(1);
        if let Some(position) = self.pages.iter().position(|page| page.offset == offset) {
            self.pages[position].used = self.clock;
            return Ok(position);
        }
        let length = source.length.checked_sub(offset)
            .ok_or_else(|| invalid("LSH posting page is outside the file"))?
            .min(PAGE_BYTES) as usize;
        if length == 0 { return Err(invalid("LSH posting page is empty")); }
        let position = if self.pages.len() < CACHE_PAGES {
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(length).map_err(allocation)?;
            bytes.resize(length, 0);
            self.pages.try_reserve(1).map_err(allocation)?;
            self.pages.push(Page { offset: u64::MAX, bytes, used: 0 });
            self.pages.len() - 1
        } else {
            self.pages.iter().enumerate().min_by_key(|(_, page)| page.used)
                .map(|(position, _)| position).expect("a full cache has pages")
        };
        let page = &mut self.pages[position];
        if length > page.bytes.len() {
            page.bytes.try_reserve_exact(length - page.bytes.len()).map_err(allocation)?;
        }
        page.bytes.resize(length, 0);
        source.read_exact_at(offset, &mut page.bytes)?;
        page.offset = offset;
        page.used = self.clock;
        Ok(position)
    }

    fn posting(&mut self, index: &CosineLshFileIndex, table: usize, position: usize) -> io::Result<(u64, usize)> {
        if position >= index.valid_rows { return Err(invalid("LSH posting position is out of bounds")); }
        // Opening validated the complete table extent against the file size.
        let mut offset = index.tables[table].postings_offset + position as u64 * POSTING_BYTES;
        let mut bytes = [0u8; POSTING_BYTES as usize];
        let mut written = 0;
        while written < bytes.len() {
            let page_offset = offset / PAGE_BYTES * PAGE_BYTES;
            let slot = self.page(&index.source, page_offset)?;
            let within = (offset - page_offset) as usize;
            let page = &self.pages[slot].bytes;
            if within >= page.len() { return Err(invalid("truncated LSH posting page")); }
            let count = (bytes.len() - written).min(page.len() - within);
            bytes[written..written + count].copy_from_slice(&page[within..within + count]);
            written += count;
            offset += count as u64;
        }
        let signature = u64::from_le_bytes(bytes[..8].try_into().expect("signature bytes"));
        let row = usize::try_from(u64::from_le_bytes(bytes[8..].try_into().expect("row bytes")))
            .map_err(|_| invalid("LSH posting row overflows"))?;
        if row >= index.rows || (index.bits < 64 && signature >> index.bits != 0) {
            return Err(invalid("invalid LSH posting record"));
        }
        Ok((signature, row))
    }

    fn boundary(&mut self, index: &CosineLshFileIndex, table: usize, key: u64, upper: bool) -> io::Result<usize> {
        let (mut low, mut high) = (0, index.valid_rows);
        while low < high {
            let middle = low + (high - low) / 2;
            let (signature, _) = self.posting(index, table, middle)?;
            if signature < key || (upper && signature == key) { low = middle + 1; }
            else { high = middle; }
        }
        Ok(low)
    }

    fn bucket_row(&mut self, index: &CosineLshFileIndex, table: usize, key: u64, position: usize) -> io::Result<usize> {
        let (signature, row) = self.posting(index, table, position)?;
        if signature != key { return Err(invalid("LSH bucket changed after opening")); }
        Ok(row)
    }
}

struct BucketCursor<'a> {
    table: usize,
    key: u64,
    range: Range<usize>,
    position: usize,
    selected: Option<&'a [usize]>,
    scan_selection: bool,
}

impl<'a> BucketCursor<'a> {
    fn new(
        index: &CosineLshFileIndex, cache: &mut PostingCache, table: usize,
        key: u64, options: SearchOptions<'a>,
    ) -> io::Result<Option<Self>> {
        let start = cache.boundary(index, table, key, false)?;
        let end = cache.boundary(index, table, key, true)?;
        if start == end { return Ok(None); }
        if start > end { return Err(invalid("LSH bucket bounds changed after opening")); }
        let selected = if let Some(selection) = options.selection {
            let first = cache.bucket_row(index, table, key, start)?;
            let last = cache.bucket_row(index, table, key, end - 1)?;
            if first > last { return Err(invalid("LSH bucket row order changed after opening")); }
            let selected = selection.indices();
            let left = selected.partition_point(|&row| row < first);
            let right = selected.partition_point(|&row| row <= last);
            if left == right { return Ok(None); }
            Some(&selected[left..right])
        } else { None };
        let scan_selection = selected.is_some_and(|selected| selected.len() < end - start);
        Ok(Some(Self { table, key, range: start..end,
            position: if scan_selection { 0 } else { start }, selected, scan_selection }))
    }

    fn next(
        &mut self, index: &CosineLshFileIndex, cache: &mut PostingCache,
        exclusion: Option<usize>, query_exclusion: Option<usize>,
    ) -> io::Result<Option<usize>> {
        loop {
            let row = if self.scan_selection {
                let Some(&row) = self.selected.expect("selected scan has a selection").get(self.position)
                    else { return Ok(None); };
                self.position += 1;
                row
            } else {
                if self.position == self.range.end { return Ok(None); }
                let row = cache.bucket_row(index, self.table, self.key, self.position)?;
                self.position += 1;
                row
            };
            if Some(row) == exclusion || Some(row) == query_exclusion { continue; }
            let eligible = if self.scan_selection {
                let (mut low, mut high) = (self.range.start, self.range.end);
                while low < high {
                    let middle = low + (high - low) / 2;
                    let current = cache.bucket_row(index, self.table, self.key, middle)?;
                    if current < row { low = middle + 1; } else { high = middle; }
                }
                low < self.range.end && cache.bucket_row(index, self.table, self.key, low)? == row
            } else {
                self.selected.map_or(true, |selected| selected.binary_search(&row).is_ok())
            };
            if eligible { return Ok(Some(row)); }
        }
    }
}

pub(super) struct BucketUnion<'a> {
    index: &'a CosineLshFileIndex,
    cache: PostingCache,
    buckets: Vec<BucketCursor<'a>>,
    frontier: BinaryHeap<Reverse<(usize, usize)>>,
    exclusion: Option<usize>,
    query_exclusion: Option<usize>,
    last: Option<usize>,
}

impl<'a> BucketUnion<'a> {
    pub(super) fn new(
        index: &'a CosineLshFileIndex, query: ArrayView1<'_, f64>, probes: usize,
        options: SearchOptions<'a>, query_exclusion: Option<usize>,
    ) -> io::Result<Self> {
        let mut union = Self { index, cache: PostingCache::default(), buckets: Vec::new(),
            frontier: BinaryHeap::new(), exclusion: options.exclude_index, query_exclusion, last: None };
        for (table_number, table) in index.tables.iter().enumerate() {
            let mut failure = None;
            table.angular.probe_keys(query, probes, |key| {
                if failure.is_some() { return; }
                if let Err(error) = union.add_bucket(table_number, key, options) { failure = Some(error); }
            });
            if let Some(error) = failure { return Err(error); }
        }
        Ok(union)
    }

    fn add_bucket(&mut self, table: usize, key: u64, options: SearchOptions<'a>) -> io::Result<()> {
        let Some(mut bucket) = BucketCursor::new(self.index, &mut self.cache, table, key, options)?
            else { return Ok(()); };
        if let Some(first) = bucket.next(self.index, &mut self.cache, self.exclusion, self.query_exclusion)? {
            self.buckets.try_reserve(1).map_err(allocation)?;
            self.frontier.try_reserve(1).map_err(allocation)?;
            let position = self.buckets.len();
            self.buckets.push(bucket);
            self.frontier.push(Reverse((first, position)));
        }
        Ok(())
    }

    pub(super) fn next_row(&mut self) -> io::Result<Option<usize>> {
        while let Some(Reverse((row, bucket))) = self.frontier.pop() {
            if let Some(next) = self.buckets[bucket].next(
                self.index, &mut self.cache, self.exclusion, self.query_exclusion,
            )? {
                self.frontier.push(Reverse((next, bucket)));
            }
            if self.last == Some(row) { continue; }
            if self.last.is_some_and(|last| last > row) {
                return Err(invalid("LSH bucket order changed after opening"));
            }
            self.last = Some(row);
            return Ok(Some(row));
        }
        Ok(None)
    }
}
