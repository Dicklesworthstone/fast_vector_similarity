//! A large retrieved bucket must not become per-query shortlist storage.
use fast_vector_similarity::{
    CandidateSelection, CosineLshIndex, SearchOptions, SimilarityIndex, SimilarityMeasure,
};
use ndarray::{array, Array2};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static LIVE: Cell<usize> = const { Cell::new(0) };
    static PEAK: Cell<usize> = const { Cell::new(0) };
    static LARGEST: Cell<usize> = const { Cell::new(0) };
}

struct ObservedAllocator;

fn allocated(bytes: usize) {
    let _ = TRACKING.try_with(|enabled| {
        if enabled.get() {
            let _ = LIVE.try_with(|live| {
                let current = live.get().saturating_add(bytes);
                live.set(current);
                let _ = PEAK.try_with(|peak| peak.set(peak.get().max(current)));
            });
            let _ = LARGEST.try_with(|largest| largest.set(largest.get().max(bytes)));
        }
    });
}

fn deallocated(bytes: usize) {
    let _ = TRACKING.try_with(|enabled| {
        if enabled.get() {
            let _ = LIVE.try_with(|live| live.set(live.get().saturating_sub(bytes)));
        }
    });
}

unsafe impl GlobalAlloc for ObservedAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = System.alloc(layout);
        if !pointer.is_null() { allocated(layout.size()); }
        pointer
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = System.alloc_zeroed(layout);
        if !pointer.is_null() { allocated(layout.size()); }
        pointer
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_pointer = System.realloc(pointer, layout, new_size);
        if !new_pointer.is_null() {
            deallocated(layout.size());
            allocated(new_size);
        }
        new_pointer
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        deallocated(layout.size());
        System.dealloc(pointer, layout);
    }
}

#[global_allocator]
static ALLOCATOR: ObservedAllocator = ObservedAllocator;

struct StopTracking;
impl Drop for StopTracking {
    fn drop(&mut self) { TRACKING.with(|enabled| enabled.set(false)); }
}

fn bounded<T>(operation: &str, run: impl FnOnce() -> T) -> T {
    LIVE.with(|value| value.set(0));
    PEAK.with(|value| value.set(0));
    LARGEST.with(|value| value.set(0));
    TRACKING.with(|enabled| enabled.set(true));
    let guard = StopTracking;
    let result = run();
    drop(guard);
    let peak = PEAK.with(Cell::get);
    let largest = LARGEST.with(Cell::get);
    // This leaves generous room for bucket cursors, a bounded score block,
    // ranking heaps, results and allocator growth. The old 100k-row HashSet
    // and sorted selection exceeded this budget by well over an order of magnitude.
    assert!(peak <= 256 * 1024 && largest <= 256 * 1024,
        "{operation} used {peak} peak live bytes and a {largest}-byte allocation for k=7");
    result
}

#[test]
fn large_duplicate_buckets_keep_raw_prepared_graph_and_rerank_scratch_bounded() {
    const ROWS: usize = 100_003;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    pool.install(|| {
        // All fixtures and persistent tables are constructed and retained
        // outside tracking. A warmed sole worker owns every ranking allocation.
        let exact = SimilarityIndex::new(Array2::ones((ROWS, 1)), SimilarityMeasure::CosineSimilarity);
        let angular = CosineLshIndex::from_index(&exact, 8, 1, 5).unwrap();
        let query = array![1.0];
        let queries = array![[1.0], [1.0]];
        let prepared = SimilarityIndex::new(queries.clone(), SimilarityMeasure::CosineSimilarity);
        let sparse = CandidateSelection::new(ROWS, [0, 1, 50_000, ROWS - 1]).unwrap();
        let options = SearchOptions { selection: Some(&sparse), exclude_index: Some(1), min_score: Some(1.0) };
        assert_eq!(angular.candidates(&query, 1).unwrap().len(), ROWS);
        angular.top_k(&query, 7, 1, None, None).unwrap();
        angular.top_k_index(&prepared, 7, 1, None, None).unwrap();
        angular.pairwise_top_k_rows(7, 1, None, ROWS - 2..ROWS).unwrap();
        angular.top_k_reranked(&query, &exact, 7, 1, Some(17), None, None).unwrap();

        let actual = bounded("raw top_k", || angular.top_k(&query, 7, 1, None, Some(0)).unwrap());
        assert_eq!(actual.iter().map(|item| item.index).collect::<Vec<_>>(), (1..8).collect::<Vec<_>>());
        let actual = bounded("raw query batch", || angular.top_k_many(
            &queries, 7, 1, None, Some(&[Some(0), Some(1)]),
        ).unwrap());
        assert_eq!(actual[0].iter().map(|item| item.index).collect::<Vec<_>>(), (1..8).collect::<Vec<_>>());
        assert_eq!(actual[1].iter().map(|item| item.index).collect::<Vec<_>>(), vec![0, 2, 3, 4, 5, 6, 7]);
        let actual = bounded("prepared query batch", || angular.top_k_index(
            &prepared, 7, 1, None, Some(&[Some(0), Some(1)]),
        ).unwrap());
        assert_eq!(actual[1].iter().map(|item| item.index).collect::<Vec<_>>(), vec![0, 2, 3, 4, 5, 6, 7]);
        let actual = bounded("graph row range", || angular.pairwise_top_k_rows(
            7, 1, Some(1.0), ROWS - 2..ROWS,
        ).unwrap());
        for neighbors in actual {
            assert_eq!(neighbors.iter().map(|item| item.index).collect::<Vec<_>>(), (0..7).collect::<Vec<_>>());
        }
        // Fused reranking must stream this same complete 100k-row union;
        // a hidden candidates() + target.top_k pipeline exceeds the budget.
        let actual = bounded("fused scalar reranking", || angular.top_k_reranked(
            &query, &exact, 7, 1, Some(17), Some(1.0), Some(0),
        ).unwrap());
        assert_eq!(actual.iter().map(|item| item.index).collect::<Vec<_>>(), (1..8).collect::<Vec<_>>());
        let actual = bounded("fused query batch reranking", || angular.top_k_reranked_many(
            &queries, &exact, 7, 1, Some(17), None, Some(&[Some(0), Some(1)]),
        ).unwrap());
        assert_eq!(actual[0].iter().map(|item| item.index).collect::<Vec<_>>(), (1..8).collect::<Vec<_>>());
        assert_eq!(actual[1].iter().map(|item| item.index).collect::<Vec<_>>(), vec![0, 2, 3, 4, 5, 6, 7]);
        let actual = bounded("fused sparse filtered reranking", || angular.top_k_reranked_many_filtered(
            &queries, &exact, 7, 1, Some(17), options, Some(&[Some(0), Some(50_000)]),
        ).unwrap());
        assert_eq!(actual[0].iter().map(|item| item.index).collect::<Vec<_>>(), vec![50_000, ROWS - 1]);
        assert_eq!(actual[1].iter().map(|item| item.index).collect::<Vec<_>>(), vec![0, ROWS - 1]);
        let actual = bounded("filtered prepared queries", || angular.top_k_index_filtered(
            &prepared, 7, 1, options, Some(&[Some(0), Some(50_000)]),
        ).unwrap());
        assert_eq!(actual[0].iter().map(|item| item.index).collect::<Vec<_>>(), vec![50_000, ROWS - 1]);
        assert_eq!(actual[1].iter().map(|item| item.index).collect::<Vec<_>>(), vec![0, ROWS - 1]);
    });
}
