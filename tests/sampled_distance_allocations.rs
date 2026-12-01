//! The sampled search path must not allocate a full candidate-sized copy.

use fast_vector_similarity::{batch_similarity, SimilarityIndex, SimilarityMeasure};
use ndarray::{Array1, Array2};
use rayon::ThreadPoolBuilder;
use std::{alloc::{GlobalAlloc, Layout, System}, cell::Cell};

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static LARGEST_ALLOCATION: Cell<usize> = const { Cell::new(0) };
}

struct ObservedAllocator;

fn record(bytes: usize) {
    let _ = TRACKING.try_with(|enabled| {
        if enabled.get() {
            let _ = LARGEST_ALLOCATION.try_with(|largest| largest.set(largest.get().max(bytes)));
        }
    });
}

unsafe impl GlobalAlloc for ObservedAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        System.alloc(layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(new_size);
        System.realloc(pointer, layout, new_size)
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        System.dealloc(pointer, layout);
    }
}

#[global_allocator]
static ALLOCATOR: ObservedAllocator = ObservedAllocator;

#[test]
fn sampled_search_working_allocations_are_bounded_by_the_reservoir_not_dimensions() {
    const DIMENSIONS: usize = 131_073;
    let query = Array1::from_iter((0..DIMENSIONS).map(|i| (i % 19) as f64));
    let candidates = Array2::from_shape_fn((3, DIMENSIONS), |(row, column)| {
        ((column * (row + 2) + row * 11) % 37) as f64
    });
    let index = SimilarityIndex::new(candidates.clone(), SimilarityMeasure::ApproximateDistanceCorrelation);
    // One warmed worker owns all scoring allocations. Construction, corpus
    // storage, and test fixtures are deliberately outside the measured region.
    let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    pool.install(|| {
        let expected = index.scores(&query, Some(713));
        for indexed in [false, true] {
            LARGEST_ALLOCATION.with(|value| value.set(0));
            TRACKING.with(|enabled| enabled.set(true));
            let actual = if indexed { index.scores(&query, Some(713)) }
                else { batch_similarity(&query, &candidates, SimilarityMeasure::ApproximateDistanceCorrelation, Some(713)) };
            TRACKING.with(|enabled| enabled.set(false));
            let largest = LARGEST_ALLOCATION.with(Cell::get);
            assert_eq!(actual, expected);
            assert!(largest < DIMENSIONS * std::mem::size_of::<f64>(),
                "a sampled comparison allocated {largest} bytes, enough to copy a full candidate row");
        }
    });
}
