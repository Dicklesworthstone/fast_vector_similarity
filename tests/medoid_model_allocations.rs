//! Large-corpus extraction and prediction retain only representatives and one query batch.
use fast_vector_similarity::{MedoidModel, SimilarityIndex, SimilarityMeasure};
use ndarray::Array2;
use std::alloc::{GlobalAlloc, Layout, System};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct TrackingAllocator;
#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator;
static ENABLED: AtomicBool = AtomicBool::new(false);
static EPOCH: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static LARGEST: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Copy)]
struct Header {
    size: usize,
    epoch: usize,
}

fn extended(layout: Layout) -> Option<(Layout, usize)> {
    Layout::new::<Header>()
        .extend(layout)
        .ok()
        .map(|(full, offset)| (full.pad_to_align(), offset))
}

fn allocated(size: usize) -> usize {
    if !ENABLED.load(Ordering::SeqCst) {
        return 0;
    }
    let epoch = EPOCH.load(Ordering::SeqCst);
    let live = LIVE.fetch_add(size, Ordering::SeqCst) + size;
    PEAK.fetch_max(live, Ordering::SeqCst);
    LARGEST.fetch_max(size, Ordering::SeqCst);
    epoch
}

fn released(header: Header) {
    if header.epoch != 0 && header.epoch == EPOCH.load(Ordering::SeqCst) {
        LIVE.fetch_sub(header.size, Ordering::SeqCst);
    }
}

unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let Some((full, offset)) = extended(layout) else {
            return ptr::null_mut();
        };
        let base = unsafe { System.alloc(full) };
        if base.is_null() {
            return base;
        }
        unsafe {
            base.cast::<Header>().write(Header {
                size: layout.size(),
                epoch: allocated(layout.size()),
            });
        }
        unsafe { base.add(offset) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let Some((full, offset)) = extended(layout) else {
            return ptr::null_mut();
        };
        let base = unsafe { System.alloc_zeroed(full) };
        if base.is_null() {
            return base;
        }
        unsafe {
            base.cast::<Header>().write(Header {
                size: layout.size(),
                epoch: allocated(layout.size()),
            });
        }
        unsafe { base.add(offset) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        let (full, offset) = extended(layout).expect("deallocation uses an allocated layout");
        let base = unsafe { pointer.sub(offset) };
        let header = unsafe { base.cast::<Header>().read() };
        released(header);
        unsafe {
            System.dealloc(base, full);
        }
    }

    unsafe fn realloc(&self, pointer: *mut u8, old: Layout, size: usize) -> *mut u8 {
        let Some((old_full, offset)) = extended(old) else {
            return ptr::null_mut();
        };
        let Ok(next) = Layout::from_size_align(size, old.align()) else {
            return ptr::null_mut();
        };
        let Some((next_full, next_offset)) = extended(next) else {
            return ptr::null_mut();
        };
        let base = unsafe { pointer.sub(offset) };
        let header = unsafe { base.cast::<Header>().read() };
        let next_base = unsafe { System.realloc(base, old_full, next_full.size()) };
        if next_base.is_null() {
            return next_base;
        }
        released(header);
        unsafe {
            next_base.cast::<Header>().write(Header {
                size,
                epoch: allocated(size),
            });
        }
        debug_assert_eq!(offset, next_offset);
        unsafe { next_base.add(next_offset) }
    }
}

fn measure<T>(action: impl FnOnce() -> T) -> (T, usize, usize) {
    struct Stop;
    impl Drop for Stop {
        fn drop(&mut self) {
            ENABLED.store(false, Ordering::SeqCst);
        }
    }
    EPOCH.fetch_add(1, Ordering::SeqCst);
    LIVE.store(0, Ordering::SeqCst);
    PEAK.store(0, Ordering::SeqCst);
    LARGEST.store(0, Ordering::SeqCst);
    ENABLED.store(true, Ordering::SeqCst);
    let stop = Stop;
    let result = action();
    drop(stop);
    (
        result,
        PEAK.load(Ordering::SeqCst),
        LARGEST.load(Ordering::SeqCst),
    )
}

#[test]
fn extracting_and_predicting_a_large_saved_corpus_use_bounded_heap() {
    const ROWS: usize = 100_003;
    const BUDGET: usize = 256 * 1024;
    let path = std::env::temp_dir().join(format!("fvs-medoid-budget-{}.fvs", std::process::id()));
    struct Remove(std::path::PathBuf);
    impl Drop for Remove {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _remove = Remove(path.clone());
    let index = SimilarityIndex::new(Array2::ones((ROWS, 1)), SimilarityMeasure::CosineSimilarity);
    index.save(&path).unwrap();
    drop(index);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        rayon::join(|| 1, || 2);
    });

    let (model, extract_peak, extract_largest) = pool.install(|| {
        measure(|| MedoidModel::from_file(&path, &[ROWS - 1, 0], Some(37), 128).unwrap())
    });
    assert!(
        extract_peak < BUDGET,
        "extraction retained {extract_peak} bytes; budget {BUDGET}"
    );
    assert!(
        extract_largest < BUDGET,
        "extraction requested {extract_largest} bytes at once"
    );
    assert_eq!(model.training_rows(), ROWS);
    assert_eq!(model.medoids(), [ROWS - 1, 0]);

    let (predicted, predict_peak, predict_largest) = pool.install(|| {
        measure(|| {
            let mut stream = model.predict_file(&path, None, 128).unwrap();
            let mut count = 0;
            while let Some(batch) = stream.next() {
                let (offset, prediction) = batch.unwrap();
                assert_eq!(offset, count);
                assert!(prediction.labels.len() <= 128);
                // These are unrelated new IDs. Lowest original medoid ID wins ties.
                assert!(prediction.labels.iter().all(|&slot| slot == 1));
                assert!(prediction.distances.iter().all(|&distance| distance == 0.0));
                count += prediction.labels.len();
            }
            assert!(stream.is_validated());
            count
        })
    });
    assert_eq!(predicted, ROWS);
    assert!(
        predict_peak < BUDGET,
        "prediction retained {predict_peak} bytes; budget {BUDGET}"
    );
    assert!(
        predict_largest < BUDGET,
        "prediction requested {predict_largest} bytes at once"
    );

    let ((), finish_peak, finish_largest) = pool.install(|| {
        measure(|| {
            let mut stream = model.predict_file(&path, None, 128).unwrap();
            stream.next().unwrap().unwrap();
            stream.finish().unwrap();
            assert!(stream.is_validated());
        })
    });
    assert!(
        finish_peak < BUDGET,
        "finish retained {finish_peak} bytes; budget {BUDGET}"
    );
    assert!(
        finish_largest < BUDGET,
        "finish requested {finish_largest} bytes at once"
    );
}
