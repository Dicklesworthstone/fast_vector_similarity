//! Peak-allocation regression for disk-backed construction, growth, opening and ranking.
use fast_vector_similarity::{CosineLshFileIndex, CosineLshFileRerankedTopK, CosineLshFileTopK, SimilarityIndex, SimilarityMeasure};
use ndarray::{array, Array2};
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
struct Header { size: usize, epoch: usize }

fn extended(layout: Layout) -> Option<(Layout, usize)> {
    Layout::new::<Header>().extend(layout).ok().map(|(full, offset)| (full.pad_to_align(), offset))
}

fn allocated(size: usize) -> usize {
    if !ENABLED.load(Ordering::SeqCst) { return 0; }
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
        let Some((full, offset)) = extended(layout) else { return ptr::null_mut(); };
        let base = unsafe { System.alloc(full) };
        if base.is_null() { return base; }
        unsafe { base.cast::<Header>().write(Header { size: layout.size(), epoch: allocated(layout.size()) }); }
        unsafe { base.add(offset) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let Some((full, offset)) = extended(layout) else { return ptr::null_mut(); };
        let base = unsafe { System.alloc_zeroed(full) };
        if base.is_null() { return base; }
        unsafe { base.cast::<Header>().write(Header { size: layout.size(), epoch: allocated(layout.size()) }); }
        unsafe { base.add(offset) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        let (full, offset) = extended(layout).expect("deallocation uses an allocated layout");
        let base = unsafe { pointer.sub(offset) };
        let header = unsafe { base.cast::<Header>().read() };
        released(header);
        unsafe { System.dealloc(base, full); }
    }

    unsafe fn realloc(&self, pointer: *mut u8, old: Layout, size: usize) -> *mut u8 {
        let Some((old_full, offset)) = extended(old) else { return ptr::null_mut(); };
        let Ok(next) = Layout::from_size_align(size, old.align()) else { return ptr::null_mut(); };
        let Some((next_full, next_offset)) = extended(next) else { return ptr::null_mut(); };
        let base = unsafe { pointer.sub(offset) };
        let header = unsafe { base.cast::<Header>().read() };
        let next_base = unsafe { System.realloc(base, old_full, next_full.size()) };
        if next_base.is_null() { return next_base; }
        released(header);
        unsafe { next_base.cast::<Header>().write(Header { size, epoch: allocated(size) }); }
        debug_assert_eq!(offset, next_offset);
        unsafe { next_base.add(next_offset) }
    }
}

fn measure<T>(action: impl FnOnce() -> T) -> (T, usize, usize) {
    struct Stop;
    impl Drop for Stop { fn drop(&mut self) { ENABLED.store(false, Ordering::SeqCst); } }
    EPOCH.fetch_add(1, Ordering::SeqCst);
    LIVE.store(0, Ordering::SeqCst);
    PEAK.store(0, Ordering::SeqCst);
    LARGEST.store(0, Ordering::SeqCst);
    ENABLED.store(true, Ordering::SeqCst);
    let stop = Stop;
    let result = action();
    drop(stop);
    (result, PEAK.load(Ordering::SeqCst), LARGEST.load(Ordering::SeqCst))
}

#[test]
fn building_opening_and_ranking_stay_bounded_for_large_saved_buckets() {
    const ROWS: usize = 100_003;
    const BUDGET: usize = 512 * 1024;
    let path = std::env::temp_dir().join(format!("fvs-disk-lsh-budget-{}.bin", std::process::id()));
    struct Remove(std::path::PathBuf);
    impl Drop for Remove { fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); } }
    let _remove = Remove(path.clone());
    let corpus = SimilarityIndex::new(Array2::ones((ROWS, 1)), SimilarityMeasure::CosineSimilarity);
    let source = path.with_extension("fvs");
    let _remove_source = Remove(source.clone());
    corpus.save(&source).unwrap();
    drop(corpus);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    pool.install(|| { rayon::join(|| 1, || 2); });
    // Corpus construction, Rayon initialization and query inputs precede
    // tracking. Allocation-generation tags exclude their later frees too.
    let query = array![1.0];
    let queries = array![[1.0], [-1.0], [0.0]];
    let ((), build_peak, build_largest) = pool.install(|| measure(|| {
        CosineLshFileIndex::build_from_file(&source, &path, 8, 1, 77, 128).unwrap()
    }));
    assert!(build_peak < BUDGET, "build retained {build_peak} bytes; budget {BUDGET}");
    assert!(build_largest < BUDGET, "build requested {build_largest} bytes at once");
    let (disk, open_peak, open_largest) = pool.install(|| measure(|| CosineLshFileIndex::open(&path).unwrap()));
    assert!(open_peak < BUDGET, "open retained {open_peak} bytes; budget {BUDGET}");
    assert!(open_largest < BUDGET, "open requested {open_largest} bytes at once");
    let (matches, query_peak, query_largest) = pool.install(|| measure(|| {
        disk.top_k(&query, 11, 1, None, None).unwrap()
    }));
    assert!(query_peak < BUDGET, "query retained {query_peak} bytes; budget {BUDGET}");
    assert!(query_largest < BUDGET, "query requested {query_largest} bytes at once");
    assert_eq!(matches.iter().map(|hit| hit.index).collect::<Vec<_>>(), (0..11).collect::<Vec<_>>());
    assert!(matches.iter().all(|hit| hit.score.to_bits() == 1.0f64.to_bits()));
    let (batch, batch_peak, _) = pool.install(|| measure(|| {
        disk.top_k_many(&queries, 11, 2, None, None).unwrap()
    }));
    assert!(batch_peak < BUDGET, "batch retained {batch_peak} bytes; budget {BUDGET}");
    assert_eq!(batch[0], matches);
    assert_eq!(batch[1].iter().map(|hit| hit.index).collect::<Vec<_>>(), (0..11).collect::<Vec<_>>());
    assert!(batch[1].iter().all(|hit| hit.score.to_bits() == (-1.0f64).to_bits()));
    assert!(batch[2].is_empty());

    // Query and candidate snapshots both exceed this allocation budget. Seek
    // to an original query range by bounded decoding and retain only current
    // output batches, while the target corpus and postings remain on disk.
    let (seen, saved_query_peak, saved_query_largest) = pool.install(|| measure(|| {
        let mut search = CosineLshFileTopK::open_range(
            &source, &path, 11, 1, 2, None, ROWS - 5..ROWS,
        ).unwrap();
        let mut seen = 0;
        while let Some(batch) = search.next() {
            let (offset, rows) = batch.unwrap();
            assert_eq!(offset, ROWS - 5 + seen);
            for row in &rows { assert_eq!(row, &matches); }
            seen += rows.len();
        }
        assert!(search.is_validated());
        seen
    }));
    assert_eq!(seen, 5);
    assert!(saved_query_peak < BUDGET, "saved query retrieval retained {saved_query_peak} bytes; budget {BUDGET}");
    assert!(saved_query_largest < BUDGET, "saved query retrieval requested {saved_query_largest} bytes at once");

    // Both query representations and both candidate indexes exceed this
    // budget. Even exhaustive buckets must stream through bounded rerank state.
    let (seen, rerank_peak, rerank_largest) = pool.install(|| measure(|| {
        let mut search = CosineLshFileRerankedTopK::open_range(
            &source, &source, &path, &source, 11, 1, 2, 128, Some(19), None,
            ROWS - 5..ROWS,
        ).unwrap();
        let mut seen = 0;
        while let Some(batch) = search.next() {
            let (offset, rows) = batch.unwrap();
            assert_eq!(offset, ROWS - 5 + seen);
            for row in &rows { assert_eq!(row, &matches); }
            seen += rows.len();
        }
        assert!(search.is_validated());
        seen
    }));
    assert_eq!(seen, 5);
    assert!(rerank_peak < BUDGET, "streamed reranking retained {rerank_peak} bytes");
    assert!(rerank_largest < BUDGET, "streamed reranking allocated {rerank_largest} bytes at once");

    let (graph, graph_peak, _) = pool.install(|| measure(|| {
        disk.pairwise_top_k_rows(11, 1, None, ROWS - 1..ROWS).unwrap()
    }));
    assert!(graph_peak < BUDGET, "graph row retained {graph_peak} bytes; budget {BUDGET}");
    assert_eq!(graph.len(), 1);
    assert_eq!(graph[0], matches);

    let mut stream = fast_vector_similarity::StreamingTopK::new(
        query, 11, SimilarityMeasure::CosineSimilarity, None,
    );
    let ((), single_peak, _) = pool.install(|| measure(|| stream.add_lsh_file(&path, 1).unwrap()));
    assert!(single_peak < BUDGET, "single shard append retained {single_peak} bytes");
    assert_eq!(stream.matches(), matches);
    assert_eq!(stream.rows_seen(), ROWS);

    let mut streams = fast_vector_similarity::StreamingTopKMany::new(
        queries, 11, SimilarityMeasure::CosineSimilarity, None,
    );
    let ((), many_peak, _) = pool.install(|| measure(|| streams.add_lsh_file(&path, 2).unwrap()));
    assert!(many_peak < BUDGET, "batch shard append retained {many_peak} bytes");
    assert_eq!(streams.matches(), batch);
    assert_eq!(streams.rows_seen(), ROWS);

    // Both the original and incoming corpus exceed the allocation budget.
    // Appending must retain only bounded row/run blocks, not either corpus or
    // the old/new posting arrays. Reuse the open handle so this measures the
    // append itself independently of initial validation and Rayon startup.
    let appended = path.with_extension("appended.fvslsh");
    let _remove_appended = Remove(appended.clone());
    let ((), append_peak, append_largest) = pool.install(|| measure(|| {
        disk.append_from_file(&source, &appended, 128).unwrap()
    }));
    assert!(append_peak < BUDGET, "append retained {append_peak} bytes; budget {BUDGET}");
    assert!(append_largest < BUDGET, "append requested {append_largest} bytes at once");
    let grown = CosineLshFileIndex::open(&appended).unwrap();
    assert_eq!(grown.len(), ROWS * 2);
    let selected = fast_vector_similarity::CandidateSelection::new(ROWS * 2, [ROWS, ROWS + 1, ROWS * 2 - 1]).unwrap();
    let options = fast_vector_similarity::SearchOptions {
        selection: Some(&selected), ..fast_vector_similarity::SearchOptions::default()
    };
    assert_eq!(grown.top_k_filtered(&array![1.0], 11, 2, options).unwrap()
        .iter().map(|hit| hit.index).collect::<Vec<_>>(), [ROWS, ROWS + 1, ROWS * 2 - 1]);

    // Sparse edits must not materialize the original corpus or its posting
    // arrays. Replacement order differs from target order, and deletion's
    // duplicate list is corpus-sized while its distinct edited set is tiny.
    let replacement = path.with_extension("replacement.fvs");
    let _remove_replacement = Remove(replacement.clone());
    SimilarityIndex::new(array![[-1.0], [0.0]], SimilarityMeasure::CosineSimilarity)
        .save(&replacement).unwrap();
    let edited_path = path.with_extension("edited.fvslsh");
    let _remove_edited = Remove(edited_path.clone());
    let ((), replace_peak, replace_largest) = pool.install(|| measure(|| {
        disk.replace_from_file(&[ROWS - 1, 0], &replacement, &edited_path, 1).unwrap()
    }));
    assert!(replace_peak < BUDGET, "replacement retained {replace_peak} bytes; budget {BUDGET}");
    assert!(replace_largest < BUDGET, "replacement requested {replace_largest} bytes at once");
    let edited = CosineLshFileIndex::open(&edited_path).unwrap();
    assert_eq!(edited.len(), ROWS);
    assert_eq!(edited.top_k(&array![-1.0], 1, 2, None, None).unwrap()[0].index, ROWS - 1);
    let mut removed_ids = vec![1; ROWS];
    removed_ids.push(ROWS - 1);
    let ((), removal_peak, removal_largest) = pool.install(|| measure(|| {
        edited.remove_rows(&removed_ids, &edited_path).unwrap()
    }));
    assert!(removal_peak < BUDGET, "removal retained {removal_peak} bytes; budget {BUDGET}");
    assert!(removal_largest < BUDGET, "removal requested {removal_largest} bytes at once");
    let removed = CosineLshFileIndex::open(&edited_path).unwrap();
    assert_eq!(removed.len(), ROWS);
    assert_eq!(removed.top_k(&array![1.0], 11, 2, None, None).unwrap()
        .iter().map(|hit| hit.index).collect::<Vec<_>>(), (2..13).collect::<Vec<_>>());
}
