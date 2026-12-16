//! Buffer objects of the write-combined and coherent heaps that the CPU
//! writes and the GPU only reads ("uploaded").
//!
//! **The class**, decided at `gbuf_create_resource` 0x14006DC20
//! (`crate::wcheap`): the creation allocated the object's memory, all of it
//! lies in the write-combined heap or in a reservation labelled GPU
//! coherent (`crate::regions`), it has no GPU-write bind (0x80, 0x104,
//! 0x108; a member of a ring made inside `crate::wcheap::object_rings_making`'s
//! functions is judged without its copy-destination bit) and no "the CPU
//! reads this" mark (bit 2 of the GPU's kind).
//! Whether the API makes a resource for it does not enter. A creation on
//! borrowed memory (its memory field set by the caller) starting in one of
//! the two heaps is a candidate by the same rule and two more: the API made
//! no resource for it inside the creation, and no registered buffer or
//! object holds a byte of it (an alias over a live owner); registered at
//! the return, its release is seen at `gbuf_release` 0x144FAFDB0, which
//! names it (`gbuf_release_parts` is passed only memory a buffer owned).
//!
//! **What is done with it.** The object is registered once
//! (`crate::shadow`): by the API's creation inside the title's call when
//! there is one, else at the call's return with count x stride. Its host
//! copy is made at its first use (a bind, view or copy that finds it by
//! address), in the card's memory, shaped as the copy of memory the GPU
//! owns, and title memory's bytes go up to it ahead of the next
//! submission; the whole object goes up again at each close of a write
//! lock on it (`tex_unlock` at entry, mode other than read), seen opened or
//! not. Nothing asks the write watch, refreshes, snapshots, compares or
//! writes back for it. Its range is not the GPU's: title memory stays the
//! truth, for the title and for the layer's own readers of it. A list
//! that reads it while a write lock on it is open is noted
//! (`crate::host::HostList::note_open_use`), and the object's bytes as
//! they are then go up ahead of that list's submission. A table's entry of
//! its copy is asked at the list's first take of it and again after any
//! write lock on an object opens ([`opened`]): a read under an open lock
//! follows an ask made while that lock was open. Its release
//! (`gbuf_release_parts` at entry) takes its entry out however it was
//! registered; lists and waiting uploads keep its copy.
//!
//! **Leaving the class** ([`Leave`]): a read lock on it, shader writes a
//! list declares on its copy, a copy of the title's into it, a write of the
//! layer's into its title memory. The object is mirrored from then on: its
//! entry gets a mirrored copy at the next lookup (`crate::shadow::lookup`).
//! What the operation that found it wrote into the uploaded copy is in
//! neither title memory nor that mirrored copy.
//!
//! **Counts** ([`report`], diagnostics builds): objects alive and the card's
//! memory their copies hold, creations by heap, candidates left out by
//! reason, uploads, objects that left by reason (each said once per reason
//! and creation chain), the miss count (asks in the two heaps that find no
//! registered object, by who asked and what the address is), the open-lock
//! count (lists that used an object while a write lock on it was open, and
//! of them those submitted with it still open) and, in diagnostics builds,
//! the check: a hash of each object's
//! title bytes at each event, taken again where no write lock is open; a
//! difference is a write with no event.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::{AcqRel, Acquire, Relaxed, Release}, fence};
use std::sync::{Arc, RwLock, Weak};

/// Isolates hot read-mostly atomics onto their own cache line so nearby counter
/// writes (`EVER`, lock counters) cannot false-share with 8 SubRender readers.
#[repr(align(64))]
struct CacheAligned<T>(T);

/// Every creation seen in the two heaps and the misses named by them.
#[cfg(feature = "diagnostics")]
pub(crate) mod seen;
/// The open-lock diagnostic of the two rings locked across the render frame.
#[cfg(feature = "diagnostics")]
pub(crate) mod rings;

/// The heap an object of the class lies in.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub(crate) enum Heap {
    WcHeap = 0,
    Coherent = 1,
}

/// Why a candidate (a creation that allocated its memory, or one on
/// borrowed memory in the two heaps) is not in the class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum Out {
    /// A GPU-write bind (0x80, 0x104, 0x108).
    GpuWrite = 0,
    /// Marked "the CPU reads this" (a readback ring).
    Readback = 1,
    /// Memory outside the two heaps, or partly outside.
    Elsewhere = 2,
    /// Borrowed memory another registered buffer or object holds (an
    /// alias: the bytes are that one's, its events say when they change).
    Over = 3,
    /// Borrowed memory the API made a resource for inside the creation
    /// (registered as a mirrored buffer, as before).
    Api = 4,
    /// A readback object (`crate::copyback::readbacks`): the readback mark
    /// and a GPU-write bind, the GPU's from its creation.
    ReadbackObject = 5,
}

const OUTS: usize = 6;

#[cfg(feature = "diagnostics")]
const OUT_WORDS: [&str; OUTS] = [
    "a GPU-write bind",
    "the readback mark",
    "memory partly outside the two heaps",
    "over memory another registered buffer holds",
    "an API resource made for it",
    "a readback object (the GPU's, copied back behind its writers)",
];

/// Why an object left the class.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Leave {
    /// A read lock on it (the CPU reads GPU output there).
    ReadLock = 1,
    /// A list declares shader writes to its copy.
    ShaderWrites = 2,
    /// A copy of the title's (buffer copy, read back) names it as the
    /// destination, or a bottom-of-pipe write lands in it.
    CopyDest = 3,
    /// A write of the layer's into its title memory (a copy-back of a
    /// mirrored copy over it, a title copy done in title memory).
    LayerWrite = 4,
}

const LEAVES: usize = 4;

#[cfg(feature = "diagnostics")]
const LEAVE_WORDS: [&str; LEAVES] = [
    "a read lock",
    "shader writes declared",
    "a copy's destination",
    "a write of the layer's",
];

/// A buffer object of the class (or one that left it).
pub(crate) struct Object {
    pub(crate) start: usize,
    pub(crate) len: usize,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    bind: u16,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    mem_flags: u16,
    heap: Heap,
    /// 0 while in the class, else the [`Leave`] it left by.
    left: AtomicU8,
    /// Write locks open on it now.
    open: AtomicU32,
    /// Lock openings, closes and uploads so far (the check's generation).
    events: AtomicU64,
    /// Registered by the API's creation inside the title's call.
    by_api: bool,
    /// Its memory is the caller's (the creation's memory field), not
    /// allocated by the creation: its release is seen at `gbuf_release`,
    /// which names it, not at `gbuf_release_parts`.
    borrowed: bool,
    /// Its copy was made (its first use).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    used: AtomicBool,
    /// The title's frames above the creation.
    #[cfg(feature = "diagnostics")]
    chain: [u64; crate::writers::DEPTH],
    /// The check's hash of its title bytes and the events it was taken at;
    /// `None` inside when its bytes could not be read.
    #[cfg(feature = "diagnostics")]
    check: std::sync::Mutex<Option<(u64, Option<u64>)>>,
}

impl Object {
    /// A new object over `[start, start + len)` of `heap`, with the
    /// creator's bind and mem_flags; `by_api`: the API's creation inside
    /// the title's call registers it; `borrowed`: its memory is the
    /// caller's.
    pub(crate) fn new(
        start: usize,
        len: usize,
        bind: u16,
        mem_flags: u16,
        heap: Heap,
        by_api: bool,
        borrowed: bool,
    ) -> Arc<Object> {
        Arc::new(Object {
            start,
            len,
            bind,
            mem_flags,
            heap,
            left: AtomicU8::new(0),
            open: AtomicU32::new(0),
            events: AtomicU64::new(0),
            by_api,
            borrowed,
            used: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            chain: crate::writers::title_chain(),
            #[cfg(feature = "diagnostics")]
            check: std::sync::Mutex::new(None),
        })
    }

    /// Whether it is in the class still.
    pub(crate) fn in_class(&self) -> bool {
        self.left.load(Acquire) == 0
    }

    /// Whether a write lock on it is open now.
    pub(crate) fn lock_open(&self) -> bool {
        self.open.load(Acquire) > 0
    }

    /// It leaves the class for `why` (the first reason only): counted, said
    /// once per reason and creation chain, and the staged views over it are
    /// made again at their next use (`crate::descriptor::stage`), whose
    /// lookup gives them its mirrored copy.
    pub(crate) fn leave(&self, why: Leave) {
        ANY_LEFT.0.store(true, Release);
        if self.left.compare_exchange(0, why as u8, AcqRel, Relaxed).is_err() {
            return;
        }
        add(LEFT + why as usize - 1, 1);
        crate::descriptor::stage::changed(self.start as u64, (self.start + self.len) as u64);
        #[cfg(feature = "diagnostics")]
        {
            static SAID: std::sync::Mutex<Vec<(u8, [u64; crate::writers::DEPTH])>> = std::sync::Mutex::new(Vec::new());
            let first = {
                let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
                let key = (why as u8, self.chain);
                let first = !said.contains(&key);
                if first {
                    said.push(key);
                }
                first
            };
            if first {
                tracing::warn!(
                    address = format_args!("{:#x}", self.start),
                    size = self.len,
                    bind = format_args!("{:#x}", self.bind),
                    mem_flags = format_args!("{:#x}", self.mem_flags),
                    heap = ?self.heap,
                    used = self.used.load(Relaxed),
                    created_by = crate::writers::chain_text(&self.chain),
                    "buffer objects: an object left the class ({}), mirrored from now on (said once per reason and \
                     creation chain; counted)",
                    LEAVE_WORDS[why as usize - 1]
                );
            }
        }
    }

    /// Diagnostics: why it left the class, in words (`None`: in it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn left_words(&self) -> Option<&'static str> {
        let why = self.left.load(Relaxed);
        (why != 0).then(|| LEAVE_WORDS[why as usize - 1])
    }

    /// Diagnostics: the title's frames above its creation.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn chain(&self) -> [u64; crate::writers::DEPTH] {
        self.chain
    }

    /// Its copy is made: the first use.
    pub(crate) fn first_use(&self) {
        self.used.store(true, Relaxed);
    }
}

impl Drop for Object {
    fn drop(&mut self) {
        let remaining = *self.open.get_mut();
        if remaining > 0 {
            ACTIVE_OPEN_LOCKS.0.fetch_sub(remaining, Release);
        }
    }
}

/// Monotonic process-wide version allocator for [`BufObjSnap`] snapshots.
/// Using a process-wide non-zero counter ensures distinct [`ObjectIndex`]
/// instances (including local test instances) never alias in [`BUFOBJ_TLS`].
static NEXT_BUFOBJ_VERSION: AtomicU64 = AtomicU64::new(1);

/// Immutable SoA snapshot of all registered objects in [`ObjectsTable`].
///
/// `ranges` holds sorted, non-overlapping `[start, end)` spans (16 B/entry) for
/// L1-friendly binary search with zero atomic RMWs. `meta` holds parallel
/// `(borrowed, Weak<Object>)` entries so caching `Arc<BufObjSnap>` in TLS never
/// delays `Drop for Object` (preserving immediate `ACTIVE_OPEN_LOCKS` drain).
struct BufObjSnap {
    version: u64,
    ranges: Box<[(usize, usize)]>,
    meta: Box<[(bool, Weak<Object>)]>,
}

thread_local! {
    /// Per-thread cached [`BufObjSnap`] for lock-free in-span queries across
    /// all SubRender workers (`meets`, `holding`, `at`, `in_one`, `leave_over`).
    static BUFOBJ_TLS: std::cell::RefCell<Option<Arc<BufObjSnap>>> = const { std::cell::RefCell::new(None) };
}

#[derive(Clone, Copy, Debug)]
struct HeapBounds {
    count: usize,
    min: usize,
    max: usize,
}

impl HeapBounds {
    const EMPTY: Self = Self {
        count: 0,
        min: usize::MAX,
        max: 0,
    };
}

/// The objects by start (they do not overlap), paired with per-heap live
/// counts and `[min, max)` bounds maintained in O(1) amortized and a lazily
/// rebuilt SoA snapshot for lock-free in-span reads.
struct ObjectsTable {
    map: BTreeMap<usize, Arc<Object>>,
    heaps: [HeapBounds; 2],
    /// Reused keys from range removals and replacements.
    meeting_scratch: Vec<usize>,
    /// `0` when `map.is_empty()`, otherwise a unique non-zero version from
    /// [`NEXT_BUFOBJ_VERSION`] published atomically inside [`ObjectsFast`].
    version: u64,
    /// Lazily rebuilt on the first in-span read after a mutation so creation /
    /// release bursts pay zero snapshot rebuild cost.
    snapshot: Option<Arc<BufObjSnap>>,
    #[cfg(test)]
    boundary_rescans: usize,
    #[cfg(test)]
    snapshot_builds: usize,
}

impl ObjectsTable {
    const fn new() -> Self {
        Self {
            map: BTreeMap::new(),
            heaps: [HeapBounds::EMPTY; 2],
            meeting_scratch: Vec::new(),
            version: 0,
            snapshot: None,
            #[cfg(test)]
            boundary_rescans: 0,
            #[cfg(test)]
            snapshot_builds: 0,
        }
    }

    /// Bumps the table's published version and detaches any cached snapshot so
    /// the caller can drop the old `Weak` array outside `table.write()`.
    fn invalidate_snapshot(&mut self) -> Option<Arc<BufObjSnap>> {
        self.version = if self.map.is_empty() {
            0
        } else {
            NEXT_BUFOBJ_VERSION.fetch_add(1, Relaxed)
        };
        self.snapshot.take()
    }

    /// Updates per-heap bounds incrementally after removing `removed` from
    /// `self.map`. Only rescans a heap's `min` or `max` when an extreme
    /// boundary object of that heap was actually removed (at most 2/N of
    /// removals).
    fn note_removed(&mut self, removed: &[Arc<Object>]) {
        let mut need_min = [false; 2];
        let mut need_max = [false; 2];
        for gone in removed {
            let hi = gone.heap as usize;
            let h = &mut self.heaps[hi];
            h.count -= 1;
            if h.count == 0 {
                *h = HeapBounds::EMPTY;
                need_min[hi] = false;
                need_max[hi] = false;
            } else {
                if gone.start == h.min {
                    need_min[hi] = true;
                }
                if gone.start.saturating_add(gone.len) == h.max {
                    need_max[hi] = true;
                }
            }
        }
        // Objects do not overlap, so starts and ends are monotonically
        // non-decreasing in `BTreeMap` key order.
        for heap in [Heap::WcHeap, Heap::Coherent] {
            let hi = heap as usize;
            if self.heaps[hi].count == 0 {
                continue;
            }
            if need_min[hi] {
                #[cfg(test)]
                {
                    self.boundary_rescans += 1;
                }
                self.heaps[hi].min = self
                    .map
                    .values()
                    .find(|o| o.heap == heap)
                    .map_or(usize::MAX, |o| o.start);
            }
            if need_max[hi] {
                #[cfg(test)]
                {
                    self.boundary_rescans += 1;
                }
                self.heaps[hi].max = self
                    .map
                    .values()
                    .rev()
                    .find(|o| o.heap == heap)
                    .map_or(0, |o| o.start.saturating_add(o.len));
            }
        }
    }

    fn insert_replacing(&mut self, object: &Arc<Object>) -> (Vec<Arc<Object>>, bool) {
        let end = object.start.saturating_add(object.len);
        let mut over = std::mem::take(&mut self.meeting_scratch);
        over.clear();
        over.extend(
            meeting(&self.map, object.start, end)
                .filter(|o| !Arc::ptr_eq(o, object))
                .map(|o| o.start),
        );
        let stale: Vec<Arc<Object>> = over.drain(..).filter_map(|s| self.map.remove(&s)).collect();
        self.meeting_scratch = over;
        if !stale.is_empty() {
            self.note_removed(&stale);
        }
        let prev = self.map.insert(object.start, object.clone());
        let changed = match prev {
            Some(prev) if Arc::ptr_eq(&prev, object) => !stale.is_empty(),
            Some(prev) => {
                self.note_removed(std::slice::from_ref(&prev));
                let h = &mut self.heaps[object.heap as usize];
                h.count += 1;
                h.min = h.min.min(object.start);
                h.max = h.max.max(end);
                true
            }
            None => {
                let h = &mut self.heaps[object.heap as usize];
                h.count += 1;
                h.min = h.min.min(object.start);
                h.max = h.max.max(end);
                true
            }
        };
        (stale, changed)
    }

    fn insert_if_disjoint(&mut self, object: &Arc<Object>) -> bool {
        let end = object.start.saturating_add(object.len);
        if meeting(&self.map, object.start, end).next().is_some() {
            return false;
        }
        self.map.insert(object.start, object.clone());
        let h = &mut self.heaps[object.heap as usize];
        h.count += 1;
        h.min = h.min.min(object.start);
        h.max = h.max.max(end);
        true
    }

    fn remove_key(&mut self, start: usize, want_borrowed: bool) -> Option<Arc<Object>> {
        if self.map.get(&start).is_none_or(|o| o.borrowed != want_borrowed) {
            return None;
        }
        let gone = self.map.remove(&start)?;
        self.note_removed(std::slice::from_ref(&gone));
        Some(gone)
    }

    fn remove_meeting(&mut self, start: usize, end: usize) -> Vec<Arc<Object>> {
        let mut over = std::mem::take(&mut self.meeting_scratch);
        over.clear();
        over.extend(meeting(&self.map, start, end).map(|o| o.start));
        if over.is_empty() {
            self.meeting_scratch = over;
            return Vec::new();
        }
        let stale: Vec<Arc<Object>> = over.drain(..).filter_map(|s| self.map.remove(&s)).collect();
        self.meeting_scratch = over;
        self.note_removed(&stale);
        stale
    }
}

/// Cache-line-aligned seqlock summary of per-heap live bounds and snapshot
/// version in [`ObjectsTable`] (exactly 64 bytes on 64-bit hosts).
///
/// Writers serialize under `ObjectIndex::table.write()`. Readers check both
/// heaps' live `[min, max)` spans with zero locks and zero atomic RMWs,
/// rejecting out-of-heap addresses immediately and answering in-span queries
/// lock-free via the thread-local [`BufObjSnap`] cache keyed by `version`.
#[repr(align(64))]
struct ObjectsFast {
    seq: AtomicU64,
    wc_count: AtomicUsize,
    wc_min: AtomicUsize,
    wc_max: AtomicUsize,
    coh_count: AtomicUsize,
    coh_min: AtomicUsize,
    coh_max: AtomicUsize,
    version: AtomicU64,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<ObjectsFast>() == 64);

impl ObjectsFast {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            wc_count: AtomicUsize::new(0),
            wc_min: AtomicUsize::new(usize::MAX),
            wc_max: AtomicUsize::new(0),
            coh_count: AtomicUsize::new(0),
            coh_min: AtomicUsize::new(usize::MAX),
            coh_max: AtomicUsize::new(0),
            version: AtomicU64::new(0),
        }
    }

    /// Publishes `table.heaps` and `table.version` under the seqlock writer
    /// protocol (C++11 `[atomics.fences]` / Boehm 2012 §4). Caller MUST
    /// serialize writers via `ObjectIndex::table.write()`.
    ///
    /// Writer ordering:
    /// 1. Store odd `seq` (`Relaxed`) to mark an in-progress update.
    /// 2. `fence(Release)` so the odd `seq` store cannot sink past the payload
    ///    stores and pairs with both the reader's `Acquire` payload loads and
    ///    the reader's `fence(Acquire)`.
    /// 3. Store the 6 bounds fields + `version` (`Relaxed`).
    /// 4. Store even `seq` (`Release`) to publish the completed snapshot.
    fn publish(&self, table: &ObjectsTable) {
        let s = self.seq.load(Relaxed);
        debug_assert_eq!(s & 1, 0);
        self.seq.store(s.wrapping_add(1), Relaxed);
        fence(Release);
        let [wc, coh] = table.heaps;
        self.wc_count.store(wc.count, Relaxed);
        self.wc_min.store(wc.min, Relaxed);
        self.wc_max.store(wc.max, Relaxed);
        self.coh_count.store(coh.count, Relaxed);
        self.coh_min.store(coh.min, Relaxed);
        self.coh_max.store(coh.max, Relaxed);
        self.version.store(table.version, Relaxed);
        self.seq.store(s.wrapping_add(2), Release);
    }

    /// Reads a consistent bounds + version snapshot, or returns `None` if a
    /// concurrent publish is observed so the caller falls back to `table.read()`.
    ///
    /// Reader ordering:
    /// 1. `s1 = seq.load(Acquire)` synchronizes with the writer's even
    ///    `seq.store(..., Release)` so all stores from generation `<= s1`
    ///    happen-before step 2. Bail if `s1` is odd.
    /// 2. Load each of the 7 payload fields with `Acquire`. An `Acquire` load
    ///    orders subsequent accesses (including step 4's `seq` re-check) after
    ///    itself AND synchronizes directly with `publish`'s `fence(Release)`
    ///    (C++11 `[atomics.fences]`), so observing any field from a newer
    ///    generation `> s1` guarantees the writer's odd `seq` store
    ///    happens-before step 4, forcing `s2 != s1`.
    /// 3. `fence(Acquire)` before `seq.load(Acquire)` preserves the matching
    ///    fence-to-fence edge as well. On x86_64 all `Acquire` loads and
    ///    `fence(Acquire)` compile to plain `mov` instructions with no barriers.
    #[inline]
    fn snapshot_with_version(&self) -> Option<([HeapBounds; 2], u64)> {
        let s1 = self.seq.load(Acquire);
        if s1 & 1 != 0 {
            return None;
        }
        let wc = HeapBounds {
            count: self.wc_count.load(Acquire),
            min: self.wc_min.load(Acquire),
            max: self.wc_max.load(Acquire),
        };
        let coh = HeapBounds {
            count: self.coh_count.load(Acquire),
            min: self.coh_min.load(Acquire),
            max: self.coh_max.load(Acquire),
        };
        let version = self.version.load(Acquire);
        fence(Acquire);
        if self.seq.load(Acquire) != s1 {
            return None;
        }
        Some(([wc, coh], version))
    }

    #[cfg(test)]
    #[inline]
    fn snapshot(&self) -> Option<[HeapBounds; 2]> {
        self.snapshot_with_version().map(|(heaps, _)| heaps)
    }
}

#[inline]
fn bounds_may_hold_key([wc, coh]: [HeapBounds; 2], start: usize) -> bool {
    (wc.count > 0 && wc.min <= start && start <= wc.max)
        || (coh.count > 0 && coh.min <= start && start <= coh.max)
}

#[inline]
fn bounds_may_hold_addr([wc, coh]: [HeapBounds; 2], address: usize) -> bool {
    (wc.count > 0 && wc.min <= address && address < wc.max)
        || (coh.count > 0 && coh.min <= address && address < coh.max)
}

#[inline]
fn bounds_may_contain([wc, coh]: [HeapBounds; 2], at: usize, end: usize) -> bool {
    (wc.count > 0 && wc.min <= at && at < wc.max && end <= wc.max)
        || (coh.count > 0 && coh.min <= at && at < coh.max && end <= coh.max)
}

#[inline]
fn bounds_may_meet([wc, coh]: [HeapBounds; 2], at: usize, end: usize) -> bool {
    (wc.count > 0 && wc.min < end && at < wc.max)
        || (coh.count > 0 && coh.min < end && at < coh.max)
}

enum BufObjSnapLoad {
    Ready(Arc<BufObjSnap>),
    Empty,
    Contended,
}

struct ObjectIndex {
    table: RwLock<ObjectsTable>,
    fast: ObjectsFast,
}

impl ObjectIndex {
    const fn new() -> Self {
        Self {
            table: RwLock::new(ObjectsTable::new()),
            fast: ObjectsFast::new(),
        }
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, ObjectsTable> {
        self.table.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, ObjectsTable> {
        self.table.write().unwrap_or_else(|e| e.into_inner())
    }

    /// Loads or lazily builds the immutable SoA [`BufObjSnap`] snapshot.
    /// Uses `try_write()` so readers never form a write-lock convoy against an
    /// active writer; callers fall back to `self.read()` when contended.
    #[cold]
    fn load_or_build_snapshot(&self) -> BufObjSnapLoad {
        {
            let table = self.read();
            if table.map.is_empty() {
                return BufObjSnapLoad::Empty;
            }
            if let Some(ref snap) = table.snapshot
                && snap.version == table.version
            {
                return BufObjSnapLoad::Ready(snap.clone());
            }
        }
        let mut table = match self.table.try_write() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return BufObjSnapLoad::Contended,
        };
        if table.map.is_empty() {
            return BufObjSnapLoad::Empty;
        }
        if let Some(ref snap) = table.snapshot
            && snap.version == table.version
        {
            return BufObjSnapLoad::Ready(snap.clone());
        }
        let len = table.map.len();
        let mut ranges = Vec::with_capacity(len);
        let mut meta = Vec::with_capacity(len);
        for o in table.map.values() {
            ranges.push((o.start, o.start.saturating_add(o.len)));
            meta.push((o.borrowed, Arc::downgrade(o)));
        }
        let snap = Arc::new(BufObjSnap {
            version: table.version,
            ranges: ranges.into_boxed_slice(),
            meta: meta.into_boxed_slice(),
        });
        table.snapshot = Some(snap.clone());
        #[cfg(test)]
        {
            table.snapshot_builds += 1;
        }
        BufObjSnapLoad::Ready(snap)
    }

    /// Runs `f` on the SoA snapshot matching `want_version` via the thread-local
    /// cache (zero locks, zero global RMWs on steady-state hits), falling back
    /// to `fallback(&self.read())` only during contended writes.
    #[inline]
    fn with_snap<R>(
        &self,
        want_version: u64,
        f: impl Fn(&[(usize, usize)], &[(bool, Weak<Object>)]) -> R,
        fallback: impl FnOnce(&ObjectsTable) -> R,
    ) -> R {
        if want_version == 0 {
            return f(&[], &[]);
        }
        if let Ok(Some(res)) = BUFOBJ_TLS.try_with(|cell| {
            let borrow = cell.borrow();
            match borrow.as_ref() {
                Some(snap) if snap.version == want_version => Some(f(&snap.ranges, &snap.meta)),
                _ => None,
            }
        }) {
            return res;
        }
        match self.load_or_build_snapshot() {
            BufObjSnapLoad::Ready(snap) => {
                let res = f(&snap.ranges, &snap.meta);
                let _ = BUFOBJ_TLS.try_with(|cell| {
                    if let Ok(mut slot) = cell.try_borrow_mut() {
                        *slot = Some(snap);
                    }
                });
                res
            }
            BufObjSnapLoad::Empty => f(&[], &[]),
            BufObjSnapLoad::Contended => fallback(&self.read()),
        }
    }

    /// True if a registered object could exist with exact start key `start`
    /// (conservatively true during a concurrent write).
    #[cfg(test)]
    #[inline]
    fn may_hold_key(&self, start: usize) -> bool {
        let Some((heaps, _)) = self.fast.snapshot_with_version() else {
            return true;
        };
        bounds_may_hold_key(heaps, start)
    }

    /// True if a registered object could hold byte `address`.
    #[cfg(test)]
    #[inline]
    fn may_hold_addr(&self, address: usize) -> bool {
        let Some((heaps, _)) = self.fast.snapshot_with_version() else {
            return true;
        };
        bounds_may_hold_addr(heaps, address)
    }

    /// True if a registered object could contain all of `[at, end)`.
    #[cfg(test)]
    #[inline]
    fn may_contain(&self, at: usize, end: usize) -> bool {
        let Some((heaps, _)) = self.fast.snapshot_with_version() else {
            return true;
        };
        bounds_may_contain(heaps, at, end)
    }

    /// True if a registered object could share a byte with `[at, end)`.
    #[cfg(test)]
    #[inline]
    fn may_meet(&self, at: usize, end: usize) -> bool {
        let Some((heaps, _)) = self.fast.snapshot_with_version() else {
            return true;
        };
        bounds_may_meet(heaps, at, end)
    }

    fn insert_replacing(&self, object: &Arc<Object>) -> Vec<Arc<Object>> {
        let (stale, _old_snap) = {
            let mut table = self.write();
            let (stale, changed) = table.insert_replacing(object);
            let old_snap = if changed {
                let old = table.invalidate_snapshot();
                self.fast.publish(&table);
                old
            } else {
                None
            };
            (stale, old_snap)
        };
        stale
    }

    fn insert_borrowed(&self, object: &Arc<Object>) -> bool {
        let (inserted, _old_snap) = {
            let mut table = self.write();
            if !table.insert_if_disjoint(object) {
                return false;
            }
            let old = table.invalidate_snapshot();
            self.fast.publish(&table);
            (true, old)
        };
        inserted
    }

    fn allocated_over(&self, start: usize, len: usize) -> Vec<Arc<Object>> {
        if len == 0 {
            return Vec::new();
        }
        let end = start.saturating_add(len);
        if let Some((heaps, version)) = self.fast.snapshot_with_version() {
            if !bounds_may_meet(heaps, start, end) {
                return Vec::new();
            }
            let hits = self.with_snap(
                version,
                |ranges, _| {
                    let i = ranges.partition_point(|&(s, _)| s < end);
                    i > 0 && ranges[i - 1].1 > start
                },
                |t| meeting(&t.map, start, end).next().is_some(),
            );
            if !hits {
                return Vec::new();
            }
        } else if meeting(&self.read().map, start, end).next().is_none() {
            return Vec::new();
        }
        let (stale, _old_snap) = {
            let mut table = self.write();
            let stale = table.remove_meeting(start, end);
            let old_snap = if !stale.is_empty() {
                let old = table.invalidate_snapshot();
                self.fast.publish(&table);
                old
            } else {
                None
            };
            (stale, old_snap)
        };
        stale
    }

    fn remove_key(&self, start: usize, want_borrowed: bool) -> Option<Arc<Object>> {
        if let Some((heaps, version)) = self.fast.snapshot_with_version() {
            if !bounds_may_hold_key(heaps, start) {
                return None;
            }
            let present = self.with_snap(
                version,
                |ranges, meta| match ranges.binary_search_by_key(&start, |&(s, _)| s) {
                    Ok(idx) => meta[idx].0 == want_borrowed,
                    Err(_) => false,
                },
                |t| t.map.get(&start).is_some_and(|o| o.borrowed == want_borrowed),
            );
            if !present {
                return None;
            }
        } else if !self.read().map.get(&start).is_some_and(|o| o.borrowed == want_borrowed) {
            return None;
        }
        let (gone, _old_snap) = {
            let mut table = self.write();
            let gone = table.remove_key(start, want_borrowed)?;
            let old = table.invalidate_snapshot();
            self.fast.publish(&table);
            (gone, old)
        };
        Some(gone)
    }

    #[inline]
    fn meets(&self, start: usize, len: usize) -> bool {
        let end = start.saturating_add(len.max(1));
        if let Some((heaps, version)) = self.fast.snapshot_with_version() {
            if !bounds_may_meet(heaps, start, end) {
                return false;
            }
            return self.with_snap(
                version,
                |ranges, _| {
                    let i = ranges.partition_point(|&(s, _)| s < end);
                    i > 0 && ranges[i - 1].1 > start
                },
                |t| meeting(&t.map, start, end).next().is_some(),
            );
        }
        meeting(&self.read().map, start, end).next().is_some()
    }

    #[inline]
    fn at(&self, start: usize) -> Option<Arc<Object>> {
        if let Some((heaps, version)) = self.fast.snapshot_with_version() {
            if !bounds_may_hold_key(heaps, start) {
                return None;
            }
            let fast = self.with_snap(
                version,
                |ranges, meta| match ranges.binary_search_by_key(&start, |&(s, _)| s) {
                    Ok(idx) => meta[idx].1.upgrade().map(Some),
                    Err(_) => Some(None),
                },
                |t| Some(t.map.get(&start).cloned()),
            );
            if let Some(result) = fast {
                return result;
            }
        }
        self.read().map.get(&start).cloned()
    }

    #[inline]
    fn holding(&self, address: usize) -> Option<Arc<Object>> {
        if let Some((heaps, version)) = self.fast.snapshot_with_version() {
            if !bounds_may_hold_addr(heaps, address) {
                return None;
            }
            let fast = self.with_snap(
                version,
                |ranges, meta| {
                    let i = ranges.partition_point(|&(s, _)| s <= address);
                    if i == 0 || address >= ranges[i - 1].1 {
                        return Some(None);
                    }
                    // `None` means the entry was concurrently removed and dropped:
                    // fall back to `self.read()` for an authoritative answer.
                    meta[i - 1].1.upgrade().map(Some)
                },
                |t| {
                    Some(
                        t.map
                            .range(..=address)
                            .next_back()
                            .map(|(_, o)| o)
                            .filter(|o| address < o.start.saturating_add(o.len))
                            .cloned(),
                    )
                },
            );
            if let Some(result) = fast {
                return result;
            }
        }
        let table = self.read();
        table
            .map
            .range(..=address)
            .next_back()
            .map(|(_, o)| o)
            .filter(|o| address < o.start.saturating_add(o.len))
            .cloned()
    }

    #[inline]
    fn in_one(&self, at: usize, len: usize) -> bool {
        let end = at.saturating_add(len.max(1));
        if let Some((heaps, version)) = self.fast.snapshot_with_version() {
            if !bounds_may_contain(heaps, at, end) {
                return false;
            }
            let fast = self.with_snap(
                version,
                |ranges, meta| {
                    let i = ranges.partition_point(|&(s, _)| s <= at);
                    if i == 0 {
                        return Some(false);
                    }
                    let (_, obj_end) = ranges[i - 1];
                    if at >= obj_end || end > obj_end {
                        return Some(false);
                    }
                    if !ANY_LEFT.0.load(Acquire) {
                        return Some(true);
                    }
                    meta[i - 1].1.upgrade().map(|o| o.in_class())
                },
                |t| {
                    Some(
                        t.map
                            .range(..=at)
                            .next_back()
                            .map(|(_, o)| o)
                            .is_some_and(|o| {
                                let obj_end = o.start.saturating_add(o.len);
                                at < obj_end && o.in_class() && end <= obj_end
                            }),
                    )
                },
            );
            if let Some(result) = fast {
                return result;
            }
        }
        let table = self.read();
        table
            .map
            .range(..=at)
            .next_back()
            .map(|(_, o)| o)
            .is_some_and(|o| {
                let obj_end = o.start.saturating_add(o.len);
                at < obj_end && o.in_class() && end <= obj_end
            })
    }

    fn leave_over(&self, at: usize, len: usize, why: Leave) {
        if len == 0 {
            return;
        }
        let end = at.saturating_add(len);
        if let Some((heaps, version)) = self.fast.snapshot_with_version() {
            if !bounds_may_meet(heaps, at, end) {
                return;
            }
            let hits = self.with_snap(
                version,
                |ranges, _| {
                    let i = ranges.partition_point(|&(s, _)| s < end);
                    i > 0 && ranges[i - 1].1 > at
                },
                |t| meeting(&t.map, at, end).next().is_some(),
            );
            if !hits {
                return;
            }
        }
        let mut first: Option<Arc<Object>> = None;
        let mut rest: Vec<Arc<Object>> = Vec::new();
        {
            let table = self.read();
            for o in meeting(&table.map, at, end).filter(|o| o.in_class()) {
                if first.is_none() {
                    first = Some(o.clone());
                } else {
                    rest.push(o.clone());
                }
            }
        }
        if let Some(o) = first {
            o.leave(why);
            for o in rest {
                o.leave(why);
            }
        }
    }
}

/// The objects by start; they do not overlap.
static OBJECTS: ObjectIndex = ObjectIndex::new();
/// Whether any object was registered (asked first by the hot paths).
static ANY: CacheAligned<AtomicBool> = CacheAligned(AtomicBool::new(false));
/// Monotonic flag set before any [`Object::leave`] transitions `left` out of 0.
/// While `false` (the expected steady state), `in_one` skips even `Weak::upgrade`.
static ANY_LEFT: CacheAligned<AtomicBool> = CacheAligned(AtomicBool::new(false));

#[cfg(feature = "diagnostics")]
fn objects() -> std::sync::RwLockReadGuard<'static, ObjectsTable> {
    OBJECTS.read()
}

/// Whether any object was registered.
#[inline]
pub(crate) fn any() -> bool {
    ANY.0.load(Relaxed)
}

/// Another title buffer is registered over `[start, start + len)`, which
/// an object of the class's entry covers: two entries answer for its bytes
/// (counted, must be 0; said once).
pub(crate) fn registered_over(start: usize, len: usize) {
    if EVER[OVERLAID].fetch_add(1, Relaxed) == 0 {
        tracing::warn!(
            start = format_args!("{start:#x}"),
            len,
            "buffer objects: another buffer was registered over an object of the class, whose copy is not its own \
             (said once; counted)"
        );
    }
}

/// The objects of `map` sharing a byte with `[at, end)`.
fn meeting(map: &BTreeMap<usize, Arc<Object>>, at: usize, end: usize) -> impl Iterator<Item = &Arc<Object>> {
    map.range(..end).rev().take_while(move |(_, o)| o.start.saturating_add(o.len) > at).map(|(_, o)| o)
}

/// The class's rule for a creation that allocated `[start, start + len)`
/// with these bind flags and mem_flags: the heap it lies in, or why it is
/// left out.
pub(crate) fn decide(bind: u16, mem_flags: u16, start: usize, len: usize) -> Result<Heap, Out> {
    if bind & 0x80 != 0 || bind == 0x104 || bind == 0x108 {
        return Err(Out::GpuWrite);
    }
    if (mem_flags >> 3) & 2 != 0 {
        return Err(Out::Readback);
    }
    if crate::regions::in_wc_heap(start, len) {
        Ok(Heap::WcHeap)
    } else if crate::regions::in_coherent(start, len) {
        Ok(Heap::Coherent)
    } else {
        Err(Out::Elsewhere)
    }
}

/// A candidate of the class was left out for `why` (counted).
pub(crate) fn left_out(why: Out) {
    add(OUT + why as usize, 1);
}

/// The title's creation of `object` returned true: it is in the registry
/// from now on, in place of any other object over its bytes (one whose
/// release was not seen: counted, must be 0), which are returned for the
/// caller to let their entries go. The check takes its first hash.
pub(crate) fn created(object: &Arc<Object>) -> Vec<Arc<Object>> {
    let stale = OBJECTS.insert_replacing(object);
    ANY.0.store(true, Release);
    add(CREATED + object.heap as usize, 1);
    add(CREATED_BYTES + object.heap as usize, object.len as u64);
    add(if object.by_api { BY_API } else { AT_RETURN }, 1);
    add(STALE, stale.len() as u64);
    // (An object used inside its creation keeps the hash of what went up.)
    #[cfg(feature = "diagnostics")]
    if !object.used.load(Relaxed) {
        check::now(object);
    }
    stale
}

/// Another creation that allocated `[start, start + len)` and is not of the
/// class: objects still registered over it (releases not seen) are taken
/// out (counted with [`created`]'s) and returned.
pub(crate) fn allocated_over(start: usize, len: usize) -> Vec<Arc<Object>> {
    let stale = OBJECTS.allocated_over(start, len);
    if !stale.is_empty() {
        add(STALE, stale.len() as u64);
    }
    stale
}

/// Whether a registered object, in the class or not, shares a byte with
/// `[start, start + len)`.
#[inline]
pub(crate) fn meets(start: usize, len: usize) -> bool {
    OBJECTS.meets(start, len)
}

/// The title's creation of `object` on borrowed memory returned true: it is
/// in the registry from now on, unless another object holds a byte of its
/// memory (false: nothing is let go, the memory has a live owner). The
/// check takes its first hash.
pub(crate) fn created_borrowed(object: &Arc<Object>) -> bool {
    if !OBJECTS.insert_borrowed(object) {
        return false;
    }
    ANY.0.store(true, Release);
    add(BORROWED_IN + object.heap as usize, 1);
    add(BORROWED_IN_BYTES + object.heap as usize, object.len as u64);
    #[cfg(feature = "diagnostics")]
    check::now(object);
    true
}

/// A creation on borrowed memory in the two heaps was left out for `why`
/// (counted).
pub(crate) fn borrowed_out(why: Out) {
    add(BORROWED_OUT + why as usize, 1);
}

/// The release of the object at `start` (`gbuf_release_parts`, memory the
/// buffer owned): out of the registry (returned). An object on borrowed
/// memory there stays (its own release is [`released_borrowed`]).
pub(crate) fn released(start: usize) -> Option<Arc<Object>> {
    let gone = OBJECTS.remove_key(start, false)?;
    add(RELEASED, 1);
    Some(gone)
}

/// The release of a buffer on borrowed memory at `start` (`gbuf_release`):
/// the object on borrowed memory there, if any, out of the registry
/// (returned).
pub(crate) fn released_borrowed(start: usize) -> Option<Arc<Object>> {
    let gone = OBJECTS.remove_key(start, true)?;
    add(BORROWED_RELEASED, 1);
    Some(gone)
}

/// The object at `start`, in the class or not.
#[inline]
pub(crate) fn at(start: usize) -> Option<Arc<Object>> {
    OBJECTS.at(start)
}

/// The object holding `address`, in the class or not.
#[inline]
pub(crate) fn holding(address: usize) -> Option<Arc<Object>> {
    OBJECTS.holding(address)
}

/// Whether all of `[at, at + len)` lies in one object of the class.
#[inline]
pub(crate) fn in_one(at: usize, len: usize) -> bool {
    OBJECTS.in_one(at, len)
}

/// The objects of the class sharing a byte with `[at, at + len)` leave it
/// for `why`.
#[inline]
pub(crate) fn leave_over(at: usize, len: usize, why: Leave) {
    OBJECTS.leave_over(at, len, why);
}

/// The layer is about to write title memory `[at, at + len)` (a copy-back,
/// a title copy carried out in title memory): the objects of the class
/// there leave it.
#[inline]
pub(crate) fn layer_writes(at: usize, len: usize) {
    leave_over(at, len, Leave::LayerWrite);
}

/// A list of the title's names `[at, at + len)` as a copy's destination,
/// or a bottom-of-pipe write lands there: the objects of the class there
/// leave it before the copy is recorded, so the copy finds their mirrored
/// copies.
#[inline]
pub(crate) fn destination(at: usize, len: usize) {
    leave_over(at, len, Leave::CopyDest);
}

/// Write locks opened on objects so far, counted after the object's own
/// count ([`opened`]). Isolated on its own cache line from `EVER` counters.
static OPENED: CacheAligned<AtomicU64> = CacheAligned(AtomicU64::new(0));

/// Total currently-open write locks across all live [`Object`]s.
/// Incremented BEFORE `object.open` on [`lock_opened`] and decremented AFTER
/// `object.open` on [`lock_closing`] / [`lock_closing_left`] (with any
/// remaining count drained in [`Drop for Object`]), maintaining the invariant
/// `ACTIVE_OPEN_LOCKS >= sum(o.open)` at every instant so `any_lock_open()`
/// can never return a false negative.
static ACTIVE_OPEN_LOCKS: CacheAligned<AtomicU32> = CacheAligned(AtomicU32::new(0));

/// O(1) gate for whether any buffer object currently holds an open write lock.
#[inline]
pub(crate) fn any_lock_open() -> bool {
    ACTIVE_OPEN_LOCKS.0.load(Acquire) != 0
}

#[cfg(test)]
fn active_open_locks() -> u32 {
    ACTIVE_OPEN_LOCKS.0.load(Acquire)
}

/// A write lock (any mode but read) was opened on `object` (`tex_lock`
/// returned true).
pub(crate) fn lock_opened(object: &Object) {
    ACTIVE_OPEN_LOCKS.0.fetch_add(1, Release);
    object.open.fetch_add(1, Release);
    OPENED.0.fetch_add(1, Release);
    object.events.fetch_add(1, Relaxed);
    add(LOCKS, 1);
}

/// Write locks opened on objects so far. Read before an object's
/// [`Object::lock_open`]: that shows every lock this count includes. While
/// it stands, no lock on any object opened, so one open now was open since
/// the count was read: a list's ask of an object's copy since then saw it
/// open and noted the use (`crate::host::HostList::note_open_use`). This
/// is how a table's entry of an object's copy is asked once per list and
/// again only after a lock opens (`crate::draw`'s `Seen`).
pub(crate) fn opened() -> u64 {
    OPENED.0.load(Acquire)
}

/// A write lock on `object` closes (`tex_unlock` at entry): whether one
/// was seen open.
pub(crate) fn lock_closing(object: &Object) -> bool {
    let seen = object.open.fetch_update(AcqRel, Relaxed, |n| n.checked_sub(1)).is_ok();
    if seen {
        ACTIVE_OPEN_LOCKS.0.fetch_sub(1, Release);
    }
    object.events.fetch_add(1, Relaxed);
    if !seen {
        add(CLOSES_UNSEEN, 1);
    }
    seen
}

/// Closes a write lock that was opened on `object` before it left the class.
/// Returns `true` if an open lock count was decremented, or `false` if none
/// was open (so the unlock belongs to a lock opened after the object left).
pub(crate) fn lock_closing_left(object: &Object) -> bool {
    let seen = object.open.fetch_update(AcqRel, Relaxed, |n| n.checked_sub(1)).is_ok();
    if seen {
        ACTIVE_OPEN_LOCKS.0.fetch_sub(1, Release);
        object.events.fetch_add(1, Relaxed);
    }
    seen
}

/// What a close of a write lock did with the object's bytes.
#[derive(Clone, Copy)]
pub(crate) enum Closed {
    /// They went up to its copy.
    Sent,
    /// No copy yet: its first use reads title memory.
    BeforeUse,
}

/// A close of a write lock on `object` was handled.
pub(crate) fn closed(object: &Object, how: Closed) {
    match how {
        Closed::Sent => {}
        Closed::BeforeUse => {
            add(CLOSES_BEFORE_USE, 1);
            #[cfg(feature = "diagnostics")]
            check::now(object);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = object;
}

/// Why an object's bytes went up.
#[derive(Clone, Copy)]
pub(crate) enum Sent {
    /// Its first use.
    First,
    /// A write lock closed.
    Close,
}

/// `object`'s bytes, `bytes` (read from title memory now), go up to its
/// copy for `why` (counted; the check takes their hash).
pub(crate) fn sent(object: &Object, why: Sent, bytes: &[u8]) {
    let (n, b) = match why {
        Sent::First => (FIRST_USES, FIRST_BYTES),
        Sent::Close => (CLOSES, CLOSE_BYTES),
    };
    add(n, 1);
    add(b, bytes.len() as u64);
    #[cfg(feature = "diagnostics")]
    check::sent(object, bytes);
    #[cfg(not(feature = "diagnostics"))]
    let _ = object;
}

/// Counts an upload of `len` bytes of an object in non-diagnostics builds where
/// only dirty sub-ranges (or multi-piece chunks) were copied to WC staging.
#[cfg(not(feature = "diagnostics"))]
pub(crate) fn sent_len(why: Sent, len: u64) {
    let (n, b) = match why {
        Sent::First => (FIRST_USES, FIRST_BYTES),
        Sent::Close => (CLOSES, CLOSE_BYTES),
    };
    add(n, 1);
    add(b, len);
}

/// A list of a program that stores by address declared every copy in the
/// by-address directory written, and one is an object's (`crate::memory`):
/// not acted on, counted.
pub(crate) fn directory_declared() {
    add(DIRECTORY, 1);
}

/// An upload of `object` at a submission is an event of its bytes (the
/// check's generation moves with it).
pub(crate) fn lock_event(object: &Object) {
    object.events.fetch_add(1, Relaxed);
}

/// An object's bytes went up at the submission of a list that used it
/// under an open write lock (counted).
pub(crate) fn sent_at_submission(bytes: u64) {
    add(AT_SUBMIT, 1);
    add(AT_SUBMIT_BYTES, bytes);
}

/// An upload of an object's bytes found no upload memory (counted).
pub(crate) fn no_upload() {
    add(NO_UPLOAD, 1);
}

/// An upload arena was made (`crate::shadow`'s upload memory), or an
/// upload over an arena's piece got a buffer of its own (counted).
pub(crate) fn upload_memory(arena: bool, bytes: u64) {
    if arena {
        add(ARENAS, 1);
        add(ARENA_BYTES, bytes);
    } else {
        add(OWN_UPLOADS, 1);
        add(OWN_UPLOAD_BYTES, bytes);
    }
}

// ----- Counts -----

const CREATED: usize = 0;
const CREATED_BYTES: usize = CREATED + 2;
const BY_API: usize = CREATED_BYTES + 2;
const AT_RETURN: usize = BY_API + 1;
const OUT: usize = AT_RETURN + 1;
const RELEASED: usize = OUT + OUTS;
const STALE: usize = RELEASED + 1;
const FIRST_USES: usize = STALE + 1;
const FIRST_BYTES: usize = FIRST_USES + 1;
const CLOSES: usize = FIRST_BYTES + 1;
const CLOSE_BYTES: usize = CLOSES + 1;
const CLOSES_BEFORE_USE: usize = CLOSE_BYTES + 1;
const CLOSES_UNSEEN: usize = CLOSES_BEFORE_USE + 1;
const LOCKS: usize = CLOSES_UNSEEN + 1;
const LEFT: usize = LOCKS + 1;
const USES_OPEN: usize = LEFT + LEAVES;
const SUBMITTED_OPEN: usize = USES_OPEN + 1;
/// By [`Miss`] ([`MISSES`]).
const MISS: usize = SUBMITTED_OPEN + 1;
const NO_UPLOAD: usize = MISS + MISSES;
const ARENAS: usize = NO_UPLOAD + 1;
const ARENA_BYTES: usize = ARENAS + 1;
const OWN_UPLOADS: usize = ARENA_BYTES + 1;
const OWN_UPLOAD_BYTES: usize = OWN_UPLOADS + 1;
const CHECKS: usize = OWN_UPLOAD_BYTES + 1;
const CHECK_BYTES: usize = CHECKS + 1;
const CHANGED: usize = CHECK_BYTES + 1;
const UNREADABLE: usize = CHANGED + 1;
const OVERLAID: usize = UNREADABLE + 1;
const DIRECTORY: usize = OVERLAID + 1;
const AT_SUBMIT: usize = DIRECTORY + 1;
const AT_SUBMIT_BYTES: usize = AT_SUBMIT + 1;
/// Creations on borrowed memory in the two heaps: in the class by heap
/// (count, bytes), left out by [`Out`], objects of them released.
const BORROWED_IN: usize = AT_SUBMIT_BYTES + 1;
const BORROWED_IN_BYTES: usize = BORROWED_IN + 2;
const BORROWED_OUT: usize = BORROWED_IN_BYTES + 2;
const BORROWED_RELEASED: usize = BORROWED_OUT + OUTS;
const N: usize = BORROWED_RELEASED + 1;

/// Since the start.
static EVER: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

#[inline]
fn add(what: usize, n: u64) {
    EVER[what].fetch_add(n, Relaxed);
}

// ----- The miss count -----

/// What an address the miss count found is.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
#[derive(Clone, Copy)]
#[repr(u8)]
pub(crate) enum Miss {
    /// Begun inside a registered buffer and ending beyond it.
    Crossing = 0,
    /// Nothing known.
    Unknown = 1,
}

const MISSES: usize = 2;

#[cfg(feature = "diagnostics")]
const MISS_WORDS: [&str; MISSES] = ["begun inside a registered buffer and ending beyond it", "nothing known"];

/// The misses since the start by who asked and what the address was.
#[cfg(feature = "diagnostics")]
static MISSED: std::sync::Mutex<Vec<(&'static std::panic::Location<'static>, [u64; MISSES])>> =
    std::sync::Mutex::new(Vec::new());

/// Whether `[address, address + len)` is an ask the miss count takes: the
/// address in one of the two heaps.
#[cfg(feature = "diagnostics")]
pub(crate) fn counts_miss(address: usize) -> bool {
    crate::regions::in_wc_heap(address, 0) || crate::regions::in_coherent(address, 0)
}

/// An ask for `[address, address + len)` made at `who` found no registered
/// object; `what` the address is. Counted; the first of each pair said
/// with its address.
#[cfg(feature = "diagnostics")]
pub(crate) fn missed(address: usize, len: usize, who: &'static std::panic::Location<'static>, what: Miss) {
    add(MISS + what as usize, 1);
    seen::missed(address, address.saturating_add(len.max(1)));
    let first = {
        let mut by = MISSED.lock().unwrap_or_else(|e| e.into_inner());
        match by.iter_mut().find(|e| std::ptr::eq(e.0, who)) {
            Some(e) => {
                e.1[what as usize] += 1;
                e.1[what as usize] == 1
            }
            None => {
                let mut n = [0; MISSES];
                n[what as usize] = 1;
                by.push((who, n));
                true
            }
        }
    };
    if first {
        tracing::debug!(
            address = format_args!("{address:#x}"),
            len,
            asked_at = %who,
            reservation = crate::regions::describe(crate::regions::base_of(address)),
            "buffer objects: an ask in the two heaps found no registered object ({}; said once per asker and kind; \
             counted)",
            MISS_WORDS[what as usize]
        );
    }
}

// ----- The open-lock count -----

/// The objects used under an open lock, by start: (bytes, bind, lists that
/// used it recorded while a write lock on it was open, of them submitted
/// with it still open, its creation chain).
#[cfg(feature = "diagnostics")]
static OPEN_USES: std::sync::Mutex<BTreeMap<usize, (usize, u16, u64, u64, [u64; crate::writers::DEPTH])>> =
    std::sync::Mutex::new(BTreeMap::new());

/// A list used `object` while a write lock on it was open (once per list
/// and object: `crate::host::HostList::note_open_use`).
#[cfg(feature = "diagnostics")]
pub(crate) fn used_open(object: &Object) {
    add(USES_OPEN, 1);
    let mut map = OPEN_USES.lock().unwrap_or_else(|e| e.into_inner());
    let e = map.entry(object.start).or_insert((object.len, object.bind, 0, 0, object.chain));
    e.2 += 1;
}

/// A list that used `objects` under open locks is being submitted: those
/// whose lock is open still are counted (must be 0).
#[cfg(feature = "diagnostics")]
pub(crate) fn submitting(objects: Vec<Arc<Object>>) {
    for o in objects.iter().filter(|o| o.lock_open() && o.in_class()) {
        add(SUBMITTED_OPEN, 1);
        let first = {
            let mut map = OPEN_USES.lock().unwrap_or_else(|e| e.into_inner());
            let e = map.entry(o.start).or_insert((o.len, o.bind, 0, 0, o.chain));
            e.3 += 1;
            e.3 == 1
        };
        if first {
            tracing::debug!(
                address = format_args!("{:#x}", o.start),
                size = o.len,
                bind = format_args!("{:#x}", o.bind),
                created_by = crate::writers::chain_text(&o.chain),
                "buffer objects: a list that uses an object was submitted while a write lock on it was open (said once \
                 per object; counted)"
            );
        }
    }
}

// ----- The check -----

/// Diagnostics builds: whether each object's title bytes change only at its events: each is hashed at its
/// creation, its uploads and the closes before its first use, and up to 16 MiB a frame hashed again where no
/// write lock is open; a difference is a write with no event.
#[cfg(feature = "diagnostics")]
pub(crate) mod check {
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::{Arc, Mutex};

    use super::{CHANGED, CHECK_BYTES, CHECKS, Object, UNREADABLE, add, objects};

    /// Title bytes hashed again per frame, at most.
    const PER_FRAME: usize = 16 << 20;


    pub(crate) fn hash(bytes: &[u8]) -> u64 {
        let h = blake3::hash(bytes);
        let mut first = [0u8; 8];
        first.copy_from_slice(&h.as_bytes()[..8]);
        u64::from_le_bytes(first)
    }

    /// The hash of `object`'s title bytes now; `None` if a page of them
    /// cannot be read.
    fn read(object: &Object) -> Option<u64> {
        thread_local! {
            static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        SCRATCH.with(|s| {
            let mut s = s.borrow_mut();
            s.clear();
            s.resize(object.len, 0);
            crate::finals::reading(crate::finals::Reader::Check);
            if !crate::host::read_title(object.start as *const u8, &mut s) {
                return None;
            }
            add(CHECK_BYTES, object.len as u64);
            Some(hash(&s))
        })
    }

    /// `object`'s title bytes are as its last event left them: hashed now.
    pub(crate) fn now(object: &Object) {
        let events = object.events.load(Relaxed);
        let sum = read(object);
        if sum.is_none() {
            add(UNREADABLE, 1);
        }
        *object.check.lock().unwrap_or_else(|e| e.into_inner()) = Some((events, sum));
    }

    /// `bytes`, read from `object`'s title memory just now, went up.
    pub(crate) fn sent(object: &Object, bytes: &[u8]) {
        let events = object.events.load(Relaxed);
        *object.check.lock().unwrap_or_else(|e| e.into_inner()) = Some((events, Some(hash(bytes))));
    }

    /// Where the sweep goes on from, and the frame it last ran in.
    static CURSOR: Mutex<(usize, u64)> = Mutex::new((0, u64::MAX));

    /// Once a frame (called at each submission): up to [`PER_FRAME`] bytes
    /// of objects with no write lock open hashed again, in address order
    /// from where the last sweep stopped, and held against the hash of
    /// their last event. A lock opened or an event made while hashing
    /// leaves the object unjudged.
    pub(crate) fn sweep() {
        let frame = crate::frame::current();
        let from = {
            let mut c = CURSOR.lock().unwrap_or_else(|e| e.into_inner());
            if c.1 == frame {
                return;
            }
            c.1 = frame;
            c.0
        };
        // The ring members the GPU owns in the write-combined heap, by the
        // same rule.
        crate::wcheap::check::sweep();
        let mut todo: Vec<Arc<Object>> = Vec::new();
        let mut bytes = 0usize;
        let mut next = 0usize;
        {
            let table = objects();
            for (&start, o) in table.map.range(from..).chain(table.map.range(..from)) {
                if bytes >= PER_FRAME {
                    next = start;
                    break;
                }
                if !o.in_class() || o.lock_open() {
                    continue;
                }
                bytes += o.len;
                todo.push(o.clone());
            }
        }
        CURSOR.lock().unwrap_or_else(|e| e.into_inner()).0 = next;
        for o in todo {
            let before = o.events.load(Relaxed);
            let Some((at, Some(kept))) = *o.check.lock().unwrap_or_else(|e| e.into_inner()) else {
                continue;
            };
            if at != before || o.lock_open() {
                continue;
            }
            let now = read(&o);
            add(CHECKS, 1);
            // The lock state read again after hashing.
            if o.events.load(Relaxed) != before || o.lock_open() || !o.in_class() {
                continue;
            }
            match now {
                Some(now) if now != kept => changed(&o),
                _ => {}
            }
        }
    }

    /// `object`'s title bytes changed with no event: counted, said once
    /// per creation chain.
    fn changed(object: &Object) {
        add(CHANGED, 1);
        static SAID: Mutex<Vec<[u64; crate::writers::DEPTH]>> = Mutex::new(Vec::new());
        let first = {
            let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
            let first = !said.contains(&object.chain);
            if first {
                said.push(object.chain);
            }
            first
        };
        // Taken again: what it holds now is the next judge.
        now(object);
        if first {
            tracing::warn!(
                address = format_args!("{:#x}", object.start),
                size = object.len,
                bind = format_args!("{:#x}", object.bind),
                mem_flags = format_args!("{:#x}", object.mem_flags),
                heap = ?object.heap,
                created_by = crate::writers::chain_text(&object.chain),
                "buffer objects: an object's title bytes changed with no event of the title's (a write with no lock; \
                 said once per creation chain; counted)"
            );
        }
    }
}

// ----- The report -----

/// The frame lines (diagnostics; `crate::wcheap::report`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    use std::sync::Mutex;
    static LAST: Mutex<[u64; N]> = Mutex::new([0; N]);
    let ever: [u64; N] = std::array::from_fn(|i| EVER[i].load(Relaxed));
    let d: [u64; N] = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let d = std::array::from_fn(|i| ever[i] - last[i]);
        *last = ever;
        d
    };
    let per = |i: usize| d[i] as f64 / frames;
    let mb = |i: usize| d[i] as f64 / 1e6 / frames;
    let (alive, alive_bytes, left, left_bytes, used) = {
        let table = objects();
        let mut v = (0u64, 0u64, 0u64, 0u64, 0u64);
        for o in table.map.values() {
            if o.in_class() {
                v.0 += 1;
                v.1 += o.len as u64;
                v.4 += u64::from(o.used.load(Relaxed));
            } else {
                v.2 += 1;
                v.3 += o.len as u64;
            }
        }
        v
    };
    let [copies, copy_bytes] = crate::shadow::uploaded_copies();
    tracing::debug!(
        "  buffer objects: now {alive} in the class ({:.1} MB), {used} of them used, {copies} \
         copies holding {:.1} MB of the card's memory (each on 64 KiB); {left} registered that left the class ({:.1} \
         MB); per frame created in the write-combined heap {:.1} ({:.2} MB), in the coherent heap {:.1} ({:.2} MB); \
         registered by the API's creation {:.1}, at the creation's return {:.1}; candidates left out: a GPU-write bind \
         {:.1}, the readback mark {:.1}, memory elsewhere {:.1}, readback objects (the GPU's) {:.1}; released {:.1}; since \
         the start {} objects let go at a creation over them (release not seen; expected 0), {} other buffers registered over an object (expected 0)",
        alive_bytes as f64 / 1e6,
        copy_bytes as f64 / 1e6,
        left_bytes as f64 / 1e6,
        per(CREATED + Heap::WcHeap as usize),
        mb(CREATED_BYTES + Heap::WcHeap as usize),
        per(CREATED + Heap::Coherent as usize),
        mb(CREATED_BYTES + Heap::Coherent as usize),
        per(BY_API),
        per(AT_RETURN),
        per(OUT + Out::GpuWrite as usize),
        per(OUT + Out::Readback as usize),
        per(OUT + Out::Elsewhere as usize),
        per(OUT + Out::ReadbackObject as usize),
        per(RELEASED),
        ever[STALE],
        ever[OVERLAID],
    );
    let (borrowed, borrowed_bytes) = {
        let table = objects();
        table.map.values().filter(|o| o.borrowed).fold((0u64, 0u64), |(n, b), o| (n + 1, b + o.len as u64))
    };
    let outs: Vec<String> = (0..OUTS)
        .map(|i| format!("{} {:.2} ({} since the start)", OUT_WORDS[i], per(BORROWED_OUT + i), ever[BORROWED_OUT + i]))
        .collect();
    tracing::debug!(
        "  buffer objects on borrowed memory (a creation's memory field set by its caller, in the two heaps): now \
         {borrowed} registered ({:.3} MB); per frame in the class in the write-combined heap {:.2} ({:.3} MB), in the \
         coherent heap {:.2} ({:.3} MB), since the start {}; left out: {}; released {:.2} ({} since the start)",
        borrowed_bytes as f64 / 1e6,
        per(BORROWED_IN + Heap::WcHeap as usize),
        mb(BORROWED_IN_BYTES + Heap::WcHeap as usize),
        per(BORROWED_IN + Heap::Coherent as usize),
        mb(BORROWED_IN_BYTES + Heap::Coherent as usize),
        ever[BORROWED_IN] + ever[BORROWED_IN + 1],
        outs.join(", "),
        per(BORROWED_RELEASED),
        ever[BORROWED_RELEASED],
    );
    tracing::debug!(
        "  buffer objects per frame, uploads from title memory: first uses {:.1} ({:.2} MB), at a write lock's close \
         {:.1} ({:.2} MB); closes before the first use (nothing sent) {:.1}; write locks opened {:.1}, closes with no \
         lock seen open {:.1}; uploads with no upload memory {:.1}; upload arenas made {:.2} ({:.2} MB), uploads with \
         a buffer of their own {:.2} ({:.2} MB); since the start {} first uses, {} closes sent up; sent at the \
         submission of a list that used the object under an open lock {:.1} ({:.2} MB)",
        per(FIRST_USES),
        mb(FIRST_BYTES),
        per(CLOSES),
        mb(CLOSE_BYTES),
        per(CLOSES_BEFORE_USE),
        per(LOCKS),
        per(CLOSES_UNSEEN),
        per(NO_UPLOAD),
        per(ARENAS),
        mb(ARENA_BYTES),
        per(OWN_UPLOADS),
        mb(OWN_UPLOAD_BYTES),
        ever[FIRST_USES],
        ever[CLOSES],
        per(AT_SUBMIT),
        mb(AT_SUBMIT_BYTES),
    );
    let leaves: Vec<String> = (0..LEAVES)
        .map(|i| format!("{} {:.2} ({} since the start)", LEAVE_WORDS[i], per(LEFT + i), ever[LEFT + i]))
        .collect();
    tracing::debug!(
        "  buffer objects that left the class, per frame by reason (expected 0): {}; objects' copies \
         in the by-address directory when a program that stores by address was recorded (not taken as a write) {:.1} \
         ({} since the start)",
        leaves.join(", "),
        per(DIRECTORY),
        ever[DIRECTORY],
    );
    let misses: Vec<String> = (0..MISSES)
        .map(|i| format!("{} {:.1} ({} since the start)", MISS_WORDS[i], per(MISS + i), ever[MISS + i]))
        .collect();
    let by: Vec<String> = {
        let missed = MISSED.lock().unwrap_or_else(|e| e.into_inner());
        let mut rows: Vec<(&'static std::panic::Location<'static>, [u64; MISSES])> = missed.clone();
        rows.sort_by_key(|r| std::cmp::Reverse(r.1.iter().sum::<u64>()));
        rows.iter()
            .take(12)
            .map(|(at, n)| format!("{at} {}/{}", n[0], n[1]))
            .collect()
    };
    tracing::debug!(
        "  buffer objects, the miss count (asks in the two heaps that found no registered object) per frame: {}; by who \
         asked since the start (crossing/unknown): {}",
        misses.join(", "),
        if by.is_empty() { "none".to_owned() } else { by.join(", ") },
    );
    seen::report();
    let objects: Vec<String> = {
        let map = OPEN_USES.lock().unwrap_or_else(|e| e.into_inner());
        let mut rows: Vec<(usize, &(usize, u16, u64, u64, [u64; crate::writers::DEPTH]))> =
            map.iter().map(|(&s, v)| (s, v)).collect();
        rows.sort_by_key(|r| std::cmp::Reverse((r.1.3, r.1.2)));
        rows.iter()
            .take(10)
            .map(|(s, v)| {
                format!(
                    "{s:#x} {} bytes bind {:#x}: {} lists, {} submitted open, created by {}",
                    v.0,
                    v.1,
                    v.2,
                    v.3,
                    crate::writers::chain_text(&v.4)
                )
            })
            .collect()
    };
    tracing::debug!(
        "  buffer objects, the open-lock count: lists recorded using an object while a write lock on it was open, per \
         frame {:.2}, since the start {}; of them submitted with it still open since the start {} (their objects go up at that submission); by \
         object: {}",
        per(USES_OPEN),
        ever[USES_OPEN],
        ever[SUBMITTED_OPEN],
        if objects.is_empty() { "none".to_owned() } else { objects.join("; ") },
    );
    rings::report();
    tracing::debug!(
        "  buffer objects checked per frame: {:.0} objects hashed again ({:.1} MB \
         read for hashes in all); since the start {} objects whose title bytes changed with no event (expected 0), \
         {} hashes not taken (bytes not readable)",
        per(CHECKS),
        mb(CHECK_BYTES),
        ever[CHANGED],
        ever[UNREADABLE],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_obj(start: usize, len: usize, heap: Heap, borrowed: bool) -> Arc<Object> {
        Object::new(start, len, 0, 0, heap, false, borrowed)
    }

    #[test]
    fn object_index_per_heap_bounds_and_queries_match_reference() {
        let idx = ObjectIndex::new();
        let mut reference: BTreeMap<usize, Arc<Object>> = BTreeMap::new();

        let check = |idx: &ObjectIndex, reference: &BTreeMap<usize, Arc<Object>>| {
            let probes = [
                (0x1000usize, 0x100usize),
                (0x2000, 0),
                (0x2000, 0x1000),
                (0x2800, 0x0800),
                (0x2800, 0x0801),
                (0x3000, 0x1000),
                (0x4000, 0x1000), // gap between WC and Coherent
                (0x6000, 0x1000),
                (0x6800, 0x1000),
                (0x7000, 0x1000),
                (0x8000, 0x1000),
                (0x9000, 0x1000),
            ];
            for &(at, len) in &probes {
                let end = at.saturating_add(len.max(1));
                let ref_at = reference.get(&at).map(Arc::as_ptr);
                let ref_holding = reference
                    .range(..=at)
                    .next_back()
                    .map(|(_, o)| o)
                    .filter(|o| at < o.start.saturating_add(o.len))
                    .map(Arc::as_ptr);
                let ref_in_one = reference
                    .range(..=at)
                    .next_back()
                    .map(|(_, o)| o)
                    .is_some_and(|o| {
                        let o_end = o.start.saturating_add(o.len);
                        at < o_end && o.in_class() && end <= o_end
                    });
                let ref_meets = meeting(reference, at, end).next().is_some();

                assert_eq!(idx.at(at).as_ref().map(Arc::as_ptr), ref_at, "at({at:#x})");
                assert_eq!(idx.holding(at).as_ref().map(Arc::as_ptr), ref_holding, "holding({at:#x})");
                assert_eq!(idx.in_one(at, len), ref_in_one, "in_one({at:#x}, {len:#x})");
                assert_eq!(idx.meets(at, len), ref_meets, "meets({at:#x}, {len:#x})");
            }
            // Verify internal bounds mirror the map exactly.
            let t = idx.read();
            for heap in [Heap::WcHeap, Heap::Coherent] {
                let mut count = 0usize;
                let mut min = usize::MAX;
                let mut max = 0usize;
                for o in reference.values().filter(|o| o.heap == heap) {
                    count += 1;
                    min = min.min(o.start);
                    max = max.max(o.start.saturating_add(o.len));
                }
                let h = t.heaps[heap as usize];
                assert_eq!((h.count, h.min, h.max), (count, min, max), "bounds for {heap:?}");
            }
        };

        // 1. Empty table.
        check(&idx, &reference);
        assert!(idx.remove_key(0x2000, false).is_none());
        assert!(idx.allocated_over(0x2000, 0x1000).is_empty());

        // 2. Insert WC and Coherent objects with a gap [0x4000, 0x6000) between them.
        let wc1 = make_obj(0x2000, 0x1000, Heap::WcHeap, false);
        let wc2 = make_obj(0x3000, 0x1000, Heap::WcHeap, true);
        let coh1 = make_obj(0x6000, 0x1000, Heap::Coherent, false);
        let coh2 = make_obj(0x8000, 0x1000, Heap::Coherent, false);

        assert!(idx.insert_replacing(&wc1).is_empty());
        reference.insert(wc1.start, wc1.clone());
        // Re-inserting the exact same Arc must not double-count.
        assert!(idx.insert_replacing(&wc1).is_empty());
        check(&idx, &reference);

        // Borrowed insert rejects overlap, succeeds when disjoint.
        let wc_overlap = make_obj(0x2800, 0x1000, Heap::WcHeap, true);
        assert!(!idx.insert_borrowed(&wc_overlap));
        assert!(idx.insert_borrowed(&wc2));
        reference.insert(wc2.start, wc2.clone());

        assert!(idx.insert_replacing(&coh1).is_empty());
        assert!(idx.insert_replacing(&coh2).is_empty());
        reference.insert(coh1.start, coh1.clone());
        reference.insert(coh2.start, coh2.clone());
        check(&idx, &reference);

        // Inter-heap gap [0x4000, 0x6000) must be rejected lock-free by fast bounds.
        assert!(!idx.may_meet(0x4000, 0x5000));
        assert!(!idx.may_hold_addr(0x4500));
        assert!(!idx.may_hold_key(0x4500));
        assert!(!idx.may_contain(0x4000, 0x5000));

        // 3. Wrong borrowed flag must not remove the entry.
        assert!(idx.remove_key(wc2.start, false).is_none());
        assert!(idx.remove_key(wc1.start, true).is_none());
        assert!(idx.remove_key(wc2.start, true).is_some());
        reference.remove(&wc2.start);
        check(&idx, &reference);

        // 4. Zero-length object replaced by a different Arc on the other heap keeps bounds exact.
        let zero = make_obj(0x7000, 0, Heap::WcHeap, false);
        assert!(idx.insert_replacing(&zero).is_empty());
        reference.insert(zero.start, zero.clone());
        check(&idx, &reference);
        assert!(idx.at(0x7000).is_some());
        let repl = make_obj(0x7000, 0x400, Heap::Coherent, false);
        assert!(idx.insert_replacing(&repl).is_empty());
        reference.insert(repl.start, repl.clone());
        check(&idx, &reference);

        // 5. leave_over marks multiple objects left without losing registry entries.
        idx.leave_over(0x6000, 0x2500, Leave::CopyDest);
        assert!(!coh1.in_class());
        assert!(!repl.in_class());
        assert!(!coh2.in_class());
        assert!(wc1.in_class());
        check(&idx, &reference);

        // 6. allocated_over removes overlapping entries and recomputes bounds.
        let gone = idx.allocated_over(0x6000, 0x2500);
        assert_eq!(gone.len(), 3);
        reference.remove(&coh1.start);
        reference.remove(&repl.start);
        reference.remove(&coh2.start);
        check(&idx, &reference);

        // 7. Removing last WC object resets WC bounds to empty.
        assert!(idx.remove_key(wc1.start, false).is_some());
        reference.remove(&wc1.start);
        check(&idx, &reference);
    }

    #[test]
    fn object_index_concurrent_seqlock_and_release_stress() {
        use std::sync::Barrier;

        const READERS: usize = 4;
        const ITERS: usize = 2_000;
        let idx = ObjectIndex::new();
        let perm_wc = make_obj(0x1000_0000, 0x10_0000, Heap::WcHeap, false);
        let perm_coh = make_obj(0x6000_0000, 0x10_0000, Heap::Coherent, false);
        idx.insert_replacing(&perm_wc);
        idx.insert_replacing(&perm_coh);

        let done = AtomicBool::new(false);
        let start = Barrier::new(READERS + 1);
        let (idx_ref, done_ref, start_ref) = (&idx, &done, &start);

        std::thread::scope(|s| {
            for r in 0..READERS {
                s.spawn(move || {
                    start_ref.wait();
                    let mut n = 0usize;
                    while !done_ref.load(Acquire) || n < 64 {
                        // Permanent sentinels in both heaps must stay visible.
                        assert!(idx_ref.in_one(0x1000_1000, 0x1000));
                        assert!(idx_ref.in_one(0x6000_1000, 0x1000));
                        assert!(idx_ref.meets(0x1000_0000, 0x100));
                        // Gap between heaps and addresses above both must never match.
                        assert!(!idx_ref.meets(0x4000_0000, 0x1000));
                        assert!(!idx_ref.in_one(0x4000_0000, 0x1000));
                        assert!(idx_ref.holding(0x9000_0000).is_none());
                        // Non-class release misses stay fast and return None.
                        assert!(idx_ref.remove_key(0x4000_0000 + ((n + r) & 0xFF) * 0x100, false).is_none());
                        n += 1;
                    }
                });
            }
            s.spawn(move || {
                start_ref.wait();
                for step in 0..ITERS {
                    let slot = step & 31;
                    let base = 0x2000_0000 + slot * 0x1_0000;
                    if idx_ref.remove_key(base, false).is_none() {
                        let obj = make_obj(base, 0x4000, Heap::WcHeap, false);
                        idx_ref.insert_replacing(&obj);
                    }
                }
                done_ref.store(true, Release);
            });
        });
    }

    #[test]
    fn object_index_concurrent_min_max_removal_cross_heap_replace_and_rescan_rate() {
        use std::sync::Barrier;

        const READERS: usize = 4;
        const ITERS: usize = 1_500;
        let idx = ObjectIndex::new();

        // Stationary interior sentinels in both heaps that are never removed.
        let sent_wc = make_obj(0x2000_0000, 0x10_0000, Heap::WcHeap, false);
        let sent_coh = make_obj(0x6000_0000, 0x10_0000, Heap::Coherent, false);
        idx.insert_replacing(&sent_wc);
        idx.insert_replacing(&sent_coh);

        let done = AtomicBool::new(false);
        let start = Barrier::new(READERS + 1);
        let (idx_ref, done_ref, start_ref) = (&idx, &done, &start);

        std::thread::scope(|s| {
            for _ in 0..READERS {
                s.spawn(move || {
                    start_ref.wait();
                    let mut checks = 0u64;
                    while !done_ref.load(Acquire) || checks < 64 {
                        // Stationary sentinels must ALWAYS be found by `in_one`.
                        assert!(idx_ref.in_one(0x2000_1000, 0x2000));
                        assert!(idx_ref.in_one(0x6000_1000, 0x2000));
                        // Any consistent snapshot must cover both stationary sentinels and stay well-formed.
                        if let Some([wc, coh]) = idx_ref.fast.snapshot() {
                            assert!(wc.count >= 1 && wc.min <= 0x2000_0000 && wc.max >= 0x2010_0000);
                            assert!(coh.count >= 1 && coh.min <= 0x6000_0000 && coh.max >= 0x6010_0000);
                        }
                        // Addresses below all possible min objects and above all max objects stay false.
                        assert!(!idx_ref.in_one(0x0100_0000, 0x1000));
                        assert!(!idx_ref.in_one(0x9000_0000, 0x1000));
                        checks += 1;
                    }
                });
            }

            s.spawn(move || {
                start_ref.wait();
                for step in 0..ITERS {
                    // 1. Insert & remove the CURRENT min and max objects of BOTH heaps.
                    let wc_min = make_obj(0x1000_0000, 0x1_0000, Heap::WcHeap, false);
                    let wc_max = make_obj(0x3000_0000, 0x1_0000, Heap::WcHeap, false);
                    let coh_min = make_obj(0x5000_0000, 0x1_0000, Heap::Coherent, false);
                    let coh_max = make_obj(0x7000_0000, 0x1_0000, Heap::Coherent, false);
                    idx_ref.insert_replacing(&wc_min);
                    idx_ref.insert_replacing(&wc_max);
                    idx_ref.insert_replacing(&coh_min);
                    idx_ref.insert_replacing(&coh_max);
                    assert!(idx_ref.remove_key(wc_min.start, false).is_some());
                    assert!(idx_ref.remove_key(wc_max.start, false).is_some());
                    assert!(idx_ref.remove_key(coh_min.start, false).is_some());
                    assert!(idx_ref.remove_key(coh_max.start, false).is_some());

                    // 2. Replacement spanning BOTH heaps simultaneously:
                    // place adjacent WcHeap + Coherent objects near 0x4000_0000 and replace/evict both together.
                    let cross_wc = make_obj(0x3F00_0000, 0x1_0000, Heap::WcHeap, false);
                    let cross_coh = make_obj(0x3F01_0000, 0x1_0000, Heap::Coherent, false);
                    idx_ref.insert_replacing(&cross_wc);
                    idx_ref.insert_replacing(&cross_coh);
                    if step & 1 == 0 {
                        let repl = make_obj(0x3F00_0000, 0x2_0000, Heap::WcHeap, false);
                        let stale = idx_ref.insert_replacing(&repl);
                        assert_eq!(stale.len(), 2);
                        assert!(idx_ref.remove_key(repl.start, false).is_some());
                    } else {
                        let gone = idx_ref.allocated_over(0x3F00_0000, 0x2_0000);
                        assert_eq!(gone.len(), 2);
                    }
                }
                done_ref.store(true, Release);
            });
        });

        // Verify final published bounds match exact map contents.
        let snap = idx.fast.snapshot().unwrap();
        assert_eq!((snap[0].count, snap[0].min, snap[0].max), (1, 0x2000_0000, 0x2010_0000));
        assert_eq!((snap[1].count, snap[1].min, snap[1].max), (1, 0x6000_0000, 0x6010_0000));

        // Measure boundary-rescan frequency over realistic interior+boundary churn (512 objects, 2,000 mutations).
        let churn = ObjectIndex::new();
        for i in 0..256usize {
            churn.insert_replacing(&make_obj(0x2_0000_0000 + i * 0x2_0000, 0x1_0000, Heap::WcHeap, false));
            churn.insert_replacing(&make_obj(0x6_0000_0000 + i * 0x2_0000, 0x1_0000, Heap::Coherent, false));
        }
        assert_eq!(churn.read().boundary_rescans, 0, "disjoint inserts perform 0 rescans");
        let mut seed = 0x517C_C1B7_2722_0A95u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        const MUTATIONS: usize = 2_000;
        for _ in 0..MUTATIONS {
            let slot = (next() % 256) as usize;
            let heap = if next() & 1 == 0 { Heap::WcHeap } else { Heap::Coherent };
            let base = if heap == Heap::WcHeap { 0x2_0000_0000 } else { 0x6_0000_0000 } + slot * 0x2_0000;
            if churn.remove_key(base, false).is_none() {
                churn.insert_replacing(&make_obj(base, 0x1_0000, heap, false));
            }
        }
        let rescans = churn.read().boundary_rescans;
        // Expected rate <= 2/256 (~0.8%) of removals, i.e. well under 2% of total mutations.
        assert!(
            rescans * 50 < MUTATIONS,
            "boundary rescan frequency too high: {rescans} rescans in {MUTATIONS} mutations"
        );
    }

    #[test]
    fn objects_fast_seqlock_litmus_never_accepts_mixed_generation() {
        use std::sync::Barrier;

        let fast = ObjectsFast::new();

        // Helper encoding generation `g` across all 7 payload fields (6 bounds + version).
        let publish_gen = |f: &ObjectsFast, g: usize| {
            let mut table = ObjectsTable::new();
            table.heaps = [
                HeapBounds {
                    count: g,
                    min: g << 12,
                    max: (g << 12) + 0x1000,
                },
                HeapBounds {
                    count: g + 1,
                    min: 0x8000_0000usize.wrapping_add(g << 12),
                    max: 0x8000_1000usize.wrapping_add(g << 12),
                },
            ];
            table.version = (g as u64).wrapping_mul(3) + 1;
            f.publish(&table);
        };

        // 1. Deterministic odd-sequence rejection litmus: an in-progress publish
        //    (odd seq) must always yield `None`, and completion restores `Some`.
        publish_gen(&fast, 1);
        assert!(fast.snapshot().is_some());
        let even_seq = fast.seq.load(Acquire);
        assert_eq!(even_seq & 1, 0);
        fast.seq.store(even_seq + 1, Release);
        assert!(fast.snapshot().is_none(), "odd seq must never yield a snapshot");
        fast.seq.store(even_seq, Release);
        let [wc, coh] = fast.snapshot().expect("even seq must yield snapshot");
        assert_eq!((wc.count, coh.count), (1, 2));

        // 2. Concurrent multi-reader generation-coherence litmus: every accepted
        //    snapshot must agree across all 6 fields on a single generation `g`
        //    and advance monotonically per reader.
        const READERS: usize = 4;
        const GENS: usize = 10_000;
        let done = AtomicBool::new(false);
        let start = Barrier::new(READERS + 1);
        let (fast_ref, done_ref, start_ref) = (&fast, &done, &start);

        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for _ in 0..READERS {
                handles.push(s.spawn(move || {
                    start_ref.wait();
                    let mut accepted = 0u64;
                    let mut last_g = 0usize;
                    while !done_ref.load(Acquire) || accepted == 0 {
                        if let Some(([wc, coh], version)) = fast_ref.snapshot_with_version() {
                            let g = wc.count;
                            assert!(
                                g >= last_g,
                                "non-monotonic generation observed: {g} < {last_g}"
                            );
                            assert_eq!(
                                (wc.min, wc.max, coh.count, coh.min, coh.max, version),
                                (
                                    g << 12,
                                    (g << 12) + 0x1000,
                                    g + 1,
                                    0x8000_0000usize.wrapping_add(g << 12),
                                    0x8000_1000usize.wrapping_add(g << 12),
                                    (g as u64).wrapping_mul(3) + 1,
                                ),
                                "torn/mixed seqlock snapshot across fields for gen={g}: wc={wc:?} coh={coh:?} ver={version}"
                            );
                            last_g = g;
                            accepted += 1;
                        }
                    }
                    accepted
                }));
            }
            s.spawn(move || {
                start_ref.wait();
                for g in 2..=GENS {
                    publish_gen(fast_ref, g);
                }
                done_ref.store(true, Release);
            });
            for h in handles {
                assert!(h.join().unwrap() > 0);
            }
        });
    }

    #[test]
    #[ignore = "benchmark"]
    fn benchmark_object_index_vs_rwlock() {
        use std::time::Instant;

        let idx = ObjectIndex::new();
        let old: RwLock<BTreeMap<usize, Arc<Object>>> = RwLock::new(BTreeMap::new());
        for i in 0..256usize {
            let wc = make_obj(0x2_0000_0000 + i * 0x20_0000, 0x10_0000, Heap::WcHeap, false);
            let coh = make_obj(0x6_0000_0000 + i * 0x20_0000, 0x10_0000, Heap::Coherent, false);
            idx.insert_replacing(&wc);
            idx.insert_replacing(&coh);
            let mut g = old.write().unwrap();
            g.insert(wc.start, wc);
            g.insert(coh.start, coh);
        }

        // Typical graphics-heap / alias-pool / streaming-arena write/copy probes outside WC & coherent.
        let probes = [
            (0x1_1000_0000usize, 0x1000usize),
            (0x4_2000_0000usize, 0x4000usize),
            (0x8_3000_0000usize, 0x1000usize),
            (0x9_4000_0000usize, 0x2000usize),
        ];
        let threads = 8usize;
        let iters = 1_000_000usize;

        let t0 = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let mut hits = 0usize;
                    for i in 0..iters {
                        let (at, len) = probes[i & 3];
                        let ok = meeting(&old.read().unwrap(), at, at.saturating_add(len)).next().is_some();
                        hits += usize::from(ok);
                    }
                    std::hint::black_box(hits);
                });
            }
        });
        let old_dt = t0.elapsed();

        let t1 = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let mut hits = 0usize;
                    for i in 0..iters {
                        let (at, len) = probes[i & 3];
                        hits += usize::from(idx.meets(at, len));
                    }
                    std::hint::black_box(hits);
                });
            }
        });
        let new_dt = t1.elapsed();

        eprintln!(
            "8T x {iters} bufobj probes (512 objects across WC+Coherent): old(RwLock+BTreeMap)={:.2} ms -> new(ObjectIndex seqlock)={:.2} ms, speedup={:.2}x",
            old_dt.as_secs_f64() * 1e3,
            new_dt.as_secs_f64() * 1e3,
            old_dt.as_secs_f64() / new_dt.as_secs_f64(),
        );
    }

    #[test]
    fn objects_table_reuses_meeting_scratch_for_removals_and_replacements() {
        let mut table = ObjectsTable::new();
        let first = make_obj(0x1000, 0x1000, Heap::WcHeap, false);
        assert!(table.insert_if_disjoint(&first));

        let removed = table.remove_meeting(0x1000, 0x2000);
        assert_eq!(removed.len(), 1);
        let capacity = table.meeting_scratch.capacity();
        assert!(capacity > 0);
        drop(removed);

        let second = make_obj(0x3000, 0x1000, Heap::WcHeap, false);
        assert!(table.insert_if_disjoint(&second));
        let replacement = make_obj(0x3000, 0x1000, Heap::WcHeap, false);
        let (stale, changed) = table.insert_replacing(&replacement);
        assert!(changed);
        assert_eq!(stale.len(), 1);
        assert!(table.meeting_scratch.capacity() >= capacity);
        assert!(Arc::ptr_eq(table.map.get(&0x3000).unwrap(), &replacement));
    }

    #[test]
    fn active_open_locks_tracks_open_close_left_and_drop_without_drift() {
        static TEST_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let baseline = active_open_locks();

        let a = make_obj(0x10_0000, 0x1000, Heap::WcHeap, false);
        let b = make_obj(0x20_0000, 0x1000, Heap::Coherent, false);

        // Nested opens on `a`, single open on `b`.
        lock_opened(&a);
        assert!(any_lock_open());
        assert_eq!(active_open_locks(), baseline + 1);
        lock_opened(&a);
        assert_eq!(active_open_locks(), baseline + 2);
        lock_opened(&b);
        assert_eq!(active_open_locks(), baseline + 3);

        // Normal close decrements 1:1.
        assert!(lock_closing(&a));
        assert_eq!(active_open_locks(), baseline + 2);
        assert!(a.lock_open());
        assert!(lock_closing(&a));
        assert_eq!(active_open_locks(), baseline + 1);
        assert!(!a.lock_open());

        // Unseen close returns false and must NOT decrement `ACTIVE_OPEN_LOCKS`.
        assert!(!lock_closing(&a));
        assert_eq!(active_open_locks(), baseline + 1);

        // Object `b` leaves the class while locked, then closes via `lock_closing_left`.
        b.leave(Leave::ReadLock);
        assert!(b.lock_open());
        assert!(lock_closing_left(&b));
        assert!(!b.lock_open());
        assert_eq!(active_open_locks(), baseline);
        // Second `lock_closing_left` is a no-op and must not underflow.
        assert!(!lock_closing_left(&b));
        assert_eq!(active_open_locks(), baseline);

        // Dropping an object that still has leaked open locks must drain `ACTIVE_OPEN_LOCKS`.
        {
            let leaked = make_obj(0x30_0000, 0x1000, Heap::WcHeap, false);
            lock_opened(&leaked);
            lock_opened(&leaked);
            assert_eq!(active_open_locks(), baseline + 2);
        }
        assert_eq!(active_open_locks(), baseline);
    }

    #[test]
    fn object_index_lazy_snapshot_coalesces_writes_and_weak_never_delays_drop() {
        use std::sync::Barrier;

        let idx = ObjectIndex::new();
        // Batch of 64 inserts with no intervening reads performs 0 snapshot builds.
        for i in 0..64usize {
            let obj = make_obj(0x2_0000_0000 + i * 0x2_0000, 0x1_0000, Heap::WcHeap, i & 1 != 0);
            assert!(idx.insert_replacing(&obj).is_empty());
        }
        assert_eq!(idx.read().snapshot_builds, 0);

        // First in-span query builds the SoA snapshot once.
        assert!(idx.meets(0x2_0000_0000, 0x1000));
        assert!(!idx.meets(0x2_0001_0000, 0x1000)); // interior gap inside WC span
        assert_eq!(idx.read().snapshot_builds, 1);

        // 8 threads populate their TLS caches and query lock-free with 0 rebuilds.
        std::thread::scope(|s| {
            for r in 0..8usize {
                let idx_ref = &idx;
                s.spawn(move || {
                    for i in 0..64usize {
                        let slot = (i + r) & 63;
                        let base = 0x2_0000_0000 + slot * 0x2_0000;
                        assert!(idx_ref.meets(base, 0x100));
                        assert!(idx_ref.in_one(base + 0x100, 0x400));
                        let held = idx_ref.holding(base + 0x8000).expect("holding hit");
                        assert_eq!(held.start, base);
                        assert!(Arc::ptr_eq(&held, &idx_ref.at(base).expect("at hit")));
                        assert!(idx_ref.holding(base + 0x1_0000).is_none());
                        assert!(!idx_ref.meets(base + 0x1_0000, 0x1000));
                    }
                });
            }
        });
        assert_eq!(idx.read().snapshot_builds, 1);

        // Verify a stale TLS snapshot on an idle thread NEVER keeps a released Object alive.
        let target_base = 0x2_0000_0000usize;
        let weak = Arc::downgrade(&idx.at(target_base).expect("target present"));
        let cached = Barrier::new(2);
        let release_done = Barrier::new(2);
        let (idx_ref, cached_ref, release_done_ref) = (&idx, &cached, &release_done);
        std::thread::scope(|s| {
            // Worker populates its TLS snapshot holding a `Weak<Object>`, then waits
            // without refreshing while the main thread removes & drops `target_base`.
            s.spawn(move || {
                assert!(idx_ref.holding(target_base + 0x100).is_some());
                cached_ref.wait();
                release_done_ref.wait();
                // After removal is published, worker sees None on its next query.
                assert!(idx_ref.holding(target_base + 0x100).is_none());
                assert!(idx_ref.at(target_base).is_none());
                assert!(!idx_ref.meets(target_base, 0x1000));
            });
            cached_ref.wait();
            let gone = idx_ref.remove_key(target_base, false).expect("removed target");
            drop(gone);
            assert!(
                weak.upgrade().is_none(),
                "TLS BufObjSnap Weak reference must never delay Object::drop"
            );
            release_done_ref.wait();
        });
        assert_eq!(idx.read().snapshot_builds, 2);
    }

    #[test]
    fn object_index_8_thread_in_span_read_write_leave_stress() {
        use std::sync::Barrier;

        const READERS: usize = 8;
        const ITERS: usize = 2_000;
        let idx = ObjectIndex::new();

        // Stationary boundary sentinels in both heaps so all dynamic slots sit strictly
        // inside live `[wc_min, wc_max)` / `[coh_min, coh_max)` spans.
        let wc_lo = make_obj(0x1000_0000, 0x1_0000, Heap::WcHeap, false);
        let wc_hi = make_obj(0x3000_0000, 0x1_0000, Heap::WcHeap, false);
        let coh_lo = make_obj(0x5000_0000, 0x1_0000, Heap::Coherent, false);
        let coh_hi = make_obj(0x7000_0000, 0x1_0000, Heap::Coherent, false);
        for o in [&wc_lo, &wc_hi, &coh_lo, &coh_hi] {
            idx.insert_replacing(o);
        }

        let done = AtomicBool::new(false);
        let start = Barrier::new(READERS + 1);
        let (idx_ref, done_ref, start_ref) = (&idx, &done, &start);

        std::thread::scope(|s| {
            for r in 0..READERS {
                s.spawn(move || {
                    start_ref.wait();
                    let mut n = 0usize;
                    while !done_ref.load(Acquire) || n < 64 {
                        // Permanent sentinels stay visible and exact.
                        assert!(idx_ref.in_one(0x1000_1000, 0x2000));
                        assert!(idx_ref.in_one(0x5000_1000, 0x2000));
                        assert!(idx_ref.holding(0x3000_0800).is_some_and(|o| o.start == 0x3000_0000));
                        assert!(idx_ref.at(0x7000_0000).is_some_and(|o| o.len == 0x1_0000));
                        // Permanent interior gaps inside both heap spans stay empty.
                        assert!(!idx_ref.meets(0x1002_0000, 0x1000));
                        assert!(idx_ref.holding(0x1002_0000).is_none());
                        assert!(!idx_ref.meets(0x5002_0000, 0x1000));
                        assert!(idx_ref.at(0x5002_0000).is_none());

                        // Dynamic slots inside [0x2000_0000, 0x2040_0000) stay self-consistent.
                        let slot = (n + r) & 63;
                        let base = 0x2000_0000 + slot * 0x1_0000;
                        if let Some(o) = idx_ref.holding(base + 0x1000) {
                            assert_eq!(o.start, base);
                            assert_eq!(o.len, 0x4000);
                        }
                        // Unallocated tail [base + 0x5000, base + 0x7000) is always empty.
                        assert!(!idx_ref.meets(base + 0x5000, 0x2000));
                        assert!(!idx_ref.in_one(base + 0x5000, 0x1000));
                        // Non-matching borrowed release miss stays fast.
                        assert!(idx_ref.remove_key(base + 0x5000, true).is_none());
                        n += 1;
                    }
                });
            }

            s.spawn(move || {
                start_ref.wait();
                for step in 0..ITERS {
                    let slot = step & 63;
                    let base = 0x2000_0000 + slot * 0x1_0000;
                    if idx_ref.remove_key(base, false).is_none() {
                        let obj = make_obj(base, 0x4000, Heap::WcHeap, false);
                        idx_ref.insert_replacing(&obj);
                        if step & 7 == 0 {
                            idx_ref.leave_over(base + 0x100, 0x100, Leave::CopyDest);
                            assert!(!idx_ref.in_one(base, 0x1000));
                        }
                    }
                    // No-op leave_over on permanent interior gap must never touch sentinels.
                    idx_ref.leave_over(0x1002_0000, 0x1000, Leave::LayerWrite);
                }
                done_ref.store(true, Release);
            });
        });

        assert!(wc_lo.in_class());
        assert!(wc_hi.in_class());
        assert!(coh_lo.in_class());
        assert!(coh_hi.in_class());
    }
}
