//! The title's graphics heap as one buffer in the card's memory, fed from
//! title memory at the moments the title states a range of it written.
//!
//! Title memory stays what the title reads and writes. The heap's title
//! buffer (the title's resource over its transient pool, frame heaps and
//! pools) gets one buffer in the card's memory, which shaders bind and
//! which is the layer's only copy of it (`crate::shadow`, the fed heap).
//! Its whole range goes up once when it is made ([`fill`]). After that the
//! title-side hooks call [`written`] with each range the title announces:
//! the bytes are taken from title memory into upload memory at once, on the
//! caller's thread, and a copy of them into the card buffer is queued.
//! Ahead of every host submission the copies queued so far go to the copy
//! queue (`crate::host`, `Host::copy_send`), and the submission's queue
//! waits for them (`Host::behind_copies`). Nothing comes back from the card
//! and nothing is compared: the card's own writes live in the card buffer
//! alone, and the ranges the card alone writes (the title's frame heaps 4
//! and 5, [`cards_own`]) are never a copy's destination.
//!
//! The feed knows nothing of the title's structures: the hooks turn the
//! title's calls into byte ranges.
//!
//! The feed's lock protects what the feed holds; upload memory is made with
//! no lock held, since every submission takes the lock, and the range it
//! was made for is worked out again under the lock before it is cut
//! (`Feed`).
//!
//! Diagnostics builds, `CESIUM_HEAP_CHECK=1`: the feed keeps a model in
//! the PC's memory of every byte it queued, the first fill's included, and
//! at each flip ([`flipped`]) compares title memory with it over the heap's
//! range but the transient pool ([`transient_pool`]), whose pages of
//! contexts still recording differ rightly. A difference is a CPU write no
//! announcement carried; one in the card's own ranges is a CPU write where
//! the design has the CPU write nothing. And at each list's submission
//! ([`Reads`]) it compares title memory with the model over the ranges of
//! the heap the list's binds read, the transient pool's included: a
//! difference there is bytes a list is sent to read that had not gone up
//! as they are, announced after the list or written after their
//! announcement.
//!
//! Such a difference is one of three things, which the submission alone
//! cannot tell apart: bytes the title wrote for the list's frame and
//! announced only after the submission (the card is stale for the list);
//! bytes inside a wide view that no shader of the list reads; bytes the
//! title already wrote for a later frame, or a list submitted late (a part
//! a queue held behind a wait). So each differing range is said with the
//! list's host queue, whether it is a released part, how many frame-heap
//! flips lie between the recording of its binds and its submission, the
//! program whose bind asked and the runs of differing bytes in it (where in
//! a view they lie); and it is followed ([`Follow`]) to the announcements
//! that cover its runs afterwards: which announcement, before the list's
//! flight landed or by which flip, and whether it carried the bytes the
//! list was sent beside, or never within [`FOLLOW_FLIPS`] flips.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{CopyClass, CopyRef};
use crate::shadow::Shadow;
use crate::staging::{Made, Piece, Staging, Want};

/// What the title's announcement was (for the counts only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// A cache write-back of cached heap memory.
    WriteBack,
    /// The frame heaps' flip: what was allocated after the write-back job.
    Flip,
    /// A transient page released.
    TransientRelease,
    /// A kept transient page at a kick, up to its cursor.
    TransientKick,
    /// A transient page its context retired and still holds, at the enqueue
    /// of lists that read it.
    TransientRetired,
    /// The material constants pool.
    Material,
    /// The record pool.
    RecordPool,
    /// The instance lists a view's finish job fills (frame heap 5).
    InstanceLists,
    /// A write of the layer's own into title memory ([`layer_wrote`]).
    Layer,
}

#[cfg(feature = "diagnostics")]
impl Event {
    /// The announcement in words, for the check's lines.
    fn words(self) -> &'static str {
        match self {
            Event::WriteBack => "a cache write-back",
            Event::Flip => "the frame heaps' flip",
            Event::TransientRelease => "a transient release",
            Event::TransientKick => "a transient kick",
            Event::TransientRetired => "a retired transient page at an enqueue",
            Event::Material => "the material constants",
            Event::RecordPool => "the record pool",
            Event::InstanceLists => "a view's instance lists",
            Event::Layer => "a write of ours",
        }
    }
}

/// How many [`Event`]s there are.
const EVENTS: usize = 9;

/// Whether the title-side hooks are all in ([`hooked`]).
static HOOKED: AtomicBool = AtomicBool::new(false);

/// Whether the heap is not fed: said once, at the first ask for its title
/// buffer that finds it cannot be ([`feeding`], [`refused`]).
static NOT_FED: AtomicBool = AtomicBool::new(false);

/// The title-side hooks are all in: announcements will come. Without this
/// the heap is not fed.
pub fn hooked() {
    HOOKED.store(true, Ordering::Relaxed);
}

/// Whether the heap is fed here (or is to be, once its title buffer is
/// asked for): otherwise a hook has nothing to tell.
pub fn on() -> bool {
    HOOKED.load(Ordering::Relaxed) && !NOT_FED.load(Ordering::Acquire)
}

/// A title buffer `[start, start + len)` of the graphics heap is asked for
/// a copy (`crate::shadow`): whether the heap is fed. Says once why not.
pub(crate) fn feeding(start: u64, len: u64) -> bool {
    if NOT_FED.load(Ordering::Acquire) {
        return false;
    }
    if made() {
        return true;
    }
    if !HOOKED.load(Ordering::Relaxed) {
        refused(
            start,
            len,
            "the heap events' hooks, the title's statements that a range of the heap is written, are not all in \
             for this build (`apps/cesium` `heap_events`)",
        );
        return false;
    }
    if !crate::titleviews::shown(start as usize, len as usize) {
        refused(start, len, "the runtime's views do not show all of its memory");
        return false;
    }
    true
}

/// The heap is not fed from now on, for `why`: each title buffer in it has
/// a host copy of its own, as other title memory (said once).
pub(crate) fn refused(start: u64, len: u64, why: &str) {
    if !NOT_FED.swap(true, Ordering::AcqRel) {
        tracing::warn!("the title's graphics heap {start:#x}+{len:#x} is not fed, its buffers have host copies of their own: {why}");
    }
}

/// Whether the card buffer is made ([`fill`]).
pub(crate) fn made() -> bool {
    RANGE[1].load(Ordering::Acquire) != 0
}

/// A title buffer `[start, start + len)` of the graphics heap that the fed
/// heap does not hold has a host copy of its own beside it (said once: the
/// heap has one title buffer over all of it, and that is what is fed).
pub(crate) fn beside(start: u64, len: u64) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            "the title's graphics heap: a title buffer {start:#x}+{len:#x} outside the fed heap's range has a host copy of its own (said once)"
        )
    });
}

/// A named part of the heap's title memory, `[from, to)`, for the check's
/// report ([`regions`]).
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub name: &'static str,
    pub from: usize,
    pub to: usize,
}

/// A copy queued: `len` bytes from `offset` of upload buffer `buffer` (cut
/// from arena `arena`, `crate::staging::Piece`), to offset `at` of the card
/// buffer.
pub(crate) struct Queued {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) arena: Option<usize>,
    pub(crate) at: u64,
    pub(crate) len: u64,
    /// Number of [`Staging`] arena cuts coalesced into this copy, so
    /// [`Staging::taken`] decrements `waiting` once per cut.
    pieces: u32,
    /// Monotonic in-flight token of the unlocked WC copy populating this entry,
    /// or `None` for synchronous copies (`model` / test helpers).
    token: Option<u64>,
}

#[cfg(test)]
pub(crate) fn test_upload(buffer: ID3D12Resource, len: u64) -> Queued {
    Queued { buffer, offset: 0, arena: None, at: 0, len, pieces: 1, token: None }
}

/// The card buffer and what it is of.
struct Heap {
    /// Title memory `[start, end)`: the heap's title buffer.
    start: usize,
    end: usize,
    /// Its copy, the fed heap (`Shadow::fed`), which holds the card buffer.
    shadow: Arc<Shadow>,
}

/// Maximum announcement size buffered into cached RAM for coalescing before
/// upload staging (`heapfeed` small-write coalescer). Kept at 32 KiB so larger
/// uploads write directly to WC upload memory once instead of double-copying
/// through CCD0 cached shards on title recording threads.
const SMALL_MAX: usize = 32 << 10;
/// Default maximum byte gap between two small fed-heap writes that may be
/// bridged (from CPU title memory, strictly outside `cards_own` and active
/// `in_flight` copies) into a single sequential staging write and
/// `CopyBufferRegion`. Raised from 512 B to 4096 B: real frames emit ~1,876
/// gaps in `(512..=4096]` B averaging ~600 B (~1.12 MB total across 30.35 MB
/// of fed-heap uploads), so bridging up to 4 KiB collapses ~2,035 copies/frame
/// down to ~150 blocks (~13x fewer D3D12 `CopyBufferRegion` calls).
const COALESCE_GAP: u64 = 4096;
/// Maximum cached-RAM scratch buffered before forcing a flush to upload staging.
const SCRATCH_CAP: usize = 8 << 20;
/// Maximum buffered small writes. `SCRATCH_CAP` bounds the snapshotted payload
/// bytes, but each announcement also keeps a `SmallWrite` and each flush plan a
/// `CoalescedBlock` per sparse write, so the count is capped separately: the
/// metadata peak stays below `MAX_PENDING_WRITES * (32 + 40)` B (~576 KiB on
/// x64) however small the payload writes are.
const MAX_PENDING_WRITES: usize = 8192;
/// Maximum length of a single coalesced upload span (caps both `block_buf` and
/// per-block upload staging allocation while staying strictly below
/// `Staging::ARENA_PIECE_MOST` so every span cuts from an arena).
const MAX_SPAN_BYTES: u64 = 2 << 20;
/// Maximum total gap bytes bridged across one flush batch.
const MAX_BRIDGED_GAP_BYTES: u64 = 2 << 20;
const _: () = assert!(SMALL_MAX <= u32::MAX as usize);

/// Per-thread shard flush thresholds: once a thread accumulates this many
/// payload bytes or small-write descriptors in its private [`ThreadShard`],
/// it hands the buffer off to [`Feed`] zero-copy under a brief `< 100 ns` lock.
const SHARD_FLUSH_BYTES: usize = 256 << 10;
const SHARD_FLUSH_WRITES: usize = 512;
/// Threshold of buffered small-write bytes (`SHARDS + pending_small`) at which
/// writers wake `cesium-copyfeed` to stage them into WC upload memory off-thread.
/// Sized at 1 MiB so adjacent small writes coalesce tightly before staging.
pub(crate) const STAGE_WAKE_BYTES: usize = 1024 << 10;
/// Small shard tails at or below this size are copied inline into `Feed::scratch`
/// on drain so the thread keeps its warm `ShardBuf` capacity in L1/L2 cache.
const SMALL_SHARD_INLINE_COPY_MAX: usize = 4096;
/// Maximum number of zero-copy shard scratch segments attached to one `Feed`
/// batch before falling back to inline append into `Feed::scratch`.
const MAX_EXTRA_SCRATCHES: usize = 64;
/// Bounded spare buffer pools on [`Feed`] so concurrent [`FlushBatch`]es and
/// shard handoffs always recycle allocations without zero-alloc churn.
const SPARE_WRITES_MAX: usize = 16;
const SPARE_SCRATCH_MAX: usize = 32;
const SPARE_SCRATCH_TOTAL_CAP: usize = 16 << 20;
const SPARE_BLOCK_BUF_MAX: usize = 8;
/// Maximum `cards_own` ranges cached inline in the lock-free seqlock snapshot
/// (the title has 2 GPU-written frame heaps × up to 3 buffer slots = <= 6).
const CARDS_OWN_SNAP_CAP: usize = 8;

#[repr(align(64))]
struct CachePadded<T>(T);

/// Strict global total order across all per-thread small-write shards and
/// synchronous fallback writes ([`SmallWrite::seq`]).
static WRITE_SEQ: CachePadded<AtomicU64> = CachePadded(AtomicU64::new(1));

/// Count of [`ThreadShard`]s whose `has_writes` is currently `true`.
/// Checked BEFORE [`QUEUED`] in [`queued`], while shard drains publish
/// `QUEUED = true` BEFORE decrementing this counter, so no returned write is
/// ever hidden.
static ACTIVE_SHARDS_WITH_DATA: CachePadded<AtomicUsize> = CachePadded(AtomicUsize::new(0));

/// Relaxed total of small-write payload bytes currently buffered across all
/// per-thread [`SHARDS`] plus `Feed::pending_small` (not yet staged into WC
/// upload memory). Used lock-free to wake `cesium-copyfeed` at [`STAGE_WAKE_BYTES`].
static PENDING_BYTES: CachePadded<AtomicUsize> = CachePadded(AtomicUsize::new(0));

/// Approximate bytes currently buffered across `SHARDS + pending_small`.
#[inline]
pub(crate) fn pending_bytes() -> usize {
    PENDING_BYTES.0.load(Ordering::Relaxed)
}

#[inline]
fn sub_pending_bytes(n: usize) {
    if n == 0 {
        return;
    }
    let _ = PENDING_BYTES
        .0
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| Some(cur.saturating_sub(n)));
}

#[inline]
fn crossed_stage_wake(prev: usize, now: usize) -> bool {
    now >= STAGE_WAKE_BYTES && (prev < STAGE_WAKE_BYTES || (prev / STAGE_WAKE_BYTES) != (now / STAGE_WAKE_BYTES))
}

/// Lock-free seqlock mirror of [`Feed::cards_own`] so per-thread sharded
/// `written()` can verify disjointness without touching `FEED.lock()`.
#[repr(align(64))]
struct CardsOwnSnap {
    /// Even = stable; odd = `cards_own()` updating under `FEED.lock()`.
    seq: AtomicU64,
    /// Number of valid entries in `ranges`, or `usize::MAX` if `cards_own.len() > CARDS_OWN_SNAP_CAP`.
    len: AtomicUsize,
    min_from: AtomicUsize,
    max_to: AtomicUsize,
    ranges: [[AtomicUsize; 2]; CARDS_OWN_SNAP_CAP],
}

impl CardsOwnSnap {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            len: AtomicUsize::new(0),
            min_from: AtomicUsize::new(usize::MAX),
            max_to: AtomicUsize::new(0),
            ranges: [const { [AtomicUsize::new(0), AtomicUsize::new(0)] }; CARDS_OWN_SNAP_CAP],
        }
    }

    /// Returns `Some(seq)` if `seq` is even and `[from, to)` is provably
    /// disjoint from `cards_own`; returns `None` if an update is in progress,
    /// `cards_own` overflowed inline capacity, or `[from, to)` overlaps `cards_own`.
    #[inline]
    fn try_check_disjoint(&self, from: usize, to: usize) -> Option<u64> {
        let s1 = self.seq.load(Ordering::Acquire);
        if (s1 & 1) != 0 {
            return None;
        }
        let len = self.len.load(Ordering::Relaxed);
        if len == 0 {
            std::sync::atomic::fence(Ordering::Acquire);
            return (self.seq.load(Ordering::Relaxed) == s1).then_some(s1);
        }
        if len > CARDS_OWN_SNAP_CAP {
            return None;
        }
        let min_from = self.min_from.load(Ordering::Relaxed);
        let max_to = self.max_to.load(Ordering::Relaxed);
        let disjoint = if to <= min_from || from >= max_to {
            true
        } else {
            let mut ok = true;
            for i in 0..len {
                let a = self.ranges[i][0].load(Ordering::Relaxed);
                let b = self.ranges[i][1].load(Ordering::Relaxed);
                if a < to && from < b {
                    ok = false;
                    break;
                }
            }
            ok
        };
        std::sync::atomic::fence(Ordering::Acquire);
        if self.seq.load(Ordering::Relaxed) != s1 {
            return None;
        }
        disjoint.then_some(s1)
    }

    fn begin_update(&self) {
        self.seq.fetch_add(1, Ordering::SeqCst);
    }

    fn finish_update(&self, ranges: &[(usize, usize)]) {
        if ranges.len() > CARDS_OWN_SNAP_CAP {
            self.len.store(usize::MAX, Ordering::Relaxed);
            self.min_from.store(0, Ordering::Relaxed);
            self.max_to.store(usize::MAX, Ordering::Relaxed);
        } else if ranges.is_empty() {
            self.len.store(0, Ordering::Relaxed);
            self.min_from.store(usize::MAX, Ordering::Relaxed);
            self.max_to.store(0, Ordering::Relaxed);
        } else {
            for (i, &(a, b)) in ranges.iter().enumerate() {
                self.ranges[i][0].store(a, Ordering::Relaxed);
                self.ranges[i][1].store(b, Ordering::Relaxed);
            }
            self.min_from.store(ranges[0].0, Ordering::Relaxed);
            self.max_to.store(ranges[ranges.len() - 1].1, Ordering::Relaxed);
            self.len.store(ranges.len(), Ordering::Relaxed);
        }
        self.seq.fetch_add(1, Ordering::SeqCst);
    }
}

static CARDS_OWN_SNAP: CardsOwnSnap = CardsOwnSnap::new();

/// Per-thread private small-write buffer drained zero-copy into [`Feed`].
struct ShardBuf {
    writes: Vec<SmallWrite>,
    scratch: Vec<u8>,
    counts: [u64; 2 * EVENTS],
}

impl ShardBuf {
    fn new() -> Self {
        Self { writes: Vec::new(), scratch: Vec::new(), counts: [0; 2 * EVENTS] }
    }
}

/// Cache-line isolated per-thread shard registered in [`SHARDS`].
/// Strict lock ordering DAG: `FEED -> SHARDS -> ThreadShard::inner`.
#[repr(align(64))]
struct ThreadShard {
    inner: Mutex<ShardBuf>,
    has_writes: AtomicBool,
    bytes: AtomicUsize,
}

static SHARDS: Mutex<Vec<Arc<ThreadShard>>> = Mutex::new(Vec::new());

struct ShardHandle {
    shard: Arc<ThreadShard>,
}

impl Drop for ShardHandle {
    fn drop(&mut self) {
        let mut guard = feed();
        {
            let mut shards = SHARDS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = shards.iter().position(|s| Arc::ptr_eq(s, &self.shard)) {
                shards.swap_remove(pos);
            }
        }
        drain_one_shard_locked(&mut guard, &self.shard);
    }
}

thread_local! {
    static SHARD: std::cell::OnceCell<ShardHandle> = const { std::cell::OnceCell::new() };
}

/// Multi-segment scratch payload storage used by [`FlushBatch`] so 256 KiB
/// per-thread shard buffers hand off into [`Feed`] with zero memcpy under `FEED.lock()`.
#[derive(Default)]
struct ScratchStore {
    primary: Vec<u8>,
    extra: Vec<Vec<u8>>,
}

impl ScratchStore {
    #[inline]
    fn slice(&self, chunk: u16, off: u32, len: u32) -> &[u8] {
        let buf = if chunk == 0 {
            &self.primary
        } else {
            &self.extra[usize::from(chunk) - 1]
        };
        let start = off as usize;
        &buf[start..start + len as usize]
    }
}

fn coalesce_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("CESIUM_HEAP_COALESCE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

/// Whether a small write of `next` bytes must flush first: the buffered
/// metadata (write count) or the snapshot scratch (payload bytes) would exceed
/// its cap. Both are bounded independently of how small the writes are.
fn pending_over_cap(pending: usize, scratch: usize, next: usize) -> bool {
    pending >= MAX_PENDING_WRITES || scratch + next > SCRATCH_CAP
}

/// A snapshotted small fed-heap write buffered in `Feed::scratch` or one of
/// `Feed::extra_scratches` (`chunk == 0` -> `primary`, `chunk >= 1` -> `extra[chunk - 1]`).
/// Every entry carries a globally monotonic [`seq`](Self::seq) from [`WRITE_SEQ`]
/// so overlapping writes merged from multiple per-thread shards always replay in
/// strict chronological last-writer-wins order regardless of drain sequence.
/// At most `MAX_PENDING_WRITES` entries are buffered ([`pending_over_cap`]),
/// bounding the coalescer's metadata independently of the payload bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SmallWrite {
    at: u64,
    seq: u64,
    scratch_off: u32,
    len: u32,
    chunk: u16,
}

/// A coalesced `[start, end)` upload span referencing a contiguous slice
/// `writes[first..first + count]` inside the sorted `writes` buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CoalescedBlock {
    start: u64,
    end: u64,
    first: usize,
    count: usize,
    has_overlap: bool,
}

/// Returns whether `[from, to)` intersects any sorted, disjoint range in `skip`.
fn intersects_sorted(from: usize, to: usize, skip: &[(usize, usize)]) -> bool {
    let idx = skip.partition_point(|&(_, end)| end <= from);
    idx < skip.len() && skip[idx].0 < to
}

/// Groups `writes` in-place into strictly disjoint coalesced `[start, end)`
/// blocks appended to `out`.
///
/// Strictly overlapping writes (`w.at < last.end`) always merge into the active
/// block so adjacent emitted blocks never overlap (preserving chronological
/// last-writer-wins across `copy_runs`). Touching writes merge while the span
/// stays within `max_span`. Gaps up to `max_gap` merge when `max_gap > 0`, the
/// title-memory gap `[heap_start + last.end, heap_start + w.at)` does not
/// intersect `cards_own`, the resulting span stays within `max_span`, and
/// cumulative bridged gap bytes stay within `max_total_gap` (reserving 25% of
/// `max_total_gap` for narrow `<= 64` B gaps so high-address pools are not
/// starved under large `max_gap`).
#[cfg(test)]
fn coalesce_spans_into(
    writes: &mut [SmallWrite],
    heap_start: usize,
    cards_own: &[(usize, usize)],
    max_gap: u64,
    max_span: u64,
    max_total_gap: u64,
    out: &mut Vec<CoalescedBlock>,
) {
    coalesce_spans_into_with_in_flight(
        writes,
        heap_start,
        cards_own,
        &[],
        max_gap,
        max_span,
        max_total_gap,
        out,
    );
}

fn coalesce_spans_into_with_in_flight(
    writes: &mut [SmallWrite],
    heap_start: usize,
    cards_own: &[(usize, usize)],
    in_flight: &[InFlightCopy],
    max_gap: u64,
    max_span: u64,
    max_total_gap: u64,
    out: &mut Vec<CoalescedBlock>,
) {
    out.clear();
    if writes.is_empty() {
        return;
    }
    writes.sort_unstable_by_key(|w| (w.at, w.seq));
    let mut bridged_gap_total: u64 = 0;
    let large_gap_budget = (max_total_gap * 3) / 4;
    for (idx, &w) in writes.iter().enumerate() {
        let w_end = w.at + u64::from(w.len);
        let merged = if let Some(last) = out.last_mut() {
            if w.at < last.end {
                if w_end > last.end {
                    last.end = w_end;
                }
                last.count += 1;
                last.has_overlap = true;
                true
            } else if w.at == last.end {
                if w_end - last.start <= max_span {
                    last.end = w_end;
                    last.count += 1;
                    true
                } else {
                    false
                }
            } else {
                let gap = w.at - last.end;
                let gap_cap = if gap <= 64 { max_total_gap } else { large_gap_budget };
                if max_gap > 0
                    && gap <= max_gap
                    && w_end - last.start <= max_span
                    && bridged_gap_total.saturating_add(gap) <= gap_cap
                {
                    let gap_from = heap_start.saturating_add(last.end as usize);
                    let gap_to = heap_start.saturating_add(w.at as usize);
                    if !intersects_sorted(gap_from, gap_to, cards_own)
                        && !in_flight_overlaps(in_flight, gap_from, gap_to)
                    {
                        bridged_gap_total += gap;
                        last.end = w_end;
                        last.count += 1;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
        } else {
            false
        };
        if !merged {
            out.push(CoalescedBlock { start: w.at, end: w_end, first: idx, count: 1, has_overlap: false });
        }
    }
    // Split any oversized overlap chain into strictly disjoint `<= max_span`
    // windows so `block_buf` and upload staging stay bounded while preserving
    // chronological last-writer-wins semantics across the shared `group`.
    let cap = max_span.max(1);
    if out.iter().any(|b| b.end - b.start > cap) {
        let mut split = Vec::with_capacity(out.len());
        for b in out.drain(..) {
            if b.end - b.start <= cap {
                split.push(b);
            } else {
                let mut cur = b.start;
                while cur < b.end {
                    let next = cur.saturating_add(cap).min(b.end);
                    split.push(CoalescedBlock {
                        start: cur,
                        end: next,
                        first: b.first,
                        count: b.count,
                        has_overlap: b.has_overlap,
                    });
                    cur = next;
                }
            }
        }
        *out = split;
    }
}

/// Assembles the exact bytes for coalesced block `[span_start, span_end)` into
/// `out`: scans `group` to fill uncovered gaps via `read_gap(heap_offset, dst)`
/// (only called for gaps verified outside `cards_own`, where title memory is
/// CPU-owned), then sorts `group` by chronological [`SmallWrite::seq`] and replays
/// all snapshotted writes clipped to `[span_start, span_end)` so later
/// overlapping writes win byte-for-byte across all per-thread shards.
fn assemble_block_with<'a>(
    span_start: u64,
    span_end: u64,
    group: &mut [SmallWrite],
    mut slice_of: impl FnMut(&SmallWrite) -> &'a [u8],
    out: &mut Vec<u8>,
    mut read_gap: impl FnMut(u64, &mut [u8]),
) {
    let block_len = (span_end - span_start) as usize;
    out.clear();
    if block_len == 0 {
        return;
    }
    out.reserve(block_len);
    if group.len() > 1 && !group.is_sorted_by_key(|w| w.at) {
        group.sort_unstable_by_key(|w| w.at);
    }
    let dst_base = out.as_mut_ptr();
    let mut cursor = span_start;
    for w in group.iter() {
        let a = w.at.max(span_start);
        let b = (w.at + u64::from(w.len)).min(span_end);
        if a >= b {
            continue;
        }
        if a > cursor {
            let gap_len = (a - cursor) as usize;
            let dst_off = (cursor - span_start) as usize;
            // SAFETY: `out.reserve(block_len)` guarantees `[dst_off..dst_off + gap_len]`
            // lies inside `out`'s spare capacity; zero-initialize ONLY this uncovered gap
            // before forming `&mut [u8]` for `read_gap`.
            unsafe {
                let gap_ptr = dst_base.add(dst_off);
                std::ptr::write_bytes(gap_ptr, 0, gap_len);
                read_gap(cursor, std::slice::from_raw_parts_mut(gap_ptr, gap_len));
            }
        }
        if b > cursor {
            cursor = b;
        }
    }
    if cursor < span_end {
        let gap_len = (span_end - cursor) as usize;
        let dst_off = (cursor - span_start) as usize;
        // SAFETY: as above; uncovered trailing gap initialized before `read_gap`.
        unsafe {
            let gap_ptr = dst_base.add(dst_off);
            std::ptr::write_bytes(gap_ptr, 0, gap_len);
            read_gap(cursor, std::slice::from_raw_parts_mut(gap_ptr, gap_len));
        }
    }
    if group.len() > 1 {
        group.sort_unstable_by_key(|w| w.seq);
    }
    for w in group.iter() {
        let a = w.at.max(span_start);
        let b = (w.at + u64::from(w.len)).min(span_end);
        if a >= b {
            continue;
        }
        let dst_off = (a - span_start) as usize;
        let trim = (a - w.at) as usize;
        let len = (b - a) as usize;
        let src = slice_of(w);
        // SAFETY: `dst_off + len <= block_len <= out.capacity()`, and `src` is a
        // separate slice from `out`.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr().add(trim), dst_base.add(dst_off), len);
        }
    }
    // SAFETY: Loop 1 initialized every byte in `[span_start, span_end) \ U` and
    // Loop 2 initialized every byte in `U = union(group ∩ [span_start, span_end))`,
    // so all `block_len` bytes are initialized.
    unsafe {
        out.set_len(block_len);
    }
}

/// Whether a non-overlapping block of `group` writes should be assembled into
/// cached RAM first and streamed via ONE 64-byte-aligned `copy_ram_to_wc`,
/// rather than issuing fragmented tiny BAR1 writes (`group.len() >= 4` and
/// average write `< 4 KiB`).
#[inline]
fn should_buffer_non_overlapping(group: &[SmallWrite]) -> bool {
    if group.len() < 4 {
        return false;
    }
    let total_write_bytes: usize = group.iter().map(|w| w.len as usize).sum();
    total_write_bytes < group.len().saturating_mul(4096)
}

/// Assembles a strictly non-overlapping, `w.at`-sorted block `[span_start, span_end)`
/// into cached-RAM `out` with zero redundant zero-fill so the caller can issue
/// ONE contiguous 64-byte-aligned `copy_ram_to_wc` burst into BAR1 WC memory.
fn assemble_non_overlapping_into<'a>(
    span_start: u64,
    span_end: u64,
    group: &[SmallWrite],
    mut slice_of: impl FnMut(&SmallWrite) -> &'a [u8],
    out: &mut Vec<u8>,
    mut read_gap: impl FnMut(u64, *mut u8, usize),
) {
    let block_len = (span_end - span_start) as usize;
    out.clear();
    if block_len == 0 {
        return;
    }
    out.reserve(block_len);
    let dst_base = out.as_mut_ptr();
    let mut cursor = span_start;
    for w in group.iter() {
        let a = w.at.max(span_start);
        let b = (w.at + u64::from(w.len)).min(span_end);
        if a >= b {
            continue;
        }
        if a > cursor {
            let gap_len = (a - cursor) as usize;
            let dst_off = (cursor - span_start) as usize;
            // SAFETY: `[dst_off..dst_off + gap_len]` lies in `out`'s spare capacity;
            // `read_gap` (`take`) initializes every byte before `set_len`.
            read_gap(cursor, unsafe { dst_base.add(dst_off) }, gap_len);
        }
        let dst_off = (a - span_start) as usize;
        let trim = (a - w.at) as usize;
        let len = (b - a) as usize;
        let src = slice_of(w);
        // SAFETY: `[dst_off..dst_off + len]` lies in `out`'s spare capacity and is
        // disjoint from `src`.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr().add(trim), dst_base.add(dst_off), len);
        }
        cursor = b;
    }
    if cursor < span_end {
        let gap_len = (span_end - cursor) as usize;
        let dst_off = (cursor - span_start) as usize;
        // SAFETY: trailing uncovered gap in `out`'s spare capacity.
        read_gap(cursor, unsafe { dst_base.add(dst_off) }, gap_len);
    }
    // SAFETY: every byte in `[0..block_len)` was written either by `read_gap` or
    // `copy_nonoverlapping`.
    unsafe {
        out.set_len(block_len);
    }
}

#[cfg(test)]
fn assemble_block(
    span_start: u64,
    span_end: u64,
    group: &mut [SmallWrite],
    scratch: &[u8],
    out: &mut Vec<u8>,
    read_gap: impl FnMut(u64, &mut [u8]),
) {
    assemble_block_with(
        span_start,
        span_end,
        group,
        |w| {
            let off = w.scratch_off as usize;
            &scratch[off..off + w.len as usize]
        },
        out,
        read_gap,
    );
}

/// Compacts `scratch` (and any `extra` zero-copy shard segments) to retain only
/// the bytes referenced by `pending`, preserving each write's [`SmallWrite::seq`].
fn compact_pending_writes(pending: &mut [SmallWrite], scratch: &mut Vec<u8>, extra: &mut Vec<Vec<u8>>) {
    if pending.is_empty() {
        scratch.clear();
        extra.clear();
        return;
    }
    if extra.is_empty() {
        // Ascending `scratch_off` order ensures in-place `copy_within` never
        // overwrites unread bytes while preserving every entry's `seq`.
        pending.sort_unstable_by_key(|w| w.scratch_off);
        let mut new_off = 0usize;
        for w in pending.iter_mut() {
            let old_off = w.scratch_off as usize;
            let len = w.len as usize;
            if old_off != new_off {
                scratch.copy_within(old_off..old_off + len, new_off);
            }
            w.scratch_off = new_off as u32;
            w.chunk = 0;
            new_off += len;
        }
        scratch.truncate(new_off);
        return;
    }
    pending.sort_unstable_by_key(|w| w.seq);
    let total_bytes: usize = pending.iter().map(|w| w.len as usize).sum();
    let mut flat = Vec::with_capacity(total_bytes);
    for w in pending.iter_mut() {
        let src_buf = if w.chunk == 0 {
            scratch.as_slice()
        } else {
            extra[usize::from(w.chunk) - 1].as_slice()
        };
        let old_off = w.scratch_off as usize;
        let len = w.len as usize;
        let new_off = flat.len();
        flat.extend_from_slice(&src_buf[old_off..old_off + len]);
        w.scratch_off = new_off as u32;
        w.chunk = 0;
    }
    *scratch = flat;
    extra.clear();
}

/// Returns whether a direct write `[rel_from, rel_to)` intersects any buffered
/// small write or lies within `pad` bytes of one (which could be bridged during
/// coalescing). `[min_at, max_end)` is the bounding envelope of `pending`.
fn pending_conflicts(
    pending: &[SmallWrite],
    min_at: u64,
    max_end: u64,
    rel_from: u64,
    rel_to: u64,
    pad: u64,
) -> bool {
    let lo = rel_from.saturating_sub(pad);
    let hi = rel_to.saturating_add(pad);
    if lo >= max_end || hi <= min_at {
        return false;
    }
    pending.iter().any(|w| w.at < hi && w.at + u64::from(w.len) > lo)
}

/// Keeps only the un-flushed tail of `writes` starting at `first_unflushed`.
#[cfg(test)]
fn retain_unflushed_writes(writes: &mut Vec<SmallWrite>, first_unflushed: usize) {
    writes.drain(..first_unflushed);
}

/// Clones the un-flushed `tail` writes and only their referenced payload bytes
/// from `scratches` into fresh flat buffers, preserving chronological `seq`
/// ordering so an already-reserved prefix flush batch can stream unlocked from
/// the original `writes`/`scratches` while the tail remains queued in `Feed`.
fn extract_remaining_writes(tail: &[SmallWrite], scratches: &ScratchStore) -> (Vec<SmallWrite>, Vec<u8>) {
    if tail.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut rem: Vec<SmallWrite> = tail.to_vec();
    rem.sort_unstable_by_key(|w| w.seq);
    let total_bytes: usize = rem.iter().map(|w| w.len as usize).sum();
    let mut rem_scratch = Vec::with_capacity(total_bytes);
    for w in &mut rem {
        let new_off = rem_scratch.len();
        rem_scratch.extend_from_slice(scratches.slice(w.chunk, w.scratch_off, w.len));
        w.scratch_off = new_off as u32;
        w.chunk = 0;
    }
    (rem, rem_scratch)
}

/// Active unlocked staging copy tracked in [`Feed::in_flight`] so overlapping
/// writes, drains, and `cards_own` updates serialize cleanly while disjoint
/// writes stream into WC staging in parallel with zero lock held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InFlightCopy {
    token: u64,
    from: usize,
    to: usize,
}

/// Pure overlap predicate for [`InFlightCopy`] ranges `[from, to)`.
fn in_flight_overlaps(active: &[InFlightCopy], from: usize, to: usize) -> bool {
    active.iter().any(|c| c.from < to && from < c.to)
}

/// Per-batch active unlocked WC copy summary tracked in [`Feed::in_flight_tokens`].
/// Because tokens are allocated monotonically under `FEED.lock()` and removed via
/// order-preserving `remove`, `in_flight_tokens` is always strictly sorted in
/// [`token_before`] order (`in_flight_tokens[0].token` is the exact minimum active
/// token in O(1)). Each `FlushBatch` or `written()` call occupies at most 1 slot,
/// bounding `in_flight_tokens.len()` to the number of concurrently active writer threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InFlightToken {
    token: u64,
    bytes: u64,
    entries: usize,
    min_from: usize,
    max_to: usize,
}

/// Returns true iff `token` was issued strictly before `cutoff` (modular `u64`
/// half-space comparison, valid whenever fewer than `2^63` tokens are active).
#[inline]
fn token_before(token: u64, cutoff: u64) -> bool {
    (token.wrapping_sub(cutoff) as i64) < 0
}

/// O(1)-guarded membership check against compact sorted [`InFlightToken`] slice.
#[inline]
fn token_in_flight_tokens(active: &[InFlightToken], token: u64) -> bool {
    let Some(first) = active.first() else {
        return false;
    };
    if token_before(token, first.token) {
        return false;
    }
    active.iter().any(|b| b.token == token)
}

/// O(1) check for whether any active token in sorted `active` precedes `cutoff`.
#[inline]
fn has_in_flight_before(active: &[InFlightToken], cutoff: u64) -> bool {
    active.first().is_some_and(|b| token_before(b.token, cutoff))
}

/// Whether two adjacent queued spans with tokens `(prev_token, next_token)` can
/// safely coalesce without coupling a ready/earlier-epoch entry to a later in-flight
/// producer: true when both share the same token (including contiguous blocks of
/// one `FlushBatch` or both `None`) or when a synchronous `None` follows an
/// already-completed entry.
#[inline]
fn tokens_can_coalesce(prev_token: Option<u64>, next_token: Option<u64>, active: &[InFlightToken]) -> bool {
    match (prev_token, next_token) {
        (a, b) if a == b => true,
        (Some(pt), None) => !token_in_flight_tokens(active, pt),
        _ => false,
    }
}

/// Removes tokens in the contiguous half-open modular range
/// `[token_start, token_start + count)` from `active`.
#[cfg(test)]
fn remove_in_flight_range(active: &mut Vec<InFlightCopy>, token_start: u64, count: u64) {
    if count == 0 {
        return;
    }
    active.retain(|c| c.token.wrapping_sub(token_start) >= count);
}

/// Extracts all completed entries (whose token is not in `active`) in strict FIFO
/// order while retaining still-in-flight entries in `queued`.
///
/// - When `active` is empty (common case): `mem::take(queued)` in O(1), 0 allocs, 0 scans.
/// - When `active` is non-empty and `*ready_entries == 0`: O(1) empty return, `queued` untouched.
/// - When mixed: uses `min_tok = active[0].token` O(1) fast-path before checking the tiny
///   per-thread `active` slice (`<= ~8` entries).
fn split_ready_entries<T>(
    queued: &mut Vec<T>,
    active: &[InFlightToken],
    ready_entries: &mut usize,
    ready_bytes: &mut u64,
    mut token_of: impl FnMut(&T) -> Option<u64>,
) -> Vec<T> {
    if queued.is_empty() {
        *ready_entries = 0;
        *ready_bytes = 0;
        return Vec::new();
    }
    if active.is_empty() {
        *ready_entries = 0;
        *ready_bytes = 0;
        return std::mem::take(queued);
    }
    if *ready_entries == 0 {
        return Vec::new();
    }
    let min_tok = active[0].token;
    let all = std::mem::take(queued);
    let expected_ready = (*ready_entries).min(all.len());
    let mut ready = Vec::with_capacity(expected_ready);
    let mut still_in_flight = Vec::with_capacity(all.len() - expected_ready);
    for item in all {
        let in_flight = token_of(&item)
            .is_some_and(|t| !token_before(t, min_tok) && active.iter().any(|b| b.token == t));
        if in_flight {
            still_in_flight.push(item);
        } else {
            ready.push(item);
        }
    }
    *queued = still_in_flight;
    *ready_entries = 0;
    *ready_bytes = 0;
    ready
}

/// What the feed holds, under one lock: staging reservations and queue
/// ordering happen under the lock, while WC staging copies (`take_wc` and
/// `copy_ram_to_wc`) execute lock-free in parallel outside it, tracked via
/// `in_flight` + `FEED_DONE` so overlapping writes and drains stay strictly
/// ordered.
///
/// The host's calls that make upload memory (`crate::staging`) also run with
/// no lock held, since every submission takes this lock ([`send`]). Where a
/// range needs upload memory not yet made, the announcement lets the lock go,
/// has it made, takes the lock again and goes on from that range ([`written`],
/// [`fill`]).
struct Feed {
    heap: Option<Heap>,
    queued: Vec<Queued>,
    pending_small: Vec<SmallWrite>,
    pending_min_at: u64,
    pending_max_end: u64,
    pending_bytes: usize,
    coalesced_blocks: Vec<CoalescedBlock>,
    scratch: Vec<u8>,
    extra_scratches: Vec<Vec<u8>>,
    block_buf: Vec<u8>,
    spare_writes: Vec<Vec<SmallWrite>>,
    spare_scratch: Vec<Vec<u8>>,
    spare_scratch_cap: usize,
    spare_block_buf: Vec<Vec<u8>>,
    staging: Staging,
    /// Active unlocked WC copy byte ranges currently writing into reserved staging pieces.
    in_flight: Vec<InFlightCopy>,
    /// Compact per-batch active tokens (1 per active `FlushBatch` or `written()` call),
    /// strictly sorted in [`token_before`] order.
    in_flight_tokens: Vec<InFlightToken>,
    /// Exact count and byte total of already-completed (drainable) entries in `queued`.
    ready_entries: usize,
    ready_bytes: u64,
    /// Next monotonic token for [`Self::in_flight_tokens`].
    next_token: u64,
    /// Active drain / `cards_own` waiters that pause new writers to prevent starvation.
    draining: u32,
    /// Threads currently waiting on [`FEED_DONE`] (skips `notify_all` when 0).
    waiters: u32,
    /// The ranges the card alone writes, `[from, to)`, sorted and apart
    /// ([`cards_own`]).
    cards_own: Vec<(usize, usize)>,
    /// Per-event, refused, and dropped counters updated under `FEED.lock()`
    /// with plain non-atomic stores and flushed on [`line`].
    counts: [u64; 2 * EVENTS + 6],
    /// The heap's named parts ([`regions`]), for the check's report.
    #[cfg(feature = "diagnostics")]
    regions: Vec<Region>,
    /// With the check ([`check_on`]): the heap's bytes as the feed queued
    /// them, from the heap's start.
    #[cfg(feature = "diagnostics")]
    model: Option<Vec<u8>>,
    /// With the check: the differing ranges of lists' reads being followed
    /// to the announcements that cover them.
    #[cfg(feature = "diagnostics")]
    follow: Follow,
}

static FEED: Mutex<Feed> = Mutex::new(Feed {
    heap: None,
    queued: Vec::new(),
    pending_small: Vec::new(),
    pending_min_at: u64::MAX,
    pending_max_end: 0,
    pending_bytes: 0,
    coalesced_blocks: Vec::new(),
    scratch: Vec::new(),
    extra_scratches: Vec::new(),
    block_buf: Vec::new(),
    spare_writes: Vec::new(),
    spare_scratch: Vec::new(),
    spare_scratch_cap: 0,
    spare_block_buf: Vec::new(),
    staging: Staging::new("upload memory of the fed graphics heap", uploads_made),
    in_flight: Vec::new(),
    in_flight_tokens: Vec::new(),
    ready_entries: 0,
    ready_bytes: 0,
    next_token: 0,
    draining: 0,
    waiters: 0,
    cards_own: Vec::new(),
    counts: [0; 2 * EVENTS + 6],
    #[cfg(feature = "diagnostics")]
    regions: Vec::new(),
    #[cfg(feature = "diagnostics")]
    model: None,
    #[cfg(feature = "diagnostics")]
    follow: Follow::new(),
});

static FEED_DONE: std::sync::Condvar = std::sync::Condvar::new();

/// The transient pool's title range `[from, to)` ([`transient_pool`]).
static TRANSIENT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The title's transient pool is `[range.0, range.1)` of title memory: the
/// check leaves it out ([`flipped`]).
pub fn transient_pool(range: (usize, usize)) {
    TRANSIENT[0].store(range.0 as u64, Ordering::Relaxed);
    TRANSIENT[1].store(range.1 as u64, Ordering::Relaxed);
}

/// `CESIUM_HEAP_CHECK=1` (diagnostics builds): the check of what went up
/// against title memory, at each flip and at each list's submission.
#[cfg(feature = "diagnostics")]
pub(crate) fn check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("CESIUM_HEAP_CHECK").is_some_and(|v| v.to_str().is_some_and(|s| s.trim() == "1")))
}

fn feed() -> std::sync::MutexGuard<'static, Feed> {
    FEED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Waits on [`FEED_DONE`] while `should_wait(&guard)` is true, tracking
/// `Feed::waiters` so completions skip `notify_all` when nobody is waiting.
fn wait_feed_while(
    mut guard: std::sync::MutexGuard<'static, Feed>,
    mut should_wait: impl FnMut(&Feed) -> bool,
) -> std::sync::MutexGuard<'static, Feed> {
    if !should_wait(&guard) {
        return guard;
    }
    guard.waiters += 1;
    while should_wait(&guard) {
        guard = FEED_DONE.wait(guard).unwrap_or_else(|e| e.into_inner());
    }
    guard.waiters -= 1;
    guard
}

/// RAII drop guard releasing a single batch `token` from [`Feed::in_flight_tokens`]
/// and [`Feed::in_flight`] even on unwind so drains and overlapping writers never deadlock.
struct InFlightGuard(Option<u64>);

impl InFlightGuard {
    fn new(token: Option<u64>) -> Self {
        Self(token)
    }

    fn finish_with(&mut self, feed: &mut Feed) {
        if let Some(token) = self.0.take() {
            feed.finish_in_flight(token);
        }
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if let Some(token) = self.0.take() {
            let mut guard = feed();
            guard.finish_in_flight(token);
        }
    }
}

/// RAII starvation guard for drains and `cards_own` updates (`Feed::draining`).
struct DrainGuard(bool);

impl DrainGuard {
    fn enter(feed: &mut Feed) -> Self {
        feed.draining += 1;
        Self(true)
    }

    fn leave_with(&mut self, feed: &mut Feed) {
        if self.0 {
            self.0 = false;
            feed.draining -= 1;
            if feed.waiters > 0 {
                FEED_DONE.notify_all();
            }
        }
    }
}

impl Drop for DrainGuard {
    fn drop(&mut self) {
        if self.0 {
            self.0 = false;
            let mut guard = feed();
            guard.draining -= 1;
            if guard.waiters > 0 {
                FEED_DONE.notify_all();
            }
        }
    }
}

struct FlushBlock {
    block: CoalescedBlock,
    dst: usize,
}

/// Reserved `pending_small` flush batch whose WC staging writes run completely
/// unlocked in [`FlushBatch::execute_and_finish`].
struct FlushBatch {
    heap_start: usize,
    writes: Vec<SmallWrite>,
    scratches: ScratchStore,
    block_buf: Vec<u8>,
    blocks: Vec<FlushBlock>,
    guard: InFlightGuard,
}

impl FlushBatch {
    fn execute_and_finish(mut self) {
        // Stage sequentially on the calling thread (`cesium-copyfeed` on the
        // secondary CCD when active) instead of fanning out across `cesium-wide`
        // (which runs at elevated priority on CCD0 and preempts title threads).
        for fb in &self.blocks {
            let block = fb.block;
            let block_len = (block.end - block.start) as usize;
            let data = fb.dst as *mut u8;
            let group = &mut self.writes[block.first..block.first + block.count];
            if !block.has_overlap {
                if should_buffer_non_overlapping(group) {
                    assemble_non_overlapping_into(
                        block.start,
                        block.end,
                        group,
                        |w| self.scratches.slice(w.chunk, w.scratch_off, w.len),
                        &mut self.block_buf,
                        |gap_at, dst, gap_len| take(self.heap_start + gap_at as usize, dst, gap_len),
                    );
                    // SAFETY: `data` is 64-byte-aligned write-only WC upload memory of
                    // `block_len` bytes pinned by `self.guard`, written in one burst.
                    unsafe {
                        crate::safecopy::copy_ram_to_wc(self.block_buf.as_ptr(), data, block_len);
                    }
                } else {
                    // Non-overlapping writes are already sorted by `w.at`: stream
                    // strictly sequentially into write-combined upload memory.
                    let mut cursor = block.start;
                    for w in group.iter() {
                        if w.at > cursor {
                            let gap_len = (w.at - cursor) as usize;
                            let dst_off = (cursor - block.start) as usize;
                            // SAFETY: `data` is mapped write-only WC upload memory of
                            // `block_len` bytes pinned by `self.guard` (`in_flight` +
                            // `Staging` `waiting > 0`), written sequentially left-to-right.
                            take_wc(self.heap_start + cursor as usize, unsafe { data.add(dst_off) }, gap_len);
                        }
                        let dst_off = (w.at - block.start) as usize;
                        let src = self.scratches.slice(w.chunk, w.scratch_off, w.len);
                        // SAFETY: `data` is mapped write-only WC upload memory of
                        // `block_len` bytes pinned by `self.guard`, written sequentially
                        // from `self.scratches`.
                        unsafe {
                            crate::safecopy::copy_ram_to_wc(
                                src.as_ptr(),
                                data.add(dst_off),
                                src.len(),
                            );
                        }
                        cursor = w.at + u64::from(w.len);
                    }
                }
            } else {
                assemble_block_with(
                    block.start,
                    block.end,
                    group,
                    |w| self.scratches.slice(w.chunk, w.scratch_off, w.len),
                    &mut self.block_buf,
                    |gap_at, dst| {
                        take(self.heap_start + gap_at as usize, dst.as_mut_ptr(), dst.len());
                    },
                );
                // SAFETY: `data` is mapped write-only WC upload memory of `block_len`
                // bytes pinned by `self.guard`, written sequentially in one burst.
                unsafe {
                    crate::safecopy::copy_ram_to_wc(self.block_buf.as_ptr(), data, block_len);
                }
            }
        }
        // Trim oversized capacities unlocked so allocator work never runs under `FEED.lock()`.
        self.writes.clear();
        if self.writes.capacity() > 65536 {
            self.writes.shrink_to(65536);
        }
        self.scratches.primary.clear();
        if self.scratches.primary.capacity() > SCRATCH_CAP {
            self.scratches.primary.shrink_to(SCRATCH_CAP / 2);
        }
        for buf in &mut self.scratches.extra {
            buf.clear();
            if buf.capacity() > SCRATCH_CAP {
                buf.shrink_to(SCRATCH_CAP / 2);
            }
        }
        self.block_buf.clear();
        if self.block_buf.capacity() > MAX_SPAN_BYTES as usize {
            self.block_buf.shrink_to(65536);
        }
        // Unconditionally recycle finished buffers into `Feed`'s bounded spare pools,
        // dropping any overflow outside `FEED.lock()`.
        let mut drop_writes = Vec::new();
        let mut drop_bufs = Vec::new();
        {
            let mut f = feed();
            self.guard.finish_with(&mut f);
            if let Some(d) = f.recycle_writes(self.writes) {
                drop_writes.push(d);
            }
            if let Some(d) = f.recycle_scratch(self.scratches.primary) {
                drop_bufs.push(d);
            }
            for buf in self.scratches.extra {
                if let Some(d) = f.recycle_scratch(buf) {
                    drop_bufs.push(d);
                }
            }
            if let Some(d) = f.recycle_block_buf(self.block_buf) {
                drop_bufs.push(d);
            }
        }
        drop(drop_writes);
        drop(drop_bufs);
    }
}

/// Outcome of attempting to reserve one disjoint piece `[from, to)` under `FEED`.
enum ReserveStep {
    /// Appended to cached-RAM `pending_small` (`QUEUED_BYTES` unchanged).
    Buffered,
    /// Completed synchronously directly into `queued` (diagnostics `model`).
    Synced,
    /// Reserved a direct WC staging slice to copy unlocked via [`take_wc`].
    Direct { src: usize, dst: usize, len: usize },
    /// `pending_small` must be flushed before this piece can proceed.
    NeedFlush,
    /// Staging needs a new upload buffer allocated unlocked.
    NeedUpload(Want),
}

pub(crate) fn trim_uploads(finished: u64, copy_finished: u64, now: u64) {
    let released = match FEED.try_lock() {
        Ok(mut feed) => feed.staging.trim(finished, copy_finished, now),
        Err(_) => return,
    };
    if !released.is_empty() {
        tracing::debug!(arenas = released.len(), "fed graphics heap: released idle upload arenas");
    }
}

/// The heap's title range `[start, end)` once its card buffer is made (0, 0
/// before): asked with no lock. Set once, under the feed's lock.
static RANGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether copies are queued (asked at every submission).
static QUEUED: AtomicBool = AtomicBool::new(false);

/// The bytes of the copies queued since they last went to the copy queue.
static QUEUED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Already-completed (ready to copy) bytes queued since the last drain.
pub(crate) fn queued_bytes() -> u64 {
    QUEUED_BYTES.load(Ordering::Relaxed)
}

/// Queued bytes from which an announcement sends them to the copy queue
/// at once, ahead of the next submission (`crate::host::heap_early`, and
/// `crate::shadow`'s `owned_early`). Set to `2 MiB` so early DMA kicks fire
/// only for genuinely multi-MB transfers (~6-10 early copy lists/frame instead
/// of ~45), cutting `copy_queue` `ExecuteCommandLists` + `Signal` overhead and
/// `heap_drain_lock`/`owned_drain_lock` contention while still overlapping PCIe
/// transfers (~0.33 ms at 6 GB/s PCIe 3.0 x8) with recording and GPU execution.
pub(crate) const EARLY_BYTES: u64 = 2 << 20;

/// Whether the queued copies are [`EARLY_BYTES`] or more.
fn early_due(queued: u64) -> bool {
    queued >= EARLY_BYTES
}

pub(crate) fn try_early(bytes: u64, send: impl FnOnce()) {
    if early_due(bytes) {
        send();
    }
}

/// Indices into [`Feed::counts`]: per [`Event`], copies queued and their bytes;
/// then ranges refused (in the card's own memory) and their bytes; ranges
/// dropped before the card buffer was made and their bytes; reads of title
/// memory that faulted and went through the kernel; microseconds the
/// feed's lock was held by announcements (diagnostics only).
const REFUSED: usize = 2 * EVENTS;
const DROPPED: usize = 2 * EVENTS + 2;
const FAULTED: usize = 2 * EVENTS + 4;
const HELD_US: usize = 2 * EVENTS + 5;

/// Reads of title memory that faulted and fell back to the kernel (expected 0).
static FAULTED_COUNT: AtomicU64 = AtomicU64::new(0);
/// Diagnostics: microseconds `FEED` mutex was held by announcements/drains.
#[cfg(feature = "diagnostics")]
static HELD_US_COUNT: AtomicU64 = AtomicU64::new(0);

/// Upload buffers made for the feed since the start: arenas, buffers of
/// their own; and their bytes.
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`Staging`]'s note of an upload buffer made.
fn uploads_made(arena: bool, bytes: u64) {
    let i = usize::from(!arena);
    MADE[i].fetch_add(1, Ordering::Relaxed);
    MADE[2 + i].fetch_add(bytes, Ordering::Relaxed);
}

/// Copies `len` bytes of title memory at `src` into cached RAM `dst` (e.g.
/// `Feed::scratch`, `Feed::block_buf`, diagnostics `model`).
fn take(src: usize, dst: *mut u8, len: usize) {
    if crate::safecopy::copy_known(src as *const u8, dst, len) {
        return;
    }
    FAULTED_COUNT.fetch_add(1, Ordering::Relaxed);
    // SAFETY: `dst` is mapped writable memory of `len` bytes, written only
    // by this thread (or its disjoint `cesium-wide` slice); zero-initialize on
    // the rare fault path before forming `&mut [u8]` in case `dst` points into
    // `Vec` spare capacity (`assemble_non_overlapping_into`).
    let into = unsafe {
        std::ptr::write_bytes(dst, 0, len);
        std::slice::from_raw_parts_mut(dst, len)
    };
    if !crate::host::read_title(src as *const u8, into) {
        into.fill(0);
    }
}

/// Copies `len` bytes of title memory at `src` strictly into write-only D3D12
/// WC staging memory `dst`, using AVX2 non-temporal streaming stores at >= 4 KiB.
fn take_wc(src: usize, dst: *mut u8, len: usize) {
    if crate::safecopy::copy_known_wc(src as *const u8, dst, len) {
        return;
    }
    FAULTED_COUNT.fetch_add(1, Ordering::Relaxed);
    // SAFETY: `dst` is mapped upload memory of `len` bytes, written only
    // by this thread under the feed's lock.
    let into = unsafe { std::slice::from_raw_parts_mut(dst, len) };
    if !crate::host::read_title(src as *const u8, into) {
        into.fill(0);
    }
}

/// Whether a consecutive queued copy `(arena, offset, at, len)` from the same
/// staging arena buffer can be coalesced into the previous entry `(prev_arena,
/// prev_offset, prev_at, prev_len, prev_pieces)` without introducing any gap.
#[inline]
fn can_coalesce_span(
    prev_arena: Option<usize>,
    prev_offset: u64,
    prev_at: u64,
    prev_len: u64,
    prev_pieces: u32,
    arena: Option<usize>,
    offset: u64,
    at: u64,
    len: u64,
) -> Option<u64> {
    if arena.is_some()
        && prev_arena == arena
        && prev_offset.checked_add(prev_len) == Some(offset)
        && prev_at.checked_add(prev_len) == Some(at)
        && prev_pieces < u32::MAX
    {
        prev_len.checked_add(len)
    } else {
        None
    }
}

impl Feed {
    fn overlaps_in_flight(&self, from: usize, to: usize) -> bool {
        if self.in_flight_tokens.is_empty() {
            return false;
        }
        if !self.in_flight_tokens.iter().any(|b| b.min_from < to && from < b.max_to) {
            return false;
        }
        in_flight_overlaps(&self.in_flight, from, to)
    }

    fn begin_in_flight(&mut self) -> u64 {
        let token = self.next_token;
        self.next_token = self.next_token.wrapping_add(1);
        self.in_flight_tokens.push(InFlightToken {
            token,
            bytes: 0,
            entries: 0,
            min_from: usize::MAX,
            max_to: 0,
        });
        token
    }

    fn add_in_flight_range(&mut self, token: u64, from: usize, to: usize) {
        self.in_flight.push(InFlightCopy { token, from, to });
        if let Some(b) = self.in_flight_tokens.iter_mut().rev().find(|b| b.token == token) {
            b.min_from = b.min_from.min(from);
            b.max_to = b.max_to.max(to);
        }
    }

    fn finish_in_flight(&mut self, token: u64) {
        if let Some(idx) = self.in_flight_tokens.iter().position(|b| b.token == token) {
            let finished = self.in_flight_tokens.remove(idx);
            self.ready_bytes = self.ready_bytes.saturating_add(finished.bytes);
            self.ready_entries = self.ready_entries.saturating_add(finished.entries);
            QUEUED_BYTES.store(self.ready_bytes, Ordering::Relaxed);
        }
        if self.in_flight_tokens.is_empty() {
            self.in_flight.clear();
        } else {
            self.in_flight.retain(|c| c.token != token);
        }
        if self.waiters > 0 {
            FEED_DONE.notify_all();
        }
    }

    fn take_spare_writes(&mut self) -> Vec<SmallWrite> {
        self.spare_writes.pop().unwrap_or_default()
    }

    fn recycle_writes(&mut self, mut buf: Vec<SmallWrite>) -> Option<Vec<SmallWrite>> {
        buf.clear();
        if buf.capacity() == 0 {
            return None;
        }
        if self.pending_small.is_empty() && self.pending_small.capacity() < buf.capacity() {
            let old = std::mem::replace(&mut self.pending_small, buf);
            if old.capacity() == 0 {
                return None;
            }
            buf = old;
        }
        if self.spare_writes.len() < SPARE_WRITES_MAX {
            self.spare_writes.push(buf);
            None
        } else {
            Some(buf)
        }
    }

    fn take_spare_scratch(&mut self) -> Vec<u8> {
        if let Some(buf) = self.spare_scratch.pop() {
            self.spare_scratch_cap = self.spare_scratch_cap.saturating_sub(buf.capacity());
            buf
        } else {
            Vec::new()
        }
    }

    fn recycle_scratch(&mut self, mut buf: Vec<u8>) -> Option<Vec<u8>> {
        buf.clear();
        if buf.capacity() == 0 {
            return None;
        }
        if self.scratch.is_empty()
            && self.extra_scratches.is_empty()
            && self.scratch.capacity() < buf.capacity()
        {
            let old = std::mem::replace(&mut self.scratch, buf);
            if old.capacity() == 0 {
                return None;
            }
            buf = old;
        }
        let cap = buf.capacity();
        if self.spare_scratch.len() < SPARE_SCRATCH_MAX
            && self.spare_scratch_cap.saturating_add(cap) <= SPARE_SCRATCH_TOTAL_CAP
        {
            self.spare_scratch_cap += cap;
            self.spare_scratch.push(buf);
            None
        } else {
            Some(buf)
        }
    }

    fn take_spare_block_buf(&mut self) -> Vec<u8> {
        self.spare_block_buf.pop().unwrap_or_default()
    }

    fn recycle_block_buf(&mut self, mut buf: Vec<u8>) -> Option<Vec<u8>> {
        buf.clear();
        if buf.capacity() == 0 {
            return None;
        }
        if self.block_buf.capacity() < buf.capacity() {
            let old = std::mem::replace(&mut self.block_buf, buf);
            if old.capacity() == 0 {
                return None;
            }
            buf = old;
        }
        if self.spare_block_buf.len() < SPARE_BLOCK_BUF_MAX {
            self.spare_block_buf.push(buf);
            None
        } else {
            Some(buf)
        }
    }

    /// Returns whether any active unlocked WC copy in `in_flight` overlaps any
    /// entry currently buffered in `pending_small` (fast O(1) skip when empty
    /// or disjoint from the pending envelope).
    fn pending_overlaps_in_flight(&self) -> bool {
        if self.in_flight_tokens.is_empty() || self.pending_small.is_empty() {
            return false;
        }
        let Some(heap) = &self.heap else {
            return false;
        };
        let start = heap.start;
        let env_from = start.saturating_add(self.pending_min_at as usize);
        let env_to = start.saturating_add(self.pending_max_end as usize);
        if !self.overlaps_in_flight(env_from, env_to) {
            return false;
        }
        self.in_flight.iter().any(|c| {
            let rel_from = c.from.saturating_sub(start) as u64;
            let rel_to = c.to.saturating_sub(start) as u64;
            rel_from < rel_to
                && pending_conflicts(
                    &self.pending_small,
                    self.pending_min_at,
                    self.pending_max_end,
                    rel_from,
                    rel_to,
                    0,
                )
        })
    }

    /// Moves a per-thread [`ShardBuf`] into [`Feed`] under `FEED.lock()` with
    /// zero payload memcpy for shards larger than [`SMALL_SHARD_INLINE_COPY_MAX`]
    /// (and zero-copy O(1) swap whenever `Feed::pending_small` is empty).
    fn merge_shard_buf(&mut self, buf: &mut ShardBuf) -> bool {
        for (dst, src) in self.counts[..2 * EVENTS].iter_mut().zip(buf.counts.iter_mut()) {
            *dst += *src;
            *src = 0;
        }
        if buf.writes.is_empty() {
            buf.scratch.clear();
            return false;
        }
        let shard_bytes = buf.scratch.len();
        let mut min_at = u64::MAX;
        let mut max_end = 0u64;
        for w in &buf.writes {
            min_at = min_at.min(w.at);
            max_end = max_end.max(w.at + u64::from(w.len));
        }
        self.pending_min_at = self.pending_min_at.min(min_at);
        self.pending_max_end = self.pending_max_end.max(max_end);
        self.pending_bytes = self.pending_bytes.saturating_add(shard_bytes);

        if self.pending_small.is_empty() && self.extra_scratches.is_empty() {
            self.scratch.clear();
            std::mem::swap(&mut self.pending_small, &mut buf.writes);
            std::mem::swap(&mut self.scratch, &mut buf.scratch);
            if buf.writes.capacity() == 0 {
                buf.writes = self.take_spare_writes();
            }
            if buf.scratch.capacity() == 0 {
                buf.scratch = self.take_spare_scratch();
            }
        } else if shard_bytes > SMALL_SHARD_INLINE_COPY_MAX
            && self.extra_scratches.len() < MAX_EXTRA_SCRATCHES
        {
            let replacement = self.take_spare_scratch();
            let moved_scratch = std::mem::replace(&mut buf.scratch, replacement);
            self.extra_scratches.push(moved_scratch);
            let chunk_id = self.extra_scratches.len() as u16;
            self.pending_small.reserve(buf.writes.len());
            for mut w in buf.writes.drain(..) {
                w.chunk = chunk_id;
                self.pending_small.push(w);
            }
        } else {
            let base_off = self.scratch.len() as u32;
            self.scratch.extend_from_slice(&buf.scratch);
            buf.scratch.clear();
            self.pending_small.reserve(buf.writes.len());
            for mut w in buf.writes.drain(..) {
                w.scratch_off = w.scratch_off.wrapping_add(base_off);
                w.chunk = 0;
                self.pending_small.push(w);
            }
        }
        true
    }

    fn reset_pending_bounds(&mut self) {
        self.pending_min_at = u64::MAX;
        self.pending_max_end = 0;
    }

    fn recompute_pending_bounds(&mut self) {
        self.reset_pending_bounds();
        for w in &self.pending_small {
            self.pending_min_at = self.pending_min_at.min(w.at);
            self.pending_max_end = self.pending_max_end.max(w.at + u64::from(w.len));
        }
    }

    /// Reserves upload staging pieces for `pending_small` and returns a
    /// [`FlushBatch`] whose WC streaming copies execute unlocked outside `FEED`.
    /// On staging exhaustion (`Err((want, partial))`), any already-reserved
    /// prefix blocks are returned in `partial` to finish unlocked while the
    /// remaining un-flushed writes stay queued in `self.pending_small` /
    /// `self.scratch` for retry after `want.make()`.
    fn reserve_flush_pending(&mut self, made: &mut Option<Made>) -> Result<Option<FlushBatch>, (Want, Option<FlushBatch>)> {
        if self.pending_small.is_empty() {
            return Ok(None);
        }
        let Some(heap) = &self.heap else {
            self.pending_small.clear();
            self.reset_pending_bounds();
            let cleared = std::mem::replace(&mut self.pending_bytes, 0);
            sub_pending_bytes(cleared);
            self.scratch.clear();
            self.extra_scratches.clear();
            return Ok(None);
        };
        let heap_start = heap.start;
        let check_active = {
            #[cfg(feature = "diagnostics")]
            {
                self.model.is_some()
            }
            #[cfg(not(feature = "diagnostics"))]
            {
                false
            }
        };
        // Keep gap bridging disabled while `cards_own` is empty (before the first
        // frame-heap flip registers GPU-written heaps 4 & 5) or when CESIUM_HEAP_CHECK=1
        // is active, so CPU-side gap reads can never overwrite GPU-owned ranges.
        let max_gap = if self.cards_own.is_empty() || check_active { 0 } else { COALESCE_GAP };
        let mut writes = std::mem::take(&mut self.pending_small);
        let mut blocks = std::mem::take(&mut self.coalesced_blocks);
        let scratches = ScratchStore {
            primary: std::mem::take(&mut self.scratch),
            extra: std::mem::take(&mut self.extra_scratches),
        };
        coalesce_spans_into_with_in_flight(
            &mut writes,
            heap_start,
            &self.cards_own,
            &self.in_flight,
            max_gap,
            MAX_SPAN_BYTES,
            MAX_BRIDGED_GAP_BYTES,
            &mut blocks,
        );
        let mut reserved: Vec<FlushBlock> = Vec::with_capacity(blocks.len());
        let mut batch_token: Option<u64> = None;
        for (idx, &block) in blocks.iter().enumerate() {
            let block_len = (block.end - block.start) as usize;
            let Piece { buffer, offset, data, arena } = match self.staging.cut_from(block_len as u64, made) {
                Ok(p) => p,
                Err(want) => {
                    if idx == 0 {
                        // Nothing reserved yet: restore original buffers intact.
                        self.pending_small = writes;
                        self.scratch = scratches.primary;
                        self.extra_scratches = scratches.extra;
                        self.recompute_pending_bounds();
                        blocks.clear();
                        self.coalesced_blocks = blocks;
                        return Err((want, None));
                    }
                    // Extract un-flushed tail into fresh `pending_small`/`scratch`
                    // so the unlocked prefix batch can read the original buffers
                    // safely while the tail waits for retry after `want.make()`.
                    let (rem_writes, rem_scratch) = extract_remaining_writes(&writes[block.first..], &scratches);
                    let staged = self.pending_bytes.saturating_sub(rem_scratch.len());
                    self.pending_bytes = rem_scratch.len();
                    sub_pending_bytes(staged);
                    self.pending_small = rem_writes;
                    self.scratch = rem_scratch;
                    self.recompute_pending_bounds();
                    blocks.clear();
                    self.coalesced_blocks = blocks;
                    let spare_block_buf = self.take_spare_block_buf();
                    let block_buf = std::mem::replace(&mut self.block_buf, spare_block_buf);
                    let batch = FlushBatch {
                        heap_start,
                        writes,
                        scratches,
                        block_buf,
                        blocks: reserved,
                        guard: InFlightGuard::new(batch_token),
                    };
                    return Err((want, Some(batch)));
                }
            };
            let token = match batch_token {
                Some(t) => t,
                None => {
                    let t = self.begin_in_flight();
                    batch_token = Some(t);
                    t
                }
            };
            self.add_in_flight_range(
                token,
                heap_start.saturating_add(block.start as usize),
                heap_start.saturating_add(block.end as usize),
            );
            self.push_queued(buffer, offset, arena, block.start, block_len as u64, Some(token));
            reserved.push(FlushBlock { block, dst: data as usize });
        }
        self.reset_pending_bounds();
        let staged = std::mem::replace(&mut self.pending_bytes, 0);
        sub_pending_bytes(staged);
        blocks.clear();
        if blocks.capacity() > 65536 {
            blocks.shrink_to(65536);
        }
        self.coalesced_blocks = blocks;
        if reserved.is_empty() {
            self.pending_small = writes;
            self.pending_small.clear();
            self.scratch = scratches.primary;
            self.scratch.clear();
            return Ok(None);
        }
        self.pending_small = self.take_spare_writes();
        self.scratch = self.take_spare_scratch();
        let spare_block_buf = self.take_spare_block_buf();
        let block_buf = std::mem::replace(&mut self.block_buf, spare_block_buf);
        Ok(Some(FlushBatch {
            heap_start,
            writes,
            scratches,
            block_buf,
            blocks: reserved,
            guard: InFlightGuard::new(batch_token),
        }))
    }

    /// Appends a queued copy, coalescing with the previous entry when both
    /// come from the same staging arena, touch contiguously in both upload
    /// offset and card-buffer destination, and share compatible tokens (same
    /// batch token or both already completed).
    fn push_queued(
        &mut self,
        buffer: ID3D12Resource,
        offset: u64,
        arena: Option<usize>,
        at: u64,
        len: u64,
        token: Option<u64>,
    ) {
        if let Some(prev) = self.queued.last_mut()
            && tokens_can_coalesce(prev.token, token, &self.in_flight_tokens)
            && prev.buffer == buffer
            && let Some(merged_len) =
                can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, arena, offset, at, len)
        {
            prev.len = merged_len;
            prev.pieces += 1;
            if let Some(t) = token {
                if let Some(b) = self.in_flight_tokens.iter_mut().rev().find(|b| b.token == t) {
                    b.bytes = b.bytes.saturating_add(len);
                }
            } else {
                prev.token = None;
                self.ready_bytes = self.ready_bytes.saturating_add(len);
                QUEUED_BYTES.store(self.ready_bytes, Ordering::Relaxed);
            }
            return;
        }
        let was_empty = self.queued.is_empty();
        self.queued.push(Queued { buffer, offset, arena, at, len, pieces: 1, token });
        if let Some(t) = token {
            if let Some(b) = self.in_flight_tokens.iter_mut().rev().find(|b| b.token == t) {
                b.bytes = b.bytes.saturating_add(len);
                b.entries += 1;
            }
        } else {
            self.ready_bytes = self.ready_bytes.saturating_add(len);
            self.ready_entries += 1;
            QUEUED_BYTES.store(self.ready_bytes, Ordering::Relaxed);
        }
        if was_empty {
            QUEUED.store(true, Ordering::Release);
        }
    }

    /// Reserves a single direct WC staging cut for `[from, to)` (or copies into
    /// `self.model` synchronously when `CESIUM_HEAP_CHECK=1`). Caller must execute
    /// the returned `(src, dst, len)` via [`take_wc`] outside `FEED` and release
    /// `*batch_token` via [`InFlightGuard`].
    fn reserve_direct(
        &mut self,
        start: usize,
        from: usize,
        to: usize,
        made: &mut Option<Made>,
        batch_token: &mut Option<u64>,
    ) -> Result<Option<(usize, usize, usize)>, Want> {
        let byte_len = to - from;
        let len = byte_len as u64;
        let Piece { buffer, offset, data, arena } = self.staging.cut_from(len, made)?;
        // With the check: taken into the model, and from there into the
        // upload memory (write-combined: not read back).
        #[cfg(feature = "diagnostics")]
        if let Some(model) = &mut self.model {
            let beside = &mut model[from - start..to - start];
            take(from, beside.as_mut_ptr(), byte_len);
            // SAFETY: `data` is mapped write-only WC upload memory of `byte_len` bytes,
            // apart from the model.
            unsafe { crate::safecopy::copy_ram_to_wc(beside.as_ptr(), data, byte_len) };
            self.push_queued(buffer, offset, arena, (from - start) as u64, len, None);
            return Ok(None);
        }
        let token = match *batch_token {
            Some(t) => t,
            None => {
                let t = self.begin_in_flight();
                *batch_token = Some(t);
                t
            }
        };
        self.add_in_flight_range(token, from, to);
        self.push_queued(buffer, offset, arena, (from - start) as u64, len, Some(token));
        Ok(Some((from, data as usize, byte_len)))
    }

    /// Buffers small writes into cached-RAM `self.scratch`, or reserves a direct
    /// WC staging copy to run unlocked outside `FEED`. Returns
    /// [`ReserveStep::NeedFlush`] if `pending_small` must be flushed first or
    /// [`ReserveStep::NeedUpload`] if staging needs more upload memory.
    fn reserve_piece(
        &mut self,
        start: usize,
        from: usize,
        to: usize,
        made: &mut Option<Made>,
        batch_token: &mut Option<u64>,
    ) -> ReserveStep {
        let byte_len = to - from;
        debug_assert!(byte_len > 0);
        if coalesce_on() && byte_len <= SMALL_MAX {
            if pending_over_cap(self.pending_small.len(), self.pending_bytes, byte_len) {
                return ReserveStep::NeedFlush;
            }
            let seq = WRITE_SEQ.0.fetch_add(1, Ordering::AcqRel);
            let scratch_off = self.scratch.len();
            self.scratch.reserve(byte_len);
            // SAFETY: `reserve(byte_len)` guarantees `scratch_off + byte_len <= capacity`;
            // `take()` initializes every byte in `[scratch_off, scratch_off + byte_len)`
            // (falling back to zero-fill on unreadable pages) before `set_len`.
            unsafe {
                take(from, self.scratch.as_mut_ptr().add(scratch_off), byte_len);
                self.scratch.set_len(scratch_off + byte_len);
            }
            #[cfg(feature = "diagnostics")]
            if let Some(model) = &mut self.model {
                model[from - start..to - start].copy_from_slice(&self.scratch[scratch_off..scratch_off + byte_len]);
            }
            let at = (from - start) as u64;
            self.pending_min_at = self.pending_min_at.min(at);
            self.pending_max_end = self.pending_max_end.max(at + byte_len as u64);
            self.pending_bytes = self.pending_bytes.saturating_add(byte_len);
            PENDING_BYTES.0.fetch_add(byte_len, Ordering::Relaxed);
            self.pending_small.push(SmallWrite {
                at,
                seq,
                scratch_off: scratch_off as u32,
                len: byte_len as u32,
                chunk: 0,
            });
            if self.pending_small.len() == 1 {
                QUEUED.store(true, Ordering::Release);
            }
            return ReserveStep::Buffered;
        }
        // Preserve strict chronological ordering only when the direct large
        // write overlaps or lies within a bridgeable gap of buffered writes.
        let rel_from = (from - start) as u64;
        let rel_to = (to - start) as u64;
        let pad = if self.cards_own.is_empty() { 0 } else { COALESCE_GAP };
        if !self.pending_small.is_empty()
            && pending_conflicts(
                &self.pending_small,
                self.pending_min_at,
                self.pending_max_end,
                rel_from,
                rel_to,
                pad,
            )
        {
            return ReserveStep::NeedFlush;
        }
        match self.reserve_direct(start, from, to, made, batch_token) {
            Ok(Some((src, dst, len))) => ReserveStep::Direct { src, dst, len },
            Ok(None) => ReserveStep::Synced,
            Err(want) => ReserveStep::NeedUpload(want),
        }
    }
}

/// No upload memory could be made for a range of the heap: it did not go
/// up (said once).
fn no_upload_memory() {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::warn!("the fed graphics heap: no upload memory; a range did not go up (said once)"));
}

/// The fed heap `shadow` (`Shadow::fed`) is made: it is registered, and its
/// whole range goes up from title memory, under the feed's lock (an
/// announcement is then either before it, and inside it, or after it, and
/// queued). Its upload memory is made first with no lock held
/// ([`Feed`]); the lock is then taken again, and if another fill came first
/// what was made is dropped with the lock let go. False if no upload memory
/// could be had for it (the heap is then not fed), or if another fill came
/// first.
pub(crate) fn fill(shadow: &Arc<Shadow>) -> bool {
    let (start, len) = shadow.span();
    let (start, end) = (start as usize, (start + len) as usize);
    let mut made: Option<Made> = None;
    loop {
        let mut feed = wait_feed_while(feed(), |f| f.heap.is_none() && !f.in_flight_tokens.is_empty());
        if feed.heap.is_some() {
            drop(feed);
            drop(made);
            return false;
        }
        #[cfg(feature = "diagnostics")]
        if check_on() {
            feed.model = Some(vec![0; end - start]);
        }
        let mut batch_token = None;
        let direct = match feed.reserve_direct(start, start, end, &mut made, &mut batch_token) {
            Ok(direct) => direct,
            Err(want) => {
                #[cfg(feature = "diagnostics")]
                {
                    feed.model = None;
                }
                drop(feed);
                drop(made.take());
                match want.make() {
                    Some(m) => {
                        made = Some(m);
                        continue;
                    }
                    None => {
                        no_upload_memory();
                        return false;
                    }
                }
            }
        };
        let mut feed = if let Some((src, dst, byte_len)) = direct {
            let mut guard = InFlightGuard::new(batch_token);
            drop(feed);
            take_wc(src, dst as *mut u8, byte_len);
            let mut reacquired = crate::heapfeed::feed();
            guard.finish_with(&mut reacquired);
            reacquired
        } else {
            feed
        };
        #[cfg(feature = "diagnostics")]
        if check_on() {
            tracing::debug!(
                "the fed graphics heap's check (CESIUM_HEAP_CHECK=1): title memory against what went up, at each flip and at \
                 each list's submission over the ranges its binds read"
            );
        }
        feed.heap = Some(Heap { start, end, shadow: shadow.clone() });
        // (Before the range: a caller that finds the range finds the copy.)
        let _ = FED.set(shadow.clone());
        RANGE[0].store(start as u64, Ordering::Release);
        RANGE[1].store(end as u64, Ordering::Release);
        drop(feed);
        drop(made);
        tracing::info!(
            "the title's graphics heap {start:#x}+{len:#x}: one buffer in the card's memory, fed from title memory at the \
             title's announcements through the copy queue; nothing compared, nothing fetched back, no guards"
        );
        return true;
    }
}

/// The fed heap, if it holds title memory `[start, start + len)`: another
/// title buffer inside the heap's shares its copy. Lock-free via [`FED`] and
/// [`RANGE`] (set once in [`fill`] before [`RANGE`] is published).
pub(crate) fn holding(start: u64, len: u64) -> Option<Arc<Shadow>> {
    holds(start, len).then(|| FED.get().cloned()).flatten()
}

/// Whether title memory `[at, at + len)` lies in the fed heap (two loads).
pub(crate) fn holds(at: u64, len: u64) -> bool {
    let end = RANGE[1].load(Ordering::Acquire);
    end != 0 && at >= RANGE[0].load(Ordering::Acquire) && at.saturating_add(len) <= end
}

/// The fed heap's copy once its card buffer is made, with no lock: it is
/// made once and never let go (the feed holds it for the run), so what
/// is made on its buffer or answers with it needs no count of its own.
static FED: OnceLock<Arc<Shadow>> = OnceLock::new();

/// [`FED`], if title memory `[at, at + len)` lies in the fed heap.
pub(crate) fn copy_holding(at: u64, len: u64) -> Option<&'static Arc<Shadow>> {
    if !holds(at, len) {
        return None;
    }
    FED.get()
}

/// The card buffer, with the title range it is of (start, bytes), once it
/// is made. Lock-free: `fill` initializes [`FED`] and `RANGE[0]` before
/// releasing `RANGE[1]`.
pub(crate) fn card_buffer() -> Option<(ID3D12Resource, u64, u64)> {
    let end = RANGE[1].load(Ordering::Acquire);
    if end == 0 {
        return None;
    }
    let start = RANGE[0].load(Ordering::Acquire);
    let fed = FED.get()?;
    Some((fed.buffer.clone(), start, end - start))
}

const OUTSIDE_INLINE: usize = 4;

/// Stack-first storage for the disjoint pieces returned by [`outside`].
/// `cards_own` holds only frame heaps 4 and 5 (typically 2–4 ranges), so
/// announcements never heap-allocate under `FEED`.
struct OutsidePieces {
    inline: [(usize, usize); OUTSIDE_INLINE],
    inline_len: usize,
    spilled: Vec<(usize, usize)>,
}

impl OutsidePieces {
    #[inline]
    fn new() -> Self {
        Self { inline: [(0, 0); OUTSIDE_INLINE], inline_len: 0, spilled: Vec::new() }
    }

    #[inline]
    fn push(&mut self, piece: (usize, usize)) {
        if self.inline_len < OUTSIDE_INLINE {
            self.inline[self.inline_len] = piece;
            self.inline_len += 1;
        } else {
            self.spilled.push(piece);
        }
    }

    #[cfg(any(feature = "diagnostics", test))]
    fn iter(&self) -> impl Iterator<Item = &(usize, usize)> {
        self.inline[..self.inline_len].iter().chain(self.spilled.iter())
    }
}

struct OutsideIntoIter {
    inline: [(usize, usize); OUTSIDE_INLINE],
    inline_idx: usize,
    inline_len: usize,
    spilled: std::vec::IntoIter<(usize, usize)>,
}

impl Iterator for OutsideIntoIter {
    type Item = (usize, usize);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.inline_idx < self.inline_len {
            let item = self.inline[self.inline_idx];
            self.inline_idx += 1;
            Some(item)
        } else {
            self.spilled.next()
        }
    }
}

impl IntoIterator for OutsidePieces {
    type Item = (usize, usize);
    type IntoIter = OutsideIntoIter;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        OutsideIntoIter {
            inline: self.inline,
            inline_idx: 0,
            inline_len: self.inline_len,
            spilled: self.spilled.into_iter(),
        }
    }
}

/// Stack-first storage for direct WC copy descriptors reserved inside [`written`].
/// `outside()` yields at most 3 pieces for the title's 2 `cards_own` ranges, so
/// 99.9%+ of announcements perform zero heap allocations.
const DIRECT_COPIES_INLINE: usize = 4;

struct DirectCopies {
    inline: [(usize, usize, usize); DIRECT_COPIES_INLINE],
    inline_len: usize,
    overflow: Option<Vec<(usize, usize, usize)>>,
}

impl DirectCopies {
    #[inline]
    fn new() -> Self {
        Self { inline: [(0, 0, 0); DIRECT_COPIES_INLINE], inline_len: 0, overflow: None }
    }

    #[inline]
    fn clear(&mut self) {
        self.inline_len = 0;
        if let Some(v) = &mut self.overflow {
            v.clear();
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.inline_len == 0
    }

    #[inline]
    fn push(&mut self, item: (usize, usize, usize)) {
        if self.inline_len < DIRECT_COPIES_INLINE {
            self.inline[self.inline_len] = item;
            self.inline_len += 1;
        } else {
            self.overflow.get_or_insert_with(Vec::new).push(item);
        }
    }

    #[inline]
    fn for_each(&self, mut f: impl FnMut((usize, usize, usize))) {
        for &item in &self.inline[..self.inline_len] {
            f(item);
        }
        if let Some(v) = &self.overflow {
            for &item in v {
                f(item);
            }
        }
    }
}

/// `[from, to)` without the ranges in `skip` (sorted and apart), in order.
#[inline]
fn outside(from: usize, to: usize, skip: &[(usize, usize)]) -> OutsidePieces {
    let mut out = OutsidePieces::new();
    if from >= to {
        return out;
    }
    if skip.is_empty() || to <= skip[0].0 || from >= skip[skip.len() - 1].1 {
        out.push((from, to));
        return out;
    }
    let mut at = from;
    for &(a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
        if at >= to {
            break;
        }
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// These bytes of title memory, `[address, address + len)`, are final now
/// (`event`: what the title's announcement was). Cut to the heap's range:
/// their copy into the card buffer is queued, with the bytes as they are
/// now, ahead of the next host submission; what lies in the card's own
/// ranges ([`cards_own`]) is refused (counted). Before the card buffer is
/// made they are dropped (counted): its first fill carries them. Called
/// from any title thread.
///
/// Where a range needs upload memory not yet made, the feed's lock is let
/// go while it is made ([`Feed`]) and the announcement goes on from that
/// range with the lock taken again, the ranges worked out again with the
/// card's own ranges as they are then. Each range's bytes are taken and
/// its copy queued in one section of the lock, so a later copy of the same
/// bytes holds later bytes.
/// Drains a single per-thread [`ThreadShard`] into `feed` under `FEED.lock()`.
/// Strict lock order: `FEED -> (optional SHARDS) -> shard.inner`.
fn drain_one_shard_locked(feed: &mut Feed, shard: &ThreadShard) {
    let mut buf = shard.inner.lock().unwrap_or_else(|e| e.into_inner());
    let had_writes = feed.merge_shard_buf(&mut buf);
    shard.bytes.store(0, Ordering::Relaxed);
    if had_writes {
        // Publish `QUEUED = true` BEFORE decrementing `ACTIVE_SHARDS_WITH_DATA`
        // so `queued()` (`ACTIVE != 0 || QUEUED`) never sees a false empty gap.
        QUEUED.store(true, Ordering::Release);
    }
    if shard.has_writes.swap(false, Ordering::AcqRel) {
        ACTIVE_SHARDS_WITH_DATA.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Drains all non-empty per-thread shards into `feed` under `FEED.lock()`.
/// When `force_all` is `false`, empty shards are skipped with a single atomic
/// read and zero mutex locks; `force_all = true` (used only when `cards_own`
/// changes) locks every registered shard to synchronize with in-flight seqlock
/// validations.
fn drain_all_shards_locked(feed: &mut Feed, force_all: bool) {
    if !force_all && ACTIVE_SHARDS_WITH_DATA.0.load(Ordering::Acquire) == 0 {
        return;
    }
    let shards = SHARDS.lock().unwrap_or_else(|e| e.into_inner());
    for shard in shards.iter() {
        if !force_all && !shard.has_writes.load(Ordering::Acquire) {
            continue;
        }
        drain_one_shard_locked(feed, shard);
    }
}

/// Hands off a thread's full [`ThreadShard`] into [`Feed`] under `FEED.lock()`
/// (respecting `FEED -> shard.inner`) and either wakes `cesium-copyfeed` to stage
/// asynchronously off-thread or stages synchronously when `Feed` hits its hard
/// pending cap (or when async copyfeed is disabled).
fn flush_own_shard(shard: &ThreadShard) {
    let mut made: Option<Made> = None;
    let mut queued_grew = false;
    let mut wake_copyfeed = false;
    loop {
        let mut guard = feed();
        if shard.has_writes.load(Ordering::Acquire) {
            drain_one_shard_locked(&mut guard, shard);
        }
        let over_cap = !guard.pending_small.is_empty()
            && pending_over_cap(guard.pending_small.len(), guard.pending_bytes, 0);
        let async_on = crate::host::async_copyfeed_active();
        let should_stage = !guard.pending_small.is_empty()
            && (over_cap || (!async_on && guard.pending_bytes >= EARLY_BYTES as usize));
        if !should_stage {
            wake_copyfeed = pending_bytes() >= STAGE_WAKE_BYTES;
            drop(guard);
            drop(made);
            break;
        }
        // Drain every shard before staging so global `seq` ordering is complete.
        drain_all_shards_locked(&mut guard, false);
        let cutoff = guard.next_token;
        guard = wait_feed_while(guard, |f| {
            f.draining > 0
                || has_in_flight_before(&f.in_flight_tokens, cutoff)
                || f.pending_overlaps_in_flight()
        });
        if guard.pending_small.is_empty() {
            drop(guard);
            drop(made);
            break;
        }
        match guard.reserve_flush_pending(&mut made) {
            Ok(batch) => {
                drop(guard);
                drop(made.take());
                if let Some(b) = batch {
                    queued_grew = true;
                    b.execute_and_finish();
                }
                break;
            }
            Err((want, partial)) => {
                drop(guard);
                if let Some(b) = partial {
                    queued_grew = true;
                    b.execute_and_finish();
                }
                drop(made.take());
                match want.make() {
                    Some(m) => {
                        made = Some(m);
                        continue;
                    }
                    None => {
                        no_upload_memory();
                        break;
                    }
                }
            }
        }
    }
    if queued_grew {
        try_early(QUEUED_BYTES.load(Ordering::Relaxed), crate::host::heap_early);
    } else if wake_copyfeed {
        crate::host::wake_copyfeed_heap();
    }
}

/// Lock-free per-thread fast path for small writes (`len <= SMALL_MAX`) when
/// `CESIUM_HEAPFEED_SHARD` and `CESIUM_HEAP_COALESCE` are enabled and `CESIUM_HEAP_CHECK`
/// is off. Copies title bytes into the calling thread's private [`ThreadShard`]
/// completely outside `FEED.lock()`, returning `false` to fall back to the
/// synchronous `FEED.lock()` path whenever `cards_own` overlaps or is updating.
fn try_written_sharded(start: usize, from: usize, to: usize, event: Event) -> bool {
    let byte_len = to - from;
    let (flush_target, should_wake): (Option<Arc<ThreadShard>>, bool) = match SHARD.try_with(|cell| {
        let handle = cell.get_or_init(|| {
            let shard = Arc::new(ThreadShard {
                inner: Mutex::new(ShardBuf::new()),
                has_writes: AtomicBool::new(false),
                bytes: AtomicUsize::new(0),
            });
            SHARDS.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::clone(&shard));
            ShardHandle { shard }
        });
        let shard = &handle.shard;
        let mut buf = shard.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(s1) = CARDS_OWN_SNAP.try_check_disjoint(from, to) else {
            return Err(());
        };
        let seq = WRITE_SEQ.0.fetch_add(1, Ordering::AcqRel);
        let old_len = buf.scratch.len();
        buf.scratch.reserve(byte_len);
        // SAFETY: `reserve(byte_len)` guarantees `old_len + byte_len <= capacity`;
        // `take()` initializes every byte in `[old_len, old_len + byte_len)`
        // (falling back to zero-fill on unreadable pages) before `set_len`.
        unsafe {
            take(from, buf.scratch.as_mut_ptr().add(old_len), byte_len);
            buf.scratch.set_len(old_len + byte_len);
        }
        if CARDS_OWN_SNAP.seq.load(Ordering::SeqCst) != s1 {
            buf.scratch.truncate(old_len);
            return Err(());
        }
        let at = (from - start) as u64;
        buf.writes.push(SmallWrite {
            at,
            seq,
            scratch_off: old_len as u32,
            len: byte_len as u32,
            chunk: 0,
        });
        buf.counts[2 * event as usize] += 1;
        buf.counts[2 * event as usize + 1] += byte_len as u64;
        let queued_bytes = buf.scratch.len();
        shard.bytes.store(queued_bytes, Ordering::Relaxed);
        if !shard.has_writes.load(Ordering::Relaxed) {
            shard.has_writes.store(true, Ordering::Release);
            ACTIVE_SHARDS_WITH_DATA.0.fetch_add(1, Ordering::Release);
        }
        let prev_pending = PENDING_BYTES.0.fetch_add(byte_len, Ordering::Relaxed);
        let now_pending = prev_pending.saturating_add(byte_len);
        let should_flush = queued_bytes >= SHARD_FLUSH_BYTES || buf.writes.len() >= SHARD_FLUSH_WRITES;
        let wake = !should_flush && crossed_stage_wake(prev_pending, now_pending);
        drop(buf);
        Ok((should_flush.then(|| Arc::clone(shard)), wake))
    }) {
        Ok(Ok(res)) => res,
        Ok(Err(())) | Err(_) => return false,
    };
    if let Some(shard) = flush_target {
        flush_own_shard(&shard);
    } else if should_wake {
        crate::host::wake_copyfeed_heap();
    }
    true
}

pub fn written(address: usize, len: usize, event: Event) {
    if len == 0 || !on() {
        return;
    }
    let end = address.saturating_add(len);
    // Outside the heap, once its range is known: no lock.
    let (start, stop) = (RANGE[0].load(Ordering::Acquire) as usize, RANGE[1].load(Ordering::Acquire) as usize);
    if stop != 0 {
        if address >= stop || end <= start {
            return;
        }
        let from = address.max(start);
        let to = end.min(stop);
        let byte_len = to - from;
        #[cfg(feature = "diagnostics")]
        let allow_shard = !check_on();
        #[cfg(not(feature = "diagnostics"))]
        let allow_shard = true;
        if allow_shard
            && byte_len <= SMALL_MAX
            && coalesce_on()
            && crate::perf_flags::heapfeed_shard()
            && try_written_sharded(start, from, to, event)
        {
            return;
        }
    }
    // Where the bytes not yet queued begin, and upload memory made for the
    // range there.
    let mut at = address;
    let mut made: Option<Made> = None;
    // Whether this announcement is counted among those refused in part.
    let mut refused = false;
    // Whether this call actually pushed ready bytes into `queued` (direct WC
    // copy, flush of `pending_small`, or diagnostics `model`), avoiding futile
    // `try_early` lock contention on small buffered writes.
    let mut queued_grew = false;
    let mut buffered_small = false;
    let mut direct_copies = DirectCopies::new();
    loop {
        direct_copies.clear();
        let mut guard = feed();
        #[cfg(feature = "diagnostics")]
        let held = std::time::Instant::now();
        let Some(heap) = &guard.heap else {
            guard.counts[DROPPED] += 1;
            guard.counts[DROPPED + 1] += len as u64;
            drop(guard);
            drop(made);
            return;
        };
        let (start, from, to) = (heap.start, at.max(heap.start), end.min(heap.end));
        let mut flush_batch: Option<FlushBatch> = None;
        let mut wanted: Option<(Want, usize)> = None;
        let mut resume_at: Option<usize> = None;
        let mut batch_token: Option<u64> = None;
        if from < to {
            guard = wait_feed_while(guard, |f| f.draining > 0 || f.overlaps_in_flight(from, to));
            // Drain all per-thread shards before checking `pending_conflicts` or
            // reserving a direct/slow-path write so strict `seq` order holds across shards.
            drain_all_shards_locked(&mut guard, false);
            let pieces = outside(from, to, &guard.cards_own);
            let mut kept = 0usize;
            for (a, b) in pieces {
                match guard.reserve_piece(start, a, b, &mut made, &mut batch_token) {
                    ReserveStep::Buffered => {
                        buffered_small = true;
                        kept += b - a;
                        guard.counts[2 * event as usize] += 1;
                        guard.counts[2 * event as usize + 1] += (b - a) as u64;
                        // With the check: the differing runs this covers are stated.
                        #[cfg(feature = "diagnostics")]
                        if let Feed { follow, model: Some(model), .. } = &mut *guard {
                            follow.stated(a, b, event, model, start);
                        }
                    }
                    ReserveStep::Synced => {
                        queued_grew = true;
                        kept += b - a;
                        guard.counts[2 * event as usize] += 1;
                        guard.counts[2 * event as usize + 1] += (b - a) as u64;
                        // With the check: the differing runs this covers are stated.
                        #[cfg(feature = "diagnostics")]
                        if let Feed { follow, model: Some(model), .. } = &mut *guard {
                            follow.stated(a, b, event, model, start);
                        }
                    }
                    ReserveStep::Direct { src, dst, len } => {
                        queued_grew = true;
                        direct_copies.push((src, dst, len));
                        kept += b - a;
                        guard.counts[2 * event as usize] += 1;
                        guard.counts[2 * event as usize + 1] += (b - a) as u64;
                    }
                    ReserveStep::NeedFlush => {
                        resume_at = Some(a);
                        if batch_token.is_none() {
                            drain_all_shards_locked(&mut guard, false);
                            let cutoff = guard.next_token;
                            guard = wait_feed_while(guard, |f| {
                                f.draining > 0
                                    || has_in_flight_before(&f.in_flight_tokens, cutoff)
                                    || f.pending_overlaps_in_flight()
                            });
                            match guard.reserve_flush_pending(&mut made) {
                                Ok(batch) => flush_batch = batch,
                                Err((want, partial)) => {
                                    flush_batch = partial;
                                    wanted = Some((want, a));
                                }
                            }
                        }
                        break;
                    }
                    ReserveStep::NeedUpload(want) => {
                        wanted = Some((want, a));
                        break;
                    }
                }
            }
            // The card's own bytes passed over in this section.
            let stop_at = wanted.as_ref().map(|w| w.1).or(resume_at).unwrap_or(to);
            let passed = stop_at - from;
            if kept < passed {
                if !refused {
                    guard.counts[REFUSED] += 1;
                    refused = true;
                }
                guard.counts[REFUSED + 1] += (passed - kept) as u64;
            }
        }
        let direct_guard = InFlightGuard::new(batch_token);
        drop(guard);
        #[cfg(feature = "diagnostics")]
        HELD_US_COUNT.fetch_add(held.elapsed().as_micros() as u64, Ordering::Relaxed);
        // Copy reserved direct WC pieces completely lock-free in parallel.
        if !direct_copies.is_empty() {
            direct_copies.for_each(|(src, dst, byte_len)| {
                take_wc(src, dst as *mut u8, byte_len);
            });
            drop(direct_guard);
        }
        if let Some(batch) = flush_batch {
            queued_grew = true;
            batch.execute_and_finish();
        }
        // Made for a range that came out otherwise: dropped unlocked.
        drop(made.take());
        if let Some((want, a)) = wanted {
            match want.make() {
                Some(m) => {
                    made = Some(m);
                    at = a;
                    continue;
                }
                None => {
                    no_upload_memory();
                    return;
                }
            }
        }
        if let Some(a) = resume_at {
            at = a;
            continue;
        }
        if queued_grew {
            try_early(QUEUED_BYTES.load(Ordering::Relaxed), crate::host::heap_early);
        } else if buffered_small && pending_bytes() >= STAGE_WAKE_BYTES {
            crate::host::wake_copyfeed_heap();
        }
        return;
    }
}

/// The layer itself wrote title memory `[at, at + len)` on the CPU (a value
/// a title list writes when it has run, what a card wrote put back, a title
/// copy carried out in memory: `crate::watch::our_write`,
/// `crate::queue::Written`): what of it lies in the fed heap goes up to the
/// card buffer as an announcement does, since title memory is the truth of
/// every byte the CPU writes there.
pub(crate) fn layer_wrote(at: usize, len: usize) {
    let (start, end) = (RANGE[0].load(Ordering::Acquire) as usize, RANGE[1].load(Ordering::Acquire) as usize);
    if end != 0 && at < end && at.saturating_add(len) > start {
        written(at, len, Event::Layer);
    }
}

/// The set of title address ranges `[from, to)` the card alone writes (the
/// title's frame heaps 4 and 5) is now `ranges`: what an announcement holds
/// there is refused ([`written`]). The hooks tell it at each frame flip.
pub fn cards_own(ranges: &[(usize, usize)]) {
    let mut own: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(a, b)| a < b).collect();
    own.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(own.len());
    for (a, b) in own {
        match joined.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => joined.push((a, b)),
        }
    }
    let mut guard = feed();
    let mut drain_guard = DrainGuard::enter(&mut guard);
    guard = wait_feed_while(guard, |f| !f.in_flight_tokens.is_empty());
    if guard.cards_own != joined {
        CARDS_OWN_SNAP.begin_update();
        drain_all_shards_locked(&mut guard, true);
        guard.cards_own = joined;
        CARDS_OWN_SNAP.finish_update(&guard.cards_own);
    } else {
        drain_all_shards_locked(&mut guard, false);
    }
    drain_guard.leave_with(&mut guard);
}

/// The heap's named parts are now `named` (the title's frame heaps' buffers
/// and pools, as the hooks know them): the check reports the bytes that
/// differ by them. The hooks tell it at each frame flip.
pub fn regions(named: &[Region]) {
    #[cfg(feature = "diagnostics")]
    if check_on() {
        let mut feed = feed();
        if feed.regions.len() != named.len() || feed.regions.iter().zip(named).any(|(a, b)| (a.from, a.to) != (b.from, b.to)) {
            feed.regions = named.to_vec();
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = named;
}

/// The title's frame heaps flipped (after the flip's own [`written`]
/// calls): with the check, title memory is compared with what went up, the
/// flip is counted ([`FLIPS`]), and the differing ranges of lists' reads
/// that are followed far enough are settled ([`Follow::flipped`]).
pub fn flipped() {
    #[cfg(feature = "diagnostics")]
    crate::passrec::flip();
    #[cfg(feature = "diagnostics")]
    if check_on() && on() {
        check();
        let flips = FLIPS.fetch_add(1, Ordering::Relaxed) + 1;
        let lines = feed().follow.flipped(flips);
        for line in lines {
            tracing::debug!("{line}");
        }
    }
}

/// The check's counts since the last report: flips checked, bytes that
/// differed, the 4 KiB pages they lay in, and of the bytes those in the
/// card's own ranges.
#[cfg(feature = "diagnostics")]
static CHECKED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// At a flip, with the check: title memory over the heap's range but the
/// transient pool against the model, under the feed's lock (no announcement
/// changes either meanwhile). One line when something differs: the bytes,
/// the 4 KiB pages they lie in, those in the card's own ranges, and the
/// first sixteen differing bytes with what went up and what is there now.
#[cfg(feature = "diagnostics")]
fn check() {
    const CHUNK: usize = 1 << 20;
    let mut feed = wait_feed_while(feed(), |f| !f.in_flight_tokens.is_empty());
    drain_all_shards_locked(&mut feed, false);
    let (Some(heap), Some(model)) = (&feed.heap, &feed.model) else { return };
    let transient = (TRANSIENT[0].load(Ordering::Relaxed) as usize, TRANSIENT[1].load(Ordering::Relaxed) as usize);
    // Not before the transient pool is known: its pages would be compared.
    if transient.0 >= transient.1 {
        return;
    }
    let skip = [transient];
    // The bytes that differ, by named part; the last count is of those in
    // none.
    let mut by_part = vec![0u64; feed.regions.len() + 1];
    let own = |at: usize| {
        let i = feed.cards_own.partition_point(|&(_, b)| b <= at);
        feed.cards_own.get(i).is_some_and(|&(a, _)| a <= at)
    };
    let mut now = vec![0u8; CHUNK];
    let (mut bytes, mut pages, mut in_own, mut unread) = (0u64, 0u64, 0u64, 0u64);
    let mut last_page = usize::MAX;
    // The first differing bytes: the address, what went up, what title
    // memory holds.
    let mut first: Vec<(usize, u8, u8)> = Vec::new();
    for (a, b) in outside(heap.start, heap.end, &skip) {
        let mut at = a;
        while at < b {
            let n = (b - at).min(CHUNK);
            let now = &mut now[..n];
            if !crate::safecopy::copy_known(at as *const u8, now.as_mut_ptr(), n) && !crate::host::read_title(at as *const u8, now) {
                unread += n as u64;
                at += n;
                continue;
            }
            let was = &model[at - heap.start..at - heap.start + n];
            if now != was {
                for (i, (&is, &went)) in now.iter().zip(was).enumerate().filter(|(_, (x, y))| x != y) {
                    let address = at + i;
                    bytes += 1;
                    if address >> 12 != last_page {
                        last_page = address >> 12;
                        pages += 1;
                    }
                    in_own += u64::from(own(address));
                    let part = feed.regions.iter().position(|r| (r.from..r.to).contains(&address));
                    by_part[part.unwrap_or(feed.regions.len())] += 1;
                    if first.len() < 16 {
                        first.push((address, went, is));
                    }
                }
            }
            at += n;
        }
    }
    let parts: Vec<String> = by_part
        .iter()
        .enumerate()
        .filter(|(_, n)| **n > 0)
        .map(|(i, n)| format!("{} {n}", feed.regions.get(i).map_or("elsewhere in the heap", |r| r.name)))
        .collect();
    drop(feed);
    for (c, v) in CHECKED.iter().zip([1, bytes, pages, in_own]) {
        c.fetch_add(v, Ordering::Relaxed);
    }
    if bytes > 0 || unread > 0 {
        let first: Vec<String> = first.iter().map(|(a, went, is)| format!("{a:#x} {went:02x}>{is:02x}")).collect();
        tracing::debug!(
            "the fed graphics heap at the flip: {bytes} bytes of title memory differ from what went up, in {pages} pages \
             of 4 KiB, {in_own} of them in the card's own ranges; by part: {}; the first (address, the byte that went \
             up > the byte there now) {}; {unread} bytes could not be read",
            parts.join(", "),
            first.join(", ")
        );
    }
}

/// The frame heaps' flips since the check began ([`flipped`]): the clock
/// the check measures lists and announcements by. The title records the
/// lists of frame k between the flip that begins k and the next one, and
/// states frame k's frame-heap bytes final at its write-back job (after
/// the first flip) and at the next flip's ranges.
#[cfg(feature = "diagnostics")]
static FLIPS: AtomicU64 = AtomicU64::new(0);

/// A program whose bind asked for a range: its stage and the first 8 bytes
/// of its hash, as other lines print programs.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Program {
    stage: &'static str,
    hash: u64,
}

#[cfg(feature = "diagnostics")]
fn program_words(program: Option<Program>) -> String {
    match program {
        Some(p) => format!("{} {:016x}", p.stage, p.hash),
        None => "no program (a bind outside a stage's roots and tables)".to_owned(),
    }
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// With the check: the program whose stage this thread binds
    /// ([`Binding`]).
    static PROGRAM: std::cell::Cell<Option<Program>> = const { std::cell::Cell::new(None) };
    /// With the check: the submission this thread prepares: its host
    /// queue ([`Submitting`], `usize::MAX` none), and whether its lists are
    /// a part a queue held behind a wait and released ([`Released`]).
    static SUBMITTING: std::cell::Cell<(usize, bool)> = const { std::cell::Cell::new((usize::MAX, false)) };
}

/// With the check, while a stage of a draw or dispatch is bound
/// (`crate::draw`, `State::bind`): the asks of the fed heap this thread
/// makes meanwhile are that stage's program's. Nothing without the check.
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Binding(Option<Option<Program>>);

#[cfg(feature = "diagnostics")]
impl Binding {
    /// The stage `stage` of the program whose hash is `hash` (as logged).
    pub(crate) fn stage(stage: &'static str, hash: &str) -> Binding {
        if !check_on() {
            return Binding(None);
        }
        let hash = hash.get(..16).and_then(|h| u64::from_str_radix(h, 16).ok()).unwrap_or(0);
        Binding(Some(PROGRAM.replace(Some(Program { stage, hash }))))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Binding {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            PROGRAM.set(before);
        }
    }
}

/// With the check, while `Host::submit` prepares a submission on this
/// thread: the host queue its lists go to (`crate::queues`).
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Submitting(Option<usize>);

#[cfg(feature = "diagnostics")]
impl Submitting {
    pub(crate) fn to(queue: usize) -> Submitting {
        if !check_on() {
            return Submitting(None);
        }
        let (before, held) = SUBMITTING.get();
        SUBMITTING.set((queue, held));
        Submitting(Some(before))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Submitting {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            SUBMITTING.set((before, SUBMITTING.get().1));
        }
    }
}

/// With the check, while a part a queue held behind a wait is submitted
/// (`crate::queue::release_held`): its lists are such a part.
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Released(Option<bool>);

#[cfg(feature = "diagnostics")]
impl Released {
    pub(crate) fn part() -> Released {
        if !check_on() {
            return Released(None);
        }
        let (queue, before) = SUBMITTING.get();
        SUBMITTING.set((queue, true));
        Released(Some(before))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Released {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            SUBMITTING.set((SUBMITTING.get().0, before));
        }
    }
}

/// Who asked for a range: the bind's kind (`crate::askwhy`), and the
/// program whose bind it was.
#[cfg(feature = "diagnostics")]
type Asker = (&'static str, Option<Program>);

/// With the check: the ranges of the fed heap a list's binds read (each
/// ask of the fed heap's copy, `Shadow::refresh`), each once, compared with
/// the model at the list's submission ([`Reads::check`]). Left out: asks
/// that declare no size, asks of what the card writes (unordered views, a
/// copy's destination), asks spanning a whole copy, and asks of more than
/// [`reads::WIDEST`] bytes (a view of a pool, a frame heap or the heap
/// itself that its stage reads a part of by an index: most of it is other
/// lists' memory, some still being written), each counted. A range asked
/// for twice in a list is its first asker's.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(crate) struct Reads {
    /// The first address, the bytes, and who asked.
    ranges: Vec<(u64, u64, Asker)>,
    seen: std::collections::HashSet<(u64, u64)>,
    /// [`FLIPS`] when the first range was noted: the frame the list's
    /// binds were recorded in.
    recorded: u64,
}

/// The reads' counts since the last report: ranges compared and their
/// bytes; ranges that differed, their differing bytes, and of the ranges
/// those in the transient pool; asks left out for no size, for their kind;
/// ranges cut for the card's own memory; ranges that could not be read;
/// asks left out for their width.
#[cfg(feature = "diagnostics")]
static READS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
#[cfg(feature = "diagnostics")]
mod reads {
    pub(super) const RANGES: usize = 0;
    pub(super) const BYTES: usize = 1;
    pub(super) const DIFFER: usize = 2;
    pub(super) const DIFFER_BYTES: usize = 3;
    pub(super) const DIFFER_TRANSIENT: usize = 4;
    pub(super) const NO_SIZE: usize = 5;
    pub(super) const KIND: usize = 6;
    pub(super) const OWN: usize = 7;
    pub(super) const UNREAD: usize = 8;
    pub(super) const WIDE: usize = 9;
    /// The bytes of the widest ask compared.
    pub(super) const WIDEST: u64 = 1 << 20;
    /// The differing ranges said in full between two reports, at most:
    /// this many for each part of the heap, none of them said before (the
    /// ranges of a run's start do not use up the world's).
    pub(super) const SAID_MOST: u32 = 8;
    /// And in a whole run, at most: each differing range is looked for
    /// among those said.
    pub(super) const SAID_IN_ALL: usize = 1024;
    /// The readers the report names, the most differing ranges first.
    pub(super) const READERS_SAID: usize = 16;
}

/// The list being submitted, for the check ([`Reads::check`]): its host
/// queue (`usize::MAX`: not known), whether it is a part a queue held and
/// released, its submission's number (`crate::host::started`), and
/// [`FLIPS`] when its binds were recorded.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Sent {
    queue: usize,
    held: bool,
    number: u64,
    recorded: u64,
}

/// A reader of a differing range in the tally: who asked, the heap's part,
/// the host queue, whether the list was a released part, and whether it was
/// submitted after a flip that followed the recording of its binds.
#[cfg(feature = "diagnostics")]
type ReaderKey = (Asker, &'static str, usize, bool, bool);

/// The differing ranges and their differing bytes since the last report, by
/// reader.
#[cfg(feature = "diagnostics")]
static READS_BY: Mutex<Vec<(ReaderKey, (u64, u64))>> = Mutex::new(Vec::new());

/// The differing ranges said in full so far (their first address and
/// bytes), and how many of each part of the heap since the last report
/// ([`reads::SAID_MOST`]).
#[cfg(feature = "diagnostics")]
type Said = (Vec<(usize, usize)>, Vec<(&'static str, u32)>);
#[cfg(feature = "diagnostics")]
static READS_SAID: Mutex<Said> = Mutex::new((Vec::new(), Vec::new()));

/// Whether the differing range `[a, b)` in `part` is to be said in full:
/// not said before, and its part's count not full.
#[cfg(feature = "diagnostics")]
fn say(a: usize, b: usize, part: &'static str) -> bool {
    let mut said = READS_SAID.lock().unwrap_or_else(|e| e.into_inner());
    let (ranges, parts) = &mut *said;
    if ranges.len() >= reads::SAID_IN_ALL || ranges.contains(&(a, b - a)) {
        return false;
    }
    let at = match parts.iter().position(|(p, _)| *p == part) {
        Some(at) => at,
        None => {
            parts.push((part, 0));
            parts.len() - 1
        }
    };
    if parts[at].1 >= reads::SAID_MOST {
        return false;
    }
    parts[at].1 += 1;
    ranges.push((a, b - a));
    true
}

#[cfg(feature = "diagnostics")]
impl Reads {
    /// A bind asks for `len` bytes at title address `address` of the fed
    /// heap (cut to the heap's end), by `ask`, for the program this thread
    /// binds ([`Binding`]).
    pub(crate) fn note(&mut self, address: u64, len: u64, ask: crate::askwhy::Ask) {
        use crate::askwhy::Who;
        if matches!(ask.who(), Who::RootUav | Who::TableUav | Who::CopyDest | Who::HeapViews | Who::RtWhole) {
            READS[reads::KIND].fetch_add(1, Ordering::Relaxed);
            return;
        }
        let Some(declared) = ask.declared() else {
            READS[reads::NO_SIZE].fetch_add(1, Ordering::Relaxed);
            return;
        };
        let len = len.min(declared);
        if len > reads::WIDEST {
            READS[reads::WIDE].fetch_add(1, Ordering::Relaxed);
            return;
        }
        if len != 0 && self.seen.insert((address, len)) {
            if self.ranges.is_empty() {
                self.recorded = FLIPS.load(Ordering::Relaxed);
            }
            self.ranges.push((address, len, (ask.who_words(), PROGRAM.get())));
        }
    }

    /// At the list's submission, before the copies queued are sent: each
    /// range's bytes in title memory against the model, the submission
    /// as this thread prepares it ([`Submitting`], [`Released`]).
    pub(crate) fn check(&mut self) {
        if !self.ranges.is_empty() {
            let (queue, held) = SUBMITTING.get();
            compare(&self.ranges, Sent { queue, held, number: crate::host::started(), recorded: self.recorded });
        }
        self.ranges.clear();
        self.seen.clear();
    }

    /// At the list's reset.
    pub(crate) fn reuse(&mut self) {
        use crate::host::Reuse;
        self.ranges.reuse();
        self.seen.reuse();
    }
}

/// Differing bytes less than this far apart are one run.
#[cfg(feature = "diagnostics")]
const RUN_GAP: usize = 16;
/// The runs of a differing range said and followed, at most: its first.
#[cfg(feature = "diagnostics")]
const RUNS: usize = 8;
/// The bytes of title memory kept from a run's start at the submission,
/// against which an announcement's are held ([`Stated::same`]).
#[cfg(feature = "diagnostics")]
const SAMPLE: usize = 16;
/// The flips after a submission over which its differing ranges are
/// followed: as many as a frame heap has buffers at most, so a range of a
/// frame heap is not followed into its buffer's next frame.
#[cfg(feature = "diagnostics")]
const FOLLOW_FLIPS: u64 = 3;
/// The differing ranges followed at once, at most; more are counted.
#[cfg(feature = "diagnostics")]
const FOLLOW_MOST: usize = 4096;

/// An announcement ([`written`]) that covered the first byte of a run of
/// differing bytes after the list's submission.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Stated {
    event: Event,
    /// Whether the list's flight had landed (`crate::host::finished`).
    landed: bool,
    /// Flips between the submission and the announcement.
    flips: u64,
    /// Whether the announcement carried, from the run's start, the bytes
    /// title memory held at the submission: the bytes the list was sent
    /// beside are the ones the title stated final then.
    same: bool,
}

/// A run of differing bytes of a followed range: title memory `[from, to)`,
/// the first [`SAMPLE`] bytes from `from` at the submission (`n` of them),
/// and the first announcement that covered `from`.
#[cfg(feature = "diagnostics")]
struct Run {
    from: usize,
    to: usize,
    now: [u8; SAMPLE],
    n: u8,
    stated: Option<Stated>,
}

/// A differing range of a list's reads, followed from the list's
/// submission until each of its runs is stated or [`FOLLOW_FLIPS`] flips
/// have passed.
#[cfg(feature = "diagnostics")]
struct Followed {
    /// Its number in the lines.
    id: u64,
    /// Whether the range was said in full: its outcome is said too.
    said: bool,
    /// Title memory `[at, at + len)`, in the heap's part `part`.
    at: usize,
    len: usize,
    part: &'static str,
    asker: Asker,
    sent: Sent,
    /// [`FLIPS`] at the submission.
    flip: u64,
    runs: Vec<Run>,
    /// The range's runs beyond those followed.
    more: u32,
}

#[cfg(feature = "diagnostics")]
impl Followed {
    /// The line said when a range said in full is settled.
    fn line(&self) -> String {
        let stated = self.runs.iter().filter(|r| r.stated.is_some()).count();
        let runs: Vec<String> = self
            .runs
            .iter()
            .map(|r| {
                let place = format!("+{:#x} ({} bytes)", r.from - self.at, r.to - r.from);
                match r.stated {
                    None => format!("{place}: not stated"),
                    Some(s) => format!(
                        "{place}: {} {} {} flips after the submission, {} bytes",
                        s.event.words(),
                        if s.landed { "after its flight landed," } else { "before its flight landed," },
                        s.flips,
                        if s.same { "the same" } else { "other" },
                    ),
                }
            })
            .collect();
        format!(
            "the fed graphics heap's range {} ({:#x} bytes at {:#x} in {}, read by a {} of {}, submission {}) followed to the \
             title's statements: {stated} of its first {} runs of differing bytes (of {}) stated by the flip {FOLLOW_FLIPS} \
             after the submission: {}",
            self.id,
            self.len,
            self.at,
            self.part,
            self.asker.0,
            program_words(self.asker.1),
            self.sent.number,
            self.runs.len(),
            self.runs.len() + self.more as usize,
            runs.join(", "),
        )
    }
}

/// The outcome of a settled range, by its first run: stated before the
/// list's flight landed (the same bytes, other bytes), after it landed and
/// before the next flip (same, other), by flip [`FOLLOW_FLIPS`] (same,
/// other), or not by then.
#[cfg(feature = "diagnostics")]
const OUTCOMES: usize = 7;

#[cfg(feature = "diagnostics")]
fn outcome(stated: Option<Stated>) -> usize {
    match stated {
        Some(s) if !s.landed => usize::from(!s.same),
        Some(s) if s.flips == 0 => 2 + usize::from(!s.same),
        Some(s) => 4 + usize::from(!s.same),
        None => 6,
    }
}

/// The ranges settled since the last report, by the heap's part, whether
/// the list was submitted after a flip that followed its recording, and
/// whether it was a released part ([`outcome`]); and the differing ranges
/// not followed ([`FOLLOW_MOST`]).
#[cfg(feature = "diagnostics")]
type OutcomeKey = (&'static str, bool, bool);
#[cfg(feature = "diagnostics")]
static SETTLED: Mutex<Vec<(OutcomeKey, [u64; OUTCOMES])>> = Mutex::new(Vec::new());
#[cfg(feature = "diagnostics")]
static UNFOLLOWED: AtomicU64 = AtomicU64::new(0);

/// The differing ranges being followed, under the feed's lock: a range is
/// added at its list's submission ([`compare`]), every announcement queued
/// marks the runs whose first byte it covers ([`Follow::stated`]), and at
/// each flip the ranges whose runs are all stated, or whose
/// [`FOLLOW_FLIPS`] flips have passed, are settled ([`Follow::flipped`]).
#[cfg(feature = "diagnostics")]
struct Follow {
    ranges: Vec<Followed>,
    /// Each followed run's first byte, its range's place in `ranges` and
    /// its place in that range's runs; sorted by the first byte when
    /// `sorted`.
    index: Vec<(usize, u32, u8)>,
    sorted: bool,
    next: u64,
}

#[cfg(feature = "diagnostics")]
impl Follow {
    const fn new() -> Follow {
        Follow { ranges: Vec::new(), index: Vec::new(), sorted: true, next: 0 }
    }

    /// A differing range `[at, at + now.len())` of a list's reads at its
    /// submission: `runs` its first runs of differing bytes (offsets from
    /// `at`), `more` the others, `now` title memory over it. Its number,
    /// unless [`FOLLOW_MOST`] are followed already.
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        at: usize,
        now: &[u8],
        part: &'static str,
        asker: Asker,
        sent: Sent,
        runs: &[(usize, usize)],
        more: u32,
        said: bool,
    ) -> Option<u64> {
        if self.ranges.len() >= FOLLOW_MOST {
            UNFOLLOWED.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let id = self.next;
        self.next += 1;
        let place = self.ranges.len() as u32;
        let index = &mut self.index;
        let runs = runs
            .iter()
            .enumerate()
            .map(|(k, &(from, to))| {
                let n = SAMPLE.min(now.len() - from);
                let mut sample = [0; SAMPLE];
                sample[..n].copy_from_slice(&now[from..from + n]);
                index.push((at + from, place, k as u8));
                Run { from: at + from, to: at + to, now: sample, n: n as u8, stated: None }
            })
            .collect();
        self.sorted = false;
        self.ranges.push(Followed {
            id,
            said,
            at,
            len: now.len(),
            part,
            asker,
            sent,
            flip: FLIPS.load(Ordering::Relaxed),
            runs,
            more,
        });
        Some(id)
    }

    /// An announcement `event` of `[from, to)` was queued, its bytes now in
    /// `model` (the heap's from `start`): each followed run whose first
    /// byte it covers and that nothing stated yet is stated by it.
    fn stated(&mut self, from: usize, to: usize, event: Event, model: &[u8], start: usize) {
        if self.index.is_empty() {
            return;
        }
        if !self.sorted {
            self.index.sort_unstable_by_key(|r| r.0);
            self.sorted = true;
        }
        let Follow { ranges, index, .. } = self;
        let (flips, finished) = (FLIPS.load(Ordering::Relaxed), crate::host::finished());
        let first = index.partition_point(|r| r.0 < from);
        for &(at, place, k) in index[first..].iter().take_while(|r| r.0 < to) {
            let range = &mut ranges[place as usize];
            let run = &mut range.runs[usize::from(k)];
            if run.stated.is_some() {
                continue;
            }
            let n = usize::from(run.n).min(to - at);
            run.stated = Some(Stated {
                event,
                landed: finished >= range.sent.number,
                flips: flips.saturating_sub(range.flip),
                same: model[at - start..at - start + n] == run.now[..n],
            });
        }
    }

    /// Flip `now` ([`FLIPS`]): the ranges whose runs are all stated, or
    /// whose [`FOLLOW_FLIPS`] flips have passed, are settled and counted;
    /// the lines of those said in full come back.
    fn flipped(&mut self, now: u64) -> Vec<String> {
        let mut lines = Vec::new();
        let before = self.ranges.len();
        let mut settled = SETTLED.lock().unwrap_or_else(|e| e.into_inner());
        self.ranges.retain(|r| {
            if now < r.flip + FOLLOW_FLIPS && r.runs.iter().any(|run| run.stated.is_none()) {
                return true;
            }
            let key = (r.part, r.flip > r.sent.recorded, r.sent.held);
            let at = match settled.iter().position(|(k, _)| *k == key) {
                Some(at) => at,
                None => {
                    settled.push((key, [0; OUTCOMES]));
                    settled.len() - 1
                }
            };
            settled[at].1[outcome(r.runs.first().and_then(|run| run.stated))] += 1;
            if r.said {
                lines.push(r.line());
            }
            false
        });
        if self.ranges.len() != before {
            self.index.clear();
            for (place, r) in self.ranges.iter().enumerate() {
                for (k, run) in r.runs.iter().enumerate() {
                    self.index.push((run.from, place as u32, k as u8));
                }
            }
            self.sorted = false;
        }
        lines
    }
}

/// The ranges a list being submitted reads in the fed heap (the first
/// address, the bytes, who asked), outside the card's own: title memory now
/// against the model, under the feed's lock (every announcement so far is
/// in the model, and its copy goes ahead of the submission). A range that
/// differs is counted by its reader ([`ReaderKey`]), followed ([`Follow`]),
/// and the first [`reads::SAID_MOST`] apart ones of each part since the
/// last report are said with
/// the list's submission, the runs of differing bytes, and sixteen bytes of
/// both from the first that differs.
#[cfg(feature = "diagnostics")]
fn compare(ranges: &[(u64, u64, Asker)], sent: Sent) {
    let add = |at: usize, n: u64| {
        READS[at].fetch_add(n, Ordering::Relaxed);
    };
    let mut feed = feed();
    drain_all_shards_locked(&mut feed, false);
    let Feed { heap, model, follow, cards_own, regions, .. } = &mut *feed;
    let (Some(heap), Some(model)) = (heap.as_ref(), model.as_ref()) else { return };
    let transient = (TRANSIENT[0].load(Ordering::Relaxed) as usize, TRANSIENT[1].load(Ordering::Relaxed) as usize);
    let late = FLIPS.load(Ordering::Relaxed).saturating_sub(sent.recorded);
    let mut now: Vec<u8> = Vec::new();
    for &(address, len, asker) in ranges {
        let (from, to) = ((address as usize).max(heap.start), (address.saturating_add(len) as usize).min(heap.end));
        if from >= to {
            continue;
        }
        let pieces = outside(from, to, cards_own.as_slice());
        if pieces.iter().map(|&(a, b)| b - a).sum::<usize>() < to - from {
            add(reads::OWN, 1);
        }
        for (a, b) in pieces {
            now.resize(b - a, 0);
            if !crate::safecopy::copy_known(a as *const u8, now.as_mut_ptr(), b - a) && !crate::host::read_title(a as *const u8, &mut now) {
                add(reads::UNREAD, 1);
                continue;
            }
            add(reads::RANGES, 1);
            add(reads::BYTES, (b - a) as u64);
            let went = &model[a - heap.start..b - heap.start];
            if now.as_slice() == went {
                continue;
            }
            // The differing bytes, and their runs (offsets from `a`): the
            // first [`RUNS`] kept, the others counted.
            let mut runs: Vec<(usize, usize)> = Vec::new();
            let (mut differing, mut more, mut end, mut kept) = (0u64, 0u32, None::<usize>, false);
            for (i, _) in now.iter().zip(went).enumerate().filter(|(_, (x, y))| x != y) {
                differing += 1;
                if end.is_some_and(|e| i < e + RUN_GAP) {
                    if kept && let Some(run) = runs.last_mut() {
                        run.1 = i + 1;
                    }
                } else {
                    kept = runs.len() < RUNS;
                    if kept {
                        runs.push((i, i + 1));
                    } else {
                        more += 1;
                    }
                }
                end = Some(i + 1);
            }
            let first = runs.first().map_or(0, |r| r.0);
            let in_transient = (transient.0..transient.1).contains(&a);
            let part = if in_transient {
                "the transient pool"
            } else {
                regions.iter().find(|r| (r.from..r.to).contains(&a)).map_or("elsewhere in the heap", |r| r.name)
            };
            add(reads::DIFFER, 1);
            add(reads::DIFFER_BYTES, differing);
            add(reads::DIFFER_TRANSIENT, u64::from(in_transient));
            {
                let key = (asker, part, sent.queue, sent.held, late > 0);
                let mut by = READS_BY.lock().unwrap_or_else(|e| e.into_inner());
                match by.iter_mut().find(|(k, _)| *k == key) {
                    Some((_, n)) => {
                        n.0 += 1;
                        n.1 += differing;
                    }
                    None => by.push((key, (1, differing))),
                }
            }
            let said = say(a, b, part);
            let id = follow.add(a, &now, part, asker, sent, &runs, more, said);
            if said {
                let hex = |bytes: &[u8]| bytes[first..bytes.len().min(first + 16)].iter().map(|b| format!("{b:02x}")).collect::<String>();
                let places: Vec<String> = runs.iter().map(|&(x, y)| format!("+{x:#x} ({} bytes)", y - x)).collect();
                tracing::warn!(
                    "the fed graphics heap at a list's submission (frame {}, submission {} to the {} queue{}, {late} flips after \
                     its binds were recorded): the {:#x} bytes at {a:#x} in {part} that a {} of {} reads differ from what \
                     went up in {differing} bytes, in {} runs (bytes under {RUN_GAP} apart are one run), the first {}; at \
                     +{first:#x}: went up {}, there now {}; the ask was {len:#x} bytes at {address:#x}; {}",
                    crate::frame::current(),
                    sent.number,
                    queue_words(sent.queue),
                    if sent.held { ", a part held behind a wait and released" } else { "" },
                    b - a,
                    asker.0,
                    program_words(asker.1),
                    runs.len() + more as usize,
                    places.join(", "),
                    hex(went),
                    hex(&now),
                    match id {
                        Some(id) => format!("followed as range {id}"),
                        None => format!("not followed ({FOLLOW_MOST} are)"),
                    },
                );
            }
        }
    }
}

/// A host queue's name for the check's lines.
#[cfg(feature = "diagnostics")]
fn queue_words(queue: usize) -> &'static str {
    if queue == usize::MAX { "unknown" } else { crate::queues::name(queue) }
}

/// The diagnostics report's lines of the check ([`CHECKED`], [`READS`],
/// [`SETTLED`]), per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if !check_on() {
        return;
    }
    let [flips, bytes, pages, own] = CHECKED.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::debug!(
        "the fed graphics heap's check per frame: {flips:.2} flips checked, {bytes:.0} bytes of title memory differing \
         from what went up, in {pages:.1} pages of 4 KiB, {own:.0} of the bytes in the card's own ranges"
    );
    let r = READS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    let mut by = std::mem::take(&mut *READS_BY.lock().unwrap_or_else(|e| e.into_inner()));
    by.sort_unstable_by_key(|&(_, (ranges, _))| std::cmp::Reverse(ranges));
    let (named, rest) = by.split_at(by.len().min(reads::READERS_SAID));
    let mut readers: Vec<String> = named
        .iter()
        .map(|&(((who, program), part, queue, held, late), (ranges, bytes))| {
            format!(
                "a {who} of {} in {part}, {} queue{}{}: {ranges} ({bytes} bytes)",
                program_words(program),
                queue_words(queue),
                if held { ", released parts" } else { "" },
                if late { ", submitted after a flip since their recording" } else { "" },
            )
        })
        .collect();
    if !rest.is_empty() {
        readers.push(format!(
            "{} other readers: {} ({} bytes)",
            rest.len(),
            rest.iter().map(|(_, (n, _))| n).sum::<u64>(),
            rest.iter().map(|(_, (_, b))| b).sum::<u64>()
        ));
    }
    tracing::debug!(
        "the fed graphics heap's reads at lists' submissions per frame: {:.1} ranges ({:.2} MB) of binds compared with \
         what went up, {:.2} differing ({:.1} bytes), {:.2} of them in the transient pool; not compared: {:.1} asks with \
         no size, {:.1} of what the card writes or of a whole copy, {:.1} wider than {} bytes, {:.2} ranges cut for the \
         card's own memory, {:.2} not readable; differing since the last line, by reader (ranges, not per frame): [{}]; \
         said in full since the start {} (at most {} apart ones of each part between two lines)",
        r[reads::RANGES],
        r[reads::BYTES] / 1e6,
        r[reads::DIFFER],
        r[reads::DIFFER_BYTES],
        r[reads::DIFFER_TRANSIENT],
        r[reads::NO_SIZE],
        r[reads::KIND],
        r[reads::WIDE],
        reads::WIDEST,
        r[reads::OWN],
        r[reads::UNREAD],
        readers.join(", "),
        READS_SAID.lock().unwrap_or_else(|e| e.into_inner()).0.len(),
        reads::SAID_MOST,
    );
    READS_SAID.lock().unwrap_or_else(|e| e.into_inner()).1.clear();
    let settled = std::mem::take(&mut *SETTLED.lock().unwrap_or_else(|e| e.into_inner()));
    let settled: Vec<String> = settled
        .iter()
        .map(|&((part, late, held), n)| {
            format!(
                "{part}, lists submitted {}{}: before their flights landed {}/{}, after and before the next flip {}/{}, by \
                 flip {FOLLOW_FLIPS} {}/{}, not stated {}",
                if late { "after a flip since their recording" } else { "in the frame they were recorded in" },
                if held { ", released parts" } else { "" },
                n[0],
                n[1],
                n[2],
                n[3],
                n[4],
                n[5],
                n[6],
            )
        })
        .collect();
    tracing::debug!(
        "the fed graphics heap's differing ranges settled since the last line (ranges, not per frame), by the first \
         announcement after the submission that covered the first byte of their first run of differing bytes, the \
         same/other bytes as title memory held there at the submission: [{}]; {} differing ranges not followed",
        settled.join("; "),
        UNFOLLOWED.swap(0, Ordering::Relaxed),
    );
}

/// For the frame line, when the heap is fed: per frame, the copies queued
/// and their megabytes by [`Event`], the ranges refused and dropped, and
/// the microseconds announcements held the feed's lock. (What the copy
/// queue was sent, and the submissions put behind it: `crate::host`
/// `copy_line`.)
pub(crate) fn line(frames: f64) {
    let mut c: [u64; 2 * EVENTS + 6] = {
        let mut guard = feed();
        drain_all_shards_locked(&mut guard, false);
        std::mem::replace(&mut guard.counts, [0; 2 * EVENTS + 6])
    };
    c[FAULTED] += FAULTED_COUNT.swap(0, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    {
        c[HELD_US] += HELD_US_COUNT.swap(0, Ordering::Relaxed);
    }
    if !made() {
        return;
    }
    let n = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let e = |event: Event| (n(c[2 * event as usize]), mb(c[2 * event as usize + 1]));
    let [w, f, r, k, t, m, p, i, l] = [
        Event::WriteBack,
        Event::Flip,
        Event::TransientRelease,
        Event::TransientKick,
        Event::TransientRetired,
        Event::Material,
        Event::RecordPool,
        Event::InstanceLists,
        Event::Layer,
    ]
    .map(e);
    tracing::debug!(
        "the fed graphics heap per frame: copies queued (MB) at cache write-backs {:.1} ({:.2}), the frame heaps' flip \
         {:.1} ({:.2}), transient releases {:.1} ({:.2}), transient kicks {:.1} ({:.2}), retired transient pages still held at an \
         enqueue {:.1} ({:.2}), the material constants {:.1} \
         ({:.2}), the record pool {:.1} ({:.2}), views' instance lists {:.1} ({:.2}), writes of ours {:.1} ({:.2}); ranges refused in the card's own \
         memory {:.2} ({:.3} MB), dropped before \
         the card buffer was made {:.2} ({:.3} MB); the feed's lock held by announcements {:.0} microseconds; reads of \
         title memory that faulted {:.2}",
        w.0,
        w.1,
        f.0,
        f.1,
        r.0,
        r.1,
        k.0,
        k.1,
        t.0,
        t.1,
        m.0,
        m.1,
        p.0,
        p.1,
        i.0,
        i.1,
        l.0,
        l.1,
        n(c[REFUSED]),
        mb(c[REFUSED + 1]),
        n(c[DROPPED]),
        mb(c[DROPPED + 1]),
        n(c[HELD_US]),
        n(c[FAULTED]),
    );
    lie_line(frames);
}

/// How the copies of the sends since the last line lie in the card buffer
/// ([`lie`]): sends, their copies; of the copies, sorted by where they go
/// in their send and each held against the furthest byte those before it
/// reach, those that begin before it, at it (and of these, those whose
/// upload piece also begins where that copy's ends), within [`LIE_NEAR`]
/// bytes behind it and those bytes, within [`LIE_CLOSE`] and those bytes,
/// and further.
static LIE: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const LIE_NEAR: u64 = 64;
const LIE_CLOSE: u64 = 4096;

/// Counts how the copies of one send lie in the card buffer ([`LIE`]), for
/// what fewer and larger copies could be: copies that touch are one copy
/// if their upload pieces touch as well; copies with a gap between are one
/// only by a copy that writes the gap too.
fn lie(queued: &[Queued]) {
    let mut order: Vec<&Queued> = queued.iter().collect();
    order.sort_unstable_by_key(|q| q.at);
    let mut counts = [0u64; 10];
    (counts[0], counts[1]) = (1, order.len() as u64);
    // The copy before that reaches furthest.
    let mut reach: Option<&Queued> = None;
    for q in order {
        if let Some(r) = reach {
            let end = r.at + r.len;
            match q.at.checked_sub(end) {
                None => counts[2] += 1,
                Some(0) => {
                    counts[3] += 1;
                    counts[4] += u64::from(q.buffer == r.buffer && q.offset == r.offset + r.len);
                }
                Some(gap) if gap <= LIE_NEAR => (counts[5], counts[6]) = (counts[5] + 1, counts[6] + gap),
                Some(gap) if gap <= LIE_CLOSE => (counts[7], counts[8]) = (counts[7] + 1, counts[8] + gap),
                Some(_) => counts[9] += 1,
            }
            if q.at + q.len <= end {
                continue;
            }
        }
        reach = Some(q);
    }
    for (sum, n) in LIE.iter().zip(counts) {
        sum.fetch_add(n, Ordering::Relaxed);
    }
}

/// Behind [`line`], where sends were counted ([`lie`]).
fn lie_line(frames: f64) {
    let c = LIE.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    if c[0] == 0.0 {
        return;
    }
    tracing::info!(
        "the fed graphics heap's copies by where they lie (CESIUM_CARD_TIMES), per frame: {:.1} sends of {:.1} copies; sorted by where they go in their send, each against the furthest byte those before it reach: {:.1} begin          before it, {:.1} at it ({:.1} of them with their upload pieces touching too), {:.1} within {LIE_NEAR} bytes          behind it ({:.0} bytes between), {:.1} within {LIE_CLOSE} ({:.1} KB between), {:.1} further; the first of          each send and those further make {:.1} blocks",
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6],
        c[7],
        c[8] / 1e3,
        c[9],
        c[0] + c[9],
    );
}

/// Whether copies wait for a submission ([`send`]).
/// Checks [`ACTIVE_SHARDS_WITH_DATA`] before [`QUEUED`], matching the reverse
/// release order in [`drain_one_shard_locked`], so no returned shard write is
/// ever missed.
pub(crate) fn queued() -> bool {
    ACTIVE_SHARDS_WITH_DATA.0.load(Ordering::Acquire) != 0 || QUEUED.load(Ordering::Acquire)
}

/// Invokes `on_taken(arena)` once per original staging cut represented by
/// `queued` (accounting for coalesced [`Queued::pieces`]).
fn take_queued_pieces<T>(
    queued: &[T],
    mut arena_and_pieces: impl FnMut(&T) -> (Option<usize>, u32),
    mut on_taken: impl FnMut(Option<usize>),
) {
    for q in queued {
        let (arena, pieces) = arena_and_pieces(q);
        for _ in 0..pieces {
            on_taken(arena);
        }
    }
}

/// Extracts all already-completed `Queued` entries (not currently in
/// `guard.in_flight_tokens`) in strict FIFO order while retaining still-in-flight
/// entries in `guard.queued` and updating `QUEUED_BYTES`/`QUEUED` accurately.
fn drain_ready_locked(guard: &mut Feed) -> Option<(Vec<Queued>, ID3D12Resource, Vec<(Option<usize>, u32)>)> {
    let ready = split_ready_entries(
        &mut guard.queued,
        &guard.in_flight_tokens,
        &mut guard.ready_entries,
        &mut guard.ready_bytes,
        |q| q.token,
    );
    QUEUED_BYTES.store(guard.ready_bytes, Ordering::Relaxed);
    QUEUED.store(!guard.queued.is_empty() || !guard.pending_small.is_empty(), Ordering::Release);
    if ready.is_empty() {
        return None;
    }
    let arenas: Vec<(Option<usize>, u32)> = ready.iter().map(|q| (q.arena, q.pieces)).collect();
    match guard.heap.as_ref() {
        Some(h) => Some((ready, h.shadow.buffer.clone(), arenas)),
        None => {
            // No card buffer yet: release `waiting` counts immediately so arenas do not leak.
            take_queued_pieces(&ready, |q| (q.arena, q.pieces), |arena| guard.staging.taken_copy(arena, 0));
            None
        }
    }
}

/// Epoch-snapshot drain of `pending_small` and ready `queued` entries:
/// snapshots `cutoff = next_token` and waits ONLY for in-flight producers with
/// `token < cutoff` (writes initiated before this drain began), never blocking
/// on newly arriving Frame N+1 producers (`token >= cutoff`) and never stalling
/// writers via `Feed::draining`. Leaves `Staging` `waiting` refcounts pinned
/// until [`mark_taken_copy`] or [`mark_taken_graphics`].
fn drain_pending_only() -> Option<(Vec<Queued>, ID3D12Resource, Vec<(Option<usize>, u32)>)> {
    let mut made: Option<Made> = None;
    let mut guard = feed();
    #[cfg(feature = "diagnostics")]
    let mut held = std::time::Instant::now();
    // Drain all per-thread shards BEFORE capturing the epoch cutoff so every
    // write that happened-before this drain enters `pending_small` and waits
    // for any prior overlapping `in_flight` copies before staging.
    drain_all_shards_locked(&mut guard, false);
    let cutoff = guard.next_token;
    guard = wait_feed_while(guard, |f| {
        has_in_flight_before(&f.in_flight_tokens, cutoff) || f.pending_overlaps_in_flight()
    });
    loop {
        if guard.pending_small.is_empty() {
            break;
        }
        match guard.reserve_flush_pending(&mut made) {
            Ok(Some(batch)) => {
                drop(guard);
                #[cfg(feature = "diagnostics")]
                HELD_US_COUNT.fetch_add(held.elapsed().as_micros() as u64, Ordering::Relaxed);
                batch.execute_and_finish();
                guard = feed();
                #[cfg(feature = "diagnostics")]
                {
                    held = std::time::Instant::now();
                }
                // All `pending_small` writes present at the epoch cutoff were
                // flushed in `batch`; leave any newly arriving Frame N+1 small
                // writes for the next drain instead of spinning on them.
                break;
            }
            Ok(None) => break,
            Err((want, partial)) => {
                drop(guard);
                #[cfg(feature = "diagnostics")]
                HELD_US_COUNT.fetch_add(held.elapsed().as_micros() as u64, Ordering::Relaxed);
                if let Some(batch) = partial {
                    batch.execute_and_finish();
                }
                drop(made.take());
                if let Some(m) = want.make() {
                    made = Some(m);
                    guard = feed();
                    #[cfg(feature = "diagnostics")]
                    {
                        held = std::time::Instant::now();
                    }
                    guard = wait_feed_while(guard, |f| f.pending_overlaps_in_flight());
                    continue;
                }
                no_upload_memory();
                guard = feed();
                #[cfg(feature = "diagnostics")]
                {
                    held = std::time::Instant::now();
                }
                if !guard.pending_small.is_empty() {
                    let Feed { pending_small, scratch, extra_scratches, pending_bytes, .. } = &mut *guard;
                    compact_pending_writes(pending_small, scratch, extra_scratches);
                    let diff = (*pending_bytes).saturating_sub(scratch.len());
                    *pending_bytes = scratch.len();
                    sub_pending_bytes(diff);
                }
                break;
            }
        }
    }
    let out = drain_ready_locked(&mut guard);
    drop(guard);
    #[cfg(feature = "diagnostics")]
    HELD_US_COUNT.fetch_add(held.elapsed().as_micros() as u64, Ordering::Relaxed);
    drop(made);
    out.map(|(queued, buffer, arenas)| (dedup_queued_copies(queued), buffer, arenas))
}

/// Background staging helper called by `cesium-copyfeed` STRICTLY OUTSIDE
/// `heap_drain_lock`: acquires `FEED` briefly to drain per-thread shards and
/// call `reserve_flush_pending`, drops `FEED`, and executes
/// [`FlushBatch::execute_and_finish`] completely unlocked (populating `QUEUED`
/// and advancing `QUEUED_BYTES`) so `cesium-submit` is never blocked on WC staging.
pub(crate) fn stage_pending_for_copy() -> bool {
    if ACTIVE_SHARDS_WITH_DATA.0.load(Ordering::Acquire) == 0 && pending_bytes() == 0 {
        return false;
    }
    let mut made: Option<Made> = None;
    let mut staged_any = false;
    loop {
        let mut guard = feed();
        if guard.draining > 0 || guard.heap.is_none() {
            drop(guard);
            drop(made);
            return staged_any;
        }
        drain_all_shards_locked(&mut guard, false);
        if guard.pending_small.is_empty() {
            drop(guard);
            drop(made);
            return staged_any;
        }
        guard = wait_feed_while(guard, |f| f.draining == 0 && f.pending_overlaps_in_flight());
        if guard.draining > 0 || guard.pending_small.is_empty() {
            drop(guard);
            drop(made);
            return staged_any;
        }
        match guard.reserve_flush_pending(&mut made) {
            Ok(Some(batch)) => {
                drop(guard);
                drop(made.take());
                batch.execute_and_finish();
                return true;
            }
            Ok(None) => {
                drop(guard);
                drop(made);
                return staged_any;
            }
            Err((want, partial)) => {
                drop(guard);
                if let Some(batch) = partial {
                    staged_any = true;
                    batch.execute_and_finish();
                }
                drop(made.take());
                match want.make() {
                    Some(m) => {
                        made = Some(m);
                        continue;
                    }
                    None => {
                        no_upload_memory();
                        return staged_any;
                    }
                }
            }
        }
    }
}

/// Non-blocking early drain of already-completed queued fed-heap copies (zero
/// condvar wait, zero `pending_small` flush, zero staging allocation) so
/// speculative early feeds (`try_feed_early_heap_live`, `kick_heap_send`) never
/// stall while holding `heap_drain_lock`.
pub(crate) fn try_take_for_copy() -> Option<(Vec<Queued>, ID3D12Resource, Vec<(Option<usize>, u32)>)> {
    let out = {
        let mut guard = feed();
        drain_all_shards_locked(&mut guard, false);
        drain_ready_locked(&mut guard)
    };
    let (queued, buffer, arenas) = out?;
    let queued = dedup_queued_copies(queued);
    if crate::cardzones::times() {
        lie(&queued);
    }
    Some((queued, buffer, arenas))
}

/// Drains queued fed-heap copies leaving staging arenas pinned (`waiting > 0`)
/// until the caller marks them retired via [`mark_taken_copy`] (after
/// `copy_queue` submit + `copy_fence` signal) or [`mark_taken_graphics`].
pub(crate) fn take_for_copy() -> Option<(Vec<Queued>, ID3D12Resource, Vec<(Option<usize>, u32)>)> {
    let (queued, buffer, arenas) = drain_pending_only()?;
    if crate::cardzones::times() {
        lie(&queued);
    }
    Some((queued, buffer, arenas))
}

/// Releases staging arena `waiting` counts from [`take_for_copy`] against
/// `copy_fence` (must be called AFTER `copy_queue` submit + `Signal(copy_fence)`).
pub(crate) fn mark_taken_copy(arenas: &[(Option<usize>, u32)], copy_fence: u64) {
    if arenas.is_empty() {
        return;
    }
    let mut guard = feed();
    take_queued_pieces(arenas, |&ap| ap, |arena| guard.staging.taken_copy(arena, copy_fence));
}

/// Releases staging arena `waiting` counts from [`take_for_copy`] against
/// graphics submission `number` (`FINISHED`, used on UMA inline copies).
pub(crate) fn mark_taken_graphics(arenas: &[(Option<usize>, u32)], number: u64) {
    if arenas.is_empty() {
        return;
    }
    let mut guard = feed();
    take_queued_pieces(arenas, |&ap| ap, |arena| guard.staging.taken(arena, number));
}

/// Drains `pending_small` into `queued` (allocating upload memory unlocked if
/// needed) and returns `(queued, card_buffer)` for submission `number`.
fn drain_for_send(number: u64) -> Option<(Vec<Queued>, ID3D12Resource)> {
    let (queued, buffer, arenas) = drain_pending_only()?;
    mark_taken_graphics(&arenas, number);
    Some((queued, buffer))
}

/// Minimum bytes saved per extra split `CopyBufferRegion` command when a newer
/// copy carves a middle hole out of an older copy. Full overwrites and
/// front/tail trims always apply (0 extra commands).
const DEDUP_SPLIT_MIN_BYTES: u64 = 1024;

/// A surviving sub-slice `(orig_idx, delta_offset, at, len)` of an input copy
/// after last-writer-wins deduplication of overwritten ranges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DedupPiece {
    orig_idx: usize,
    delta_offset: u64,
    at: u64,
    len: u64,
}

/// Computes surviving chronological copy sub-ranges from `spans` (`(at, len)`
/// ordered oldest -> newest) under last-writer-wins semantics.
///
/// Walking newest -> oldest maintains `covered` as sorted, disjoint,
/// non-touching destination intervals `[start, end)` already overwritten by
/// later copies:
/// - Completely covered earlier copies are dropped (0 commands, 0 bytes).
/// - Front/tail overlaps are trimmed in-place (0 extra commands).
/// - Interior holes split the earlier copy only if the split saves at least
///   `DEDUP_SPLIT_MIN_BYTES` per additional copy command; otherwise the single
///   trimmed `[first_uncovered, last_uncovered)` span is emitted chronologically
///   BEFORE the newer copies that overwrite the interior holes.
fn dedup_spans(spans: &[(u64, u64)]) -> Vec<DedupPiece> {
    if spans.len() <= 1 {
        return spans
            .iter()
            .enumerate()
            .filter(|&(_, &(_, len))| len > 0)
            .map(|(i, &(at, len))| DedupPiece { orig_idx: i, delta_offset: 0, at, len })
            .collect();
    }
    let mut covered: Vec<(u64, u64)> = Vec::with_capacity(spans.len().min(128));
    let mut rev_out: Vec<DedupPiece> = Vec::with_capacity(spans.len());
    let mut pieces: Vec<(u64, u64)> = Vec::with_capacity(8);

    for (orig_idx, &(at, len)) in spans.iter().enumerate().rev() {
        if len == 0 {
            continue;
        }
        let end = at.saturating_add(len);
        // Find first interval in `covered` that may intersect `[at, end)`.
        let mut ci = covered.partition_point(|&(_, c_end)| c_end <= at);
        pieces.clear();
        let mut cur = at;
        while ci < covered.len() && covered[ci].0 < end {
            let (c_start, c_end) = covered[ci];
            if c_start > cur {
                pieces.push((cur, c_start));
            }
            cur = cur.max(c_end);
            if cur >= end {
                break;
            }
            ci += 1;
        }
        if cur < end {
            pieces.push((cur, end));
        }

        if pieces.is_empty() {
            // 100% overwritten by later copies in this batch: drop completely!
            continue;
        }

        if pieces.len() == 1 {
            let (p_start, p_end) = pieces[0];
            rev_out.push(DedupPiece {
                orig_idx,
                delta_offset: p_start - at,
                at: p_start,
                len: p_end - p_start,
            });
        } else {
            let trimmed_start = pieces[0].0;
            let trimmed_end = pieces[pieces.len() - 1].1;
            let uncovered_bytes: u64 = pieces.iter().map(|&(s, e)| e - s).sum();
            let hole_bytes = (trimmed_end - trimmed_start) - uncovered_bytes;
            let extra_cmds = (pieces.len() - 1) as u64;
            if hole_bytes >= extra_cmds * DEDUP_SPLIT_MIN_BYTES {
                // Emit in reverse destination order; reversed back to chronological order below.
                for &(p_start, p_end) in pieces.iter().rev() {
                    rev_out.push(DedupPiece {
                        orig_idx,
                        delta_offset: p_start - at,
                        at: p_start,
                        len: p_end - p_start,
                    });
                }
            } else {
                // Keep as one trimmed copy; newer copies run after it and overwrite the tiny holes.
                rev_out.push(DedupPiece {
                    orig_idx,
                    delta_offset: trimmed_start - at,
                    at: trimmed_start,
                    len: trimmed_end - trimmed_start,
                });
            }
        }

        // Merge `[at, end)` into `covered` (keeping sorted, disjoint, non-touching intervals).
        let first = covered.partition_point(|&(_, c_end)| c_end < at);
        let mut merge_start = at;
        let mut merge_end = end;
        let mut last = first;
        while last < covered.len() && covered[last].0 <= merge_end {
            merge_start = merge_start.min(covered[last].0);
            merge_end = merge_end.max(covered[last].1);
            last += 1;
        }
        if first == last {
            covered.insert(first, (merge_start, merge_end));
        } else {
            covered[first] = (merge_start, merge_end);
            if last > first + 1 {
                covered.drain(first + 1..last);
            }
        }
    }

    rev_out.reverse();
    rev_out
}

/// Applies [`dedup_spans`] to a drained `Vec<Queued>`, eliminating duplicate
/// and overwritten GPU copy traffic while keeping chronological ordering and
/// valid buffer lifetimes. Moves `Queued` entries out without COM AddRef/Release
/// cloning whenever an entry survives unsplit (the common case).
fn dedup_queued_copies(queued: Vec<Queued>) -> Vec<Queued> {
    if queued.len() <= 1 {
        return queued;
    }
    let spans: Vec<(u64, u64)> = queued.iter().map(|q| (q.at, q.len)).collect();
    let kept = dedup_spans(&spans);
    // Fast path: nothing dropped or trimmed.
    if kept.len() == queued.len()
        && kept
            .iter()
            .enumerate()
            .all(|(i, p)| p.orig_idx == i && p.delta_offset == 0 && p.len == queued[i].len)
    {
        return queued;
    }
    // Move ownership of each surviving `Queued` out on its last reference so
    // non-split copies perform zero `ID3D12Resource::AddRef`/`Release` traffic.
    let mut slots: Vec<Option<Queued>> = queued.into_iter().map(Some).collect();
    let mut use_counts = vec![0u32; slots.len()];
    for p in &kept {
        use_counts[p.orig_idx] += 1;
    }
    let mut out = Vec::with_capacity(kept.len());
    for p in kept {
        use_counts[p.orig_idx] -= 1;
        let mut q = if use_counts[p.orig_idx] == 0 {
            slots[p.orig_idx].take().unwrap()
        } else {
            let src = slots[p.orig_idx].as_ref().unwrap();
            Queued {
                buffer: src.buffer.clone(),
                offset: src.offset,
                arena: src.arena,
                at: src.at,
                len: src.len,
                pieces: 1,
                token: None,
            }
        };
        q.offset += p.delta_offset;
        q.at = p.at;
        q.len = p.len;
        q.pieces = 1;
        out.push(q);
    }
    out
}

/// Drains queued fed-heap copies for submission `number` so `Host::submit`
/// can batch them with disjoint `small_send` copies in one `copy_send` call.
pub(crate) fn take_for_send(number: u64) -> Option<(Vec<Queued>, ID3D12Resource)> {
    let (queued, buffer) = drain_for_send(number)?;
    if crate::cardzones::times() {
        lie(&queued);
    }
    Some((queued, buffer))
}

/// Ahead of host submission `number`'s lists: every copy queued so far goes
/// to the copy queue (`Host::copy_send`), in the order queued, retiring
/// staging arenas and own upload buffers on `copy_fence`.
pub(crate) fn send(host: &crate::host::Host, _number: u64) {
    let Some((queued, buffer, arenas)) = take_for_copy() else { return };
    // Borrow both destination (`&buffer`) and source (`&q.buffer`) via `CopyRef`
    // so copy recording performs zero per-copy COM AddRef/Release traffic.
    let copies: Vec<CopyRef<'_>> = queued
        .iter()
        .map(|q| CopyRef {
            class: CopyClass::Heap,
            to: &buffer,
            from: &q.buffer,
            offset: q.offset,
            at: q.at,
            len: q.len,
        })
        .collect();
    let mut held = vec![buffer.clone()];
    held.extend(queued.iter().filter(|q| q.arena.is_none()).map(|q| q.buffer.clone()));
    let fence_val = host.copy_send_refs_signalled(&copies, held, Vec::new());
    drop(copies);
    mark_taken_copy(&arenas, fence_val);
}

#[cfg(test)]
mod coalesce_tests {
    use super::*;

    fn sw(at: u64, scratch_off: u32, len: u32) -> SmallWrite {
        SmallWrite { at, seq: u64::from(scratch_off) + 1, scratch_off, len, chunk: 0 }
    }

    #[test]
    fn coalesces_overlapping_touching_and_nearby_outside_cards_own() {
        let heap_start = 0x1000_0000usize;
        let cards_own = vec![(heap_start + 500, heap_start + 600)];
        let mut writes = vec![
            sw(0, 0, 64),
            // Overlaps first write (later seq wins)
            sw(32, 64, 64),
            // Gap of 128 bytes (<= 512, outside cards_own) -> merges
            sw(224, 128, 64),
            // Gap crosses cards_own [500, 600) -> MUST NOT merge
            sw(620, 192, 32),
            // Touching [620, 652) -> merges
            sw(652, 224, 32),
            // Gap > 512 -> separate block
            sw(2000, 256, 16),
        ];
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &cards_own, 512, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 3);
        assert_eq!((blocks[0].start, blocks[0].end, blocks[0].has_overlap), (0, 288, true));
        assert_eq!(
            writes[blocks[0].first..blocks[0].first + blocks[0].count]
                .iter()
                .map(|w| w.scratch_off)
                .collect::<Vec<_>>(),
            vec![0, 64, 128]
        );
        assert_eq!((blocks[1].start, blocks[1].end, blocks[1].has_overlap), (620, 684, false));
        assert_eq!(
            writes[blocks[1].first..blocks[1].first + blocks[1].count]
                .iter()
                .map(|w| w.scratch_off)
                .collect::<Vec<_>>(),
            vec![192, 224]
        );
        assert_eq!((blocks[2].start, blocks[2].end, blocks[2].has_overlap), (2000, 2016, false));
    }

    #[test]
    fn assemble_block_replays_snapshots_chronologically_and_bridges_gaps() {
        let heap_start = 0x2000_0000usize;
        // Simulated CPU title memory (mutated after snapshots to prove snapshot isolation).
        let mut title_mem = vec![0xAAu8; 64];
        // cards_own covers [40, 48): must never be bridged or read.
        let cards_own = vec![(heap_start + 40, heap_start + 48)];
        let mut scratch = Vec::new();
        let mut next_seq = 1u64;
        let mut push_write = |at: u64, bytes: &[u8]| -> SmallWrite {
            let off = scratch.len() as u32;
            let seq = next_seq;
            next_seq += 1;
            scratch.extend_from_slice(bytes);
            SmallWrite { at, seq, scratch_off: off, len: bytes.len() as u32, chunk: 0 }
        };
        // 0: [0..8) = 0x11
        let w0 = push_write(0, &[0x11; 8]);
        // 1: [4..12) = 0x22 (overlaps w0 on [4..8), must win)
        let w1 = push_write(4, &[0x22; 8]);
        // gap [12..20) in CPU title_mem = 0x77 (outside cards_own)
        title_mem[12..20].fill(0x77);
        // 2: [20..28) = 0x33
        let w2 = push_write(20, &[0x33; 8]);
        // 3: late write landing inside the gap [14..18) = 0x44 (must override gap read!)
        let w3 = push_write(14, &[0x44; 4]);
        // Touching write [28..32) = 0x55
        let w4 = push_write(28, &[0x55; 4]);
        // Separate write after cards_own [50..54) = 0x66
        let w5 = push_write(50, &[0x66; 4]);

        // Mutate title_mem at snapshotted offsets to prove snapshots (not live memory) win.
        title_mem[0..12].fill(0xEE);
        title_mem[14..18].fill(0xEE);
        title_mem[20..32].fill(0xEE);

        let mut writes = vec![w0, w1, w2, w3, w4, w5];
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &cards_own, 64, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 2, "cards_own must split the two blocks");
        assert_eq!((blocks[0].start, blocks[0].end), (0, 32));
        assert_eq!((blocks[1].start, blocks[1].end), (50, 54));

        let mut out = Vec::new();
        let mut gap_reads = Vec::new();
        let group = &mut writes[blocks[0].first..blocks[0].first + blocks[0].count];
        assemble_block(blocks[0].start, blocks[0].end, group, &scratch, &mut out, |at, dst| {
            gap_reads.push((at, at + dst.len() as u64));
            dst.copy_from_slice(&title_mem[at as usize..at as usize + dst.len()]);
        });
        // Only uncovered gaps [12..14) and [18..20) are read from title_mem (never [40..48)).
        assert_eq!(gap_reads, vec![(12, 14), (18, 20)]);
        let mut expected = Vec::new();
        expected.extend_from_slice(&[0x11; 4]); // [0..4)
        expected.extend_from_slice(&[0x22; 8]); // [4..12) w1 overwrote w0 on [4..8)
        expected.extend_from_slice(&[0x77; 2]); // [12..14) bridged gap from title_mem
        expected.extend_from_slice(&[0x44; 4]); // [14..18) w3 snapshot wins over title_mem
        expected.extend_from_slice(&[0x77; 2]); // [18..20) bridged gap from title_mem
        expected.extend_from_slice(&[0x33; 8]); // [20..28) w2
        expected.extend_from_slice(&[0x55; 4]); // [28..32) w4 touching
        assert_eq!(out, expected);
    }

    #[test]
    fn caps_coalesced_span_and_total_bridged_gap_budget() {
        let heap_start = 0x3000_0000usize;
        // 2,000 sparse 1-byte writes separated by COALESCE_GAP (512 B):
        // without caps this would amplify 2 KiB of scratch into a ~1 MiB single span!
        let mut writes: Vec<SmallWrite> = (0..2000u32)
            .map(|i| sw(u64::from(i) * (COALESCE_GAP + 1), i, 1))
            .collect();
        let max_span = 64 << 10;
        let max_total_gap = 128 << 10;
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &[], COALESCE_GAP, max_span, max_total_gap, &mut blocks);
        let mut total_gap = 0u64;
        for b in &blocks {
            assert!(b.end - b.start <= max_span, "span {} exceeded cap {}", b.end - b.start, max_span);
            let group = &writes[b.first..b.first + b.count];
            let payload: u64 = group.iter().map(|w| u64::from(w.len)).sum();
            total_gap += (b.end - b.start).saturating_sub(payload);
        }
        assert!(total_gap <= max_total_gap, "total bridged gap {total_gap} exceeded budget {max_total_gap}");
        assert!(blocks.len() > 2, "sparse writes must split once span/gap caps are hit");
    }

    #[test]
    fn pending_metadata_cap_bounds_sparse_one_byte_writes() {
        // The predicate `queue()` uses: the count cap flips exactly at
        // `MAX_PENDING_WRITES`, the scratch cap still bounds payload bytes.
        assert!(!pending_over_cap(MAX_PENDING_WRITES - 1, 0, 1));
        assert!(pending_over_cap(MAX_PENDING_WRITES, 0, 1));
        assert!(!pending_over_cap(0, SCRATCH_CAP - 1, 1));
        assert!(pending_over_cap(0, SCRATCH_CAP, 1));

        // Adversarial feed: 1-byte writes 514 B apart (gap 513 > COALESCE_GAP),
        // so none merge and each one needs its own `CoalescedBlock`. 16,384
        // writes is two full cap windows plus change.
        let step = COALESCE_GAP + 2;
        let mut pending: Vec<SmallWrite> = Vec::new();
        let mut scratch: Vec<u8> = Vec::new();
        let mut peak_writes = 0usize;
        let mut peak_metadata = 0usize;
        let mut flushes = 0usize;
        for i in 0..(MAX_PENDING_WRITES as u64 * 2) {
            if pending_over_cap(pending.len(), scratch.len(), 1) {
                // What `flush_pending` plans before handing blocks to staging.
                let mut blocks = Vec::new();
                coalesce_spans_into(
                    &mut pending,
                    0,
                    &[],
                    COALESCE_GAP,
                    MAX_SPAN_BYTES,
                    MAX_BRIDGED_GAP_BYTES,
                    &mut blocks,
                );
                assert_eq!(blocks.len(), pending.len(), "sparse writes must not merge");
                let retained = pending.len() * std::mem::size_of::<SmallWrite>()
                    + blocks.len() * std::mem::size_of::<CoalescedBlock>();
                assert!(retained <= 1 << 20, "flush metadata {retained} B over 1 MiB");
                pending.clear();
                scratch.clear();
                flushes += 1;
            }
            let off = scratch.len() as u32;
            scratch.push(0);
            pending.push(SmallWrite { at: i * step, seq: i + 1, scratch_off: off, len: 1, chunk: 0 });
            peak_writes = peak_writes.max(pending.len());
            assert!(pending.len() <= MAX_PENDING_WRITES, "buffered {} writes over the cap", pending.len());
            // Worst-case plan for this buffered state: one block per write.
            let metadata = pending.len()
                * (std::mem::size_of::<SmallWrite>() + std::mem::size_of::<CoalescedBlock>());
            peak_metadata = peak_metadata.max(metadata);
            assert!(metadata <= 1 << 20, "buffered metadata {metadata} B over 1 MiB");
        }
        assert_eq!(peak_writes, MAX_PENDING_WRITES, "the cap must actually be reached");
        assert_eq!(flushes, 1, "two cap windows need exactly one early flush");
        assert_eq!(
            peak_metadata,
            MAX_PENDING_WRITES
                * (std::mem::size_of::<SmallWrite>() + std::mem::size_of::<CoalescedBlock>())
        );
        assert_eq!(peak_metadata, 589_824, "x64 metadata budget changed");
    }

    #[test]
    fn retry_after_partial_flush_preserves_chronological_order() {
        let heap_start = 0x4000_0000usize;
        let mut scratch = Vec::new();
        let mut pending = Vec::new();
        let mut next_seq = 1u64;
        let mut push = |pending: &mut Vec<SmallWrite>, scratch: &mut Vec<u8>, at: u64, bytes: &[u8]| {
            let off = scratch.len() as u32;
            let seq = next_seq;
            next_seq += 1;
            scratch.extend_from_slice(bytes);
            pending.push(SmallWrite { at, seq, scratch_off: off, len: bytes.len() as u32, chunk: 0 });
        };
        // 3 early blocks that will "flush" before Err(want)
        push(&mut pending, &mut scratch, 0, &[0x01; 16]);
        push(&mut pending, &mut scratch, 2000, &[0x02; 16]);
        push(&mut pending, &mut scratch, 4000, &[0x03; 16]);
        // 2 later blocks that stay pending after Err(want)
        push(&mut pending, &mut scratch, 10_000, &[0xAA; 16]);
        push(&mut pending, &mut scratch, 20_000, &[0xBB; 16]);

        let mut blocks = Vec::new();
        coalesce_spans_into(&mut pending, heap_start, &[], 0, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 5);
        // Simulate Err(want) on block index 3: keep remaining tail [3..].
        retain_unflushed_writes(&mut pending, blocks[3].first);
        assert_eq!(pending.len(), 2);

        // While the Feed lock is dropped for want.make(), another thread writes
        // newer bytes overlapping the pending write at 10_000.
        push(&mut pending, &mut scratch, 10_000, &[0xCC; 16]);

        coalesce_spans_into(&mut pending, heap_start, &[], 0, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 2);
        assert_eq!((blocks[0].start, blocks[0].end, blocks[0].has_overlap), (10_000, 10_016, true));

        let mut out = Vec::new();
        let group = &mut pending[blocks[0].first..blocks[0].first + blocks[0].count];
        assemble_block(blocks[0].start, blocks[0].end, group, &scratch, &mut out, |_, _| unreachable!());
        assert_eq!(out, vec![0xCCu8; 16], "newer write arriving during retry must beat older pending snapshot");
    }

    #[test]
    fn overlapping_writes_across_max_span_boundary_keep_last_writer_wins() {
        let heap_start = 0x5000_0000usize;
        let max_span = 128u64;
        let mut scratch = Vec::new();
        let mut next_seq = 1u64;
        let mut push = |at: u64, bytes: &[u8]| -> SmallWrite {
            let off = scratch.len() as u32;
            let seq = next_seq;
            next_seq += 1;
            scratch.extend_from_slice(bytes);
            SmallWrite { at, seq, scratch_off: off, len: bytes.len() as u32, chunk: 0 }
        };
        // Older write straddling the max_span boundary [104..144) = 0x11
        let w_old = push(104, &[0x11; 40]);
        // Leading write [0..96) = 0x22
        let w_head = push(0, &[0x22; 96]);
        // Newer write [96..120) = 0x99 (touching w_head, overlapping w_old on [104..120))
        let w_new = push(96, &[0x99; 24]);

        let mut writes = vec![w_old, w_head, w_new];
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &[], 0, max_span, MAX_BRIDGED_GAP_BYTES, &mut blocks);

        // Emitted blocks must be strictly disjoint so copy_runs never reorders overlaps.
        for pair in blocks.windows(2) {
            assert!(pair[0].end <= pair[1].start, "emitted blocks overlapped: {:?} vs {:?}", pair[0], pair[1]);
        }

        // Apply all blocks sequentially to a simulated GPU buffer and verify byte-for-byte result.
        let mut gpu = vec![0u8; 160];
        let mut out = Vec::new();
        for b in &blocks {
            let group = &mut writes[b.first..b.first + b.count];
            assemble_block(b.start, b.end, group, &scratch, &mut out, |_, _| unreachable!());
            gpu[b.start as usize..b.end as usize].copy_from_slice(&out);
        }
        assert_eq!(&gpu[0..96], &[0x22; 96]);
        assert_eq!(&gpu[96..120], &[0x99; 24], "newer write must win over older write on [104..120)");
        assert_eq!(&gpu[120..144], &[0x11; 24]);
    }

    #[test]
    fn zero_max_gap_merges_only_overlapping_and_touching() {
        let heap_start = 0x6000_0000usize;
        let mut writes = vec![
            sw(0, 0, 32),
            sw(16, 32, 32), // overlaps -> merges
            sw(48, 64, 16), // touching -> merges
            sw(65, 80, 16), // 1-byte gap -> MUST NOT merge when max_gap == 0
        ];
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &[], 0, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 2);
        assert_eq!((blocks[0].start, blocks[0].end, blocks[0].has_overlap), (0, 64, true));
        assert_eq!((blocks[1].start, blocks[1].end, blocks[1].has_overlap), (65, 81, false));
    }

    #[test]
    fn compact_pending_reclaims_flushed_scratch_and_preserves_order() {
        let mut scratch = Vec::new();
        scratch.extend_from_slice(&[0xFF; 100]); // dead flushed bytes [0..100)
        let off1 = scratch.len() as u32;
        scratch.extend_from_slice(&[0x11; 8]);
        scratch.extend_from_slice(&[0xEE; 50]); // dead flushed bytes
        let off2 = scratch.len() as u32;
        scratch.extend_from_slice(&[0x22; 12]);

        // Unsorted by scratch_off (e.g. after coalesce_spans_into sorted by `at`)
        let mut pending = vec![
            SmallWrite { at: 10, seq: 2, scratch_off: off2, len: 12, chunk: 0 },
            SmallWrite { at: 500, seq: 1, scratch_off: off1, len: 8, chunk: 0 },
        ];
        let mut extra = Vec::new();
        compact_pending_writes(&mut pending, &mut scratch, &mut extra);
        assert_eq!(scratch.len(), 20);
        assert_eq!(pending[0], SmallWrite { at: 500, seq: 1, scratch_off: 0, len: 8, chunk: 0 });
        assert_eq!(pending[1], SmallWrite { at: 10, seq: 2, scratch_off: 8, len: 12, chunk: 0 });
        assert_eq!(&scratch[0..8], &[0x11; 8]);
        assert_eq!(&scratch[8..20], &[0x22; 12]);
    }

    #[test]
    fn pending_conflicts_skips_disjoint_large_writes_and_catches_overlap_or_gap() {
        let pending = vec![
            sw(1000, 0, 64),
            sw(5000, 64, 32),
        ];
        // Far away in both directions -> no flush needed (O(1) envelope skip)
        assert!(!pending_conflicts(&pending, 1000, 5032, 20_000, 30_000, 512));
        assert!(!pending_conflicts(&pending, 1000, 5032, 0, 400, 512));
        // Strictly outside pad (1064 + 512 = 1576) -> no conflict
        assert!(!pending_conflicts(&pending, 1000, 5032, 1576, 4488, 512));
        // Within pad of [1000, 1064) -> conflict
        assert!(pending_conflicts(&pending, 1000, 5032, 1500, 4000, 512));
        // Direct overlap with [5000, 5032) even with pad == 0 -> conflict
        assert!(pending_conflicts(&pending, 1000, 5032, 5016, 12_000, 0));
    }

    #[test]
    fn long_overlap_chain_stays_within_max_span_and_preserves_order() {
        let heap_start = 0x7000_0000usize;
        let max_span = 128u64;
        let mut scratch = Vec::new();
        let mut writes = Vec::new();
        let mut expected = vec![0u8; 512];

        // Build an overlapping staircase [0..448) > 3 * max_span, then add an
        // older write straddling a split boundary followed by a newer override.
        for i in 0..27u64 {
            let at = i * 16;
            let val = (i as u8).wrapping_add(1);
            let bytes = [val; 32];
            let off = scratch.len() as u32;
            scratch.extend_from_slice(&bytes);
            writes.push(SmallWrite { at, seq: i + 1, scratch_off: off, len: 32, chunk: 0 });
            expected[at as usize..at as usize + 32].fill(val);
        }
        // Newer write straddling the 128-byte and 256-byte boundaries ([120..264)).
        let override_bytes = [0xFEu8; 144];
        let off = scratch.len() as u32;
        scratch.extend_from_slice(&override_bytes);
        writes.push(SmallWrite { at: 120, seq: 100, scratch_off: off, len: 144, chunk: 0 });
        expected[120..264].fill(0xFE);

        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &[], 0, max_span, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert!(blocks.len() >= 4, "long overlap chain must split into <= max_span windows");
        for pair in blocks.windows(2) {
            assert!(pair[0].end <= pair[1].start, "split blocks overlapped: {:?} vs {:?}", pair[0], pair[1]);
        }

        let mut gpu = vec![0u8; 512];
        let mut out = Vec::new();
        for b in &blocks {
            assert!(b.end - b.start <= max_span, "span {} exceeded cap {max_span}", b.end - b.start);
            let group = &mut writes[b.first..b.first + b.count];
            assemble_block(b.start, b.end, group, &scratch, &mut out, |_, _| unreachable!());
            gpu[b.start as usize..b.end as usize].copy_from_slice(&out);
        }
        assert_eq!(gpu, expected);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn old_outside(from: usize, to: usize, skip: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut at = from;
        for &(a, b) in skip.iter().filter(|&&(a, b)| a < to && b > from) {
            if a > at {
                out.push((at, a));
            }
            at = at.max(b);
        }
        if at < to {
            out.push((at, to));
        }
        out
    }

    #[test]
    fn queued_copies_go_early_from_the_threshold_on_and_not_before() {
        // Small batches wait for the next submission; a frame's 22-25 MB
        // goes in multi-MB early sends without spamming copy lists.
        assert_eq!(EARLY_BYTES, 2 << 20);
        assert!(!early_due(0));
        assert!(!early_due(EARLY_BYTES - 1));
        assert!(early_due(EARLY_BYTES));
        assert!(EARLY_BYTES >= 64 << 10 && EARLY_BYTES <= 4 << 20);
        assert!(25_000_000 / EARLY_BYTES >= 8);
    }

    #[test]
    fn default_coalesce_gap_bridges_4kib_gaps_outside_cards_own_and_in_flight() {
        assert_eq!(COALESCE_GAP, 4096);
        // Keep coalesced spans strictly below Staging::ARENA_PIECE_MOST (4 MiB).
        assert!(MAX_SPAN_BYTES <= 4 << 20);
        let heap_start = 0x8000_0000usize;
        let cards_own = [(heap_start + 20_000, heap_start + 20_512)];
        let in_flight = [InFlightCopy {
            token: 1,
            from: heap_start + 30_000,
            to: heap_start + 30_256,
        }];
        let mut writes = vec![
            SmallWrite { at: 0, seq: 1, scratch_off: 0, len: 256, chunk: 0 },
            // 600 B gap (previously missed by 512 B COALESCE_GAP) -> merges
            SmallWrite { at: 856, seq: 2, scratch_off: 256, len: 256, chunk: 0 },
            // 4096 B gap (exact boundary) -> merges
            SmallWrite { at: 5208, seq: 3, scratch_off: 512, len: 256, chunk: 0 },
            // 4097 B gap (> COALESCE_GAP) -> splits
            SmallWrite { at: 9561, seq: 4, scratch_off: 768, len: 256, chunk: 0 },
            // Gap crosses cards_own [20_000, 20_512) -> MUST NOT merge
            SmallWrite { at: 19_000, seq: 5, scratch_off: 1024, len: 256, chunk: 0 },
            SmallWrite { at: 21_000, seq: 6, scratch_off: 1280, len: 256, chunk: 0 },
            // Gap crosses in_flight [30_000, 30_256) -> MUST NOT merge
            SmallWrite { at: 29_000, seq: 7, scratch_off: 1536, len: 256, chunk: 0 },
            SmallWrite { at: 31_000, seq: 8, scratch_off: 1792, len: 256, chunk: 0 },
        ];
        let mut blocks = Vec::new();
        coalesce_spans_into_with_in_flight(
            &mut writes,
            heap_start,
            &cards_own,
            &in_flight,
            COALESCE_GAP,
            MAX_SPAN_BYTES,
            MAX_BRIDGED_GAP_BYTES,
            &mut blocks,
        );
        assert_eq!(blocks.len(), 6);
        // First three writes (gaps 600 B and 4096 B) collapsed into one block [0, 5464).
        assert_eq!((blocks[0].start, blocks[0].end, blocks[0].count), (0, 5464, 3));
        // 4097 B gap started a new block.
        assert_eq!((blocks[1].start, blocks[1].end, blocks[1].count), (9561, 9817, 1));
        // cards_own split [19_000, 19_256) and [21_000, 21_256).
        assert_eq!((blocks[2].start, blocks[2].end), (19_000, 19_256));
        assert_eq!((blocks[3].start, blocks[3].end), (21_000, 21_256));
        // in_flight split [29_000, 29_256) and [31_000, 31_256).
        assert_eq!((blocks[4].start, blocks[4].end), (29_000, 29_256));
        assert_eq!((blocks[5].start, blocks[5].end), (31_000, 31_256));
    }

    #[test]
    fn outside_stack_first_matches_reference_and_avoids_heap_alloc() {
        // Common no-overlap fast path: 0 heap allocation.
        let skip = [(0x1000, 0x2000), (0x5000, 0x6000)];
        let pieces = outside(0x2000, 0x5000, &skip);
        assert_eq!(pieces.spilled.capacity(), 0);
        assert_eq!(pieces.into_iter().collect::<Vec<_>>(), vec![(0x2000, 0x5000)]);

        // Empty range or fully skipped range.
        assert!(outside(0x1200, 0x1800, &skip).into_iter().collect::<Vec<_>>().is_empty());
        assert!(outside(0x3000, 0x3000, &skip).into_iter().collect::<Vec<_>>().is_empty());

        // Spill past OUTSIDE_INLINE (7 disjoint pieces).
        let many_skip: Vec<(usize, usize)> = (0..6).map(|i| (100 + i * 20, 110 + i * 20)).collect();
        let got: Vec<_> = outside(90, 230, &many_skip).into_iter().collect();
        let expected = old_outside(90, 230, &many_skip);
        assert_eq!(got, expected);
        assert_eq!(got.len(), 7);

        // Randomized equivalence over 500 cases.
        let mut seed = 0xCAFE_BABE_1357_2468u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..500 {
            let mut skip = Vec::new();
            let mut cur = (next() % 40) as usize;
            let n = (next() % 10) as usize;
            for _ in 0..n {
                let len = 1 + (next() % 20) as usize;
                skip.push((cur, cur + len));
                cur += len + 1 + (next() % 20) as usize;
            }
            let from = (next() % 250) as usize;
            let to = from + (next() % 200) as usize;
            let pieces = outside(from, to, &skip);
            let got: Vec<_> = pieces.iter().copied().collect();
            let got_into: Vec<_> = pieces.into_iter().collect();
            let expected = old_outside(from, to, &skip);
            assert_eq!(got, expected, "from={from} to={to} skip={skip:?}");
            assert_eq!(got_into, expected);
        }
    }

    #[test]
    fn coalesce_span_merges_only_contiguous_arena_copies_and_tracks_pieces() {
        // Touching arena cuts merge cleanly.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1280, 512), Some(768));
        // Non-16-aligned previous length -> next staging cut padded, offset does not touch -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 20, 1, Some(0), 32, 1044, 16), None);
        // Destination gap -> no merge (never overwrites gap bytes).
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1280 + 64, 256), None);
        // Overlapping / out-of-order destination -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1024, 256), None);
        // Different staging arena -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(1), 256, 1280, 256), None);
        // Standalone upload buffer (`arena: None`) -> never merged (each must retire separately).
        assert_eq!(can_coalesce_span(None, 0, 1024, 256, 1, None, 256, 1280, 256), None);
        // Piece count saturation guard.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, u32::MAX, Some(0), 256, 1280, 256), None);

        // Simulate a stream of cuts and verify total `pieces` equals total cuts (preserving Staging::waiting).
        struct FakeQueued {
            arena: Option<usize>,
            offset: u64,
            at: u64,
            len: u64,
            pieces: u32,
        }
        let mut q: Vec<FakeQueued> = Vec::new();
        let mut staging_offset = 0u64;
        let mut total_cuts = 0u32;
        for i in 0..200u64 {
            let len: u64 = if i % 11 == 0 { 20 } else { 256 };
            let at = if i % 25 == 0 { i * 1024 } else { q.last().map_or(0, |p| p.at + p.len) };
            let offset = staging_offset;
            staging_offset += len.next_multiple_of(16);
            total_cuts += 1;
            if let Some(prev) = q.last_mut()
                && let Some(merged_len) =
                    can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, Some(0), offset, at, len)
            {
                prev.len = merged_len;
                prev.pieces += 1;
            } else {
                q.push(FakeQueued { arena: Some(0), offset, at, len, pieces: 1 });
            }
        }
        assert!(q.len() < 40, "expected substantial coalescing, got {} entries from 200 cuts", q.len());
        assert_eq!(q.iter().map(|e| e.pieces).sum::<u32>(), total_cuts);
    }

    #[test]
    fn staging_taken_decremented_once_per_coalesced_cut() {
        // Mirrors `Staging::cut_current` (+1 waiting per cut) and `Staging::taken`
        // (-1 waiting per call) across 2 arenas plus standalone (`arena: None`) cuts,
        // exercising the exact `take_queued_pieces` drain helper used by `take_for_send` and `send`.
        struct Entry {
            arena: Option<usize>,
            offset: u64,
            at: u64,
            len: u64,
            pieces: u32,
        }

        let mut waiting = [0u32; 2];
        let mut cuts_per_arena = [0u32; 2];
        let mut standalone_cuts = 0u32;
        let mut arena_off = [0u64; 2];
        let mut queued: Vec<Entry> = Vec::new();

        let mut push_cut = |arena: Option<usize>, at: u64, len: u64| {
            let offset = match arena {
                Some(i) => {
                    waiting[i] += 1;
                    cuts_per_arena[i] += 1;
                    let off = arena_off[i];
                    arena_off[i] += len.max(1).next_multiple_of(16);
                    off
                }
                None => {
                    standalone_cuts += 1;
                    0
                }
            };
            if let Some(prev) = queued.last_mut()
                && let Some(merged_len) =
                    can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, arena, offset, at, len)
            {
                prev.len = merged_len;
                prev.pieces += 1;
            } else {
                queued.push(Entry { arena, offset, at, len, pieces: 1 });
            }
        };

        // 5 contiguous cuts in arena 0 -> coalesced into 1 entry with pieces == 5.
        for i in 0..5u64 {
            push_cut(Some(0), 0x1000 + i * 256, 256);
        }
        // Standalone cut (`arena: None`) -> never merges.
        push_cut(None, 0x1500, 256);
        // 4 contiguous cuts in arena 1 -> coalesced into 1 entry with pieces == 4.
        for i in 0..4u64 {
            push_cut(Some(1), 0x4000 + i * 512, 512);
        }
        // Non-16-aligned tail merges into the preceding aligned run, while the cut
        // AFTER it (offset padded to 16 bytes) does NOT merge across the 12-byte pad.
        push_cut(Some(1), 0x4800, 20);
        push_cut(Some(1), 0x4814, 64);

        assert_eq!(queued.len(), 4);
        assert_eq!(queued[0].pieces, 5);
        assert_eq!(queued[1].pieces, 1);
        assert_eq!(queued[2].pieces, 5);
        assert_eq!(queued[3].pieces, 1);
        assert_eq!(waiting, [5, 6]);

        let mut taken_per_arena = [0u32; 2];
        let mut taken_none = 0u32;
        take_queued_pieces(
            &queued,
            |e| (e.arena, e.pieces),
            |arena| match arena {
                Some(i) => {
                    assert!(waiting[i] > 0, "Staging::taken underflow on arena {i}");
                    waiting[i] -= 1;
                    taken_per_arena[i] += 1;
                }
                None => taken_none += 1,
            },
        );
        assert_eq!(waiting, [0, 0]);
        assert_eq!(taken_per_arena, cuts_per_arena);
        assert_eq!(taken_none, standalone_cuts);
    }

    #[test]
    fn queued_mirror_concurrent_append_and_drain_never_hides_nonempty_queue() {
        use std::sync::atomic::AtomicUsize;

        // Mirrors the exact `FEED` + `QUEUED` protocol:
        // - Producers hold mutex, either coalesce into `last_mut()` or push and
        //   set `flag.store(true, Release)` only when transitioning empty -> non-empty.
        // - Drainers gate on `flag.load(Acquire)`, take mutex, store `flag.store(false, Release)`,
        //   and drain via `mem::take`.
        struct MockFeed {
            flag: AtomicBool,
            queue: Mutex<Vec<(u64, u64, u32)>>, // (at, len, pieces)
        }

        let feed = Arc::new(MockFeed { flag: AtomicBool::new(false), queue: Mutex::new(Vec::new()) });
        let stop = Arc::new(AtomicBool::new(false));
        let drained_pieces = Arc::new(AtomicUsize::new(0));

        const PRODUCERS: usize = 4;
        const ITEMS_PER_PRODUCER: usize = 4_000;

        let mut consumers = Vec::new();
        for _ in 0..2 {
            let f = Arc::clone(&feed);
            let stop = Arc::clone(&stop);
            let drained = Arc::clone(&drained_pieces);
            consumers.push(std::thread::spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    if f.flag.load(Ordering::Acquire) {
                        let batch = {
                            let mut q = f.queue.lock().unwrap();
                            f.flag.store(false, Ordering::Release);
                            if q.is_empty() {
                                continue;
                            }
                            std::mem::take(&mut *q)
                        };
                        let pieces: usize = batch.iter().map(|&(_, _, p)| p as usize).sum();
                        drained.fetch_add(pieces, Ordering::Relaxed);
                    } else {
                        std::thread::yield_now();
                    }
                }
            }));
        }

        let mut producers = Vec::new();
        for tid in 0..PRODUCERS {
            let f = Arc::clone(&feed);
            producers.push(std::thread::spawn(move || {
                for i in 0..ITEMS_PER_PRODUCER {
                    let mut q = f.queue.lock().unwrap();
                    let at = ((tid * ITEMS_PER_PRODUCER + i) as u64) * 256;
                    // Exercise both the coalescing branch (no flag write) and the empty -> non-empty branch.
                    if let Some(prev) = q.last_mut()
                        && prev.0 + prev.1 == at
                    {
                        prev.1 += 256;
                        prev.2 += 1;
                    } else {
                        let was_empty = q.is_empty();
                        q.push((at, 256, 1));
                        if was_empty {
                            f.flag.store(true, Ordering::Release);
                        }
                    }
                }
            }));
        }

        for p in producers {
            p.join().unwrap();
        }
        stop.store(true, Ordering::Release);
        for c in consumers {
            c.join().unwrap();
        }

        // One final check using ONLY the `QUEUED` mirror: if anything remained in the queue,
        // `flag` MUST be true (never hidden behind `false`).
        if feed.flag.load(Ordering::Acquire) {
            let batch = {
                let mut q = feed.queue.lock().unwrap();
                feed.flag.store(false, Ordering::Release);
                std::mem::take(&mut *q)
            };
            let pieces: usize = batch.iter().map(|&(_, _, p)| p as usize).sum();
            drained_pieces.fetch_add(pieces, Ordering::Relaxed);
        }

        assert!(
            feed.queue.lock().unwrap().is_empty(),
            "non-empty queue was hidden behind QUEUED == false"
        );
        assert!(!feed.flag.load(Ordering::Acquire));
        assert_eq!(drained_pieces.load(Ordering::Relaxed), PRODUCERS * ITEMS_PER_PRODUCER);
    }

    #[test]
    #[ignore = "manual release benchmark"]
    fn benchmark_heapfeed_outside_and_coalesce() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1. outside() on 4 cards_own ranges x 2,000,000 announcements.
        const ANNOUNCE: usize = 2_000_000;
        let skip = [(0x10_0000, 0x20_0000), (0x40_0000, 0x50_0000), (0x80_0000, 0x90_0000), (0xC0_0000, 0xD0_0000)];
        let ranges = [(0x25_0000, 0x25_1000), (0x35_0000, 0x45_0000), (0x01_0000, 0x02_0000), (0xE0_0000, 0xE1_0000)];

        let t0 = Instant::now();
        let mut old_bytes = 0usize;
        for i in 0..ANNOUNCE {
            let (from, to) = ranges[i & 3];
            for (a, b) in old_outside(black_box(from), black_box(to), black_box(&skip)) {
                old_bytes += b - a;
            }
        }
        let old_outside_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let mut new_bytes = 0usize;
        for i in 0..ANNOUNCE {
            let (from, to) = ranges[i & 3];
            for (a, b) in outside(black_box(from), black_box(to), black_box(&skip)) {
                new_bytes += b - a;
            }
        }
        let new_outside_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(old_bytes, new_bytes);

        println!(
            "heapfeed outside() ({ANNOUNCE} announcements, 4 cards_own ranges): old={old_outside_ms:.2} ms -> new={new_outside_ms:.2} ms ({:.2}x)",
            old_outside_ms / new_outside_ms
        );
    }

    #[test]
    fn dedup_spans_drops_overwritten_and_preserves_exact_bytes() {
        // 1. Full overwrite drops the earlier copy completely.
        let spans = vec![(100, 50), (0, 200)];
        let kept = dedup_spans(&spans);
        assert_eq!(kept, vec![DedupPiece { orig_idx: 1, delta_offset: 0, at: 0, len: 200 }]);

        // 2. Front & tail overlaps trim without adding extra copies.
        let spans = vec![(0, 100), (0, 30), (70, 50)];
        let kept = dedup_spans(&spans);
        assert_eq!(
            kept,
            vec![
                DedupPiece { orig_idx: 0, delta_offset: 30, at: 30, len: 40 },
                DedupPiece { orig_idx: 1, delta_offset: 0, at: 0, len: 30 },
                DedupPiece { orig_idx: 2, delta_offset: 0, at: 70, len: 50 },
            ]
        );

        // 3. Large interior hole (>= 1024 B) splits; tiny interior hole (< 1024 B) stays unsplit chronologically.
        let big = dedup_spans(&[(0, 4096), (1024, 2048)]);
        assert_eq!(
            big,
            vec![
                DedupPiece { orig_idx: 0, delta_offset: 0, at: 0, len: 1024 },
                DedupPiece { orig_idx: 0, delta_offset: 3072, at: 3072, len: 1024 },
                DedupPiece { orig_idx: 1, delta_offset: 0, at: 1024, len: 2048 },
            ]
        );
        let tiny = dedup_spans(&[(0, 4096), (1024, 64)]);
        assert_eq!(
            tiny,
            vec![
                DedupPiece { orig_idx: 0, delta_offset: 0, at: 0, len: 4096 },
                DedupPiece { orig_idx: 1, delta_offset: 0, at: 1024, len: 64 },
            ]
        );

        // 4. Differential fuzz: 200 random batches must produce byte-exact final memory.
        let mut seed = 0x5EED_CAFE_1234_5678u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..200 {
            let n = (next() % 48) as usize + 1;
            let mut spans = Vec::with_capacity(n);
            let mut payloads = Vec::with_capacity(n);
            for idx in 0..n {
                let at = (next() % 8192) as u64;
                let len = ((next() % 2048) + 1).min(8192 - at);
                spans.push((at, len));
                let tag = ((idx + 1) as u8).wrapping_mul(37);
                let data: Vec<u8> = (0..len as usize).map(|k| tag.wrapping_add(k as u8)).collect();
                payloads.push(data);
            }
            let mut expected = vec![0u8; 8192];
            for (&(at, len), data) in spans.iter().zip(&payloads) {
                expected[at as usize..(at + len) as usize].copy_from_slice(data);
            }
            let kept = dedup_spans(&spans);
            let mut actual = vec![0u8; 8192];
            for p in &kept {
                let src = &payloads[p.orig_idx][p.delta_offset as usize..(p.delta_offset + p.len) as usize];
                actual[p.at as usize..(p.at + p.len) as usize].copy_from_slice(src);
            }
            assert_eq!(actual, expected, "dedup_spans byte mismatch");
        }
    }

    #[test]
    fn in_flight_overlap_and_token_range_removal() {
        let mut active = vec![
            InFlightCopy { token: u64::MAX - 1, from: 0x1000, to: 0x2000 },
            InFlightCopy { token: u64::MAX, from: 0x4000, to: 0x5000 },
            InFlightCopy { token: 0, from: 0x8000, to: 0x9000 },
            InFlightCopy { token: 1, from: 0xa000, to: 0xb000 },
        ];
        // Adjacent ranges do not overlap; interior/boundary overlaps do.
        assert!(!in_flight_overlaps(&active, 0x0, 0x1000));
        assert!(!in_flight_overlaps(&active, 0x2000, 0x4000));
        assert!(in_flight_overlaps(&active, 0x1fff, 0x2001));
        assert!(in_flight_overlaps(&active, 0x3000, 0x4001));
        assert!(in_flight_overlaps(&active, 0x4500, 0x4600));
        assert!(!in_flight_overlaps(&active, 0xb000, 0xc000));

        // Wrap-around token range removal clears `[u64::MAX - 1, u64::MAX, 0]` cleanly.
        remove_in_flight_range(&mut active, u64::MAX - 1, 3);
        assert_eq!(active, vec![InFlightCopy { token: 1, from: 0xa000, to: 0xb000 }]);
    }

    #[test]
    fn extract_remaining_writes_preserves_chronological_bytes_without_mutating_prefix() {
        let orig = ScratchStore { primary: b"AAAA_BBBB_CCCC_DDDD".to_vec(), extra: Vec::new() };
        // Tail sorted by `at` rather than `seq`, as `coalesce_spans_into` leaves `writes`.
        let tail = vec![
            SmallWrite { at: 0x100, seq: 20, scratch_off: 10, len: 4, chunk: 0 }, // "CCCC"
            SmallWrite { at: 0x200, seq: 10, scratch_off: 5, len: 4, chunk: 0 },  // "BBBB"
            SmallWrite { at: 0x100, seq: 30, scratch_off: 15, len: 4, chunk: 0 }, // "DDDD" (overwrites "CCCC")
        ];
        let (rem, rem_scratch) = extract_remaining_writes(&tail, &orig);
        assert_eq!(rem.len(), 3);
        // Sorted chronologically by `seq`: BBBB (0..4), CCCC (4..8), DDDD (8..12).
        assert_eq!(&rem_scratch, b"BBBBCCCCDDDD");
        assert_eq!(rem[0], SmallWrite { at: 0x200, seq: 10, scratch_off: 0, len: 4, chunk: 0 });
        assert_eq!(rem[1], SmallWrite { at: 0x100, seq: 20, scratch_off: 4, len: 4, chunk: 0 });
        assert_eq!(rem[2], SmallWrite { at: 0x100, seq: 30, scratch_off: 8, len: 4, chunk: 0 });
    }

    #[test]
    fn out_of_order_overlapping_shards_replay_strictly_by_seq() {
        let heap_start = 0x9000_0000usize;
        // Simulate 3 per-thread shards drained in REVERSE chronological order:
        // - Shard C (drained FIRST -> chunk 0, scratch_off 0):  seq=3, [16..48) = 0x33
        // - Shard B (drained SECOND -> chunk 1, scratch_off 0): seq=2, [32..96) = 0x22
        // - Shard A (drained LAST -> chunk 2, scratch_off 0):   seq=1, [0..64)  = 0x11
        // Notice: `scratch_off` and `chunk` are deliberately INVERSE of `seq`!
        let mut feed = Feed {
            heap: None,
            queued: Vec::new(),
            pending_small: Vec::new(),
            pending_min_at: u64::MAX,
            pending_max_end: 0,
            pending_bytes: 0,
            coalesced_blocks: Vec::new(),
            scratch: Vec::new(),
            extra_scratches: Vec::new(),
            block_buf: Vec::new(),
            spare_writes: Vec::new(),
            spare_scratch: Vec::new(),
            spare_scratch_cap: 0,
            spare_block_buf: Vec::new(),
            staging: Staging::new("test", uploads_made),
            in_flight: Vec::new(),
            in_flight_tokens: Vec::new(),
            ready_entries: 0,
            ready_bytes: 0,
            next_token: 0,
            draining: 0,
            waiters: 0,
            cards_own: Vec::new(),
            counts: [0; 2 * EVENTS + 6],
            #[cfg(feature = "diagnostics")]
            regions: Vec::new(),
            #[cfg(feature = "diagnostics")]
            model: None,
            #[cfg(feature = "diagnostics")]
            follow: Follow::new(),
        };
        let make_shard = |at: u64, seq: u64, fill: u8, len: u32, pad_bytes: usize| -> ShardBuf {
            let mut sb = ShardBuf::new();
            sb.scratch.extend(std::iter::repeat_n(fill, len as usize));
            if pad_bytes > 0 {
                // Force > SMALL_SHARD_INLINE_COPY_MAX so zero-copy `extra_scratches` path runs.
                sb.scratch.extend(std::iter::repeat_n(0xEE, pad_bytes));
            }
            sb.writes.push(SmallWrite { at, seq, scratch_off: 0, len, chunk: 0 });
            sb
        };
        let mut shard_c = make_shard(16, 3, 0x33, 32, 0);
        let mut shard_b = make_shard(32, 2, 0x22, 64, SMALL_SHARD_INLINE_COPY_MAX + 64);
        let mut shard_a = make_shard(0, 1, 0x11, 64, SMALL_SHARD_INLINE_COPY_MAX + 64);

        assert!(feed.merge_shard_buf(&mut shard_c));
        assert!(feed.merge_shard_buf(&mut shard_b));
        assert!(feed.merge_shard_buf(&mut shard_a));
        assert_eq!(feed.extra_scratches.len(), 2, "large shards must attach zero-copy to extra_scratches");

        let scratches = ScratchStore {
            primary: std::mem::take(&mut feed.scratch),
            extra: std::mem::take(&mut feed.extra_scratches),
        };
        let mut writes = std::mem::take(&mut feed.pending_small);
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &[], 0, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 1);
        assert_eq!((blocks[0].start, blocks[0].end, blocks[0].has_overlap), (0, 96, true));

        let mut out = Vec::new();
        let group = &mut writes[blocks[0].first..blocks[0].first + blocks[0].count];
        assemble_block_with(
            blocks[0].start,
            blocks[0].end,
            group,
            |w| scratches.slice(w.chunk, w.scratch_off, w.len),
            &mut out,
            |_, _| unreachable!(),
        );
        // Expected byte-exact replay: seq=1 [0..64]=0x11, seq=2 [32..96]=0x22, seq=3 [16..48]=0x33.
        let mut expected = vec![0u8; 96];
        expected[0..64].fill(0x11);
        expected[32..96].fill(0x22);
        expected[16..48].fill(0x33);
        assert_eq!(out, expected);
    }

    #[test]
    fn recycle_pools_keep_finished_scratch_even_when_feed_scratch_is_nonempty() {
        let mut feed = Feed {
            heap: None,
            queued: Vec::new(),
            pending_small: Vec::new(),
            pending_min_at: u64::MAX,
            pending_max_end: 0,
            pending_bytes: 0,
            coalesced_blocks: Vec::new(),
            scratch: vec![0xAA; 1024], // NON-EMPTY: old code dropped finished scratch here!
            extra_scratches: Vec::new(),
            block_buf: Vec::new(),
            spare_writes: Vec::new(),
            spare_scratch: Vec::new(),
            spare_scratch_cap: 0,
            spare_block_buf: Vec::new(),
            staging: Staging::new("test", uploads_made),
            in_flight: Vec::new(),
            in_flight_tokens: Vec::new(),
            ready_entries: 0,
            ready_bytes: 0,
            next_token: 0,
            draining: 0,
            waiters: 0,
            cards_own: Vec::new(),
            counts: [0; 2 * EVENTS + 6],
            #[cfg(feature = "diagnostics")]
            regions: Vec::new(),
            #[cfg(feature = "diagnostics")]
            model: None,
            #[cfg(feature = "diagnostics")]
            follow: Follow::new(),
        };
        let finished = Vec::with_capacity(256 << 10);
        let orig_ptr = finished.as_ptr();
        assert!(feed.recycle_scratch(finished).is_none());
        assert_eq!(feed.spare_scratch.len(), 1);
        let reused = feed.take_spare_scratch();
        assert_eq!(reused.as_ptr(), orig_ptr, "pooled scratch must be reused without realloc");
        assert_eq!(feed.spare_scratch_cap, 0);

        // Enforce total cap `SPARE_SCRATCH_TOTAL_CAP`: excess buffers overflow cleanly.
        let mut kept = 0usize;
        let mut overflowed = 0usize;
        for _ in 0..20 {
            let b = Vec::with_capacity(2 << 20);
            if feed.recycle_scratch(b).is_none() {
                kept += 1;
            } else {
                overflowed += 1;
            }
        }
        assert!(kept > 0 && overflowed > 0);
        assert!(feed.spare_scratch_cap <= SPARE_SCRATCH_TOTAL_CAP);
    }

    #[test]
    fn cards_own_snap_seqlock_validates_disjoint_overlap_updating_and_overflow() {
        let snap = CardsOwnSnap::new();
        assert_eq!(snap.try_check_disjoint(0x1000, 0x2000), Some(0));

        snap.begin_update();
        assert_eq!(snap.try_check_disjoint(0x1000, 0x2000), None, "odd seq must force slow path");
        snap.finish_update(&[(0x2000, 0x3000), (0x5000, 0x6000)]);

        assert_eq!(snap.try_check_disjoint(0x1000, 0x2000), Some(2));
        assert_eq!(snap.try_check_disjoint(0x3000, 0x5000), Some(2));
        assert_eq!(snap.try_check_disjoint(0x6000, 0x7000), Some(2));
        assert_eq!(snap.try_check_disjoint(0x1fff, 0x2001), None);
        assert_eq!(snap.try_check_disjoint(0x4f00, 0x5100), None);

        // Overflow past CARDS_OWN_SNAP_CAP forces slow path safely.
        let many: Vec<(usize, usize)> = (0..CARDS_OWN_SNAP_CAP + 1)
            .map(|i| (0x10000 + i * 0x1000, 0x10500 + i * 0x1000))
            .collect();
        snap.begin_update();
        snap.finish_update(&many);
        assert_eq!(snap.try_check_disjoint(0x100, 0x200), None);
    }

    #[test]
    fn token_before_direct_copies_and_in_flight_gap_guard() {
        assert!(!token_before(0, 0));
        assert!(token_before(0, 1));
        assert!(!token_before(1, 0));
        assert!(token_before(u64::MAX, 0));
        assert!(!token_before(0, u64::MAX));

        // Stack-first `DirectCopies` handles inline (<= 4), overflow (> 4), and clear().
        let mut dc = DirectCopies::new();
        assert!(dc.is_empty());
        for i in 0..6 {
            dc.push((0x1000 + i, 0x2000 + i, 64 + i));
        }
        assert!(!dc.is_empty());
        let mut seen = Vec::new();
        dc.for_each(|x| seen.push(x));
        assert_eq!(seen.len(), 6);
        assert_eq!(seen[0], (0x1000, 0x2000, 64));
        assert_eq!(seen[5], (0x1005, 0x2005, 69));
        dc.clear();
        assert!(dc.is_empty());

        // `coalesce_spans_into_with_in_flight` must not bridge a gap overlapping an in-flight copy.
        let heap_start = 0x1000_0000usize;
        let mut writes = vec![
            SmallWrite { at: 0x0, seq: 1, scratch_off: 0, len: 16, chunk: 0 },
            SmallWrite { at: 0x40, seq: 2, scratch_off: 16, len: 16, chunk: 0 },
        ];
        let in_flight = [InFlightCopy { token: 7, from: heap_start + 0x10, to: heap_start + 0x30 }];
        let mut blocks = Vec::new();
        coalesce_spans_into_with_in_flight(
            &mut writes,
            heap_start,
            &[],
            &in_flight,
            512,
            MAX_SPAN_BYTES,
            MAX_BRIDGED_GAP_BYTES,
            &mut blocks,
        );
        assert_eq!(blocks.len(), 2);
    }

    #[test]
    fn batch_token_coalesces_contiguous_flush_entries_and_blocks_cross_token_merge() {
        struct MockQueued {
            arena: Option<usize>,
            offset: u64,
            at: u64,
            len: u64,
            pieces: u32,
            token: Option<u64>,
        }

        let mut active = vec![
            InFlightToken { token: 10, bytes: 0, entries: 0, min_from: 0x1000, max_to: 0x2000 },
            InFlightToken { token: 11, bytes: 0, entries: 0, min_from: 0x4000, max_to: 0x5000 },
        ];
        // Same FlushBatch token (10) -> coalesces contiguous spans cleanly.
        assert!(tokens_can_coalesce(Some(10), Some(10), &active));
        // Different active tokens (10 vs 11) -> MUST NOT coalesce.
        assert!(!tokens_can_coalesce(Some(10), Some(11), &active));
        // Finished earlier token (9) followed by new active token (10) -> MUST NOT coalesce
        // (would block epoch drain of 9 behind still-in-flight 10).
        assert!(!tokens_can_coalesce(Some(9), Some(10), &active));
        // Active token (10) followed by synchronous None -> MUST NOT coalesce.
        assert!(!tokens_can_coalesce(Some(10), None, &active));
        // Completed token (9) followed by synchronous None -> safe to coalesce.
        assert!(tokens_can_coalesce(Some(9), None, &active));
        // Both synchronous None -> safe to coalesce.
        assert!(tokens_can_coalesce(None, None, &active));

        // Simulate 16 contiguous FlushBatch cuts sharing one batch token (10), then 1 gap,
        // then 4 more contiguous cuts sharing the same batch token (10).
        let mut q: Vec<MockQueued> = Vec::new();
        let mut staging_off = 0u64;
        for i in 0..20u64 {
            let at = if i < 16 { 0x1000 + i * 256 } else { 0x8000 + (i - 16) * 256 };
            let len = 256u64;
            let offset = staging_off;
            staging_off += len;
            let tok = Some(10u64);
            if let Some(prev) = q.last_mut()
                && tokens_can_coalesce(prev.token, tok, &active)
                && let Some(merged_len) =
                    can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, Some(0), offset, at, len)
            {
                prev.len = merged_len;
                prev.pieces += 1;
                active[0].bytes += len;
            } else {
                q.push(MockQueued { arena: Some(0), offset, at, len, pieces: 1, token: tok });
                active[0].bytes += len;
                active[0].entries += 1;
            }
        }
        assert_eq!(q.len(), 2, "20 cuts in 2 contiguous runs must coalesce to 2 queued entries");
        assert_eq!((q[0].len, q[0].pieces, q[0].token), (16 * 256, 16, Some(10)));
        assert_eq!((q[1].len, q[1].pieces, q[1].token), (4 * 256, 4, Some(10)));
        assert_eq!((active[0].entries, active[0].bytes), (2, 20 * 256));
    }

    #[test]
    fn split_ready_entries_o1_fast_paths_and_strict_fifo_mixed_tokens() {
        // 1. Empty `in_flight_tokens` fast path: O(1) `mem::take` preserves buffer pointer (0 allocs).
        let mut q: Vec<(u32, Option<u64>)> = (0..64).map(|i| (i, Some(i as u64))).collect();
        let orig_ptr = q.as_ptr();
        let mut ready_entries = q.len();
        let mut ready_bytes = 64 * 256;
        let drained = split_ready_entries(&mut q, &[], &mut ready_entries, &mut ready_bytes, |e| e.1);
        assert_eq!(drained.as_ptr(), orig_ptr, "empty in_flight must move Vec via mem::take without realloc");
        assert_eq!(drained.len(), 64);
        assert!(q.is_empty());
        assert_eq!((ready_entries, ready_bytes), (0, 0));

        // 2. All-in-flight fast path (`ready_entries == 0`): O(1) no-op, queued Vec untouched.
        let active_one = vec![InFlightToken {
            token: 100,
            bytes: 500 * 64,
            entries: 500,
            min_from: 0,
            max_to: 1000,
        }];
        let mut q2: Vec<(u32, Option<u64>)> = (0..500).map(|i| (i, Some(100))).collect();
        let q2_ptr = q2.as_ptr();
        let mut r_entries = 0usize;
        let mut r_bytes = 0u64;
        let drained2 = split_ready_entries(&mut q2, &active_one, &mut r_entries, &mut r_bytes, |e| e.1);
        assert!(drained2.is_empty());
        assert_eq!(q2.as_ptr(), q2_ptr, "all-in-flight fast path must not touch or reallocate queued");
        assert_eq!(q2.len(), 500);

        // 3. Mixed ready + in-flight tokens with modular u64::MAX wraparound and out-of-order completion:
        //    - token u64::MAX - 2: completed (< min_tok)
        //    - token u64::MAX - 1: STILL IN FLIGHT (min_tok)
        //    - token u64::MAX:     completed (finished out-of-order while u64::MAX - 1 is still active)
        //    - token 0:            STILL IN FLIGHT
        //    - token None:         synchronous ready
        let active_mixed = vec![
            InFlightToken { token: u64::MAX - 1, bytes: 128, entries: 2, min_from: 0, max_to: 128 },
            InFlightToken { token: 0, bytes: 64, entries: 1, min_from: 256, max_to: 320 },
        ];
        assert!(has_in_flight_before(&active_mixed, u64::MAX));
        assert!(has_in_flight_before(&active_mixed, 0));
        assert!(!has_in_flight_before(&active_mixed, u64::MAX - 1));
        assert!(!has_in_flight_before(&active_mixed, u64::MAX - 2));
        assert!(!token_in_flight_tokens(&active_mixed, u64::MAX - 2));
        assert!(token_in_flight_tokens(&active_mixed, u64::MAX - 1));
        assert!(!token_in_flight_tokens(&active_mixed, u64::MAX));
        assert!(token_in_flight_tokens(&active_mixed, 0));

        let mut q3 = vec![
            (1u32, Some(u64::MAX - 2)), // ready (< min_tok)
            (2u32, Some(u64::MAX - 1)), // in-flight
            (3u32, None),               // ready (None)
            (4u32, Some(u64::MAX)),     // ready (finished out of order)
            (5u32, Some(0)),            // in-flight
            (6u32, Some(u64::MAX - 1)), // in-flight (second block of same batch)
            (7u32, Some(u64::MAX - 2)), // ready
        ];
        let mut r_entries3 = 4usize;
        let mut r_bytes3 = 1024u64;
        let drained3 = split_ready_entries(&mut q3, &active_mixed, &mut r_entries3, &mut r_bytes3, |e| e.1);
        assert_eq!(
            drained3.iter().map(|e| e.0).collect::<Vec<_>>(),
            vec![1, 3, 4, 7],
            "ready entries must drain in strict FIFO order"
        );
        assert_eq!(
            q3.iter().map(|e| e.0).collect::<Vec<_>>(),
            vec![2, 5, 6],
            "still-in-flight entries must remain queued in strict FIFO order"
        );
        assert_eq!((r_entries3, r_bytes3), (0, 0));
    }

    #[test]
    fn small_write_32k_and_non_overlapping_buffer_heuristic() {
        // 32 KiB SmallWrite and 256 KiB shard threshold avoid double-copying
        // large uploads on CCD0 recording threads while keeping coalescing tight.
        assert_eq!(SMALL_MAX, 32 << 10);
        assert_eq!(SHARD_FLUSH_BYTES, 256 << 10);
        assert_eq!(STAGE_WAKE_BYTES, 1024 << 10);
        let big = SmallWrite { at: 0, seq: 1, scratch_off: 0, len: SMALL_MAX as u32, chunk: 0 };
        assert_eq!(big.len, 32_768);

        // Non-overlapping cached-RAM buffer heuristic: >= 4 writes and avg < 4 KiB.
        let sw = |at, scratch_off, len| SmallWrite {
            at,
            seq: u64::from(scratch_off) + 1,
            scratch_off,
            len,
            chunk: 0,
        };
        let small_3 = [sw(0, 0, 256), sw(256, 256, 256), sw(512, 512, 256)];
        assert!(!should_buffer_non_overlapping(&small_3));
        let small_4 = [sw(0, 0, 256), sw(256, 256, 256), sw(512, 512, 256), sw(768, 768, 256)];
        assert!(should_buffer_non_overlapping(&small_4));
        let large_4 = [sw(0, 0, 4096), sw(4096, 4096, 4096), sw(8192, 8192, 4096), sw(12288, 12288, 4096)];
        assert!(!should_buffer_non_overlapping(&large_4));

        // assemble_non_overlapping_into handles gaps without redundant zero-fill.
        let scratch = b"AAAABBBBCCCCDDDD";
        let group = [
            SmallWrite { at: 0, seq: 1, scratch_off: 0, len: 4, chunk: 0 },
            SmallWrite { at: 8, seq: 2, scratch_off: 4, len: 4, chunk: 0 },
            SmallWrite { at: 12, seq: 3, scratch_off: 8, len: 4, chunk: 0 },
            SmallWrite { at: 20, seq: 4, scratch_off: 12, len: 4, chunk: 0 },
        ];
        let mut out = vec![0xFFu8; 64];
        assemble_non_overlapping_into(
            0,
            24,
            &group,
            |w| &scratch[w.scratch_off as usize..w.scratch_off as usize + w.len as usize],
            &mut out,
            |_gap_at, dst, gap_len| unsafe { std::ptr::write_bytes(dst, 0x55, gap_len) },
        );
        assert_eq!(&out[0..4], b"AAAA");
        assert_eq!(&out[4..8], &[0x55; 4]);
        assert_eq!(&out[8..12], b"BBBB");
        assert_eq!(&out[12..16], b"CCCC");
        assert_eq!(&out[16..20], &[0x55; 4]);
        assert_eq!(&out[20..24], b"DDDD");
    }
}
