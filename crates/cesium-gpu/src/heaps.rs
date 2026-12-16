//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next. vkd3d-proton cuts its buffers so by itself.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not. So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), a list's indirect arguments, and buffer objects'
//! uploaded copies, whose every byte of the object goes up before their
//! first use (`crate::shadow`'s `Shadow::uploaded_copy`). Host copies of
//! title memory are read where nothing was written: those in the PC's
//! memory up to 1 MiB are cut here too, and the CPU zeroes the buffer's
//! width when it is taken (`Host::shared_zeroed`; write-back memory, so a
//! memset); larger ones, and those in the card's memory, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`).
//!
//! **A host copy's piece rests** ([`copy_buffer`]). A copy is held by more
//! than the lists that use it: the table of title buffers, views, a thread's
//! answers. The last of them may let it go while a list being recorded or a
//! table not yet sent still names its address, and `crate::host::retire`
//! drops at once when no submission is running. A piece taken again at
//! once would be zeroed and filled for another copy before that list reads
//! it. So the piece of a destroyed copy is given back only when three
//! frames have begun since and every submission started by then has
//! finished: the wait a view slot the title freed makes before it goes
//! back to its pool (`crate::slotfree`, which shows why lists that can name
//! it are submitted by then).
//! [`rested`] gives back the pieces whose rest is over, once a submission.
//! While two heaps' worth rest (no frame begins through a load, say), host
//! copies are committed as before.
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool (`crate::sparse`), whose takers write every
//! byte before it is read too.
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. A heap
//! with every piece free is released, but for one spare of each kind kept
//! empty for the next buffers: made and let go every frame, they would
//! otherwise make and release a heap at the boundary, also while the card's
//! use is past the layer's target, where it stays on a small card. So
//! memory the reserved buffers give back is the card's again, but for one
//! heap. A heap's number stays its own while it lives (pieces name it); a released
//! one's number is taken by the next heap made. Releasing is safe once every
//! piece is free: a buffer's piece is given back when the host destroys the
//! buffer, and a [`Tiles`] only once no tile is mapped to it and no
//! submission may use it.
//!
//! **The lock.** `POOLS` protects the table of heaps and their free pieces.
//! The driver call that makes a heap is made with no lock held; the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Per-kind heap sizes and the largest buffer cut from one (larger ones are
/// committed, as before). Card-local heaps are 64 MiB (`>= MOST`); system-memory
/// heaps (`Upload`, `ReadBack`, `Shared`) are 32 MiB so a tiny allocation does
/// not pin 128 MiB of Shared GPU RAM.
const HEAP_CARD: u64 = 128 << 20;
const HEAP_PC: u64 = 32 << 20;
const MOST: u64 = 32 << 20;

/// How long an empty spare heap stays parked before normal maintenance releases it.
const SPARE_IDLE: Duration = Duration::from_secs(5);
/// Longer idle timeout for card-local spares when VRAM is not tight so bursty
/// allocations do not churn `CreateHeap` / release mid-gameplay.
const SPARE_IDLE_CARD: Duration = Duration::from_secs(30);
/// Shorter idle timeout for bursty/rare `ReadBack` spares.
const SPARE_IDLE_READBACK: Duration = Duration::from_secs(2);
/// Shorter idle timeout for PC-memory spares when VRAM is tight (over target),
/// avoiding per-frame `CreateHeap` thrash on active upload heaps while reclaiming
/// idle staging/shared heaps promptly.
const SPARE_IDLE_TIGHT_PC: Duration = Duration::from_secs(1);
/// Maximum combined bytes of parked empty PC-memory spare heaps (`Upload`,
/// `ReadBack`, `Shared`) kept idle across pools at once (two 32 MiB heaps).
const SPARE_BUDGET_PC: u64 = 2 * HEAP_PC;

/// The piece a buffer of `size` bytes takes (whole 64 KiB steps); `None`
/// where it is larger than [`MOST`] (the caller commits it).
fn piece_len(size: u64) -> Option<u64> {
    let len = size.max(1).next_multiple_of(STEP);
    (len <= MOST).then_some(len)
}
/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;

/// The width of a buffer of `size` bytes (none is empty): every byte of it
/// is the buffer's, and its piece ([`piece_len`]) has none fewer. What
/// `Host::shared_zeroed` zeroes.
pub(crate) fn width(size: u64) -> u64 {
    size.max(1)
}

/// Where a buffer's memory is and how it is reached.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s): ray tracing's instance scratch
    /// (`Host::shared_scratch`) and host copies of title memory
    /// (`Host::shared_zeroed`). One kind for both: the scratch is small and
    /// its heap stays as the kind's spare anyway, and a kind of the copies'
    /// own would keep a second spare heap empty.
    Shared = 3,
}

impl Kind {
    const ALL: [Kind; 4] = [Kind::Card, Kind::Upload, Kind::ReadBack, Kind::Shared];

    const fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Kind::Card),
            1 => Some(Kind::Upload),
            2 => Some(Kind::ReadBack),
            3 => Some(Kind::Shared),
            _ => None,
        }
    }

    /// The size of a heap of this kind.
    const fn heap_size(self) -> u64 {
        match self {
            Kind::Card => HEAP_CARD,
            Kind::Upload | Kind::ReadBack | Kind::Shared => HEAP_PC,
        }
    }

    /// Where its heaps lie, for `crate::hostmem`.
    const fn place(self) -> crate::hostmem::Place {
        match self {
            Kind::Card => crate::hostmem::Place::Card,
            Kind::Upload | Kind::ReadBack | Kind::Shared => crate::hostmem::Place::Pc,
        }
    }

    /// WDDM residency priority for a heap of this kind. `Kind::Card` uses
    /// `Elevated` (above WDDM `NORMAL` streamed textures, below `Critical`
    /// render/depth targets and frame-gen surfaces); PC staging heaps use `Low`.
    const fn residency_priority(self) -> crate::residency::Priority {
        match self {
            Kind::Card => crate::residency::Priority::Elevated,
            Kind::Upload | Kind::ReadBack | Kind::Shared => crate::residency::Priority::Low,
        }
    }
}

struct Heap<T = ID3D12Heap> {
    heap: T,
    size: u64,
    free: Free,
    /// When this heap became empty and parked as a spare; `None` while any piece is taken.
    empty_since: Option<Instant>,
}

impl<T> Heap<T> {
    fn empty(&self) -> bool {
        self.free.empty(self.size)
    }
}

/// Whether a parked empty spare heap of `kind` should be released at `now`.
fn should_release_spare(kind: Kind, empty_since: Instant, now: Instant, card_tight: bool) -> bool {
    let elapsed = now.saturating_duration_since(empty_since);
    if card_tight {
        match kind {
            Kind::Card => true,
            Kind::Upload | Kind::ReadBack | Kind::Shared => elapsed >= SPARE_IDLE_TIGHT_PC,
        }
    } else {
        match kind {
            Kind::ReadBack => elapsed >= SPARE_IDLE_READBACK,
            Kind::Card => elapsed >= SPARE_IDLE_CARD,
            Kind::Upload | Kind::Shared => elapsed >= SPARE_IDLE,
        }
    }
}

/// A heap's free pieces, apart from the heap (no device needed to test them).
struct Free {
    /// Offset to length, none touching another.
    pieces: BTreeMap<u64, u64>,
    /// Size-indexed view of [`Free::pieces`]: `(len, offset) -> ()` so
    /// [`Free::fit`] finds a piece in O(log N) instead of scanning linearly.
    by_size: BTreeMap<(u64, u64), ()>,
    /// Their bytes.
    bytes: u64,
}

impl Free {
    /// A new heap of `size` bytes whose first piece, `len` bytes at 0, is taken.
    fn first_taken(size: u64, len: u64) -> Free {
        let mut pieces = BTreeMap::new();
        let mut by_size = BTreeMap::new();
        let rem = size - len;
        if rem > 0 {
            pieces.insert(len, rem);
            by_size.insert((rem, len), ());
        }
        Free {
            pieces,
            by_size,
            bytes: rem,
        }
    }

    /// The smallest free piece at least `len` long (lowest offset on ties):
    /// its offset and length, in O(log N).
    fn fit(&self, len: u64) -> Option<(u64, u64)> {
        self.by_size
            .range((len, 0)..)
            .next()
            .map(|(&(n, at), &())| (at, n))
    }

    /// `len` bytes taken from the front of the free piece of `n` at `at` ([`Free::fit`]'s).
    fn take(&mut self, at: u64, n: u64, len: u64) {
        let removed = self.pieces.remove(&at);
        debug_assert_eq!(removed, Some(n));
        let removed_size = self.by_size.remove(&(n, at));
        debug_assert!(removed_size.is_some());
        if n > len {
            let rem = n - len;
            self.pieces.insert(at + len, rem);
            self.by_size.insert((rem, at + len), ());
        }
        self.bytes -= len;
    }

    /// A piece free again: joined with the free pieces beside it.
    fn give_back(&mut self, mut at: u64, mut len: u64) {
        self.bytes += len;
        if let Some((&before, &n)) = self.pieces.range(..at).next_back()
            && before + n == at
        {
            self.pieces.remove(&before);
            self.by_size.remove(&(n, before));
            at = before;
            len += n;
        }
        let after = at + len;
        if let Some(&n) = self.pieces.get(&after) {
            self.pieces.remove(&after);
            self.by_size.remove(&(n, after));
            len += n;
        }
        self.pieces.insert(at, len);
        self.by_size.insert((len, at), ());
    }

    /// Every piece of a heap of `size` bytes is free.
    fn empty(&self, size: u64) -> bool {
        self.bytes == size
    }
}

/// Give memory pressure time to ease before another 128 MiB allocation.
const HEAP_RETRY_DELAY: Duration = Duration::from_secs(1);

enum HeapCreation {
    Ready(u64),
    Cooling(u64, Instant),
    Retrying(u64),
    Refused,
}

#[derive(Debug, PartialEq, Eq)]
enum CreationNotice {
    OutOfMemory,
    Refused,
}

impl HeapCreation {
    /// Open one retry after the cooldown. The caller holds the pool lock.
    fn begin(&mut self, now: impl FnOnce() -> Instant) -> Option<u64> {
        match *self {
            Self::Ready(epoch) => Some(epoch),
            Self::Cooling(epoch, until) if now() >= until => {
                *self = Self::Retrying(epoch);
                Some(epoch)
            }
            _ => None,
        }
    }

    fn failed(
        &mut self,
        attempt: u64,
        error: Option<HRESULT>,
        now: impl FnOnce() -> Instant,
    ) -> Option<CreationNotice> {
        if matches!(self, Self::Refused) {
            return None;
        }
        if error != Some(HRESULT(crate::object::E_OUTOFMEMORY)) {
            *self = Self::Refused;
            return Some(CreationNotice::Refused);
        }
        let notice = match *self {
            Self::Ready(epoch) if epoch == attempt => Some(CreationNotice::OutOfMemory),
            Self::Retrying(epoch) if epoch == attempt => None,
            _ => return None,
        };
        // A new epoch leaves outstanding allocations unable to move the
        // deadline or reopen creation, whichever order they finish in.
        *self = Self::Cooling(attempt.wrapping_add(1), now() + HEAP_RETRY_DELAY);
        notice
    }

    fn succeeded(&mut self, attempt: u64) -> bool {
        if matches!(*self, Self::Retrying(epoch) if epoch == attempt) {
            *self = Self::Ready(attempt);
            true
        } else {
            false
        }
    }
}

struct Pool<T = ID3D12Heap> {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap<T>>>,
    creation: HeapCreation,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool {}

#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
enum HeapRequest<T> {
    Existing(T, usize, u64),
    Grow(u64),
}

impl<T: Clone> Pool<T> {
    fn try_take_existing(&mut self, len: u64) -> Option<(T, usize, u64)> {
        let fullest = self
            .heaps
            .iter()
            .enumerate()
            .filter_map(|(i, h)| {
                let h = h.as_ref()?;
                let (at, n) = h.free.fit(len)?;
                Some((h.free.bytes, i, at, n))
            })
            .min_by_key(|&(free, ..)| free);
        let (_, i, at, n) = fullest?;
        let h = self.heaps[i].as_mut()?;
        h.free.take(at, n, len);
        h.empty_since = None;
        Some((h.heap.clone(), i, at))
    }

    /// Take an existing fit before consulting the growth cooldown.
    fn request(&mut self, len: u64, now: impl FnOnce() -> Instant) -> Option<HeapRequest<T>> {
        if let Some((heap, i, at)) = self.try_take_existing(len) {
            return Some(HeapRequest::Existing(heap, i, at));
        }
        self.creation.begin(now).map(HeapRequest::Grow)
    }

    /// Returns a piece to `heap`, parks or releases the heap if it became empty,
    /// and collects any idle spare heaps in this pool eligible for release.
    fn give_back(
        &mut self,
        kind: Kind,
        heap: usize,
        at: u64,
        len: u64,
        now: Instant,
        card_tight: bool,
    ) -> Vec<Heap<T>> {
        let mut released = Vec::new();
        if let Some(Some(h)) = self.heaps.get_mut(heap) {
            h.free.give_back(at, len);
            if h.empty() {
                let other_empty = self
                    .heaps
                    .iter()
                    .enumerate()
                    .any(|(i, other)| i != heap && other.as_ref().is_some_and(Heap::empty));
                if other_empty || (card_tight && kind == Kind::Card) {
                    if let Some(gone) = self.heaps[heap].take() {
                        released.push(gone);
                    }
                } else if let Some(h) = self.heaps[heap].as_mut() {
                    h.empty_since = Some(now);
                }
            }
        }
        self.collect_expired_spares(kind, now, card_tight, &mut released);
        released
    }

    fn collect_expired_spares(
        &mut self,
        kind: Kind,
        now: Instant,
        card_tight: bool,
        released: &mut Vec<Heap<T>>,
    ) {
        for slot in &mut self.heaps {
            if slot.as_ref().is_some_and(|h| {
                h.empty()
                    && h.empty_since
                        .is_some_and(|since| should_release_spare(kind, since, now, card_tight))
            }) && let Some(gone) = slot.take()
            {
                released.push(gone);
            }
        }
    }

    fn has_idle_spare(&self) -> bool {
        self.heaps.iter().flatten().any(|h| h.empty_since.is_some())
    }
}

/// Evicts the oldest parked PC-memory empty spare heaps (`Upload`, `ReadBack`,
/// `Shared`) whenever their combined parked bytes exceed [`SPARE_BUDGET_PC`].
fn enforce_pc_spare_budget<T>(pools: &mut [Pool<T>; 4], released: &mut Vec<(Kind, Vec<Heap<T>>)>) {
    const PC_KINDS: [Kind; 3] = [Kind::Upload, Kind::ReadBack, Kind::Shared];
    let mut spares: Vec<(Instant, Kind, usize, u64)> = Vec::new();
    let mut total_bytes = 0u64;
    for kind in PC_KINDS {
        for (idx, slot) in pools[kind as usize].heaps.iter().enumerate() {
            if let Some(h) = slot
                && h.empty()
                && let Some(since) = h.empty_since
            {
                total_bytes += h.size;
                spares.push((since, kind, idx, h.size));
            }
        }
    }
    if total_bytes <= SPARE_BUDGET_PC {
        return;
    }
    // Evict oldest parked PC spares first until within budget.
    spares.sort_by_key(|&(since, _, _, _)| since);
    for (_, kind, idx, size) in spares {
        if total_bytes <= SPARE_BUDGET_PC {
            break;
        }
        if let Some(gone) = pools[kind as usize].heaps[idx].take() {
            total_bytes = total_bytes.saturating_sub(size);
            if let Some((_, list)) = released.iter_mut().find(|(k, _)| *k == kind) {
                list.push(gone);
            } else {
                released.push((kind, vec![gone]));
            }
        }
    }
}

#[cfg(test)]
pub(crate) static CARD_POOL_TEST_LOCK: Mutex<()> = Mutex::new(());

static POOLS: Mutex<[Pool; 4]> = Mutex::new(
    [const { Pool { heaps: Vec::new(), creation: HeapCreation::Ready(0) } }; 4],
);

/// Single-flight growth locks per [`Kind`] so concurrent misses do not trigger
/// a 128 MiB `CreateHeap` thundering herd. Always acquired outside [`POOLS`]
/// (lock order: `GROW[kind]` -> `POOLS`).
static GROW: [Mutex<()>; 4] = [
    Mutex::new(()),
    Mutex::new(()),
    Mutex::new(()),
    Mutex::new(()),
];

/// Buffers placed, buffers given back, pieces lost (a buffer that took no
/// private data), heaps released.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Lock-free mirror of whether any pool currently holds a parked empty spare heap.
static ANY_IDLE_SPARE: AtomicBool = AtomicBool::new(false);
/// Last frame on which [`rested`] swept idle spares.
static LAST_SPARE_SWEEP_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

fn pools() -> std::sync::MutexGuard<'static, [Pool; 4]> {
    POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

fn sync_idle_spare_flag(pools: &[Pool; 4]) {
    let any = pools.iter().any(Pool::has_idle_spare);
    ANY_IDLE_SPARE.store(any, Ordering::Release);
}

fn card_tight() -> bool {
    crate::cardmem::figures().is_some_and(|f| f.used > f.target())
}

/// Drops released heaps outside [`POOLS`] and updates memory accounting.
fn release_heaps(kind: Kind, released: Vec<Heap>) {
    for h in released {
        crate::hostmem::heap_of_pieces_gone(kind.place(), h.size);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        drop(h);
    }
}

/// Releases any parked empty spare heaps across all kinds that are past their
/// idle timeout or immediately reclaimable under VRAM pressure.
pub(crate) fn trim() {
    if !ANY_IDLE_SPARE.load(Ordering::Acquire) {
        return;
    }
    let tight = card_tight();
    let now = Instant::now();
    let mut released = Vec::new();
    {
        let mut pools = pools();
        for kind in Kind::ALL {
            let mut per_kind = Vec::new();
            pools[kind as usize].collect_expired_spares(kind, now, tight, &mut per_kind);
            if !per_kind.is_empty() {
                released.push((kind, per_kind));
            }
        }
        enforce_pc_spare_budget(&mut pools, &mut released);
        sync_idle_spare_flag(&pools);
    }
    for (kind, heaps) in released {
        release_heaps(kind, heaps);
    }
}

/// A piece of `len` bytes of a heap of `kind`: the heap, its number and the
/// offset. Taken from the fullest heap with a free piece that long (module
/// comment, "Heaps go back"), best fit within it; a heap is made when none
/// has room.
///
/// `POOLS` protects the table only: the heap is made with no `POOLS` lock
/// held, serialized per [`Kind`] by [`GROW`] so concurrent misses reuse the
/// newly created heap instead of creating duplicate 128 MiB heaps.
/// Out of memory pauses growth of that kind and admits one retry at a time.
#[track_caller]
fn take(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    let hit_and_expired = {
        let mut pools = pools();
        let pool = &mut pools[kind as usize];
        if let Some(hit) = pool.try_take_existing(len) {
            let mut expired = Vec::new();
            if pool.has_idle_spare() {
                pool.collect_expired_spares(kind, Instant::now(), false, &mut expired);
            }
            sync_idle_spare_flag(&pools);
            Some((hit, expired))
        } else {
            match pool.creation {
                HeapCreation::Refused | HeapCreation::Retrying(_) => return None,
                HeapCreation::Cooling(_, until) if Instant::now() < until => return None,
                _ => None,
            }
        }
    };
    if let Some((hit, expired)) = hit_and_expired {
        release_heaps(kind, expired);
        return Some(hit);
    }
    let _grow = GROW[kind as usize].lock().unwrap_or_else(|e| e.into_inner());
    let attempt = {
        let mut pools = pools();
        match pools[kind as usize].request(len, Instant::now)? {
            HeapRequest::Existing(heap, number, at) => {
                sync_idle_spare_flag(&pools);
                return Some((heap, number, at));
            }
            HeapRequest::Grow(attempt) => attempt,
        }
    };
    let heap_size = kind.heap_size();
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: heap_size,
        Properties: match kind {
            Kind::Card => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Kind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Kind::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        let error = made.err().map(|err| err.code());
        let notice = pools()[kind as usize].creation.failed(attempt, error, Instant::now);
        match notice {
            Some(CreationNotice::OutOfMemory) => tracing::warn!(
                kind = kind as usize,
                cooldown = ?HEAP_RETRY_DELAY,
                "out of memory creating a heap for placed buffers; pausing heap creation of this kind"
            ),
            Some(CreationNotice::Refused) => tracing::warn!(
                kind = kind as usize,
                ?error,
                "no heap for placed buffers; disabling heap creation of this kind"
            ),
            None => (),
        }
        return None;
    };
    crate::made::at("heap of placed buffers", heap_size);
    crate::hostmem::heap_of_pieces(kind.place(), heap_size);
    crate::residency::set_heap(device, &heap, kind.residency_priority());
    crate::host::name(&heap, || "a heap of placed buffers".into());
    let made = Heap {
        heap: heap.clone(),
        size: heap_size,
        free: Free::first_taken(heap_size, len),
        empty_since: None,
    };
    let mut pools = pools();
    let pool = &mut pools[kind as usize];
    let number = match pool.heaps.iter().position(Option::is_none) {
        Some(i) => {
            pool.heaps[i] = Some(made);
            i
        }
        None => {
            pool.heaps.push(Some(made));
            pool.heaps.len() - 1
        }
    };
    let recovered = pool.creation.succeeded(attempt);
    drop(pools);
    if recovered {
        tracing::info!(kind = kind as usize, "heap creation for placed buffers resumed");
    }
    Some((heap, number, 0))
}

/// Gives a placed buffer's piece back ([`put_back`]), counted.
fn give(kind: usize, heap: usize, at: u64, len: u64) {
    put_back(kind, heap, at, len);
    COUNT[1].fetch_add(1, Ordering::Relaxed);
}

/// Frames the submit thread must have begun since a copy's buffer was
/// destroyed before its piece's stamp is taken (module comment, "A host
/// copy's piece rests"; `crate::slotfree`'s `FRAMES`).
const REST_FRAMES: u64 = 3;

/// The piece of a destroyed host copy, resting before it is given back.
#[derive(Clone, Copy)]
struct Rest {
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
    /// The frame its buffer was destroyed in.
    frame: u64,
    /// The last submission started when [`REST_FRAMES`] frames had begun
    /// since; 0 until then.
    stamp: u64,
}

/// The resting pieces, oldest first, so that their frames and stamps rise
/// along the queue; those at `..stamped` have their stamp. `bytes`: their
/// lengths' sum.
struct Resting {
    pieces: VecDeque<Rest>,
    stamped: usize,
    bytes: u64,
}

impl Resting {
    const fn new() -> Self {
        Self { pieces: VecDeque::new(), stamped: 0, bytes: 0 }
    }

    fn push(&mut self, rest: Rest) {
        self.bytes += rest.len;
        self.pieces.push_back(Rest { stamp: 0, ..rest });
    }

    /// Stamps with `started` the pieces [`REST_FRAMES`] frames old at
    /// `frame`, and takes those whose stamp `finished` has reached. None is
    /// taken before: a piece given back early could be zeroed under a list
    /// that reads it, and one that waits only keeps its bytes a while.
    fn ready(&mut self, frame: u64, started: u64, finished: u64) -> Vec<Rest> {
        let stamp = started.max(1);
        while let Some(r) = self.pieces.get_mut(self.stamped) {
            if frame < r.frame.saturating_add(REST_FRAMES) {
                break;
            }
            r.stamp = stamp;
            self.stamped += 1;
        }
        let mut ready = Vec::new();
        while self.stamped > 0
            && let Some(r) = self.pieces.front()
            && finished >= r.stamp
        {
            self.bytes -= r.len;
            ready.extend(self.pieces.pop_front());
            self.stamped -= 1;
        }
        ready
    }

    fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }
}

static RESTING: Mutex<Resting> = Mutex::new(Resting::new());
/// Lock-free mirror of `!RESTING.is_empty()`, for [`rested`].
static ANY_RESTING: AtomicBool = AtomicBool::new(false);
/// Lock-free mirror of `RESTING`'s bytes, for [`copy_buffer`].
static RESTING_BYTES: AtomicU64 = AtomicU64::new(0);

/// Bytes of resting pieces past which a host copy of `kind` is committed again
/// ([`copy_buffer`]) until some go back: two heaps of `kind` (128 MiB for
/// `Card`, 64 MiB for `Upload`/`ReadBack`/`Shared`). Pieces wait for frames
/// to begin (`crate::frame::current`, the title's frame waits), and while
/// none begin, through a load or a hang, none go back, nor would a heap
/// made for more.
#[allow(dead_code)]
const fn rest_most(kind: Kind) -> u64 {
    2 * kind.heap_size()
}

/// Whether `resting` bytes leave room for another host copy's piece of `kind`.
#[allow(dead_code)]
fn rest_has_room(kind: Kind, resting: u64) -> bool {
    resting < rest_most(kind)
}

/// A destroyed copy's piece rests ([`Resting`]), still counted in its pool.
fn rest(rest: Rest) {
    let mut resting = RESTING.lock().unwrap_or_else(|e| e.into_inner());
    resting.push(rest);
    RESTING_BYTES.store(resting.bytes, Ordering::Relaxed);
    ANY_RESTING.store(true, Ordering::Release);
}

/// Once a submission (`Host::submit`, beside `crate::slotfree::send`): the
/// pieces of destroyed host copies whose rest is over are given back, and
/// parked empty spare heaps past their idle timeout (or under VRAM pressure)
/// are released once per frame.
pub(crate) fn rested() {
    if ANY_RESTING.load(Ordering::Acquire) {
        let ready = {
            let mut resting = RESTING.lock().unwrap_or_else(|e| e.into_inner());
            let ready = resting.ready(crate::frame::current(), crate::host::started(), crate::host::finished());
            RESTING_BYTES.store(resting.bytes, Ordering::Relaxed);
            ANY_RESTING.store(!resting.is_empty(), Ordering::Release);
            ready
        };
        for r in ready {
            crate::hostmem::piece_back(r.pool, r.kind.place(), r.len);
            give(r.kind as usize, r.heap, r.at, r.len);
        }
    }
    if ANY_IDLE_SPARE.load(Ordering::Acquire) {
        let frame = crate::frame::current();
        if LAST_SPARE_SWEEP_FRAME.swap(frame, Ordering::AcqRel) != frame {
            trim();
        }
    }
}

/// A piece free again: joined with the free pieces beside it. A heap it
/// leaves empty is released immediately if another empty spare exists or
/// VRAM is tight (`Kind::Card`), otherwise parked with a timestamp and
/// released once idle for [`SPARE_IDLE`].
fn put_back(kind: usize, heap: usize, at: u64, len: u64) {
    let Some(kind_enum) = Kind::from_index(kind) else { return };
    // Query VRAM figures before acquiring `POOLS` to keep lock ordering clean.
    let tight = card_tight();
    let now = Instant::now();
    let released = {
        let mut pools = pools();
        let mut released = Vec::new();
        let per_kind = pools[kind].give_back(kind_enum, heap, at, len, now, tight);
        if !per_kind.is_empty() {
            released.push((kind_enum, per_kind));
        }
        enforce_pc_spare_budget(&mut pools, &mut released);
        sync_idle_spare_flag(&pools);
        released
    };
    // Dropped outside the lock: the host's release of the heap(s).
    for (k, heaps) in released {
        release_heaps(k, heaps);
    }
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer (a host copy's after its rest, [`rest`]): private data of the
/// buffer, a minimal COM object (its first field the table of `IUnknown`'s
/// three methods). Its bytes are counted in `pool` (`crate::hostmem`) while
/// it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
    /// A host copy's ([`copy_buffer`]).
    rests: bool,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `place`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            if piece.rests {
                let frame = crate::frame::current();
                rest(Rest { pool: piece.pool, kind: piece.kind, heap: piece.heap, at: piece.at, len: piece.len, frame, stamp: 0 });
            } else {
                crate::hostmem::piece_back(piece.pool, piece.kind.place(), piece.len);
                give(piece.kind as usize, piece.heap, piece.at, piece.len);
            }
        }
        left
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    place(device, kind, pool, size, state, flags, false)
}

/// [`buffer`] for a host copy of title memory, whose piece rests once the
/// host destroys it before it is given back (module comment, "A host copy's
/// piece rests"); `None` also while [`rest_most`] bytes rest.
#[track_caller]
#[allow(dead_code)]
pub(crate) fn copy_buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    let resting = RESTING_BYTES.load(Ordering::Relaxed);
    if !rest_has_room(kind, resting) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                resting_mb = resting >> 20,
                "pieces of host copies wait for frames to begin before they go back: copies are committed until \
                 some do (said once)"
            );
        });
        return None;
    }
    place(device, kind, pool, size, state, flags, true)
}

/// Whether `buffer` is placed in a heap of ours (its piece is its private
/// data), not committed.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn placed_here(buffer: &ID3D12Resource) -> bool {
    let mut size = 0u32;
    // SAFETY: a size query of a live buffer's private data.
    unsafe { buffer.GetPrivateData(&KEY, &mut size, None) }.is_ok()
}

#[track_caller]
fn place(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
    rests: bool,
) -> Option<ID3D12Resource> {
    let len = piece_len(size)?;
    let (heap, number, at) = take(device, kind, len)?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: width(size),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = unsafe { device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made) };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        give(kind as usize, number, at, len);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?placed.err(),
                size,
                kind = kind as usize,
                "a buffer could not be placed in a heap of ours: committed instead (said once)"
            );
        });
        return None;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        kind,
        heap: number,
        at,
        len,
        rests,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // SAFETY: a plain call on a live buffer; the host takes a reference of
    // its own, and releases it when it destroys the buffer.
    if unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) }.is_err() {
        // The piece is given back when `unknown` goes, right here: keep it
        // out of the heap instead, so that nothing else is placed in it
        // while this buffer lives.
        std::mem::forget(unknown);
        COUNT[2].fetch_add(1, Ordering::Relaxed);
    }
    // Counted while taken; a lost piece stays counted, as it stays taken.
    crate::hostmem::piece(pool, kind.place(), len);
    COUNT[0].fetch_add(1, Ordering::Relaxed);
    Some(buffer)
}

/// A piece of a heap of ours with no buffer placed in it: memory that tiles of a reserved
/// resource are mapped to (`crate::sparse`). Counted in its pool (`crate::hostmem`) while it is
/// held, and given back when it is dropped: its holder drops it only once no tile is mapped to
/// it and no submission that may use it is running, so a piece is never another buffer's while
/// the card may reach it through a mapping.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    heap: ID3D12Heap,
    number: usize,
    at: u64,
    len: u64,
    kind: Kind,
    pool: crate::hostmem::Pool,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        crate::hostmem::piece_back(self.pool, self.kind.place(), self.len);
        put_back(self.kind as usize, self.number, self.at, self.len);
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind` for `pool`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(device: &ID3D12Device, kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) || len > MOST {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    crate::hostmem::piece(pool, kind.place(), len);
    Some(Tiles { heap, number, at, len, kind, pool })
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, pieces lost, heaps held, heaps released since the start.
pub(crate) fn counts() -> [u64; 5] {
    let heaps = pools().iter().map(|p| p.heaps.iter().flatten().count() as u64).sum();
    [
        COUNT[0].load(Ordering::Relaxed),
        COUNT[1].load(Ordering::Relaxed),
        COUNT[2].load(Ordering::Relaxed),
        heaps,
        COUNT[3].load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    const OOM: Option<HRESULT> = Some(HRESULT(crate::object::E_OUTOFMEMORY));

    fn unexpected_clock() -> Instant {
        panic!("this creation state should not need the clock");
    }

    #[test]
    fn out_of_memory_allows_one_retry_per_cooldown_until_recovered() {
        let start = Instant::now();
        let mut creation = HeapCreation::Ready(0);
        let attempt = creation.begin(unexpected_clock).unwrap();
        assert_eq!(creation.begin(unexpected_clock), Some(attempt));
        assert_eq!(
            creation.failed(attempt, OOM, || start),
            Some(CreationNotice::OutOfMemory)
        );

        let due = start + HEAP_RETRY_DELAY;
        assert_eq!(creation.begin(|| due - Duration::from_millis(1)), None);
        let retry = creation.begin(|| due).unwrap();
        assert_eq!(creation.begin(unexpected_clock), None);

        let failed_at = due + HEAP_RETRY_DELAY;
        assert_eq!(creation.failed(retry, OOM, || failed_at), None);
        let next_due = failed_at + HEAP_RETRY_DELAY;
        assert_eq!(creation.begin(|| next_due - Duration::from_millis(1)), None);
        let retry = creation.begin(|| next_due).unwrap();
        assert_eq!(creation.begin(unexpected_clock), None);
        assert!(creation.succeeded(retry));

        let successful = creation.begin(unexpected_clock).unwrap();
        let attempt = creation.begin(unexpected_clock).unwrap();
        assert_eq!(successful, attempt);
        assert!(!creation.succeeded(successful));
        assert_eq!(
            creation.failed(attempt, OOM, || next_due),
            Some(CreationNotice::OutOfMemory)
        );
    }

    #[test]
    fn outstanding_creations_cannot_change_a_newer_retry_epoch() {
        let start = Instant::now();
        let mut creation = HeapCreation::Ready(0);
        let attempt = creation.begin(unexpected_clock).unwrap();
        let early_oom = creation.begin(unexpected_clock).unwrap();
        let early_ok = creation.begin(unexpected_clock).unwrap();
        let late_ok = creation.begin(unexpected_clock).unwrap();
        let late_oom = creation.begin(unexpected_clock).unwrap();
        let after_recovery_oom = creation.begin(unexpected_clock).unwrap();
        assert_eq!(
            creation.failed(attempt, OOM, || start),
            Some(CreationNotice::OutOfMemory)
        );
        assert_eq!(creation.failed(early_oom, OOM, unexpected_clock), None);
        assert!(!creation.succeeded(early_ok));

        let retry = creation.begin(|| start + HEAP_RETRY_DELAY).unwrap();
        assert!(!creation.succeeded(late_ok));
        assert_eq!(creation.failed(late_oom, OOM, unexpected_clock), None);
        assert_eq!(creation.begin(unexpected_clock), None);
        assert!(creation.succeeded(retry));
        assert_eq!(creation.failed(after_recovery_oom, OOM, unexpected_clock), None);
        assert_eq!(creation.begin(unexpected_clock), Some(retry));
    }

    #[test]
    fn a_freed_range_bypasses_growth_during_cooldown_and_retry() {
        let start = Instant::now();
        let mut pool = Pool {
            heaps: vec![Some(Heap {
                heap: 17u8,
                size: HEAP_CARD,
                free: Free::first_taken(HEAP_CARD, HEAP_CARD),
                empty_since: None,
            })],
            creation: HeapCreation::Ready(0),
        };
        let growth = |pool: &mut Pool<u8>, now| match pool.request(STEP, || now) {
            Some(HeapRequest::Grow(epoch)) => epoch,
            _ => panic!("expected to begin a heap creation"),
        };
        let initial_oom = growth(&mut pool, start);
        let old_oom = growth(&mut pool, start);
        let old_success = growth(&mut pool, start);
        assert_eq!(pool.creation.failed(initial_oom, OOM, || start), Some(CreationNotice::OutOfMemory));

        let first_due = start + HEAP_RETRY_DELAY;
        let failed_retry = growth(&mut pool, first_due);
        assert_eq!(pool.creation.failed(failed_retry, OOM, || first_due), None);
        assert_eq!(pool.creation.failed(old_oom, OOM, unexpected_clock), None);

        let reuse = |pool: &mut Pool<u8>| {
            pool.heaps[0].as_mut().unwrap().free.give_back(STEP, STEP);
            assert_eq!(pool.request(STEP, unexpected_clock), Some(HeapRequest::Existing(17, 0, STEP)));
        };
        reuse(&mut pool);
        let next_due = first_due + HEAP_RETRY_DELAY;
        assert_eq!(pool.request(STEP, || next_due - Duration::from_millis(1)), None);
        let active = growth(&mut pool, next_due);
        assert!(!pool.creation.succeeded(old_success));
        reuse(&mut pool);
        assert_eq!(pool.request(STEP, unexpected_clock), None);
        assert!(pool.creation.succeeded(active));
        assert_eq!(pool.request(STEP, unexpected_clock), Some(HeapRequest::Grow(active)));
    }

    #[test]
    fn a_permanent_failure_wins_over_an_outstanding_retry_for_its_kind() {
        let start = Instant::now();
        let invalid = Some(HRESULT(crate::object::E_INVALIDARG));
        for failure in [invalid, None] {
            let [mut creation, mut other_kind] = [HeapCreation::Ready(0), HeapCreation::Ready(0)];
            let attempt = creation.begin(unexpected_clock).unwrap();
            let will_refuse = creation.begin(unexpected_clock).unwrap();
            let second_refusal = creation.begin(unexpected_clock).unwrap();
            assert_eq!(
                creation.failed(attempt, OOM, || start),
                Some(CreationNotice::OutOfMemory)
            );
            let retry = creation.begin(|| start + HEAP_RETRY_DELAY).unwrap();
            assert_eq!(
                creation.failed(will_refuse, failure, unexpected_clock),
                Some(CreationNotice::Refused)
            );
            assert!(!creation.succeeded(retry));
            assert_eq!(creation.failed(second_refusal, failure, unexpected_clock), None);
            assert_eq!(creation.begin(unexpected_clock), None);
            assert_eq!(other_kind.begin(unexpected_clock), Some(0));
        }
    }

    /// A buffer object's uploaded copy (`crate::shadow`'s
    /// `Shadow::uploaded_copy`) as it asks for it: a card-heap piece in the
    /// copies' pool with unordered access, of the asked width, given back
    /// when the host destroys it and then taken by the next one; a copy past
    /// the largest piece is left to the caller, which commits it. Skipped
    /// without a D3D12 device.
    #[test]
    fn uploaded_copies_are_card_heap_pieces_up_to_the_largest() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, D3D12CreateDevice,
        };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            eprintln!("no D3D12 device: skipped");
            return;
        }
        let device = device.expect("a device");
        let copy = |size| {
            buffer(
                &device,
                Kind::Card,
                crate::hostmem::Pool::Copies,
                size,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            )
        };
        for size in [STEP, 3 * STEP, MOST] {
            let placed = copy(size).expect("placed in a card heap");
            // SAFETY: a live buffer.
            let desc = unsafe { placed.GetDesc() };
            assert_eq!(desc.Width, size);
            assert!(desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
            // SAFETY: as above.
            let at = unsafe { placed.GetGPUVirtualAddress() };
            drop(placed);
            let again = copy(size).expect("placed again");
            // SAFETY: as above.
            assert_eq!(unsafe { again.GetGPUVirtualAddress() }, at, "the piece given back is taken again");
        }
        assert!(copy(MOST + STEP).is_none(), "past the largest piece: committed by the caller");
    }

    /// A destroyed host copy's piece goes back only when three frames have
    /// begun since and every submission started by then has finished, never
    /// earlier, oldest first; one destroyed later waits its own frames.
    #[test]
    fn a_copy_piece_rests_three_frames_and_the_submissions_started_by_then() {
        let piece = |at: u64, frame: u64| Rest {
            pool: crate::hostmem::Pool::Copies,
            kind: Kind::Shared,
            heap: 2,
            at,
            len: STEP,
            frame,
            stamp: 7,
        };
        let mut resting = Resting::new();
        resting.push(piece(0, 10));
        resting.push(piece(STEP, 11));
        assert_eq!(resting.pieces[0].stamp, 0, "pushed unstamped");
        assert_eq!(resting.bytes, 2 * STEP);
        assert!(resting.ready(12, 5, 5).is_empty(), "two frames since");
        // Frame 13: the first is stamped with submission 8, not yet finished.
        assert!(resting.ready(13, 8, 7).is_empty());
        assert!(resting.ready(13, 9, 7).is_empty(), "a later submission does not move its stamp");
        // Frame 14: the second is stamped with 9; 8 has finished.
        let ready = resting.ready(14, 9, 8);
        assert_eq!(ready.iter().map(|r| (r.at, r.stamp)).collect::<Vec<_>>(), vec![(0, 8)]);
        assert_eq!(resting.bytes, STEP);
        assert!(resting.ready(20, 12, 8).is_empty(), "9 has not finished");
        let ready = resting.ready(20, 12, 9);
        assert_eq!(ready.iter().map(|r| (r.at, r.stamp)).collect::<Vec<_>>(), vec![(STEP, 9)]);
        assert!(resting.is_empty() && resting.stamped == 0 && resting.bytes == 0);
        // Before any submission (started 0) the stamp is 1, which waits for one.
        resting.push(piece(0, 0));
        assert!(resting.ready(3, 0, 0).is_empty());
        assert_eq!(resting.ready(3, 0, 1).len(), 1);
    }

    /// Host copies are committed again once two heaps' worth of pieces
    /// rest, and placed below that.
    #[test]
    fn copies_are_committed_while_two_heaps_of_pieces_rest() {
        for kind in Kind::ALL {
            let cap = rest_most(kind);
            assert!(rest_has_room(kind, 0));
            assert!(rest_has_room(kind, cap - STEP));
            assert!(!rest_has_room(kind, cap));
            assert!(!rest_has_room(kind, u64::MAX));
        }
    }

    #[test]
    fn per_kind_heap_sizes_and_residency_priorities() {
        assert_eq!(Kind::Card.heap_size(), 128 << 20);
        assert_eq!(Kind::Upload.heap_size(), 32 << 20);
        assert_eq!(Kind::ReadBack.heap_size(), 32 << 20);
        assert_eq!(Kind::Shared.heap_size(), 32 << 20);
        for kind in Kind::ALL {
            assert!(kind.heap_size() >= MOST);
        }
        assert_eq!(rest_most(Kind::Card), 128 << 20);
        assert_eq!(rest_most(Kind::Shared), 64 << 20);
        assert_eq!(Kind::Card.residency_priority(), crate::residency::Priority::Elevated);
        assert_eq!(Kind::Upload.residency_priority(), crate::residency::Priority::Low);
        assert_eq!(Kind::ReadBack.residency_priority(), crate::residency::Priority::Low);
        assert_eq!(Kind::Shared.residency_priority(), crate::residency::Priority::Low);
    }

    #[test]
    fn idle_spare_heaps_evict_after_timeout_or_when_card_is_tight() {
        let t0 = Instant::now();
        let make_heap = |id: u8, kind: Kind| {
            let size = kind.heap_size();
            Heap {
                heap: id,
                size,
                free: Free::first_taken(size, STEP),
                empty_since: None,
            }
        };

        // 1. Normal mode: Card spare parks with timestamp, stays for < 5s, evicts at 5s.
        let mut card_pool = Pool {
            heaps: vec![Some(make_heap(1, Kind::Card))],
            creation: HeapCreation::Ready(0),
        };
        assert!(card_pool.give_back(Kind::Card, 0, 0, STEP, t0, false).is_empty());
        assert!(card_pool.has_idle_spare());
        let mut evicted = Vec::new();
        card_pool.collect_expired_spares(Kind::Card, t0 + Duration::from_secs(4), false, &mut evicted);
        assert!(evicted.is_empty());
        card_pool.collect_expired_spares(Kind::Card, t0 + SPARE_IDLE_CARD, false, &mut evicted);
        assert_eq!(evicted.len(), 1);
        assert!(!card_pool.has_idle_spare());
        assert!(card_pool.heaps[0].is_none());

        // 2. Tight VRAM: Card heap becoming empty is released immediately (not parked).
        let mut tight_card = Pool {
            heaps: vec![Some(make_heap(2, Kind::Card))],
            creation: HeapCreation::Ready(0),
        };
        let released = tight_card.give_back(Kind::Card, 0, 0, STEP, t0, true);
        assert_eq!(released.len(), 1);
        assert!(tight_card.heaps[0].is_none());
        assert!(!tight_card.has_idle_spare());

        // 3. Tight VRAM on already-parked Card spare: released immediately by sweep.
        let mut parked_card = Pool {
            heaps: vec![Some(make_heap(3, Kind::Card))],
            creation: HeapCreation::Ready(0),
        };
        assert!(parked_card.give_back(Kind::Card, 0, 0, STEP, t0, false).is_empty());
        let mut evicted = Vec::new();
        parked_card.collect_expired_spares(Kind::Card, t0, true, &mut evicted);
        assert_eq!(evicted.len(), 1);

        // 4. Reusing a parked spare clears its idle timestamp so it is not evicted.
        let mut shared_pool = Pool {
            heaps: vec![Some(make_heap(4, Kind::Shared))],
            creation: HeapCreation::Ready(0),
        };
        assert!(shared_pool.give_back(Kind::Shared, 0, 0, STEP, t0, false).is_empty());
        assert!(shared_pool.has_idle_spare());
        assert!(shared_pool.try_take_existing(STEP).is_some());
        assert!(!shared_pool.has_idle_spare());
        let mut evicted = Vec::new();
        shared_pool.collect_expired_spares(Kind::Shared, t0 + Duration::from_secs(60), true, &mut evicted);
        assert!(evicted.is_empty());

        // 5. Tight VRAM on PC staging heap: short grace avoids per-frame thrash, then evicts.
        assert!(shared_pool.give_back(Kind::Shared, 0, 0, STEP, t0, true).is_empty());
        let mut evicted = Vec::new();
        shared_pool.collect_expired_spares(Kind::Shared, t0 + Duration::from_millis(500), true, &mut evicted);
        assert!(evicted.is_empty());
        shared_pool.collect_expired_spares(Kind::Shared, t0 + SPARE_IDLE_TIGHT_PC, true, &mut evicted);
        assert_eq!(evicted.len(), 1);

        // 5b. ReadBack spare uses tighter SPARE_IDLE_READBACK timeout even when not tight.
        let mut rb_pool = Pool {
            heaps: vec![Some(make_heap(7, Kind::ReadBack))],
            creation: HeapCreation::Ready(0),
        };
        assert!(rb_pool.give_back(Kind::ReadBack, 0, 0, STEP, t0, false).is_empty());
        let mut evicted = Vec::new();
        rb_pool.collect_expired_spares(Kind::ReadBack, t0 + Duration::from_secs(1), false, &mut evicted);
        assert!(evicted.is_empty());
        rb_pool.collect_expired_spares(Kind::ReadBack, t0 + SPARE_IDLE_READBACK, false, &mut evicted);
        assert_eq!(evicted.len(), 1);

        // 5c. Combined PC spares across Upload/ReadBack/Shared are capped at SPARE_BUDGET_PC (64 MiB),
        // evicting the oldest parked spare first.
        let mut all_pools = [
            Pool { heaps: Vec::new(), creation: HeapCreation::Ready(0) },
            Pool { heaps: vec![Some(make_heap(10, Kind::Upload))], creation: HeapCreation::Ready(0) },
            Pool { heaps: vec![Some(make_heap(11, Kind::ReadBack))], creation: HeapCreation::Ready(0) },
            Pool { heaps: vec![Some(make_heap(12, Kind::Shared))], creation: HeapCreation::Ready(0) },
        ];
        assert!(all_pools[Kind::ReadBack as usize].give_back(Kind::ReadBack, 0, 0, STEP, t0, false).is_empty());
        assert!(all_pools[Kind::Upload as usize].give_back(Kind::Upload, 0, 0, STEP, t0 + Duration::from_millis(10), false).is_empty());
        assert!(all_pools[Kind::Shared as usize].give_back(Kind::Shared, 0, 0, STEP, t0 + Duration::from_millis(20), false).is_empty());
        let mut budget_evicted = Vec::new();
        enforce_pc_spare_budget(&mut all_pools, &mut budget_evicted);
        assert_eq!(budget_evicted.len(), 1);
        assert_eq!(budget_evicted[0].0 as usize, Kind::ReadBack as usize);
        assert!(all_pools[Kind::ReadBack as usize].heaps[0].is_none());
        assert!(all_pools[Kind::Upload as usize].heaps[0].is_some());
        assert!(all_pools[Kind::Shared as usize].heaps[0].is_some());

        // 6. Second empty heap in same pool is always released immediately.
        let mut two_heaps = Pool {
            heaps: vec![Some(make_heap(5, Kind::Upload)), Some(make_heap(6, Kind::Upload))],
            creation: HeapCreation::Ready(0),
        };
        assert!(two_heaps.give_back(Kind::Upload, 0, 0, STEP, t0, false).is_empty());
        let released = two_heaps.give_back(Kind::Upload, 1, 0, STEP, t0, false);
        assert_eq!(released.len(), 1);
        assert!(two_heaps.heaps[0].is_some());
        assert!(two_heaps.heaps[1].is_none());
    }

    /// What `Host::shared_zeroed` zeroes is the buffer's width: a byte at
    /// least, and never past the buffer's piece.
    #[test]
    fn a_zeroed_buffer_is_zeroed_over_its_width_and_inside_its_piece() {
        assert_eq!(width(0), 1);
        assert_eq!(width(256), 256);
        assert_eq!(width(STEP), STEP);
        assert_eq!(width(4 << 20), 4 << 20);
        for size in [0, 1, 255, STEP - 1, STEP, STEP + 1, 4 << 20, MOST - 1, MOST] {
            let len = piece_len(size).expect("placed");
            assert!(width(size) <= len, "{size}: width {} past its piece of {len}", width(size));
            assert!(len - width(size) < STEP, "{size}: piece {len} a step longer than needed");
        }
    }

    #[test]
    fn a_piece_is_whole_steps_up_to_the_largest() {
        assert_eq!(piece_len(0), Some(STEP));
        assert_eq!(piece_len(STEP + 1), Some(2 * STEP));
        assert_eq!(piece_len(MOST - 1), Some(MOST));
        assert_eq!(piece_len(MOST), Some(MOST));
        // Larger buffers are committed, not placed.
        assert_eq!(piece_len(MOST + 1), None);
    }

    /// A heap as large as its largest piece: that piece fills it and
    /// leaves no free piece behind.
    #[test]
    fn a_heap_filled_by_one_piece_is_empty_once_it_is_back() {
        let mut free = Free::first_taken(MOST, MOST);
        assert!(free.pieces.is_empty());
        assert!(!free.empty(MOST));
        assert_eq!(free.fit(STEP), None);
        free.give_back(0, MOST);
        assert!(free.empty(MOST));
        assert_eq!(free.pieces.iter().collect::<Vec<_>>(), [(&0, &MOST)]);
    }

    #[test]
    fn a_heap_is_empty_only_after_its_last_piece_is_back() {
        let mut free = Free::first_taken(HEAP_CARD, STEP);
        let mut taken = vec![(0, STEP)];
        for len in [3 * STEP, 8 * STEP, 100 * STEP] {
            let (at, n) = free.fit(len).expect("room");
            free.take(at, n, len);
            taken.push((at, len));
        }
        // The rest of the heap, so that no byte is free.
        let (at, n) = free.fit(STEP).expect("room");
        free.take(at, n, n);
        taken.push((at, n));
        assert_eq!(free.bytes, 0);
        // Back out of order, the last one between two free pieces.
        for &i in &[0, 2, 4, 1] {
            let (at, len) = taken[i];
            free.give_back(at, len);
            assert!(!free.empty(HEAP_CARD));
        }
        let (at, len) = taken[3];
        free.give_back(at, len);
        assert!(free.empty(HEAP_CARD));
        assert_eq!(free.pieces.iter().collect::<Vec<_>>(), [(&0, &HEAP_CARD)]);
        assert_eq!(free.by_size.keys().copied().collect::<Vec<_>>(), [(HEAP_CARD, 0)]);
    }

    fn assert_free_invariants(free: &Free) {
        assert_eq!(free.pieces.len(), free.by_size.len());
        let mut prev_end: Option<u64> = None;
        let mut sum = 0u64;
        for (&at, &len) in &free.pieces {
            assert!(len > 0);
            assert!(free.by_size.contains_key(&(len, at)));
            if let Some(pe) = prev_end {
                assert!(pe < at, "adjacent or overlapping free pieces: prev_end={pe} at={at}");
            }
            prev_end = Some(at + len);
            sum += len;
        }
        assert_eq!(sum, free.bytes);
    }

    #[test]
    fn free_by_size_stays_consistent_through_best_fit_and_coalescing() {
        let mut free = Free::first_taken(16 * STEP, STEP);
        assert_free_invariants(&free);
        let mut live = vec![(0, STEP)];
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for _ in 0..500 {
            if live.is_empty() || (next() % 3 != 0) {
                let len = (1 + (next() % 4)) * STEP;
                if let Some((at, n)) = free.fit(len) {
                    // Best-fit must pick the smallest piece >= len (lowest offset on tie).
                    let expected = free
                        .pieces
                        .iter()
                        .filter(|&(_, &l)| l >= len)
                        .min_by_key(|&(&a, &l)| (l, a))
                        .map(|(&a, &l)| (a, l));
                    assert_eq!(Some((at, n)), expected);
                    free.take(at, n, len);
                    live.push((at, len));
                    assert_free_invariants(&free);
                }
            } else {
                let idx = (next() as usize) % live.len();
                let (at, len) = live.swap_remove(idx);
                free.give_back(at, len);
                assert_free_invariants(&free);
            }
        }
        for (at, len) in live {
            free.give_back(at, len);
            assert_free_invariants(&free);
        }
        assert!(free.empty(16 * STEP));
        assert_eq!(free.pieces.len(), 1);
        assert_eq!(free.by_size.len(), 1);
    }
}
