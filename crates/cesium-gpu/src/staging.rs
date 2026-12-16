//! Upload memory for bytes the CPU sends to buffers in the card's memory.
//! A user cuts a piece of `n` bytes, writes the bytes into it, and queues a
//! copy out of it; the submission that takes the copy marks the piece taken
//! by its number. Pieces are cut from arenas of [`ARENA`] bytes, and an arena
//! is cut from again once nothing waits in it and the highest submission
//! that took a piece of it has finished. A piece of more than
//! [`ARENA_PIECE_MOST`] bytes is an upload buffer of its own, which the
//! caller retires once its copy is on a queue.
//!
//! Each user keeps its own [`Staging`] behind its own lock (the buffer
//! objects' uploads, `crate::shadow`; the fed heap, `crate::heapfeed`): the
//! arenas are written only under it.
//!
//! The lock protects the arenas; the host's call that makes upload memory is
//! made with no lock held, since the submitting thread waits for the users'
//! locks. So [`Staging::cut`] never makes memory: where no arena has room
//! and none is free, or the piece is a buffer of its own, it says what is
//! wanted ([`Want`]). The user lets its lock go, has it made
//! ([`Want::make`]), takes the lock again and cuts the piece from what was
//! made ([`Staging::cut_with`]). An arena made by a thread that another
//! thread's arena overtook meanwhile is a spare. Idle spares go back
//! after the load ([`Staging::trim`]).
//!
//! What the users keep for it: a piece's bytes are read and its copy queued
//! in one section of the user's lock, the cut included, so that a later
//! copy holds later bytes whichever threads make them.

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::host;

/// Bytes of an upload arena (falls back to [`ARENA_FALLBACK`] under tight VRAM
/// or allocation failure so low-VRAM 6–8 GiB GPUs remain safe).
const ARENA: u64 = 32 << 20;
const ARENA_FALLBACK: u64 = 16 << 20;
/// An upload of more than this gets a buffer of its own.
pub(crate) const ARENA_PIECE_MOST: u64 = 8 << 20;
/// Piece alignment in upload arenas: 64 bytes so every staging upload begins on
/// a cache-line / WC write-combining boundary with zero AVX2 head peel.
const PIECE_ALIGN: u64 = 64;
const IDLE_MS: u64 = 30_000;
/// Shorter idle expiry used when local VRAM is under pressure so spare arenas
/// trim promptly on 6–8 GiB cards while normal GPUs avoid `win32u` churn.
const PRESSURE_IDLE_MS: u64 = 5_000;
const _: () = assert!(ARENA_PIECE_MOST <= ARENA_FALLBACK && ARENA_FALLBACK <= ARENA);

/// Upload memory cut for one upload: the CPU writes the piece, and the
/// copy of the submission that takes it reads it.
pub(crate) struct Piece {
    pub(crate) buffer: ID3D12Resource,
    /// Where the piece begins in `buffer`.
    pub(crate) offset: u64,
    /// Where the CPU writes it (`buffer`'s mapping at `offset`).
    pub(crate) data: *mut u8,
    /// The arena it was cut from; none for a buffer of its own.
    pub(crate) arena: Option<usize>,
}

/// One arena of upload memory.
struct Arena {
    buffer: ID3D12Resource,
    data: *mut u8,
    /// Total mapped capacity of this arena (`ARENA` = 32 MiB normally, or
    /// `ARENA_FALLBACK` = 16 MiB on tight-VRAM / fallback allocations).
    cap: u64,
    /// Bytes cut since it was last (re)started.
    used: u64,
    usage: Usage,
}

#[derive(Default)]
struct Usage {
    /// Pieces cut and not yet taken by a submission or copy-queue send.
    waiting: u32,
    /// The highest graphics submission (`FINISHED`) that took a piece of this
    /// arena: it is reusable only once `FINISHED >= sent_in`.
    sent_in: u64,
    /// The highest `copy_fence` value signalled after a `copy_queue`
    /// `ExecuteCommandLists` that read a piece of this arena: reusable only
    /// once `copy_fence.GetCompletedValue() >= copy_sent_in`.
    copy_sent_in: u64,
    idle_since: Option<u64>,
}

impl Usage {
    fn reusable(&self, finished: u64, copy_finished: u64) -> bool {
        self.waiting == 0 && self.sent_in <= finished && self.copy_sent_in <= copy_finished
    }

    fn expired_after(&mut self, finished: u64, copy_finished: u64, now: u64, idle_ms: u64) -> bool {
        self.reusable(finished, copy_finished)
            && now.saturating_sub(*self.idle_since.get_or_insert(now)) >= idle_ms
    }

    #[cfg(test)]
    fn expired(&mut self, finished: u64, copy_finished: u64, now: u64) -> bool {
        self.expired_after(finished, copy_finished, now, IDLE_MS)
    }
}

/// A user's arenas.
pub(crate) struct Staging {
    // Keep indices stable while queued pieces still refer to them.
    arenas: Vec<Option<Arena>>,
    /// The arena pieces are cut from now.
    current: Option<usize>,
    /// The name its arenas are given on the host.
    name: &'static str,
    /// Told of every upload buffer made: whether an arena, and its bytes.
    made: fn(bool, u64),
}

// SAFETY: the arenas' mappings are written only by the holder of the
// `Staging` (each user keeps it behind its own lock); D3D12 objects are
// free-threaded.
unsafe impl Send for Staging {}

impl Staging {
    /// No arenas yet. `name`: what its arenas are called on the host;
    /// `made`: told of each upload buffer made (whether an arena, bytes).
    pub(crate) const fn new(name: &'static str, made: fn(bool, u64)) -> Staging {
        Staging { arenas: Vec::new(), current: None, name, made }
    }

    /// Upload memory for `len` bytes: from an arena, or a buffer of its own
    /// over [`ARENA_PIECE_MOST`]. Makes nothing: where that takes upload
    /// memory not yet made, what is wanted, which the caller makes with its
    /// lock let go and cuts from with [`Staging::cut_with`].
    pub(crate) fn cut(&mut self, len: u64) -> Result<Piece, Want> {
        let (name, made) = (self.name, self.made);
        let want = |own| Want { len, own, name, made };
        if len > ARENA_PIECE_MOST {
            return Err(want(true));
        }
        let piece = len.max(1).next_multiple_of(PIECE_ALIGN);
        if !self.has_room(piece) {
            let finished = crate::host::finished();
            let copy_finished = crate::host::copy_finished();
            let free = self
                .arenas
                .iter()
                .position(|a| a.as_ref().is_some_and(|a| a.usage.reusable(finished, copy_finished)));
            let Some(i) = free else {
                return Err(want(false));
            };
            self.arenas[i].as_mut().unwrap().used = 0;
            self.current = Some(i);
        }
        Ok(self.cut_current(piece))
    }

    /// Upload memory for `len` bytes from `made` (a [`Want`]'s, made with
    /// no lock held): a buffer of its own is the piece; an arena is added
    /// to the arenas, becomes the current one if that has no room for the
    /// piece, and the piece is cut from the current one. `Err(made)`, with
    /// nothing changed, where `made` cannot hold the piece (an arena for a
    /// piece over [`ARENA_PIECE_MOST`], a buffer of its own shorter than
    /// `len`): never for the `len` of the [`Want`] it was made for. The
    /// caller drops it with its lock let go.
    pub(crate) fn cut_with(&mut self, len: u64, made: Made) -> Result<Piece, Made> {
        if made.own {
            if made.len < len {
                return Err(made);
            }
            return Ok(Piece { buffer: made.buffer, offset: 0, data: made.data, arena: None });
        }
        if len > ARENA_PIECE_MOST {
            return Err(made);
        }
        let piece = len.max(1).next_multiple_of(PIECE_ALIGN);
        if made.len < piece {
            return Err(made);
        }
        let arena = Some(Arena {
            buffer: made.buffer,
            data: made.data,
            cap: made.len,
            used: 0,
            usage: Usage::default(),
        });
        let i = self.arenas.iter().position(Option::is_none).unwrap_or(self.arenas.len());
        if i == self.arenas.len() {
            self.arenas.push(arena);
        } else {
            self.arenas[i] = arena;
        }
        if !self.has_room(piece) {
            self.current = Some(i);
        }
        Ok(self.cut_current(piece))
    }

    /// [`Staging::cut_with`] of `made` where there is some and it holds the
    /// piece, else [`Staging::cut`]. What of `made` is not used stays in it,
    /// for the caller to drop with its lock let go.
    pub(crate) fn cut_from(&mut self, len: u64, made: &mut Option<Made>) -> Result<Piece, Want> {
        match made.take().map(|m| self.cut_with(len, m)) {
            Some(Ok(piece)) => Ok(piece),
            Some(Err(m)) => {
                *made = Some(m);
                self.cut(len)
            }
            None => self.cut(len),
        }
    }

    fn has_room(&self, piece: u64) -> bool {
        self.current.is_some_and(|i| {
            let a = self.arenas[i].as_ref().unwrap();
            a.used + piece <= a.cap
        })
    }

    /// A piece of `piece` bytes (on [`PIECE_ALIGN`]) from the current arena, which has
    /// room for it.
    fn cut_current(&mut self, piece: u64) -> Piece {
        let i = self.current.expect("an arena with room is current");
        let a = self.arenas[i].as_mut().unwrap();
        let at = a.used;
        a.used += piece;
        a.usage.waiting += 1;
        a.usage.idle_since = None;
        // SAFETY: inside the arena's mapping (`ARENA` bytes).
        Piece { buffer: a.buffer.clone(), offset: at, data: unsafe { a.data.add(at as usize) }, arena: Some(i) }
    }

    /// A piece cut from arena `arena` (a [`Piece`]'s) is taken by graphics
    /// submission `number`: the arena is reusable once `FINISHED >= number`
    /// (and all copy-queue pieces from the same arena have completed).
    /// Nothing for a buffer of its own.
    pub(crate) fn taken(&mut self, arena: Option<usize>, number: u64) {
        if let Some(i) = arena {
            let usage = &mut self.arenas[i].as_mut().unwrap().usage;
            usage.waiting = usage.waiting.saturating_sub(1);
            usage.sent_in = usage.sent_in.max(number);
        }
    }

    /// A piece cut from arena `arena` was submitted exclusively on `copy_queue`
    /// and followed by a `copy_fence` signal of `copy_fence`: the arena is
    /// reusable once `copy_fence.GetCompletedValue() >= copy_fence` (and any
    /// graphics pieces from the same arena have completed).
    ///
    /// SAFETY CONTRACT: callers MUST only invoke `taken_copy` AFTER
    /// `copy_queue.ExecuteCommandLists` and `copy_queue.Signal(&copy_fence, copy_fence)`
    /// have already been queued so `copy_finished` can never observe `copy_fence`
    /// before the GPU finishes reading the staging memory.
    pub(crate) fn taken_copy(&mut self, arena: Option<usize>, copy_fence: u64) {
        if let Some(i) = arena {
            let usage = &mut self.arenas[i].as_mut().unwrap().usage;
            usage.waiting = usage.waiting.saturating_sub(1);
            usage.copy_sent_in = usage.copy_sent_in.max(copy_fence);
        }
    }

    /// Takes spare arenas no upload has used for a while. Keep the current
    /// arena ready for the next cut. Tightens expiry under VRAM pressure so
    /// low-VRAM cards reclaim spare arenas promptly while normal GPUs keep
    /// arenas warm for [`IDLE_MS`]. The caller drops the returned buffers
    /// outside its lock.
    pub(crate) fn trim(&mut self, finished: u64, copy_finished: u64, now: u64) -> Vec<ID3D12Resource> {
        let idle_ms = trim_idle_ms(vram_under_pressure());
        let mut released = Vec::new();
        for (i, slot) in self.arenas.iter_mut().enumerate() {
            if Some(i) != self.current
                && slot
                    .as_mut()
                    .is_some_and(|a| a.usage.expired_after(finished, copy_finished, now, idle_ms))
            {
                released.push(slot.take().unwrap().buffer);
            }
        }
        released
    }
}

/// Upload memory a [`Staging::cut`] wants made: an arena, or a buffer of
/// its own of `len` bytes.
pub(crate) struct Want {
    len: u64,
    own: bool,
    name: &'static str,
    made: fn(bool, u64),
}

/// Whether staging uploads may use card-mapped `GPU_UPLOAD` (ReBAR) memory when
/// within the placeable VRAM budget (`CESIUM_STAGING_GPU_UPLOAD=0` to disable,
/// default ON on both native Windows and Wine/Proton).
fn gpu_upload_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| cesium_core::switch::asked("CESIUM_STAGING_GPU_UPLOAD") != Some(false))
}

/// Allocates CPU-written, GPU-read staging memory, returning the buffer and
/// whether it was placed in card-mapped `GPU_UPLOAD` (ReBAR) memory.
///
/// While `gpu_upload_enabled` is true (`CESIUM_STAGING_GPU_UPLOAD != 0`, default
/// ON) and local card memory stays within the placeable budget
/// (`within_budget() == true`, i.e. `cardmem::may_place`, `<= 80%` of the
/// active local VRAM budget), prefers a card-mapped buffer
/// (`D3D12_HEAP_TYPE_GPU_UPLOAD` / ReBAR, matching `host::scratch_buffer` and
/// `descriptor::host`) on both native Windows and Wine/Proton, falling back to
/// a standard SysRAM `UPLOAD` buffer whenever `try_card` returns `None` or the
/// budget guard trips. All staging callers (`crate::heapfeed`, `crate::shadow`)
/// perform sequential writes only and never read back from staging mappings.
///
/// In vkd3d-proton (`libs/vkd3d/memory.c`), once any buffer is allocated on
/// `GPU_UPLOAD_HEAP`, automatic `UPLOAD -> ReBAR` promotion is disabled
/// (`has_used_gpu_upload_heap = 1`) and subsequent `UPLOAD` allocations lose
/// `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT`; requesting `card_mapped_buffer`
/// directly keeps write-only staging arenas in ReBAR VRAM on both platforms,
/// while the `cardmem::may_place` guard keeps VRAM-constrained adapters on
/// host `UPLOAD` memory once local usage nears budget.
fn allocate_staging<T>(
    gpu_upload_enabled: bool,
    within_budget: impl FnOnce() -> bool,
    try_card: impl FnOnce() -> Option<T>,
    try_upload: impl FnOnce() -> Option<T>,
) -> Option<(T, bool)> {
    if gpu_upload_enabled && within_budget() {
        if let Some(card) = try_card() {
            return Some((card, true));
        }
        return try_upload().map(|upload| (upload, false));
    }
    try_upload().map(|upload| (upload, false))
}

/// Allocates a CPU-written, GPU-read upload buffer intended for `GRAPHICS`
/// queue consumption: prefers card-mapped `GPU_UPLOAD` (ReBAR) memory via
/// [`allocate_staging`] when enabled and within local VRAM budget, falling back
/// to SysRAM `UPLOAD` memory otherwise.
pub(crate) fn allocate_upload_for_graphics(bytes: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let host = host()?;
    let ((buffer, data), _) = allocate_staging(
        gpu_upload_enabled(),
        || crate::cardmem::may_place(bytes),
        || host.card_mapped_buffer(crate::hostmem::Pool::Upload, bytes),
        || host.upload_buffer(crate::hostmem::Pool::Upload, bytes),
    )?;
    Some((buffer, data))
}

/// Read-only VRAM pressure check (never mutates `cardmem::PLACED_SINCE`).
#[inline]
fn vram_under_pressure() -> bool {
    crate::cardmem::figures().is_some_and(|f| f.used.saturating_add(f.reserve()) >= f.target())
}

#[inline]
fn trim_idle_ms(pressure: bool) -> u64 {
    if pressure { PRESSURE_IDLE_MS } else { IDLE_MS }
}

/// Preferred staging arena size: 32 MiB when VRAM has headroom, 16 MiB under pressure.
#[inline]
fn preferred_arena_bytes(pressure: bool) -> u64 {
    if pressure { ARENA_FALLBACK } else { ARENA }
}

/// Attempts an arena allocation at `preferred` bytes (32 MiB normally, 16 MiB
/// under VRAM pressure) and falls back cleanly to `ARENA_FALLBACK` (16 MiB) if
/// a 32 MiB allocation fails.
fn allocate_arena_with_fallback<T>(
    pressure: bool,
    mut try_alloc: impl FnMut(u64) -> Option<(T, bool)>,
) -> Option<(T, bool, u64)> {
    let first = preferred_arena_bytes(pressure);
    if let Some((buf, used_card)) = try_alloc(first) {
        return Some((buf, used_card, first));
    }
    if first > ARENA_FALLBACK
        && let Some((buf, used_card)) = try_alloc(ARENA_FALLBACK)
    {
        return Some((buf, used_card, ARENA_FALLBACK));
    }
    None
}

impl Want {
    /// Makes it on the host, with no lock of the user's held (the host's
    /// call may wait). `None` if the host made no upload buffer.
    pub(crate) fn make(self) -> Option<Made> {
        let host = host()?;
        let gpu_up = gpu_upload_enabled();
        let alloc_one = |bytes: u64| {
            allocate_staging(
                gpu_up,
                || crate::cardmem::may_place(bytes),
                || host.card_mapped_buffer(crate::hostmem::Pool::Upload, bytes),
                || host.upload_buffer(crate::hostmem::Pool::Upload, bytes),
            )
        };
        let ((buffer, data), used_card, bytes) = if self.own {
            let (pair, used_card) = alloc_one(self.len)?;
            (pair, used_card, self.len)
        } else {
            allocate_arena_with_fallback(vram_under_pressure(), alloc_one)?
        };
        if used_card && !crate::host::on_wine() {
            static NATIVE_SAID: std::sync::Once = std::sync::Once::new();
            NATIVE_SAID.call_once(|| {
                tracing::info!(
                    "staging: using card-mapped GPU_UPLOAD memory on native Windows (CESIUM_STAGING_GPU_UPLOAD=0 to disable)"
                );
            });
        }
        if !self.own {
            let name = self.name;
            crate::host::name(&buffer, || name.into());
        }
        (self.made)(!self.own, bytes);
        Some(Made { buffer, data, own: self.own, len: bytes })
    }
}

/// Upload memory made for a [`Want`], for [`Staging::cut_with`].
pub(crate) struct Made {
    buffer: ID3D12Resource,
    data: *mut u8,
    own: bool,
    len: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn piece_alignment_is_cache_line_64_bytes() {
        assert_eq!(PIECE_ALIGN, 64);
        for len in [0u64, 1, 15, 16, 31, 32, 63, 64, 65, 127, 4097] {
            let aligned = len.max(1).next_multiple_of(PIECE_ALIGN);
            assert!(aligned >= len.max(1));
            assert_eq!(aligned % 64, 0);
            assert_eq!(aligned % 32, 0);
        }
    }

    #[test]
    fn a_spare_waits_for_every_piece_and_its_last_submission() {
        let mut usage = Usage { waiting: 1, sent_in: 12, copy_sent_in: 0, idle_since: None };
        assert!(!usage.expired(12, 0, 0));
        assert!(!usage.expired(12, 0, IDLE_MS));
        usage.waiting = 0;
        usage.sent_in = 14;
        assert!(!usage.expired(13, 0, 2 * IDLE_MS));
        let idle_since = 3 * IDLE_MS;
        assert!(!usage.expired(14, 0, idle_since));
        assert!(!usage.expired(14, 0, idle_since + IDLE_MS - 1));
        assert!(usage.expired(14, 0, idle_since + IDLE_MS));
    }

    #[test]
    fn copy_fence_retirement_reuses_copy_arenas_without_graphics_finished_and_guards_mixed_arenas() {
        // Pure copy-queue arena: retires as soon as `copy_fence` reaches `copy_sent_in`,
        // even while graphics `FINISHED` stays at 0 (so Present / `execute_own` never needs `behind_copies`).
        let mut copy_only = Usage { waiting: 1, sent_in: 0, copy_sent_in: 0, idle_since: None };
        assert!(!copy_only.reusable(100, 100), "pinned while waiting > 0");
        copy_only.waiting = 0;
        copy_only.copy_sent_in = 42;
        assert!(!copy_only.reusable(999, 41), "must wait for copy_fence 42");
        assert!(copy_only.reusable(0, 42), "copy_fence 42 alone retires a pure copy-queue arena");
        assert!(!copy_only.expired(0, 41, IDLE_MS));
        assert!(!copy_only.expired(0, 42, IDLE_MS));
        assert!(copy_only.expired(0, 42, 2 * IDLE_MS));

        // Mixed arena (one readback piece on graphics + one non-readback piece on copy_queue):
        // reusable ONLY once BOTH `FINISHED >= sent_in` AND `copy_finished >= copy_sent_in`.
        let mixed = Usage { waiting: 0, sent_in: 10, copy_sent_in: 55, idle_since: None };
        assert!(!mixed.reusable(9, 55), "graphics piece still in flight");
        assert!(!mixed.reusable(10, 54), "copy_queue piece still in flight");
        assert!(mixed.reusable(10, 55), "reusable once both fences have completed");
    }

    #[test]
    fn allocate_staging_gates_card_mapped_on_switch_and_budget_and_falls_back_to_upload() {
        let mut fallback_called = false;
        let got = allocate_staging(
            true,
            || true,
            || Some("card_mapped"),
            || {
                fallback_called = true;
                Some("upload")
            },
        );
        assert_eq!(got, Some(("card_mapped", true)));
        assert!(!fallback_called, "fallback must not run when card-mapped allocation succeeds");

        let got = allocate_staging(true, || true, || None, || Some("upload"));
        assert_eq!(got, Some(("upload", false)));

        let got: Option<(&str, bool)> = allocate_staging(true, || true, || None, || None);
        assert_eq!(got, None);

        // Over local VRAM budget: must skip card-mapped and stay on host UPLOAD.
        let mut card_called = false;
        let got = allocate_staging(
            true,
            || false,
            || {
                card_called = true;
                Some("card_mapped")
            },
            || Some("upload"),
        );
        assert_eq!(got, Some(("upload", false)));
        assert!(!card_called, "over-budget path must not try card-mapped allocation");

        // Kill-switch disabled (`CESIUM_STAGING_GPU_UPLOAD=0`): must neither query budget nor try card-mapped.
        let mut budget_called = false;
        let mut card_called = false;
        let got = allocate_staging(
            false,
            || {
                budget_called = true;
                true
            },
            || {
                card_called = true;
                Some("card_mapped")
            },
            || Some("upload"),
        );
        assert_eq!(got, Some(("upload", false)));
        assert!(!budget_called, "disabled kill-switch path must not query the budget gate");
        assert!(!card_called, "disabled kill-switch path must not try card-mapped allocation");
    }

    #[test]
    #[ignore = "requires D3D12 upload buffers"]
    fn trimming_a_spare_preserves_the_indices_of_queued_uploads() {
        let mut staging = Staging::new("test upload", |_, _| {});
        let make = || Want { len: ARENA_PIECE_MOST, own: false, name: "test upload", made: |_, _| {} }.make().unwrap();
        let first = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        for _ in 1..ARENA / ARENA_PIECE_MOST {
            let piece = staging.cut(ARENA_PIECE_MOST).ok().unwrap();
            staging.taken(piece.arena, 7);
        }
        let active = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        assert_eq!(first.arena, Some(0));
        assert_eq!(active.arena, Some(1));

        assert!(staging.trim(7, 0, IDLE_MS).is_empty());
        staging.taken(first.arena, 8);
        assert!(staging.trim(7, 0, IDLE_MS * 2).is_empty());
        assert!(staging.trim(8, 0, IDLE_MS * 3).is_empty());
        let released = staging.trim(8, 0, IDLE_MS * 4);
        assert_eq!(released.as_slice(), &[first.buffer]);
        assert!(staging.arenas[0].is_none());
        staging.taken(active.arena, 9);
        let _ = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        assert_eq!(staging.arenas.len(), 2);
        assert_eq!(staging.arenas[1].as_ref().unwrap().usage.sent_in, 9);
    }

    #[test]
    fn arena_32mib_fallback_to_16mib_and_pressure_trim_threshold() {
        assert_eq!(ARENA, 32 << 20);
        assert_eq!(ARENA_FALLBACK, 16 << 20);
        assert_eq!(ARENA_PIECE_MOST, 8 << 20);
        assert_eq!(IDLE_MS, 30_000);
        assert_eq!(PRESSURE_IDLE_MS, 5_000);

        // Normal headroom -> allocates 32 MiB.
        let mut tried = Vec::new();
        let res = allocate_arena_with_fallback(false, |bytes| {
            tried.push(bytes);
            Some(("ok32", true))
        });
        assert_eq!(res, Some(("ok32", true, ARENA)));
        assert_eq!(tried, vec![ARENA]);

        // 32 MiB allocation failure -> falls back cleanly to 16 MiB.
        tried.clear();
        let res = allocate_arena_with_fallback(false, |bytes| {
            tried.push(bytes);
            (bytes <= ARENA_FALLBACK).then_some(("ok16", false))
        });
        assert_eq!(res, Some(("ok16", false, ARENA_FALLBACK)));
        assert_eq!(tried, vec![ARENA, ARENA_FALLBACK]);

        // Under VRAM pressure -> requests 16 MiB directly and trims after PRESSURE_IDLE_MS.
        tried.clear();
        let res = allocate_arena_with_fallback(true, |bytes| {
            tried.push(bytes);
            Some(("tight16", false))
        });
        assert_eq!(res, Some(("tight16", false, ARENA_FALLBACK)));
        assert_eq!(tried, vec![ARENA_FALLBACK]);

        let mut usage = Usage { waiting: 0, sent_in: 1, copy_sent_in: 0, idle_since: None };
        assert!(!usage.expired_after(1, 0, 10_000, trim_idle_ms(false)));
        assert!(!usage.expired_after(1, 0, 10_000 + PRESSURE_IDLE_MS, trim_idle_ms(false)));
        assert!(usage.expired_after(1, 0, 10_000 + PRESSURE_IDLE_MS, trim_idle_ms(true)));
        assert!(usage.expired_after(1, 0, 10_000 + IDLE_MS, trim_idle_ms(false)));
    }
}
