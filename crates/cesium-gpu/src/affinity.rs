//! Temporary worker placement for native NVIDIA preload on two unequal L3s.
//! An empty plan leaves all slots to the scheduler.

use std::ptr::null_mut;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use windows_sys::Win32::Foundation::CloseHandle;
use windows_sys::Win32::System::Kernel::PROCESSOR_NUMBER;
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
use windows_sys::Win32::System::SystemInformation::GROUP_AFFINITY;
use windows_sys::Win32::System::Threading::{
    GetActiveProcessorGroupCount, GetCurrentProcess, GetCurrentProcessId, GetCurrentThread,
    GetProcessAffinityMask, GetProcessDefaultCpuSets, GetThreadSelectedCpuSets, OpenThread,
    SetThreadAffinityMask, SetThreadGroupAffinity, SetThreadIdealProcessorEx, SetThreadPriority,
    THREAD_PRIORITY_IDLE, THREAD_QUERY_INFORMATION, THREAD_QUERY_LIMITED_INFORMATION,
    THREAD_SET_INFORMATION,
};

struct PreloadCores {
    system: usize,
    large: usize,
    small: usize,
}

static PRELOAD: OnceLock<PreloadCores> = OnceLock::new();
/// Secondary L3 domain mask (e.g. CCD1 on a dual-CCD CPU) published by title
/// placement for steering background driver compiler threads off CCD0.
static BACKGROUND_MASK: AtomicUsize = AtomicUsize::new(0);

/// Records the secondary L3 domain mask (e.g. CCD1) for steering background
/// driver shader-compiler threads off the primary gameplay CCD.
pub fn set_background_cores(mask: usize) {
    BACKGROUND_MASK.store(mask, Ordering::Relaxed);
}

#[repr(C)]
struct ThreadEntry32 {
    dw_size: u32,
    cnt_usage: u32,
    th32_thread_id: u32,
    th32_owner_process_id: u32,
    tp_base_pri: i32,
    tp_delta_pri: i32,
    dw_flags: u32,
}

#[link(name = "kernel32", kind = "raw-dylib")]
unsafe extern "system" {
    fn CreateToolhelp32Snapshot(flags: u32, process_id: u32) -> *mut core::ffi::c_void;
    fn Thread32First(snapshot: *mut core::ffi::c_void, entry: *mut ThreadEntry32) -> i32;
    fn Thread32Next(snapshot: *mut core::ffi::c_void, entry: *mut ThreadEntry32) -> i32;
    fn LocalFree(mem: *mut core::ffi::c_void) -> *mut core::ffi::c_void;
}

/// Picks the highest `count` set bits of `mask`.
fn top_bits(mut mask: usize, count: u32) -> usize {
    let mut out = 0usize;
    for _ in 0..count {
        if mask == 0 {
            break;
        }
        let bit = 1usize << (usize::BITS - 1 - mask.leading_zeros());
        out |= bit;
        mask ^= bit;
    }
    out
}

/// Computes a 1-CPU affinity mask for NVIDIA's background driver
/// shader-compiler threads (`D3D Background Thread*`) running at
/// `THREAD_PRIORITY_IDLE`.
///
/// Giving 4 driver background threads a multi-CPU `BELOW_NORMAL` mask allowed
/// all 4 threads to peg at 95-99% CPU each (~381% total CPU / 9.5% of process
/// RIP samples in `nvgpucomp64.dll`), costing ~3-4 FPS while still failing to
/// prevent slow `CreatePipelineState` blob loads (handled separately via slow
/// blob refresh & priority-ordered warmup in `pipeline/`).
///
/// - On dual-CCD / multi-L3 CPUs (`bg_mask & process_mask != 0`), picks the
///   single highest logical CPU of the secondary L3 domain (off CCD0).
/// - On single-CCD / hybrid CPUs with >= 6 logical CPUs, picks the highest
///   logical CPU (E-core on Intel hybrid, top SMT sibling on single-CCD).
/// - On < 6 logical CPUs or multi-group (`process_mask == 0`), returns `0`
///   (priority-only, no affinity pin).
fn bg_driver_mask(bg_mask: usize, process_mask: usize) -> usize {
    if process_mask == 0 {
        return 0;
    }
    let effective_bg = bg_mask & process_mask;
    if effective_bg != 0 {
        return top_bits(effective_bg, 1);
    }
    if process_mask.count_ones() >= 6 {
        return top_bits(process_mask, 1);
    }
    0
}

/// Ideal logical processor index for a non-zero single-group driver background
/// mask (`None` when priority-only fallback applies).
fn bg_ideal_cpu(target_mask: usize) -> Option<u8> {
    (target_mask != 0).then(|| target_mask.trailing_zeros() as u8)
}

/// Confines a `D3D Background Thread*` handle to `target_mask` via
/// `SetThreadGroupAffinity` (falling back to `SetThreadAffinityMask`) and sets
/// a matching soft `SetThreadIdealProcessorEx` hint in processor group 0 so
/// NVIDIA's background `nvgpucomp64.dll` compiler stays off CCD0's L3 cache.
unsafe fn apply_bg_placement(h: *mut core::ffi::c_void, target_mask: usize) -> (bool, bool) {
    let Some(cpu) = bg_ideal_cpu(target_mask) else {
        return (false, false);
    };
    let group_affinity = GROUP_AFFINITY {
        Mask: target_mask,
        Group: 0,
        Reserved: [0; 3],
    };
    // SAFETY: `h` is a live thread handle opened with `THREAD_SET_INFORMATION`
    // (and `THREAD_QUERY_INFORMATION` when granted); both structs are valid.
    let affinity_ok = unsafe {
        SetThreadGroupAffinity(h, &group_affinity, null_mut()) != 0
            || SetThreadAffinityMask(h, target_mask) != 0
    };
    let ideal = PROCESSOR_NUMBER {
        Group: 0,
        Number: cpu,
        Reserved: 0,
    };
    // SAFETY: `h` is a live thread handle with `THREAD_SET_INFORMATION`.
    let ideal_ok = unsafe { SetThreadIdealProcessorEx(h, &ideal, null_mut()) != 0 };
    (affinity_ok, ideal_ok)
}

fn throttle_d3d_bg_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("CESIUM_THROTTLE_D3D_BG")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

/// Lowers NVIDIA's D3D12 internal async shader-compiler threads
/// (`D3D Background Thread*`) to `THREAD_PRIORITY_IDLE` and confines them to
/// one single highest logical CPU ([`bg_driver_mask`]) so they cannot saturate
/// 4 full cores (~380% CPU) and starve gameplay simulation, recording, and submit.
pub(crate) fn deprioritize_driver_bg_threads() {
    if !throttle_d3d_bg_on() {
        return;
    }
    type GetThreadDescFn = unsafe extern "system" fn(*mut core::ffi::c_void, *mut *mut u16) -> i32;
    const TH32CS_SNAPTHREAD: u32 = 0x0000_0004;
    const INVALID_HANDLE: *mut core::ffi::c_void = -1isize as *mut core::ffi::c_void;
    const PREFIX: &[u16] = &[
        b'D' as u16, b'3' as u16, b'D' as u16, b' ' as u16, b'B' as u16, b'a' as u16, b'c' as u16,
        b'k' as u16, b'g' as u16, b'r' as u16, b'o' as u16, b'u' as u16, b'n' as u16, b'd' as u16,
        b' ' as u16, b'T' as u16, b'h' as u16, b'r' as u16, b'e' as u16, b'a' as u16, b'd' as u16,
    ];

    // SAFETY: kernel32 is permanently loaded in every Windows process.
    let get_desc: Option<GetThreadDescFn> = unsafe {
        let k32 = GetModuleHandleA(c"kernel32.dll".as_ptr().cast());
        if k32.is_null() {
            None
        } else {
            GetProcAddress(k32, c"GetThreadDescription".as_ptr().cast())
                .map(|f| std::mem::transmute::<_, GetThreadDescFn>(f))
        }
    };
    let Some(get_desc) = get_desc else { return };

    let bg_mask = BACKGROUND_MASK.load(Ordering::Relaxed);
    let mut process_mask = 0usize;
    let mut system_mask = 0usize;
    // SAFETY: current-process pseudo-handle needs no close; output masks are writable.
    let target_mask = unsafe {
        let ok = GetActiveProcessorGroupCount() == 1
            && GetProcessAffinityMask(GetCurrentProcess(), &mut process_mask, &mut system_mask) != 0;
        bg_driver_mask(bg_mask, if ok { process_mask } else { 0 })
    };
    let pid = unsafe { GetCurrentProcessId() };
    let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
    if snap.is_null() || snap == INVALID_HANDLE {
        return;
    }

    let mut entry = ThreadEntry32 {
        dw_size: std::mem::size_of::<ThreadEntry32>() as u32,
        cnt_usage: 0,
        th32_thread_id: 0,
        th32_owner_process_id: 0,
        tp_base_pri: 0,
        tp_delta_pri: 0,
        dw_flags: 0,
    };
    let mut adjusted = 0u32;
    let mut newly_seen = 0u32;
    let mut affinity_applied = 0u32;
    let mut ideal_applied = 0u32;
    static SEEN_TIDS: std::sync::Mutex<Vec<(u32, usize)>> = std::sync::Mutex::new(Vec::new());
    let mut ok = unsafe { Thread32First(snap, &mut entry) } != 0;
    while ok {
        if entry.th32_owner_process_id == pid {
            let tid = entry.th32_thread_id;
            let already = SEEN_TIDS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .any(|&(seen_tid, seen_mask)| seen_tid == tid && seen_mask == target_mask);
            if !already {
                let h = unsafe {
                    let full = OpenThread(
                        THREAD_SET_INFORMATION
                            | THREAD_QUERY_INFORMATION
                            | THREAD_QUERY_LIMITED_INFORMATION,
                        0,
                        tid,
                    );
                    if !full.is_null() {
                        full
                    } else {
                        OpenThread(
                            THREAD_SET_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION,
                            0,
                            tid,
                        )
                    }
                };
                if !h.is_null() {
                    let mut desc: *mut u16 = null_mut();
                    let hr = unsafe { get_desc(h, &mut desc) };
                    if hr >= 0 && !desc.is_null() {
                        let mut matched = true;
                        for (idx, &want) in PREFIX.iter().enumerate() {
                            // SAFETY: `GetThreadDescription` returns a NUL-terminated UTF-16 string.
                            let ch = unsafe { *desc.add(idx) };
                            if ch != want {
                                matched = false;
                                break;
                            }
                        }
                        unsafe { LocalFree(desc.cast()) };
                        if matched {
                            let (aff_ok, idl_ok) = unsafe {
                                SetThreadPriority(h, THREAD_PRIORITY_IDLE);
                                apply_bg_placement(h, target_mask)
                            };
                            if aff_ok {
                                affinity_applied += 1;
                            }
                            if idl_ok {
                                ideal_applied += 1;
                            }
                            adjusted += 1;
                            newly_seen += 1;
                            let mut seen = SEEN_TIDS.lock().unwrap_or_else(|e| e.into_inner());
                            if let Some(slot) = seen.iter_mut().find(|(t, _)| *t == tid) {
                                slot.1 = target_mask;
                            } else {
                                seen.push((tid, target_mask));
                            }
                        }
                    }
                    unsafe { CloseHandle(h) };
                }
            }
        }
        entry.dw_size = std::mem::size_of::<ThreadEntry32>() as u32;
        ok = unsafe { Thread32Next(snap, &mut entry) } != 0;
    }
    unsafe { CloseHandle(snap) };
    if newly_seen > 0 {
        tracing::info!(
            adjusted,
            affinity_applied,
            ideal_applied,
            target_mask = format_args!("{target_mask:#x}"),
            target_cpus = target_mask.count_ones(),
            ideal_cpu = ?bg_ideal_cpu(target_mask),
            "pipelines: lowered D3D background compiler threads to IDLE priority on isolated background CPU"
        );
    }
}

/// Records one logical processor per physical core on the larger-L3 X3D domain
/// first, then the smaller-L3 domain, from title placement.
/// Called once before any workers start. A changed process mask cancels placement.
pub fn set_preload_cores(system: usize, large: usize, small: usize) {
    let _ = PRELOAD.set(PreloadCores { system, large, small });
}

fn take_bits(mut mask: usize, count: usize, out: &mut Vec<usize>) {
    for _ in 0..count {
        if mask == 0 {
            break;
        }
        let cpu = mask & mask.wrapping_neg();
        mask ^= cpu;
        out.push(cpu);
    }
}

fn placement(large: usize, small: usize, workers: usize) -> Vec<usize> {
    if workers == 0 || large == 0 {
        return Vec::new();
    }
    let large_count = large.count_ones() as usize;
    let total = large_count + small.count_ones() as usize;
    if workers > total {
        return Vec::new();
    }
    let mut plan = Vec::with_capacity(workers);
    let from_large = workers.min(large_count);
    take_bits(large, from_large, &mut plan);
    take_bits(small, workers - from_large, &mut plan);
    plan
}

fn unrestricted_process(system_at_start: usize) -> bool {
    let (mut process, mut system, mut sets) = (0, 0, 0);
    // SAFETY: the current-process pseudo handle needs no close. Both masks
    // and the required ID count are writable, the zero-capacity query reads no IDs.
    unsafe {
        let handle = GetCurrentProcess();
        if GetActiveProcessorGroupCount() != 1
            || GetProcessAffinityMask(handle, &mut process, &mut system) == 0
            || process != system
            || system != system_at_start
            || GetProcessDefaultCpuSets(handle, null_mut(), 0, &mut sets) == 0
            || sets != 0
        {
            return false;
        }
    }
    true
}

/// Computes placement once for the startup pool, before spawning any workers.
pub(super) fn plan(workers: usize) -> Vec<usize> {
    let Some(cores) = PRELOAD.get() else { return Vec::new() };
    if crate::host::on_wine()
        || !crate::host::host().is_some_and(|h| h.is_discrete_nvidia())
        || !unrestricted_process(cores.system)
    {
        return Vec::new();
    }
    placement(cores.large, cores.small, workers)
}

/// Checks the newly spawned worker's own CPU sets before taking work.
pub(super) fn unrestricted_thread() -> bool {
    let mut sets = 0;
    // SAFETY: current-thread pseudo handle and a writable count for a zero-capacity query.
    unsafe {
        GetThreadSelectedCpuSets(GetCurrentThread(), null_mut(), 0, &mut sets) != 0 && sets == 0
    }
}

struct AffinityGuard<F: Fn(usize) -> usize> {
    set: F,
    previous: usize,
    process_mask: fn() -> usize,
}

impl<F: Fn(usize) -> usize> Drop for AffinityGuard<F> {
    fn drop(&mut self) {
        if (self.set)(self.previous) == 0 {
            // A narrower process mask may have invalidated the previous mask.
            // Keep any still-allowed part of the original thread restriction.
            let allowed = (self.process_mask)();
            if allowed != 0 {
                let overlap = self.previous & allowed;
                (self.set)(if overlap == 0 { allowed } else { overlap });
            }
        }
    }
}

fn process_mask() -> usize {
    let (mut allowed, mut system) = (0, 0);
    // SAFETY: current process pseudo handle and two writable masks.
    if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut allowed, &mut system) } == 0 {
        return 0;
    }
    allowed
}

fn enter(
    cpu: usize,
    warming: bool,
    asked: u64,
    process_mask: fn() -> usize,
    set: impl Fn(usize) -> usize,
) -> Option<impl Drop> {
    if !warming || asked != u64::MAX {
        return None;
    }
    let previous = set(cpu);
    if previous == 0 {
        return None;
    }
    Some(AffinityGuard { set, previous, process_mask })
}

/// Pins just the current background compile. Capturing the raw pseudo handle
/// keeps the guard on this thread, including when the compile unwinds.
pub(super) fn pin(cpu: usize, warming: bool, asked: u64) -> Option<impl Drop> {
    // SAFETY: this pseudo handle is valid on the calling thread and needs no close.
    let thread = unsafe { GetCurrentThread() };
    enter(cpu, warming, asked, process_mask, move |mask| {
        // SAFETY: thread is the calling worker and no pointers are passed for the mask.
        unsafe { SetThreadAffinityMask(thread, mask) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn bg_driver_mask_scales_safely_across_cpu_topologies() {
        // 4C/4T (< 6 logical CPUs): priority-only, no affinity mask.
        assert_eq!(bg_driver_mask(0, 0x0f), 0);
        // Multi-group (> 64 CPUs) or unknown process mask: priority-only.
        assert_eq!(bg_driver_mask(0xfff000, 0), 0);
        assert_eq!(bg_driver_mask(0, 0), 0);

        // 6C/6T, 4C/8T, 6C/12T, 8C/16T single-CCD: single highest logical CPU.
        assert_eq!(bg_driver_mask(0, 0x3f), 0x20);
        assert_eq!(bg_driver_mask(0, 0xff), 0x80);
        assert_eq!(bg_driver_mask(0, 0xfff), 0x800);
        assert_eq!(bg_driver_mask(0, 0xffff), 0x8000);

        // 12C/24T dual-CCD (e.g. Ryzen 9 5900X: CCD0 = 0x000fff, CCD1 = 0xfff000):
        // single highest logical CPU of CCD1, completely off CCD0.
        let mask_5900x = bg_driver_mask(0xfff000, 0xffffff);
        assert_eq!(mask_5900x, 0x800000);
        assert_eq!(mask_5900x.count_ones(), 1);
        assert_eq!(mask_5900x & 0x000fff, 0);

        // 16C/32T dual-CCD (e.g. 5950X/7950X/9950X): single highest logical CPU of CCD1.
        let mask_16c = bg_driver_mask(0xffff_0000, 0xffff_ffff);
        assert_eq!(mask_16c, 0x8000_0000);
        assert_eq!(mask_16c.count_ones(), 1);
        assert_eq!(mask_16c & 0x0000_ffff, 0);

        // Constrained process mask intersecting secondary CCD picks highest allowed bit in it.
        let constrained = bg_driver_mask(0xfff000, 0x3fff);
        assert_eq!(constrained, 0x2000);
        assert_eq!(constrained & !0x3fff, 0);

        // Ideal CPU helper matches the selected background bit and returns None for priority-only.
        assert_eq!(bg_ideal_cpu(0), None);
        assert_eq!(bg_ideal_cpu(mask_5900x), Some(23));
        assert_eq!(bg_ideal_cpu(mask_16c), Some(31));
        assert_eq!(bg_ideal_cpu(constrained), Some(13));
    }

    #[test]
    fn prefers_large_l3_physical_cores_first_and_spills_to_small_physical_cores() {
        let large = 0x5555;
        let small = 0x5555_0000;
        let large_cpus = [1, 4, 16, 64, 256, 1024, 4096, 16384];
        let small_cpus = large_cpus.map(|cpu| cpu << 16);

        assert_eq!(placement(large, small, 8), large_cpus);
        assert_eq!(placement(large, small, 3), [1, 4, 16]);

        let mut all_16 = Vec::with_capacity(16);
        all_16.extend_from_slice(&large_cpus);
        all_16.extend_from_slice(&small_cpus);
        assert_eq!(placement(large, small, 16), all_16);
        assert_eq!(placement(large, small, 10), [1, 4, 16, 64, 256, 1024, 4096, 16384, 1 << 16, 1 << 18]);

        for workers in [0, 17, 24, 32] {
            assert!(placement(large, small, workers).is_empty(), "{workers}");
        }
        assert!(placement(0, small, 1).is_empty());
    }

    #[test]
    fn restore_retries_with_the_current_process_mask_after_a_restriction() {
        let current = Cell::new(0xff);
        let set = |mask| {
            if mask == 0xff { 0 } else { current.replace(mask) }
        };
        drop(enter(4, true, u64::MAX, || 0x0f, set).unwrap());
        assert_eq!(current.get(), 0x0f);
    }

    #[test]
    fn restored_after_normal_exit_early_return_and_unwind() {
        let current = Cell::new(0x55);
        let work = |fail| -> Result<(), ()> {
            let _guard = enter(4, true, u64::MAX, || unreachable!(), |m| current.replace(m)).unwrap();
            assert_eq!(current.get(), 4);
            if fail {
                return Err(());
            }
            Ok(())
        };
        assert_eq!(work(false), Ok(()));
        assert_eq!(current.get(), 0x55);
        assert_eq!(work(true), Err(()));
        assert_eq!(current.get(), 0x55);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = enter(4, true, u64::MAX, || unreachable!(), |m| current.replace(m)).unwrap();
            panic!("compile unwound");
        }));
        assert!(result.is_err());
        assert_eq!(current.get(), 0x55);
    }

    #[test]
    fn no_calls_for_draws_or_after_warmup_and_no_restore_on_failure() {
        let calls = Cell::new(0);
        let fail = |mask| {
            assert_eq!(mask, 4);
            calls.set(calls.get() + 1);
            0
        };
        assert!(enter(4, true, 0, || unreachable!(), fail).is_none());
        assert!(enter(4, false, u64::MAX, || unreachable!(), fail).is_none());
        assert_eq!(calls.get(), 0);
        assert!(enter(4, true, u64::MAX, || unreachable!(), fail).is_none());
        assert_eq!(calls.get(), 1);
    }
}
