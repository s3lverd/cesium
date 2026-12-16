//! The title's `Sleep`, passed to the host with the call's place in the
//! title noted for the frame's waits (`cesium_gpu::framewaits`): its
//! polls sleep where its render thread ends a frame and where one of its
//! pools has run out, and only the place tells those apart.
//!
//! Title-imported non-alertable single- and multi-object waits support an opt-in
//! short spin window (`CESIUM_WAIT_SPIN_US=1..200`, default `0`) timed by one-time
//! QPC-calibrated `rdtsc` on x86-64 Windows with batched `_mm_pause` and capped
//! progressive backoff (`1 -> 2 -> 4 µs`) relative to elapsed time.
#![allow(non_snake_case)]

use std::hint::spin_loop;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{HANDLE, WAIT_TIMEOUT};
#[cfg(all(windows, target_arch = "x86_64"))]
use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows_sys::Win32::System::Threading::{
    WaitForMultipleObjects as host_wait_for_multiple_objects,
    WaitForMultipleObjectsEx as host_wait_for_multiple_objects_ex,
    WaitForSingleObject as host_wait_for_single_object,
    WaitForSingleObjectEx as host_wait_for_single_object_ex,
};

use cesium_core::config::parse_saturating_u128;

use crate::{HleModule, hle_export, runtime};

/// `Sleep(ms)`: the return address is the place, and it is on the stack
/// only here, before any frame of ours.
#[unsafe(naked)]
extern "system" fn Sleep(_ms: u32) {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {from}", from = sym sleep_from)
}

/// `Sleep(ms)` called from `caller`.
extern "system" fn sleep_from(ms: u32, caller: usize) {
    // An offset past the image's end is a caller above the title, and
    // reads as one.
    let place = runtime::main_image()
        .and_then(|base| caller.checked_sub(base))
        .unwrap_or(0);
    // SAFETY: plain wait.
    cesium_gpu::framewaits::title_sleep(place, ms, || unsafe {
        windows_sys::Win32::System::Threading::Sleep(ms)
    });
}

/// Maximum spin window accepted from the environment. Longer windows
/// have already shown diminishing returns and can steal time from workers.
const MAX_WAIT_SPIN_US: u32 = 200;

/// Initial poll step inside the spin window so sub-microsecond worker handoffs
/// wake immediately.
const INITIAL_SPIN_STEP_US: u32 = 1;

/// Upper bound on progressive backoff step (`1 -> 2 -> 4 µs`): cuts kernel
/// `NtWaitForSingleObject(..., 0)` syscalls ~4–5× vs fixed `1 µs` polling while
/// keeping average wake lag `<= 2 µs` (no blind multi-tens-of-microseconds stall).
const MAX_SPIN_STEP_US: u32 = 4;

/// Number of `_mm_pause` (`spin_loop`) hints issued per clock read inside the
/// spin loop. Avoids hammering `rdtsc` every ~15–30 ns and yields execution
/// bandwidth to SMT siblings while keeping wakeup granularity well under `0.25 µs`.
const SPIN_PAUSE_BATCH: u32 = 4;

#[cfg(all(windows, target_arch = "x86_64"))]
#[inline(always)]
fn rdtsc() -> u64 {
    // SAFETY: RDTSC is always available on x86_64.
    #[allow(unused_unsafe)]
    unsafe {
        core::arch::x86_64::_rdtsc()
    }
}

/// Raw monotonic TSC read on x86-64 Windows (0 elsewhere, where
/// [`rdtsc_ticks_per_us`] also returns 0 so callers use `Instant::now()`).
#[inline(always)]
pub fn rdtsc_now() -> u64 {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        rdtsc()
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        0
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn has_invariant_tsc() -> bool {
    // SAFETY: CPUID is always available on x86_64.
    #[allow(unused_unsafe)]
    let max_ext = unsafe { core::arch::x86_64::__cpuid(0x8000_0000).eax };
    if max_ext < 0x8000_0007 {
        return false;
    }
    // SAFETY: extended leaf 0x8000_0007 is supported (checked above).
    #[allow(unused_unsafe)]
    let edx = unsafe { core::arch::x86_64::__cpuid(0x8000_0007).edx };
    (edx & (1 << 8)) != 0
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn sample_qpc_tsc() -> Option<(i64, u64)> {
    // Bracket QPC with RDTSC and pick the narrowest window to reject any
    // preemption occurring between the two counter reads.
    let mut best: Option<(u64, i64, u64)> = None;
    for _ in 0..4 {
        let mut qpc = 0i64;
        let t0 = rdtsc();
        // SAFETY: `qpc` is a valid aligned out-pointer.
        if unsafe { QueryPerformanceCounter(&mut qpc) } == 0 {
            return None;
        }
        let t1 = rdtsc();
        let width = t1.wrapping_sub(t0);
        let mid = t0.wrapping_add(width >> 1);
        if best.is_none_or(|(best_width, _, _)| width < best_width) {
            best = Some((width, qpc, mid));
        }
    }
    best.map(|(_, qpc, mid)| (qpc, mid))
}

/// Calibrates RDTSC ticks per microsecond once against QPC.
///
/// Returns `0` on non-x86_64 targets, non-invariant TSCs, or calibration
/// failure so callers fall back cleanly to `Instant::now()`.
fn calibrate_rdtsc_ticks_per_us() -> u64 {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        if !has_invariant_tsc() {
            return 0;
        }
        let mut qpc_freq = 0i64;
        // SAFETY: `qpc_freq` is a valid aligned out-pointer.
        if unsafe { QueryPerformanceFrequency(&mut qpc_freq) } == 0 || qpc_freq <= 0 {
            return 0;
        }
        let target_qpc = ((qpc_freq as u128) / 1_000).max(1) as i64; // ~1 ms
        let Some((q0, t0)) = sample_qpc_tsc() else {
            return 0;
        };
        let mut q1 = q0;
        let mut t1 = t0;
        // Bounded loop so a broken/frozen QPC can never hang startup.
        for _ in 0..4_000_000u32 {
            for _ in 0..64 {
                spin_loop();
            }
            let Some((q, t)) = sample_qpc_tsc() else {
                return 0;
            };
            q1 = q;
            t1 = t;
            if q1.saturating_sub(q0) >= target_qpc {
                break;
            }
        }
        let Some(dq) = q1.checked_sub(q0).and_then(|d| u128::try_from(d).ok()) else {
            return 0;
        };
        if dq < target_qpc as u128 {
            return 0;
        }
        let dt = u128::from(t1.wrapping_sub(t0));
        let Some(num) = dt.checked_mul(qpc_freq as u128) else {
            return 0;
        };
        let Some(den) = dq.checked_mul(1_000_000u128) else {
            return 0;
        };
        if den == 0 {
            return 0;
        }
        let ticks_per_us = num.saturating_add(den / 2) / den;
        // Accept 1 MHz..=100 GHz (covers real x86-64 CPUs plus Rosetta/VMs).
        if (1..=100_000).contains(&ticks_per_us) {
            ticks_per_us as u64
        } else {
            0
        }
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        0
    }
}

const UNINIT_TICKS_PER_US: u64 = u64::MAX;
static TICKS_PER_US_FAST: AtomicU64 = AtomicU64::new(UNINIT_TICKS_PER_US);

#[cold]
fn rdtsc_ticks_per_us_slow() -> u64 {
    static TICKS_PER_US: OnceLock<u64> = OnceLock::new();
    let ticks = *TICKS_PER_US.get_or_init(calibrate_rdtsc_ticks_per_us);
    TICKS_PER_US_FAST.store(ticks, Ordering::Relaxed);
    ticks
}

/// One-time QPC-calibrated RDTSC ticks per microsecond (`0` on non-x86-64 hosts
/// or non-invariant TSCs). Hot calls execute a single `Relaxed` load.
#[inline]
pub fn rdtsc_ticks_per_us() -> u64 {
    let cached = TICKS_PER_US_FAST.load(Ordering::Relaxed);
    if cached != UNINIT_TICKS_PER_US {
        return cached;
    }
    rdtsc_ticks_per_us_slow()
}

/// Next progressive poll step inside `[INITIAL_SPIN_STEP_US, MAX_SPIN_STEP_US]`.
#[inline(always)]
fn next_spin_step_us(step_us: u32) -> u32 {
    step_us.saturating_mul(2).min(MAX_SPIN_STEP_US)
}

/// Default spin window is `0` (direct OS wait): after Wave 8+9 recording/GPU
/// optimizations and waitable swap-chains, `spin=0` matches `spin=50` on FG OFF
/// (`31.43` vs `31.45` FPS) and beats `spin=50` on FG ON (`30.70/61.43` vs
/// `29.83/59.87`) with lower CPU/kernel overhead across all core counts.
/// Users can still opt in via `CESIUM_WAIT_SPIN_US=1..200`.
fn default_wait_spin_us(_logical_cpus: usize) -> u32 {
    0
}

/// Parse `CESIUM_WAIT_SPIN_US` with a fallback default when unset (`None`).
/// Explicit malformed values disable wait polling (`0`).
/// Parsed saturating (see [`cesium_core::config::parse_saturating_u128`]) so a
/// value past `u32::MAX` -- or past `u128::MAX` -- clamps to the cap like
/// any other too-large value, instead of failing to parse and reading as
/// off. The cap is applied before narrowing to `u32`.
fn parse_wait_spin_us_with_default(raw: Option<&str>, default_us: u32) -> u32 {
    match raw {
        None => default_us.min(MAX_WAIT_SPIN_US),
        Some(text) => {
            let parsed = parse_saturating_u128(text).unwrap_or(0);
            parsed.min(u128::from(MAX_WAIT_SPIN_US)) as u32
        }
    }
}

/// Parse an explicit `CESIUM_WAIT_SPIN_US` value (0 when unset or malformed).
#[cfg(test)]
fn parse_wait_spin_us(raw: Option<&str>) -> u32 {
    parse_wait_spin_us_with_default(raw, 0)
}

const UNINIT_SPIN_US: u32 = u32::MAX;
static SPIN_US_FAST: AtomicU32 = AtomicU32::new(UNINIT_SPIN_US);

#[cold]
fn wait_spin_us_slow() -> u32 {
    static SPIN_US: OnceLock<u32> = OnceLock::new();
    let spin_us = *SPIN_US.get_or_init(|| {
        let raw = std::env::var("CESIUM_WAIT_SPIN_US").ok();
        let cpus = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        let default_us = default_wait_spin_us(cpus);
        let requested = raw.as_deref().and_then(parse_saturating_u128);
        let spin_us = parse_wait_spin_us_with_default(raw.as_deref(), default_us);

        if let Some(requested) = requested {
            if requested > u128::from(MAX_WAIT_SPIN_US) {
                tracing::warn!(
                    requested_us = requested.min(u128::from(u64::MAX)) as u64,
                    max_us = MAX_WAIT_SPIN_US,
                    "CESIUM_WAIT_SPIN_US was clamped"
                );
            }
        } else if raw.is_some() {
            tracing::warn!("invalid CESIUM_WAIT_SPIN_US; wait polling remains disabled");
        }

        if spin_us != 0 {
            tracing::info!(
                spin_us,
                logical_cpus = cpus,
                from_env = raw.is_some(),
                "title wait polling enabled (non-alertable waits)"
            );
        }
        spin_us
    });
    SPIN_US_FAST.store(spin_us, Ordering::Relaxed);
    spin_us
}

/// The spin window is fixed at module initialization, before title imports are resolved.
/// Hot calls execute a single `Relaxed` load.
#[inline]
fn wait_spin_us() -> u32 {
    let cached = SPIN_US_FAST.load(Ordering::Relaxed);
    if cached != UNINIT_SPIN_US {
        return cached;
    }
    wait_spin_us_slow()
}

/// Capped progressive-backoff spin loop timed by a monotonic tick counter
/// (RDTSC on x86-64 Windows). Assumes the immediate `wait(0)` fast-path already
/// returned `WAIT_TIMEOUT` and `timeout_ms != 0 && spin_us != 0 && ticks_per_us != 0`.
///
/// Each target advances relative to measured `elapsed` ticks (`1 -> 2 -> 4 µs`,
/// capped at `deadline_ticks`), so a slow kernel `wait(0)` or brief preemption
/// never degrades into back-to-back zero-pause syscalls.
#[cfg(any(all(windows, target_arch = "x86_64"), test))]
#[inline(always)]
fn spin_backoff_ticks(
    timeout_ms: u32,
    spin_us: u32,
    ticks_per_us: u64,
    mut now_ticks: impl FnMut() -> u64,
    mut wait: impl FnMut(u32) -> u32,
) -> u32 {
    let start = now_ticks();
    let deadline_ticks = u64::from(spin_us).saturating_mul(ticks_per_us);
    let mut step_us = INITIAL_SPIN_STEP_US;
    let mut elapsed = 0u64;

    loop {
        let step_ticks = u64::from(step_us).saturating_mul(ticks_per_us);
        let target_ticks = elapsed.saturating_add(step_ticks).min(deadline_ticks);
        while now_ticks().wrapping_sub(start) < target_ticks {
            for _ in 0..SPIN_PAUSE_BATCH {
                spin_loop();
            }
        }

        let result = wait(0);
        if result != WAIT_TIMEOUT {
            return result;
        }

        if target_ticks >= deadline_ticks {
            break;
        }
        elapsed = now_ticks().wrapping_sub(start);
        if elapsed >= deadline_ticks {
            break;
        }
        step_us = next_spin_step_us(step_us);
    }

    wait(timeout_ms)
}

/// Fallback capped progressive-backoff spin loop timed by `Instant::now()`,
/// used only on non-x86_64 hosts or if RDTSC calibration returns `0`.
#[inline]
fn spin_backoff_instant(
    timeout_ms: u32,
    spin_us: u32,
    mut wait: impl FnMut(u32) -> u32,
) -> u32 {
    let start = Instant::now();
    let deadline = Duration::from_micros(u64::from(spin_us));
    let mut step_us = INITIAL_SPIN_STEP_US;
    let mut elapsed = Duration::ZERO;

    loop {
        let target = elapsed
            .saturating_add(Duration::from_micros(u64::from(step_us)))
            .min(deadline);
        while start.elapsed() < target {
            for _ in 0..SPIN_PAUSE_BATCH {
                spin_loop();
            }
        }

        let result = wait(0);
        if result != WAIT_TIMEOUT {
            return result;
        }

        if target >= deadline {
            break;
        }
        elapsed = start.elapsed();
        if elapsed >= deadline {
            break;
        }
        step_us = next_spin_step_us(step_us);
    }

    wait(timeout_ms)
}

/// Poll a waitable object briefly before making the requested blocking wait.
///
/// A zero-timeout wait is not a peek: if the object is signaled, the call
/// performs the normal acquisition/auto-reset and that result belongs to
/// the caller. Only WAIT_TIMEOUT is safe to retry. If the object is signaled
/// after the last poll, it remains signaled for the final blocking wait.
///
/// A finite timeout can be extended by the spin window plus one in-flight poll;
/// INFINITE remains infinite because internal WAIT_TIMEOUT results are never returned.
#[inline]
fn wait_with_spin(timeout_ms: u32, spin_us: u32, mut wait: impl FnMut(u32) -> u32) -> u32 {
    if timeout_ms == 0 || spin_us == 0 {
        return wait(timeout_ms);
    }

    // Immediate non-blocking check before reading any clock.
    let first = wait(0);
    if first != WAIT_TIMEOUT {
        return first;
    }

    let ticks_per_us = rdtsc_ticks_per_us();
    #[cfg(all(windows, target_arch = "x86_64"))]
    if ticks_per_us != 0 {
        return spin_backoff_ticks(timeout_ms, spin_us, ticks_per_us, rdtsc, wait);
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    let _ = ticks_per_us;

    spin_backoff_instant(timeout_ms, spin_us, wait)
}

/// Alertable waits are passed straight through so APC delivery remains exactly
/// the host API's responsibility.
#[inline]
fn wait_ex_with_spin(
    timeout_ms: u32,
    spin_us: u32,
    alertable: i32,
    mut wait: impl FnMut(u32, i32) -> u32,
) -> u32 {
    if alertable != 0 {
        return wait(timeout_ms, alertable);
    }

    wait_with_spin(timeout_ms, spin_us, |timeout| wait(timeout, alertable))
}

/// The title's WaitForSingleObject, with short poll-before-block.
extern "system" fn WaitForSingleObject(handle: HANDLE, timeout_ms: u32) -> u32 {
    wait_with_spin(timeout_ms, wait_spin_us(), |timeout| unsafe {
        host_wait_for_single_object(handle, timeout)
    })
}

/// The title's WaitForSingleObjectEx; alertable waits are never polled.
extern "system" fn WaitForSingleObjectEx(handle: HANDLE, timeout_ms: u32, alertable: i32) -> u32 {
    wait_ex_with_spin(
        timeout_ms,
        wait_spin_us(),
        alertable,
        |timeout, alertable| unsafe { host_wait_for_single_object_ex(handle, timeout, alertable) },
    )
}

/// The title's WaitForMultipleObjects, with short poll-before-block.
extern "system" fn WaitForMultipleObjects(
    count: u32,
    handles: *const HANDLE,
    wait_all: i32,
    timeout_ms: u32,
) -> u32 {
    wait_with_spin(timeout_ms, wait_spin_us(), |timeout| unsafe {
        host_wait_for_multiple_objects(count, handles, wait_all, timeout)
    })
}

/// The title's WaitForMultipleObjectsEx; alertable waits are never polled.
extern "system" fn WaitForMultipleObjectsEx(
    count: u32,
    handles: *const HANDLE,
    wait_all: i32,
    timeout_ms: u32,
    alertable: i32,
) -> u32 {
    wait_ex_with_spin(
        timeout_ms,
        wait_spin_us(),
        alertable,
        |timeout, alertable| unsafe {
            host_wait_for_multiple_objects_ex(count, handles, wait_all, timeout, alertable)
        },
    )
}

pub(crate) fn module() -> HleModule {
    let mut exports = Vec::new();
    // Only intercept `Sleep` when frame-wait telemetry (`CESIUM_CARD_TIMES`) is active;
    // otherwise let title `Sleep(0)` / `Sleep(1)` calls bind straight to the host.
    if cesium_core::switch::on("CESIUM_CARD_TIMES") {
        exports.push(hle_export!(Sleep));
    }
    // Do not install wait hooks at all when the spin budget is 0. When enabled,
    // calibrate RDTSC once up front before title threads start.
    if wait_spin_us() != 0 {
        let _ = rdtsc_ticks_per_us();
        exports.push(hle_export!(WaitForSingleObject));
        exports.push(hle_export!(WaitForSingleObjectEx));
        exports.push(hle_export!(WaitForMultipleObjects));
        exports.push(hle_export!(WaitForMultipleObjectsEx));
    }

    HleModule {
        name: "waits",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"],
        exports,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
    use windows_sys::Win32::System::Threading::{
        CreateEventW, CreateMutexW, ReleaseMutex, SetEvent,
    };

    #[test]
    fn spin_setting_is_off_by_default_and_bounded() {
        assert_eq!(parse_wait_spin_us(None), 0);
        assert_eq!(parse_wait_spin_us(Some("0")), 0);
        assert_eq!(parse_wait_spin_us(Some(" 50 ")), 50);
        assert_eq!(parse_wait_spin_us(Some("200")), 200);
        assert_eq!(parse_wait_spin_us(Some("201")), MAX_WAIT_SPIN_US);
        assert_eq!(parse_wait_spin_us(Some("4294967295")), MAX_WAIT_SPIN_US);
        // Past `u32::MAX`: clamps like the valid huge value above, not off.
        assert_eq!(parse_wait_spin_us(Some("4294967296")), MAX_WAIT_SPIN_US);
        // Past `u64::MAX`: still a positive overflow, so it saturates and
        // clamps to the cap instead of reading as off (`u64::MAX + 1`).
        assert_eq!(parse_wait_spin_us(Some("18446744073709551615")), MAX_WAIT_SPIN_US);
        assert_eq!(parse_wait_spin_us(Some("18446744073709551616")), MAX_WAIT_SPIN_US);
        assert_eq!(parse_wait_spin_us(Some("99999999999999999999999999")), MAX_WAIT_SPIN_US);
        assert_eq!(parse_wait_spin_us(Some("not-a-number")), 0);
        assert_eq!(parse_wait_spin_us(Some("-1")), 0);
        // Default is 0 across all core counts; explicit env override still works:
        assert_eq!(default_wait_spin_us(4), 0);
        assert_eq!(default_wait_spin_us(6), 0);
        assert_eq!(default_wait_spin_us(8), 0);
        assert_eq!(default_wait_spin_us(12), 0);
        assert_eq!(default_wait_spin_us(24), 0);
        assert_eq!(parse_wait_spin_us_with_default(None, 75), 75);
        assert_eq!(parse_wait_spin_us_with_default(Some("0"), 75), 0);
        assert_eq!(parse_wait_spin_us_with_default(Some("50"), 75), 50);
        assert_eq!(parse_wait_spin_us_with_default(Some("bad"), 75), 0);
    }

    #[test]
    fn signaled_poll_result_is_returned_without_a_second_wait() {
        let mut calls = Vec::new();
        let result = wait_with_spin(100, 50, |timeout| {
            calls.push(timeout);
            WAIT_OBJECT_0
        });

        assert_eq!(result, WAIT_OBJECT_0);
        assert_eq!(calls, [0]);
    }

    #[test]
    fn zero_timeout_is_not_extended_by_the_spin_window() {
        let mut calls = Vec::new();
        let result = wait_with_spin(0, 50, |timeout| {
            calls.push(timeout);
            WAIT_TIMEOUT
        });

        assert_eq!(result, WAIT_TIMEOUT);
        assert_eq!(calls, [0]);
    }

    #[test]
    fn disabled_spin_uses_the_original_timeout_once() {
        let mut calls = Vec::new();
        let result = wait_with_spin(17, 0, |timeout| {
            calls.push(timeout);
            WAIT_TIMEOUT
        });

        assert_eq!(result, WAIT_TIMEOUT);
        assert_eq!(calls, [17]);
    }

    #[test]
    fn final_wait_keeps_the_callers_original_timeout() {
        for original_timeout in [17, u32::MAX] {
            let mut calls = Vec::new();
            let result = wait_with_spin(original_timeout, 1, |timeout| {
                calls.push(timeout);
                if timeout == 0 {
                    WAIT_TIMEOUT
                } else {
                    WAIT_OBJECT_0
                }
            });

            assert_eq!(result, WAIT_OBJECT_0);
            assert_eq!(calls.first(), Some(&0));
            assert_eq!(calls.last(), Some(&original_timeout));
        }
    }

    #[test]
    fn non_timeout_statuses_are_returned_without_retrying() {
        for status in [0x80, u32::MAX] {
            let mut calls = 0;
            let result = wait_with_spin(17, 50, |_| {
                calls += 1;
                status
            });

            assert_eq!(result, status);
            assert_eq!(calls, 1);
        }
    }

    #[test]
    fn alertable_waits_bypass_polling() {
        let mut calls = Vec::new();
        let result = wait_ex_with_spin(17, 50, 1, |timeout, alertable| {
            calls.push((timeout, alertable));
            WAIT_TIMEOUT
        });

        assert_eq!(result, WAIT_TIMEOUT);
        assert_eq!(calls, [(17, 1)]);
    }

    #[test]
    fn auto_reset_event_poll_consumes_the_signal_exactly_once() {
        // SAFETY: create and close an event owned by this test.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        // SAFETY: event is valid and owned by this test.
        assert_ne!(unsafe { SetEvent(event) }, 0);

        let result = wait_ex_with_spin(u32::MAX, 50, 0, |timeout, alertable| unsafe {
            host_wait_for_single_object_ex(event, timeout, alertable)
        });
        assert_eq!(result, WAIT_OBJECT_0);

        // The successful poll was the caller's wait and consumed the auto-reset
        // signal; it must not be consumed a second time.
        // SAFETY: event remains valid until CloseHandle below.
        assert_eq!(
            unsafe { host_wait_for_single_object(event, 0) },
            WAIT_TIMEOUT
        );
        // SAFETY: close the handle created above.
        assert_ne!(unsafe { CloseHandle(event) }, 0);
    }

    #[test]
    fn abandoned_mutex_result_is_returned_and_ownership_is_granted_once() {
        // SAFETY: create and close a mutex owned by this test.
        let mutex = unsafe { CreateMutexW(std::ptr::null(), 0, std::ptr::null()) };
        assert!(!mutex.is_null());

        let mutex_handle = mutex as usize;
        let owner = std::thread::spawn(move || {
            // SAFETY: the parent keeps the mutex handle open until this thread joins.
            assert_eq!(
                unsafe { host_wait_for_single_object(mutex_handle as HANDLE, u32::MAX) },
                WAIT_OBJECT_0
            );
            // Exiting while owning the mutex deliberately makes it abandoned.
        });
        owner.join().expect("mutex owner thread");

        let mut calls = Vec::new();
        let result = wait_ex_with_spin(1_000, 50, 0, |timeout, alertable| {
            calls.push(timeout);
            // SAFETY: the mutex remains valid and is not owned by another thread.
            unsafe { host_wait_for_single_object_ex(mutex, timeout, alertable) }
        });

        assert_eq!(result, 0x80); // WAIT_ABANDONED_0
        assert_eq!(calls, [0]);
        // SAFETY: WAIT_ABANDONED granted ownership to this thread.
        assert_ne!(unsafe { ReleaseMutex(mutex) }, 0);
        // SAFETY: close the mutex created above.
        assert_ne!(unsafe { CloseHandle(mutex) }, 0);
    }

    #[test]
    fn signal_after_the_spin_window_is_seen_by_the_final_wait() {
        // SAFETY: create an event shared with the signaling test thread.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());

        let signal_handle = event as usize;
        let signaler = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            // SAFETY: the parent keeps the event alive until this thread joins.
            assert_ne!(unsafe { SetEvent(signal_handle as HANDLE) }, 0);
        });

        let result = wait_ex_with_spin(60_000, 50, 0, |timeout, alertable| unsafe {
            host_wait_for_single_object_ex(event, timeout, alertable)
        });
        assert_eq!(result, WAIT_OBJECT_0);
        signaler.join().expect("event signaler thread");

        // SAFETY: close the handle created above after the signaler has joined.
        assert_ne!(unsafe { CloseHandle(event) }, 0);
    }

    /// Runs the full `wait_with_spin` flow against a deterministic tick clock so
    /// probe counts, probe timestamps, and early-exit behavior are verified free
    /// of OS scheduler jitter.
    fn run_wait_with_mock_ticks(
        timeout_ms: u32,
        spin_us: u32,
        start_ticks: u64,
        ticks_per_us: u64,
        tick_step: u64,
        mut wait: impl FnMut(u32, u64) -> u32,
    ) -> u32 {
        if timeout_ms == 0 || spin_us == 0 {
            return wait(timeout_ms, 0);
        }
        let first = wait(0, 0);
        if first != WAIT_TIMEOUT {
            return first;
        }
        let clock = std::cell::Cell::new(start_ticks);
        let first_read = std::cell::Cell::new(true);
        spin_backoff_ticks(
            timeout_ms,
            spin_us,
            ticks_per_us,
            || {
                if first_read.replace(false) {
                    return start_ticks;
                }
                let next = clock.get().wrapping_add(tick_step);
                clock.set(next);
                next
            },
            |timeout| {
                let elapsed_us = clock.get().wrapping_sub(start_ticks) / ticks_per_us;
                wait(timeout, elapsed_us)
            },
        )
    }

    #[test]
    fn exponential_probe_schedule_bounds_kernel_syscalls() {
        const TICKS_PER_US: u64 = 1000;

        for (spin_us, expected_probes_us, max_total_zero_waits) in [
            (5u32, &[0u64, 1, 3, 5][..], 4usize),
            (3u32, &[0u64, 1, 3][..], 3usize),
            (1u32, &[0u64, 1][..], 2usize),
        ] {
            let mut zero_wait_times = Vec::new();
            let mut blocking_timeouts = Vec::new();
            let result = run_wait_with_mock_ticks(17, spin_us, 10_000, TICKS_PER_US, 100, |t, us| {
                if t == 0 {
                    zero_wait_times.push(us);
                    WAIT_TIMEOUT
                } else {
                    blocking_timeouts.push(t);
                    WAIT_OBJECT_0
                }
            });
            assert_eq!(result, WAIT_OBJECT_0);
            assert_eq!(zero_wait_times.as_slice(), expected_probes_us, "spin_us={spin_us}");
            assert!(
                zero_wait_times.len() <= max_total_zero_waits,
                "spin_us={spin_us}: {} probes exceeded cap {max_total_zero_waits}",
                zero_wait_times.len()
            );
            assert_eq!(blocking_timeouts, [17]);
        }

        // At 50 µs (the common CESIUM_WAIT_SPIN_US=50 setting), capped 1->2->4 µs
        // backoff bounds probes to <= 16 (vs 51 with fixed 1 µs polling).
        let mut fifty_probes = Vec::new();
        let result = run_wait_with_mock_ticks(17, 50, 10_000, TICKS_PER_US, 100, |t, us| {
            if t == 0 {
                fifty_probes.push(us);
                WAIT_TIMEOUT
            } else {
                WAIT_OBJECT_0
            }
        });
        assert_eq!(result, WAIT_OBJECT_0);
        assert!(
            fifty_probes.len() <= 16,
            "spin_us=50 made {} wait(0) probes (expected <= 16): {fifty_probes:?}",
            fifty_probes.len()
        );
        assert_eq!(fifty_probes[..4], [0, 1, 3, 7]);
        assert_eq!(fifty_probes.last().copied(), Some(50));

        // spin_us == 0 performs 0 extra wait(0) probes.
        let mut calls = Vec::new();
        let result = run_wait_with_mock_ticks(17, 0, 10_000, TICKS_PER_US, 100, |t, _| {
            calls.push(t);
            WAIT_OBJECT_0
        });
        assert_eq!(result, WAIT_OBJECT_0);
        assert_eq!(calls, [17]);
    }

    #[test]
    fn slow_wait_syscalls_do_not_trigger_back_to_back_catchup_polls() {
        const TICKS_PER_US: u64 = 1000;
        let clock = std::cell::Cell::new(0u64);
        let first_read = std::cell::Cell::new(true);
        let mut zero_probe_starts = Vec::new();
        let mut blocking_calls = 0usize;

        // Simulate a 1.5 µs kernel wait(0) syscall on a 50 µs spin window:
        // advancing targets relative to elapsed time guarantees a real pause gap
        // between consecutive probes and keeps total wait(0) probes <= 12.
        // Record probe 0 (immediate wait(0) -> WAIT_TIMEOUT taking 1.5 µs).
        zero_probe_starts.push(0u64);
        clock.set(1_500);

        let result = spin_backoff_ticks(
            17,
            50,
            TICKS_PER_US,
            || {
                if first_read.replace(false) {
                    return clock.get();
                }
                let next = clock.get() + 100;
                clock.set(next);
                next
            },
            |timeout| {
                if timeout == 0 {
                    zero_probe_starts.push(clock.get());
                    // Syscall itself consumes 1.5 µs.
                    clock.set(clock.get() + 1_500);
                    WAIT_TIMEOUT
                } else {
                    blocking_calls += 1;
                    WAIT_OBJECT_0
                }
            },
        );
        assert_eq!(result, WAIT_OBJECT_0);
        assert_eq!(blocking_calls, 1);
        assert!(
            zero_probe_starts.len() <= 12,
            "slow wait(0) should make <= 12 probes in 50 µs, got {}: {zero_probe_starts:?}",
            zero_probe_starts.len()
        );
        // Every consecutive in-window probe (except the final clamp to deadline)
        // must be separated by at least the syscall duration + pause step (> 1.5 µs).
        for w in zero_probe_starts[1..zero_probe_starts.len() - 1].windows(2) {
            assert!(
                w[1] - w[0] >= 2_500,
                "back-to-back catchup syscall detected: {} -> {} ticks",
                w[0],
                w[1]
            );
        }
    }

    #[test]
    fn probe_schedule_exits_early_on_probe_zero_and_probe_k() {
        const TICKS_PER_US: u64 = 1000;

        // Probe 0 immediate hit + each in-window probe k in 1..=5 for spin_us = 75.
        for succeed_on in 0..=5usize {
            let mut calls = Vec::new();
            let result =
                run_wait_with_mock_ticks(100, 75, 0, TICKS_PER_US, 250, |timeout, _| {
                    let idx = calls.len();
                    calls.push(timeout);
                    if idx == succeed_on {
                        WAIT_OBJECT_0
                    } else {
                        WAIT_TIMEOUT
                    }
                });
            assert_eq!(result, WAIT_OBJECT_0, "succeed_on={succeed_on}");
            assert_eq!(calls.len(), succeed_on + 1, "succeed_on={succeed_on}");
            assert!(calls.iter().all(|&t| t == 0), "must not reach blocking wait");
        }
    }

    #[test]
    fn live_wait_with_spin_and_instant_fallback_respect_probe_caps() {
        for (spin_us, max_zero_waits) in [(50u32, 16usize), (30, 11), (0, 0)] {
            let mut calls = Vec::new();
            let result = wait_with_spin(17, spin_us, |timeout| {
                calls.push(timeout);
                if timeout == 0 {
                    WAIT_TIMEOUT
                } else {
                    WAIT_OBJECT_0
                }
            });
            assert_eq!(result, WAIT_OBJECT_0);
            let zero_waits = calls.iter().filter(|&&t| t == 0).count();
            assert!(
                zero_waits <= max_zero_waits,
                "live wait_with_spin(spin_us={spin_us}) made {zero_waits} wait(0) calls (max {max_zero_waits})"
            );
            assert_eq!(calls.last(), Some(&17));
        }

        // Also exercise the Instant::now() fallback schedule directly.
        let mut instant_calls = Vec::new();
        let result = spin_backoff_instant(17, 40, |timeout| {
            instant_calls.push(timeout);
            if timeout == 0 {
                WAIT_TIMEOUT
            } else {
                WAIT_OBJECT_0
            }
        });
        assert_eq!(result, WAIT_OBJECT_0);
        let in_window_zero_waits = instant_calls.iter().filter(|&&t| t == 0).count();
        assert!(in_window_zero_waits <= 13, "instant fallback probes={in_window_zero_waits}");
        assert_eq!(instant_calls.last(), Some(&17));
    }

    #[test]
    fn rdtsc_wraparound_and_preemption_exit_cleanly() {
        const TICKS_PER_US: u64 = 1000;

        // Counter wraps across u64::MAX during the 5 µs window.
        let mut zero_waits = 0usize;
        let result = run_wait_with_mock_ticks(
            17,
            5,
            u64::MAX - 2_000,
            TICKS_PER_US,
            500,
            |timeout, _| {
                if timeout == 0 {
                    zero_waits += 1;
                    WAIT_TIMEOUT
                } else {
                    WAIT_OBJECT_0
                }
            },
        );
        assert_eq!(result, WAIT_OBJECT_0);
        assert_eq!(zero_waits, 4);

        // Simulated OS preemption jumping past the entire 75 µs deadline immediately
        // stops probing and falls into the blocking wait.
        let mut preempted_zero_waits = 0usize;
        let result = run_wait_with_mock_ticks(
            17,
            75,
            1_000,
            TICKS_PER_US,
            100_000, // +100 µs per read
            |timeout, _| {
                if timeout == 0 {
                    preempted_zero_waits += 1;
                    WAIT_TIMEOUT
                } else {
                    WAIT_OBJECT_0
                }
            },
        );
        assert_eq!(result, WAIT_OBJECT_0);
        // Immediate check + at most 1 post-preemption check before breaking.
        assert_eq!(preempted_zero_waits, 2);
    }

    #[test]
    fn wait_for_multiple_objects_consumes_signaled_auto_reset_once_and_supports_wait_all() {
        // SAFETY: create two auto-reset events owned by this test.
        let e0 = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        let e1 = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!e0.is_null() && !e1.is_null());
        let handles = [e0, e1];

        // wait_all == 0: signaling e1 returns WAIT_OBJECT_0 + 1 and consumes it once.
        assert_ne!(unsafe { SetEvent(e1) }, 0);
        let res = wait_with_spin(1_000, 50, |timeout| unsafe {
            host_wait_for_multiple_objects(2, handles.as_ptr(), 0, timeout)
        });
        assert_eq!(res, WAIT_OBJECT_0 + 1);
        assert_eq!(unsafe { host_wait_for_single_object(e1, 0) }, WAIT_TIMEOUT);

        // wait_all == 1: signaling only e0 must not consume e0 until e1 is also signaled.
        assert_ne!(unsafe { SetEvent(e0) }, 0);
        let e1_addr = e1 as usize;
        let signaler = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            assert_ne!(unsafe { SetEvent(e1_addr as HANDLE) }, 0);
        });
        let res_all = wait_ex_with_spin(60_000, 50, 0, |timeout, alertable| unsafe {
            host_wait_for_multiple_objects_ex(2, handles.as_ptr(), 1, timeout, alertable)
        });
        assert_eq!(res_all, WAIT_OBJECT_0);
        signaler.join().expect("e1 signaler");
        assert_eq!(unsafe { host_wait_for_single_object(e0, 0) }, WAIT_TIMEOUT);
        assert_eq!(unsafe { host_wait_for_single_object(e1, 0) }, WAIT_TIMEOUT);

        assert_ne!(unsafe { CloseHandle(e0) }, 0);
        assert_ne!(unsafe { CloseHandle(e1) }, 0);
    }
}
