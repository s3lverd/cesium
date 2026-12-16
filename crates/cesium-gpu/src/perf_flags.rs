//! Environment-variable feature flags for GPU CPU-overhead optimizations.
//! Every optimization defaults to ON; set `<FLAG>=0` or `<FLAG>=off` to
//! disable it for A/B testing without rebuilding.

use std::sync::OnceLock;

#[inline]
pub(crate) fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = flag_on(std::env::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

/// Whether an opt-in flag's value turns its path on: `1` or `on` (trimmed,
/// case-insensitive); unset or anything else leaves it off.
pub(crate) fn flag_opt_in(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("on"))
}

#[inline]
pub(crate) fn env_bool_opt_in(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = flag_opt_in(std::env::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

/// Whether a flag's value leaves its optimization on: unset, or anything but
/// `0` / `off`. The value is trimmed first: `set CESIUM_OPT_COPY_BATCH=0 ` in a
/// `.cmd` keeps the space, and the switch must still turn the path off.
pub(crate) fn flag_on(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
}

#[inline]
pub(crate) fn fast_heap_tables() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "CESIUM_FAST_HEAP_TABLES", "fast heap table cache")
}

#[inline]
pub(crate) fn opt_copy_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "CESIUM_OPT_COPY_BATCH", "copy-upload batching & coalescing")
}

#[inline]
pub(crate) fn opt_view_mirror() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "CESIUM_OPT_VIEW_MIRROR", "descriptor view mirror fast path")
}

#[inline]
pub(crate) fn opt_list_reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "CESIUM_OPT_LIST_REUSE", "command-list reset/recycle fast path")
}

#[inline]
pub(crate) fn opt_release_held() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "CESIUM_OPT_RELEASE_HELD",
        "non-blocking release_held + bounded COM reaper",
    )
}

/// Whether to install the title's native fence wait detour on supported builds.
pub fn opt_fence_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "CESIUM_OPT_FENCE_WAIT", "title fence wait")
}

#[inline]
pub(crate) fn opt_skip_untouched_lists() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "CESIUM_OPT_SKIP_UNTOUCHED_LISTS",
        "skip submitting untouched title command lists",
    )
}

/// Dedicated FIFO async submitter thread (`cesium-submit`): decouples title
/// `ExecuteCommandLists`, `Signal`, `Wait`, and `PresentX` from synchronous
/// host submission/present work when `crate::host::late()` is active.
#[cfg(not(test))]
#[inline]
pub(crate) fn async_submit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "CESIUM_ASYNC_SUBMIT",
        "dedicated FIFO async submitter thread (cesium-submit)",
    )
}

/// Cached-RAM AVX2 4 KiB dirty-block diff for repeat `open_uses` buffer object
/// uploads (`CESIUM_OPEN_USES_DIFF`, defaults to OFF — opt-in via `1` or `on`;
/// Wave 14C telemetry showed streaming rings overwrite >90% of blocks/frame so
/// mirror diffing doubled RAM traffic (`obj 0.7 -> 1.88 ms`) for only `-8.4%`
/// PCIe bytes).
#[inline]
pub(crate) fn open_uses_diff() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_opt_in(
        &ON,
        "CESIUM_OPEN_USES_DIFF",
        "cached-RAM AVX2 4 KiB dirty-block diff for repeat open_uses",
    )
}

/// Offload eligible `object_send` texture uploads onto `copy_queue`
/// (`CESIUM_OBJECT_COPY_QUEUE`, defaults to ON; set `0` or `off` to disable).
#[inline]
pub(crate) fn object_copy_queue() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "CESIUM_OBJECT_COPY_QUEUE",
        "copy_queue offload for eligible object_send texture uploads",
    )
}

/// 128-bit content-hash deduplication for strictly read-only CPU-fed textures
/// in `texevents::feed_made` (`CESIUM_TEX_DEDUP`, defaults to ON; set `0` or `off`
/// to disable).
#[inline]
pub(crate) fn tex_dedup() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "CESIUM_TEX_DEDUP",
        "128-bit content-hash dedup for read-only CPU-fed textures",
    )
}

/// Per-thread sharded small-write buffering for `heapfeed::written` (eliminates
/// 13-thread `FEED` mutex contention and snapshots title bytes outside `FEED.lock()`).
#[inline]
pub(crate) fn heapfeed_shard() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "CESIUM_HEAPFEED_SHARD",
        "per-thread sharded heapfeed small-write buffering",
    )
}

/// Dedicated secondary-CCD worker (`cesium-copyfeed`) executing `heap_early()`
/// and `owned_early()` D3D12 copy-queue recording/submission off title worker
/// threads.
#[cfg(not(test))]
#[inline]
pub(crate) fn async_copyfeed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "CESIUM_ASYNC_COPYFEED",
        "dedicated secondary-CCD early copy-feed worker (cesium-copyfeed)",
    )
}

/// `CESIUM_OPT_RECORD_PRIORITY` (defaults to 1/on on Windows): 1 (unset, empty,
/// `1`, or `on`) raises the title's recording threads (`SubRender`), the
/// submitting thread (`Submit`), and `cesium-relay` to `THREAD_PRIORITY_HIGHEST`
/// (`crate::list::elevate_thread_priority`) so the title's 14 `HIGHEST`-priority
/// RAGE job threads cannot preempt command recording, submission, or fence
/// completion; 2 (`ab`) switches that at every frame-rate line, for a
/// measurement in one run; 0 (`0` or `off`) leaves every thread at its
/// original priority.
///
/// Windows only, as the docs say: off Windows the setting is not read here
/// at all and every reader reports 0, so raising the threads and the `ab`
/// line are silent no-ops.
pub(crate) fn opt_record_priority() -> u8 {
    #[cfg(windows)]
    {
        *RECORD_PRIORITY.get_or_init(|| {
            let mode = record_priority_mode(std::env::var_os("CESIUM_OPT_RECORD_PRIORITY").as_deref());
            tracing::info!(
                mode,
                "perf: recording/submit/relay threads at HIGHEST priority (CESIUM_OPT_RECORD_PRIORITY)"
            );
            mode
        })
    }
    #[cfg(not(windows))]
    {
        0
    }
}

/// [`opt_record_priority`]'s mode, read once.
#[cfg(windows)]
static RECORD_PRIORITY: OnceLock<u8> = OnceLock::new();

/// [`opt_record_priority`]'s mode if it has been read (at the first reset of
/// a title list), else 0, without reading it: a report line asks this and
/// says nothing of the setting before the title has recorded anything.
/// Off Windows this is 0 without reading, like [`opt_record_priority`].
pub(crate) fn record_priority_if_read() -> u8 {
    #[cfg(windows)]
    {
        RECORD_PRIORITY.get().copied().unwrap_or(0)
    }
    #[cfg(not(windows))]
    {
        0
    }
}

/// The mode a value of `CESIUM_OPT_RECORD_PRIORITY` asks for, through the
/// shared switch parser (`cesium_core::switch::word_in`): the listed words
/// (`0`, `off`, `1`, `on`, `ab`, case-insensitive, padding ignored) map to
/// 0/0/1/1/2; unset or empty is 1 (default ON), and any other spelling warns
/// and keeps the default 1. See [`opt_record_priority`]. Compiled where it is
/// used: Windows builds read it; tests anywhere exercise the parser (off
/// Windows no reader calls it, so a non-Windows build without tests would
/// leave it dead).
#[cfg(any(windows, test))]
fn record_priority_mode(value: Option<&std::ffi::OsStr>) -> u8 {
    match cesium_core::switch::word_in(
        "CESIUM_OPT_RECORD_PRIORITY",
        value,
        &["0", "off", "1", "on", "ab"],
    ) {
        Some("0" | "off") => 0,
        Some("ab") => 2,
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::flag_on;
    use std::ffi::OsStr;

    #[test]
    fn unset_or_other_values_leave_the_optimization_on() {
        assert!(flag_on(None));
        assert!(flag_on(Some(OsStr::new("1"))));
        assert!(flag_on(Some(OsStr::new("on"))));
        assert!(flag_on(Some(OsStr::new(""))));
    }

    #[test]
    fn zero_or_off_turn_it_off_even_with_spaces() {
        for v in ["0", "off", "OFF", "Off", "0 ", " 0", "off ", "\t0\r\n"] {
            assert!(
                !flag_on(Some(OsStr::new(v))),
                "{v:?} should turn the flag off"
            );
        }
    }

    #[test]
    fn record_priority_defaults_on() {
        use super::record_priority_mode;
        for (v, mode) in [
            (None, 1),
            (Some(""), 1),
            (Some("yes"), 1),
            (Some("1"), 1),
            (Some(" on "), 1),
            (Some("ON"), 1),
            (Some("0"), 0),
            (Some(" 0 "), 0),
            (Some("off"), 0),
            (Some("OFF"), 0),
            (Some("ab"), 2),
            (Some("AB\r\n"), 2),
        ] {
            assert_eq!(record_priority_mode(v.map(std::ffi::OsStr::new)), mode, "{v:?}");
        }
    }
}
