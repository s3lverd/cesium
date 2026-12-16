//! Runtime shader cache inspection, preparation, cancellation, corruption
//! detection, and environment pre-flight checks for the Cesium launcher.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

#[cfg(any(not(windows), test))]
use cesium_launcher_api::GpuVendor;
use cesium_launcher_api::{
    GameStatus, Hardware, PreparePhase, Problem, ShaderCacheState, ShaderCacheStatusKind,
    ShaderPrepareFinished, ShaderPrepareProgress,
};
use serde::{Deserialize, Serialize};

use crate::game::resolve_game_exe;
use crate::hardware::{gpu_family, is_unsupported_family};
use crate::runner::resolve_cesium_exe;
use crate::tools::clear_cache_dirs;

/// Must stay in sync with `cesium_shader::LIFTER_VERSION`.
pub const EXPECTED_LIFTER_VERSION: u32 = 5;

/// Minimum free space required on the cache drive when building a cold or
/// invalidated runtime shader cache (512 MiB).
pub const MIN_CACHE_FREE_BYTES: u64 = 512 * 1024 * 1024;

/// Disk metadata written atomically by `cesium translate --prepare-cache`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DiskCacheMeta {
    pub schema_version: u32,
    pub lifter_version: u32,
    pub translator_digest: String,
    pub gpu_name: String,
    pub driver_version: String,
    pub game_build: String,
    pub shader_count: u64,
    pub lifted_count: u64,
    pub fallback_count: u64,
    #[serde(default)]
    pub fallbacks: Vec<String>,
    pub completed: bool,
    pub updated_at_secs: u64,
}

/// Shared handle for cancelling or throttling an in-flight shader preparation process.
#[derive(Default)]
pub struct PrepareControl {
    pub active: AtomicBool,
    pub cancelled: AtomicBool,
    pub child_pid: Mutex<Option<u32>>,
    pub child_stdin: Mutex<Option<std::process::ChildStdin>>,
}

impl PrepareControl {
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::SeqCst)
    }

    pub fn request_cancel(&self) -> bool {
        if !self.is_active() {
            return false;
        }
        self.cancelled.store(true, Ordering::SeqCst);
        *self.child_stdin.lock().unwrap() = None;
        if let Some(pid) = *self.child_pid.lock().unwrap() {
            terminate_pid(pid);
        }
        true
    }

    /// Updates worker count and OS process priority on a live shader build.
    pub fn set_cpu_limit(&self, mode: &str, cpu_threads: u32) -> bool {
        if !self.is_active() {
            return false;
        }
        let jobs = crate::settings::shader_prepare_jobs(mode, cpu_threads);
        let mut updated = false;
        if let Some(stdin) = self.child_stdin.lock().unwrap().as_mut() {
            use std::io::Write;
            if writeln!(stdin, "jobs {jobs}").is_ok() {
                let _ = stdin.flush();
                updated = true;
            }
        }
        if let Some(pid) = *self.child_pid.lock().unwrap() {
            apply_process_priority(pid, mode);
            updated = true;
        }
        updated
    }
}

#[cfg(windows)]
fn priority_creation_flag(mode: &str) -> u32 {
    const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
    const IDLE_PRIORITY_CLASS: u32 = 0x0000_0040;
    match mode {
        "low" => IDLE_PRIORITY_CLASS,
        "balanced" => BELOW_NORMAL_PRIORITY_CLASS,
        _ => 0,
    }
}

pub fn apply_process_priority(pid: u32, mode: &str) {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::System::Threading::{
            BELOW_NORMAL_PRIORITY_CLASS, IDLE_PRIORITY_CLASS, NORMAL_PRIORITY_CLASS, OpenProcess,
            PROCESS_SET_INFORMATION, SetPriorityClass,
        };
        let class = match mode {
            "low" => IDLE_PRIORITY_CLASS,
            "balanced" => BELOW_NORMAL_PRIORITY_CLASS,
            _ => NORMAL_PRIORITY_CLASS,
        };
        if let Ok(handle) = unsafe { OpenProcess(PROCESS_SET_INFORMATION, false, pid) } {
            let _ = unsafe { SetPriorityClass(handle, class) };
            let _ = unsafe { CloseHandle(handle) };
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (pid, mode);
    }
}

fn terminate_pid(pid: u32) {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::System::Threading::{
            OpenProcess, PROCESS_TERMINATE, TerminateProcess,
        };
        if let Ok(handle) = unsafe { OpenProcess(PROCESS_TERMINATE, false, pid) } {
            let _ = unsafe { TerminateProcess(handle, 1) };
            let _ = unsafe { CloseHandle(handle) };
        }
    }
    #[cfg(not(windows))]
    {
        let _ = std::process::Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .status();
    }
}

/// Computes a fast, deterministic fingerprint of the game install without
/// reading multi-gigabyte archives (exe size + modified timestamp).
pub fn game_build_fingerprint(game_dir: Option<&str>) -> String {
    let Some(dir) = game_dir else {
        return String::new();
    };
    let Some(exe) = resolve_game_exe(Path::new(dir)) else {
        return String::new();
    };
    let Ok(meta) = fs::metadata(&exe) else {
        return String::new();
    };
    let len = meta.len();
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    format!("{len}:{mtime}")
}

/// Removes any leftover atomic-write temporary files in `cache/shaders/` so an
/// interrupted run never leaves orphaned partial blobs behind.
pub fn cleanup_partial_temp_files(shaders_dir: &Path) -> usize {
    let Ok(rd) = fs::read_dir(shaders_dir) else {
        return 0;
    };
    let mut removed = 0usize;
    for entry in rd.flatten() {
        let name = entry.file_name();
        let s = name.to_string_lossy();
        if s.contains(".tmp.") || s.ends_with(".part") {
            if fs::remove_file(entry.path()).is_ok() {
                removed += 1;
            }
        }
    }
    removed
}

/// Inspects `cache/pipelines/` in <1 ms: returns `(has_pipeline_catalog, pipelines_warm)`.
/// - `has_pipeline_catalog`: `created-pipelines.bin` exists with a valid `VICPSOS1` header.
/// - `pipelines_warm`: at least one compiled D3D12 PSO blob exists in a driver-scoped subdir.
pub fn inspect_pipeline_cache(install_dir: &Path) -> (bool, bool) {
    use std::io::Read;
    let pipes = install_dir.join("cache").join("pipelines");
    if !pipes.is_dir() {
        return (false, false);
    }
    let catalog = pipes.join("created-pipelines.bin");
    let has_catalog = fs::File::open(&catalog)
        .ok()
        .is_some_and(|mut f| {
            let mut magic = [0u8; 8];
            f.read_exact(&mut magic).is_ok() && &magic == b"VICPSOS1"
        });

    let mut warm = false;
    if let Ok(rd) = fs::read_dir(&pipes) {
        'outer: for entry in rd.flatten().take(32) {
            let p = entry.path();
            if !p.is_dir() {
                continue;
            }
            if let Ok(sub) = fs::read_dir(&p) {
                for s in sub.flatten().take(32) {
                    let sp = s.path();
                    if sp.is_file() {
                        warm = true;
                        break 'outer;
                    }
                    if sp.is_dir()
                        && let Ok(leaf) = fs::read_dir(&sp)
                        && leaf.flatten().take(4).any(|e| e.path().is_file())
                    {
                        warm = true;
                        break 'outer;
                    }
                }
            }
        }
    }
    (has_catalog, warm)
}

/// Clears shader and driver-specific pipeline blobs while optionally keeping
/// the driver-independent title pipeline catalogs (`created-pipelines.bin`,
/// `created-shaders.bin`, `quad-pipelines.txt`, `drawn-pipelines.txt`) so
/// Stage 2 preloading can immediately warm all known PSOs after a driver or
/// translator update.
fn clear_cache_for_rebuild(install_dir: &Path, preserve_catalog: bool) -> std::io::Result<()> {
    if !preserve_catalog {
        return clear_cache_dirs(install_dir);
    }
    const CATALOG_FILES: &[&str] = &[
        "created-pipelines.bin",
        "created-shaders.bin",
        "quad-pipelines.txt",
        "drawn-pipelines.txt",
    ];
    let cache = install_dir.join("cache");
    for sub in ["shaders", "safe-pipelines"] {
        let p = cache.join(sub);
        if p.is_dir() {
            fs::remove_dir_all(&p)?;
        }
    }
    let pipes = cache.join("pipelines");
    if pipes.is_dir() {
        for entry in fs::read_dir(&pipes)? {
            let entry = entry?;
            let name = entry.file_name();
            let name_s = name.to_string_lossy();
            let path = entry.path();
            if path.is_file() && CATALOG_FILES.iter().any(|c| name_s.eq_ignore_ascii_case(c)) {
                continue;
            }
            if path.is_dir() {
                fs::remove_dir_all(&path)?;
            } else {
                let _ = fs::remove_file(&path);
            }
        }
    }
    Ok(())
}

/// Returns total bytes used under `cache/shaders` + `cache/pipelines`.
pub fn cache_disk_bytes(install_dir: &Path) -> u64 {
    let mut total = 0u64;
    for sub in ["shaders", "pipelines"] {
        let dir = install_dir.join("cache").join(sub);
        if dir.is_dir() {
            total = total.saturating_add(dir_size_bounded(&dir, 4096));
        }
    }
    total
}

fn dir_size_bounded(dir: &Path, budget: usize) -> u64 {
    let mut total = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    let mut visited = 0usize;
    while let Some(cur) = stack.pop() {
        let Ok(rd) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in rd.flatten() {
            visited += 1;
            if visited > budget {
                return total;
            }
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if meta.is_file() {
                total = total.saturating_add(meta.len());
            } else if meta.is_dir() {
                stack.push(entry.path());
            }
        }
    }
    total
}

/// Checks whether the cache directory is writable without leaving probe files.
pub fn check_cache_writable(install_dir: &Path) -> bool {
    let cache_dir = install_dir.join("cache");
    if let Err(_) = fs::create_dir_all(&cache_dir) {
        return false;
    }
    let probe = cache_dir.join(format!(".write-probe.{}.tmp", std::process::id()));
    match fs::write(&probe, b"ok") {
        Ok(()) => {
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

/// Queries available free bytes on the filesystem containing `path`.
pub fn free_disk_bytes(path: &Path) -> u64 {
    #[cfg(windows)]
    {
        use windows::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
        use windows::core::PCWSTR;
        let probe = existing_ancestor(path);
        let wide: Vec<u16> = probe
            .as_os_str()
            .to_string_lossy()
            .encode_utf16()
            .chain(Some(0))
            .collect();
        let mut free: u64 = 0;
        let ok = unsafe {
            GetDiskFreeSpaceExW(PCWSTR(wide.as_ptr()), Some(&mut free), None, None)
        };
        if ok.is_ok() { free } else { u64::MAX }
    }
    #[cfg(unix)]
    {
        let probe = existing_ancestor(path);
        // Use `df -k` only if needed; avoid unsafe libc dependency in launcher-core.
        let Ok(out) = std::process::Command::new("df")
            .arg("-k")
            .arg(&probe)
            .output()
        else {
            return u64::MAX;
        };
        if !out.status.success() {
            return u64::MAX;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        text.lines()
            .nth(1)
            .and_then(|line| line.split_whitespace().nth(3))
            .and_then(|s| s.parse::<u64>().ok())
            .map_or(u64::MAX, |kb| kb.saturating_mul(1024))
    }
}

fn existing_ancestor(path: &Path) -> PathBuf {
    let mut cur = path.to_path_buf();
    while !cur.exists() {
        let Some(parent) = cur.parent() else {
            break;
        };
        cur = parent.to_path_buf();
    }
    cur
}

/// Options for testing `inspect_shader_cache_with_overrides`.
#[derive(Default)]
pub struct InspectOverrides {
    pub free_bytes: Option<u64>,
    pub writable: Option<bool>,
    pub has_cesium_exe: Option<bool>,
}

/// Inspects the runtime shader cache and host environment in <1 ms to produce
/// the exact UI & launch state machine snapshot.
pub fn inspect_shader_cache(
    install_dir: &Path,
    game: &GameStatus,
    hw: &Hardware,
    preparing: bool,
) -> ShaderCacheState {
    inspect_shader_cache_with_overrides(
        install_dir,
        game,
        hw,
        preparing,
        &InspectOverrides::default(),
    )
}

pub fn inspect_shader_cache_with_overrides(
    install_dir: &Path,
    game: &GameStatus,
    hw: &Hardware,
    preparing: bool,
    overrides: &InspectOverrides,
) -> ShaderCacheState {
    let gpu_name = hw
        .gpu
        .as_ref()
        .map(|g| g.name.clone())
        .unwrap_or_default();
    let gpu_driver = hw.gpu.as_ref().and_then(|g| g.driver_version.clone());
    let dxr_supported = hw.gpu.as_ref().is_some_and(|g| {
        g.dxr_tier_1_1 && !is_unsupported_family(gpu_family(Some(g)))
    });
    let (has_pipeline_catalog, pipelines_warm) = inspect_pipeline_cache(install_dir);
    let cache_bytes = cache_disk_bytes(install_dir);
    let free_bytes = overrides
        .free_bytes
        .unwrap_or_else(|| free_disk_bytes(install_dir));
    let shaders_dir = install_dir.join("cache").join("shaders");
    let meta_path = shaders_dir.join("cache-meta.json");

    let base = |status: ShaderCacheStatusKind, code: &str, reason: Option<String>| ShaderCacheState {
        status,
        code: code.to_owned(),
        reason,
        shader_count: 0,
        lifted_count: 0,
        fallback_count: 0,
        fallbacks: Vec::new(),
        cache_bytes,
        free_bytes,
        needed_bytes: MIN_CACHE_FREE_BYTES,
        lifter_version: EXPECTED_LIFTER_VERSION,
        updated_at: None,
        gpu_driver: gpu_driver.clone(),
        dxr_supported,
        can_prepare: false,
        can_play: false,
        pipelines_warm,
        has_pipeline_catalog,
    };

    if preparing {
        return base(
            ShaderCacheStatusKind::Preparing,
            "preparing",
            Some("Building runtime shaders from your game files.".into()),
        );
    }

    // 1. Missing or invalid game folder.
    if !game.ok {
        let msg = game
            .problem
            .as_ref()
            .map(|p| p.message.clone())
            .unwrap_or_else(|| {
                "Pick the folder that contains MicrosoftGame.config before preparing shaders.".into()
            });
        return base(ShaderCacheStatusKind::Error, "missing_game", Some(msg));
    }

    // 2. Unsupported GPU (no DXR Tier 1.1 / inline RayQuery).
    if !dxr_supported {
        let card = if gpu_name.is_empty() {
            "This PC".to_owned()
        } else {
            gpu_name.clone()
        };
        return base(
            ShaderCacheStatusKind::Error,
            "unsupported_gpu",
            Some(format!(
                "{card} does not support DirectX Raytracing Tier 1.1 (inline RayQuery). An RTX 20-series, Radeon RX 6000, or Arc B-series card or newer is needed."
            )),
        );
    }

    // 3. Missing cesium.exe runtime on Windows.
    let has_exe = overrides
        .has_cesium_exe
        .unwrap_or_else(|| !cfg!(windows) || resolve_cesium_exe(install_dir).is_some());
    if !has_exe {
        return base(
            ShaderCacheStatusKind::Error,
            "missing_exe",
            Some("bin\\cesium.exe is missing. Run .\\build.ps1 or reinstall Cesium.".into()),
        );
    }

    // 4. Read-only cache folder.
    let writable = overrides
        .writable
        .unwrap_or_else(|| check_cache_writable(install_dir));
    if !writable {
        return base(
            ShaderCacheStatusKind::Error,
            "read_only",
            Some(format!(
                "Cesium cannot write to {}. Check folder permissions or move Cesium to a writable drive.",
                install_dir.join("cache").display()
            )),
        );
    }

    // 5. Inspect cache metadata.
    let meta_bytes = match fs::read(&meta_path) {
        Ok(b) => Some(b),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(_) => {
            let mut st = base(
                ShaderCacheStatusKind::Corrupted,
                "corrupted",
                Some("The shader cache index could not be read. Rebuild it to repair.".into()),
            );
            st.can_prepare = free_bytes >= MIN_CACHE_FREE_BYTES;
            return st;
        }
    };

    let Some(bytes) = meta_bytes else {
        // Cold cache: check disk space before offering first-run preparation.
        if free_bytes < MIN_CACHE_FREE_BYTES {
            return base(
                ShaderCacheStatusKind::Error,
                "low_disk",
                Some(format!(
                    "Only {} MB free on the cache drive. Free at least 512 MB so Cesium can store translated shaders.",
                    free_bytes / (1024 * 1024)
                )),
            );
        }
        let mut st = base(
            ShaderCacheStatusKind::Cold,
            "cold",
            Some("Shaders are translated from your game files once and cached for instant future starts.".into()),
        );
        st.can_prepare = true;
        st.can_play = true;
        return st;
    };

    // Parse cache-meta.json; truncated/corrupt JSON triggers clean Corrupted recovery state.
    let parsed: DiskCacheMeta = match serde_json::from_slice(&bytes) {
        Ok(m) => m,
        Err(_) => {
            let _ = cleanup_partial_temp_files(&shaders_dir);
            let mut st = base(
                ShaderCacheStatusKind::Corrupted,
                "corrupted",
                Some("The shader cache index is damaged or truncated. Repair and rebuild it to continue cleanly.".into()),
            );
            st.can_prepare = free_bytes >= MIN_CACHE_FREE_BYTES;
            return st;
        }
    };

    if parsed.schema_version != 1 || !parsed.completed {
        let _ = cleanup_partial_temp_files(&shaders_dir);
        let mut st = base(
            ShaderCacheStatusKind::Corrupted,
            "interrupted",
            Some("The last shader cache build stopped before finishing. Rebuild it so every shader is ready.".into()),
        );
        st.shader_count = parsed.shader_count;
        st.lifted_count = parsed.lifted_count;
        st.can_prepare = free_bytes >= MIN_CACHE_FREE_BYTES;
        return st;
    }

    // Check invalidation triggers: lifter version, GPU swap, driver update, game update.
    let current_game_build = game_build_fingerprint(game.dir.as_deref());
    let invalid_reason = if parsed.lifter_version != EXPECTED_LIFTER_VERSION {
        Some((
            "lifter_updated",
            "Cesium's shader translator was updated. Rebuild the cache to pick up the new translations.".to_owned(),
        ))
    } else if !parsed.gpu_name.is_empty() && !gpu_name.is_empty() && parsed.gpu_name != gpu_name {
        Some((
            "gpu_changed",
            format!("Your graphics card changed from {} to {}. Rebuild the cache for this card.", parsed.gpu_name, gpu_name),
        ))
    } else if let Some(ref cur_drv) = gpu_driver
        && !parsed.driver_version.is_empty()
        && parsed.driver_version != *cur_drv
    {
        Some((
            "driver_changed",
            format!("Your graphics driver updated ({} to {}). Rebuild the cache so shaders match the new driver.", parsed.driver_version, cur_drv),
        ))
    } else if !parsed.game_build.is_empty()
        && !current_game_build.is_empty()
        && parsed.game_build != current_game_build
    {
        Some((
            "game_changed",
            "Your game files changed since the cache was built. Rebuild the cache to match them.".to_owned(),
        ))
    } else {
        None
    };

    if let Some((code, reason)) = invalid_reason {
        if free_bytes < MIN_CACHE_FREE_BYTES {
            return base(
                ShaderCacheStatusKind::Error,
                "low_disk",
                Some(format!(
                    "{reason} Free at least 512 MB on the cache drive first."
                )),
            );
        }
        let mut st = base(ShaderCacheStatusKind::Invalidated, code, Some(reason));
        st.shader_count = parsed.shader_count;
        st.lifted_count = parsed.lifted_count;
        st.fallback_count = parsed.fallback_count;
        st.updated_at = Some(parsed.updated_at_secs);
        st.can_prepare = true;
        st.can_play = true;
        return st;
    }

    // Check degraded (partial fallback) state.
    if parsed.fallback_count > 0 {
        let mut st = base(
            ShaderCacheStatusKind::Degraded,
            "degraded",
            Some(format!(
                "{} shader{} fell back to the safe walk path. The game can still run; share a bug report zip if lighting looks off.",
                parsed.fallback_count,
                if parsed.fallback_count == 1 { "" } else { "s" }
            )),
        );
        st.shader_count = parsed.shader_count;
        st.lifted_count = parsed.lifted_count;
        st.fallback_count = parsed.fallback_count;
        st.fallbacks = parsed.fallbacks.into_iter().take(16).collect();
        st.updated_at = Some(parsed.updated_at_secs);
        st.can_prepare = free_bytes >= MIN_CACHE_FREE_BYTES;
        st.can_play = true;
        return st;
    }

    // Warm-cache fast path: valid and ready!
    let mut st = base(ShaderCacheStatusKind::Ready, "ready", None);
    st.shader_count = parsed.shader_count;
    st.lifted_count = parsed.lifted_count;
    st.updated_at = Some(parsed.updated_at_secs);
    st.can_prepare = free_bytes >= MIN_CACHE_FREE_BYTES;
    st.can_play = true;
    st
}

/// Parses one JSON-line emitted by `cesium translate --prepare-cache --progress-json`.
pub fn parse_progress_line(line: &str) -> Option<ShaderPrepareProgress> {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct WireLine {
        #[serde(rename = "type")]
        kind: String,
        #[serde(default)]
        phase: String,
        #[serde(default)]
        done: u64,
        #[serde(default)]
        total: u64,
        #[serde(default)]
        lifted: u64,
        #[serde(default)]
        fallbacks: u64,
        #[serde(default)]
        elapsed_ms: u64,
        #[serde(default)]
        current: String,
    }
    let wire: WireLine = serde_json::from_str(line.trim()).ok()?;
    if wire.kind != "progress" {
        return None;
    }
    let phase = match wire.phase.as_str() {
        "scanning" => PreparePhase::Scanning,
        "validating" => PreparePhase::Validating,
        "finalizing" => PreparePhase::Finalizing,
        "done" => PreparePhase::Done,
        "cancelled" => PreparePhase::Cancelled,
        "failed" => PreparePhase::Failed,
        _ => PreparePhase::Translating,
    };
    Some(ShaderPrepareProgress {
        phase,
        done: wire.done,
        total: wire.total,
        lifted: wire.lifted,
        fallbacks: wire.fallbacks,
        elapsed_ms: wire.elapsed_ms,
        current: wire.current,
    })
}

/// Runs `cesium.exe translate <game_dir> --prepare-cache --progress-json`
/// synchronously on a background thread, streaming progress and handling clean
/// cancellation and repair.
pub fn run_prepare_blocking(
    install_dir: &Path,
    game_dir: &Path,
    hw: &Hardware,
    repair: bool,
    cpu_limit: &str,
    control: &Arc<PrepareControl>,
    on_progress: &dyn Fn(ShaderPrepareProgress),
) -> ShaderPrepareFinished {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};

    let shaders_dir = install_dir.join("cache").join("shaders");
    if repair {
        let game_before = crate::game::validate_game_dir(game_dir.to_str());
        let state_before = inspect_shader_cache(install_dir, &game_before, hw, false);
        let preserve_catalog = !matches!(state_before.status, ShaderCacheStatusKind::Corrupted)
            && state_before.has_pipeline_catalog;
        if let Err(e) = clear_cache_for_rebuild(install_dir, preserve_catalog) {
            let game = crate::game::validate_game_dir(game_dir.to_str());
            let state = inspect_shader_cache(install_dir, &game, hw, false);
            return ShaderPrepareFinished {
                ok: false,
                cancelled: false,
                shader_count: 0,
                lifted_count: 0,
                fallback_count: 0,
                error: Some(Problem {
                    code: "repair_failed".into(),
                    message: format!("Could not clear the old cache: {e}"),
                }),
                state,
            };
        }
    }
    let _ = cleanup_partial_temp_files(&shaders_dir);

    let Some(cesium_exe) = resolve_cesium_exe(install_dir) else {
        let game = crate::game::validate_game_dir(game_dir.to_str());
        let state = inspect_shader_cache(install_dir, &game, hw, false);
        return ShaderPrepareFinished {
            ok: false,
            cancelled: false,
            shader_count: 0,
            lifted_count: 0,
            fallback_count: 0,
            error: Some(Problem {
                code: "missing_exe".into(),
                message: "bin\\cesium.exe was not found. Build it with .\\build.ps1 or reinstall Cesium.".into(),
            }),
            state,
        };
    };

    on_progress(ShaderPrepareProgress {
        phase: PreparePhase::Scanning,
        done: 0,
        total: 0,
        lifted: 0,
        fallbacks: 0,
        elapsed_ms: 0,
        current: "Scanning game archives".into(),
    });

    let mut cmd = Command::new(&cesium_exe);
    cmd.current_dir(install_dir);
    // Strip inherited CESIUM_* env vars so translate --prepare-cache computes
    // the exact same shader cache digest as `runner::spawn_game`.
    for (k, _) in std::env::vars_os() {
        if k.to_string_lossy().to_ascii_uppercase().starts_with("CESIUM_") {
            cmd.env_remove(k);
        }
    }
    cmd.env("CESIUM_GAME_DIR", game_dir)
        .env("CESIUM_CACHE_DIR", install_dir.join("cache"))
        .env("CESIUM_DATA_DIR", install_dir.join("data"))
        .env(
            "CESIUM_GAME_BUILD",
            game_build_fingerprint(game_dir.to_str()),
        );
    if let Some(gpu) = &hw.gpu {
        cmd.env("CESIUM_GPU_NAME", &gpu.name);
        if let Some(drv) = &gpu.driver_version {
            cmd.env("CESIUM_DRIVER_VERSION", drv);
        }
        // On Windows, `cesium translate --prepare-cache` probes the real D3D12
        // device directly via `cesium_gpu::probe_shader_host()` so wave size,
        // native f16, vendor workarounds, and view-heap clamps match `cesium run`
        // bit-for-bit. Only pass vendor hints on non-Windows hosts.
        #[cfg(not(windows))]
        match gpu.vendor {
            GpuVendor::Nvidia => {
                cmd.env("CESIUM_HOST_NVIDIA", "1");
                cmd.env("CESIUM_HOST_MAX_WAVE", "32");
            }
            GpuVendor::Amd => {
                cmd.env("CESIUM_HOST_MAX_WAVE", "64");
            }
            _ => {}
        }
    }
    let jobs = crate::settings::shader_prepare_jobs(cpu_limit, hw.cpu.threads);
    cmd.arg("translate")
        .arg(game_dir)
        .arg("--prepare-cache")
        .arg("--progress-json")
        .arg("--jobs")
        .arg(jobs.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW | priority_creation_flag(cpu_limit));
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let game = crate::game::validate_game_dir(game_dir.to_str());
            let state = inspect_shader_cache(install_dir, &game, hw, false);
            return ShaderPrepareFinished {
                ok: false,
                cancelled: false,
                shader_count: 0,
                lifted_count: 0,
                fallback_count: 0,
                error: Some(Problem {
                    code: "spawn_failed".into(),
                    message: format!("Could not start shader preparation: {e}"),
                }),
                state,
            };
        }
    };

    *control.child_pid.lock().unwrap() = Some(child.id());
    *control.child_stdin.lock().unwrap() = child.stdin.take();

    if let Some(stdout) = child.stdout.take() {
        let reader = BufReader::new(stdout);
        for line in reader.lines().map_while(Result::ok) {
            if control.cancelled.load(Ordering::SeqCst) {
                let _ = child.kill();
                break;
            }
            if let Some(progress) = parse_progress_line(&line) {
                on_progress(progress);
            }
        }
    }

    *control.child_stdin.lock().unwrap() = None;
    let status = child.wait();
    *control.child_pid.lock().unwrap() = None;
    let _ = cleanup_partial_temp_files(&shaders_dir);

    #[cfg_attr(not(windows), allow(unused_mut))]
    let mut ok = status.is_ok_and(|s| s.success());

    // Stage 2: when a title pipeline catalog already exists (`created-pipelines.bin`),
    // warm the driver-specific D3D12 PSO blobs right here via `CESIUM_PRELOAD=1`
    // so launching the game starts directly without re-preparing pipelines.
    #[cfg(windows)]
    if ok && !control.cancelled.load(Ordering::SeqCst) && inspect_pipeline_cache(install_dir).0 {
        if let Some(game_exe) = resolve_game_exe(game_dir) {
            ok = run_pipeline_preload_stage(
                install_dir,
                game_dir,
                &cesium_exe,
                &game_exe,
                jobs,
                cpu_limit,
                control,
                on_progress,
            );
        }
    }

    let cancelled = control.cancelled.load(Ordering::SeqCst);
    let game = crate::game::validate_game_dir(game_dir.to_str());
    let state = inspect_shader_cache(install_dir, &game, hw, false);

    if cancelled {
        return ShaderPrepareFinished {
            ok: false,
            cancelled: true,
            shader_count: state.shader_count,
            lifted_count: state.lifted_count,
            fallback_count: state.fallback_count,
            error: None,
            state,
        };
    }

    let error = if ok {
        None
    } else {
        Some(Problem {
            code: "prepare_failed".into(),
            message: "Shader preparation stopped with an error. Check the logs folder or try rebuilding the cache.".into(),
        })
    };

    ShaderPrepareFinished {
        ok,
        cancelled: false,
        shader_count: state.shader_count,
        lifted_count: state.lifted_count,
        fallback_count: state.fallback_count,
        error,
        state,
    }
}

#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
fn run_pipeline_preload_stage(
    install_dir: &Path,
    game_dir: &Path,
    cesium_exe: &Path,
    game_exe: &Path,
    jobs: usize,
    cpu_limit: &str,
    control: &Arc<PrepareControl>,
    on_progress: &dyn Fn(ShaderPrepareProgress),
) -> bool {
    use std::os::windows::process::CommandExt;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let status_file = install_dir.join("logs").join("preload-status.json");
    let _ = fs::remove_file(&status_file);

    on_progress(ShaderPrepareProgress {
        phase: PreparePhase::CompilingPipelines,
        done: 0,
        total: 0,
        lifted: 0,
        fallbacks: 0,
        elapsed_ms: 0,
        current: "Compiling graphics pipelines for your card".into(),
    });

    let mut cmd = Command::new(cesium_exe);
    cmd.current_dir(install_dir);
    for (k, _) in std::env::vars_os() {
        if k.to_string_lossy().to_ascii_uppercase().starts_with("CESIUM_") {
            cmd.env_remove(k);
        }
    }
    cmd.env("CESIUM_GAME_DIR", game_dir)
        .env("CESIUM_CACHE_DIR", install_dir.join("cache"))
        .env("CESIUM_DATA_DIR", install_dir.join("data"))
        .env("CESIUM_CONTROLS_INI", install_dir.join("controls.ini"))
        .env("CESIUM_PRELOAD", "1")
        .env("CESIUM_PRELOAD_THREADS", jobs.max(1).to_string());
    if let Some(dlss_dir) = crate::runner::resolve_optional_sdk_dir(install_dir, cesium_exe, "dlss") {
        cmd.env("CESIUM_DLSS_PATH", dlss_dir);
    }
    if let Some(fsr_dir) = crate::runner::resolve_optional_sdk_dir(install_dir, cesium_exe, "fsr") {
        cmd.env("CESIUM_FSR_PATH", fsr_dir);
    }
    cmd.arg("run")
        .arg(game_exe)
        .arg("--execute")
        .arg("--managed")
        .arg("--status-file")
        .arg(&status_file)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW | priority_creation_flag(cpu_limit));

    let Ok(mut child) = cmd.spawn() else {
        return true;
    };
    let pid = child.id();
    *control.child_pid.lock().unwrap() = Some(pid);

    let started = Instant::now();
    let mut last_done = u64::MAX;
    let mut last_total = u64::MAX;
    let status = loop {
        if control.cancelled.load(Ordering::SeqCst) {
            let _ = child.kill();
            break child.wait();
        }
        if let Ok(text) = fs::read_to_string(&status_file)
            && let Ok(snap) = serde_json::from_str::<cesium_launcher_api::LaunchStatus>(text.trim())
            && snap.pid == pid
            && (snap.done != last_done || snap.total != last_total)
        {
            last_done = snap.done;
            last_total = snap.total;
            on_progress(ShaderPrepareProgress {
                phase: PreparePhase::CompilingPipelines,
                done: snap.done,
                total: snap.total,
                lifted: snap.loaded,
                fallbacks: 0,
                elapsed_ms: started.elapsed().as_millis() as u64,
                current: if snap.total > 0 {
                    format!("Compiling graphics pipelines ({} loaded, {} new)", snap.loaded, snap.new)
                } else {
                    snap.detail
                },
            });
        }
        match child.try_wait() {
            Ok(Some(st)) => break Ok(st),
            Ok(None) => std::thread::sleep(Duration::from_millis(150)),
            Err(e) => break Err(e),
        }
    };

    *control.child_pid.lock().unwrap() = None;
    let _ = fs::remove_file(&status_file);
    status.is_ok_and(|s| s.success())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cesium_launcher_api::{Controllers, Cpu, Display, Gpu};

    fn test_hw(gpu_name: &str, vendor: GpuVendor, driver: Option<&str>, dxr: bool) -> Hardware {
        Hardware {
            gpu: Some(Gpu {
                name: gpu_name.into(),
                vendor,
                vram_mb: 12282,
                integrated: false,
                driver_version: driver.map(str::to_owned),
                dxr_tier_1_1: dxr,
            }),
            cpu: Cpu {
                name: "Ryzen 7".into(),
                cores: 8,
                threads: 16,
                avx2: true,
                avx512: true,
            },
            ram_mb: 32768,
            displays: vec![Display {
                name: "Monitor".into(),
                width: 2560,
                height: 1440,
                refresh_hz: 165,
                primary: true,
                hdr: false,
            }],
            controllers: Controllers::default(),
            on_battery: false,
            os: "Windows 11".into(),
            memory: None,
            rebar: cesium_launcher_api::RebarStatus::Active,
            gpu_upload_heap: Some(true),
            game_storage: cesium_launcher_api::StorageKind::Ssd,
            cache_storage: cesium_launcher_api::StorageKind::Ssd,
            hags_enabled: Some(true),
            readiness: cesium_launcher_api::HardwareReadiness::Strong,
        }
    }

    fn ok_game(dir: &Path) -> GameStatus {
        fs::write(
            dir.join(crate::game::MANIFEST_FILE),
            b"<Game><TitleId>1234ABCD</TitleId><ExecutableList><Executable Name=\"title.exe\"/></ExecutableList></Game>",
        )
        .unwrap();
        fs::write(dir.join("title.exe"), b"game-binary-v1").unwrap();
        GameStatus {
            dir: Some(dir.display().to_string()),
            ok: true,
            problem: None,
        }
    }

    fn write_meta(install: &Path, meta: &DiskCacheMeta) {
        let dir = install.join("cache").join("shaders");
        fs::create_dir_all(&dir).unwrap();
        let json = serde_json::to_vec_pretty(meta).unwrap();
        fs::write(dir.join("cache-meta.json"), json).unwrap();
    }

    #[test]
    fn cold_warm_invalidated_degraded_corrupted_and_env_edge_cases() {
        let tmp = tempfile::tempdir().unwrap();
        let install = tmp.path().join("Cesium");
        let game_dir = tmp.path().join("Game");
        fs::create_dir_all(&install).unwrap();
        fs::create_dir_all(&game_dir).unwrap();

        let hw = test_hw("NVIDIA GeForce RTX 4070 SUPER", GpuVendor::Nvidia, Some("566.36"), true);
        let game = ok_game(&game_dir);
        let good_ov = InspectOverrides {
            free_bytes: Some(20 * 1024 * 1024 * 1024),
            writable: Some(true),
            has_cesium_exe: Some(true),
        };

        // 1. Cold cache
        let st = inspect_shader_cache_with_overrides(&install, &game, &hw, false, &good_ov);
        assert_eq!(st.status, ShaderCacheStatusKind::Cold);
        assert_eq!(st.code, "cold");
        assert!(st.can_prepare && st.can_play);

        // 2. Warm ready fast path
        let build_fp = game_build_fingerprint(game.dir.as_deref());
        let warm_meta = DiskCacheMeta {
            schema_version: 1,
            lifter_version: EXPECTED_LIFTER_VERSION,
            translator_digest: "deadbeef".into(),
            gpu_name: "NVIDIA GeForce RTX 4070 SUPER".into(),
            driver_version: "566.36".into(),
            game_build: build_fp.clone(),
            shader_count: 14200,
            lifted_count: 64,
            fallback_count: 0,
            fallbacks: Vec::new(),
            completed: true,
            updated_at_secs: 1_760_000_000,
        };
        write_meta(&install, &warm_meta);
        let st = inspect_shader_cache_with_overrides(&install, &game, &hw, false, &good_ov);
        assert_eq!(st.status, ShaderCacheStatusKind::Ready);
        assert_eq!(st.shader_count, 14200);
        assert_eq!(st.lifted_count, 64);

        // 3. Driver update invalidation
        let hw_new_drv = test_hw("NVIDIA GeForce RTX 4070 SUPER", GpuVendor::Nvidia, Some("572.16"), true);
        let st = inspect_shader_cache_with_overrides(&install, &game, &hw_new_drv, false, &good_ov);
        assert_eq!(st.status, ShaderCacheStatusKind::Invalidated);
        assert_eq!(st.code, "driver_changed");

        // 4. Lifter update invalidation
        let mut old_lifter = warm_meta.clone();
        old_lifter.lifter_version = 0;
        write_meta(&install, &old_lifter);
        let st = inspect_shader_cache_with_overrides(&install, &game, &hw, false, &good_ov);
        assert_eq!(st.status, ShaderCacheStatusKind::Invalidated);
        assert_eq!(st.code, "lifter_updated");

        // 5. Degraded partial fallback
        let mut degraded = warm_meta.clone();
        degraded.fallback_count = 2;
        degraded.fallbacks = vec!["abcd1234: loop side effect".into()];
        write_meta(&install, &degraded);
        let st = inspect_shader_cache_with_overrides(&install, &game, &hw, false, &good_ov);
        assert_eq!(st.status, ShaderCacheStatusKind::Degraded);
        assert_eq!(st.fallback_count, 2);
        assert!(st.can_play);

        // 6. Interrupted build (completed: false)
        let mut interrupted = warm_meta.clone();
        interrupted.completed = false;
        write_meta(&install, &interrupted);
        let st = inspect_shader_cache_with_overrides(&install, &game, &hw, false, &good_ov);
        assert_eq!(st.status, ShaderCacheStatusKind::Corrupted);
        assert_eq!(st.code, "interrupted");

        // 7. Truncated/corrupted JSON + temp file cleanup
        let shaders_dir = install.join("cache").join("shaders");
        fs::write(shaders_dir.join("cache-meta.json"), b"{truncated").unwrap();
        fs::write(shaders_dir.join("cache-meta.json.tmp.999"), b"partial").unwrap();
        let st = inspect_shader_cache_with_overrides(&install, &game, &hw, false, &good_ov);
        assert_eq!(st.status, ShaderCacheStatusKind::Corrupted);
        assert_eq!(st.code, "corrupted");
        assert!(!shaders_dir.join("cache-meta.json.tmp.999").exists());

        // 8. Unsupported GPU (no DXR Tier 1.1)
        let gtx = test_hw("NVIDIA GeForce GTX 1080 Ti", GpuVendor::Nvidia, Some("566.36"), false);
        let st = inspect_shader_cache_with_overrides(&install, &game, &gtx, false, &good_ov);
        assert_eq!(st.status, ShaderCacheStatusKind::Error);
        assert_eq!(st.code, "unsupported_gpu");
        assert!(!st.can_play);

        // 9. Read-only cache path
        let ro_ov = InspectOverrides {
            free_bytes: Some(20 * 1024 * 1024 * 1024),
            writable: Some(false),
            has_cesium_exe: Some(true),
        };
        let st = inspect_shader_cache_with_overrides(&install, &game, &hw, false, &ro_ov);
        assert_eq!(st.status, ShaderCacheStatusKind::Error);
        assert_eq!(st.code, "read_only");

        // 10. Low disk space on cold cache
        let _ = fs::remove_file(shaders_dir.join("cache-meta.json"));
        let low_ov = InspectOverrides {
            free_bytes: Some(128 * 1024 * 1024),
            writable: Some(true),
            has_cesium_exe: Some(true),
        };
        let st = inspect_shader_cache_with_overrides(&install, &game, &hw, false, &low_ov);
        assert_eq!(st.status, ShaderCacheStatusKind::Error);
        assert_eq!(st.code, "low_disk");
    }

    #[test]
    fn progress_json_parser_reads_structured_lines() {
        let line = r#"{"type":"progress","phase":"translating","done":128,"total":512,"lifted":14,"fallbacks":1,"elapsedMs":2450,"current":"pack0.bin"}"#;
        let p = parse_progress_line(line).expect("valid progress line");
        assert_eq!(p.phase, PreparePhase::Translating);
        assert_eq!(p.done, 128);
        assert_eq!(p.total, 512);
        assert_eq!(p.lifted, 14);
        assert_eq!(p.fallbacks, 1);
        assert_eq!(p.elapsed_ms, 2450);
        assert_eq!(p.current, "pack0.bin");
    }

    #[test]
    fn pipeline_cache_inspection_and_catalog_preserving_rebuild() {
        let tmp = tempfile::tempdir().unwrap();
        let install = tmp.path();
        assert_eq!(inspect_pipeline_cache(install), (false, false));

        let pipes = install.join("cache").join("pipelines");
        let shaders = install.join("cache").join("shaders");
        let blob_dir = pipes.join("win-adapter-driver").join("ab");
        fs::create_dir_all(&blob_dir).unwrap();
        fs::create_dir_all(&shaders).unwrap();
        fs::write(shaders.join("entry.bin"), b"dxil").unwrap();
        fs::write(pipes.join("created-pipelines.bin"), b"VICPSOS1rest").unwrap();
        fs::write(pipes.join("created-shaders.bin"), b"VICPSHD1rest").unwrap();
        fs::write(blob_dir.join("cd1234.blob"), b"pso").unwrap();

        assert_eq!(inspect_pipeline_cache(install), (true, true));

        // Rebuild preserving catalog deletes shader cache & driver blobs, keeps title catalog.
        clear_cache_for_rebuild(install, true).unwrap();
        assert!(!shaders.exists());
        assert!(!blob_dir.exists());
        assert!(pipes.join("created-pipelines.bin").is_file());
        assert!(pipes.join("created-shaders.bin").is_file());
        assert_eq!(inspect_pipeline_cache(install), (true, false));

        // Full repair wipes the catalog too.
        clear_cache_for_rebuild(install, false).unwrap();
        assert_eq!(inspect_pipeline_cache(install), (false, false));
    }
}
