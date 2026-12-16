//! Game process launching, log rotation, running-process detection, and
//! exit-code humanization.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use cesium_launcher_api::{ExitInfo, LaunchStatus};
#[cfg(windows)]
use cesium_launcher_api::{PlayOptions, RunInfo};

#[cfg_attr(not(windows), allow(dead_code))]
const MAX_ROTATED_LOGS: usize = 5;

/// Renders a process exit code into a plain-English explanation matching the
/// runtime spec's exit table.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn format_exit_code(code: i64) -> String {
    if code == 0 {
        return "0 (clean exit)".into();
    }
    let u = code as u32;
    match u {
        78 => "78 (unsupported graphics card)".into(),
        0x887A_0005 => "0x887A0005 (graphics device removed)".into(),
        0x887A_0006 => "0x887A0006 (graphics device hung)".into(),
        0xC000_0005 => "0xC0000005 (access violation)".into(),
        0xC000_0409 => "0xC0000409 (abort or fast-fail)".into(),
        0xC000_0135 => "0xC0000135 (missing Visual C++ runtime)".into(),
        0x8000_0003 => "0x80000003 (game assertion or missing game files)".into(),
        0xCFFF_FFFF => "0xCFFFFFFF (closed while not responding)".into(),
        n if n >= 0x8000_0000 => format!("0x{n:08X}"),
        _ => code.to_string(),
    }
}

pub fn exit_code_u32(info: &ExitInfo) -> u32 {
    info.code as u32
}

#[cfg_attr(not(windows), allow(dead_code))]
pub fn make_exit_info(code: i64, safe_mode: bool, log_path: String, duration_secs: u64) -> ExitInfo {
    ExitInfo {
        code,
        code_text: format_exit_code(code),
        crashed: code != 0,
        safe_mode,
        log_path,
        duration_secs,
    }
}

/// Rotates `<install>\logs\play.log` to `logs\play-<timestamp>.log`, keeping
/// only the newest 5 rotated logs, and returns the path to the fresh `play.log`.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn prepare_play_log(install_dir: &Path) -> std::io::Result<PathBuf> {
    let logs_dir = install_dir.join("logs");
    fs::create_dir_all(&logs_dir)?;
    let play_log = logs_dir.join("play.log");

    if play_log.is_file() {
        let stamp = format_timestamp(unix_secs());
        let mut rotated = logs_dir.join(format!("play-{stamp}.log"));
        let mut suffix = 1u32;
        while rotated.exists() {
            rotated = logs_dir.join(format!("play-{stamp}-{suffix}.log"));
            suffix += 1;
        }
        let _ = fs::rename(&play_log, &rotated);
    }

    prune_rotated_logs(&logs_dir);
    Ok(play_log)
}

#[cfg_attr(not(windows), allow(dead_code))]
fn prune_rotated_logs(logs_dir: &Path) {
    let Ok(rd) = fs::read_dir(logs_dir) else {
        return;
    };
    let mut rotated: Vec<(SystemTime, PathBuf)> = rd
        .flatten()
        .filter_map(|ent| {
            let name = ent.file_name();
            let s = name.to_string_lossy();
            if s.starts_with("play-") && s.ends_with(".log") {
                let mtime = ent
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(UNIX_EPOCH);
                Some((mtime, ent.path()))
            } else {
                None
            }
        })
        .collect();
    if rotated.len() <= MAX_ROTATED_LOGS {
        return;
    }
    // Sort newest first; delete anything past MAX_ROTATED_LOGS.
    rotated.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    for (_, old_path) in rotated.into_iter().skip(MAX_ROTATED_LOGS) {
        let _ = fs::remove_file(old_path);
    }
}

pub fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Formats UTC Unix seconds as `YYYYMMDD-HHMMSS` without external date crates.
#[cfg_attr(not(windows), allow(dead_code))]
fn format_timestamp(secs: u64) -> String {
    let days = secs / 86_400;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;
    let (year, month, day) = civil_from_days(days as i64);
    format!("{year:04}{month:02}{day:02}-{hour:02}{min:02}{sec:02}")
}

/// Howard Hinnant's civil-from-days algorithm (days since 1970-01-01).
#[cfg_attr(not(windows), allow(dead_code))]
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m as u32, d as u32)
}

/// Walks up from `start` looking for the `.cesium-root` marker of a source
/// checkout so a locally built launcher can find `target/release/cesium.exe`
/// without needing batch scripts or packing.
pub fn find_repo_root(start: &Path) -> Option<PathBuf> {
    let mut cur = Some(start);
    for _ in 0..8 {
        let dir = cur?;
        if dir.join(".cesium-root").is_file() {
            return Some(dir.to_path_buf());
        }
        cur = dir.parent();
    }
    None
}

/// Resolves the `cesium.exe` runtime binary. Prefers `<install_dir>\bin\cesium.exe`
/// (installed or staged build layout) and falls back to source-build outputs
/// under `<repo_root>\target\` when running directly from a repo checkout.
pub fn resolve_cesium_exe(install_dir: &Path) -> Option<PathBuf> {
    let installed = install_dir.join("bin").join("cesium.exe");
    if installed.is_file() {
        return Some(installed);
    }

    let repo_root = find_repo_root(install_dir).or_else(|| {
        std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().and_then(find_repo_root))
    })?;

    for rel in [
        "target/release/cesium.exe",
        "target/x86-64-v3/cesium.exe",
        "target/x86_64-pc-windows-msvc/release/cesium.exe",
        "target/x86_64-pc-windows-gnullvm/release/cesium.exe",
        "target/x86_64-pc-windows-gnu/release/cesium.exe",
        "target/debug/cesium.exe",
    ] {
        let candidate = repo_root.join(rel);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Resolves an optional redistributable SDK directory (`dlss` or `fsr`),
/// checking `<install_dir>\bin\<name>` and beside `cesium_exe`.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn resolve_optional_sdk_dir(install_dir: &Path, cesium_exe: &Path, name: &str) -> Option<PathBuf> {
    let installed = install_dir.join("bin").join(name);
    if installed.is_dir() {
        return Some(installed);
    }
    if let Some(parent) = cesium_exe.parent() {
        let beside = parent.join(name);
        if beside.is_dir() {
            return Some(beside);
        }
    }
    None
}

/// Path to the atomic JSON launch-status file written by a Cesium-managed
/// `cesium.exe` session (`--managed --status-file`).
pub fn status_file_path(install_dir: &Path) -> PathBuf {
    install_dir.join("logs").join("launch-status.json")
}

/// Removes any stale `launch-status.json` from a previous session before spawning.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn clear_launch_status(install_dir: &Path) {
    let _ = fs::remove_file(status_file_path(install_dir));
}

/// Reads the live launch status written by `cesium.exe`, verifying `expected_pid`
/// when supplied so a stale file from a prior run is never misread.
pub fn read_launch_status(install_dir: &Path, expected_pid: Option<u32>) -> Option<LaunchStatus> {
    let text = fs::read_to_string(status_file_path(install_dir)).ok()?;
    let parsed: LaunchStatus = serde_json::from_str(text.trim()).ok()?;
    if let Some(pid) = expected_pid
        && parsed.pid != pid
    {
        return None;
    }
    Some(parsed)
}

/// Brings the visible top-level window owned by `pid` to the foreground once
/// Cesium hands off control to the running game.
pub fn focus_game_window(pid: u32) {
    #[cfg(windows)]
    {
        win::focus_game_window(pid);
    }
    #[cfg(not(windows))]
    {
        let _ = pid;
    }
}

/// The crash marker `cesium.exe` keeps in its cache while the title runs
/// (`apps/cesium/src/safe_mode.rs`, `MARKER_FILE`). A process that ends
/// without an orderly shutdown leaves it, and the next start of the same
/// executable runs in Safe Mode: Series S, and a separate, empty pipeline
/// cache (`cache\safe-pipelines`), so every pipeline is made anew.
pub fn crash_marker_path(install_dir: &Path) -> PathBuf {
    install_dir.join("cache").join("safe-mode.marker")
}

/// Removes the crash marker after the user stopped the game from the app.
/// A stop the user asked for is not a crash: without this, cancelling a
/// slow pipeline warmup forced the next start into Safe Mode and a cold
/// rebuild of every pipeline in its own cache, which then got cancelled
/// again. Call only once the process is gone, so it cannot write the
/// marker back.
pub fn clear_crash_marker(install_dir: &Path) {
    let _ = fs::remove_file(crash_marker_path(install_dir));
}

/// Terminates a running `cesium.exe` process when the user cancels startup
/// or pipeline warmup from the Cesium app, and waits (briefly) for it to
/// exit. `true` only once the process is gone.
pub fn terminate_game(pid: u32) -> bool {
    #[cfg(windows)]
    {
        win::terminate_game(pid)
    }
    #[cfg(not(windows))]
    {
        let _ = pid;
        false
    }
}

/// Detects a running `cesium.exe` belonging to this install or source build.
/// Survives launcher restarts.
pub fn find_running_cesium(install_dir: &Path) -> Option<u32> {
    #[cfg(windows)]
    {
        win::find_running_cesium(install_dir)
    }
    #[cfg(not(windows))]
    {
        let _ = install_dir;
        None
    }
}

#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
pub fn spawn_game(
    install_dir: &Path,
    game_dir: &Path,
    opts: &PlayOptions,
    skip_intro: bool,
    mouse_camera_override: Option<&str>,
    preload_threads_override: Option<usize>,
    mods_enabled: bool,
    mod_host_name: Option<&str>,
    mod_asi_hosts: Option<&str>,
) -> anyhow::Result<(std::process::Child, RunInfo)> {
    use std::fs::File;
    use std::os::windows::process::CommandExt;
    use std::process::{Command, Stdio};

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    let Some(cesium_exe) = resolve_cesium_exe(install_dir) else {
        anyhow::bail!(
            "cesium.exe was not found in bin\\ or target\\release\\. Build it with .\\build.ps1 (or reinstall Cesium)."
        );
    };

    // Ensure runtime directories exist.
    for sub in ["cache", "data", "logs", "mods"] {
        fs::create_dir_all(install_dir.join(sub))?;
    }

    clear_launch_status(install_dir);
    let status_file = status_file_path(install_dir);
    let play_log_path = prepare_play_log(install_dir)?;
    let stdout_file = File::create(&play_log_path)?;
    let stderr_file = stdout_file.try_clone()?;

    let mut cmd = Command::new(&cesium_exe);
    cmd.current_dir(install_dir);

    // Strip any inherited CESIUM_* variables so stale user env does not lock F10 rows.
    for (k, _) in std::env::vars_os() {
        if k.to_string_lossy().to_ascii_uppercase().starts_with("CESIUM_") {
            cmd.env_remove(k);
        }
    }

    cmd.env("CESIUM_GAME_DIR", game_dir);
    cmd.env("CESIUM_CACHE_DIR", install_dir.join("cache"));
    cmd.env("CESIUM_DATA_DIR", install_dir.join("data"));
    if let Some(dlss_dir) = resolve_optional_sdk_dir(install_dir, &cesium_exe, "dlss") {
        cmd.env("CESIUM_DLSS_PATH", dlss_dir);
    }
    if let Some(fsr_dir) = resolve_optional_sdk_dir(install_dir, &cesium_exe, "fsr") {
        cmd.env("CESIUM_FSR_PATH", fsr_dir);
    }
    cmd.env("CESIUM_CONTROLS_INI", install_dir.join("controls.ini"));
    if let Some(mc) = mouse_camera_override {
        cmd.env("CESIUM_MOUSE_CAMERA", mc);
    }
    if let Some(threads) = preload_threads_override {
        cmd.env("CESIUM_PRELOAD_THREADS", threads.max(1).to_string());
    }
    if !mods_enabled {
        cmd.env("CESIUM_NO_MODS", "1");
    } else {
        if let Some(host) = mod_host_name.map(str::trim).filter(|s| !s.is_empty()) {
            cmd.env("CESIUM_HOST_NAME", host);
        }
        if let Some(hosts) = mod_asi_hosts.map(str::trim).filter(|s| !s.is_empty()) {
            cmd.env("CESIUM_ASI_HOSTS", hosts);
        }
    }

    let game_exe = crate::game::resolve_game_exe(game_dir).ok_or_else(|| {
        anyhow::anyhow!(
            "Could not find the game executable inside {}. Check MicrosoftGame.config.",
            game_dir.display()
        )
    })?;

    cmd.arg("run")
        .arg(game_exe)
        .arg("--execute")
        .arg("--managed")
        .arg("--status-file")
        .arg(&status_file);
    if opts.safe_mode {
        cmd.arg("--safe");
    }
    if skip_intro {
        cmd.arg("--").arg("-skipToIIS");
    }

    cmd.stdin(Stdio::null())
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file))
        .creation_flags(CREATE_NO_WINDOW);

    let child = cmd.spawn().map_err(|e| {
        anyhow::anyhow!(
            "Could not start {}: {e}. Check that Windows Security did not quarantine it.",
            cesium_exe.display()
        )
    })?;

    let pid = child.id();
    let info = RunInfo {
        pid,
        started_at: unix_secs(),
        safe_mode: opts.safe_mode,
        log_path: play_log_path.display().to_string(),
        status: Some(LaunchStatus {
            pid,
            phase: "starting".into(),
            done: 0,
            total: 0,
            loaded: 0,
            skipped: 0,
            new: 0,
            shader_hits: 0,
            shader_misses: 0,
            elapsed_ms: 0,
            detail: "Starting Cesium runtime".into(),
        }),
    };
    Ok((child, info))
}

#[cfg(windows)]
mod win {
    use std::mem::size_of;
    use std::path::Path;

    use windows::Win32::Foundation::{CloseHandle, HWND, LPARAM, WAIT_OBJECT_0};
    use windows::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW,
        TH32CS_SNAPPROCESS,
    };
    use windows::Win32::System::Threading::{
        OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE,
        PROCESS_TERMINATE, QueryFullProcessImageNameW, TerminateProcess, WaitForSingleObject,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        AllowSetForegroundWindow, EnumWindows, GetWindowThreadProcessId, IsIconic,
        IsWindowVisible, SW_RESTORE, SetForegroundWindow, ShowWindow,
    };
    use windows::core::{BOOL, PWSTR};

    pub fn focus_game_window(pid: u32) {
        struct Search {
            pid: u32,
            hwnd: HWND,
        }
        unsafe extern "system" fn enum_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
            let search = unsafe { &mut *(lparam.0 as *mut Search) };
            let mut win_pid = 0u32;
            unsafe {
                let _ = GetWindowThreadProcessId(hwnd, Some(&mut win_pid));
            }
            if win_pid == search.pid && unsafe { IsWindowVisible(hwnd).as_bool() } {
                search.hwnd = hwnd;
                return BOOL(0);
            }
            BOOL(1)
        }
        let mut search = Search {
            pid,
            hwnd: HWND::default(),
        };
        unsafe {
            let _ = AllowSetForegroundWindow(pid);
            let _ = EnumWindows(Some(enum_proc), LPARAM(&mut search as *mut Search as isize));
            if !search.hwnd.0.is_null() {
                if IsIconic(search.hwnd).as_bool() {
                    let _ = ShowWindow(search.hwnd, SW_RESTORE);
                }
                let _ = SetForegroundWindow(search.hwnd);
            }
        }
    }

    pub fn terminate_game(pid: u32) -> bool {
        let Ok(handle) =
            (unsafe { OpenProcess(PROCESS_TERMINATE | PROCESS_SYNCHRONIZE, false, pid) })
        else {
            return false;
        };
        let terminated = unsafe { TerminateProcess(handle, 0) }.is_ok();
        // TerminateProcess only starts the teardown: wait for the process to
        // be gone so callers can clean up files it might still write.
        let gone = terminated && unsafe { WaitForSingleObject(handle, 5_000) } == WAIT_OBJECT_0;
        let _ = unsafe { CloseHandle(handle) };
        gone
    }

    pub fn find_running_cesium(install_dir: &Path) -> Option<u32> {
        let bin_dir = install_dir.join("bin");
        let bin_prefix = format!("{}\\", normalize_win_path(&bin_dir));
        let resolved_exe = super::resolve_cesium_exe(install_dir).map(|p| normalize_win_path(&p));
        let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) }.ok()?;

        let mut entry = PROCESSENTRY32W {
            dwSize: size_of::<PROCESSENTRY32W>() as u32,
            ..Default::default()
        };
        let mut found = None;
        if unsafe { Process32FirstW(snap, &mut entry) }.is_ok() {
            loop {
                let end = entry
                    .szExeFile
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(entry.szExeFile.len());
                let exe_name = String::from_utf16_lossy(&entry.szExeFile[..end]);
                if exe_name.eq_ignore_ascii_case("cesium.exe")
                    && let Some(img) = process_image_path(entry.th32ProcessID)
                {
                    let img_norm = normalize_win_path(Path::new(&img));
                    if img_norm.starts_with(&bin_prefix)
                        || resolved_exe.as_deref() == Some(img_norm.as_str())
                    {
                        found = Some(entry.th32ProcessID);
                        break;
                    }
                }
                if unsafe { Process32NextW(snap, &mut entry) }.is_err() {
                    break;
                }
            }
        }
        let _ = unsafe { CloseHandle(snap) };
        found
    }

    fn process_image_path(pid: u32) -> Option<String> {
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) }.ok()?;
        let mut buf = vec![0u16; 1024];
        let mut len = buf.len() as u32;
        let ok = unsafe {
            QueryFullProcessImageNameW(handle, PROCESS_NAME_WIN32, PWSTR(buf.as_mut_ptr()), &mut len)
        }
        .is_ok();
        let _ = unsafe { CloseHandle(handle) };
        if ok && len > 0 {
            Some(String::from_utf16_lossy(&buf[..len as usize]))
        } else {
            None
        }
    }

    fn normalize_win_path(p: &Path) -> String {
        let canon = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
        let s = canon.display().to_string();
        // canonicalize gives `\\?\C:\...` or `\\?\UNC\server\share\...`;
        // process image paths come back as `C:\...` or `\\server\share\...`.
        let plain = if let Some(rest) = s.strip_prefix("\\\\?\\UNC\\") {
            format!("\\\\{rest}")
        } else {
            s.strip_prefix("\\\\?\\").unwrap_or(&s).to_owned()
        };
        plain.trim_end_matches(['\\', '/']).to_ascii_lowercase()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_code_text_mapping_covers_spec_table() {
        assert_eq!(format_exit_code(0), "0 (clean exit)");
        assert_eq!(format_exit_code(78), "78 (unsupported graphics card)");
        assert_eq!(
            format_exit_code(-2_005_270_523),
            "0x887A0005 (graphics device removed)"
        );
        assert_eq!(
            format_exit_code(0x887A_0005),
            "0x887A0005 (graphics device removed)"
        );
        assert_eq!(
            format_exit_code(-2_005_270_522),
            "0x887A0006 (graphics device hung)"
        );
        assert_eq!(
            format_exit_code(-1_073_741_819),
            "0xC0000005 (access violation)"
        );
        assert_eq!(
            format_exit_code(-1_073_740_791),
            "0xC0000409 (abort or fast-fail)"
        );
        assert_eq!(
            format_exit_code(-1_073_741_515),
            "0xC0000135 (missing Visual C++ runtime)"
        );
        assert_eq!(
            format_exit_code(-2_147_483_645),
            "0x80000003 (game assertion or missing game files)"
        );
        assert_eq!(
            format_exit_code(-805_306_369),
            "0xCFFFFFFF (closed while not responding)"
        );
        assert_eq!(format_exit_code(1), "1");
    }

    #[test]
    fn user_stop_clears_only_the_crash_marker() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = tmp.path().join("cache");
        fs::create_dir_all(cache.join("pipelines")).unwrap();
        fs::create_dir_all(cache.join("safe-pipelines")).unwrap();
        // The exact name and place cesium.exe arms (safe_mode::marker_path).
        let marker = cache.join("safe-mode.marker");
        assert_eq!(crash_marker_path(tmp.path()), marker);
        fs::write(&marker, "cesium-safe-mode-marker=1\npath=x\nsize=1\nmodified=1\n").unwrap();
        fs::write(cache.join("pipelines").join("created-pipelines.bin"), b"keep").unwrap();
        clear_crash_marker(tmp.path());
        assert!(!marker.exists(), "a user stop must not force Safe Mode next start");
        assert!(cache.join("pipelines").join("created-pipelines.bin").exists());
        assert!(cache.join("safe-pipelines").is_dir());
        // Already gone (or never armed): not an error.
        clear_crash_marker(tmp.path());
    }

    #[test]
    fn play_log_rotation_keeps_newest_five() {
        let tmp = tempfile::tempdir().unwrap();
        let logs = tmp.path().join("logs");
        fs::create_dir_all(&logs).unwrap();

        for i in 0..8 {
            fs::write(logs.join("play.log"), format!("run {i}")).unwrap();
            let _ = prepare_play_log(tmp.path()).unwrap();
        }

        let rotated: Vec<_> = fs::read_dir(&logs)
            .unwrap()
            .flatten()
            .filter(|e| {
                let name = e.file_name();
                let s = name.to_string_lossy();
                s.starts_with("play-") && s.ends_with(".log")
            })
            .collect();
        assert_eq!(rotated.len(), MAX_ROTATED_LOGS);
    }

    #[test]
    fn resolve_runtime_paths_supports_installed_and_source_builds() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = tmp.path();
        fs::write(repo.join(".cesium-root"), b"cesium").unwrap();

        // Source-build fallback from <repo>/run finds target/release/cesium.exe.
        let run_dir = repo.join("run");
        fs::create_dir_all(&run_dir).unwrap();
        let built_exe = repo.join("target/release/cesium.exe");
        fs::create_dir_all(built_exe.parent().unwrap()).unwrap();
        fs::write(&built_exe, b"exe").unwrap();

        assert_eq!(resolve_cesium_exe(&run_dir).as_deref(), Some(built_exe.as_path()));
        assert_eq!(resolve_optional_sdk_dir(&run_dir, &built_exe, "dlss"), None);

        // Installed layout (<dir>/bin/cesium.exe) takes precedence over source build.
        let inst_exe = run_dir.join("bin/cesium.exe");
        fs::create_dir_all(inst_exe.parent().unwrap()).unwrap();
        fs::write(&inst_exe, b"installed").unwrap();
        let inst_dlss = run_dir.join("bin/dlss");
        fs::create_dir_all(&inst_dlss).unwrap();

        assert_eq!(resolve_cesium_exe(&run_dir).as_deref(), Some(inst_exe.as_path()));
        assert_eq!(
            resolve_optional_sdk_dir(&run_dir, &inst_exe, "dlss").as_deref(),
            Some(inst_dlss.as_path())
        );
    }

    #[test]
    fn launch_status_reads_matching_pid_and_ignores_stale_sessions() {
        let tmp = tempfile::tempdir().unwrap();
        let path = status_file_path(tmp.path());
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(
            &path,
            r#"{"pid":1234,"phase":"pipelines","done":500,"total":1000,"loaded":300,"skipped":50,"new":150,"shaderHits":990,"shaderMisses":10,"elapsedMs":4200,"detail":"Preparing graphics pipelines"}"#,
        )
        .unwrap();

        let matched = read_launch_status(tmp.path(), Some(1234)).unwrap();
        assert_eq!(matched.phase, "pipelines");
        assert_eq!(matched.done, 500);
        assert_eq!(matched.total, 1000);
        assert_eq!(matched.loaded, 300);
        assert_eq!(matched.shader_hits, 990);
        assert!(read_launch_status(tmp.path(), Some(9999)).is_none());

        clear_launch_status(tmp.path());
        assert!(read_launch_status(tmp.path(), None).is_none());
    }
}
