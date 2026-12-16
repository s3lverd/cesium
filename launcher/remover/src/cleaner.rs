//! Trace discovery and complete removal engine for `Remove Cesium`.
//!
//! Designed with zero external runtime dependencies so it works even when
//! Cesium, its installer, or WebView2 are damaged.

use std::collections::HashSet;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use crate::win_sys::{
    self, RegistryTarget, RunningProc, SystemLocations, is_symlink_or_junction,
    strip_win_extended_prefix,
};

#[derive(Debug, Clone, Default)]
pub struct ScanResult {
    pub install_dirs: Vec<PathBuf>,
    pub appdata_dirs: Vec<PathBuf>,
    pub shortcuts: Vec<PathBuf>,
    pub temp_items: Vec<PathBuf>,
    pub registry_targets: Vec<RegistryTarget>,
    pub processes: Vec<RunningProc>,
    pub total_bytes: u64,
    pub had_defender_exclusion: bool,
}

impl ScanResult {
    pub fn is_empty(&self) -> bool {
        self.install_dirs.is_empty()
            && self.appdata_dirs.is_empty()
            && self.shortcuts.is_empty()
            && self.temp_items.is_empty()
            && self.registry_targets.is_empty()
            && self.processes.is_empty()
    }

    pub fn summary_line(&self) -> String {
        let mut parts = Vec::new();
        let folders = self.install_dirs.len() + self.appdata_dirs.len();
        if folders > 0 {
            let size = if self.total_bytes > 0 {
                format!(" ({})", format_bytes(self.total_bytes))
            } else {
                String::new()
            };
            parts.push(format!(
                "{folders} {}{size}",
                if folders == 1 { "folder" } else { "folders" }
            ));
        }
        if !self.shortcuts.is_empty() {
            let n = self.shortcuts.len();
            parts.push(format!("{n} {}", if n == 1 { "shortcut" } else { "shortcuts" }));
        }
        if !self.registry_targets.is_empty() {
            let n = self.registry_targets.len();
            parts.push(format!(
                "{n} Windows registry {}",
                if n == 1 { "entry" } else { "entries" }
            ));
        }
        if !self.temp_items.is_empty() {
            let n = self.temp_items.len();
            parts.push(format!(
                "{n} temp {}",
                if n == 1 { "item" } else { "items" }
            ));
        }
        if !self.processes.is_empty() {
            let n = self.processes.len();
            parts.push(format!(
                "{n} running {}",
                if n == 1 { "process" } else { "processes" }
            ));
        }
        if parts.is_empty() {
            "Nothing found".to_string()
        } else {
            format!("Found: {}.", parts.join(", "))
        }
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub fn details_text(&self) -> String {
        let mut lines = Vec::new();
        if !self.processes.is_empty() {
            lines.push("Running processes to close:".to_string());
            for p in &self.processes {
                lines.push(format!("  {} (PID {})", p.name, p.pid));
            }
        }
        if !self.install_dirs.is_empty() {
            lines.push("Install folders:".to_string());
            for d in &self.install_dirs {
                lines.push(format!("  {}", d.display()));
            }
        }
        if !self.appdata_dirs.is_empty() {
            lines.push("AppData and WebView2 folders:".to_string());
            for d in &self.appdata_dirs {
                lines.push(format!("  {}", d.display()));
            }
        }
        if !self.shortcuts.is_empty() {
            lines.push("Shortcuts:".to_string());
            for s in &self.shortcuts {
                lines.push(format!("  {}", s.display()));
            }
        }
        if !self.temp_items.is_empty() {
            lines.push("Temporary files:".to_string());
            for t in &self.temp_items {
                lines.push(format!("  {}", t.display()));
            }
        }
        if !self.registry_targets.is_empty() {
            lines.push("Windows registry entries:".to_string());
            for r in &self.registry_targets {
                lines.push(format!("  {}", r.display()));
            }
        }
        lines.join("\r\n")
    }
}

impl RegistryTarget {
    pub fn display(&self) -> String {
        self.display_name()
    }
}

#[derive(Debug, Clone, Default)]
pub struct RemovalReport {
    pub stopped_processes: u32,
    pub removed_items: Vec<String>,
    pub scheduled_on_reboot: Vec<String>,
    pub errors: Vec<String>,
    pub had_defender_exclusion: bool,
    /// Set when `Remove Cesium.exe` itself sits inside one of the removed install folders.
    pub self_cleanup: Option<(PathBuf, Option<PathBuf>)>,
}

impl RemovalReport {
    pub fn is_clean(&self) -> bool {
        self.errors.is_empty() && self.scheduled_on_reboot.is_empty()
    }

    pub fn summary_text(&self) -> String {
        let mut lines = Vec::new();
        if self.is_clean() {
            lines.push(format!(
                "Removed {} {} cleanly. Your game files were not touched.",
                self.removed_items.len(),
                if self.removed_items.len() == 1 {
                    "item"
                } else {
                    "items"
                }
            ));
        } else if self.errors.is_empty() {
            lines.push(format!(
                "Removed {} items. {} locked {} will finish deleting automatically when you restart Windows.",
                self.removed_items.len(),
                self.scheduled_on_reboot.len(),
                if self.scheduled_on_reboot.len() == 1 {
                    "file"
                } else {
                    "files"
                }
            ));
        } else {
            lines.push(format!(
                "Removed {} items, but {} could not be removed. Close any programs using those files and try again.",
                self.removed_items.len(),
                self.errors.len()
            ));
        }
        if self.had_defender_exclusion {
            lines.push(String::new());
            lines.push(
                "Note: You previously added a Windows Security exclusion for Cesium's shader cache. You can remove it in Windows Security > Virus & threat protection > Exclusions."
                    .to_string(),
            );
        }
        lines.join("\r\n")
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub fn details_text(&self) -> String {
        let mut lines = Vec::new();
        if self.stopped_processes > 0 {
            lines.push(format!(
                "Closed {} running Cesium {}.",
                self.stopped_processes,
                if self.stopped_processes == 1 {
                    "process"
                } else {
                    "processes"
                }
            ));
        }
        if !self.removed_items.is_empty() {
            lines.push("Removed:".to_string());
            for item in &self.removed_items {
                lines.push(format!("  {item}"));
            }
        }
        if !self.scheduled_on_reboot.is_empty() {
            lines.push("Scheduled to delete on restart:".to_string());
            for item in &self.scheduled_on_reboot {
                lines.push(format!("  {item}"));
            }
        }
        if !self.errors.is_empty() {
            lines.push("Could not remove:".to_string());
            for err in &self.errors {
                lines.push(format!("  {err}"));
            }
        }
        lines.join("\r\n")
    }
}

pub fn format_bytes(n: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const KIB: f64 = 1024.0;
    if n as f64 >= GIB {
        let gb = n as f64 / GIB;
        if gb >= 10.0 {
            format!("{gb:.0} GB")
        } else {
            format!("{gb:.1} GB")
        }
    } else if n as f64 >= MIB {
        let mb = n as f64 / MIB;
        if mb >= 10.0 {
            format!("{mb:.0} MB")
        } else {
            format!("{mb:.1} MB")
        }
    } else if n >= 1024 {
        format!("{:.0} KB", n as f64 / KIB)
    } else {
        format!("{n} B")
    }
}

/// Lexically normalizes a path for case-insensitive comparisons (resolving `.` and `..`).
pub fn normalize_for_compare(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let unprefixed = if let Some(rest) = trimmed.strip_prefix(r"\\.\") {
        rest.to_string()
    } else {
        strip_win_extended_prefix(trimmed)
    };
    let s = unprefixed.replace('/', "\\").to_ascii_lowercase();

    let push_resolved = |segments: &str, stack: &mut Vec<String>, clamp_root: bool| {
        for seg in segments.split('\\') {
            if seg.is_empty() || seg == "." {
                continue;
            }
            if seg == ".." {
                if !stack.is_empty() {
                    stack.pop();
                } else if !clamp_root {
                    stack.push("..".to_string());
                }
                continue;
            }
            let clean = seg.trim_end_matches(['.', ' ']);
            if !clean.is_empty() {
                stack.push(clean.to_string());
            }
        }
    };

    let bytes = s.as_bytes();
    if let Some(rest) = s.strip_prefix(r"\\") {
        let mut parts = rest.split('\\').filter(|p| !p.is_empty());
        let Some(server) = parts.next() else {
            return r"\\".to_string();
        };
        let Some(share) = parts.next() else {
            return format!(r"\\{server}");
        };
        let tail: Vec<&str> = parts.collect();
        let mut stack = Vec::new();
        push_resolved(&tail.join("\\"), &mut stack, true);
        if stack.is_empty() {
            return format!(r"\\{server}\{share}");
        }
        return format!(r"\\{server}\{share}\{}", stack.join("\\"));
    }

    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        let drive = &s[..2];
        let mut stack = Vec::new();
        push_resolved(&s[2..], &mut stack, true);
        if stack.is_empty() {
            return format!(r"{drive}\");
        }
        return format!(r"{drive}\{}", stack.join("\\"));
    }

    if let Some(rest) = s.strip_prefix('\\') {
        let mut stack = Vec::new();
        push_resolved(rest, &mut stack, true);
        if stack.is_empty() {
            return r"\".to_string();
        }
        return format!(r"\{}", stack.join("\\"));
    }

    let mut stack = Vec::new();
    push_resolved(&s, &mut stack, false);
    stack.join("\\")
}

fn is_windows_drive_root(norm_lower: &str) -> bool {
    let b = norm_lower.as_bytes();
    (b.len() == 2 && b[0].is_ascii_alphabetic() && b[1] == b':')
        || (b.len() == 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && b[2] == b'\\')
}

fn is_equal_or_under(norm_path: &str, norm_base: &str) -> bool {
    let base = norm_base.trim_end_matches('\\');
    if base.is_empty() {
        return false;
    }
    let path = norm_path.trim_end_matches('\\');
    path == base || path.starts_with(&format!("{base}\\"))
}

/// Refuses drive roots, Windows/Program Files/ProgramData trees, and user
/// profile roots so cleanup can never touch system or unrelated top-level folders.
pub fn is_forbidden_folder(path: &Path) -> bool {
    let raw = path.to_string_lossy();
    let norm = normalize_for_compare(&raw);
    if norm.is_empty() || norm == "\\" || is_windows_drive_root(&norm) {
        return true;
    }

    let mut forbidden_trees = vec![
        r"c:\windows".to_string(),
        r"c:\program files".to_string(),
        r"c:\program files (x86)".to_string(),
        r"c:\programdata".to_string(),
        r"\usr".to_string(),
        r"\etc".to_string(),
        r"\bin".to_string(),
        r"\sbin".to_string(),
        r"\system".to_string(),
        r"\library".to_string(),
    ];
    for var in [
        "SystemRoot",
        "WINDIR",
        "ProgramFiles",
        "ProgramFiles(x86)",
        "ProgramW6432",
        "ProgramData",
    ] {
        if let Ok(val) = std::env::var(var)
            && !val.trim().is_empty()
        {
            forbidden_trees.push(normalize_for_compare(&val));
        }
    }
    for base in &forbidden_trees {
        if is_equal_or_under(&norm, base) {
            return true;
        }
    }

    // Exact match on user profile root or top-level Desktop/Downloads/Documents/AppData.
    for var in ["USERPROFILE", "HOME", "LOCALAPPDATA", "APPDATA"] {
        if let Ok(val) = std::env::var(var)
            && !val.trim().is_empty()
        {
            let base = normalize_for_compare(&val);
            let trimmed_base = base.trim_end_matches('\\');
            let trimmed_norm = norm.trim_end_matches('\\');
            if trimmed_norm == trimmed_base {
                return true;
            }
            if matches!(var, "USERPROFILE" | "HOME") {
                for sub in ["desktop", "downloads", "documents", "appdata"] {
                    if trimmed_norm == format!(r"{trimmed_base}\{sub}") {
                        return true;
                    }
                }
            }
            if var == "LOCALAPPDATA" && trimmed_norm == format!(r"{trimmed_base}\programs") {
                return true;
            }
        }
    }

    false
}

/// Returns true if `dir` looks like a game installation folder (contains
/// `MicrosoftGame.config` alongside a non-Cesium `.exe`). Never delete game files.
pub fn is_game_folder(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let mut has_manifest = false;
    let mut has_game_exe = false;
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            if let Some(name) = entry.file_name().to_str() {
                if name.eq_ignore_ascii_case("MicrosoftGame.config") {
                    has_manifest = true;
                } else if p
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
                    && !name.eq_ignore_ascii_case("cesium.exe")
                {
                    has_game_exe = true;
                }
            }
            if has_manifest && has_game_exe {
                return true;
            }
        }
    }
    false
}

/// Returns true when `dir` contains unmistakable Cesium installation markers.
pub fn is_verified_cesium_dir(dir: &Path) -> bool {
    if !dir.is_dir() || is_symlink_or_junction(dir) || is_forbidden_folder(dir) || is_game_folder(dir)
    {
        return false;
    }
    if dir.join(".cesium").join("install.json").is_file()
        || dir.join(".cesium").join("journal.json").is_file()
    {
        return true;
    }
    let has_launcher = dir.join("Cesium.exe").is_file();
    let has_engine = dir.join("bin").join("cesium.exe").is_file();
    let has_meta = dir.join(".cesium").is_dir();
    let has_cfg = dir.join("launcher.json").is_file();

    if has_launcher && (has_engine || has_meta || has_cfg) {
        return true;
    }
    if has_engine {
        return true;
    }
    false
}

/// Validates a user-selected folder before adding it to removal targets.
pub fn validate_extra_folder(dir: &Path) -> Result<PathBuf, String> {
    if !dir.is_dir() {
        return Err("That folder does not exist.".to_string());
    }
    if is_symlink_or_junction(dir) {
        return Err("Cannot remove a symbolic link or junction folder.".to_string());
    }
    if is_forbidden_folder(dir) {
        return Err(
            "That is a Windows or user profile folder and cannot be removed.".to_string(),
        );
    }
    if is_game_folder(dir) {
        return Err(
            "That looks like your game folder. Remove Cesium will never delete game files."
                .to_string(),
        );
    }
    if !is_verified_cesium_dir(dir) {
        return Err(
            "That folder does not contain Cesium files (no Cesium.exe, bin\\cesium.exe, or .cesium folder was found)."
                .to_string(),
        );
    }
    Ok(dir.to_path_buf())
}

fn should_skip_scan_dir(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "windows"
            | "program files"
            | "program files (x86)"
            | "programdata"
            | "$recycle.bin"
            | "system volume information"
            | "recovery"
            | "perflogs"
            | "msocache"
            | "users"
            | "appdata"
            | "node_modules"
            | ".git"
            | "target"
    ) || lower.starts_with('$')
}

fn dir_size_bounded(root: &Path, deadline: Instant, max_entries: usize) -> u64 {
    if is_symlink_or_junction(root) {
        return 0;
    }
    let Ok(meta) = fs::symlink_metadata(root) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    if !meta.is_dir() {
        return 0;
    }
    let mut total = 0u64;
    let mut visited = 0usize;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        if visited >= max_entries || Instant::now() >= deadline {
            break;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            visited += 1;
            if visited > max_entries || Instant::now() >= deadline {
                break;
            }
            let p = entry.path();
            if is_symlink_or_junction(&p) {
                continue;
            }
            let Ok(m) = fs::symlink_metadata(&p) else {
                continue;
            };
            if m.is_file() {
                total = total.saturating_add(m.len());
            } else if m.is_dir() {
                stack.push(p);
            }
        }
    }
    total
}

fn launcher_had_defender_exclusion(dir: &Path) -> bool {
    let Ok(text) = fs::read_to_string(dir.join("launcher.json")) else {
        return false;
    };
    text.contains("\"defender_excluded\": true") || text.contains("\"defender_excluded\":true")
}

fn find_cesium_temp_items(temp_dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(temp_dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let Some(name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        let is_match = (lower.starts_with("cesium-uninstall-") && lower.ends_with(".exe"))
            || lower.starts_with("cesium-pack-stage-")
            || lower.starts_with(".cesium-write-probe-");
        if is_match {
            out.push(entry.path());
        }
    }
    out.sort();
    out
}

pub fn scan_system(extra_dirs: &[PathBuf]) -> ScanResult {
    let loc = win_sys::known_locations();
    let mut result = scan_with_locations(&loc, extra_dirs);
    result.processes = win_sys::list_cesium_processes(&result.install_dirs);
    result
}

pub fn scan_with_locations(loc: &SystemLocations, extra_dirs: &[PathBuf]) -> ScanResult {
    let deadline = Instant::now() + Duration::from_millis(1200);
    let mut seen_dirs = HashSet::new();
    let mut install_dirs = Vec::new();

    let mut try_add_install = |cand: &Path, require_verified: bool| {
        if is_symlink_or_junction(cand) || is_forbidden_folder(cand) || is_game_folder(cand) {
            return;
        }
        if !cand.is_dir() {
            return;
        }
        if require_verified && !is_verified_cesium_dir(cand) {
            return;
        }
        let canon = fs::canonicalize(cand).unwrap_or_else(|_| cand.to_path_buf());
        let key = normalize_for_compare(&canon.to_string_lossy());
        if seen_dirs.insert(key) {
            install_dirs.push(cand.to_path_buf());
        }
    };

    // 1. Registered install directories (allow even if half-deleted as long as
    //    the folder still exists and is safe/non-system/non-game).
    for reg_dir in &loc.registered_install_dirs {
        try_add_install(reg_dir, false);
    }

    // 2. Default install directory (%LOCALAPPDATA%\Programs\Cesium).
    if let Some(def) = &loc.default_install_dir {
        try_add_install(def, true);
    }

    // 3. Explicit extra folders provided by user.
    for extra in extra_dirs {
        try_add_install(extra, true);
    }

    // 4. Bounded scan of Desktop, Downloads, Documents, and fixed drives (depth <= 2)
    //    for portable / legacy / unregistered installs.
    for root in &loc.scan_roots {
        if Instant::now() >= deadline {
            break;
        }
        if !root.is_dir() || is_symlink_or_junction(root) {
            continue;
        }
        let Ok(d1_entries) = fs::read_dir(root) else {
            continue;
        };
        let mut d1_dirs = Vec::new();
        for entry in d1_entries.flatten() {
            if Instant::now() >= deadline {
                break;
            }
            let p = entry.path();
            if is_symlink_or_junction(&p) {
                continue;
            }
            let Some(name) = entry.file_name().to_str().map(str::to_string) else {
                continue;
            };
            if should_skip_scan_dir(&name) {
                continue;
            }
            if fs::symlink_metadata(&p).is_ok_and(|m| m.is_dir()) {
                if is_verified_cesium_dir(&p) {
                    try_add_install(&p, true);
                } else {
                    d1_dirs.push(p);
                }
            }
        }
        for d1 in d1_dirs {
            if Instant::now() >= deadline {
                break;
            }
            let Ok(d2_entries) = fs::read_dir(&d1) else {
                continue;
            };
            for entry in d2_entries.flatten() {
                if Instant::now() >= deadline {
                    break;
                }
                let p = entry.path();
                if is_symlink_or_junction(&p) {
                    continue;
                }
                let Some(name) = entry.file_name().to_str().map(str::to_string) else {
                    continue;
                };
                if should_skip_scan_dir(&name) {
                    continue;
                }
                if fs::symlink_metadata(&p).is_ok_and(|m| m.is_dir()) && is_verified_cesium_dir(&p)
                {
                    try_add_install(&p, true);
                }
            }
        }
    }

    // 5. AppData and WebView2 directories.
    let mut appdata_dirs = Vec::new();
    let mut seen_appdata = HashSet::new();
    for d in &loc.appdata_dirs {
        if d.exists() && !is_forbidden_folder(d) {
            let key = normalize_for_compare(&d.to_string_lossy());
            if !seen_dirs.contains(&key) && seen_appdata.insert(key) {
                appdata_dirs.push(d.clone());
            }
        }
    }

    // 6. Shortcuts.
    let mut shortcuts = Vec::new();
    let mut seen_shortcuts = HashSet::new();
    for s in &loc.shortcut_paths {
        if fs::symlink_metadata(s).is_ok() {
            let key = normalize_for_compare(&s.to_string_lossy());
            if seen_shortcuts.insert(key) {
                shortcuts.push(s.clone());
            }
        }
    }

    // 7. Temporary Cesium files.
    let temp_items = find_cesium_temp_items(&loc.temp_dir);

    // 8. Check for Defender exclusion note and compute bounded total disk size.
    let had_defender_exclusion = install_dirs
        .iter()
        .any(|d| launcher_had_defender_exclusion(d));
    let size_deadline = Instant::now() + Duration::from_millis(600);
    let mut total_bytes = 0u64;
    for d in install_dirs.iter().chain(appdata_dirs.iter()) {
        total_bytes = total_bytes.saturating_add(dir_size_bounded(d, size_deadline, 40_000));
    }
    for item in temp_items.iter().chain(shortcuts.iter()) {
        if let Ok(m) = fs::symlink_metadata(item)
            && m.is_file()
        {
            total_bytes = total_bytes.saturating_add(m.len());
        }
    }

    ScanResult {
        install_dirs,
        appdata_dirs,
        shortcuts,
        temp_items,
        registry_targets: loc.registry_targets.clone(),
        processes: Vec::new(),
        total_bytes,
        had_defender_exclusion,
    }
}

fn is_transient_fs_error(err: &io::Error) -> bool {
    if matches!(err.raw_os_error(), Some(5 | 32 | 33 | 145)) {
        return true;
    }
    #[cfg(windows)]
    {
        err.kind() == io::ErrorKind::PermissionDenied
    }
    #[cfg(not(windows))]
    {
        false
    }
}

fn retry_io<T, F>(mut op: F) -> io::Result<T>
where
    F: FnMut() -> io::Result<T>,
{
    const DELAYS_MS: &[u64] = &[25, 50, 100, 200, 400, 600];
    let mut attempt = 0usize;
    loop {
        match op() {
            Ok(v) => return Ok(v),
            Err(e) if is_transient_fs_error(&e) && attempt < DELAYS_MS.len() => {
                thread::sleep(Duration::from_millis(DELAYS_MS[attempt]));
                attempt += 1;
            }
            Err(e) => return Err(e),
        }
    }
}

fn clear_readonly_file(path: &Path) {
    if is_symlink_or_junction(path) {
        return;
    }
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.is_file()
    {
        let mut perms = meta.permissions();
        if perms.readonly() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                perms.set_mode(perms.mode() | 0o200);
            }
            #[cfg(not(unix))]
            {
                perms.set_readonly(false);
            }
            let _ = fs::set_permissions(path, perms);
        }
    }
}

/// Removes a path tree without ever following symlinks or NTFS junctions.
/// Skips `skip_self` if this executable happens to sit inside the target tree.
/// Returns `(had_skipped_self, failed_paths)`.
fn remove_tree_safe(
    path: &Path,
    skip_self: Option<&Path>,
    failed: &mut Vec<(PathBuf, io::Error)>,
) -> bool {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return false,
        Err(e) => {
            failed.push((path.to_path_buf(), e));
            return false;
        }
    };

    if let Some(self_path) = skip_self {
        let p_norm = normalize_for_compare(&path.to_string_lossy());
        let s_norm = normalize_for_compare(&self_path.to_string_lossy());
        if p_norm == s_norm {
            return true;
        }
    }

    if meta.file_type().is_symlink() || is_symlink_or_junction(path) {
        let res = if meta.is_dir() {
            retry_io(|| fs::remove_dir(path)).or_else(|_| retry_io(|| fs::remove_file(path)))
        } else {
            retry_io(|| fs::remove_file(path))
        };
        if let Err(e) = res
            && e.kind() != io::ErrorKind::NotFound
        {
            failed.push((path.to_path_buf(), e));
        }
        return false;
    }

    if meta.is_dir() {
        let mut skipped_inside = false;
        match fs::read_dir(path) {
            Ok(entries) => {
                for entry in entries.flatten() {
                    if remove_tree_safe(&entry.path(), skip_self, failed) {
                        skipped_inside = true;
                    }
                }
            }
            Err(e) => {
                failed.push((path.to_path_buf(), e));
                return false;
            }
        }
        if skipped_inside {
            return true;
        }
        if let Err(e) = retry_io(|| fs::remove_dir(path))
            && e.kind() != io::ErrorKind::NotFound
        {
            failed.push((path.to_path_buf(), e));
        }
        false
    } else {
        clear_readonly_file(path);
        if let Err(e) = retry_io(|| fs::remove_file(path))
            && e.kind() != io::ErrorKind::NotFound
        {
            failed.push((path.to_path_buf(), e));
        }
        false
    }
}

pub fn remove_traces(
    scan: &ScanResult,
    self_exe: Option<&Path>,
    skip_system_registry: bool,
    on_progress: &dyn Fn(u8, &str),
) -> RemovalReport {
    let mut report = RemovalReport {
        had_defender_exclusion: scan.had_defender_exclusion,
        ..Default::default()
    };

    // 1. Stop running Cesium processes.
    on_progress(5, "Closing running Cesium apps...");
    if !scan.processes.is_empty() && !skip_system_registry {
        report.stopped_processes = win_sys::stop_processes(&scan.processes, &scan.install_dirs);
    }

    // 2. Remove install directories.
    on_progress(15, "Removing Cesium install folders...");
    let total_installs = scan.install_dirs.len().max(1);
    for (idx, dir) in scan.install_dirs.iter().enumerate() {
        if is_forbidden_folder(dir) || is_game_folder(dir) {
            report.errors.push(format!(
                "Skipped protected folder: {}",
                dir.display()
            ));
            continue;
        }
        let mut failed = Vec::new();
        let skipped_self = remove_tree_safe(dir, self_exe, &mut failed);
        if skipped_self && let Some(exe) = self_exe {
            report.self_cleanup = Some((exe.to_path_buf(), Some(dir.clone())));
        }
        record_removal_outcome(dir, failed, &mut report, skip_system_registry);
        let pct = 15 + (((idx + 1) * 50) / total_installs) as u8;
        on_progress(pct.min(65), "Removing Cesium install folders...");
    }

    // 3. Remove AppData and WebView2 directories.
    on_progress(68, "Removing AppData and WebView2 caches...");
    for dir in &scan.appdata_dirs {
        if is_forbidden_folder(dir) {
            continue;
        }
        let mut failed = Vec::new();
        remove_tree_safe(dir, self_exe, &mut failed);
        record_removal_outcome(dir, failed, &mut report, skip_system_registry);
    }

    // 4. Remove shortcuts and temp files.
    on_progress(82, "Removing shortcuts and temporary files...");
    for item in scan.shortcuts.iter().chain(scan.temp_items.iter()) {
        if is_forbidden_folder(item) {
            continue;
        }
        let mut failed = Vec::new();
        remove_tree_safe(item, self_exe, &mut failed);
        record_removal_outcome(item, failed, &mut report, skip_system_registry);
    }

    // 5. Remove Windows registry entries.
    on_progress(92, "Removing Windows registration...");
    if !skip_system_registry {
        for reg in &scan.registry_targets {
            match win_sys::delete_registry_target(reg) {
                Ok(()) => report.removed_items.push(reg.display_name()),
                Err(e) => report.errors.push(e),
            }
        }
    }

    on_progress(100, "Done");
    report
}

fn record_removal_outcome(
    root: &Path,
    failed: Vec<(PathBuf, io::Error)>,
    report: &mut RemovalReport,
    skip_reboot_schedule: bool,
) {
    if failed.is_empty() {
        report.removed_items.push(root.display().to_string());
        return;
    }
    let mut had_unscheduled = false;
    for (p, err) in failed {
        if !skip_reboot_schedule && win_sys::schedule_delete_on_reboot(&p) {
            report.scheduled_on_reboot.push(p.display().to_string());
        } else {
            had_unscheduled = true;
            report
                .errors
                .push(format!("{} ({err})", p.display()));
        }
    }
    if !had_unscheduled {
        report.removed_items.push(format!(
            "{} (locked files scheduled on restart)",
            root.display()
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn touch(path: &Path, data: &[u8]) {
        if let Some(p) = path.parent() {
            fs::create_dir_all(p).unwrap();
        }
        fs::write(path, data).unwrap();
    }

    #[test]
    fn scans_and_completely_removes_all_cesium_traces() {
        let tmp = TempDir::new().unwrap();
        let install = tmp.path().join("Programs").join("Cesium");
        let portable = tmp.path().join("Drives").join("Games").join("CesiumOld");
        let appdata = tmp.path().join("LocalAppData").join("cesium");
        let webview = tmp.path().join("LocalAppData").join("dev.s3lverd.cesium");
        let desktop_lnk = tmp.path().join("Desktop").join("Cesium.lnk");
        let start_lnk = tmp.path().join("StartMenu").join("Cesium.lnk");
        let temp_dir = tmp.path().join("Temp");

        // Primary registered install with saves, cache, mods, logs, launcher.json (defender_excluded).
        touch(&install.join(".cesium/install.json"), br#"{"build":{"version":"1.0"}}"#);
        touch(&install.join("Cesium.exe"), b"launcher");
        touch(&install.join("bin/cesium.exe"), b"engine");
        touch(&install.join("data/save.bin"), b"save-data");
        touch(&install.join("cache/shaders/a.dxil"), b"shader");
        touch(&install.join("mods/mod.asi"), b"mod");
        touch(&install.join("launcher.json"), br#"{"defender_excluded": true}"#);

        // Make a file read-only to confirm cleanup still removes it cleanly.
        let ro_file = install.join("bin/readonly.dll");
        touch(&ro_file, b"dll");
        let mut perms = fs::metadata(&ro_file).unwrap().permissions();
        perms.set_readonly(true);
        fs::set_permissions(&ro_file, perms).unwrap();

        // Unregistered legacy/portable install discovered via bounded drive scan.
        touch(&portable.join("bin/cesium.exe"), b"legacy-engine");
        touch(&portable.join("data/old-save.bin"), b"old-save");

        // Unrelated game folder (must NEVER be touched even though it is inside scan_roots!).
        let game = tmp.path().join("Drives").join("Games").join("MyXboxGame");
        touch(&game.join("MicrosoftGame.config"), b"<Game/>");
        touch(&game.join("game.exe"), b"game-binary");

        // AppData, WebView2, shortcuts, temp files (plus an unrelated temp file that must stay!).
        touch(&appdata.join("nv-dxcache/cache.nvph"), b"nv");
        touch(&webview.join("EBWebView/Default/Cache"), b"wv");
        touch(&desktop_lnk, b"lnk");
        touch(&start_lnk, b"lnk");
        touch(&temp_dir.join("cesium-uninstall-999.exe"), b"uninst");
        touch(&temp_dir.join("unrelated.tmp"), b"keep-me");

        let loc = SystemLocations {
            registered_install_dirs: vec![install.clone()],
            default_install_dir: Some(install.clone()),
            scan_roots: vec![tmp.path().join("Drives")],
            appdata_dirs: vec![appdata.clone(), webview.clone()],
            shortcut_paths: vec![desktop_lnk.clone(), start_lnk.clone()],
            temp_dir: temp_dir.clone(),
            registry_targets: vec![RegistryTarget::HkcuKey(r"Software\Cesium".into())],
        };

        let scan = scan_with_locations(&loc, &[]);
        assert_eq!(scan.install_dirs.len(), 2, "must find both registered and portable installs");
        assert_eq!(scan.appdata_dirs.len(), 2);
        assert_eq!(scan.shortcuts.len(), 2);
        assert_eq!(scan.temp_items.len(), 1);
        assert!(scan.had_defender_exclusion);
        assert!(scan.total_bytes > 0);

        let report = remove_traces(&scan, None, true, &|_, _| {});
        assert!(report.is_clean(), "unexpected errors: {:?}", report.errors);
        assert!(!install.exists(), "install dir must be completely gone");
        assert!(!portable.exists(), "portable install dir must be completely gone");
        assert!(!appdata.exists(), "AppData\\cesium must be gone");
        assert!(!webview.exists(), "WebView2 data dir must be gone");
        assert!(!desktop_lnk.exists(), "desktop shortcut must be gone");
        assert!(!start_lnk.exists(), "start menu shortcut must be gone");
        assert!(!temp_dir.join("cesium-uninstall-999.exe").exists());

        // Game folder and unrelated temp file must be 100% untouched.
        assert!(game.join("MicrosoftGame.config").is_file());
        assert!(game.join("game.exe").is_file());
        assert!(temp_dir.join("unrelated.tmp").is_file());
    }

    #[test]
    fn refuses_system_folders_game_folders_and_non_cesium_dirs() {
        let tmp = TempDir::new().unwrap();
        assert!(is_forbidden_folder(Path::new(r"C:\")));
        assert!(is_forbidden_folder(Path::new(r"C:\Windows")));
        assert!(is_forbidden_folder(Path::new(r"C:\Temp\..\Windows\System32")));
        assert!(is_forbidden_folder(Path::new(r"C:\Program Files\Cesium")));

        let game = tmp.path().join("XboxGame");
        touch(&game.join("MicrosoftGame.config"), b"<Game/>");
        touch(&game.join("title.exe"), b"exe");
        touch(&game.join("bin/cesium.exe"), b"even-with-marker");
        assert!(is_game_folder(&game));
        assert!(validate_extra_folder(&game).is_err());

        let random = tmp.path().join("RandomUserFolder");
        touch(&random.join("notes.txt"), b"hello");
        assert!(validate_extra_folder(&random).is_err());

        let valid = tmp.path().join("MyCesium");
        touch(&valid.join("bin/cesium.exe"), b"engine");
        assert!(validate_extra_folder(&valid).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn never_follows_symlinks_into_outside_folders() {
        let tmp = TempDir::new().unwrap();
        let outside = tmp.path().join("ImportantUserFiles");
        touch(&outside.join("secret.txt"), b"do-not-delete");

        let install = tmp.path().join("Cesium");
        touch(&install.join(".cesium/install.json"), b"{}");
        touch(&install.join("Cesium.exe"), b"launcher");
        std::os::unix::fs::symlink(&outside, install.join("linked_dir")).unwrap();

        let loc = SystemLocations {
            registered_install_dirs: vec![install.clone()],
            temp_dir: tmp.path().join("empty-temp"),
            ..Default::default()
        };
        let scan = scan_with_locations(&loc, &[]);
        let report = remove_traces(&scan, None, true, &|_, _| {});
        assert!(report.is_clean(), "errors: {:?}", report.errors);
        assert!(!install.exists());
        assert!(
            outside.join("secret.txt").is_file(),
            "symlink target outside Cesium must NEVER be deleted"
        );
    }

    #[test]
    fn self_exe_inside_install_dir_is_scheduled_for_self_cleanup() {
        let tmp = TempDir::new().unwrap();
        let install = tmp.path().join("Cesium");
        let self_exe = install.join("Remove Cesium.exe");
        touch(&install.join(".cesium/install.json"), b"{}");
        touch(&install.join("Cesium.exe"), b"launcher");
        touch(&self_exe, b"remover");

        let loc = SystemLocations {
            registered_install_dirs: vec![install.clone()],
            temp_dir: tmp.path().join("empty-temp"),
            ..Default::default()
        };
        let scan = scan_with_locations(&loc, &[]);
        let report = remove_traces(&scan, Some(&self_exe), true, &|_, _| {});
        assert!(report.is_clean(), "errors: {:?}", report.errors);
        assert!(!install.join("Cesium.exe").exists());
        assert!(self_exe.is_file(), "running remover exe is skipped in-process");
        assert_eq!(
            report.self_cleanup,
            Some((self_exe, Some(install))),
            "must record self_cleanup so exit handler deletes exe and folder"
        );
    }
}
