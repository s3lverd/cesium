use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use cesium_launcher_api::{DirCheck, LegacyInstall, Problem, UserDataSize};

use crate::install::read_install_manifest;
use crate::payload::{
    CLEAN_REPLACE_DIRS, Payload, clean_replace_dir_for, join_rel, sanitize_relative_path,
};
use crate::platform;

pub const ONE_GIB: u64 = 1024 * 1024 * 1024;
pub const TEN_GIB: u64 = 10 * ONE_GIB;
pub const MAX_INSTALL_PATH_CHARS: usize = 200;

static PROBE_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(crate) fn problem(code: &str, message: impl Into<String>) -> Problem {
    Problem {
        code: code.to_string(),
        message: message.into(),
    }
}

pub fn is_existing_install(dir: &Path) -> bool {
    dir.join(".cesium").join("install.json").is_file()
}

pub fn is_legacy_install(dir: &Path) -> bool {
    !is_existing_install(dir) && dir.join("bin").join("cesium.exe").is_file()
}

/// Sums file sizes under `root` without following symlinks or junctions.
pub fn dir_size_no_follow(root: &Path) -> u64 {
    dir_size_bounded(root, None, usize::MAX)
}

/// Sums file sizes under `root` without following symlinks or junctions,
/// stopping early if `deadline` is reached or `max_entries` entries are visited.
pub fn dir_size_bounded(root: &Path, deadline: Option<Instant>, max_entries: usize) -> u64 {
    if !root.exists() || platform::is_symlink_or_junction(root) {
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
        if visited >= max_entries {
            break;
        }
        if let Some(limit) = deadline
            && Instant::now() >= limit
        {
            break;
        }
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            visited += 1;
            if visited > max_entries {
                break;
            }
            let path = entry.path();
            if platform::is_symlink_or_junction(&path) {
                continue;
            }
            let Ok(m) = fs::symlink_metadata(&path) else {
                continue;
            };
            if m.is_file() {
                total = total.saturating_add(m.len());
            } else if m.is_dir() {
                stack.push(path);
            }
        }
    }
    total
}

pub fn user_data_size(dir: &Path) -> UserDataSize {
    let saves_bytes = dir_size_no_follow(&dir.join("data"));
    let cache_bytes = dir_size_no_follow(&dir.join("cache"));
    let other_bytes = dir_size_no_follow(&dir.join("logs"))
        .saturating_add(dir_size_no_follow(&dir.join("mods")));
    UserDataSize {
        saves_bytes,
        cache_bytes,
        other_bytes,
    }
}

fn read_game_dir_txt(dir: &Path) -> Option<String> {
    let text = fs::read_to_string(dir.join("game-dir.txt")).ok()?;
    let line = text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#'))?;
    Some(line.to_string())
}

fn build_legacy_info(dir: &Path, deadline: Instant) -> LegacyInstall {
    // Bound data+cache walk so even huge caches never blow the startup budget.
    let walk_deadline = deadline.min(Instant::now() + Duration::from_millis(300));
    let data = dir_size_bounded(&dir.join("data"), Some(walk_deadline), 50_000);
    let cache = dir_size_bounded(&dir.join("cache"), Some(walk_deadline), 50_000);
    LegacyInstall {
        dir: dir.display().to_string(),
        game_dir: read_game_dir_txt(dir),
        data_bytes: data.saturating_add(cache),
    }
}

fn should_skip_scan_dir_name(name: &str) -> bool {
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

/// Bounded (< 1.5 s total) search for an old .bat-launcher folder.
pub fn find_legacy(exe_path: Option<&Path>) -> Option<LegacyInstall> {
    let deadline = Instant::now() + Duration::from_millis(1200);

    // 1. Setup exe's own folder and its parent.
    let mut direct = Vec::new();
    if let Some(exe) = exe_path
        && let Some(dir) = exe.parent()
    {
        direct.push(dir.to_path_buf());
        if let Some(parent) = dir.parent() {
            direct.push(parent.to_path_buf());
        }
    }

    // 2. Desktop, Downloads, Documents; then 3. each fixed drive root at depth <= 2.
    let mut roots = platform::user_search_folders();
    roots.extend(platform::fixed_drive_roots());

    find_legacy_in_roots(&direct, &roots, deadline)
}

pub(crate) fn find_legacy_in_roots(
    direct_candidates: &[PathBuf],
    search_roots: &[PathBuf],
    deadline: Instant,
) -> Option<LegacyInstall> {
    let mut seen = HashSet::new();

    for cand in direct_candidates {
        if Instant::now() >= deadline {
            return None;
        }
        let key = cand.to_string_lossy().to_ascii_lowercase();
        if !seen.insert(key) {
            continue;
        }
        if is_legacy_install(cand) {
            return Some(build_legacy_info(cand, deadline));
        }
    }

    for root in search_roots {
        if Instant::now() >= deadline {
            return None;
        }
        if !root.is_dir() || platform::is_symlink_or_junction(root) {
            continue;
        }

        // Depth 1: immediate children of root (e.g. D:\Cesium)
        let Ok(d1_entries) = fs::read_dir(root) else {
            continue;
        };
        let mut depth1_dirs = Vec::new();
        for entry in d1_entries.flatten() {
            if Instant::now() >= deadline {
                return None;
            }
            let path = entry.path();
            if platform::is_symlink_or_junction(&path) {
                continue;
            }
            let Some(name) = entry.file_name().to_str().map(str::to_string) else {
                continue;
            };
            if should_skip_scan_dir_name(&name) {
                continue;
            }
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if !meta.is_dir() {
                continue;
            }

            let key = path.to_string_lossy().to_ascii_lowercase();
            if seen.insert(key) && is_legacy_install(&path) {
                return Some(build_legacy_info(&path, deadline));
            }
            depth1_dirs.push(path);
        }

        // Depth 2: children of depth-1 dirs (e.g. D:\Games\Cesium)
        for d1 in depth1_dirs {
            if Instant::now() >= deadline {
                return None;
            }
            let Ok(d2_entries) = fs::read_dir(&d1) else {
                continue;
            };
            for entry in d2_entries.flatten() {
                if Instant::now() >= deadline {
                    return None;
                }
                let path = entry.path();
                if platform::is_symlink_or_junction(&path) {
                    continue;
                }
                let Some(name) = entry.file_name().to_str().map(str::to_string) else {
                    continue;
                };
                if should_skip_scan_dir_name(&name) {
                    continue;
                }
                let Ok(meta) = fs::symlink_metadata(&path) else {
                    continue;
                };
                if !meta.is_dir() {
                    continue;
                }
                let key = path.to_string_lossy().to_ascii_lowercase();
                if seen.insert(key) && is_legacy_install(&path) {
                    return Some(build_legacy_info(&path, deadline));
                }
            }
        }
    }

    None
}

pub fn is_unc_path(raw: &str) -> bool {
    raw.starts_with(r"\\") && !raw.starts_with(r"\\?\") && !raw.starts_with(r"\\.\")
}

pub fn is_windows_drive_abs(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/')
}

pub fn is_path_absolute(raw: &str) -> bool {
    if raw.is_empty() {
        return false;
    }
    if is_unc_path(raw) || is_windows_drive_abs(raw) {
        return true;
    }
    Path::new(raw).is_absolute()
}

/// Lexically normalizes a path string for case-insensitive Windows-style comparisons:
/// strips `\\?\` / `\\?\UNC\` / `\\.\`, converts `/` to `\`, collapses repeated
/// separators, resolves `.` and `..` without touching the filesystem, and trims
/// Win32-ignored trailing dots and spaces per segment.
fn normalize_for_compare(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let unprefixed = if let Some(rest) = trimmed.strip_prefix(r"\\.\") {
        rest.to_string()
    } else {
        platform::strip_win_extended_prefix(trimmed)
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
    // UNC path: \\server\share\...
    if let Some(rest) = s.strip_prefix(r"\\") {
        let mut raw_parts = rest.split('\\').filter(|p| !p.is_empty());
        let Some(server) = raw_parts.next() else {
            return r"\\".to_string();
        };
        let Some(share) = raw_parts.next() else {
            return format!(r"\\{server}");
        };
        let tail: Vec<&str> = raw_parts.collect();
        let mut stack = Vec::new();
        push_resolved(&tail.join("\\"), &mut stack, true);
        if stack.is_empty() {
            return format!(r"\\{server}\{share}");
        }
        return format!(r"\\{server}\{share}\{}", stack.join("\\"));
    }

    // Windows drive path: c: or c:\...
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        let drive = &s[..2];
        let mut stack = Vec::new();
        push_resolved(&s[2..], &mut stack, true);
        if stack.is_empty() {
            return format!(r"{drive}\");
        }
        return format!(r"{drive}\{}", stack.join("\\"));
    }

    // Rooted Unix / drive-relative leading backslash.
    if let Some(rest) = s.strip_prefix('\\') {
        let mut stack = Vec::new();
        push_resolved(rest, &mut stack, true);
        if stack.is_empty() {
            return r"\".to_string();
        }
        return format!(r"\{}", stack.join("\\"));
    }

    // Relative path.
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

pub fn is_system_folder(raw: &str) -> bool {
    let norm = normalize_for_compare(raw);
    if norm.is_empty() || norm == "\\" || is_windows_drive_root(&norm) {
        return true;
    }

    // Standard Windows system directories (check both canonical C:\ paths and env vars).
    let mut forbidden_trees = vec![
        r"c:\windows".to_string(),
        r"c:\program files".to_string(),
        r"c:\program files (x86)".to_string(),
        r"c:\programdata".to_string(),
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

    // The user profile root itself (exact match only; subdirectories are allowed).
    for var in ["USERPROFILE", "HOME"] {
        if let Ok(val) = std::env::var(var)
            && !val.trim().is_empty()
        {
            let profile = normalize_for_compare(&val);
            if norm.trim_end_matches('\\') == profile.trim_end_matches('\\') {
                return true;
            }
        }
    }

    false
}

pub fn is_under_onedrive(raw: &str) -> bool {
    let norm = normalize_for_compare(raw);
    for var in ["OneDrive", "OneDriveConsumer", "OneDriveCommercial"] {
        if let Ok(val) = std::env::var(var)
            && !val.trim().is_empty()
            && is_equal_or_under(&norm, &normalize_for_compare(&val))
        {
            return true;
        }
    }
    for seg in norm.split('\\') {
        if seg == "onedrive" || seg.starts_with("onedrive - ") {
            return true;
        }
    }
    false
}

fn has_game_exe(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let mut has_manifest = false;
    let mut has_exe = false;
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            if let Some(name) = entry.file_name().to_str() {
                if name.eq_ignore_ascii_case("MicrosoftGame.config") {
                    has_manifest = true;
                } else if path
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
                    && !name.eq_ignore_ascii_case("cesium.exe")
                {
                    has_exe = true;
                }
            }
            if has_manifest && has_exe {
                return true;
            }
        }
    }
    false
}

fn dir_is_non_empty(dir: &Path) -> bool {
    fs::read_dir(dir)
        .ok()
        .and_then(|mut it| it.next())
        .is_some()
}

pub(crate) fn nearest_existing_ancestor(path: &Path) -> Option<PathBuf> {
    let mut cur = Some(path);
    while let Some(p) = cur {
        if p.exists() {
            return if p.is_dir() {
                Some(p.to_path_buf())
            } else {
                p.parent().map(Path::to_path_buf)
            };
        }
        cur = p.parent();
    }
    None
}

fn probe_writable(ancestor: &Path) -> bool {
    let n = PROBE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let probe = ancestor.join(format!(
        ".cesium-write-probe-{}-{n}.tmp",
        std::process::id()
    ));
    match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
    {
        Ok(file) => {
            drop(file);
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

fn drive_label(raw: &str) -> String {
    let b = raw.as_bytes();
    if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
        format!("{}:", (b[0] as char).to_ascii_uppercase())
    } else {
        "this drive".to_string()
    }
}

pub(crate) fn format_gb_ceil(bytes: u64) -> String {
    let gb = bytes as f64 / ONE_GIB as f64;
    let rounded = (gb * 10.0).ceil() / 10.0;
    format!("{:.1} GB", rounded.max(0.1))
}

/// Computes how many existing bytes at `target` will be replaced by an update.
fn replaceable_bytes(payload: &Payload, target: &Path) -> u64 {
    if !target.is_dir() {
        return 0;
    }
    let mut total = 0u64;

    if let Ok(meta) = fs::symlink_metadata(target.join("Cesium.exe"))
        && meta.is_file()
    {
        total = total.saturating_add(meta.len());
    }

    for cr in CLEAN_REPLACE_DIRS {
        total = total.saturating_add(dir_size_no_follow(&join_rel(target, cr)));
    }

    if let Some(old) = read_install_manifest(target) {
        for rel in &old.files {
            let Ok(norm) = sanitize_relative_path(rel) else {
                continue;
            };
            if clean_replace_dir_for(&norm).is_some() {
                continue;
            }
            let p = join_rel(target, &norm);
            if let Ok(meta) = fs::symlink_metadata(&p)
                && meta.is_file()
            {
                total = total.saturating_add(meta.len());
            }
        }
    } else if is_legacy_install(target) {
        for f in &payload.manifest.files {
            if clean_replace_dir_for(&f.path).is_some() {
                continue;
            }
            let p = join_rel(target, &f.path);
            if let Ok(meta) = fs::symlink_metadata(&p)
                && meta.is_file()
            {
                total = total.saturating_add(meta.len());
            }
        }
    }

    total
}

pub fn check_dir(payload: &Payload, dir: &str) -> DirCheck {
    check_dir_with_free_override(payload, dir, None)
}

pub(crate) fn check_dir_with_free_override(
    payload: &Payload,
    dir: &str,
    free_override: Option<u64>,
) -> DirCheck {
    let trimmed = dir.trim();
    let payload_size = payload.info().size_bytes;
    let mut warnings = Vec::new();

    let make_err = |resolved: String, free: u64, needed: u64, err: Problem, warnings: Vec<Problem>| {
        DirCheck {
            resolved_dir: resolved,
            free_bytes: free,
            needed_bytes: needed,
            error: Some(err),
            warnings,
        }
    };

    if !is_path_absolute(trimmed) {
        return make_err(
            trimmed.to_string(),
            0,
            payload_size,
            problem(
                "not_absolute",
                "Enter a full folder path, including the drive letter.",
            ),
            warnings,
        );
    }

    if is_unc_path(trimmed) {
        warnings.push(problem(
            "network_path",
            "This folder is on a network location. Installing on a local drive is faster and more reliable.",
        ));
    }

    let chosen_path = PathBuf::from(trimmed);

    if platform::is_symlink_or_junction(&chosen_path) {
        return make_err(
            trimmed.to_string(),
            0,
            payload_size,
            problem(
                "symlink_not_allowed",
                "Cesium cannot install into a symbolic link or junction folder. Pick a regular folder instead.",
            ),
            warnings,
        );
    }

    if chosen_path.is_file() {
        return make_err(
            trimmed.to_string(),
            0,
            payload_size,
            problem("is_file", "That path points to a file. Pick a folder instead."),
            warnings,
        );
    }

    if is_system_folder(trimmed) {
        return make_err(
            trimmed.to_string(),
            0,
            payload_size,
            problem(
                "system_folder",
                "Cesium cannot be installed directly in a system folder or drive root. Pick a subfolder such as your Programs folder or a games folder.",
            ),
            warnings,
        );
    }

    if has_game_exe(&chosen_path) {
        return make_err(
            trimmed.to_string(),
            0,
            payload_size,
            problem(
                "inside_game_folder",
                "That is the game folder. Install Cesium in its own folder and point it to the game folder after setup finishes.",
            ),
            warnings,
        );
    }

    // Apply resolved_dir rule: if chosen folder exists, is non-empty, is not
    // already named Cesium, and is not an existing/interrupted Cesium
    // install or legacy folder, use <chosen>\Cesium.
    let already_named_cesium = chosen_path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case("Cesium"));
    let has_interrupted_install =
        fs::symlink_metadata(chosen_path.join(".cesium").join("journal.json")).is_ok();
    let resolved_path = if chosen_path.is_dir()
        && dir_is_non_empty(&chosen_path)
        && !already_named_cesium
        && !is_existing_install(&chosen_path)
        && !is_legacy_install(&chosen_path)
        && !has_interrupted_install
    {
        chosen_path.join("Cesium")
    } else {
        chosen_path
    };
    let resolved_str = resolved_path.display().to_string();

    if platform::is_symlink_or_junction(&resolved_path) {
        return make_err(
            resolved_str,
            0,
            payload_size,
            problem(
                "symlink_not_allowed",
                "Cesium cannot install into a symbolic link or junction folder. Pick a regular folder instead.",
            ),
            warnings,
        );
    }

    if resolved_path.is_file() {
        return make_err(
            resolved_str,
            0,
            payload_size,
            problem(
                "is_file",
                "A file named Cesium already exists in that folder. Pick another folder or rename that file.",
            ),
            warnings,
        );
    }

    if is_system_folder(&resolved_str) {
        return make_err(
            resolved_str,
            0,
            payload_size,
            problem(
                "system_folder",
                "Cesium cannot be installed in a system folder. Pick a folder under your user account or on a games drive.",
            ),
            warnings,
        );
    }

    if has_game_exe(&resolved_path) {
        return make_err(
            resolved_str,
            0,
            payload_size,
            problem(
                "inside_game_folder",
                "That folder contains the game files. Install Cesium in a separate folder.",
            ),
            warnings,
        );
    }

    if resolved_str.chars().count() > MAX_INSTALL_PATH_CHARS {
        return make_err(
            resolved_str,
            0,
            payload_size,
            problem(
                "path_too_long",
                "This folder path is too long. Choose a shorter path under 200 characters.",
            ),
            warnings,
        );
    }

    if is_under_onedrive(&resolved_str) {
        warnings.push(problem(
            "onedrive",
            "This folder is inside OneDrive. Syncing thousands of shader cache files can slow down the game, so a local folder outside OneDrive works better.",
        ));
    }

    let replaced = replaceable_bytes(payload, &resolved_path);
    let net_needed_bytes = payload_size.saturating_sub(replaced);
    let needed_bytes = payload_size;

    let Some(ancestor) = nearest_existing_ancestor(&resolved_path) else {
        return make_err(
            resolved_str,
            0,
            needed_bytes,
            problem(
                "not_writable",
                "That drive or parent folder does not exist. Pick an existing drive or folder.",
            ),
            warnings,
        );
    };

    if !probe_writable(&ancestor) {
        return make_err(
            resolved_str,
            0,
            needed_bytes,
            problem(
                "not_writable",
                "Cesium cannot write to this folder. Pick another folder or check folder permissions.",
            ),
            warnings,
        );
    }

    let free_bytes = free_override
        .or_else(|| platform::free_space_bytes(&ancestor))
        .unwrap_or(0);

    let drive = drive_label(&resolved_str);
    // Staging extracts the full payload before backups are freed, so require
    // payload_size + 1 GiB free to proceed.
    let required_free = payload_size.saturating_add(ONE_GIB);
    if free_bytes < required_free {
        let shortfall = required_free.saturating_sub(free_bytes);
        return make_err(
            resolved_str,
            free_bytes,
            needed_bytes,
            problem(
                "no_space",
                format!(
                    "There is not enough free space on {drive}. Free up {} or pick another drive.",
                    format_gb_ceil(shortfall)
                ),
            ),
            warnings,
        );
    }

    if free_bytes.saturating_sub(net_needed_bytes) < TEN_GIB {
        warnings.push(problem(
            "low_space",
            format!(
                "Less than 10 GB will remain free on {drive} after installation. The shader cache can grow to about 3 GB while playing."
            ),
        ));
    }

    DirCheck {
        resolved_dir: resolved_str,
        free_bytes,
        needed_bytes,
        error: None,
        warnings,
    }
}
