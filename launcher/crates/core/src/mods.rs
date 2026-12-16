//! Native mod discovery, installation, enable/disable toggling, and removal.
//!
//! Matches `apps/cesium/src/mods.rs` load paths:
//! 1. `<install_dir>\mods` (primary managed folder)
//! 2. `<install_dir>\bin\mods`
//! 3. `%LOCALAPPDATA%\cesium\mods` (Windows)
//!
//! Individual mods are toggled by adding or removing a `.disabled` suffix on
//! `.dll` and `.asi` files so `cesium.exe` skips them natively without losing
//! the file. The master `mods_enabled` switch maps to `CESIUM_NO_MODS=1`.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use cesium_launcher_api::{ModEntry, ModKind, ModLocation, ModsState, ModsSummary};

use crate::config::LauncherConfig;

const DISABLED_SUFFIX: &str = ".disabled";

#[cfg(windows)]
fn is_reparse_point(m: &fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
    m.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
}

#[cfg(not(windows))]
fn is_reparse_point(_m: &fs::Metadata) -> bool {
    false
}

fn ensure_not_symlink(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(m) if m.file_type().is_symlink() || is_reparse_point(&m) => {
            bail!(
                "{} is a link to another location and cannot be modified here.",
                path.display()
            );
        }
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

/// Primary managed mods directory (`<install_dir>/mods`).
pub fn primary_mods_dir(install_dir: &Path) -> PathBuf {
    install_dir.join("mods")
}

fn managed_dirs(install_dir: &Path) -> Vec<(ModLocation, PathBuf)> {
    #[cfg_attr(not(windows), allow(unused_mut))]
    let mut dirs = vec![
        (ModLocation::InstallMods, install_dir.join("mods")),
        (ModLocation::BinMods, install_dir.join("bin").join("mods")),
    ];
    #[cfg(windows)]
    if let Some(local) = std::env::var_os("LOCALAPPDATA").map(PathBuf::from) {
        dirs.push((ModLocation::LocalAppData, local.join("cesium").join("mods")));
    }
    dirs
}

/// Parses a filename inside a mods folder into `(active_file_name, display_name, kind, enabled)`.
fn classify_mod_file(file_name: &str) -> Option<(String, String, ModKind, bool)> {
    let lower = file_name.to_ascii_lowercase();
    let (active_name, enabled) = if lower.ends_with(DISABLED_SUFFIX) {
        let stripped = &file_name[..file_name.len() - DISABLED_SUFFIX.len()];
        (stripped.to_owned(), false)
    } else {
        (file_name.to_owned(), true)
    };

    let active_lower = active_name.to_ascii_lowercase();
    let (kind, ext_len) = if active_lower.ends_with(".dll") {
        (ModKind::Dll, 4)
    } else if active_lower.ends_with(".asi") {
        (ModKind::Asi, 4)
    } else {
        return None;
    };

    if active_name.len() <= ext_len {
        return None;
    }
    let stem = active_name[..active_name.len() - ext_len].to_owned();
    Some((active_name, stem, kind, enabled))
}

fn location_prefix(loc: ModLocation) -> &'static str {
    match loc {
        ModLocation::InstallMods => "install",
        ModLocation::BinMods => "bin",
        ModLocation::LocalAppData => "local",
        ModLocation::ExternalProxy => "proxy",
    }
}

/// Scans all Cesium mod directories and external proxy locations.
pub fn scan_mods(install_dir: &Path, cfg: &LauncherConfig) -> ModsState {
    let mut entries = Vec::new();
    let mut seen_active: HashSet<String> = HashSet::new();

    for (loc, dir) in managed_dirs(install_dir) {
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        let mut files: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        files.sort_by(|a, b| {
            a.file_name()
                .map(|n| n.to_string_lossy().to_ascii_lowercase())
                .cmp(&b.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()))
        });

        for path in files {
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if !meta.is_file() || meta.file_type().is_symlink() || is_reparse_point(&meta) {
                continue;
            }
            let Some(raw_name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let Some((active_name, display_name, kind, enabled)) = classify_mod_file(raw_name) else {
                continue;
            };
            let lower_active = active_name.to_ascii_lowercase();
            let mut note = None;
            if enabled {
                if !seen_active.insert(lower_active.clone()) {
                    note = Some("Duplicate file name; Cesium loads the earlier copy first.".into());
                }
            }
            if note.is_none() && loc == ModLocation::BinMods {
                note = Some("Inside bin\\mods".into());
            } else if note.is_none() && loc == ModLocation::LocalAppData {
                note = Some("Inside AppData\\Local\\cesium\\mods".into());
            }

            entries.push(ModEntry {
                id: format!("{}:{}", location_prefix(loc), lower_active),
                name: display_name,
                file_name: active_name,
                path: path.display().to_string(),
                kind,
                location: loc,
                enabled,
                managed: true,
                size_bytes: meta.len(),
                note,
            });
        }
    }

    // Detect external proxy DLLs placed beside `bin\cesium.exe` (read-only notice).
    let bin_dir = install_dir.join("bin");
    for proxy_name in ["winmm.dll", "dxgi.dll", "dinput8.dll"] {
        let proxy_path = bin_dir.join(proxy_name);
        if let Ok(meta) = fs::symlink_metadata(&proxy_path)
            && meta.is_file()
        {
            entries.push(ModEntry {
                id: format!("proxy:{}", proxy_name.to_ascii_lowercase()),
                name: proxy_name.trim_end_matches(".dll").to_owned(),
                file_name: proxy_name.to_owned(),
                path: proxy_path.display().to_string(),
                kind: ModKind::Proxy,
                location: ModLocation::ExternalProxy,
                enabled: true,
                managed: false,
                size_bytes: meta.len(),
                note: Some("External proxy DLL beside cesium.exe. Manage it directly in the bin folder.".into()),
            });
        }
    }

    let total_count = entries.len() as u32;
    let active_count = if cfg.mods_enabled {
        entries.iter().filter(|m| m.enabled).count() as u32
    } else {
        entries.iter().filter(|m| !m.managed && m.enabled).count() as u32
    };

    ModsState {
        enabled: cfg.mods_enabled,
        mods_dir: primary_mods_dir(install_dir).display().to_string(),
        mods: entries,
        active_count,
        total_count,
        host_name: cfg.mod_host_name.clone(),
        asi_hosts: cfg.mod_asi_hosts.clone(),
    }
}

pub fn summary(install_dir: &Path, cfg: &LauncherConfig) -> ModsSummary {
    let st = scan_mods(install_dir, cfg);
    ModsSummary {
        enabled: st.enabled,
        active_count: st.active_count,
        total_count: st.total_count,
    }
}

/// Enables or disables a single managed mod by renaming its `.disabled` suffix.
pub fn toggle_mod(install_dir: &Path, cfg: &LauncherConfig, id: &str, enable: bool) -> Result<ModsState> {
    let state = scan_mods(install_dir, cfg);
    let Some(entry) = state.mods.iter().find(|m| m.id == id) else {
        bail!("That mod could not be found. Refresh the list and try again.");
    };
    if !entry.managed {
        bail!("External proxy DLLs beside cesium.exe must be moved or removed in the bin folder.");
    }
    if entry.enabled == enable {
        return Ok(state);
    }

    let src = PathBuf::from(&entry.path);
    ensure_not_symlink(&src)?;
    let Some(parent) = src.parent() else {
        bail!("Invalid mod file path.");
    };
    ensure_not_symlink(parent)?;

    let target_name = if enable {
        entry.file_name.clone()
    } else {
        format!("{}{}", entry.file_name, DISABLED_SUFFIX)
    };
    let dst = parent.join(&target_name);
    if dst.exists() {
        bail!(
            "{target_name} already exists in this folder. Remove the duplicate file first."
        );
    }

    fs::rename(&src, &dst).map_err(|e| {
        anyhow::anyhow!(
            "Could not update {}: {e}. Close the game first if the file is in use.",
            entry.file_name
        )
    })?;

    Ok(scan_mods(install_dir, cfg))
}

/// Copies one or more `.dll` or `.asi` files into `<install_dir>\mods`.
pub fn add_mod_files(
    install_dir: &Path,
    cfg: &LauncherConfig,
    source_paths: &[String],
) -> Result<(ModsState, usize)> {
    if source_paths.is_empty() {
        return Ok((scan_mods(install_dir, cfg), 0));
    }

    let mods_dir = primary_mods_dir(install_dir);
    ensure_not_symlink(install_dir)?;
    ensure_not_symlink(&mods_dir)?;
    fs::create_dir_all(&mods_dir)?;

    let mut added = 0usize;
    let mut rejected: Vec<String> = Vec::new();

    for raw in source_paths {
        let src = Path::new(raw.trim());
        let Some(fname) = src.file_name().and_then(|n| n.to_str()) else {
            rejected.push(raw.clone());
            continue;
        };
        if fname.contains('/') || fname.contains('\\') || fname.contains("..") {
            rejected.push(fname.to_owned());
            continue;
        }
        let lower = fname.to_ascii_lowercase();
        if !(lower.ends_with(".dll") || lower.ends_with(".asi")) {
            rejected.push(fname.to_owned());
            continue;
        }
        if !src.is_file() {
            rejected.push(fname.to_owned());
            continue;
        }

        let dst = mods_dir.join(fname);
        // Avoid self-copy if the user picked a file already inside `<install_dir>/mods`.
        let same_file = match (fs::canonicalize(src), fs::canonicalize(&dst)) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        };
        if !same_file {
            fs::copy(src, &dst).map_err(|e| {
                anyhow::anyhow!("Could not copy {fname} into the mods folder: {e}.")
            })?;
        }

        // If a disabled copy with the same name existed, remove it so the new file is cleanly active.
        let disabled_twin = mods_dir.join(format!("{fname}{DISABLED_SUFFIX}"));
        if disabled_twin.is_file() && ensure_not_symlink(&disabled_twin).is_ok() {
            let _ = fs::remove_file(&disabled_twin);
        }
        added += 1;
    }

    if added == 0 && !rejected.is_empty() {
        bail!(
            "Only .dll and .asi mod files can be added here (skipped {}).",
            rejected.join(", ")
        );
    }

    Ok((scan_mods(install_dir, cfg), added))
}

/// Removes a managed mod file from disk.
pub fn remove_mod(install_dir: &Path, cfg: &LauncherConfig, id: &str) -> Result<ModsState> {
    let state = scan_mods(install_dir, cfg);
    let Some(entry) = state.mods.iter().find(|m| m.id == id) else {
        bail!("That mod is already gone.");
    };
    if !entry.managed {
        bail!("External proxy DLLs beside cesium.exe must be removed manually from the bin folder.");
    }
    let path = PathBuf::from(&entry.path);
    ensure_not_symlink(&path)?;
    if let Some(parent) = path.parent() {
        ensure_not_symlink(parent)?;
    }
    fs::remove_file(&path).map_err(|e| {
        anyhow::anyhow!(
            "Could not delete {}: {e}. Close the game first if it is loaded.",
            entry.file_name
        )
    })?;

    Ok(scan_mods(install_dir, cfg))
}

/// Validates an optional `CESIUM_HOST_NAME` override (must be empty or a plain file name).
pub fn validate_host_name(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(String::new());
    }
    if trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains(':')
        || trimmed.contains("..")
        || trimmed.chars().any(|c| c.is_control())
    {
        bail!("Host process name must be a plain file name like game.exe, with no folder path.");
    }
    Ok(trimmed.to_owned())
}

/// Validates an optional comma-separated `CESIUM_ASI_HOSTS` list.
pub fn validate_asi_hosts(raw: &str) -> Result<String> {
    let parts: Vec<String> = raw
        .split([',', ';'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect();
    for p in &parts {
        if p.contains('/')
            || p.contains('\\')
            || p.contains(':')
            || p.contains("..")
            || !p.to_ascii_lowercase().ends_with(".dll")
        {
            bail!("Plugin host entries must be plain .dll file names separated by commas.");
        }
    }
    Ok(parts.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scans_toggles_adds_and_removes_mods_cleanly() {
        let tmp = tempfile::tempdir().unwrap();
        let install = tmp.path().join("Cesium");
        let src_dir = tmp.path().join("Downloads");
        fs::create_dir_all(&install).unwrap();
        fs::create_dir_all(&src_dir).unwrap();

        let dll = src_dir.join("freecam.dll");
        let asi = src_dir.join("trainer.asi");
        let txt = src_dir.join("readme.txt");
        fs::write(&dll, b"dll-bytes").unwrap();
        fs::write(&asi, b"asi-bytes").unwrap();
        fs::write(&txt, b"not a mod").unwrap();

        let cfg = LauncherConfig::default();
        assert!(cfg.mods_enabled);

        // Reject unsupported file when alone
        assert!(add_mod_files(&install, &cfg, &[txt.display().to_string()]).is_err());

        // Add .dll and .asi (ignoring .txt)
        let (st, count) = add_mod_files(
            &install,
            &cfg,
            &[
                dll.display().to_string(),
                asi.display().to_string(),
                txt.display().to_string(),
            ],
        )
        .unwrap();
        assert_eq!(count, 2);
        assert_eq!(st.total_count, 2);
        assert_eq!(st.active_count, 2);

        // Disable freecam.dll -> renamed to freecam.dll.disabled
        let st = toggle_mod(&install, &cfg, "install:freecam.dll", false).unwrap();
        assert_eq!(st.active_count, 1);
        assert!(install.join("mods").join("freecam.dll.disabled").is_file());
        assert!(!install.join("mods").join("freecam.dll").exists());

        // Re-enable freecam.dll
        let st = toggle_mod(&install, &cfg, "install:freecam.dll", true).unwrap();
        assert_eq!(st.active_count, 2);
        assert!(install.join("mods").join("freecam.dll").is_file());

        // Remove trainer.asi
        let st = remove_mod(&install, &cfg, "install:trainer.asi").unwrap();
        assert_eq!(st.total_count, 1);
        assert!(!install.join("mods").join("trainer.asi").exists());
    }

    #[test]
    fn external_proxy_is_reported_read_only_and_cannot_be_toggled() {
        let tmp = tempfile::tempdir().unwrap();
        let install = tmp.path().join("Cesium");
        fs::create_dir_all(install.join("bin")).unwrap();
        fs::write(install.join("bin").join("winmm.dll"), b"proxy").unwrap();

        let cfg = LauncherConfig::default();
        let st = scan_mods(&install, &cfg);
        assert_eq!(st.mods.len(), 1);
        assert_eq!(st.mods[0].kind, ModKind::Proxy);
        assert!(!st.mods[0].managed);
        assert!(toggle_mod(&install, &cfg, "proxy:winmm.dll", false).is_err());
        assert!(remove_mod(&install, &cfg, "proxy:winmm.dll").is_err());
    }

    #[test]
    fn validates_host_name_and_asi_hosts() {
        assert_eq!(validate_host_name("  ").unwrap(), "");
        assert_eq!(validate_host_name("game.exe").unwrap(), "game.exe");
        assert!(validate_host_name("../evil.exe").is_err());
        assert!(validate_host_name("C:\\game.exe").is_err());

        assert_eq!(validate_asi_hosts("").unwrap(), "");
        assert_eq!(
            validate_asi_hosts("ScriptHook.dll; plugin_host.dll").unwrap(),
            "ScriptHook.dll, plugin_host.dll"
        );
        assert!(validate_asi_hosts("not_a_dll.exe").is_err());
        assert!(validate_asi_hosts("..\\bad.dll").is_err());
    }
}
