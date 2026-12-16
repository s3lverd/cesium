use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use cesium_launcher_api::{Blocker, Finished, InstallPhase, InstallProgress, UninstallOptions};

use crate::install::{
    FolderLock, INSTALL_MANIFEST_FILE, META_DIR, has_interrupted_journal, read_install_manifest,
    recover_leftover, remove_path_no_follow,
};
use crate::paths::{is_path_absolute, is_system_folder, problem};
use crate::payload::{is_controls_ini, is_protected_path, join_rel, sanitize_relative_path};
use crate::platform;

const UNINSTALL_DIR_FLAG: &str = "--uninstall-dir";
const TEMP_UNINSTALL_PREFIX: &str = "cesium-uninstall-";

#[derive(Default)]
pub(crate) struct UninstallHooks<'a> {
    pub skip_system_integration: bool,
    pub blockers_override: Option<Vec<Blocker>>,
    /// Test hook invoked in place of OS shortcut/registry removal when set.
    pub on_system_cleanup: Option<&'a (dyn Fn() -> Result<()> + Sync)>,
}

fn has_symlink_ancestor(root: &Path, rel_slash: &str) -> bool {
    let mut cur = root.to_path_buf();
    let parts: Vec<&str> = rel_slash.split('/').collect();
    // Check intermediate directory components (and root itself).
    if platform::is_symlink_or_junction(&cur) {
        return true;
    }
    for seg in &parts[..parts.len().saturating_sub(1)] {
        cur.push(seg);
        if platform::is_symlink_or_junction(&cur) {
            return true;
        }
    }
    false
}

/// Removes empty subdirectories under `dir` bottom-up, never following symlinks
/// or junctions and never touching anything outside `dir`.
fn prune_empty_dirs_bottom_up(dir: &Path) {
    if !dir.is_dir() || platform::is_symlink_or_junction(dir) {
        return;
    }
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if platform::is_symlink_or_junction(&path) {
                continue;
            }
            if let Ok(meta) = fs::symlink_metadata(&path)
                && meta.is_dir()
            {
                prune_empty_dirs_bottom_up(&path);
            }
        }
    }
    let _ = fs::remove_dir(dir);
}

pub fn uninstall(
    dir: &Path,
    opts: &UninstallOptions,
    progress: &(dyn Fn(InstallProgress) + Sync),
) -> Finished {
    uninstall_with_hooks(dir, opts, progress, &UninstallHooks::default())
}

pub(crate) fn uninstall_with_hooks(
    dir: &Path,
    opts: &UninstallOptions,
    progress: &(dyn Fn(InstallProgress) + Sync),
    hooks: &UninstallHooks<'_>,
) -> Finished {
    let dir_str = dir.display().to_string();

    // Refuse symlink/junction on the install folder or its metadata up front,
    // before reading install.json or making any changes.
    let meta_dir = dir.join(META_DIR);
    if platform::is_symlink_or_junction(dir)
        || platform::is_symlink_or_junction(&meta_dir)
        || platform::is_symlink_or_junction(&meta_dir.join(INSTALL_MANIFEST_FILE))
    {
        return Finished {
            ok: false,
            error: Some(problem(
                "symlink_not_allowed",
                "Cesium cannot uninstall through a symbolic link or junction folder. Run uninstall on the real install folder instead.",
            )),
            rolled_back: false,
            install_dir: dir_str,
        };
    }

    let active_blockers = match &hooks.blockers_override {
        Some(list) => list.clone(),
        None => platform::list_blockers(dir),
    };
    if !active_blockers.is_empty() {
        let mut names: Vec<&str> = active_blockers.iter().map(|b| b.name.as_str()).collect();
        names.sort_unstable();
        names.dedup();
        let msg = if names.len() == 1 {
            format!("Close {} before uninstalling, then try again.", names[0])
        } else {
            format!(
                "Close {} before uninstalling, then try again.",
                names.join(" and ")
            )
        };
        return Finished {
            ok: false,
            error: Some(problem("in_use", msg)),
            rolled_back: false,
            install_dir: dir_str,
        };
    }

    // Acquire exclusive per-folder lock so uninstall never races with an active install/update.
    let folder_lock = match FolderLock::acquire(dir) {
        Ok(lock) => lock,
        Err(err_prob) => {
            return Finished {
                ok: false,
                error: Some(err_prob),
                rolled_back: false,
                install_dir: dir_str,
            };
        }
    };

    // If a previous setup crashed mid-swap, recover it first so manifest and
    // backups are consistent before uninstalling.
    if has_interrupted_journal(dir) {
        let _ = recover_leftover(dir);
    }

    let Some(manifest) = read_install_manifest(dir) else {
        folder_lock.release();
        return Finished {
            ok: false,
            error: Some(problem(
                "missing_install_record",
                "Cesium cannot verify which files belong to this folder. Use Remove Cesium or delete the folder manually.",
            )),
            rolled_back: false,
            install_dir: dir_str,
        };
    };

    // Refuse up front if any path component between `dir` and a manifest target
    // is a symbolic link or junction, before making any changes.
    for raw_rel in &manifest.files {
        let Ok(norm) = sanitize_relative_path(raw_rel) else {
            continue;
        };
        if !opts.remove_user_data && (is_protected_path(&norm) || is_controls_ini(&norm)) {
            continue;
        }
        if has_symlink_ancestor(dir, &norm) {
            folder_lock.release();
            return Finished {
                ok: false,
                error: Some(problem(
                    "symlink_not_allowed",
                    "Cesium found a symbolic link or junction inside the install folder. Remove or replace it before uninstalling.",
                )),
                rolled_back: false,
                install_dir: dir_str,
            };
        }
    }

    let total_steps = (manifest.files.len() as u64).saturating_add(1);
    progress(InstallProgress {
        phase: InstallPhase::Preparing,
        done_bytes: 0,
        total_bytes: total_steps,
        current: String::new(),
    });

    let mut done_steps = 0u64;
    let mut first_err: Option<String> = None;

    // 1. Remove shipped regular files recorded in install.json. Never recurse
    //    into directories from a manifest entry; empty dirs are pruned later.
    for raw_rel in &manifest.files {
        let Ok(norm) = sanitize_relative_path(raw_rel) else {
            continue;
        };
        if !opts.remove_user_data && (is_protected_path(&norm) || is_controls_ini(&norm)) {
            done_steps += 1;
            continue;
        }
        if has_symlink_ancestor(dir, &norm) {
            if first_err.is_none() {
                first_err = Some(format!(
                    "refused to follow symbolic link or junction for {norm}"
                ));
            }
            done_steps += 1;
            continue;
        }
        let target = join_rel(dir, &norm);
        if let Ok(meta) = fs::symlink_metadata(&target)
            && meta.is_file()
            && !platform::is_symlink_or_junction(&target)
            && let Err(e) = platform::remove_file_with_retry(&target)
            && first_err.is_none()
        {
            first_err = Some(format!("could not remove {norm} ({e})"));
        }
        done_steps += 1;
        progress(InstallProgress {
            phase: InstallPhase::Copying,
            done_bytes: done_steps.min(total_steps),
            total_bytes: total_steps,
            current: norm,
        });
    }

    // 2. Remove Cesium.exe (regular file only).
    let exe_path = dir.join("Cesium.exe");
    if !platform::is_symlink_or_junction(dir)
        && let Ok(meta) = fs::symlink_metadata(&exe_path)
        && meta.is_file()
        && !platform::is_symlink_or_junction(&exe_path)
        && let Err(e) = platform::remove_file_with_retry(&exe_path)
        && first_err.is_none()
    {
        first_err = Some(format!("could not remove Cesium.exe ({e})"));
    }

    // 3. Optionally remove user data.
    if opts.remove_user_data && !platform::is_symlink_or_junction(dir) {
        for user_entry in [
            "data",
            "cache",
            "logs",
            "mods",
            "launcher.json",
            "launcher.json.bad",
            "game-dir.txt",
            "controls.ini",
            "options.ini",
            "user.env",
            "user.ps1",
        ] {
            let target = dir.join(user_entry);
            if fs::symlink_metadata(&target).is_ok()
                && let Err(e) = remove_path_no_follow(&target)
                && first_err.is_none()
            {
                first_err = Some(format!("could not remove {user_entry} ({e})"));
            }
        }
    }

    // If any file removal failed, stop BEFORE removing shortcuts, registry
    // entries, or .cesium so the user can retry from Apps & features.
    if let Some(err_msg) = first_err {
        folder_lock.release();
        return Finished {
            ok: false,
            error: Some(problem(
                "uninstall_failed",
                format!(
                    "Some files could not be removed ({err_msg}). Close any programs using this folder and try again."
                ),
            )),
            rolled_back: false,
            install_dir: dir_str,
        };
    }

    progress(InstallProgress {
        phase: InstallPhase::Finishing,
        done_bytes: total_steps,
        total_bytes: total_steps,
        current: String::new(),
    });

    // 4. Remove shortcuts and registry entries only after file removal succeeded.
    if let Some(cb) = hooks.on_system_cleanup {
        if let Err(e) = cb() {
            folder_lock.release();
            return Finished {
                ok: false,
                error: Some(problem(
                    "uninstall_failed",
                    format!(
                        "Could not clean up Windows registration ({e}). Try running uninstall again."
                    ),
                )),
                rolled_back: false,
                install_dir: dir_str,
            };
        }
    } else if !hooks.skip_system_integration {
        platform::remove_shortcuts();
        if let Err(e) = platform::delete_install_registry() {
            folder_lock.release();
            return Finished {
                ok: false,
                error: Some(problem(
                    "uninstall_failed",
                    format!(
                        "Could not clean up Windows registration ({e}). Try running uninstall again."
                    ),
                )),
                rolled_back: false,
                install_dir: dir_str,
            };
        }
    }

    // Release folder lock before removing .cesium metadata directory.
    folder_lock.release();

    // 5. Remove .cesium metadata directory only after shipped files and
    //    system registration were cleaned up.
    if !platform::is_symlink_or_junction(dir) && fs::symlink_metadata(&meta_dir).is_ok() {
        let _ = remove_path_no_follow(&meta_dir);
    }

    // 6. Remove now-empty directories bottom-up, never touching unrelated files.
    prune_empty_dirs_bottom_up(dir);

    // 7. Register reboot cleanup fallback for temp uninstaller copy.
    //    The immediate retry-delete cmd loop is started only on process exit
    //    via `schedule_self_delete_on_exit()`.
    if !hooks.skip_system_integration
        && let Ok(cur_exe) = std::env::current_exe()
        && is_temp_uninstaller_exe(&cur_exe)
    {
        platform::schedule_self_delete(&cur_exe, false);
    }

    progress(InstallProgress {
        phase: InstallPhase::Done,
        done_bytes: total_steps,
        total_bytes: total_steps,
        current: String::new(),
    });

    Finished {
        ok: true,
        error: None,
        rolled_back: false,
        install_dir: dir_str,
    }
}

/// Spawns the background retry-delete cleanup for the temporary uninstaller
/// executable right as the process is about to exit. No-op unless running from
/// a temporary uninstaller copy (`cesium-uninstall-*.exe`).
pub fn schedule_self_delete_on_exit() {
    if let Ok(cur_exe) = std::env::current_exe()
        && is_temp_uninstaller_exe(&cur_exe)
    {
        platform::schedule_self_delete(&cur_exe, true);
    }
}

fn is_temp_uninstaller_exe(exe: &Path) -> bool {
    exe.file_name()
        .and_then(|n| n.to_str())
        .map(|name| name.to_ascii_lowercase().starts_with(TEMP_UNINSTALL_PREFIX))
        .unwrap_or(false)
}

pub(crate) fn validate_uninstall_dir(raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || !is_path_absolute(trimmed) || is_system_folder(trimmed) {
        return None;
    }
    Some(PathBuf::from(trimmed))
}

/// Validates a target install folder passed from Setup mode (e.g. matching-version
/// menu -> Uninstall). Requires an absolute non-system non-symlink folder that
/// actually contains a Cesium install record or interrupted recovery journal.
pub fn validate_setup_uninstall_dir(raw: &str) -> Option<PathBuf> {
    let dir = validate_uninstall_dir(raw)?;
    if platform::is_symlink_or_junction(&dir) {
        return None;
    }
    if read_install_manifest(&dir).is_some() || has_interrupted_journal(&dir) {
        Some(dir)
    } else {
        None
    }
}

fn has_uninstall_dir_flag(args: &[OsString]) -> bool {
    args.iter().skip(1).any(|arg| {
        arg == UNINSTALL_DIR_FLAG
            || arg
                .to_str()
                .is_some_and(|s| s.starts_with("--uninstall-dir="))
    })
}

pub(crate) fn parse_uninstall_dir_arg(args: &[OsString]) -> Option<PathBuf> {
    let mut it = args.iter().skip(1);
    while let Some(arg) = it.next() {
        if arg == UNINSTALL_DIR_FLAG {
            return it.next()?.to_str().and_then(validate_uninstall_dir);
        }
        if let Some(s) = arg.to_str()
            && let Some(val) = s.strip_prefix("--uninstall-dir=")
        {
            return validate_uninstall_dir(val);
        }
    }
    None
}

pub(crate) fn uninstall_target_from_args(args: &[OsString]) -> Option<PathBuf> {
    if has_uninstall_dir_flag(args) {
        return parse_uninstall_dir_arg(args);
    }
    if let Some(dir) = crate::current_install_dir()
        && dir.to_str().and_then(validate_uninstall_dir).is_some()
    {
        return Some(dir);
    }
    platform::read_registered_install_dir().filter(|d| {
        d.to_str().and_then(validate_uninstall_dir).is_some() && read_install_manifest(d).is_some()
    })
}

pub fn uninstall_target() -> Option<PathBuf> {
    let args: Vec<OsString> = std::env::args_os().collect();
    uninstall_target_from_args(&args)
}

pub fn relaunch_for_uninstall() -> Result<bool> {
    let args: Vec<OsString> = std::env::args_os().collect();
    let cur_exe = std::env::current_exe().context("could not locate the running executable")?;

    // Already running as the temp copy (has --uninstall-dir): register reboot
    // cleanup as a safety net and proceed to show the uninstall UI.
    if has_uninstall_dir_flag(&args) {
        if is_temp_uninstaller_exe(&cur_exe) {
            platform::schedule_self_delete(&cur_exe, false);
        }
        return Ok(false);
    }

    // Check whether the running exe lives inside an installed Cesium folder.
    let Some(install_dir) = cur_exe
        .parent()
        .filter(|d| read_install_manifest(d).is_some())
        .map(Path::to_path_buf)
    else {
        return Ok(false);
    };

    let temp_exe =
        std::env::temp_dir().join(format!("{TEMP_UNINSTALL_PREFIX}{}.exe", std::process::id()));
    fs::copy(&cur_exe, &temp_exe).with_context(|| {
        format!(
            "could not copy uninstaller to temporary folder {}",
            temp_exe.display()
        )
    })?;

    let mut child_args: Vec<OsString> = args.into_iter().skip(1).collect();
    child_args.push(OsString::from(UNINSTALL_DIR_FLAG));
    child_args.push(install_dir.as_os_str().to_os_string());

    if let Err(e) = platform::spawn_detached(&temp_exe, &std::env::temp_dir(), &child_args) {
        let _ = fs::remove_file(&temp_exe);
        return Err(e).context("could not start temporary uninstaller copy");
    }

    Ok(true)
}
