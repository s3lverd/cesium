//! Install, update, repair and uninstall engine for Cesium.

mod install;
mod paths;
mod payload;
mod platform;
mod uninstall;

#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use cesium_launcher_api::{
    Blocker, BuildInfo, CloseBlockersResult, DirCheck, ExistingInstall, Finished, InstallOptions,
    InstallProgress, Relation, SetupState, UninstallOptions, UserDataSize,
};

pub use payload::Payload;
pub use platform::SetupInstanceGuard;

/// Reads the trailer of `std::env::current_exe()`. `Ok(None)` when the exe
/// carries no payload (installed launcher).
pub fn detect_payload() -> anyhow::Result<Option<Payload>> {
    let exe = std::env::current_exe().context("could not locate the running executable")?;
    Payload::open(&exe)
}

/// Acquires the Setup single-instance guard. Returns `None` if another Setup
/// process is already running. Does not conflict with the installed Launcher.
pub fn acquire_setup_instance_guard() -> Option<SetupInstanceGuard> {
    platform::acquire_setup_instance_guard()
}

/// Inspects a candidate install directory and builds an `ExistingInstall` if
/// Cesium is installed there (including damaged or interrupted installations).
pub(crate) fn inspect_existing_dir(
    dir: &Path,
    reg_version: Option<&str>,
    has_desktop_shortcut: bool,
    has_start_menu_shortcut: bool,
) -> Option<ExistingInstall> {
    if !dir.is_dir() || platform::is_symlink_or_junction(dir) {
        return None;
    }

    let interrupted = install::has_interrupted_journal(dir);

    if let Some(manifest) = install::read_install_manifest(dir) {
        let missing_core = !dir.join("Cesium.exe").is_file()
            || !dir.join("bin").join("cesium.exe").is_file();
        return Some(ExistingInstall {
            dir: dir.display().to_string(),
            build: manifest.build,
            damaged: interrupted || missing_core,
            interrupted,
            has_desktop_shortcut,
            has_start_menu_shortcut,
        });
    }

    // install.json is missing or unreadable: check for an interrupted swap
    // journal or a partially damaged Cesium installation at this folder.
    let has_meta = dir.join(install::META_DIR).is_dir();
    let has_launcher = dir.join("Cesium.exe").is_file();
    let has_engine = dir.join("bin").join("cesium.exe").is_file();
    if interrupted || has_meta || (has_launcher && has_engine) {
        let build = install::read_backed_up_manifest(dir)
            .map(|m| m.build)
            .unwrap_or_else(|| BuildInfo {
                version: reg_version.unwrap_or("0").to_string(),
                commit: String::new(),
                branch: String::new(),
                built_at: String::new(),
            });
        return Some(ExistingInstall {
            dir: dir.display().to_string(),
            build,
            damaged: true,
            interrupted,
            has_desktop_shortcut,
            has_start_menu_shortcut,
        });
    }

    None
}

pub fn inspect(payload: &Payload) -> SetupState {
    let reg_ver = platform::read_registered_version();
    let has_desktop = platform::has_desktop_shortcut();
    let has_start_menu = platform::has_start_menu_shortcut();

    let existing = platform::read_registered_install_dir()
        .and_then(|dir| inspect_existing_dir(&dir, reg_ver.as_deref(), has_desktop, has_start_menu))
        .or_else(|| {
            let def = platform::default_install_dir();
            if paths::is_existing_install(&def) || install::has_interrupted_journal(&def) {
                inspect_existing_dir(&def, reg_ver.as_deref(), has_desktop, has_start_menu)
            } else {
                None
            }
        });

    let payload_info = payload.info();
    let (relation, default_dir) = match &existing {
        Some(inst) => {
            let rel = if inst.build.version == "0" && inst.damaged {
                Relation::Same
            } else {
                payload::build_relation(&payload_info.build, &inst.build)
            };
            (rel, inst.dir.clone())
        }
        None => (
            Relation::Fresh,
            platform::default_install_dir().display().to_string(),
        ),
    };

    let legacy = if existing.is_none() {
        paths::find_legacy(Some(&payload.exe_path))
    } else {
        None
    };

    SetupState {
        payload: payload_info,
        existing,
        relation,
        default_dir,
        legacy,
    }
}

pub fn check_dir(payload: &Payload, dir: &str) -> DirCheck {
    paths::check_dir(payload, dir)
}

pub fn blockers(dir: &str) -> Vec<Blocker> {
    let trimmed = dir.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    platform::list_blockers(Path::new(trimmed))
}

pub fn close_blockers(dir: &str, force: bool) -> CloseBlockersResult {
    let trimmed = dir.trim();
    if trimmed.is_empty() {
        return CloseBlockersResult {
            remaining: Vec::new(),
            closed_count: 0,
        };
    }
    platform::close_blockers(Path::new(trimmed), force)
}

pub fn validate_setup_uninstall_dir(raw: &str) -> Option<PathBuf> {
    uninstall::validate_setup_uninstall_dir(raw)
}

/// Blocking. Calls `progress` often (at most ~30 times a second).
pub fn install(
    payload: &Payload,
    opts: &InstallOptions,
    progress: &(dyn Fn(InstallProgress) + Sync),
) -> Finished {
    install::install(payload, opts, progress)
}

pub fn uninstall(
    dir: &Path,
    opts: &UninstallOptions,
    progress: &(dyn Fn(InstallProgress) + Sync),
) -> Finished {
    uninstall::uninstall(dir, opts, progress)
}

pub fn user_data_size(dir: &Path) -> UserDataSize {
    paths::user_data_size(dir)
}

/// The build recorded in an install's manifest.
pub fn installed_build(dir: &Path) -> Option<BuildInfo> {
    install::read_install_manifest(dir).map(|m| m.build)
}

/// The install folder the running exe belongs to, if it is an installed copy.
pub fn current_install_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    if paths::is_existing_install(dir) {
        Some(dir.to_path_buf())
    } else {
        None
    }
}

/// Start `<dir>\Cesium.exe` detached.
pub fn launch_installed(dir: &Path) -> anyhow::Result<()> {
    let exe = dir.join("Cesium.exe");
    if !exe.is_file() {
        bail!(
            "Could not find Cesium.exe in {}. Run setup again to repair the installation.",
            dir.display()
        );
    }
    platform::spawn_detached(&exe, dir, &[])
        .with_context(|| format!("could not launch {}", exe.display()))
}

/// Called first thing when started with `--uninstall`. If the running exe
/// lives inside the install folder, copy it to a temp folder, start the copy
/// with the same arguments plus `--uninstall-dir <dir>`, and return
/// `Ok(true)` so the caller exits at once. Returns `Ok(false)` when this
/// process is already the temp copy and should show the uninstall UI.
pub fn relaunch_for_uninstall() -> anyhow::Result<bool> {
    uninstall::relaunch_for_uninstall()
}

/// The install folder an uninstall run is working on.
pub fn uninstall_target() -> Option<PathBuf> {
    uninstall::uninstall_target()
}

/// Spawns a background retry loop to delete the temporary uninstaller copy
/// (`cesium-uninstall-*.exe`) once this process exits. Safe to call right
/// before exit in any mode; does nothing for normal runs.
pub fn schedule_self_delete_on_exit() {
    uninstall::schedule_self_delete_on_exit();
}
