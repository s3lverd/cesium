use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use cesium_launcher_api::{
    Blocker, BuildInfo, Finished, InstallOptions, InstallPhase, InstallProgress, Problem,
};
use serde::{Deserialize, Serialize};

use crate::paths::{check_dir_with_free_override, problem};
use crate::payload::{
    CLEAN_REPLACE_DIRS, Payload, RUNTIME_PREFIX, clean_replace_dir_for, is_controls_ini,
    is_protected_path, join_rel, sanitize_relative_path,
};
use crate::platform;

pub const META_DIR: &str = ".cesium";
pub const INSTALL_MANIFEST_FILE: &str = "install.json";
pub const JOURNAL_FILE: &str = "journal.json";
pub const LOCK_FILE: &str = "setup.lock";
const STAGING_DIR: &str = "staging";
const BACKUP_DIR: &str = "backup";
const PROGRESS_INTERVAL: Duration = Duration::from_millis(33);

/// Exclusive per-folder lock held across install, update, repair, and uninstall
/// so two setup/uninstall processes can never race on the same directory.
/// Backed by an OS-level file lock (`File::try_lock`), so it is automatically
/// released by the kernel if a process crashes.
pub(crate) struct FolderLock {
    _file: File,
    path: PathBuf,
    created_meta_dir: bool,
    meta_dir: PathBuf,
}

impl FolderLock {
    pub(crate) fn acquire(root: &Path) -> std::result::Result<Self, Problem> {
        let meta_dir = root.join(META_DIR);
        if platform::is_symlink_or_junction(&meta_dir) {
            return Err(problem(
                "symlink_not_allowed",
                "Cesium cannot operate through a symbolic link or junction metadata folder.",
            ));
        }
        let lock_path = meta_dir.join(LOCK_FILE);
        if platform::is_symlink_or_junction(&lock_path) {
            return Err(problem(
                "symlink_not_allowed",
                "Cesium cannot operate through a symbolic link or junction lock file.",
            ));
        }
        let created_meta_dir = fs::symlink_metadata(&meta_dir).is_err();
        fs::create_dir_all(&meta_dir).map_err(|e| {
            problem(
                "prepare_failed",
                format!("Could not prepare the install folder ({e}). Pick another folder or check permissions."),
            )
        })?;
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| {
                if created_meta_dir {
                    let _ = fs::remove_dir(&meta_dir);
                }
                problem(
                    "prepare_failed",
                    format!("Could not lock the install folder ({e}). Check folder permissions and try again."),
                )
            })?;
        match file.try_lock() {
            Ok(()) => Ok(Self {
                _file: file,
                path: lock_path,
                created_meta_dir,
                meta_dir,
            }),
            Err(fs::TryLockError::WouldBlock) => Err(problem(
                "setup_busy",
                "Another Cesium setup or uninstall is already working on this folder. Wait for it to finish and try again.",
            )),
            Err(fs::TryLockError::Error(e)) => Err(problem(
                "prepare_failed",
                format!("Could not lock the install folder ({e}). Check folder permissions and try again."),
            )),
        }
    }

    pub(crate) fn release(self) {
        let path = self.path.clone();
        let created_meta_dir = self.created_meta_dir;
        let meta_dir = self.meta_dir.clone();
        drop(self);
        let _ = fs::remove_file(path);
        if created_meta_dir {
            let _ = fs::remove_dir(&meta_dir);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct InstallManifest {
    pub build: BuildInfo,
    pub files: Vec<String>,
    pub installed_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", tag = "kind")]
pub(crate) enum JournalOp {
    CreatedDir { target: String },
    MovedToBackup { target: String, backup: String },
    MovedFromStaging { target: String, is_dir: bool },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct SwapJournal {
    pub state: String,
    pub ops: Vec<JournalOp>,
}

/// Optional test hooks so unit and integration tests can exercise rollback,
/// blocker handling, and space checks without mutating OS state.
#[derive(Default)]
pub(crate) struct InstallHooks<'a> {
    pub skip_system_integration: bool,
    pub free_space_override: Option<u64>,
    pub blockers_override: Option<Vec<Blocker>>,
    /// If set, returns an error immediately before the Nth swap step (0-based)
    /// or when a swap step touches a matching relative target path.
    pub fail_on_swap_target: Option<&'a str>,
    pub fail_after_swap_ops: Option<usize>,
    /// If true, fails right after moving new `install.json` into place and
    /// before marking the journal committed.
    pub fail_before_commit: bool,
    /// If true, skips inline rollback on swap failure to simulate a sudden
    /// process crash so tests can exercise `recover_leftover`.
    pub simulate_crash_on_swap_error: bool,
}

pub fn read_install_manifest(dir: &Path) -> Option<InstallManifest> {
    let path = dir.join(META_DIR).join(INSTALL_MANIFEST_FILE);
    let data = fs::read_to_string(path).ok()?;
    serde_json::from_str(&data).ok()
}

/// Returns true if an interrupted swap journal (`state != "committed"`) sits in `<dir>/.cesium/journal.json`.
pub fn has_interrupted_journal(dir: &Path) -> bool {
    let path = dir.join(META_DIR).join(JOURNAL_FILE);
    if fs::symlink_metadata(&path).is_err() {
        return false;
    }
    match fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str::<SwapJournal>(&t).ok())
    {
        Some(j) => j.state != "committed",
        // Unreadable/corrupt journal still indicates an interrupted setup.
        None => true,
    }
}

/// Attempts to recover the previous `BuildInfo` from a backed-up `install.json`
/// referenced in `.cesium/journal.json`, if present.
pub fn read_backed_up_manifest(dir: &Path) -> Option<InstallManifest> {
    let meta_dir = dir.join(META_DIR);
    let text = fs::read_to_string(meta_dir.join(JOURNAL_FILE)).ok()?;
    let journal: SwapJournal = serde_json::from_str(&text).ok()?;
    let manifest_rel = format!("{META_DIR}/{INSTALL_MANIFEST_FILE}");
    for op in journal.ops.iter().rev() {
        if let JournalOp::MovedToBackup { target, backup } = op
            && target.eq_ignore_ascii_case(&manifest_rel)
            && let Ok(norm_backup) = sanitize_relative_path(backup)
        {
            let backup_path = join_rel(&meta_dir.join(BACKUP_DIR), &norm_backup);
            if let Ok(data) = fs::read_to_string(backup_path)
                && let Ok(manifest) = serde_json::from_str::<InstallManifest>(&data)
            {
                return Some(manifest);
            }
        }
    }
    None
}

pub fn format_utc_rfc3339(now: SystemTime) -> String {
    let secs = now
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;

    // Howard Hinnant civil-from-days algorithm (UTC proleptic Gregorian).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };

    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

fn write_file_atomic(dest: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = dest.with_extension(format!("tmp.{}", std::process::id()));
    let mut f = File::create(&tmp)?;
    f.write_all(bytes)?;
    f.flush()?;
    let _ = f.sync_all();
    drop(f);
    if let Err(err) = platform::rename_with_retry(&tmp, dest) {
        let _ = platform::remove_file_with_retry(&tmp);
        return Err(err.into());
    }
    Ok(())
}

fn save_journal(meta_dir: &Path, journal: &SwapJournal) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(journal)?;
    write_file_atomic(&meta_dir.join(JOURNAL_FILE), &bytes)
}

/// Validates a relative path stored in a journal (allows `Cesium.exe` and
/// `.cesium/install.json` while preventing traversal outside the install dir).
fn validate_journal_target(raw: &str) -> Result<String> {
    sanitize_relative_path(raw)
}

/// Checks that `root` itself and every component of `rel_slash` under `root`
/// (up to the parent, or including the leaf when `check_leaf` is true) is not
/// a symbolic link or junction.
pub(crate) fn check_no_symlink_components(
    root: &Path,
    rel_slash: &str,
    check_leaf: bool,
) -> Result<()> {
    if platform::is_symlink_or_junction(root) {
        bail!(
            "install folder {} is a symbolic link or junction",
            root.display()
        );
    }
    let parts: Vec<&str> = rel_slash.split('/').filter(|s| !s.is_empty()).collect();
    let limit = if check_leaf {
        parts.len()
    } else {
        parts.len().saturating_sub(1)
    };
    let mut cur = root.to_path_buf();
    for seg in &parts[..limit] {
        cur.push(seg);
        if platform::is_symlink_or_junction(&cur) {
            bail!(
                "path component {} is a symbolic link or junction",
                cur.display()
            );
        }
    }
    Ok(())
}

/// Ensures `root` and `.cesium` metadata paths are not symlinks or junctions.
fn check_meta_symlinks(root: &Path) -> Result<()> {
    if platform::is_symlink_or_junction(root) {
        bail!(
            "install folder {} is a symbolic link or junction",
            root.display()
        );
    }
    let meta_dir = root.join(META_DIR);
    for p in [
        meta_dir.clone(),
        meta_dir.join(STAGING_DIR),
        meta_dir.join(BACKUP_DIR),
        meta_dir.join(JOURNAL_FILE),
        meta_dir.join(INSTALL_MANIFEST_FILE),
    ] {
        if platform::is_symlink_or_junction(&p) {
            bail!("metadata path {} is a symbolic link or junction", p.display());
        }
    }
    Ok(())
}

/// Pre-flight check ensuring no install target or ancestor component between
/// `root` and any target is a symlink or junction before modifying disk.
fn preflight_symlink_check(
    root: &Path,
    payload: &Payload,
    old_manifest: Option<&InstallManifest>,
) -> Result<()> {
    check_meta_symlinks(root)?;
    for cr_dir in CLEAN_REPLACE_DIRS {
        check_no_symlink_components(root, cr_dir, true)?;
    }
    for mf in &payload.manifest.files {
        let norm = sanitize_relative_path(&mf.path)?;
        if clean_replace_dir_for(&norm).is_none() {
            check_no_symlink_components(root, &norm, true)?;
        }
    }
    check_no_symlink_components(root, "Cesium.exe", true)?;
    if let Some(old) = old_manifest {
        for old_rel in &old.files {
            let Ok(norm) = sanitize_relative_path(old_rel) else {
                continue;
            };
            if clean_replace_dir_for(&norm).is_some()
                || is_protected_path(&norm)
                || is_controls_ini(&norm)
                || is_preserved_optional_sdk_path(&norm)
            {
                continue;
            }
            check_no_symlink_components(root, &norm, false)?;
        }
    }
    Ok(())
}

/// Optional user-downloaded/supplied upscaler SDK folders under `bin/` that
/// upgrades must never retire when moving to a DLSS-free setup payload.
fn is_preserved_optional_sdk_path(rel_slash: &str) -> bool {
    let lower = rel_slash.to_ascii_lowercase();
    lower == "bin/dlss"
        || lower.starts_with("bin/dlss/")
        || lower == "bin/fsr"
        || lower.starts_with("bin/fsr/")
}

/// Removes a file or directory tree strictly inside `root` without following
/// symlinks or junctions.
pub(crate) fn remove_path_no_follow(path: &Path) -> io::Result<()> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };

    if meta.file_type().is_symlink() || platform::is_symlink_or_junction(path) {
        // On Windows a directory junction is removed with remove_dir; a file
        // symlink is removed with remove_file. Never recurse into either.
        if meta.is_dir() {
            return platform::remove_dir_with_retry(path)
                .or_else(|_| platform::remove_file_with_retry(path));
        }
        return platform::remove_file_with_retry(path);
    }

    if meta.is_dir() {
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            remove_path_no_follow(&entry.path())?;
        }
        platform::remove_dir_with_retry(path)
    } else {
        platform::remove_file_with_retry(path)
    }
}

/// Undoes a single journal operation, guarding against symlinks and against
/// removing an already-restored target on retried rollbacks.
fn undo_journal_op(
    root: &Path,
    backup_dir: &Path,
    op: &JournalOp,
    earlier_ops: &[JournalOp],
) -> Result<()> {
    match op {
        JournalOp::MovedFromStaging { target, .. } => {
            let norm = validate_journal_target(target)?;
            check_no_symlink_components(root, &norm, false)?;

            // If an earlier op backed up this target, only remove `target`
            // while that backup slot still exists. If the backup is already
            // gone, it was already restored to `target` and must not be deleted.
            let paired_backup = earlier_ops.iter().rev().find_map(|prev| match prev {
                JournalOp::MovedToBackup { target: t, backup }
                    if validate_journal_target(t)
                        .is_ok_and(|nt| nt.eq_ignore_ascii_case(&norm)) =>
                {
                    Some(backup.as_str())
                }
                _ => None,
            });
            if let Some(backup_slot) = paired_backup {
                let norm_backup = validate_journal_target(backup_slot)?;
                let backup_path = join_rel(backup_dir, &norm_backup);
                if fs::symlink_metadata(&backup_path).is_err() {
                    return Ok(());
                }
            }

            let target_path = join_rel(root, &norm);
            if fs::symlink_metadata(&target_path).is_ok() {
                remove_path_no_follow(&target_path)
                    .with_context(|| format!("removing staged path during rollback: {norm}"))?;
            }
            Ok(())
        }
        JournalOp::MovedToBackup { target, backup } => {
            let norm_target = validate_journal_target(target)?;
            let norm_backup = validate_journal_target(backup)?;
            check_no_symlink_components(root, &norm_target, false)?;
            let target_path = join_rel(root, &norm_target);
            let backup_path = join_rel(backup_dir, &norm_backup);
            // Use symlink_metadata so broken relative symlinks in backup are preserved.
            if fs::symlink_metadata(&backup_path).is_ok() {
                if fs::symlink_metadata(&target_path).is_ok() {
                    remove_path_no_follow(&target_path)?;
                }
                if let Some(parent) = target_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                platform::rename_with_retry(&backup_path, &target_path).with_context(|| {
                    format!("restoring backup for {norm_target} during rollback")
                })?;
            }
            Ok(())
        }
        JournalOp::CreatedDir { target } => {
            let norm = validate_journal_target(target)?;
            check_no_symlink_components(root, &norm, false)?;
            let target_path = join_rel(root, &norm);
            if let Ok(meta) = fs::symlink_metadata(&target_path)
                && meta.is_dir()
                && !platform::is_symlink_or_junction(&target_path)
            {
                let _ = platform::remove_dir_with_retry(&target_path);
            }
            Ok(())
        }
    }
}

/// Replays a `SwapJournal` in reverse order to restore the install folder to
/// its exact pre-swap state, persisting journal progress after each undone op
/// so interrupted rollbacks can be safely retried without losing restored files.
pub(crate) fn rollback_journal(
    root: &Path,
    meta_dir: &Path,
    backup_dir: &Path,
    journal: &mut SwapJournal,
) -> Result<()> {
    check_meta_symlinks(root)?;

    while let Some(op) = journal.ops.last().cloned() {
        let earlier = &journal.ops[..journal.ops.len() - 1];
        undo_journal_op(root, backup_dir, &op, earlier)?;
        journal.ops.pop();
        save_journal(meta_dir, journal)?;
    }

    Ok(())
}

/// Recovers any leftover `.cesium/staging`, `.cesium/backup`, or
/// `.cesium/journal.json` from a crashed earlier run.
/// If a journal shows an incomplete swap, rolls it back first; if the journal
/// is corrupt or rollback fails, returns `Err` and preserves `journal.json`,
/// `backup/`, and `staging/` for manual recovery or retry.
pub(crate) fn recover_leftover(root: &Path) -> Result<bool> {
    check_meta_symlinks(root)?;
    let meta_dir = root.join(META_DIR);
    let journal_path = meta_dir.join(JOURNAL_FILE);
    let backup_dir = meta_dir.join(BACKUP_DIR);
    let staging_dir = meta_dir.join(STAGING_DIR);

    let mut rolled_back = false;
    if fs::symlink_metadata(&journal_path).is_ok() {
        let text = fs::read_to_string(&journal_path)
            .context("could not read recovery journal")?;
        let mut journal: SwapJournal = serde_json::from_str(&text)
            .context("recovery journal is damaged")?;
        match journal.state.as_str() {
            "committed" => {}
            "swapping" => {
                if !journal.ops.is_empty() {
                    rollback_journal(root, &meta_dir, &backup_dir, &mut journal)?;
                    rolled_back = true;
                }
            }
            other => {
                bail!("recovery journal has an unrecognized state: {other}");
            }
        }
        fs::remove_file(&journal_path).context("could not remove recovery journal")?;
    }

    if fs::symlink_metadata(&staging_dir).is_ok() {
        let _ = remove_path_no_follow(&staging_dir);
    }
    if fs::symlink_metadata(&backup_dir).is_ok() {
        let _ = remove_path_no_follow(&backup_dir);
    }

    Ok(rolled_back)
}

struct ProgressEmitter<'a> {
    cb: &'a (dyn Fn(InstallProgress) + Sync),
    total_bytes: u64,
    last_emit: Instant,
}

impl<'a> ProgressEmitter<'a> {
    fn new(cb: &'a (dyn Fn(InstallProgress) + Sync), total_bytes: u64) -> Self {
        Self {
            cb,
            total_bytes,
            last_emit: Instant::now()
                .checked_sub(Duration::from_secs(1))
                .unwrap_or_else(Instant::now),
        }
    }

    fn emit_now(&mut self, phase: InstallPhase, done_bytes: u64, current: String) {
        self.last_emit = Instant::now();
        (self.cb)(InstallProgress {
            phase,
            done_bytes: done_bytes.min(self.total_bytes),
            total_bytes: self.total_bytes,
            current,
        });
    }

    fn emit_throttled(&mut self, phase: InstallPhase, done_bytes: u64, current: &str) {
        if self.last_emit.elapsed() >= PROGRESS_INTERVAL {
            self.emit_now(phase, done_bytes, current.to_string());
        }
    }
}

fn ensure_parent_dirs_journaled(
    root: &Path,
    meta_dir: &Path,
    backup_dir: &Path,
    rel_slash: &str,
    backup_seq: &mut usize,
    journal: &mut SwapJournal,
) -> Result<()> {
    check_no_symlink_components(root, rel_slash, false)?;
    let parts: Vec<&str> = rel_slash.split('/').collect();
    if parts.len() <= 1 {
        return Ok(());
    }
    let mut cur_rel = String::new();
    let mut cur_path = root.to_path_buf();
    for seg in &parts[..parts.len() - 1] {
        if !cur_rel.is_empty() {
            cur_rel.push('/');
        }
        cur_rel.push_str(seg);
        cur_path.push(seg);
        if platform::is_symlink_or_junction(&cur_path) {
            bail!(
                "path component {} is a symbolic link or junction",
                cur_path.display()
            );
        }
        match fs::symlink_metadata(&cur_path) {
            Err(_) => {
                journal.ops.push(JournalOp::CreatedDir {
                    target: cur_rel.clone(),
                });
                save_journal(meta_dir, journal)?;
                fs::create_dir(&cur_path)?;
            }
            Ok(meta) if !meta.is_dir() => {
                // Previous version had a regular file where this version needs a
                // directory: move the old file into backup so rollback restores it.
                let slot = format!("slot_{:06}", *backup_seq);
                *backup_seq += 1;
                let backup_path = backup_dir.join(&slot);
                journal.ops.push(JournalOp::MovedToBackup {
                    target: cur_rel.clone(),
                    backup: slot,
                });
                save_journal(meta_dir, journal)?;
                platform::rename_with_retry(&cur_path, &backup_path)
                    .with_context(|| format!("could not back up file blocking directory {cur_rel}"))?;

                journal.ops.push(JournalOp::CreatedDir {
                    target: cur_rel.clone(),
                });
                save_journal(meta_dir, journal)?;
                fs::create_dir(&cur_path)?;
            }
            Ok(_) => {}
        }
    }
    Ok(())
}

fn format_blockers_message(blockers: &[Blocker]) -> String {
    let mut names: Vec<&str> = blockers.iter().map(|b| b.name.as_str()).collect();
    names.sort_unstable();
    names.dedup();
    if names.len() == 1 {
        format!("Close {} before continuing, then try again.", names[0])
    } else {
        format!(
            "Close {} before continuing, then try again.",
            names.join(" and ")
        )
    }
}

pub fn install(
    payload: &Payload,
    opts: &InstallOptions,
    progress: &(dyn Fn(InstallProgress) + Sync),
) -> Finished {
    install_with_hooks(payload, opts, progress, &InstallHooks::default())
}

pub(crate) fn install_with_hooks(
    payload: &Payload,
    opts: &InstallOptions,
    progress: &(dyn Fn(InstallProgress) + Sync),
    hooks: &InstallHooks<'_>,
) -> Finished {
    // (a) Re-check dir + blockers before touching disk.
    let dir_check = check_dir_with_free_override(payload, &opts.dir, hooks.free_space_override);
    let resolved_str = dir_check.resolved_dir.clone();
    if let Some(err) = dir_check.error {
        return Finished {
            ok: false,
            error: Some(err),
            rolled_back: false,
            install_dir: resolved_str,
        };
    }

    let root = PathBuf::from(&resolved_str);
    let active_blockers = match &hooks.blockers_override {
        Some(list) => list.clone(),
        None => platform::list_blockers(&root),
    };
    if !active_blockers.is_empty() {
        return Finished {
            ok: false,
            error: Some(problem("in_use", format_blockers_message(&active_blockers))),
            rolled_back: false,
            install_dir: resolved_str,
        };
    }

    let total_bytes = payload.info().size_bytes;
    let mut emitter = ProgressEmitter::new(progress, total_bytes);
    emitter.emit_now(InstallPhase::Preparing, 0, String::new());

    let created_root = fs::symlink_metadata(&root).is_err();
    let meta_dir = root.join(META_DIR);
    let staging_dir = meta_dir.join(STAGING_DIR);
    let backup_dir = meta_dir.join(BACKUP_DIR);

    // Refuse symlink/junction on root or metadata paths before making any changes.
    if let Err(e) = check_meta_symlinks(&root) {
        return Finished {
            ok: false,
            error: Some(problem(
                "symlink_not_allowed",
                format!(
                    "Cesium cannot install through a symbolic link or junction ({e}). Replace it with a regular folder or pick another install folder."
                ),
            )),
            rolled_back: false,
            install_dir: resolved_str,
        };
    }

    // Acquire exclusive per-folder lock so two setup/uninstall runs never race.
    let folder_lock = match FolderLock::acquire(&root) {
        Ok(lock) => lock,
        Err(err_prob) => {
            if created_root {
                let _ = remove_path_no_follow(&meta_dir);
                let _ = fs::remove_dir(&root);
            }
            return Finished {
                ok: false,
                error: Some(err_prob),
                rolled_back: false,
                install_dir: resolved_str,
            };
        }
    };

    // Recover any leftover staging/backup/journal from a crashed earlier run.
    if !created_root
        && fs::symlink_metadata(&root).is_ok()
        && let Err(e) = recover_leftover(&root)
    {
        folder_lock.release();
        return Finished {
            ok: false,
            error: Some(problem(
                "recovery_failed",
                format!(
                    "Could not recover files from an interrupted setup ({e}). Your previous files are kept in {}. Restore them or remove the leftover files in .cesium, then try again.",
                    backup_dir.display()
                ),
            )),
            rolled_back: false,
            install_dir: resolved_str,
        };
    }

    // Snapshot previous install.json (if any) before we begin staging/swapping.
    let old_manifest_path = meta_dir.join(INSTALL_MANIFEST_FILE);
    let old_manifest: Option<InstallManifest> = fs::read(&old_manifest_path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok());

    // Refuse if any path component between root and any install target is a symlink/junction.
    if let Err(e) = preflight_symlink_check(&root, payload, old_manifest.as_ref()) {
        folder_lock.release();
        if created_root {
            let _ = remove_path_no_follow(&meta_dir);
            let _ = fs::remove_dir(&root);
        }
        return Finished {
            ok: false,
            error: Some(problem(
                "symlink_not_allowed",
                format!(
                    "Cesium cannot install through a symbolic link or junction ({e}). Replace it with a regular folder or pick another install folder."
                ),
            )),
            rolled_back: false,
            install_dir: resolved_str,
        };
    }

    if let Err(e) = fs::create_dir_all(&staging_dir).and_then(|_| fs::create_dir_all(&backup_dir)) {
        folder_lock.release();
        if created_root {
            let _ = remove_path_no_follow(&meta_dir);
            let _ = fs::remove_dir(&root);
        }
        return Finished {
            ok: false,
            error: Some(problem(
                "prepare_failed",
                format!(
                    "Could not prepare the install folder ({e}). Pick another folder or check permissions."
                ),
            )),
            rolled_back: false,
            install_dir: resolved_str,
        };
    }

    // (b) Extract to <dir>\.cesium\staging on the same volume with progress and verify sizes.
    if let Err(err_prob) = stage_payload(payload, &staging_dir, &mut emitter) {
        let _ = remove_path_no_follow(&staging_dir);
        let _ = remove_path_no_follow(&backup_dir);
        folder_lock.release();
        if created_root {
            let _ = remove_path_no_follow(&meta_dir);
            let _ = fs::remove_dir(&root);
        }
        return Finished {
            ok: false,
            error: Some(err_prob),
            rolled_back: true,
            install_dir: resolved_str,
        };
    }

    // Re-check blockers right before swapping in case the user launched Cesium
    // while files were extracting.
    let pre_swap_blockers = match &hooks.blockers_override {
        Some(list) => list.clone(),
        None => platform::list_blockers(&root),
    };
    if !pre_swap_blockers.is_empty() {
        let _ = remove_path_no_follow(&staging_dir);
        let _ = remove_path_no_follow(&backup_dir);
        folder_lock.release();
        if created_root {
            let _ = remove_path_no_follow(&meta_dir);
            let _ = fs::remove_dir(&root);
        }
        return Finished {
            ok: false,
            error: Some(problem("in_use", format_blockers_message(&pre_swap_blockers))),
            rolled_back: true,
            install_dir: resolved_str,
        };
    }

    // (c) Transactional swap with journal.
    emitter.emit_now(InstallPhase::Finishing, total_bytes, String::new());
    let mut journal = SwapJournal {
        state: "swapping".to_string(),
        ops: Vec::new(),
    };

    let swap_and_commit = run_swap_and_commit(
        payload,
        &root,
        &meta_dir,
        &staging_dir,
        &backup_dir,
        old_manifest.as_ref(),
        &mut journal,
        hooks,
    );

    if let Err(err_msg) = swap_and_commit {
        if hooks.simulate_crash_on_swap_error {
            folder_lock.release();
            return Finished {
                ok: false,
                error: Some(problem(
                    "install_failed",
                    format!("Installation stopped unexpectedly ({err_msg}). Run setup again to recover."),
                )),
                rolled_back: false,
                install_dir: resolved_str,
            };
        }

        // (d) Roll back every move in reverse order (including install.json).
        // Only remove journal and backup if rollback succeeded completely.
        let rb_res = rollback_journal(&root, &meta_dir, &backup_dir, &mut journal);
        let rolled_back = rb_res.is_ok();
        if rolled_back {
            let _ = platform::remove_file_with_retry(&meta_dir.join(JOURNAL_FILE));
            let _ = remove_path_no_follow(&staging_dir);
            let _ = remove_path_no_follow(&backup_dir);
            folder_lock.release();
            if created_root {
                let _ = remove_path_no_follow(&meta_dir);
                let _ = fs::remove_dir(&root);
            }
        } else {
            folder_lock.release();
        }

        let message = if rolled_back {
            format!(
                "Installation failed ({err_msg}). Your previous files were restored. Try again after closing other programs."
            )
        } else {
            format!(
                "Installation failed ({err_msg}) and some files could not be restored automatically. Your previous files are kept in {}. Close any programs using this folder and run setup again to finish restoring.",
                backup_dir.display()
            )
        };
        return Finished {
            ok: false,
            error: Some(problem("install_failed", message)),
            rolled_back,
            install_dir: resolved_str,
        };
    }

    // Post-commit best-effort work: the install is already committed, so failures
    // here must never trigger rollback.
    for sub in ["cache", "data", "logs", "mods"] {
        let p = root.join(sub);
        if fs::symlink_metadata(&p).is_err() {
            let _ = fs::create_dir_all(&p);
        }
    }
    if let Some(old) = old_manifest.as_ref() {
        prune_empty_retired_parents(&root, old);
    }
    if !hooks.skip_system_integration {
        let _ = platform::write_install_registry(
            &root,
            &payload.manifest.build.version,
            payload.info().size_bytes,
        );
        let _ = platform::create_shortcuts(&root, opts.start_menu_shortcut, opts.desktop_shortcut);
    }

    // Clean up temporary directories, stale temp files, journal, and folder lock after commit.
    let _ = platform::remove_file_with_retry(&meta_dir.join(JOURNAL_FILE));
    let _ = remove_path_no_follow(&backup_dir);
    let _ = remove_path_no_follow(&staging_dir);
    cleanup_stale_meta_temps(&meta_dir);
    folder_lock.release();

    emitter.emit_now(InstallPhase::Done, total_bytes, String::new());
    Finished {
        ok: true,
        error: None,
        rolled_back: false,
        install_dir: resolved_str,
    }
}

/// Removes leftover `*.tmp.*` files inside `.cesium/` from previous interrupted atomic writes.
fn cleanup_stale_meta_temps(meta_dir: &Path) {
    let Ok(entries) = fs::read_dir(meta_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if let Some(name) = entry.file_name().to_str()
            && name.contains(".tmp.")
            && !platform::is_symlink_or_junction(&path)
            && fs::symlink_metadata(&path).is_ok_and(|m| m.is_file())
        {
            let _ = platform::remove_file_with_retry(&path);
        }
    }
}

/// Removes now-empty non-protected parent folders left behind by retired files.
fn prune_empty_retired_parents(root: &Path, old: &InstallManifest) {
    for old_rel in &old.files {
        let Ok(norm) = sanitize_relative_path(old_rel) else {
            continue;
        };
        if is_protected_path(&norm) {
            continue;
        }
        let mut cur = join_rel(root, &norm);
        while let Some(parent) = cur.parent() {
            if parent == root || !parent.starts_with(root) {
                break;
            }
            if platform::is_symlink_or_junction(parent) {
                break;
            }
            if let Ok(rel_parent) = parent.strip_prefix(root) {
                let rel_str = rel_parent.to_string_lossy().replace('\\', "/");
                if is_protected_path(&rel_str) {
                    break;
                }
            }
            if fs::remove_dir(parent).is_err() {
                break;
            }
            cur = parent.to_path_buf();
        }
    }
}

fn stage_payload(
    payload: &Payload,
    staging_dir: &Path,
    emitter: &mut ProgressEmitter<'_>,
) -> std::result::Result<(), Problem> {
    let mut archive = payload.open_archive().map_err(|e| {
        problem(
            "damaged_setup",
            format!("This setup file could not be read ({e}). Download a fresh copy and try again."),
        )
    })?;

    let mut done_bytes = 0u64;
    let mut buf = vec![0u8; 64 * 1024];

    for mf in &payload.manifest.files {
        let norm = sanitize_relative_path(&mf.path).map_err(|e| {
            problem(
                "invalid_archive",
                format!("This setup file contains an invalid file path ({e}). Download a fresh copy."),
            )
        })?;
        if is_protected_path(&norm) {
            return Err(problem(
                "protected_path",
                format!(
                    "This setup file tried to overwrite a protected user data location ({norm}). Setup was stopped to keep your files safe."
                ),
            ));
        }

        let entry_name = format!("{RUNTIME_PREFIX}{norm}");
        let mut entry = archive.by_name(&entry_name).map_err(|e| {
            problem(
                "damaged_setup",
                format!("A required file is missing from this setup file ({e}). Download a fresh copy."),
            )
        })?;

        if entry.is_symlink()
            || entry
                .unix_mode()
                .is_some_and(|mode| (mode & 0o170000) == 0o120000)
        {
            return Err(problem(
                "invalid_archive",
                "This setup file contains an unsupported link entry. Download a fresh copy.",
            ));
        }

        // Canonicalize clean-replace directory prefix so case variants (e.g.
        // `BIN/Shader-Replace/...`) stage under the canonical clean-replace dir.
        let staged_rel = if let Some(cr_dir) = clean_replace_dir_for(&norm) {
            if norm.len() > cr_dir.len() {
                format!("{cr_dir}{}", &norm[cr_dir.len()..])
            } else {
                cr_dir.to_string()
            }
        } else {
            norm.clone()
        };
        let dest = join_rel(staging_dir, &staged_rel);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                problem(
                    "write_failed",
                    format!("Could not create folder for {norm} ({e}). Check free space and permissions."),
                )
            })?;
        }

        let mut out = File::create(&dest).map_err(|e| {
            problem(
                "write_failed",
                format!("Could not write {norm} ({e}). Check free space and permissions."),
            )
        })?;

        let mut written = 0u64;
        loop {
            let n = entry.read(&mut buf).map_err(|e| {
                problem(
                    "damaged_setup",
                    format!("Could not extract {norm} ({e}). Download a fresh copy and try again."),
                )
            })?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n]).map_err(|e| {
                problem(
                    "write_failed",
                    format!("Could not write {norm} ({e}). Check free space and try again."),
                )
            })?;
            written += n as u64;
            done_bytes = done_bytes.saturating_add(n as u64);
            emitter.emit_throttled(InstallPhase::Copying, done_bytes, &norm);
        }
        out.flush().map_err(|e| {
            problem(
                "write_failed",
                format!("Could not finish writing {norm} ({e}). Check free space and try again."),
            )
        })?;

        if written != mf.size {
            return Err(problem(
                "size_mismatch",
                format!(
                    "Extracted size of {norm} did not match expected size. Download a fresh copy and try again."
                ),
            ));
        }
    }

    // Write Cesium.exe from the stub bytes at the front of the setup executable.
    let stub_size = payload.stub_size();
    let mut exe_file = File::open(&payload.exe_path).map_err(|e| {
        problem(
            "read_failed",
            format!("Could not read the setup executable ({e}). Try running it again."),
        )
    })?;
    let staged_exe = staging_dir.join("Cesium.exe");
    let mut out = File::create(&staged_exe).map_err(|e| {
        problem(
            "write_failed",
            format!("Could not write Cesium.exe ({e}). Check permissions and antivirus settings."),
        )
    })?;

    let mut remaining = stub_size;
    while remaining > 0 {
        let to_read = (buf.len() as u64).min(remaining) as usize;
        let n = exe_file.read(&mut buf[..to_read]).map_err(|e| {
            problem(
                "read_failed",
                format!("Could not read the setup executable ({e}). Try running it again."),
            )
        })?;
        if n == 0 {
            return Err(problem(
                "size_mismatch",
                "Setup executable ended unexpectedly while writing Cesium.exe. Download a fresh copy.",
            ));
        }
        out.write_all(&buf[..n]).map_err(|e| {
            problem(
                "write_failed",
                format!("Could not write Cesium.exe ({e}). Check free space and permissions."),
            )
        })?;
        remaining -= n as u64;
        done_bytes = done_bytes.saturating_add(n as u64);
        emitter.emit_throttled(InstallPhase::Copying, done_bytes, "Cesium.exe");
    }
    out.flush().map_err(|e| {
        problem(
            "write_failed",
            format!("Could not finish writing Cesium.exe ({e}). Check free space and permissions."),
        )
    })?;

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_swap_and_commit(
    payload: &Payload,
    root: &Path,
    meta_dir: &Path,
    staging_dir: &Path,
    backup_dir: &Path,
    old_manifest: Option<&InstallManifest>,
    journal: &mut SwapJournal,
    hooks: &InstallHooks<'_>,
) -> Result<()> {
    let mut backup_seq = 0usize;
    let mut swap_ops = 0usize;

    let check_hook = |target_rel: &str, swap_ops: &mut usize| -> Result<()> {
        if let Some(fail_target) = hooks.fail_on_swap_target
            && target_rel.eq_ignore_ascii_case(fail_target)
        {
            bail!("injected swap failure on {target_rel}");
        }
        if let Some(limit) = hooks.fail_after_swap_ops
            && *swap_ops >= limit
        {
            bail!("injected swap failure after {limit} operations");
        }
        *swap_ops += 1;
        Ok(())
    };

    let move_to_backup = |target_rel: &str,
                          backup_seq: &mut usize,
                          journal: &mut SwapJournal|
     -> Result<()> {
        check_no_symlink_components(root, target_rel, true)?;
        let target_path = join_rel(root, target_rel);
        let slot = format!("slot_{:06}", *backup_seq);
        *backup_seq += 1;
        let backup_path = backup_dir.join(&slot);
        journal.ops.push(JournalOp::MovedToBackup {
            target: target_rel.to_string(),
            backup: slot,
        });
        save_journal(meta_dir, journal)?;
        platform::rename_with_retry(&target_path, &backup_path)
            .with_context(|| format!("could not back up {target_rel}"))?;
        Ok(())
    };

    let move_from_staging = |target_rel: &str,
                             is_dir: bool,
                             backup_seq: &mut usize,
                             journal: &mut SwapJournal|
     -> Result<()> {
        check_no_symlink_components(root, target_rel, true)?;
        ensure_parent_dirs_journaled(
            root,
            meta_dir,
            backup_dir,
            target_rel,
            backup_seq,
            journal,
        )?;
        let staged_path = join_rel(staging_dir, target_rel);
        let target_path = join_rel(root, target_rel);
        journal.ops.push(JournalOp::MovedFromStaging {
            target: target_rel.to_string(),
            is_dir,
        });
        save_journal(meta_dir, journal)?;
        platform::rename_with_retry(&staged_path, &target_path)
            .with_context(|| format!("could not place {target_rel}"))?;
        Ok(())
    };

    // 1. Clean-replace directories (e.g. bin/shader-replace): always move an
    //    existing old directory aside into backup even if the new payload has
    //    no files for it, then move the new directory into place if staged.
    for cr_dir in CLEAN_REPLACE_DIRS {
        let staged_cr = join_rel(staging_dir, cr_dir);
        let target_cr = join_rel(root, cr_dir);
        let has_staged = staged_cr.is_dir();
        let has_target = fs::symlink_metadata(&target_cr).is_ok();
        if has_staged || has_target {
            check_no_symlink_components(root, cr_dir, true)?;
            check_hook(cr_dir, &mut swap_ops)?;
            if has_target {
                move_to_backup(cr_dir, &mut backup_seq, journal)?;
            }
            if has_staged {
                move_from_staging(cr_dir, true, &mut backup_seq, journal)?;
            }
        }
    }

    // 2. Shipped files outside clean-replace directories.
    let mut new_file_keys = HashSet::new();
    for mf in &payload.manifest.files {
        new_file_keys.insert(mf.path.to_ascii_lowercase());
        if clean_replace_dir_for(&mf.path).is_some() {
            continue;
        }
        check_no_symlink_components(root, &mf.path, true)?;
        let target_path = join_rel(root, &mf.path);
        // controls.ini is only installed if absent; never overwrite an existing one.
        if is_controls_ini(&mf.path) && fs::symlink_metadata(&target_path).is_ok() {
            continue;
        }
        check_hook(&mf.path, &mut swap_ops)?;
        if fs::symlink_metadata(&target_path).is_ok() {
            move_to_backup(&mf.path, &mut backup_seq, journal)?;
        }
        move_from_staging(&mf.path, false, &mut backup_seq, journal)?;
    }

    // 3. Cesium.exe from stub bytes (rename old to backup, move staged into place).
    check_no_symlink_components(root, "Cesium.exe", true)?;
    check_hook("Cesium.exe", &mut swap_ops)?;
    if fs::symlink_metadata(root.join("Cesium.exe")).is_ok() {
        move_to_backup("Cesium.exe", &mut backup_seq, journal)?;
    }
    move_from_staging("Cesium.exe", false, &mut backup_seq, journal)?;

    // 4. Move retired files from the previous install manifest into backup so
    //    they disappear on commit and return on rollback. Only regular files
    //    are moved (never directories or symlinks).
    if let Some(old) = old_manifest {
        for old_rel in &old.files {
            let Ok(norm) = sanitize_relative_path(old_rel) else {
                continue;
            };
            if clean_replace_dir_for(&norm).is_some()
                || is_protected_path(&norm)
                || is_controls_ini(&norm)
                || is_preserved_optional_sdk_path(&norm)
                || new_file_keys.contains(&norm.to_ascii_lowercase())
            {
                continue;
            }
            check_no_symlink_components(root, &norm, false)?;
            let target_path = join_rel(root, &norm);
            if let Ok(meta) = fs::symlink_metadata(&target_path)
                && meta.is_file()
                && !platform::is_symlink_or_junction(&target_path)
            {
                check_hook(&norm, &mut swap_ops)?;
                move_to_backup(&norm, &mut backup_seq, journal)?;
            }
        }
    }

    // 5. Stage and swap install.json as a journaled op so recovery restores the
    //    old manifest alongside binaries if we crash before marking committed.
    let mut tracked_files: Vec<String> = payload
        .manifest
        .files
        .iter()
        .map(|f| f.path.clone())
        .collect();
    tracked_files.sort();

    let new_manifest = InstallManifest {
        build: payload.manifest.build.clone(),
        files: tracked_files,
        installed_at: format_utc_rfc3339(SystemTime::now()),
    };
    let manifest_bytes = serde_json::to_vec_pretty(&new_manifest)?;
    let manifest_rel = format!("{META_DIR}/{INSTALL_MANIFEST_FILE}");
    let staged_manifest = join_rel(staging_dir, &manifest_rel);
    write_file_atomic(&staged_manifest, &manifest_bytes)
        .context("could not stage installation record")?;

    check_no_symlink_components(root, &manifest_rel, true)?;
    if fs::symlink_metadata(meta_dir.join(INSTALL_MANIFEST_FILE)).is_ok() {
        move_to_backup(&manifest_rel, &mut backup_seq, journal)?;
    }
    move_from_staging(&manifest_rel, false, &mut backup_seq, journal)?;

    if hooks.fail_before_commit {
        bail!("injected failure before journal commit");
    }

    // 6. Mark journal committed before any best-effort post-commit work
    //    (registry, shortcuts, user-data folders).
    journal.state = "committed".to_string();
    save_journal(meta_dir, journal).context("could not commit installation journal")?;

    Ok(())
}
