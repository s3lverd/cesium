use std::cmp::Ordering;
use std::collections::HashSet;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use cesium_launcher_api::{BuildInfo, PayloadInfo, Relation};
use serde::{Deserialize, Serialize};
use zip::ZipArchive;

pub const TRAILER_MAGIC: &[u8; 16] = b"CESIUM-PAYLD-001";
pub const TRAILER_LEN: u64 = 32;
pub const MANIFEST_ENTRY: &str = "cesium-manifest.json";
pub const RUNTIME_PREFIX: &str = "runtime/";

/// Directories that must be clean-replaced on update (move old folder aside,
/// place new folder) so retired files never linger.
pub const CLEAN_REPLACE_DIRS: &[&str] = &["bin/shader-replace"];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct PayloadManifestFile {
    pub path: String,
    pub size: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct PayloadManifest {
    pub build: BuildInfo,
    pub files: Vec<PayloadManifestFile>,
    pub size_bytes: u64,
    pub file_count: u64,
}

/// A payload appended to a setup executable.
#[derive(Debug, Clone)]
pub struct Payload {
    pub(crate) exe_path: PathBuf,
    pub(crate) zip_offset: u64,
    pub(crate) zip_length: u64,
    pub(crate) manifest: PayloadManifest,
}

impl Payload {
    /// Inspects `exe_path` for an appended payload trailer.
    /// Returns `Ok(None)` if the trailer magic is absent, or `Err` if the
    /// trailer is present but damaged, truncated, or contains unsafe entries.
    pub fn open(exe_path: &Path) -> Result<Option<Self>> {
        let mut file = File::open(exe_path)
            .with_context(|| format!("could not open {}", exe_path.display()))?;
        let file_len = file
            .metadata()
            .with_context(|| format!("could not read size of {}", exe_path.display()))?
            .len();

        if file_len < TRAILER_LEN {
            return Ok(None);
        }

        file.seek(SeekFrom::End(-(TRAILER_LEN as i64)))?;
        let mut trailer = [0u8; 32];
        file.read_exact(&mut trailer)?;

        if &trailer[..16] != TRAILER_MAGIC {
            return Ok(None);
        }

        let zip_offset = u64::from_le_bytes(trailer[16..24].try_into().unwrap());
        let zip_length = u64::from_le_bytes(trailer[24..32].try_into().unwrap());

        let expected_len = zip_offset
            .checked_add(zip_length)
            .and_then(|s| s.checked_add(TRAILER_LEN));
        if zip_offset == 0 || zip_length == 0 || expected_len != Some(file_len) {
            bail!("the file size does not match its embedded archive header");
        }

        let sub = SubFile::new(file, zip_offset, zip_length)?;
        let mut archive =
            ZipArchive::new(sub).context("the embedded archive is damaged or incomplete")?;

        let manifest: PayloadManifest = {
            let mut entry = archive
                .by_name(MANIFEST_ENTRY)
                .context("the embedded archive is missing its build index")?;
            serde_json::from_reader(&mut entry)
                .context("the embedded build index could not be read")?
        };

        validate_archive_and_manifest(&mut archive, &manifest)?;

        Ok(Some(Self {
            exe_path: exe_path.to_path_buf(),
            zip_offset,
            zip_length,
            manifest,
        }))
    }

    pub fn info(&self) -> PayloadInfo {
        PayloadInfo {
            build: self.manifest.build.clone(),
            size_bytes: self.manifest.size_bytes.saturating_add(self.zip_offset),
            file_count: self.manifest.file_count.saturating_add(1),
        }
    }

    pub(crate) fn open_archive(&self) -> Result<ZipArchive<SubFile>> {
        let file = File::open(&self.exe_path)
            .with_context(|| format!("could not open {}", self.exe_path.display()))?;
        let sub = SubFile::new(file, self.zip_offset, self.zip_length)?;
        ZipArchive::new(sub).context("the embedded archive is damaged or incomplete")
    }

    pub(crate) fn stub_size(&self) -> u64 {
        self.zip_offset
    }
}

/// A `Read + Seek` view over a fixed byte slice `[start, start + len)` of a file.
pub(crate) struct SubFile {
    file: File,
    start: u64,
    len: u64,
    pos: u64,
}

impl SubFile {
    pub(crate) fn new(mut file: File, start: u64, len: u64) -> io::Result<Self> {
        file.seek(SeekFrom::Start(start))?;
        Ok(Self {
            file,
            start,
            len,
            pos: 0,
        })
    }
}

impl Read for SubFile {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let remaining = self.len.saturating_sub(self.pos);
        if remaining == 0 {
            return Ok(0);
        }
        let max_read = (buf.len() as u64).min(remaining) as usize;
        let n = self.file.read(&mut buf[..max_read])?;
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for SubFile {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let next = match pos {
            SeekFrom::Start(n) => n as i128,
            SeekFrom::Current(d) => self.pos as i128 + d as i128,
            SeekFrom::End(d) => self.len as i128 + d as i128,
        };
        if next < 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "seek before start of archive slice",
            ));
        }
        let clamped = (next as u64).min(self.len);
        self.file.seek(SeekFrom::Start(self.start + clamped))?;
        self.pos = clamped;
        Ok(self.pos)
    }
}

/// Validates and normalizes a relative path (using `/` separators) to prevent
/// zip-slip, absolute paths, drive prefixes, alternate data streams, or parent
/// directory traversal.
pub fn sanitize_relative_path(raw: &str) -> Result<String> {
    if raw.is_empty() {
        bail!("archive entry has an empty path");
    }
    if raw.bytes().any(|b| b == 0 || b < 0x20) {
        bail!("archive entry contains an invalid control character");
    }
    if raw.starts_with('/') || raw.starts_with('\\') {
        bail!("archive entry uses an absolute path: {raw}");
    }
    if raw.contains(':') {
        bail!("archive entry contains a drive letter or colon: {raw}");
    }

    let mut parts = Vec::new();
    for seg in raw.split(['/', '\\']) {
        if seg.is_empty() || seg == "." {
            bail!("archive entry contains an invalid path segment: {raw}");
        }
        if seg == ".." {
            bail!("archive entry attempts to escape the install folder: {raw}");
        }
        if seg.ends_with('.') || seg.ends_with(' ') {
            bail!("archive entry contains a segment ending in a dot or space: {raw}");
        }
        parts.push(seg);
    }

    if parts.is_empty() {
        bail!("archive entry has no path components");
    }

    Ok(parts.join("/"))
}

/// Normalizes a relative path for policy checks (case-insensitive, `/`
/// separators, and Win32 trailing dot/space stripping per segment).
fn normalize_rel_for_policy(rel_slash: &str) -> String {
    let trimmed = rel_slash.trim_end_matches(['/', '\\']);
    trimmed
        .split(['/', '\\'])
        .filter(|seg| !seg.is_empty())
        .map(|seg| {
            seg.trim_end_matches(['.', ' '])
                .to_ascii_lowercase()
        })
        .collect::<Vec<_>>()
        .join("/")
}

/// Returns true if `rel_slash` is `controls.ini` (case-insensitive), which may
/// only be installed when absent and must never be overwritten on update.
pub fn is_controls_ini(rel_slash: &str) -> bool {
    normalize_rel_for_policy(rel_slash) == "controls.ini"
}

/// Returns true if `rel_slash` points into a protected user-data or reserved
/// path that a setup archive must never write into.
/// (`controls.ini` is NOT flagged here because it is allowed as an
/// install-if-absent default.)
pub fn is_protected_path(rel_slash: &str) -> bool {
    let trimmed = normalize_rel_for_policy(rel_slash);

    const PROTECTED_DIRS: &[&str] = &[
        "data",
        "cache",
        "logs",
        "mods",
        "mfg",
        "bin/mfg",
        "bin/streamline",
        "bin/dittosr",
        ".cesium",
    ];
    for dir in PROTECTED_DIRS {
        if trimmed == *dir || trimmed.starts_with(&format!("{dir}/")) {
            return true;
        }
    }

    const PROTECTED_FILES: &[&str] = &[
        "game-dir.txt",
        "options.ini",
        "user.env",
        "user.ps1",
        "launcher.json",
        "bin/sdl3.dll",
        "cesium.exe",
    ];
    PROTECTED_FILES.contains(&trimmed.as_str())
}

/// Returns true if `rel_slash` falls inside a clean-replace directory
/// (such as `bin/shader-replace`).
pub fn clean_replace_dir_for(rel_slash: &str) -> Option<&'static str> {
    let lower = normalize_rel_for_policy(rel_slash);
    for dir in CLEAN_REPLACE_DIRS {
        if lower == *dir || lower.starts_with(&format!("{dir}/")) {
            return Some(dir);
        }
    }
    None
}

/// Joins a validated forward-slash relative path onto `root` using native
/// path separators.
pub(crate) fn join_rel(root: &Path, rel_slash: &str) -> PathBuf {
    let mut out = root.to_path_buf();
    for seg in rel_slash.split('/') {
        out.push(seg);
    }
    out
}

fn validate_archive_and_manifest<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    manifest: &PayloadManifest,
) -> Result<()> {
    let mut manifest_seen = HashSet::new();
    for mf in &manifest.files {
        let norm = sanitize_relative_path(&mf.path)?;
        if norm != mf.path {
            bail!("archive path is not normalized: {}", mf.path);
        }
        if is_protected_path(&norm) {
            bail!("archive tried to write into a protected user data path: {norm}");
        }
        let key = norm.to_ascii_lowercase();
        if !manifest_seen.insert(key) {
            bail!("archive lists a duplicate file path: {norm}");
        }
    }

    let mut zip_runtime_files = HashSet::new();
    for i in 0..archive.len() {
        let entry = archive.by_index(i)?;
        let raw_name = entry
            .name()
            .context("archive entry has an invalid or malformed name")?
            .into_owned();

        // Reject Unix symlinks in the zip archive.
        if entry.is_symlink()
            || entry
                .unix_mode()
                .is_some_and(|mode| (mode & 0o170000) == 0o120000)
        {
            bail!("archive contains a symbolic link entry: {raw_name}");
        }

        if raw_name == MANIFEST_ENTRY {
            continue;
        }

        // Reject any entry outside runtime/ or attempting zip-slip.
        let Some(rest) = raw_name.strip_prefix(RUNTIME_PREFIX) else {
            // Still check for zip-slip so the error is explicit.
            let _ = sanitize_relative_path(raw_name.trim_end_matches('/'))?;
            bail!("archive contains an unexpected entry outside runtime/: {raw_name}");
        };

        if entry.is_dir() {
            let trimmed = rest.trim_end_matches(['/', '\\']);
            if !trimmed.is_empty() {
                let norm = sanitize_relative_path(trimmed)?;
                if is_protected_path(&norm) {
                    bail!("archive tried to write into a protected user data path: {norm}");
                }
            }
            continue;
        }

        let norm = sanitize_relative_path(rest)?;
        if is_protected_path(&norm) {
            bail!("archive tried to write into a protected user data path: {norm}");
        }
        let key = norm.to_ascii_lowercase();
        if !manifest_seen.contains(&key) {
            bail!("archive contains an unlisted file: {norm}");
        }
        if !zip_runtime_files.insert(key) {
            bail!("archive contains a duplicate file entry: {norm}");
        }
    }

    for mf in &manifest.files {
        let key = mf.path.to_ascii_lowercase();
        if !zip_runtime_files.contains(&key) {
            bail!("archive is missing file {}", mf.path);
        }
    }

    Ok(())
}

/// Compares dotted numeric versions part by part. Missing parts count as 0,
/// and non-numeric parts count as 0 so this never panics.
pub fn compare_versions(a: &str, b: &str) -> Ordering {
    let pa: Vec<u64> = a
        .split('.')
        .map(|s| s.trim().parse::<u64>().unwrap_or(0))
        .collect();
    let pb: Vec<u64> = b
        .split('.')
        .map(|s| s.trim().parse::<u64>().unwrap_or(0))
        .collect();
    let max_len = pa.len().max(pb.len());
    for i in 0..max_len {
        let va = pa.get(i).copied().unwrap_or(0);
        let vb = pb.get(i).copied().unwrap_or(0);
        match va.cmp(&vb) {
            Ordering::Equal => continue,
            ord => return ord,
        }
    }
    Ordering::Equal
}

pub fn version_relation(payload_version: &str, existing_version: &str) -> Relation {
    match compare_versions(payload_version, existing_version) {
        Ordering::Greater => Relation::Upgrade,
        Ordering::Equal => Relation::Same,
        Ordering::Less => Relation::Downgrade,
    }
}

/// Compares two full `BuildInfo` records. Primary ordering uses dotted numeric
/// versions; if versions match but both records carry different non-empty
/// commit hashes and different RFC 3339 timestamps (for example, a same-minute
/// hotfix rebuild), `built_at` breaks the tie so updates are not misclassified
/// as already installed.
pub fn build_relation(payload: &BuildInfo, existing: &BuildInfo) -> Relation {
    match version_relation(&payload.version, &existing.version) {
        Relation::Same => {
            let p_commit = payload.commit.trim();
            let e_commit = existing.commit.trim();
            let p_time = payload.built_at.trim();
            let e_time = existing.built_at.trim();
            if !p_commit.is_empty()
                && !e_commit.is_empty()
                && !p_commit.eq_ignore_ascii_case(e_commit)
                && !p_time.is_empty()
                && !e_time.is_empty()
            {
                match p_time.cmp(e_time) {
                    Ordering::Greater => Relation::Upgrade,
                    Ordering::Less => Relation::Downgrade,
                    Ordering::Equal => Relation::Same,
                }
            } else {
                Relation::Same
            }
        }
        other => other,
    }
}
