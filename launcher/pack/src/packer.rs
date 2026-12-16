use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

pub const TRAILER_MAGIC: &[u8; 16] = b"CESIUM-PAYLD-001";
pub const TRAILER_LEN: u64 = 32;
pub const MANIFEST_ENTRY: &str = "cesium-manifest.json";
pub const RUNTIME_PREFIX: &str = "runtime/";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct PackBuildInfo {
    pub version: String,
    pub commit: String,
    pub branch: String,
    pub built_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct PackManifestFile {
    pub path: String,
    pub size: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct PackManifest {
    pub build: PackBuildInfo,
    pub files: Vec<PackManifestFile>,
    pub size_bytes: u64,
    pub file_count: u64,
}

#[derive(Debug, Clone)]
pub struct PackOptions {
    pub stub: PathBuf,
    pub runtime: PathBuf,
    pub out: PathBuf,
    pub build: PackBuildInfo,
}

#[derive(Debug, Clone)]
pub struct PackSummary {
    pub out_path: PathBuf,
    pub version: String,
    pub stub_bytes: u64,
    pub zip_bytes: u64,
    pub total_bytes: u64,
    pub file_count: u64,
    pub runtime_bytes: u64,
    pub skipped_count: u64,
}

/// Returns true if a normalized forward-slash relative path inside the runtime
/// folder should be skipped during packing (user data, local config, .bat files,
/// or installer metadata).
pub fn should_skip_runtime_path(rel_slash: &str) -> bool {
    let lower = rel_slash.to_ascii_lowercase();
    let trimmed = lower.trim_end_matches('/');

    // Skip directories and everything underneath them.
    const SKIP_DIRS: &[&str] = &[
        "cache",
        "data",
        "logs",
        "mods",
        "mfg",
        ".cesium",
        "bin/mfg",
        "bin/streamline",
        "bin/dittosr",
        "bin/shader-replace",
    ];
    for dir in SKIP_DIRS {
        if trimmed == *dir || trimmed.starts_with(&format!("{dir}/")) {
            return true;
        }
    }

    // Skip specific files.
    const SKIP_FILES: &[&str] = &[
        "game-dir.txt",
        "launcher.json",
        "options.ini",
        "user.env",
        "user.ps1",
        "cesium.exe",
        "bin/sdl3.dll",
    ];
    if SKIP_FILES.contains(&trimmed) {
        return true;
    }

    // Skip legacy .bat launcher scripts.
    if trimmed.ends_with(".bat") {
        return true;
    }

    false
}

pub fn validate_dotted_numeric_version(version: &str) -> Result<()> {
    if version.is_empty()
        || !version
            .split('.')
            .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
    {
        bail!("--version must be a dotted numeric version like 2026.12.13.1907 (got '{version}')");
    }
    Ok(())
}

/// Wrapper over a `Write + Seek` stream that presents `base` as offset 0 so
/// `ZipWriter` writes 0-based central directory offsets while streaming straight
/// after the stub executable.
struct OffsetWriter<W> {
    inner: W,
    base: u64,
}

impl<W: Write + Seek> OffsetWriter<W> {
    fn new(mut inner: W, base: u64) -> io::Result<Self> {
        inner.seek(SeekFrom::Start(base))?;
        Ok(Self { inner, base })
    }

    fn into_inner(self) -> W {
        self.inner
    }
}

impl<W: Write> Write for OffsetWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

impl<W: Seek> Seek for OffsetWriter<W> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let abs = match pos {
            SeekFrom::Start(n) => self.base.checked_add(n).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "seek offset overflow")
            })?,
            SeekFrom::Current(delta) => {
                let cur = self.inner.stream_position()?;
                let next = cur as i128 + delta as i128;
                if next < self.base as i128 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "seek before zip base offset",
                    ));
                }
                next as u64
            }
            SeekFrom::End(delta) => {
                let end = self.inner.seek(SeekFrom::End(0))?;
                let next = end as i128 + delta as i128;
                if next < self.base as i128 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "seek before zip base offset",
                    ));
                }
                next as u64
            }
        };
        let landed = self.inner.seek(SeekFrom::Start(abs))?;
        Ok(landed.saturating_sub(self.base))
    }
}

fn collect_runtime_files(
    root: &Path,
    rel: &str,
    out: &mut Vec<(String, PathBuf, u64)>,
    skipped: &mut u64,
) -> Result<()> {
    let dir = if rel.is_empty() {
        root.to_path_buf()
    } else {
        root.join(rel)
    };
    let mut entries: Vec<_> = fs::read_dir(&dir)
        .with_context(|| format!("reading directory {}", dir.display()))?
        .collect::<std::result::Result<Vec<_>, _>>()
        .with_context(|| format!("iterating directory {}", dir.display()))?;
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            bail!(
                "non-UTF-8 filename in runtime directory: {}",
                entry.path().display()
            );
        };
        if name_str.contains('\\') || name_str.contains('/') || name_str.contains(':') {
            bail!("unsafe filename in runtime directory: {name_str}");
        }

        let child_rel = if rel.is_empty() {
            name_str.to_string()
        } else {
            format!("{rel}/{name_str}")
        };

        if should_skip_runtime_path(&child_rel) {
            *skipped += 1;
            continue;
        }

        let path = entry.path();
        let meta = fs::symlink_metadata(&path)
            .with_context(|| format!("reading metadata for {}", path.display()))?;
        if meta.file_type().is_symlink() {
            *skipped += 1;
            continue;
        }
        if meta.is_dir() {
            collect_runtime_files(root, &child_rel, out, skipped)?;
        } else if meta.is_file() {
            out.push((child_rel, path, meta.len()));
        }
    }
    Ok(())
}

fn ensure_stub_has_no_trailer(stub_path: &Path) -> Result<u64> {
    let mut f = File::open(stub_path)
        .with_context(|| format!("opening stub executable {}", stub_path.display()))?;
    let len = f
        .metadata()
        .with_context(|| format!("reading metadata for {}", stub_path.display()))?
        .len();
    if len == 0 {
        bail!("stub executable {} is empty", stub_path.display());
    }
    if len >= TRAILER_LEN {
        f.seek(SeekFrom::End(-(TRAILER_LEN as i64)))?;
        let mut buf = [0u8; 32];
        f.read_exact(&mut buf)?;
        if &buf[..16] == TRAILER_MAGIC {
            bail!(
                "stub executable {} already has a packed setup payload attached",
                stub_path.display()
            );
        }
    }
    Ok(len)
}

pub fn pack_setup(opts: &PackOptions) -> Result<PackSummary> {
    validate_dotted_numeric_version(&opts.build.version)?;

    if !opts.stub.is_file() {
        bail!("stub executable not found: {}", opts.stub.display());
    }
    let stub_bytes = ensure_stub_has_no_trailer(&opts.stub)?;

    if !opts.runtime.is_dir() {
        bail!("runtime directory not found: {}", opts.runtime.display());
    }
    let cesium_exe = opts.runtime.join("bin").join("cesium.exe");
    if !cesium_exe.is_file() {
        bail!(
            "runtime directory is missing bin/cesium.exe: {}",
            cesium_exe.display()
        );
    }

    let mut files = Vec::new();
    let mut skipped_count = 0u64;
    collect_runtime_files(&opts.runtime, "", &mut files, &mut skipped_count)?;
    if files.is_empty() {
        bail!("no runtime files collected from {}", opts.runtime.display());
    }

    if let Some(parent) = opts.out.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("creating output directory {}", parent.display()))?;
    }

    let tmp_out = opts.out.with_extension(format!(
        "{}.tmp.{}",
        opts.out
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("exe"),
        std::process::id()
    ));

    let result = write_packed_file(&tmp_out, &opts.stub, stub_bytes, &files, &opts.build);
    match result {
        Ok((zip_bytes, runtime_bytes, file_count)) => {
            if opts.out.exists() {
                let _ = fs::remove_file(&opts.out);
            }
            fs::rename(&tmp_out, &opts.out).with_context(|| {
                format!(
                    "moving finished setup executable into {}",
                    opts.out.display()
                )
            })?;
            Ok(PackSummary {
                out_path: opts.out.clone(),
                version: opts.build.version.clone(),
                stub_bytes,
                zip_bytes,
                total_bytes: stub_bytes + zip_bytes + TRAILER_LEN,
                file_count,
                runtime_bytes,
                skipped_count,
            })
        }
        Err(e) => {
            let _ = fs::remove_file(&tmp_out);
            Err(e)
        }
    }
}

fn write_packed_file(
    tmp_out: &Path,
    stub_path: &Path,
    stub_bytes: u64,
    files: &[(String, PathBuf, u64)],
    build: &PackBuildInfo,
) -> Result<(u64, u64, u64)> {
    let mut out_file = File::create(tmp_out)
        .with_context(|| format!("creating output file {}", tmp_out.display()))?;

    // 1. Copy stub bytes verbatim.
    {
        let mut stub_file = File::open(stub_path)?;
        let copied = io::copy(&mut stub_file, &mut out_file)
            .with_context(|| format!("copying stub executable {}", stub_path.display()))?;
        if copied != stub_bytes {
            bail!("stub size changed while reading ({copied} != {stub_bytes})");
        }
    }

    // 2. Stream zip payload directly after stub bytes with 0-based zip offsets.
    let zip_offset = stub_bytes;
    let offset_writer = OffsetWriter::new(out_file, zip_offset)?;
    let mut zip = ZipWriter::new(offset_writer);
    let zip_opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

    let mut manifest_files = Vec::with_capacity(files.len());
    let mut runtime_bytes = 0u64;

    for (rel, full_path, expected_size) in files {
        let entry_name = format!("{RUNTIME_PREFIX}{rel}");
        zip.start_file(&entry_name, zip_opts)
            .with_context(|| format!("starting zip entry {entry_name}"))?;
        let mut src = File::open(full_path)
            .with_context(|| format!("opening runtime file {}", full_path.display()))?;
        let written = io::copy(&mut src, &mut zip)
            .with_context(|| format!("compressing runtime file {}", full_path.display()))?;
        if written != *expected_size {
            bail!(
                "file size changed while packing {}: expected {expected_size}, read {written}",
                full_path.display()
            );
        }
        runtime_bytes = runtime_bytes.saturating_add(written);
        manifest_files.push(PackManifestFile {
            path: rel.clone(),
            size: written,
        });
    }

    let manifest = PackManifest {
        build: build.clone(),
        file_count: manifest_files.len() as u64,
        size_bytes: runtime_bytes,
        files: manifest_files,
    };
    let manifest_json = serde_json::to_vec_pretty(&manifest)?;
    zip.start_file(MANIFEST_ENTRY, zip_opts)
        .context("starting manifest zip entry")?;
    zip.write_all(&manifest_json)
        .context("writing manifest zip entry")?;

    let offset_writer = zip.finish().context("finishing zip archive")?;
    let mut out_file = offset_writer.into_inner();
    let end_of_zip = out_file.seek(SeekFrom::End(0))?;
    let zip_length = end_of_zip
        .checked_sub(zip_offset)
        .ok_or_else(|| anyhow::anyhow!("zip end before zip offset"))?;

    // 3. Write 32-byte trailer: magic (16) + zip_offset (u64 LE) + zip_length (u64 LE).
    out_file.write_all(TRAILER_MAGIC)?;
    out_file.write_all(&zip_offset.to_le_bytes())?;
    out_file.write_all(&zip_length.to_le_bytes())?;
    out_file.flush()?;
    out_file.sync_all()?;

    Ok((zip_length, runtime_bytes, manifest.file_count))
}
