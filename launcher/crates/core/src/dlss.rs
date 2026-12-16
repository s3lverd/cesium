//! On-demand NVIDIA DLSS runtime downloader and local importer.
//!
//! Cesium never bundles proprietary NVIDIA DLSS binaries (`nvngx_dlss.dll`,
//! `nvngx_dlssg.dll`). Instead, on NVIDIA GPUs when `bin/dlss/` is missing,
//! the launcher asks for explicit user consent before connecting to GitHub
//! (`github.com/NVIDIA/DLSS`) to fetch the pinned official SDK binaries with
//! SHA-256 verification and atomic writes, or lets the user import existing
//! DLLs from a local folder offline.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use cesium_launcher_api::{DlssDownloadProgress, DlssState, GpuVendor, Hardware, Problem};
use sha2::{Digest, Sha256};

/// Pinned official `NVIDIA/DLSS` commit (`DLSS 310.9.16 SDK`).
pub const DLSS_SDK_VERSION: &str = "310.9.16";
pub const DLSS_LICENSE_URL: &str =
    "https://github.com/NVIDIA/DLSS/blob/9981c6350dc58c0ce21f024fd65e31e851c31689/LICENSE.txt";
#[cfg_attr(not(windows), allow(dead_code))]
pub const DLSS_HOST: &str = "raw.githubusercontent.com";

#[cfg_attr(not(windows), allow(dead_code))]
pub struct DlssAsset {
    pub file_name: &'static str,
    pub path: &'static str,
    pub size_bytes: u64,
    pub sha256: &'static str,
}

pub const DLSS_ASSETS: &[DlssAsset] = &[
    DlssAsset {
        file_name: "nvngx_dlss.dll",
        path: "/NVIDIA/DLSS/9981c6350dc58c0ce21f024fd65e31e851c31689/lib/Windows_x86_64/rel/nvngx_dlss.dll",
        size_bytes: 58_956_912,
        sha256: "d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e",
    },
    DlssAsset {
        file_name: "nvngx_dlssg.dll",
        path: "/NVIDIA/DLSS/9981c6350dc58c0ce21f024fd65e31e851c31689/lib/Windows_x86_64/rel/nvngx_dlssg.dll",
        size_bytes: 7_506_544,
        sha256: "8d59d49b36410dd6b62fef2503a5871d347415bd85d943fa0848563a95dd50c7",
    },
];

/// Cancellation and single-flight guard for DLSS downloads.
#[derive(Default)]
pub struct DownloadControl {
    active: AtomicBool,
    cancelled: AtomicBool,
}

impl DownloadControl {
    pub fn try_begin(&self) -> bool {
        if self.active.swap(true, Ordering::AcqRel) {
            return false;
        }
        self.cancelled.store(false, Ordering::Release);
        true
    }

    pub fn finish(&self) {
        self.active.store(false, Ordering::Release);
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

/// Target folder where downloaded or imported DLSS DLLs are placed.
pub fn dlss_dir(install_dir: &Path) -> PathBuf {
    install_dir.join("bin").join("dlss")
}

fn has_valid_dll(dir: &Path, name: &str) -> bool {
    let p = dir.join(name);
    fs::metadata(&p).is_ok_and(|m| m.is_file() && m.len() >= 1024)
}

/// Inspects current DLSS availability for the given hardware and install folder.
pub fn inspect(install_dir: &Path, hw: &Hardware, downloading: bool) -> DlssState {
    let supported = hw
        .gpu
        .as_ref()
        .is_some_and(|g| g.vendor == GpuVendor::Nvidia && g.dxr_tier_1_1);
    let target = dlss_dir(install_dir);
    let resolved_dir = crate::runner::resolve_cesium_exe(install_dir)
        .and_then(|exe| crate::runner::resolve_optional_sdk_dir(install_dir, &exe, "dlss"))
        .unwrap_or_else(|| target.clone());

    let has_upscaler = has_valid_dll(&target, "nvngx_dlss.dll")
        || has_valid_dll(&resolved_dir, "nvngx_dlss.dll");
    let has_frame_gen = has_valid_dll(&target, "nvngx_dlssg.dll")
        || has_valid_dll(&resolved_dir, "nvngx_dlssg.dll");

    let mut download_bytes = 0u64;
    if !has_upscaler {
        download_bytes += DLSS_ASSETS[0].size_bytes;
    }
    if !has_frame_gen {
        download_bytes += DLSS_ASSETS[1].size_bytes;
    }

    DlssState {
        supported,
        has_upscaler,
        has_frame_gen,
        ready: has_upscaler && has_frame_gen,
        downloading,
        dir: target.display().to_string(),
        download_bytes,
        sdk_version: DLSS_SDK_VERSION.to_owned(),
        license_url: DLSS_LICENSE_URL.to_owned(),
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn problem(code: &str, message: impl Into<String>) -> Problem {
    Problem {
        code: code.to_owned(),
        message: message.into(),
    }
}

/// Replaces `dest` atomically from a completed temp file `tmp` in the same folder.
fn replace_file_atomic(tmp: &Path, dest: &Path) -> io::Result<()> {
    match fs::rename(tmp, dest) {
        Ok(()) => Ok(()),
        Err(_) => {
            if dest.exists() {
                let _ = fs::remove_file(dest);
            }
            fs::rename(tmp, dest)
        }
    }
}

/// Streams bytes from `reader` into a temp file beside `dest`, computing SHA-256
/// and checking cancellation and expected size/hash before committing atomically.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn verify_and_commit_stream<R: Read>(
    mut reader: R,
    dest: &Path,
    expected_size: u64,
    expected_sha256: &str,
    control: &DownloadControl,
    mut on_chunk: impl FnMut(u64),
) -> std::result::Result<(), Problem> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            problem(
                "dlss_io_error",
                format!("Could not create DLSS folder ({e}). Check folder permissions and try again."),
            )
        })?;
    }

    let file_name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("dlss.dll");
    let tmp = dest.with_file_name(format!("{file_name}.tmp.{}", std::process::id()));
    let _ = fs::remove_file(&tmp);

    let result = (|| -> std::result::Result<(), Problem> {
        let mut out = File::create(&tmp).map_err(|e| {
            problem(
                "dlss_io_error",
                format!("Could not write {file_name} ({e}). Check disk space and folder permissions."),
            )
        })?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 64 * 1024];
        let mut written = 0u64;

        loop {
            if control.is_cancelled() {
                return Err(problem("cancelled", "DLSS download was cancelled."));
            }
            let n = reader.read(&mut buf).map_err(|e| {
                problem(
                    "dlss_network_error",
                    format!("Connection interrupted while downloading {file_name} ({e}). Check your internet connection and try again."),
                )
            })?;
            if n == 0 {
                break;
            }
            written = written.saturating_add(n as u64);
            if written > expected_size {
                return Err(problem(
                    "dlss_size_mismatch",
                    format!(
                        "Downloaded {file_name} exceeded its expected size ({expected_size} bytes). The download was aborted."
                    ),
                ));
            }
            let slice = &buf[..n];
            out.write_all(slice).map_err(|e| {
                problem(
                    "dlss_io_error",
                    format!("Could not save {file_name} ({e}). Check free disk space and try again."),
                )
            })?;
            hasher.update(slice);
            on_chunk(written);
        }

        out.flush().map_err(|e| {
            problem("dlss_io_error", format!("Could not finish writing {file_name} ({e})."))
        })?;
        drop(out);

        if control.is_cancelled() {
            return Err(problem("cancelled", "DLSS download was cancelled."));
        }
        if written != expected_size {
            return Err(problem(
                "dlss_size_mismatch",
                format!(
                    "Downloaded {file_name} had an unexpected size ({written} bytes instead of {expected_size}). Please try again."
                ),
            ));
        }

        let actual_sha = hex_lower(&hasher.finalize());
        if !actual_sha.eq_ignore_ascii_case(expected_sha256) {
            return Err(problem(
                "dlss_hash_mismatch",
                format!(
                    "SHA-256 verification failed for {file_name}. The download was discarded for safety."
                ),
            ));
        }

        replace_file_atomic(&tmp, dest).map_err(|e| {
            problem(
                "dlss_io_error",
                format!("Could not place {file_name} into bin\\dlss ({e}). Close the game and try again."),
            )
        })?;
        Ok(())
    })();

    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Downloads any missing official NVIDIA DLSS DLLs from `github.com/NVIDIA/DLSS`
/// after the user has explicitly consented.
pub fn download_missing(
    install_dir: &Path,
    control: &DownloadControl,
    on_progress: &(dyn Fn(DlssDownloadProgress) + Sync),
) -> std::result::Result<(), Problem> {
    let target_dir = dlss_dir(install_dir);
    let missing: Vec<&DlssAsset> = DLSS_ASSETS
        .iter()
        .filter(|a| !has_valid_dll(&target_dir, a.file_name))
        .collect();

    if missing.is_empty() {
        return Ok(());
    }

    let total_bytes: u64 = missing.iter().map(|a| a.size_bytes).sum();
    let file_count = missing.len() as u32;
    let mut completed_before = 0u64;

    for (idx, asset) in missing.iter().enumerate() {
        if control.is_cancelled() {
            return Err(problem("cancelled", "DLSS download was cancelled."));
        }
        let file_index = idx as u32 + 1;
        on_progress(DlssDownloadProgress {
            file: asset.file_name.to_owned(),
            done_bytes: completed_before,
            total_bytes,
            file_index,
            file_count,
        });

        let dest = target_dir.join(asset.file_name);
        let mut last_emit = Instant::now()
            .checked_sub(Duration::from_secs(1))
            .unwrap_or_else(Instant::now);

        download_asset_to_file(asset, &dest, control, |file_written| {
            if last_emit.elapsed() >= Duration::from_millis(80) || file_written == asset.size_bytes {
                last_emit = Instant::now();
                on_progress(DlssDownloadProgress {
                    file: asset.file_name.to_owned(),
                    done_bytes: (completed_before + file_written).min(total_bytes),
                    total_bytes,
                    file_index,
                    file_count,
                });
            }
        })?;

        completed_before += asset.size_bytes;
        on_progress(DlssDownloadProgress {
            file: asset.file_name.to_owned(),
            done_bytes: completed_before.min(total_bytes),
            total_bytes,
            file_index,
            file_count,
        });
    }

    Ok(())
}

#[cfg(windows)]
fn download_asset_to_file(
    asset: &DlssAsset,
    dest: &Path,
    control: &DownloadControl,
    on_chunk: impl FnMut(u64),
) -> std::result::Result<(), Problem> {
    use std::ffi::c_void;
    use windows::Win32::Networking::WinHttp::{
        WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
        WINHTTP_FLAG_SECURE, WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_QUERY_STATUS_CODE,
        WinHttpCloseHandle, WinHttpConnect, WinHttpOpen, WinHttpOpenRequest, WinHttpQueryHeaders,
        WinHttpReadData, WinHttpReceiveResponse, WinHttpSendRequest, WinHttpSetTimeouts,
    };
    use windows::core::{HSTRING, PCWSTR, w};

    struct WinHttpGuard(*mut c_void);
    impl Drop for WinHttpGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let _ = WinHttpCloseHandle(self.0);
                }
            }
        }
    }

    struct WinHttpReader {
        request: *mut c_void,
    }
    impl Read for WinHttpReader {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let mut read = 0u32;
            let max_len = buf.len().min(u32::MAX as usize) as u32;
            unsafe {
                WinHttpReadData(self.request, buf.as_mut_ptr().cast(), max_len, &mut read)
                    .map_err(|e| io::Error::other(e.to_string()))?;
            }
            Ok(read as usize)
        }
    }

    let session_raw = unsafe {
        let h = WinHttpOpen(
            w!("Cesium-Launcher/1.0"),
            WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
            PCWSTR::null(),
            PCWSTR::null(),
            0,
        );
        if h.is_null() {
            WinHttpOpen(
                w!("Cesium-Launcher/1.0"),
                WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                PCWSTR::null(),
                PCWSTR::null(),
                0,
            )
        } else {
            h
        }
    };
    if session_raw.is_null() {
        return Err(problem(
            "dlss_network_error",
            "Could not initialize Windows networking (WinHTTP). Check your system network settings.",
        ));
    }
    let session = WinHttpGuard(session_raw);
    unsafe {
        let _ = WinHttpSetTimeouts(session.0, 15_000, 15_000, 30_000, 60_000);
    }

    let host_w = HSTRING::from(DLSS_HOST);
    let conn_raw = unsafe { WinHttpConnect(session.0, &host_w, 443, 0) };
    if conn_raw.is_null() {
        return Err(problem(
            "dlss_network_error",
            "Could not connect to GitHub (raw.githubusercontent.com). Check your internet connection.",
        ));
    }
    let conn = WinHttpGuard(conn_raw);

    let path_w = HSTRING::from(asset.path);
    let req_raw = unsafe {
        WinHttpOpenRequest(
            conn.0,
            w!("GET"),
            &path_w,
            PCWSTR::null(),
            PCWSTR::null(),
            std::ptr::null(),
            WINHTTP_FLAG_SECURE,
        )
    };
    if req_raw.is_null() {
        return Err(problem(
            "dlss_network_error",
            format!("Could not prepare download request for {}.", asset.file_name),
        ));
    }
    let req = WinHttpGuard(req_raw);

    unsafe {
        WinHttpSendRequest(req.0, None, None, 0, 0, 0).map_err(|e| {
            problem(
                "dlss_network_error",
                format!(
                    "Could not reach GitHub to download {} ({e}). Check your internet connection or firewall.",
                    asset.file_name
                ),
            )
        })?;
        WinHttpReceiveResponse(req.0, std::ptr::null_mut()).map_err(|e| {
            problem(
                "dlss_network_error",
                format!("No response from GitHub for {} ({e}).", asset.file_name),
            )
        })?;
    }

    let mut status_code: u32 = 0;
    let mut status_size = std::mem::size_of::<u32>() as u32;
    let status_ok = unsafe {
        WinHttpQueryHeaders(
            req.0,
            WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
            PCWSTR::null(),
            Some((&raw mut status_code).cast()),
            &mut status_size,
            std::ptr::null_mut(),
        )
        .is_ok()
    };
    if !status_ok || status_code != 200 {
        return Err(problem(
            "dlss_http_error",
            format!(
                "GitHub returned HTTP {status_code} for {}. Please try again later or import the DLLs manually.",
                asset.file_name
            ),
        ));
    }

    let reader = WinHttpReader { request: req.0 };
    verify_and_commit_stream(
        reader,
        dest,
        asset.size_bytes,
        asset.sha256,
        control,
        on_chunk,
    )
}

#[cfg(not(windows))]
fn download_asset_to_file(
    asset: &DlssAsset,
    _dest: &Path,
    _control: &DownloadControl,
    _on_chunk: impl FnMut(u64),
) -> std::result::Result<(), Problem> {
    Err(problem(
        "dlss_unsupported_os",
        format!(
            "Automatic download of {} from GitHub is only supported on Windows.",
            asset.file_name
        ),
    ))
}

/// Offline fallback: imports existing `nvngx_dlss.dll` (and optionally
/// `nvngx_dlssg.dll`) from a user-selected folder into `<install_dir>\bin\dlss`.
pub fn import_from_dir(install_dir: &Path, source_dir: &Path) -> Result<(usize, PathBuf)> {
    if !source_dir.is_dir() {
        bail!("The selected folder does not exist.");
    }
    let candidates = [
        source_dir.to_path_buf(),
        source_dir.join("dlss"),
        source_dir.join("bin").join("dlss"),
    ];
    let found_dir = candidates
        .iter()
        .find(|d| has_valid_dll(d, "nvngx_dlss.dll") || has_valid_dll(d, "nvngx_dlssg.dll"))
        .cloned()
        .ok_or_else(|| {
            anyhow::anyhow!(
                "No nvngx_dlss.dll or nvngx_dlssg.dll was found in that folder."
            )
        })?;

    let dest_dir = dlss_dir(install_dir);
    fs::create_dir_all(&dest_dir)
        .with_context(|| format!("could not create {}", dest_dir.display()))?;

    let mut copied = 0usize;
    for name in ["nvngx_dlss.dll", "nvngx_dlssg.dll"] {
        let src = found_dir.join(name);
        if fs::metadata(&src).is_ok_and(|m| m.is_file() && m.len() >= 1024) {
            let dest = dest_dir.join(name);
            let same_file = src == dest
                || fs::canonicalize(&src)
                    .ok()
                    .zip(fs::canonicalize(&dest).ok())
                    .is_some_and(|(a, b)| a == b);
            if !same_file {
                let tmp = dest.with_file_name(format!("{name}.tmp.{}", std::process::id()));
                let copy_res = fs::copy(&src, &tmp)
                    .with_context(|| format!("could not copy {name}"))
                    .and_then(|_| {
                        replace_file_atomic(&tmp, &dest)
                            .with_context(|| format!("could not install {name}"))
                    });
                if let Err(e) = copy_res {
                    let _ = fs::remove_file(&tmp);
                    return Err(e);
                }
            }
            copied += 1;
        }
    }

    if copied == 0 {
        bail!("No valid DLSS DLL files were found in that folder.");
    }
    Ok((copied, dest_dir))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cesium_launcher_api::{
        Controllers, Cpu, Gpu, Hardware, HardwareReadiness, RebarStatus, StorageKind,
    };
    use tempfile::tempdir;

    fn nvidia_hw() -> Hardware {
        Hardware {
            gpu: Some(Gpu {
                name: "NVIDIA GeForce RTX 4070 SUPER".into(),
                vendor: GpuVendor::Nvidia,
                vram_mb: 12_288,
                integrated: false,
                driver_version: Some("621.24".into()),
                dxr_tier_1_1: true,
            }),
            cpu: Cpu {
                name: "AMD Ryzen 9 5900X".into(),
                cores: 12,
                threads: 24,
                avx2: true,
                avx512: false,
            },
            ram_mb: 32_768,
            memory: None,
            displays: vec![],
            controllers: Controllers { xbox: 0, playstation: 0 },
            os: "Windows 11".into(),
            rebar: RebarStatus::Active,
            gpu_upload_heap: Some(true),
            game_storage: StorageKind::Ssd,
            cache_storage: StorageKind::Ssd,
            on_battery: false,
            hags_enabled: Some(true),
            readiness: HardwareReadiness::Strong,
        }
    }

    #[test]
    fn inspect_detects_missing_partial_and_ready_states() {
        let tmp = tempdir().unwrap();
        let hw = nvidia_hw();

        let s0 = inspect(tmp.path(), &hw, false);
        assert!(s0.supported);
        assert!(!s0.has_upscaler);
        assert!(!s0.has_frame_gen);
        assert!(!s0.ready);
        assert_eq!(s0.download_bytes, DLSS_ASSETS[0].size_bytes + DLSS_ASSETS[1].size_bytes);

        let dir = dlss_dir(tmp.path());
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("nvngx_dlss.dll"), vec![0x5Au8; 2048]).unwrap();

        let s1 = inspect(tmp.path(), &hw, false);
        assert!(s1.has_upscaler);
        assert!(!s1.has_frame_gen);
        assert!(!s1.ready);
        assert_eq!(s1.download_bytes, DLSS_ASSETS[1].size_bytes);

        fs::write(dir.join("nvngx_dlssg.dll"), vec![0xA5u8; 2048]).unwrap();
        let s2 = inspect(tmp.path(), &hw, false);
        assert!(s2.ready);
        assert_eq!(s2.download_bytes, 0);
    }

    #[test]
    fn verify_and_commit_accepts_matching_sha256_and_rejects_tampered_bytes() {
        let tmp = tempdir().unwrap();
        let dest = tmp.path().join("bin").join("dlss").join("nvngx_dlss.dll");
        let payload = vec![0x42u8; 4096];
        let mut h = Sha256::new();
        h.update(&payload);
        let expected_hash = hex_lower(&h.finalize());

        let ctrl = DownloadControl::default();
        let mut seen_bytes = 0u64;
        let ok = verify_and_commit_stream(
            payload.as_slice(),
            &dest,
            payload.len() as u64,
            &expected_hash,
            &ctrl,
            |n| seen_bytes = n,
        );
        assert!(ok.is_ok(), "{ok:?}");
        assert_eq!(seen_bytes, 4096);
        assert_eq!(fs::read(&dest).unwrap(), payload);

        // Tampered payload must fail and leave no temp file behind.
        let bad_dest = tmp.path().join("bin").join("dlss").join("nvngx_dlssg.dll");
        let mut bad = payload.clone();
        bad[10] ^= 0xFF;
        let err = verify_and_commit_stream(
            bad.as_slice(),
            &bad_dest,
            bad.len() as u64,
            &expected_hash,
            &ctrl,
            |_| {},
        )
        .unwrap_err();
        assert_eq!(err.code, "dlss_hash_mismatch");
        assert!(!bad_dest.exists());

        // Oversized stream must abort immediately without committing.
        let big = vec![0x42u8; 5000];
        let big_err = verify_and_commit_stream(
            big.as_slice(),
            &bad_dest,
            payload.len() as u64,
            &expected_hash,
            &ctrl,
            |_| {},
        )
        .unwrap_err();
        assert_eq!(big_err.code, "dlss_size_mismatch");
        assert!(!bad_dest.exists());
    }

    #[test]
    fn import_from_dir_copies_dlss_dlls_cleanly() {
        let src = tempdir().unwrap();
        let install = tempdir().unwrap();
        let nested = src.path().join("dlss");
        fs::create_dir_all(&nested).unwrap();
        fs::write(nested.join("nvngx_dlss.dll"), vec![1u8; 4096]).unwrap();
        fs::write(nested.join("nvngx_dlssg.dll"), vec![2u8; 4096]).unwrap();

        let (count, dest_dir) = import_from_dir(install.path(), src.path()).unwrap();
        assert_eq!(count, 2);
        assert!(dest_dir.join("nvngx_dlss.dll").is_file());
        assert!(dest_dir.join("nvngx_dlssg.dll").is_file());
    }
}
