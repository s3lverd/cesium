//! One-click diagnostic and maintenance tools plus file/folder reveal.

use std::fs;
use std::path::{Path, PathBuf};

use cesium_launcher_api::{GpuVendor, Hardware, ToolDef, ToolResult};

use crate::config::LauncherConfig;
use crate::runner::exit_code_u32;
use crate::settings::recommended_nv_heap_mb;

#[cfg_attr(not(windows), allow(dead_code))]
pub const VCREDIST_URL: &str = "https://aka.ms/vs/17/release/vc_redist.x64.exe";

/// Cached result of querying `cesium.exe nv-profile` (read-only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(windows), allow(dead_code))]
pub enum NvHeapStatus {
    /// Driver default (512 MiB, not set in a profile).
    Default,
    /// Explicitly configured to `mb` MiB.
    Set(u32),
    /// Could not be queried (non-Windows, missing exe, or driver error).
    Unknown,
}

/// Parses `cesium.exe nv-profile` stdout for the shader heap setting.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn parse_nv_profile_output(output: &str) -> NvHeapStatus {
    const NEEDLE: &str = "shader heap";
    for line in output.lines() {
        let lower = line.to_ascii_lowercase();
        let mut search_from = 0usize;
        while let Some(rel) = lower[search_from..].find(NEEDLE) {
            let after_idx = search_from + rel + NEEDLE.len();
            search_from = after_idx;

            // Isolate just the value for this field (up to the next `,` or `;`),
            // so later fields like `, dxcache dir not set` cannot poison it, and
            // skip occurrences inside quoted profile names like `"Cesium (shader heap)"`.
            let after = &lower[after_idx..];
            let clause = after
                .split([',', ';'])
                .next()
                .unwrap_or(after)
                .trim_start();
            let clause = clause.strip_prefix(':').unwrap_or(clause).trim_start();

            if clause.starts_with("not set") {
                return NvHeapStatus::Default;
            }

            // Parse `<number> [mib|mb]`, including fractional MiB like `1.75 mib`.
            let num_end = clause
                .bytes()
                .take_while(|b| b.is_ascii_digit() || *b == b'.')
                .count();
            if num_end == 0 {
                continue;
            }
            let num_str = &clause[..num_end];
            let unit_rest = clause[num_end..].trim_start();
            if !(unit_rest.starts_with("mib") || unit_rest.starts_with("mb")) {
                continue;
            }
            if let Ok(val) = num_str.parse::<f64>()
                && val.is_finite()
                && val > 0.0
            {
                let mb = val.round() as u32;
                if mb > 0 {
                    return NvHeapStatus::Set(mb);
                }
            }
        }
    }
    NvHeapStatus::Unknown
}

/// Extracts the generated `.zip` path from `cesium.exe zip-logs` stdout.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn parse_zip_logs_output(output: &str) -> Option<String> {
    for line in output.lines().rev() {
        let trimmed = line.trim();
        if !trimmed.to_ascii_lowercase().contains(".zip") {
            continue;
        }
        if let Some((_, after)) = trimmed.split_once("): ") {
            let candidate = after.trim().trim_matches('"');
            if candidate.to_ascii_lowercase().ends_with(".zip") {
                return Some(candidate.to_owned());
            }
        }
        if let Some((_, after)) = trimmed.split_once(": ") {
            let candidate = after.trim().trim_matches('"');
            if candidate.to_ascii_lowercase().ends_with(".zip") {
                return Some(candidate.to_owned());
            }
        }
        let candidate = trimmed.trim_matches('"');
        if candidate.to_ascii_lowercase().ends_with(".zip") {
            return Some(candidate.to_owned());
        }
    }
    None
}

/// Queries `bin\cesium.exe nv-profile` read-only on Windows.
pub fn query_nv_heap(install_dir: &Path, hw: &Hardware) -> NvHeapStatus {
    if !hw.gpu.as_ref().is_some_and(|g| g.vendor == GpuVendor::Nvidia) {
        return NvHeapStatus::Unknown;
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        use std::process::Command;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;

        let Some(exe) = crate::runner::resolve_cesium_exe(install_dir) else {
            return NvHeapStatus::Unknown;
        };
        let Ok(out) = Command::new(&exe)
            .arg("nv-profile")
            .current_dir(install_dir)
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        else {
            return NvHeapStatus::Unknown;
        };
        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        parse_nv_profile_output(&combined)
    }
    #[cfg(not(windows))]
    {
        let _ = install_dir;
        NvHeapStatus::Unknown
    }
}

/// Reads Windows `TdrDelay` (seconds) from HKLM read-only.
pub fn read_tdr_delay() -> Option<u32> {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::ERROR_SUCCESS;
        use windows::Win32::System::Registry::{
            HKEY, HKEY_LOCAL_MACHINE, KEY_READ, REG_DWORD, REG_VALUE_TYPE, RegCloseKey,
            RegOpenKeyExW, RegQueryValueExW,
        };
        use windows::core::w;

        let mut key = HKEY::default();
        let status = unsafe {
            RegOpenKeyExW(
                HKEY_LOCAL_MACHINE,
                w!("SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers"),
                Some(0),
                KEY_READ,
                &mut key,
            )
        };
        if status != ERROR_SUCCESS {
            return None;
        }
        let mut kind = REG_VALUE_TYPE(0);
        let mut val: u32 = 0;
        let mut len: u32 = std::mem::size_of::<u32>() as u32;
        let res = unsafe {
            RegQueryValueExW(
                key,
                w!("TdrDelay"),
                None,
                Some(&mut kind),
                Some(&mut val as *mut u32 as *mut u8),
                Some(&mut len),
            )
        };
        let _ = unsafe { RegCloseKey(key) };
        if res == ERROR_SUCCESS && kind == REG_DWORD {
            Some(val)
        } else {
            None
        }
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Deletes only `cache\shaders`, `cache\pipelines`, and `cache\safe-pipelines`.
#[cfg_attr(not(windows), allow(dead_code))]
/// Refuses when the install folder, `cache` or a subfolder is a symlink or
/// junction, so a link can never point the delete somewhere else.
pub fn clear_cache_dirs(install_dir: &Path) -> std::io::Result<()> {
    let cache = install_dir.join("cache");
    let refuse = |p: &Path| {
        std::io::Error::other(format!(
            "{} is a link to another folder, so it was left alone. Delete the shader cache by hand.",
            p.display()
        ))
    };
    for p in [install_dir, cache.as_path()] {
        match fs::symlink_metadata(p) {
            Ok(m) if m.file_type().is_symlink() || is_reparse_point(&m) => return Err(refuse(p)),
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e),
        }
    }
    for sub in ["shaders", "pipelines", "safe-pipelines"] {
        let p = cache.join(sub);
        match fs::symlink_metadata(&p) {
            Ok(m) if m.file_type().is_symlink() || is_reparse_point(&m) => return Err(refuse(&p)),
            Ok(m) if m.is_dir() => fs::remove_dir_all(&p)?,
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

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

/// Builds the list of tools shown on the Tools page.
pub fn list_tools(
    install_dir: &Path,
    hw: &Hardware,
    cfg: &LauncherConfig,
    game_dir: Option<&str>,
    running: bool,
    preparing: bool,
    nv_heap: NvHeapStatus,
) -> Vec<ToolDef> {
    let mut tools = Vec::new();
    let last_code = cfg.last_exit.as_ref().map(exit_code_u32);
    let device_removed = matches!(last_code, Some(0x887A_0005 | 0x887A_0006));
    let missing_vcredist = matches!(last_code, Some(0xC000_0135));
    let crashed = cfg.last_exit.as_ref().is_some_and(|e| e.crashed);
    let has_cesium_exe = !cfg!(windows) || crate::runner::resolve_cesium_exe(install_dir).is_some();

    // 1. NVIDIA shader memory (NVIDIA only)
    if let Some(gpu) = &hw.gpu
        && gpu.vendor == GpuVendor::Nvidia
    {
        let rec_mb = recommended_nv_heap_mb(gpu.vram_mb);
        let (status, below) = match nv_heap {
            NvHeapStatus::Default => (Some("Driver default (512 MB)".into()), true),
            NvHeapStatus::Set(mb) => (Some(format!("Set to {mb} MB")), mb < rec_mb),
            NvHeapStatus::Unknown => (None, device_removed),
        };
        let disabled_reason = if running {
            Some("Close the game before changing NVIDIA driver settings.".into())
        } else if !has_cesium_exe {
            Some("bin\\cesium.exe was not found in the install folder.".into())
        } else {
            None
        };
        tools.push(ToolDef {
            id: "nv_heap".into(),
            label: "NVIDIA shader memory".into(),
            help: "Gives the NVIDIA driver more memory for shaders. Stops most graphics driver resets.".into(),
            action: format!("Set to {rec_mb} MB"),
            needs_admin: true,
            status,
            suggested: below,
            disabled_reason,
            confirm: None,
        });
    }

    // 2. Windows Security exclusion
    tools.push(ToolDef {
        id: "defender".into(),
        label: "Windows Security exclusion".into(),
        help: "Stops Windows Security scanning the shader cache. The first start writes about 75,000 files there, and scanning them costs a few percent of processor time.".into(),
        action: if cfg.defender_excluded { "Remove" } else { "Add" }.into(),
        needs_admin: true,
        status: Some(if cfg.defender_excluded { "Added" } else { "Not added" }.into()),
        suggested: false,
        disabled_reason: None,
        confirm: None,
    });

    // 3. Bug report zip
    tools.push(ToolDef {
        id: "zip_logs".into(),
        label: "Bug report zip".into(),
        help: "Packages your play log, crash log, and settings into one zip file for support.".into(),
        action: "Make zip".into(),
        needs_admin: false,
        status: None,
        suggested: crashed,
        disabled_reason: if has_cesium_exe {
            None
        } else {
            Some("bin\\cesium.exe was not found in the install folder.".into())
        },
        confirm: None,
    });

    // 4. Open save folder
    tools.push(ToolDef {
        id: "open_saves".into(),
        label: "Save folder".into(),
        help: "Opens the folder holding your game saves and profile data.".into(),
        action: "Open".into(),
        needs_admin: false,
        status: None,
        suggested: false,
        disabled_reason: None,
        confirm: None,
    });

    // 5. Open logs folder
    tools.push(ToolDef {
        id: "open_logs".into(),
        label: "Logs folder".into(),
        help: "Opens the folder holding play logs and bug report zips.".into(),
        action: "Open".into(),
        needs_admin: false,
        status: None,
        suggested: false,
        disabled_reason: None,
        confirm: None,
    });

    // 5. Open install folder
    tools.push(ToolDef {
        id: "open_folder".into(),
        label: "Install folder".into(),
        help: "Opens the Cesium folder with saves, mods, and configuration files.".into(),
        action: "Open".into(),
        needs_admin: false,
        status: None,
        suggested: false,
        disabled_reason: None,
        confirm: None,
    });

    // 6. Open mods folder
    tools.push(ToolDef {
        id: "open_mods".into(),
        label: "Mods folder".into(),
        help: "Opens the folder where .dll and .asi mods are stored.".into(),
        action: "Open".into(),
        needs_admin: false,
        status: None,
        suggested: false,
        disabled_reason: None,
        confirm: None,
    });

    // 7. Open game folder
    let game_exists = game_dir.is_some_and(|d| Path::new(d).is_dir());
    tools.push(ToolDef {
        id: "open_game".into(),
        label: "Game folder".into(),
        help: "Opens the selected game folder.".into(),
        action: "Open".into(),
        needs_admin: false,
        status: None,
        suggested: false,
        disabled_reason: if game_exists {
            None
        } else {
            Some("Select a valid game folder first.".into())
        },
        confirm: None,
    });

    // 7. Clear shader cache
    let cache = install_dir.join("cache");
    let has_cache = cache.join("shaders").exists()
        || cache.join("pipelines").exists()
        || cache.join("safe-pipelines").exists();
    tools.push(ToolDef {
        id: "clear_cache".into(),
        label: "Clear shader cache".into(),
        help: "Deletes translated shaders and graphics pipelines so Cesium builds them fresh from your game files.".into(),
        action: "Clear".into(),
        needs_admin: false,
        status: Some(if has_cache { "Present" } else { "Empty" }.into()),
        suggested: false,
        disabled_reason: if running {
            Some("Close the game before deleting the shader cache.".into())
        } else if preparing {
            Some("Wait for shader preparation to finish or cancel it first.".into())
        } else {
            None
        },
        confirm: Some(
            "Delete translated shaders and pipelines? Cesium will rebuild them from your game files before the next run.".into(),
        ),
    });

    // 8. Longer GPU timeout (TDR)
    let tdr_secs = read_tdr_delay();
    let tdr_status = match tdr_secs {
        Some(s) => Some(format!("Set to {s} s")),
        None if cfg!(windows) => Some("Windows default (2 s)".into()),
        None => None,
    };
    let tdr_low = tdr_secs.unwrap_or(2) < 10;
    tools.push(ToolDef {
        id: "tdr".into(),
        label: "Longer GPU timeout".into(),
        help: "Gives the graphics card 10 seconds instead of 2 before Windows resets it. Takes effect after a restart.".into(),
        action: "Apply".into(),
        needs_admin: true,
        status: tdr_status,
        suggested: device_removed && tdr_low,
        disabled_reason: if has_cesium_exe {
            None
        } else {
            Some("bin\\cesium.exe was not found in the install folder.".into())
        },
        confirm: Some(
            "Raise Windows GPU timeout to 10 seconds? Restart Windows afterward for it to take effect.".into(),
        ),
    });

    // 9. Visual C++ runtime
    tools.push(ToolDef {
        id: "vcredist".into(),
        label: "Visual C++ runtime".into(),
        help: "Downloads the Microsoft Visual C++ 2015-2022 x64 runtime required by the game.".into(),
        action: "Download".into(),
        needs_admin: false,
        status: None,
        suggested: missing_vcredist,
        disabled_reason: None,
        confirm: None,
    });

    tools
}

/// Runs a tool by id. On non-Windows hosts, always returns
/// `ToolResult { ok: false, message: "Needs Windows.", path: None }`.
pub fn run_tool(
    id: &str,
    install_dir: &Path,
    hw: &Hardware,
    cfg: &mut LauncherConfig,
    game_dir: Option<&str>,
    running: bool,
    cached_nv_heap: &mut NvHeapStatus,
) -> ToolResult {
    #[cfg(not(windows))]
    {
        let _ = (id, install_dir, hw, cfg, game_dir, running, cached_nv_heap);
        ToolResult {
            ok: false,
            message: "Needs Windows.".into(),
            path: None,
        }
    }
    #[cfg(windows)]
    {
        win::run_tool(id, install_dir, hw, cfg, game_dir, running, cached_nv_heap)
    }
}

/// Resolves the title's save folder (`data\<TitleId>`), falling back to
/// `data\` when no game folder with a valid TitleId is selected.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn resolve_saves_dir(install_dir: &Path, game_dir: Option<&str>) -> PathBuf {
    let data_dir = install_dir.join("data");
    let tid = crate::game::title_id(game_dir);
    if tid != crate::game::DEFAULT_TITLE_ID {
        data_dir.join(tid)
    } else {
        data_dir
    }
}

/// Shows a file selected in Explorer/Finder, or opens a folder.
pub fn reveal(path: &Path) -> anyhow::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        use std::process::Command;

        if path.is_dir() {
            Command::new("explorer.exe").arg(path).spawn()?;
        } else {
            let escaped = path.display().to_string().replace('"', "");
            Command::new("explorer.exe")
                .raw_arg(format!("/select,\"{escaped}\""))
                .spawn()?;
        }
        Ok(())
    }
    #[cfg(target_os = "macos")]
    {
        use std::process::Command;
        if path.is_dir() {
            Command::new("open").arg(path).spawn()?;
        } else {
            Command::new("open").arg("-R").arg(path).spawn()?;
        }
        Ok(())
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        use std::process::Command;
        let target = if path.is_dir() {
            path
        } else {
            path.parent().unwrap_or(path)
        };
        Command::new("xdg-open").arg(target).spawn()?;
        Ok(())
    }
}

#[cfg(windows)]
mod win {
    use std::fs;
    use std::mem::size_of;
    use std::os::windows::process::CommandExt;
    use std::path::Path;
    use std::process::Command;

    use cesium_launcher_api::{GpuVendor, Hardware, ToolResult};
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::System::Threading::{GetExitCodeProcess, INFINITE, WaitForSingleObject};
    use windows::Win32::UI::Shell::{SEE_MASK_NOCLOSEPROCESS, SHELLEXECUTEINFOW, ShellExecuteExW};
    use windows::Win32::UI::WindowsAndMessaging::SW_HIDE;
    use windows::core::{PCWSTR, w};

    use super::{
        NvHeapStatus, VCREDIST_URL, clear_cache_dirs, parse_zip_logs_output, query_nv_heap,
        resolve_saves_dir, reveal,
    };
    use crate::config::LauncherConfig;
    use crate::settings::recommended_nv_heap_mb;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(Some(0)).collect()
    }

    fn run_elevated(file: &str, params: &str, dir: &Path) -> Result<u32, String> {
        let file_w = to_wide(file);
        let params_w = to_wide(params);
        let dir_w = to_wide(&dir.display().to_string());

        let mut info = SHELLEXECUTEINFOW {
            cbSize: size_of::<SHELLEXECUTEINFOW>() as u32,
            fMask: SEE_MASK_NOCLOSEPROCESS,
            lpVerb: w!("runas"),
            lpFile: PCWSTR(file_w.as_ptr()),
            lpParameters: PCWSTR(params_w.as_ptr()),
            lpDirectory: PCWSTR(dir_w.as_ptr()),
            nShow: SW_HIDE.0,
            ..Default::default()
        };

        if unsafe { ShellExecuteExW(&mut info) }.is_err() {
            return Err(
                "Administrator permission was cancelled or denied. Approve the prompt to apply this change."
                    .into(),
            );
        }

        let mut code: u32 = 1;
        if !info.hProcess.is_invalid() {
            unsafe {
                let _ = WaitForSingleObject(info.hProcess, INFINITE);
                let _ = GetExitCodeProcess(info.hProcess, &mut code);
                let _ = CloseHandle(info.hProcess);
            }
        }
        Ok(code)
    }

    pub fn run_tool(
        id: &str,
        install_dir: &Path,
        hw: &Hardware,
        cfg: &mut LauncherConfig,
        game_dir: Option<&str>,
        running: bool,
        cached_nv_heap: &mut NvHeapStatus,
    ) -> ToolResult {
        match id {
            "nv_heap" => {
                let Some(gpu) = &hw.gpu else {
                    return ToolResult {
                        ok: false,
                        message: "No NVIDIA graphics card was detected.".into(),
                        path: None,
                    };
                };
                if gpu.vendor != GpuVendor::Nvidia {
                    return ToolResult {
                        ok: false,
                        message: "NVIDIA shader memory only applies to NVIDIA graphics cards.".into(),
                        path: None,
                    };
                }
                if running {
                    return ToolResult {
                        ok: false,
                        message: "Close the game before changing NVIDIA driver settings.".into(),
                        path: None,
                    };
                }
                let Some(exe) = crate::runner::resolve_cesium_exe(install_dir) else {
                    return ToolResult {
                        ok: false,
                        message: "cesium.exe is missing. Build it with .\\build.ps1 or reinstall Cesium.".into(),
                        path: None,
                    };
                };
                let rec = recommended_nv_heap_mb(gpu.vram_mb);
                let params = format!("nv-profile --mb {rec}");
                match run_elevated(&exe.display().to_string(), &params, install_dir) {
                    Ok(0) => {
                        *cached_nv_heap = query_nv_heap(install_dir, hw);
                        ToolResult {
                            ok: true,
                            message: format!("Set NVIDIA shader memory to {rec} MB."),
                            path: None,
                        }
                    }
                    Ok(code) => ToolResult {
                        ok: false,
                        message: format!(
                            "NVIDIA profile update failed with exit code {code}. Update your NVIDIA driver and try again."
                        ),
                        path: None,
                    },
                    Err(msg) => ToolResult {
                        ok: false,
                        message: msg,
                        path: None,
                    },
                }
            }
            "defender" => {
                let pipelines = install_dir.join("cache").join("pipelines");
                let _ = fs::create_dir_all(&pipelines);
                let escaped = pipelines.display().to_string().replace('\'', "''");
                let removing = cfg.defender_excluded;
                let ps_cmd = if removing {
                    format!("Remove-MpPreference -ExclusionPath '{escaped}' -ErrorAction Stop")
                } else {
                    format!("Add-MpPreference -ExclusionPath '{escaped}' -ErrorAction Stop")
                };
                let params = format!(
                    "-NoProfile -ExecutionPolicy Bypass -Command \"{ps_cmd}\""
                );
                match run_elevated("powershell.exe", &params, install_dir) {
                    Ok(0) => {
                        cfg.defender_excluded = !removing;
                        let _ = cfg.save(install_dir);
                        let msg = if cfg.defender_excluded {
                            "Added the Windows Security exclusion for cache\\pipelines."
                        } else {
                            "Removed the Windows Security exclusion for cache\\pipelines."
                        };
                        ToolResult {
                            ok: true,
                            message: msg.into(),
                            path: None,
                        }
                    }
                    Ok(code) => ToolResult {
                        ok: false,
                        message: format!(
                            "Windows Security returned exit code {code}. Check Windows Security settings and try again."
                        ),
                        path: None,
                    },
                    Err(msg) => ToolResult {
                        ok: false,
                        message: msg,
                        path: None,
                    },
                }
            }
            "zip_logs" => {
                let Some(exe) = crate::runner::resolve_cesium_exe(install_dir) else {
                    return ToolResult {
                        ok: false,
                        message: "cesium.exe is missing. Build it with .\\build.ps1 or reinstall Cesium.".into(),
                        path: None,
                    };
                };
                let play_log = install_dir.join("logs").join("play.log");
                let mut cmd = Command::new(&exe);
                cmd.arg("zip-logs");
                if play_log.is_file() {
                    cmd.arg("--play-log").arg(&play_log);
                }
                cmd.current_dir(install_dir)
                    .creation_flags(CREATE_NO_WINDOW);
                match cmd.output() {
                    Ok(out) if out.status.success() => {
                        let text = String::from_utf8_lossy(&out.stdout);
                        if let Some(zip_path) = parse_zip_logs_output(&text) {
                            ToolResult {
                                ok: true,
                                message: format!("Saved bug report zip to {zip_path}."),
                                path: Some(zip_path),
                            }
                        } else {
                            let logs_dir = install_dir.join("logs").display().to_string();
                            ToolResult {
                                ok: true,
                                message: "Created the bug report zip in the logs folder.".into(),
                                path: Some(logs_dir),
                            }
                        }
                    }
                    Ok(out) => {
                        let err = String::from_utf8_lossy(&out.stderr).trim().to_owned();
                        ToolResult {
                            ok: false,
                            message: if err.is_empty() {
                                "Could not create the bug report zip. Open the logs folder manually.".into()
                            } else {
                                format!("Could not create the bug report zip: {err}")
                            },
                            path: None,
                        }
                    }
                    Err(e) => ToolResult {
                        ok: false,
                        message: format!("Could not run bin\\cesium.exe: {e}."),
                        path: None,
                    },
                }
            }
            "open_saves" => {
                let saves_dir = resolve_saves_dir(install_dir, game_dir);
                if let Err(e) = fs::create_dir_all(&saves_dir)
                    && !saves_dir.is_dir()
                {
                    return ToolResult {
                        ok: false,
                        message: format!("Could not open the save folder: {e}."),
                        path: None,
                    };
                }
                match reveal(&saves_dir) {
                    Ok(()) => ToolResult {
                        ok: true,
                        message: "Opened the save folder.".into(),
                        path: Some(saves_dir.display().to_string()),
                    },
                    Err(e) => ToolResult {
                        ok: false,
                        message: format!("Could not open the save folder: {e}."),
                        path: None,
                    },
                }
            }
            "open_logs" => {
                let logs = install_dir.join("logs");
                let _ = fs::create_dir_all(&logs);
                match reveal(&logs) {
                    Ok(()) => ToolResult {
                        ok: true,
                        message: "Opened the logs folder.".into(),
                        path: Some(logs.display().to_string()),
                    },
                    Err(e) => ToolResult {
                        ok: false,
                        message: format!("Could not open the logs folder: {e}."),
                        path: None,
                    },
                }
            }
            "open_folder" => match reveal(install_dir) {
                Ok(()) => ToolResult {
                    ok: true,
                    message: "Opened the install folder.".into(),
                    path: Some(install_dir.display().to_string()),
                },
                Err(e) => ToolResult {
                    ok: false,
                    message: format!("Could not open the install folder: {e}."),
                    path: None,
                },
            },
            "open_mods" => {
                let mods_dir = install_dir.join("mods");
                let _ = fs::create_dir_all(&mods_dir);
                match reveal(&mods_dir) {
                    Ok(()) => ToolResult {
                        ok: true,
                        message: "Opened the mods folder.".into(),
                        path: Some(mods_dir.display().to_string()),
                    },
                    Err(e) => ToolResult {
                        ok: false,
                        message: format!("Could not open the mods folder: {e}."),
                        path: None,
                    },
                }
            }
            "open_game" => {
                let Some(dir) = game_dir.filter(|d| Path::new(d).is_dir()) else {
                    return ToolResult {
                        ok: false,
                        message: "Select a valid game folder first.".into(),
                        path: None,
                    };
                };
                match reveal(Path::new(dir)) {
                    Ok(()) => ToolResult {
                        ok: true,
                        message: "Opened the game folder.".into(),
                        path: Some(dir.to_owned()),
                    },
                    Err(e) => ToolResult {
                        ok: false,
                        message: format!("Could not open the game folder: {e}."),
                        path: None,
                    },
                }
            }
            "clear_cache" => {
                if running {
                    return ToolResult {
                        ok: false,
                        message: "Close the game before deleting the shader cache.".into(),
                        path: None,
                    };
                }
                match clear_cache_dirs(install_dir) {
                    Ok(()) => ToolResult {
                        ok: true,
                        message: "Deleted compiled shaders and pipelines. The next start will rebuild them.".into(),
                        path: None,
                    },
                    Err(e) => ToolResult {
                        ok: false,
                        message: format!(
                            "Could not delete the shader cache: {e}. Close any app using those files and try again."
                        ),
                        path: None,
                    },
                }
            }
            "tdr" => {
                let Some(exe) = crate::runner::resolve_cesium_exe(install_dir) else {
                    return ToolResult {
                        ok: false,
                        message: "cesium.exe is missing. Build it with .\\build.ps1 or reinstall Cesium.".into(),
                        path: None,
                    };
                };
                match run_elevated(&exe.display().to_string(), "tdr --delay 10", install_dir) {
                    Ok(0) => ToolResult {
                        ok: true,
                        message: "Raised Windows GPU timeout to 10 seconds. Restart Windows for it to take effect.".into(),
                        path: None,
                    },
                    Ok(code) => ToolResult {
                        ok: false,
                        message: format!("Updating GPU timeout failed with exit code {code}."),
                        path: None,
                    },
                    Err(msg) => ToolResult {
                        ok: false,
                        message: msg,
                        path: None,
                    },
                }
            }
            "vcredist" => {
                let _ = Command::new("rundll32.exe")
                    .args(["url.dll,FileProtocolHandler", VCREDIST_URL])
                    .creation_flags(CREATE_NO_WINDOW)
                    .spawn();
                ToolResult {
                    ok: true,
                    message: "Opened the Visual C++ x64 runtime download in your browser.".into(),
                    path: Some(VCREDIST_URL.into()),
                }
            }
            _ => ToolResult {
                ok: false,
                message: format!("Unknown tool '{id}'."),
                path: None,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_saves_dir_to_title_profile_or_data_fallback() {
        let tmp = tempfile::tempdir().unwrap();
        let install = tmp.path().join("Cesium");
        assert_eq!(resolve_saves_dir(&install, None), install.join("data"));

        let game = tmp.path().join("Game");
        fs::create_dir_all(&game).unwrap();
        fs::write(
            game.join("MicrosoftGame.config"),
            b"<Game><TitleId>1234ABCD</TitleId></Game>",
        )
        .unwrap();
        assert_eq!(
            resolve_saves_dir(&install, game.to_str()),
            install.join("data").join("1234ABCD")
        );
    }

    #[test]
    fn parses_nv_profile_output_variants() {
        assert_eq!(
            parse_nv_profile_output(
                "cesium.exe: in no profile, shader heap not set (the driver's 512 MiB), dxcache dir not set"
            ),
            NvHeapStatus::Default
        );
        assert_eq!(
            parse_nv_profile_output(
                "cesium.exe: profile \"Cesium (shader heap)\", matched application \"cesium.exe\", shader heap 2048 MiB"
            ),
            NvHeapStatus::Set(2048)
        );
        // Real multi-line `cesium.exe nv-profile` output where profile name contains
        // "shader heap", lookup path has digits, and trailing dxcache fields say "not set".
        let real_output = "\
global NVIDIA shader disk cache: cap not set (driver default)
cesium.exe: profile \"Cesium (shader heap)\", matched application \"cesium.exe\" (lookup \"C:\\Users\\User42\\AppData\\Local\\Programs\\Cesium\\bin\\cesium.exe\"), shader heap 2048 MiB (0x80000000), dxcache dir not set (driver default), dxcache cap not set (inherits global/driver default)";
        assert_eq!(parse_nv_profile_output(real_output), NvHeapStatus::Set(2048));

        let real_unset = "\
global NVIDIA shader disk cache: cap not set (driver default)
cesium.exe: profile \"Cesium (shader heap)\", matched application \"cesium.exe\" (lookup \"C:\\Users\\User42\\bin\\cesium.exe\"), shader heap not set (the driver's 512 MiB), dxcache dir \"C:\\Cache\\nv\", dxcache cap Unlimited (0xFFFFFFFF)";
        assert_eq!(parse_nv_profile_output(real_unset), NvHeapStatus::Default);

        assert_eq!(
            parse_nv_profile_output("shader heap: 1024 MB"),
            NvHeapStatus::Set(1024)
        );
        assert_eq!(
            parse_nv_profile_output("cesium.exe: profile \"Cesium (shader heap)\", shader heap 1.75 MiB (0x001C0000), dxcache dir not set"),
            NvHeapStatus::Set(2)
        );
        assert_eq!(parse_nv_profile_output("nothing relevant"), NvHeapStatus::Unknown);
    }

    #[test]
    fn parses_zip_logs_output() {
        let out = "in the zip: play.log\nLogs zipped (142 KB): C:\\Cesium\\logs\\cesium-logs-1700000000.zip\nReview the ZIP before sharing.\n";
        assert_eq!(
            parse_zip_logs_output(out).as_deref(),
            Some("C:\\Cesium\\logs\\cesium-logs-1700000000.zip")
        );
    }

    #[test]
    fn clear_cache_deletes_only_shader_and_pipeline_dirs() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = tmp.path().join("cache");
        for sub in ["shaders", "pipelines", "safe-pipelines", "images", "dstorage"] {
            let d = cache.join(sub);
            fs::create_dir_all(&d).unwrap();
            fs::write(d.join("dummy"), b"x").unwrap();
        }
        clear_cache_dirs(tmp.path()).unwrap();
        assert!(!cache.join("shaders").exists());
        assert!(!cache.join("pipelines").exists());
        assert!(!cache.join("safe-pipelines").exists());
        assert!(cache.join("images").join("dummy").is_file());
        assert!(cache.join("dstorage").join("dummy").is_file());
    }

    #[test]
    fn tools_suggestions_vendor_gating_running_disable_and_style() {
        use crate::runner::make_exit_info;
        use cesium_launcher_api::{Controllers, Cpu, Display, Gpu};

        let tmp = tempfile::tempdir().unwrap();
        let mut hw = Hardware {
            gpu: Some(Gpu {
                name: "NVIDIA GeForce RTX 4070".into(),
                vendor: GpuVendor::Nvidia,
                vram_mb: 12282,
                integrated: false,
                driver_version: Some("566.36".into()),
                dxr_tier_1_1: true,
            }),
            cpu: Cpu {
                name: "Ryzen 7".into(),
                cores: 8,
                threads: 16,
                avx2: true,
                avx512: true,
            },
            ram_mb: 32768,
            displays: vec![Display {
                name: "Monitor".into(),
                width: 2560,
                height: 1440,
                refresh_hz: 165,
                primary: true,
                hdr: false,
            }],
            controllers: Controllers::default(),
            on_battery: false,
            os: "Windows 11 (26100)".into(),
            memory: None,
            rebar: cesium_launcher_api::RebarStatus::Active,
            gpu_upload_heap: Some(true),
            game_storage: cesium_launcher_api::StorageKind::Ssd,
            cache_storage: cesium_launcher_api::StorageKind::Ssd,
            hags_enabled: Some(true),
            readiness: cesium_launcher_api::HardwareReadiness::Strong,
        };

        let mut cfg = LauncherConfig {
            last_exit: Some(make_exit_info(-2_005_270_523, false, "play.log".into(), 12)),
            ..Default::default()
        };

        let list = list_tools(tmp.path(), &hw, &cfg, None, true, false, NvHeapStatus::Default);
        let find = |id: &str| list.iter().find(|t| t.id == id).unwrap();
        assert!(find("nv_heap").suggested);
        assert!(find("nv_heap").disabled_reason.is_some());
        assert!(find("tdr").suggested);
        assert!(find("zip_logs").suggested);
        assert!(!find("vcredist").suggested);
        assert!(find("clear_cache").disabled_reason.is_some());

        // Check writing style across all tool copy.
        let banned = ["!", "\u{2014}", "\u{2013}", "seamless", "optimal", "effortless", "unleash", "boost your", "sorry"];
        for t in &list {
            for text in [&t.label, &t.help, &t.action]
                .into_iter()
                .chain(t.status.iter())
                .chain(t.disabled_reason.iter())
                .chain(t.confirm.iter())
            {
                let lower = text.to_ascii_lowercase();
                for word in banned {
                    assert!(!lower.contains(word), "banned token '{word}' in tool {}: {text}", t.id);
                }
            }
        }

        // Missing VC++ runtime suggests vcredist; AMD hides nv_heap.
        cfg.last_exit = Some(make_exit_info(-1_073_741_515, false, "play.log".into(), 1));
        hw.gpu.as_mut().unwrap().vendor = GpuVendor::Amd;
        let list = list_tools(tmp.path(), &hw, &cfg, None, false, false, NvHeapStatus::Unknown);
        assert!(!list.iter().any(|t| t.id == "nv_heap"));
        assert!(list.iter().find(|t| t.id == "vcredist").unwrap().suggested);
        assert!(!list.iter().find(|t| t.id == "tdr").unwrap().suggested);
        assert!(list.iter().find(|t| t.id == "clear_cache").unwrap().disabled_reason.is_none());
    }
}

#[cfg(all(test, unix))]
mod clear_cache_link_tests {
    use super::clear_cache_dirs;
    use std::fs;

    #[test]
    fn refuses_symlinked_cache_and_subfolders() {
        let outside = tempfile::tempdir().unwrap();
        fs::create_dir_all(outside.path().join("shaders")).unwrap();
        fs::write(outside.path().join("shaders/keep.bin"), b"x").unwrap();

        // cache itself is a link
        let install = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(outside.path(), install.path().join("cache")).unwrap();
        assert!(clear_cache_dirs(install.path()).is_err());
        assert!(outside.path().join("shaders/keep.bin").exists());

        // a subfolder is a link
        let install2 = tempfile::tempdir().unwrap();
        fs::create_dir_all(install2.path().join("cache/pipelines")).unwrap();
        fs::write(install2.path().join("cache/pipelines/p.bin"), b"x").unwrap();
        std::os::unix::fs::symlink(outside.path().join("shaders"), install2.path().join("cache/shaders")).unwrap();
        assert!(clear_cache_dirs(install2.path()).is_err());
        assert!(outside.path().join("shaders/keep.bin").exists());

        // plain folders are cleared
        let install3 = tempfile::tempdir().unwrap();
        fs::create_dir_all(install3.path().join("cache/shaders")).unwrap();
        fs::create_dir_all(install3.path().join("cache/images")).unwrap();
        clear_cache_dirs(install3.path()).unwrap();
        assert!(!install3.path().join("cache/shaders").exists());
        assert!(install3.path().join("cache/images").exists());
    }
}
