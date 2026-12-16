use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

use anyhow::Result;
use cesium_launcher_api::{Blocker, CloseBlockersResult};

/// Returns true if an `io::Error` looks like a transient Windows file-locking
/// error (antivirus scan, Explorer handle, or just-exited process).
pub(crate) fn is_transient_fs_error(err: &io::Error) -> bool {
    if matches!(
        err.raw_os_error(),
        Some(5 | 32 | 33 | 145) // ACCESS_DENIED, SHARING_VIOLATION, LOCK_VIOLATION, DIR_NOT_EMPTY
    ) {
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

/// Retries a filesystem operation on transient Windows lock errors with
/// bounded backoff (~2.3 s total). Non-transient errors return immediately.
pub(crate) fn retry_io<T, F>(mut op: F) -> io::Result<T>
where
    F: FnMut() -> io::Result<T>,
{
    const DELAYS_MS: &[u64] = &[25, 50, 100, 175, 250, 400, 500, 800];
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

/// Clears the read-only attribute on a regular file (never follows symlinks
/// and never alters directory permissions).
pub(crate) fn clear_readonly_file(path: &Path) {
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

pub(crate) fn rename_with_retry(from: &Path, to: &Path) -> io::Result<()> {
    clear_readonly_file(from);
    clear_readonly_file(to);
    retry_io(|| fs::rename(from, to))
}

pub(crate) fn remove_file_with_retry(path: &Path) -> io::Result<()> {
    clear_readonly_file(path);
    retry_io(|| match fs::remove_file(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        other => other,
    })
}

pub(crate) fn remove_dir_with_retry(path: &Path) -> io::Result<()> {
    retry_io(|| match fs::remove_dir(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        other => other,
    })
}

/// Returns true if `path` is a symlink or (on Windows) a reparse point / junction.
pub fn is_symlink_or_junction(path: &Path) -> bool {
    if let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return true;
    }
    #[cfg(windows)]
    {
        win::is_reparse_point(path)
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Default installation folder when no existing install is found.
pub fn default_install_dir() -> PathBuf {
    #[cfg(windows)]
    {
        win::default_install_dir()
    }
    #[cfg(not(windows))]
    {
        if let Some(home) = std::env::var_os("HOME") {
            PathBuf::from(home).join("Cesium")
        } else {
            PathBuf::from("/tmp/Cesium")
        }
    }
}

/// Returns known user folders (Desktop, Downloads, Documents) for legacy scan.
pub fn user_search_folders() -> Vec<PathBuf> {
    #[cfg(windows)]
    {
        win::user_search_folders()
    }
    #[cfg(not(windows))]
    {
        let mut out = Vec::new();
        if let Some(home) = std::env::var_os("HOME") {
            let h = PathBuf::from(home);
            for sub in ["Desktop", "Downloads", "Documents"] {
                let p = h.join(sub);
                if p.is_dir() {
                    out.push(p);
                }
            }
        }
        out
    }
}

/// Returns fixed drive roots on Windows (e.g. `C:\`, `D:\`), or empty on non-Windows.
pub fn fixed_drive_roots() -> Vec<PathBuf> {
    #[cfg(windows)]
    {
        win::fixed_drive_roots()
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

/// Returns free bytes available to the current user on the volume holding `existing_dir`.
pub fn free_space_bytes(existing_dir: &Path) -> Option<u64> {
    #[cfg(windows)]
    {
        win::free_space_bytes(existing_dir)
    }
    #[cfg(not(windows))]
    {
        // Portable across macOS and Linux without libc ABI struct mismatches.
        let output = std::process::Command::new("df")
            .args(["-k"])
            .arg(existing_dir)
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&output.stdout);
        let line = text.lines().nth(1)?;
        // POSIX `df -k` columns: Filesystem 1024-blocks Used Available Capacity ...
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() >= 4 {
            let avail_kib: u64 = cols[3].parse().ok()?;
            return avail_kib.checked_mul(1024);
        }
        None
    }
}

/// Reads the existing install folder recorded in `HKCU\Software\Cesium\InstallDir`,
/// falling back to the Apps & features Uninstall entry if `Software\Cesium` is missing.
pub fn read_registered_install_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        win::read_registered_install_dir().or_else(win::read_uninstall_install_location)
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Reads the version string recorded in `HKCU\Software\Cesium\Version` or
/// `Uninstall\Cesium\DisplayVersion`, used as a fallback when `install.json` is damaged.
pub fn read_registered_version() -> Option<String> {
    #[cfg(windows)]
    {
        win::read_registered_version()
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Returns whether a Desktop shortcut (`Cesium.lnk`) currently exists.
pub fn has_desktop_shortcut() -> bool {
    #[cfg(windows)]
    {
        win::has_desktop_shortcut()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Returns whether a Start Menu shortcut (`Cesium.lnk`) currently exists.
pub fn has_start_menu_shortcut() -> bool {
    #[cfg(windows)]
    {
        win::has_start_menu_shortcut()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Process-wide guard preventing two Setup instances from running at once
/// while still allowing Setup to open when the installed Launcher is running.
pub struct SetupInstanceGuard {
    #[cfg(windows)]
    _guard: win::MutexGuard,
}

/// Acquires the Setup single-instance guard. Returns `None` if another Setup
/// process is already running.
pub fn acquire_setup_instance_guard() -> Option<SetupInstanceGuard> {
    #[cfg(windows)]
    {
        win::acquire_setup_instance_guard().map(|g| SetupInstanceGuard { _guard: g })
    }
    #[cfg(not(windows))]
    {
        Some(SetupInstanceGuard {})
    }
}

/// Writes `HKCU\Software\Cesium` and the Apps & features Uninstall entry.
pub fn write_install_registry(dir: &Path, version: &str, estimated_bytes: u64) -> Result<()> {
    #[cfg(windows)]
    {
        win::write_install_registry(dir, version, estimated_bytes)
    }
    #[cfg(not(windows))]
    {
        let _ = (dir, version, estimated_bytes);
        Ok(())
    }
}

/// Removes `HKCU\Software\Cesium` and the Apps & features Uninstall entry.
pub fn delete_install_registry() -> Result<()> {
    #[cfg(windows)]
    {
        win::delete_install_registry()
    }
    #[cfg(not(windows))]
    {
        Ok(())
    }
}

/// Creates Start Menu and/or Desktop `.lnk` shortcuts pointing to `<dir>\Cesium.exe`.
pub fn create_shortcuts(dir: &Path, start_menu: bool, desktop: bool) -> Result<()> {
    #[cfg(windows)]
    {
        win::create_shortcuts(dir, start_menu, desktop)
    }
    #[cfg(not(windows))]
    {
        let _ = (dir, start_menu, desktop);
        Ok(())
    }
}

/// Removes Start Menu and Desktop `Cesium.lnk` shortcuts if present.
pub fn remove_shortcuts() {
    #[cfg(windows)]
    {
        win::remove_shortcuts();
    }
}

/// Lists running processes whose executable image path lies inside `dir`,
/// excluding the current process.
pub fn list_blockers(dir: &Path) -> Vec<Blocker> {
    #[cfg(windows)]
    {
        win::list_blockers(dir)
    }
    #[cfg(not(windows))]
    {
        let _ = dir;
        Vec::new()
    }
}

/// Attempts to close blocking processes running inside `dir`.
/// Sends `WM_CLOSE` first so Cesium exits cleanly; when `force` is true,
/// terminates any process that does not exit within the graceful timeout.
pub fn close_blockers(dir: &Path, force: bool) -> CloseBlockersResult {
    #[cfg(windows)]
    {
        win::close_blockers(dir, force)
    }
    #[cfg(not(windows))]
    {
        let _ = (dir, force);
        CloseBlockersResult {
            remaining: Vec::new(),
            closed_count: 0,
        }
    }
}

/// Spawns `<dir>\Cesium.exe` detached with no console window.
pub fn spawn_detached(exe: &Path, cwd: &Path, args: &[std::ffi::OsString]) -> Result<()> {
    let mut cmd = std::process::Command::new(exe);
    cmd.current_dir(cwd).args(args);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
    }
    cmd.spawn()?;
    Ok(())
}

/// Marks a temporary executable for deletion on reboot (Windows) and optionally
/// schedules a retry cleanup loop after the current process exits.
pub fn schedule_self_delete(exe: &Path, spawn_cmd_cleanup: bool) {
    #[cfg(windows)]
    {
        win::schedule_self_delete(exe, spawn_cmd_cleanup);
    }
    #[cfg(not(windows))]
    {
        let _ = (exe, spawn_cmd_cleanup);
    }
}

/// Strips Windows extended-length path prefixes (`\\?\` and `\\?\UNC\`),
/// mapping `\\?\UNC\server\share` to `\\server\share`.
pub(crate) fn strip_win_extended_prefix(raw: &str) -> String {
    if raw.len() >= 8 && raw[..8].eq_ignore_ascii_case(r"\\?\unc\") {
        format!(r"\\{}", &raw[8..])
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        raw.to_string()
    }
}

/// Normalizes a Windows path string for case-insensitive matching.
#[allow(dead_code)]
pub(crate) fn normalize_win_path_for_match(raw: &str) -> String {
    strip_win_extended_prefix(raw)
        .replace('/', "\\")
        .to_ascii_lowercase()
}

/// Normalizes a Windows directory path with a trailing backslash for prefix checks.
#[allow(dead_code)]
pub(crate) fn normalize_win_dir_prefix_str(raw: &str) -> String {
    let mut lower = normalize_win_path_for_match(raw);
    if !lower.ends_with('\\') {
        lower.push('\\');
    }
    lower
}

/// Builds the raw argument string passed to `cmd.exe` via `CommandExt::raw_arg`
/// so quotes are preserved verbatim (without MSVC `\"` escaping) and deletion
/// retries until the uninstaller process exits.
#[allow(dead_code)]
pub(crate) fn build_self_delete_raw_args(exe: &Path) -> Option<String> {
    let raw = strip_win_extended_prefix(&exe.to_string_lossy());
    if raw.is_empty()
        || raw
            .chars()
            .any(|c| matches!(c, '"' | '\r' | '\n' | '\0' | '%'))
    {
        return None;
    }
    Some(format!(
        "/c for /l %i in (1,1,30) do (del /f /q \"{raw}\" 2>nul & if not exist \"{raw}\" exit & ping -n 2 127.0.0.1 >nul)"
    ))
}

/// Formats a blocker display name from an executable path relative to the install folder.
#[allow(dead_code)]
pub(crate) fn blocker_display_name(rel_or_file: &str) -> String {
    let lower = rel_or_file.replace('/', "\\").to_ascii_lowercase();
    let lower = lower.trim_start_matches('\\');
    match lower {
        "cesium.exe" => "Cesium".to_string(),
        "bin\\cesium.exe" => "The game (cesium.exe)".to_string(),
        "bin\\cesium-diag.exe" | "cesium-diag.exe" => "The game (cesium-diag.exe)".to_string(),
        _ => Path::new(rel_or_file)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(rel_or_file)
            .to_string(),
    }
}

/// Returns true if the relative executable path is the game runtime rather than the launcher.
#[allow(dead_code)]
pub(crate) fn blocker_is_game(rel_or_file: &str) -> bool {
    let lower = rel_or_file.replace('/', "\\").to_ascii_lowercase();
    let lower = lower.trim_start_matches('\\');
    matches!(
        lower,
        "bin\\cesium.exe" | "bin\\cesium-diag.exe" | "cesium-diag.exe"
    )
}

/// Extracts an install folder path from an `UninstallString` value such as
/// `"C:\Users\Player\AppData\Local\Programs\Cesium\Cesium.exe" --uninstall`.
#[allow(dead_code)]
pub(crate) fn parse_install_dir_from_uninstall_string(raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let exe_str = if let Some(rest) = trimmed.strip_prefix('"') {
        rest.split('"').next()?
    } else {
        trimmed.split_whitespace().next()?
    };
    let idx = exe_str.rfind(['\\', '/'])?;
    if idx == 0 {
        return None;
    }
    let parent = &exe_str[..idx];
    if parent.is_empty() {
        None
    } else {
        Some(PathBuf::from(parent))
    }
}

#[cfg(windows)]
mod win {
    use std::collections::HashSet;
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::process::CommandExt;
    use std::path::{Path, PathBuf};
    use std::thread;
    use std::time::{Duration, Instant};

    use anyhow::{Context, Result, anyhow};
    use cesium_launcher_api::{Blocker, CloseBlockersResult};
    use windows::Win32::Foundation::{
        CloseHandle, ERROR_ALREADY_EXISTS, ERROR_FILE_NOT_FOUND, GetLastError, HANDLE, HWND,
        LPARAM, RPC_E_CHANGED_MODE, S_FALSE, S_OK, WPARAM,
    };
    use windows::Win32::Storage::FileSystem::{
        FILE_ATTRIBUTE_REPARSE_POINT, GetDiskFreeSpaceExW, GetDriveTypeW, GetFileAttributesW,
        GetLogicalDrives, INVALID_FILE_ATTRIBUTES, MOVEFILE_DELAY_UNTIL_REBOOT, MoveFileExW,
    };
    use windows::Win32::System::Com::{
        CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx,
        CoTaskMemFree, CoUninitialize, IPersistFile,
    };
    use windows::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW,
        TH32CS_SNAPPROCESS,
    };
    use windows::Win32::System::Registry::{
        HKEY, HKEY_CURRENT_USER, KEY_READ, REG_DWORD, REG_SZ, REG_VALUE_TYPE, RegCloseKey,
        RegCreateKeyW, RegDeleteTreeW, RegOpenKeyExW, RegQueryValueExW, RegSetValueExW,
    };
    use windows::Win32::System::Threading::{
        CreateMutexW, OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
        PROCESS_SYNCHRONIZE, PROCESS_TERMINATE, QueryFullProcessImageNameW, ReleaseMutex,
        TerminateProcess, WaitForSingleObject,
    };
    use windows::Win32::UI::Shell::{
        FOLDERID_Desktop, FOLDERID_Documents, FOLDERID_Downloads, FOLDERID_LocalAppData,
        FOLDERID_Programs, IShellLinkW, KF_FLAG_DEFAULT, SHGetKnownFolderPath, ShellLink,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetWindowThreadProcessId, PostMessageW, WM_CLOSE,
    };
    use windows::core::{BOOL, GUID, Interface, PCWSTR, PWSTR};

    const APP_REG_PATH: &str = "Software\\Cesium";
    const UNINSTALL_REG_PATH: &str =
        "Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\Cesium";
    const SETUP_MUTEX_NAME: &str = "Local\\CesiumSetupSingleInstance";
    const DRIVE_FIXED: u32 = 3;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    pub struct MutexGuard(HANDLE);
    impl Drop for MutexGuard {
        fn drop(&mut self) {
            if !self.0.is_invalid() && !self.0.0.is_null() {
                unsafe {
                    let _ = ReleaseMutex(self.0);
                    let _ = CloseHandle(self.0);
                }
            }
        }
    }

    pub fn acquire_setup_instance_guard() -> Option<MutexGuard> {
        let name = to_wide(SETUP_MUTEX_NAME);
        let handle = unsafe { CreateMutexW(None, true, PCWSTR(name.as_ptr())) }.ok()?;
        let err = unsafe { GetLastError() };
        if err == ERROR_ALREADY_EXISTS {
            unsafe {
                let _ = CloseHandle(handle);
            }
            return None;
        }
        Some(MutexGuard(handle))
    }

    fn to_wide(s: impl AsRef<OsStr>) -> Vec<u16> {
        s.as_ref().encode_wide().chain(Some(0)).collect()
    }

    struct HandleGuard(HANDLE);
    impl Drop for HandleGuard {
        fn drop(&mut self) {
            if !self.0.is_invalid() && !self.0.0.is_null() {
                unsafe {
                    let _ = CloseHandle(self.0);
                }
            }
        }
    }

    struct RegKeyGuard(HKEY);
    impl Drop for RegKeyGuard {
        fn drop(&mut self) {
            if !self.0.is_invalid() {
                unsafe {
                    let _ = RegCloseKey(self.0);
                }
            }
        }
    }

    fn known_folder(id: &GUID) -> Option<PathBuf> {
        unsafe {
            let pwstr = SHGetKnownFolderPath(id, KF_FLAG_DEFAULT, None).ok()?;
            let result = pwstr.to_string().ok().map(PathBuf::from);
            CoTaskMemFree(Some(pwstr.0 as *const _));
            result
        }
    }

    pub fn is_reparse_point(path: &Path) -> bool {
        let wide = to_wide(path);
        let attrs = unsafe { GetFileAttributesW(PCWSTR(wide.as_ptr())) };
        attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_REPARSE_POINT.0) != 0
    }

    pub fn default_install_dir() -> PathBuf {
        if let Some(local) = known_folder(&FOLDERID_LocalAppData) {
            return local.join("Programs").join("Cesium");
        }
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            return PathBuf::from(local).join("Programs").join("Cesium");
        }
        PathBuf::from(r"C:\Users\Public\Cesium")
    }

    pub fn user_search_folders() -> Vec<PathBuf> {
        let mut out = Vec::new();
        for id in [&FOLDERID_Desktop, &FOLDERID_Downloads, &FOLDERID_Documents] {
            if let Some(p) = known_folder(id)
                && p.is_dir()
            {
                out.push(p);
            }
        }
        out
    }

    pub fn fixed_drive_roots() -> Vec<PathBuf> {
        let mask = unsafe { GetLogicalDrives() };
        let mut roots = Vec::new();
        for i in 0..26u32 {
            if (mask & (1 << i)) == 0 {
                continue;
            }
            let letter = (b'A' + i as u8) as char;
            let root = format!("{letter}:\\");
            let wide = to_wide(&root);
            let kind = unsafe { GetDriveTypeW(PCWSTR(wide.as_ptr())) };
            if kind == DRIVE_FIXED {
                roots.push(PathBuf::from(root));
            }
        }
        roots
    }

    pub fn free_space_bytes(existing_dir: &Path) -> Option<u64> {
        let wide = to_wide(existing_dir);
        let mut free_avail = 0u64;
        let ok = unsafe {
            GetDiskFreeSpaceExW(PCWSTR(wide.as_ptr()), Some(&mut free_avail), None, None).is_ok()
        };
        if ok { Some(free_avail) } else { None }
    }

    fn read_reg_sz(subkey: &str, name: &str) -> Option<String> {
        let wsub = to_wide(subkey);
        let mut hkey = HKEY::default();
        let status = unsafe {
            RegOpenKeyExW(
                HKEY_CURRENT_USER,
                PCWSTR(wsub.as_ptr()),
                Some(0),
                KEY_READ,
                &mut hkey,
            )
        };
        if status.is_err() {
            return None;
        }
        let _guard = RegKeyGuard(hkey);

        let value_name = to_wide(name);
        let mut value_type = REG_VALUE_TYPE(0);
        let mut byte_len = 0u32;
        let status = unsafe {
            RegQueryValueExW(
                hkey,
                PCWSTR(value_name.as_ptr()),
                None,
                Some(&mut value_type),
                None,
                Some(&mut byte_len),
            )
        };
        if status.is_err() || byte_len == 0 || value_type != REG_SZ {
            return None;
        }

        let mut buf = vec![0u16; (byte_len as usize).div_ceil(2)];
        let status = unsafe {
            RegQueryValueExW(
                hkey,
                PCWSTR(value_name.as_ptr()),
                None,
                Some(&mut value_type),
                Some(buf.as_mut_ptr() as *mut u8),
                Some(&mut byte_len),
            )
        };
        if status.is_err() {
            return None;
        }
        let len_u16 = (byte_len as usize) / 2;
        buf.truncate(len_u16);
        while buf.last() == Some(&0) {
            buf.pop();
        }
        let s = String::from_utf16_lossy(&buf);
        let trimmed = s.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    }

    pub fn read_registered_install_dir() -> Option<PathBuf> {
        read_reg_sz(APP_REG_PATH, "InstallDir").map(PathBuf::from)
    }

    pub fn read_uninstall_install_location() -> Option<PathBuf> {
        read_reg_sz(UNINSTALL_REG_PATH, "InstallLocation")
            .map(PathBuf::from)
            .or_else(|| {
                read_reg_sz(UNINSTALL_REG_PATH, "UninstallString")
                    .and_then(|raw| super::parse_install_dir_from_uninstall_string(&raw))
            })
    }

    pub fn read_registered_version() -> Option<String> {
        read_reg_sz(APP_REG_PATH, "Version")
            .or_else(|| read_reg_sz(UNINSTALL_REG_PATH, "DisplayVersion"))
    }

    fn set_reg_sz(hkey: HKEY, name: &str, value: &str) -> Result<()> {
        let wname = to_wide(name);
        let wval = to_wide(value);
        let bytes = unsafe {
            std::slice::from_raw_parts(wval.as_ptr() as *const u8, wval.len() * 2)
        };
        let status = unsafe {
            RegSetValueExW(hkey, PCWSTR(wname.as_ptr()), Some(0), REG_SZ, Some(bytes))
        };
        status
            .ok()
            .with_context(|| format!("could not write registry value {name}"))
    }

    fn set_reg_dword(hkey: HKEY, name: &str, value: u32) -> Result<()> {
        let wname = to_wide(name);
        let bytes = value.to_le_bytes();
        let status = unsafe {
            RegSetValueExW(
                hkey,
                PCWSTR(wname.as_ptr()),
                Some(0),
                REG_DWORD,
                Some(&bytes),
            )
        };
        status
            .ok()
            .with_context(|| format!("could not write registry value {name}"))
    }

    fn create_reg_key(subkey: &str) -> Result<RegKeyGuard> {
        let wsub = to_wide(subkey);
        let mut hkey = HKEY::default();
        let status = unsafe { RegCreateKeyW(HKEY_CURRENT_USER, PCWSTR(wsub.as_ptr()), &mut hkey) };
        status
            .ok()
            .with_context(|| format!("could not open registry key HKCU\\{subkey}"))?;
        Ok(RegKeyGuard(hkey))
    }

    pub fn write_install_registry(dir: &Path, version: &str, estimated_bytes: u64) -> Result<()> {
        let dir_str = dir.to_string_lossy().to_string();
        let exe_path = dir.join("Cesium.exe");
        let exe_str = exe_path.to_string_lossy().to_string();

        let app_key = create_reg_key(APP_REG_PATH)?;
        set_reg_sz(app_key.0, "InstallDir", &dir_str)?;
        set_reg_sz(app_key.0, "Version", version)?;

        let uninst_key = create_reg_key(UNINSTALL_REG_PATH)?;
        set_reg_sz(uninst_key.0, "DisplayName", "Cesium")?;
        set_reg_sz(uninst_key.0, "DisplayVersion", version)?;
        set_reg_sz(uninst_key.0, "Publisher", "Cesium perf build")?;
        set_reg_sz(uninst_key.0, "InstallLocation", &dir_str)?;
        set_reg_sz(uninst_key.0, "DisplayIcon", &format!("{exe_str},0"))?;
        set_reg_sz(
            uninst_key.0,
            "UninstallString",
            &format!("\"{exe_str}\" --uninstall"),
        )?;
        let kb = (estimated_bytes / 1024).clamp(1, u32::MAX as u64) as u32;
        set_reg_dword(uninst_key.0, "EstimatedSize", kb)?;
        set_reg_dword(uninst_key.0, "NoModify", 1)?;
        set_reg_dword(uninst_key.0, "NoRepair", 1)?;

        Ok(())
    }

    pub fn delete_install_registry() -> Result<()> {
        for subkey in [APP_REG_PATH, UNINSTALL_REG_PATH] {
            let wsub = to_wide(subkey);
            let status = unsafe { RegDeleteTreeW(HKEY_CURRENT_USER, PCWSTR(wsub.as_ptr())) };
            if status.is_err() && status != ERROR_FILE_NOT_FOUND {
                return Err(anyhow!(
                    "could not remove registry key HKCU\\{subkey}: {status:?}"
                ));
            }
        }
        Ok(())
    }

    fn start_menu_shortcut_path() -> Option<PathBuf> {
        if let Some(programs) = known_folder(&FOLDERID_Programs) {
            return Some(programs.join("Cesium.lnk"));
        }
        std::env::var_os("APPDATA").map(|a| {
            PathBuf::from(a)
                .join("Microsoft")
                .join("Windows")
                .join("Start Menu")
                .join("Programs")
                .join("Cesium.lnk")
        })
    }

    fn desktop_shortcut_path() -> Option<PathBuf> {
        known_folder(&FOLDERID_Desktop).map(|d| d.join("Cesium.lnk"))
    }

    fn create_lnk(lnk_path: &Path, target_exe: &Path, working_dir: &Path) -> Result<()> {
        if let Some(parent) = lnk_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        struct ComGuard(bool);
        impl Drop for ComGuard {
            fn drop(&mut self) {
                if self.0 {
                    unsafe { CoUninitialize() };
                }
            }
        }

        let hr = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
        let should_uninit = hr == S_OK || hr == S_FALSE;
        if !should_uninit && hr != RPC_E_CHANGED_MODE {
            return Err(anyhow!("COM initialization failed: {hr:?}"));
        }
        let _com = ComGuard(should_uninit);

        unsafe {
            let link: IShellLinkW = CoCreateInstance(&ShellLink, None, CLSCTX_INPROC_SERVER)
                .context("could not create shell link object")?;

            let wtarget = to_wide(target_exe);
            let wdir = to_wide(working_dir);
            let wdesc = to_wide("Cesium");
            link.SetPath(PCWSTR(wtarget.as_ptr()))
                .context("could not set shortcut target")?;
            link.SetWorkingDirectory(PCWSTR(wdir.as_ptr()))
                .context("could not set shortcut working directory")?;
            link.SetIconLocation(PCWSTR(wtarget.as_ptr()), 0)
                .context("could not set shortcut icon")?;
            link.SetDescription(PCWSTR(wdesc.as_ptr()))
                .context("could not set shortcut description")?;

            let persist: IPersistFile = link
                .cast()
                .context("could not query IPersistFile for shortcut")?;
            let wlnk = to_wide(lnk_path);
            persist
                .Save(PCWSTR(wlnk.as_ptr()), true)
                .with_context(|| format!("could not save shortcut {}", lnk_path.display()))?;
        }
        Ok(())
    }

    pub fn create_shortcuts(dir: &Path, start_menu: bool, desktop: bool) -> Result<()> {
        let exe = dir.join("Cesium.exe");
        if start_menu && let Some(p) = start_menu_shortcut_path() {
            create_lnk(&p, &exe, dir)?;
        }
        if desktop && let Some(p) = desktop_shortcut_path() {
            create_lnk(&p, &exe, dir)?;
        }
        Ok(())
    }

    pub fn has_desktop_shortcut() -> bool {
        desktop_shortcut_path().is_some_and(|p| p.is_file())
    }

    pub fn has_start_menu_shortcut() -> bool {
        start_menu_shortcut_path().is_some_and(|p| p.is_file())
    }

    pub fn remove_shortcuts() {
        for maybe_path in [start_menu_shortcut_path(), desktop_shortcut_path()] {
            if let Some(p) = maybe_path
                && p.exists()
            {
                let _ = std::fs::remove_file(p);
            }
        }
    }

    fn normalize_win_prefix(path: &Path) -> String {
        let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        super::normalize_win_dir_prefix_str(&canon.to_string_lossy())
    }

    pub fn list_blockers(dir: &Path) -> Vec<Blocker> {
        let target_prefix = normalize_win_prefix(dir);
        let self_pid = std::process::id();

        let snap = match unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) } {
            Ok(h) => HandleGuard(h),
            Err(_) => return Vec::new(),
        };

        let mut entry = PROCESSENTRY32W {
            dwSize: std::mem::size_of::<PROCESSENTRY32W>() as u32,
            ..Default::default()
        };
        if unsafe { Process32FirstW(snap.0, &mut entry) }.is_err() {
            return Vec::new();
        }

        let mut out = Vec::new();
        loop {
            let pid = entry.th32ProcessID;
            if pid != 0
                && pid != self_pid
                && let Ok(proc_h) =
                    unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) }
            {
                let _proc_guard = HandleGuard(proc_h);
                let mut buf = vec![0u16; 1024];
                let mut len = buf.len() as u32;
                if unsafe {
                    QueryFullProcessImageNameW(
                        proc_h,
                        PROCESS_NAME_WIN32,
                        PWSTR(buf.as_mut_ptr()),
                        &mut len,
                    )
                }
                .is_ok()
                    && len > 0
                {
                    let img = String::from_utf16_lossy(&buf[..len as usize]);
                    let norm_img = super::normalize_win_path_for_match(&img);
                    if let Some(rel) = norm_img.strip_prefix(&target_prefix) {
                        let fallback = Path::new(&img)
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("process");
                        let label_input = if rel.is_empty() { fallback } else { rel };
                        out.push(Blocker {
                            pid,
                            name: super::blocker_display_name(label_input),
                            is_game: super::blocker_is_game(label_input),
                        });
                    }
                }
            }
            if unsafe { Process32NextW(snap.0, &mut entry) }.is_err() {
                break;
            }
        }

        out.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.pid.cmp(&b.pid)));
        out
    }

    unsafe extern "system" fn send_wm_close_cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let pids = unsafe { &*(lparam.0 as *const HashSet<u32>) };
        let mut proc_id = 0u32;
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut proc_id));
        }
        if pids.contains(&proc_id) {
            unsafe {
                let _ = PostMessageW(Some(hwnd), WM_CLOSE, WPARAM(0), LPARAM(0));
            }
        }
        BOOL(1)
    }

    fn wait_for_blockers_exit(dir: &Path, timeout: Duration) -> Vec<Blocker> {
        let deadline = Instant::now() + timeout;
        loop {
            let remaining = list_blockers(dir);
            if remaining.is_empty() || Instant::now() >= deadline {
                return remaining;
            }
            thread::sleep(Duration::from_millis(100));
        }
    }

    pub fn close_blockers(dir: &Path, force: bool) -> CloseBlockersResult {
        let initial = list_blockers(dir);
        if initial.is_empty() {
            return CloseBlockersResult {
                remaining: Vec::new(),
                closed_count: 0,
            };
        }
        let initial_pids: HashSet<u32> = initial.iter().map(|b| b.pid).collect();

        // 1. Ask every blocking window to close cleanly first.
        unsafe {
            let _ = EnumWindows(
                Some(send_wm_close_cb),
                LPARAM(&initial_pids as *const HashSet<u32> as isize),
            );
        }

        let mut remaining = wait_for_blockers_exit(dir, Duration::from_millis(3000));

        // 2. If requested, terminate any stubborn process that did not respond.
        if force && !remaining.is_empty() {
            for b in &remaining {
                if let Ok(h) = unsafe {
                    OpenProcess(PROCESS_TERMINATE | PROCESS_SYNCHRONIZE, false, b.pid)
                } {
                    let guard = HandleGuard(h);
                    unsafe {
                        let _ = TerminateProcess(guard.0, 1);
                        let _ = WaitForSingleObject(guard.0, 2000);
                    }
                }
            }
            remaining = wait_for_blockers_exit(dir, Duration::from_millis(1500));
        }

        let remaining_pids: HashSet<u32> = remaining.iter().map(|b| b.pid).collect();
        let closed_count = initial_pids
            .iter()
            .filter(|pid| !remaining_pids.contains(pid))
            .count() as u32;

        // Give Windows a brief moment to release image file mappings after process exit.
        if closed_count > 0 {
            thread::sleep(Duration::from_millis(200));
        }

        CloseBlockersResult {
            remaining,
            closed_count,
        }
    }

    pub fn schedule_self_delete(exe: &Path, spawn_cmd_cleanup: bool) {
        let wide = to_wide(exe);
        unsafe {
            // Best-effort fallback; may fail for non-admin users, which we ignore.
            let _ = MoveFileExW(
                PCWSTR(wide.as_ptr()),
                PCWSTR::null(),
                MOVEFILE_DELAY_UNTIL_REBOOT,
            );
        }
        if spawn_cmd_cleanup
            && let Some(raw_args) = super::build_self_delete_raw_args(exe)
        {
            let _ = std::process::Command::new("cmd.exe")
                .raw_arg(raw_args)
                .creation_flags(CREATE_NO_WINDOW)
                .spawn();
        }
    }
}
