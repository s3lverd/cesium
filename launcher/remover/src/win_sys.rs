//! Windows OS queries and cleanup primitives for `Remove Cesium`.
//! On non-Windows hosts, provides minimal safe stubs so the cleaner engine
//! and all its unit tests run natively on macOS and Linux.

use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(not(windows), allow(dead_code))]
pub enum RegistryTarget {
    /// Whole key tree under `HKEY_CURRENT_USER\<subkey>`.
    HkcuKey(String),
    /// Single value under `HKEY_CURRENT_USER\<subkey>\<value_name>`.
    HkcuValue { subkey: String, value_name: String },
}

impl RegistryTarget {
    pub fn display_name(&self) -> String {
        match self {
            RegistryTarget::HkcuKey(k) => format!("HKCU\\{k}"),
            RegistryTarget::HkcuValue { subkey, value_name } => {
                format!("HKCU\\{subkey} ({value_name})")
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunningProc {
    pub pid: u32,
    pub name: String,
    pub path: String,
}

#[derive(Debug, Clone, Default)]
pub struct SystemLocations {
    pub registered_install_dirs: Vec<PathBuf>,
    pub default_install_dir: Option<PathBuf>,
    pub scan_roots: Vec<PathBuf>,
    pub appdata_dirs: Vec<PathBuf>,
    pub shortcut_paths: Vec<PathBuf>,
    pub temp_dir: PathBuf,
    pub registry_targets: Vec<RegistryTarget>,
}

pub fn is_symlink_or_junction(path: &Path) -> bool {
    if let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return true;
    }
    #[cfg(windows)]
    {
        imp::is_reparse_point(path)
    }
    #[cfg(not(windows))]
    {
        false
    }
}

pub fn strip_win_extended_prefix(raw: &str) -> String {
    if raw.len() >= 8 && raw[..8].eq_ignore_ascii_case(r"\\?\unc\") {
        format!(r"\\{}", &raw[8..])
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        raw.to_string()
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
pub fn parse_install_dir_from_uninstall_string(raw: &str) -> Option<PathBuf> {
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

pub fn known_locations() -> SystemLocations {
    #[cfg(windows)]
    {
        imp::known_locations()
    }
    #[cfg(not(windows))]
    {
        let mut loc = SystemLocations {
            temp_dir: std::env::temp_dir(),
            ..Default::default()
        };
        if let Some(home) = std::env::var_os("HOME") {
            let h = PathBuf::from(home);
            loc.default_install_dir = Some(h.join("Cesium"));
            for sub in ["Desktop", "Downloads", "Documents"] {
                let p = h.join(sub);
                if p.is_dir() {
                    loc.scan_roots.push(p);
                }
            }
        }
        loc
    }
}

pub fn list_cesium_processes(install_dirs: &[PathBuf]) -> Vec<RunningProc> {
    #[cfg(windows)]
    {
        imp::list_cesium_processes(install_dirs)
    }
    #[cfg(not(windows))]
    {
        let _ = install_dirs;
        Vec::new()
    }
}

pub fn stop_processes(procs: &[RunningProc], install_dirs: &[PathBuf]) -> u32 {
    #[cfg(windows)]
    {
        imp::stop_processes(procs, install_dirs)
    }
    #[cfg(not(windows))]
    {
        let _ = (procs, install_dirs);
        0
    }
}

pub fn delete_registry_target(target: &RegistryTarget) -> Result<(), String> {
    #[cfg(windows)]
    {
        imp::delete_registry_target(target)
    }
    #[cfg(not(windows))]
    {
        let _ = target;
        Ok(())
    }
}

pub fn schedule_delete_on_reboot(path: &Path) -> bool {
    #[cfg(windows)]
    {
        imp::schedule_delete_on_reboot(path)
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        false
    }
}

pub fn schedule_self_delete_on_exit(exe: &Path, parent_dir: Option<&Path>) {
    #[cfg(windows)]
    {
        imp::schedule_self_delete_on_exit(exe, parent_dir);
    }
    #[cfg(not(windows))]
    {
        let _ = (exe, parent_dir);
    }
}

#[cfg(windows)]
pub fn pick_folder_dialog() -> Option<PathBuf> {
    imp::pick_folder_dialog()
}

#[cfg(windows)]
mod imp {
    use std::collections::HashSet;
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::process::CommandExt;
    use std::path::{Path, PathBuf};
    use std::thread;
    use std::time::{Duration, Instant};

    use windows::Win32::Foundation::{
        CloseHandle, ERROR_FILE_NOT_FOUND, HANDLE, HWND, LPARAM, RPC_E_CHANGED_MODE, S_FALSE,
        S_OK, WPARAM,
    };
    use windows::Win32::Storage::FileSystem::{
        FILE_ATTRIBUTE_REPARSE_POINT, GetDriveTypeW, GetFileAttributesW, GetLogicalDrives,
        INVALID_FILE_ATTRIBUTES, MOVEFILE_DELAY_UNTIL_REBOOT, MoveFileExW,
    };
    use windows::Win32::System::Com::{
        CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx,
        CoTaskMemFree, CoUninitialize,
    };
    use windows::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW,
        TH32CS_SNAPPROCESS,
    };
    use windows::Win32::System::Registry::{
        HKEY, HKEY_CURRENT_USER, KEY_READ, KEY_SET_VALUE, REG_SZ, REG_VALUE_TYPE, RegCloseKey,
        RegDeleteTreeW, RegDeleteValueW, RegOpenKeyExW, RegQueryValueExW,
    };
    use windows::Win32::System::Threading::{
        OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE,
        PROCESS_TERMINATE, QueryFullProcessImageNameW, TerminateProcess, WaitForSingleObject,
    };
    use windows::Win32::UI::Shell::{
        FOLDERID_Desktop, FOLDERID_Documents, FOLDERID_Downloads, FOLDERID_LocalAppData,
        FOLDERID_Programs, FOLDERID_RoamingAppData, FOS_FORCEFILESYSTEM, FOS_PICKFOLDERS,
        FileOpenDialog, IFileOpenDialog, KF_FLAG_DEFAULT, SHGetKnownFolderPath, SIGDN_FILESYSPATH,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetWindowThreadProcessId, PostMessageW, WM_CLOSE,
    };
    use windows::core::{BOOL, GUID, PCWSTR, PWSTR};

    use super::{RegistryTarget, RunningProc, SystemLocations, strip_win_extended_prefix};

    const APP_REG_PATH: &str = r"Software\Cesium";
    const UNINSTALL_REG_PATH: &str =
        r"Software\Microsoft\Windows\CurrentVersion\Uninstall\Cesium";
    const CLASSES_REG_PATH: &str = r"Software\Classes\dev.s3lverd.cesium";
    const RUN_REG_PATH: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";
    const DRIVE_FIXED: u32 = 3;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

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

    fn hkcu_key_exists(subkey: &str) -> bool {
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
        if status.is_ok() {
            let _guard = RegKeyGuard(hkey);
            true
        } else {
            false
        }
    }

    fn hkcu_value_exists(subkey: &str, name: &str) -> bool {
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
            return false;
        }
        let _guard = RegKeyGuard(hkey);
        let wname = to_wide(name);
        let mut vtype = REG_VALUE_TYPE(0);
        let mut len = 0u32;
        unsafe {
            RegQueryValueExW(
                hkey,
                PCWSTR(wname.as_ptr()),
                None,
                Some(&mut vtype),
                None,
                Some(&mut len),
            )
            .is_ok()
        }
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

        let wname = to_wide(name);
        let mut vtype = REG_VALUE_TYPE(0);
        let mut byte_len = 0u32;
        let status = unsafe {
            RegQueryValueExW(
                hkey,
                PCWSTR(wname.as_ptr()),
                None,
                Some(&mut vtype),
                None,
                Some(&mut byte_len),
            )
        };
        if status.is_err() || byte_len == 0 || vtype != REG_SZ {
            return None;
        }
        let mut buf = vec![0u16; (byte_len as usize).div_ceil(2)];
        let status = unsafe {
            RegQueryValueExW(
                hkey,
                PCWSTR(wname.as_ptr()),
                None,
                Some(&mut vtype),
                Some(buf.as_mut_ptr() as *mut u8),
                Some(&mut byte_len),
            )
        };
        if status.is_err() {
            return None;
        }
        buf.truncate((byte_len as usize) / 2);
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

    fn fixed_drive_roots() -> Vec<PathBuf> {
        let mask = unsafe { GetLogicalDrives() };
        let mut roots = Vec::new();
        for i in 0..26u32 {
            if (mask & (1 << i)) == 0 {
                continue;
            }
            let letter = (b'A' + i as u8) as char;
            let root = format!("{letter}:\\");
            let wide = to_wide(&root);
            if unsafe { GetDriveTypeW(PCWSTR(wide.as_ptr())) } == DRIVE_FIXED {
                roots.push(PathBuf::from(root));
            }
        }
        roots
    }

    pub fn known_locations() -> SystemLocations {
        let mut loc = SystemLocations {
            temp_dir: std::env::temp_dir(),
            ..Default::default()
        };

        // Registered install folders from HKCU.
        if let Some(dir) = read_reg_sz(APP_REG_PATH, "InstallDir") {
            loc.registered_install_dirs.push(PathBuf::from(dir));
        }
        if let Some(dir) = read_reg_sz(UNINSTALL_REG_PATH, "InstallLocation") {
            loc.registered_install_dirs.push(PathBuf::from(dir));
        }
        if let Some(uninst) = read_reg_sz(UNINSTALL_REG_PATH, "UninstallString")
            && let Some(dir) = super::parse_install_dir_from_uninstall_string(&uninst)
        {
            loc.registered_install_dirs.push(dir);
        }

        let local_appdata = known_folder(&FOLDERID_LocalAppData)
            .or_else(|| std::env::var_os("LOCALAPPDATA").map(PathBuf::from));
        let roaming_appdata = known_folder(&FOLDERID_RoamingAppData)
            .or_else(|| std::env::var_os("APPDATA").map(PathBuf::from));

        if let Some(ref local) = local_appdata {
            loc.default_install_dir = Some(local.join("Programs").join("Cesium"));
            for sub in [
                "cesium",
                "dev.s3lverd.cesium",
                "Cesium.exe.WebView2",
            ] {
                loc.appdata_dirs.push(local.join(sub));
            }
        }
        if let Some(ref roaming) = roaming_appdata {
            for sub in ["dev.s3lverd.cesium", "Cesium"] {
                loc.appdata_dirs.push(roaming.join(sub));
            }
            loc.shortcut_paths.push(
                roaming
                    .join("Microsoft")
                    .join("Internet Explorer")
                    .join("Quick Launch")
                    .join("User Pinned")
                    .join("TaskBar")
                    .join("Cesium.lnk"),
            );
        }

        if let Some(programs) = known_folder(&FOLDERID_Programs) {
            loc.shortcut_paths.push(programs.join("Cesium.lnk"));
            loc.shortcut_paths.push(programs.join("Cesium"));
        } else if let Some(ref roaming) = roaming_appdata {
            let programs = roaming
                .join("Microsoft")
                .join("Windows")
                .join("Start Menu")
                .join("Programs");
            loc.shortcut_paths.push(programs.join("Cesium.lnk"));
            loc.shortcut_paths.push(programs.join("Cesium"));
        }

        if let Some(desktop) = known_folder(&FOLDERID_Desktop) {
            loc.shortcut_paths.push(desktop.join("Cesium.lnk"));
        }

        for id in [&FOLDERID_Desktop, &FOLDERID_Downloads, &FOLDERID_Documents] {
            if let Some(p) = known_folder(id)
                && p.is_dir()
            {
                loc.scan_roots.push(p);
            }
        }
        loc.scan_roots.extend(fixed_drive_roots());

        for key in [APP_REG_PATH, UNINSTALL_REG_PATH, CLASSES_REG_PATH] {
            if hkcu_key_exists(key) {
                loc.registry_targets
                    .push(RegistryTarget::HkcuKey(key.to_string()));
            }
        }
        if hkcu_value_exists(RUN_REG_PATH, "Cesium") {
            loc.registry_targets.push(RegistryTarget::HkcuValue {
                subkey: RUN_REG_PATH.to_string(),
                value_name: "Cesium".to_string(),
            });
        }

        loc
    }

    fn normalize_win_path(raw: &str) -> String {
        strip_win_extended_prefix(raw)
            .replace('/', "\\")
            .to_ascii_lowercase()
    }

    fn normalize_dir_prefix(dir: &Path) -> String {
        let canon = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        let mut s = normalize_win_path(&canon.to_string_lossy());
        if !s.ends_with('\\') {
            s.push('\\');
        }
        s
    }

    pub fn list_cesium_processes(install_dirs: &[PathBuf]) -> Vec<RunningProc> {
        let prefixes: Vec<String> = install_dirs.iter().map(|d| normalize_dir_prefix(d)).collect();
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
                let _guard = HandleGuard(proc_h);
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
                    let norm_img = normalize_win_path(&img);
                    let file_name = Path::new(&img)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("process")
                        .to_string();
                    let lower_name = file_name.to_ascii_lowercase();

                    let inside_install = prefixes.iter().any(|p| norm_img.starts_with(p));
                    let is_temp_uninst = lower_name.starts_with("cesium-uninstall-")
                        && lower_name.ends_with(".exe");

                    if inside_install || is_temp_uninst {
                        out.push(RunningProc {
                            pid,
                            name: file_name,
                            path: img,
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

    unsafe extern "system" fn close_cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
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

    pub fn stop_processes(procs: &[RunningProc], install_dirs: &[PathBuf]) -> u32 {
        if procs.is_empty() {
            return 0;
        }
        let initial_pids: HashSet<u32> = procs.iter().map(|p| p.pid).collect();

        // 1. Graceful WM_CLOSE first.
        unsafe {
            let _ = EnumWindows(
                Some(close_cb),
                LPARAM(&initial_pids as *const HashSet<u32> as isize),
            );
        }

        let deadline = Instant::now() + Duration::from_millis(2500);
        let mut remaining = loop {
            let cur = list_cesium_processes(install_dirs);
            if cur.is_empty() || Instant::now() >= deadline {
                break cur;
            }
            thread::sleep(Duration::from_millis(100));
        };

        // 2. Force-terminate any stubborn processes so cleanup never gets stuck.
        if !remaining.is_empty() {
            for p in &remaining {
                if let Ok(h) = unsafe {
                    OpenProcess(PROCESS_TERMINATE | PROCESS_SYNCHRONIZE, false, p.pid)
                } {
                    let guard = HandleGuard(h);
                    unsafe {
                        let _ = TerminateProcess(guard.0, 1);
                        let _ = WaitForSingleObject(guard.0, 2000);
                    }
                }
            }
            let force_deadline = Instant::now() + Duration::from_millis(1500);
            loop {
                remaining = list_cesium_processes(install_dirs);
                if remaining.is_empty() || Instant::now() >= force_deadline {
                    break;
                }
                thread::sleep(Duration::from_millis(100));
            }
        }

        let remaining_pids: HashSet<u32> = remaining.iter().map(|p| p.pid).collect();
        let stopped = initial_pids
            .iter()
            .filter(|pid| !remaining_pids.contains(pid))
            .count() as u32;

        if stopped > 0 {
            thread::sleep(Duration::from_millis(300));
        }
        stopped
    }

    pub fn delete_registry_target(target: &RegistryTarget) -> Result<(), String> {
        match target {
            RegistryTarget::HkcuKey(subkey) => {
                let wsub = to_wide(subkey);
                let status = unsafe { RegDeleteTreeW(HKEY_CURRENT_USER, PCWSTR(wsub.as_ptr())) };
                if status.is_ok() || status == ERROR_FILE_NOT_FOUND {
                    Ok(())
                } else {
                    Err(format!("could not remove HKCU\\{subkey}: {status:?}"))
                }
            }
            RegistryTarget::HkcuValue { subkey, value_name } => {
                let wsub = to_wide(subkey);
                let mut hkey = HKEY::default();
                let status = unsafe {
                    RegOpenKeyExW(
                        HKEY_CURRENT_USER,
                        PCWSTR(wsub.as_ptr()),
                        Some(0),
                        KEY_SET_VALUE,
                        &mut hkey,
                    )
                };
                if status == ERROR_FILE_NOT_FOUND {
                    return Ok(());
                }
                if status.is_err() {
                    return Err(format!("could not open HKCU\\{subkey}: {status:?}"));
                }
                let _guard = RegKeyGuard(hkey);
                let wname = to_wide(value_name);
                let status = unsafe { RegDeleteValueW(hkey, PCWSTR(wname.as_ptr())) };
                if status.is_ok() || status == ERROR_FILE_NOT_FOUND {
                    Ok(())
                } else {
                    Err(format!(
                        "could not remove value {value_name} from HKCU\\{subkey}: {status:?}"
                    ))
                }
            }
        }
    }

    pub fn schedule_delete_on_reboot(path: &Path) -> bool {
        let wide = to_wide(path);
        unsafe {
            MoveFileExW(
                PCWSTR(wide.as_ptr()),
                PCWSTR::null(),
                MOVEFILE_DELAY_UNTIL_REBOOT,
            )
            .is_ok()
        }
    }

    pub fn schedule_self_delete_on_exit(exe: &Path, parent_dir: Option<&Path>) {
        let _ = schedule_delete_on_reboot(exe);
        let raw_exe = strip_win_extended_prefix(&exe.to_string_lossy());
        if raw_exe.is_empty()
            || raw_exe
                .chars()
                .any(|c| matches!(c, '"' | '\r' | '\n' | '\0' | '%'))
        {
            return;
        }
        let cmd_str = if let Some(dir) = parent_dir {
            let raw_dir = strip_win_extended_prefix(&dir.to_string_lossy());
            if !raw_dir.is_empty()
                && !raw_dir
                    .chars()
                    .any(|c| matches!(c, '"' | '\r' | '\n' | '\0' | '%'))
            {
                let _ = schedule_delete_on_reboot(dir);
                format!(
                    "/c for /l %i in (1,1,30) do (del /f /q \"{raw_exe}\" 2>nul & rmdir \"{raw_dir}\" 2>nul & if not exist \"{raw_exe}\" exit & ping -n 2 127.0.0.1 >nul)"
                )
            } else {
                format!(
                    "/c for /l %i in (1,1,30) do (del /f /q \"{raw_exe}\" 2>nul & if not exist \"{raw_exe}\" exit & ping -n 2 127.0.0.1 >nul)"
                )
            }
        } else {
            format!(
                "/c for /l %i in (1,1,30) do (del /f /q \"{raw_exe}\" 2>nul & if not exist \"{raw_exe}\" exit & ping -n 2 127.0.0.1 >nul)"
            )
        };
        let _ = std::process::Command::new("cmd.exe")
            .raw_arg(cmd_str)
            .creation_flags(CREATE_NO_WINDOW)
            .spawn();
    }

    pub fn pick_folder_dialog() -> Option<PathBuf> {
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
            return None;
        }
        let _com = ComGuard(should_uninit);

        unsafe {
            let dialog: IFileOpenDialog =
                CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER).ok()?;
            let opts = dialog.GetOptions().ok()?;
            dialog
                .SetOptions(opts | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM)
                .ok()?;
            let title = to_wide("Select a Cesium folder to remove");
            let _ = dialog.SetTitle(PCWSTR(title.as_ptr()));
            if dialog.Show(None).is_err() {
                return None;
            }
            let item = dialog.GetResult().ok()?;
            let pwstr = item.GetDisplayName(SIGDN_FILESYSPATH).ok()?;
            let path = pwstr.to_string().ok().map(PathBuf::from);
            CoTaskMemFree(Some(pwstr.0 as *const _));
            path
        }
    }
}
