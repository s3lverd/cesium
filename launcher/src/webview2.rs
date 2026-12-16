//! The UI runs in Microsoft Edge WebView2. Windows 11 always has it and
//! Windows 10 gets it through Windows Update, but a stripped or offline
//! install can lack it. Check before Tauri tries to create a window, so the
//! user gets a clear way forward instead of a crash.

#[cfg(windows)]
mod imp {
    use windows::Win32::Foundation::ERROR_SUCCESS;
    use windows::Win32::System::Registry::{
        HKEY, HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW,
    };
    use windows::Win32::UI::Shell::ShellExecuteW;
    use windows::Win32::UI::WindowsAndMessaging::{
        IDYES, MB_ICONINFORMATION, MB_ICONWARNING, MB_OK, MB_YESNO, MessageBoxW, SW_SHOWNORMAL,
    };
    use windows::core::{HSTRING, PCWSTR, w};

    const CLIENT: &str = "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}";
    const DOWNLOAD: &str = "https://go.microsoft.com/fwlink/p/?LinkId=2124703";

    fn version_at(root: HKEY, key: &str) -> Option<String> {
        let key = HSTRING::from(key);
        let mut buf = [0u16; 64];
        let mut len = (buf.len() * 2) as u32;
        let rc = unsafe {
            RegGetValueW(root, &key, w!("pv"), RRF_RT_REG_SZ, None, Some(buf.as_mut_ptr().cast()), Some(&mut len))
        };
        if rc != ERROR_SUCCESS {
            return None;
        }
        let n = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        let v = String::from_utf16_lossy(&buf[..n]);
        (!v.is_empty() && v != "0.0.0.0").then_some(v)
    }

    pub fn installed() -> bool {
        let machine = [
            format!(r"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{CLIENT}"),
            format!(r"SOFTWARE\Microsoft\EdgeUpdate\Clients\{CLIENT}"),
        ];
        let user = format!(r"Software\Microsoft\EdgeUpdate\Clients\{CLIENT}");
        machine.iter().any(|k| version_at(HKEY_LOCAL_MACHINE, k).is_some())
            || version_at(HKEY_CURRENT_USER, &user).is_some()
    }

    pub fn ensure_available() -> bool {
        if installed() {
            return true;
        }
        let text = "Cesium needs Microsoft Edge WebView2, a free Windows component that \
                    this PC is missing.\n\nOpen Microsoft's download page now? After installing \
                    it, run Cesium again.";
        let answer = unsafe {
            MessageBoxW(None, &HSTRING::from(text), w!("Cesium"), MB_YESNO | MB_ICONWARNING)
        };
        if answer == IDYES {
            unsafe {
                ShellExecuteW(None, w!("open"), &HSTRING::from(DOWNLOAD), PCWSTR::null(), PCWSTR::null(), SW_SHOWNORMAL);
            }
        }
        false
    }

    pub fn message_box(title: &str, text: &str) {
        unsafe {
            MessageBoxW(None, &HSTRING::from(text), &HSTRING::from(title), MB_OK | MB_ICONINFORMATION);
        }
    }
}

#[cfg(all(windows, target_env = "gnu"))]
mod gnu_loader {
    use core::ffi::{c_char, c_void};
    use std::fs;
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::sync::OnceLock;

    static WEBVIEW2_LOADER_DLL: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/WebView2Loader.dll"));
    static HMODULE: OnceLock<usize> = OnceLock::new();

    type ResolverFn = unsafe extern "C" fn(*const c_char) -> *mut c_void;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
    }

    unsafe extern "C" {
        fn cesium_webview2_set_resolver(cb: ResolverFn);
    }

    fn fnv1a_64(bytes: &[u8]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    fn write_dll_at(dir: &Path) -> Option<PathBuf> {
        let path = dir.join("WebView2Loader.dll");
        if let Ok(meta) = fs::metadata(&path)
            && meta.is_file()
            && meta.len() == WEBVIEW2_LOADER_DLL.len() as u64
        {
            return Some(path);
        }
        fs::create_dir_all(dir).ok()?;
        let tmp = dir.join(format!("WebView2Loader.dll.tmp.{}", std::process::id()));
        let write_ok = (|| -> std::io::Result<()> {
            let mut f = fs::File::create(&tmp)?;
            f.write_all(WEBVIEW2_LOADER_DLL)?;
            f.sync_all()?;
            Ok(())
        })();
        if write_ok.is_err() {
            let _ = fs::remove_file(&tmp);
            return None;
        }
        if fs::rename(&tmp, &path).is_err() {
            let _ = fs::remove_file(&tmp);
            if fs::metadata(&path)
                .is_ok_and(|m| m.is_file() && m.len() == WEBVIEW2_LOADER_DLL.len() as u64)
            {
                return Some(path);
            }
            return None;
        }
        Some(path)
    }

    fn ensure_dll_on_disk() -> Option<PathBuf> {
        let tag = format!("{:016x}", fnv1a_64(WEBVIEW2_LOADER_DLL));
        if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA").filter(|s| !s.is_empty()) {
            let dir = PathBuf::from(local_app_data)
                .join("Cesium")
                .join("WebView2Loader")
                .join(&tag);
            if let Some(p) = write_dll_at(&dir) {
                return Some(p);
            }
        }
        let temp_dir = std::env::temp_dir()
            .join("Cesium")
            .join("WebView2Loader")
            .join(&tag);
        write_dll_at(&temp_dir)
    }

    fn load_module() -> usize {
        *HMODULE.get_or_init(|| {
            let Some(path) = ensure_dll_on_disk() else {
                return 0;
            };
            use std::os::windows::ffi::OsStrExt;
            let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
            let hmod = unsafe { LoadLibraryW(wide.as_ptr()) };
            hmod as usize
        })
    }

    unsafe extern "C" fn resolve_proc(name: *const c_char) -> *mut c_void {
        let hmod = load_module();
        if hmod == 0 {
            return core::ptr::null_mut();
        }
        unsafe { GetProcAddress(hmod as *mut c_void, name) }
    }

    pub fn init_loader() {
        unsafe { cesium_webview2_set_resolver(resolve_proc) };
        let _ = load_module();
    }
}

#[cfg(not(all(windows, target_env = "gnu")))]
mod gnu_loader {
    pub fn init_loader() {}
}

#[cfg(not(windows))]
mod imp {
    pub fn ensure_available() -> bool {
        true
    }
    pub fn message_box(title: &str, text: &str) {
        eprintln!("{title}: {text}");
    }
}

pub use gnu_loader::init_loader;
pub use imp::{ensure_available, message_box};
