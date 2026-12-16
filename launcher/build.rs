use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    tauri_build::build();

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
        && env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu")
    {
        setup_gnu_webview2_shim();
    }
}

/// On `*-pc-windows-gnu`, `webview2-com-sys` dynamically links `WebView2Loader.dll`
/// instead of `WebView2LoaderStatic.lib`. Bundle `WebView2Loader.dll` and override
/// the import library with a thin forwarding shim so `Cesium.exe` stays single-file.
fn setup_gnu_webview2_shim() {
    let arch = env::var("CARGO_CFG_TARGET_ARCH").expect("CARGO_CFG_TARGET_ARCH not set");
    let (wv2_arch, mingw_prefix) = match arch.as_str() {
        "x86_64" => ("x64", "x86_64-w64-mingw32"),
        "x86" => ("x86", "i686-w64-mingw32"),
        "aarch64" => ("arm64", "aarch64-w64-mingw32"),
        other => panic!("unsupported Windows GNU arch for WebView2 shim: {other}"),
    };

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    let src_dll = find_webview2_loader_dll(&out_dir, wv2_arch).unwrap_or_else(|| {
        panic!("could not locate webview2-com-sys {wv2_arch}/WebView2Loader.dll under OUT_DIR")
    });
    println!("cargo:rerun-if-changed={}", src_dll.display());

    let dst_dll = out_dir.join("WebView2Loader.dll");
    fs::copy(&src_dll, &dst_dll).unwrap_or_else(|e| {
        panic!("failed to copy {} to {}: {e}", src_dll.display(), dst_dll.display())
    });

    let shim_c = out_dir.join("webview2_shim.c");
    fs::write(&shim_c, SHIM_C_SOURCE).expect("failed to write webview2_shim.c");

    let shim_o = out_dir.join("webview2_shim.o");
    let cc = env::var("CC")
        .or_else(|_| env::var(format!("CC_{}", env::var("TARGET").unwrap_or_default().replace('-', "_"))))
        .unwrap_or_else(|_| format!("{mingw_prefix}-gcc"));
    let status = Command::new(&cc)
        .args(["-O2", "-c"])
        .arg(&shim_c)
        .arg("-o")
        .arg(&shim_o)
        .status()
        .unwrap_or_else(|e| panic!("failed to spawn {cc}: {e}"));
    assert!(status.success(), "{cc} failed compiling webview2_shim.c");

    let ar = env::var("AR")
        .or_else(|_| env::var(format!("AR_{}", env::var("TARGET").unwrap_or_default().replace('-', "_"))))
        .unwrap_or_else(|_| format!("{mingw_prefix}-ar"));
    let shim_a = out_dir.join("libWebView2Loader.dll.a");
    let _ = fs::remove_file(&shim_a);
    let status = Command::new(&ar)
        .arg("rcs")
        .arg(&shim_a)
        .arg(&shim_o)
        .status()
        .unwrap_or_else(|e| panic!("failed to spawn {ar}: {e}"));
    assert!(status.success(), "{ar} failed archiving libWebView2Loader.dll.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
}

fn find_webview2_loader_dll(out_dir: &Path, wv2_arch: &str) -> Option<PathBuf> {
    let build_dir = out_dir.parent()?.parent()?;
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for entry in fs::read_dir(build_dir).ok()?.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else { continue };
        if !name_str.starts_with("webview2-com-sys-") {
            continue;
        }
        let candidate = entry.path().join("out").join(wv2_arch).join("WebView2Loader.dll");
        if let Ok(meta) = fs::metadata(&candidate)
            && meta.is_file()
        {
            let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
            if best.as_ref().is_none_or(|(t, _)| mtime >= *t) {
                best = Some((mtime, candidate));
            }
        }
    }
    best.map(|(_, p)| p)
}

const SHIM_C_SOURCE: &str = r#"#include <stdint.h>

typedef void* (*wv2_resolver_fn)(const char* name);
static wv2_resolver_fn volatile g_resolver = 0;

void cesium_webview2_set_resolver(wv2_resolver_fn fn) {
    g_resolver = fn;
}

static void* resolve(const char* name) {
    wv2_resolver_fn fn = g_resolver;
    return fn ? fn(name) : 0;
}

static int32_t wv2_missing(void) {
    return (int32_t)0x8007007EUL;
}

#define DEFINE_WV2_STUB(name, params, args) \
    typedef int32_t (__stdcall *pfn_##name) params; \
    int32_t __stdcall name params { \
        pfn_##name fn = (pfn_##name)resolve(#name); \
        if (!fn) return wv2_missing(); \
        return fn args; \
    } \
    const void* __imp_##name = (const void*)&name;

DEFINE_WV2_STUB(CompareBrowserVersions,
    (const uint16_t* v1, const uint16_t* v2, int32_t* res),
    (v1, v2, res))

DEFINE_WV2_STUB(CreateCoreWebView2Environment,
    (void* handler),
    (handler))

DEFINE_WV2_STUB(CreateCoreWebView2EnvironmentWithOptions,
    (const uint16_t* browser, const uint16_t* user_data, void* opts, void* handler),
    (browser, user_data, opts, handler))

DEFINE_WV2_STUB(GetAvailableCoreWebView2BrowserVersionString,
    (const uint16_t* browser, uint16_t** version),
    (browser, version))

DEFINE_WV2_STUB(GetAvailableCoreWebView2BrowserVersionStringWithOptions,
    (const uint16_t* browser, void* opts, uint16_t** version),
    (browser, opts, version))
"#;
