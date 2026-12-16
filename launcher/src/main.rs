// The GUI subsystem keeps a console window from opening next to the app.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! One binary, three jobs. With a payload appended (the setup exe) it
//! installs or updates; started with `--uninstall` it removes an install;
//! otherwise it is the launcher. The web UI lives in `ui/`; the Rust side is
//! a thin command layer over `cesium-launcher-setup` and `cesium-launcher-core`.

mod webview2;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use cesium_launcher_api::{
    AppInfo, BuildInfo, CloseBlockersResult, DirCheck, Finished, InstallOptions, LauncherState, Mode, ModsState,
    PlayOptions, RunInfo, SetupState, ToolDef, ToolResult, UninstallOptions, UserDataSize,
};
use cesium_launcher_core::{AfterLaunch, Launcher};
use cesium_launcher_setup::Payload;
use tauri::{AppHandle, Emitter, Manager, State, WebviewUrl, WebviewWindowBuilder};

struct App {
    mode: Mode,
    build: BuildInfo,
    install_dir: Option<PathBuf>,
    payload: Option<Payload>,
    launcher: Option<Launcher>,
    /// One install or uninstall at a time.
    busy: Mutex<bool>,
}

type Shared = Arc<App>;

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

// ------------------------------------------------------------- shared ---

#[tauri::command]
fn app_info(app: State<Shared>) -> AppInfo {
    AppInfo {
        mode: app.mode,
        build: app.build.clone(),
        install_dir: app.install_dir.as_ref().map(|d| d.display().to_string()),
    }
}

/// Applies Windows 11 dark DWM frame styling (dark mode, borderless/no bright
/// DWM border, dark caption color, rounded corners, and a dark `#0f1115` class
/// brush) so borderless Tauri windows never show white borders on launch or resize.
#[cfg(windows)]
fn apply_dark_window_frame(window: &tauri::WebviewWindow) {
    use std::ffi::c_void;
    use std::sync::OnceLock;
    use windows::Win32::Foundation::{COLORREF, HWND};
    use windows::Win32::Graphics::Dwm::{
        DWM_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND, DWMWA_BORDER_COLOR, DWMWA_CAPTION_COLOR,
        DWMWA_COLOR_NONE, DWMWA_USE_IMMERSIVE_DARK_MODE, DWMWA_WINDOW_CORNER_PREFERENCE,
        DwmSetWindowAttribute,
    };
    use windows::Win32::Graphics::Gdi::CreateSolidBrush;
    use windows::Win32::UI::WindowsAndMessaging::{
        GCLP_HBRBACKGROUND, SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER,
        SetClassLongPtrW, SetWindowPos,
    };

    static DARK_BG_BRUSH: OnceLock<isize> = OnceLock::new();

    let Ok(raw_hwnd) = window.hwnd() else { return };
    let hwnd = HWND(raw_hwnd.0);

    unsafe {
        let dark: i32 = 1;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_USE_IMMERSIVE_DARK_MODE,
            (&raw const dark).cast::<c_void>(),
            std::mem::size_of::<i32>() as u32,
        );
        // Suppress Windows 11's default bright/white 1 px DWM border around dark frameless windows.
        let border: u32 = DWMWA_COLOR_NONE;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_BORDER_COLOR,
            (&raw const border).cast::<c_void>(),
            std::mem::size_of::<u32>() as u32,
        );
        // Match `.titlebar` (`#161920`, COLORREF 0x00BBGGRR) so no 1 px white top hairline shows.
        let caption: u32 = 0x0020_1916;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_CAPTION_COLOR,
            (&raw const caption).cast::<c_void>(),
            std::mem::size_of::<u32>() as u32,
        );
        let corner: DWM_WINDOW_CORNER_PREFERENCE = DWMWCP_ROUND;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_WINDOW_CORNER_PREFERENCE,
            (&raw const corner).cast::<c_void>(),
            std::mem::size_of::<DWM_WINDOW_CORNER_PREFERENCE>() as u32,
        );
        // Match `--bg` (`#0f1115`, COLORREF 0x00BBGGRR) so Win32 never paints white behind WebView2.
        let brush = *DARK_BG_BRUSH.get_or_init(|| CreateSolidBrush(COLORREF(0x0015_110F)).0 as isize);
        if brush != 0 {
            let _ = SetClassLongPtrW(hwnd, GCLP_HBRBACKGROUND, brush);
        }
        let _ = SetWindowPos(
            hwnd,
            None,
            0,
            0,
            0,
            0,
            SWP_FRAMECHANGED | SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE,
        );
    }
}

/// The UI calls this once it has painted its first frame, so the window
/// never shows a blank white rectangle.
#[tauri::command]
fn ui_ready(window: tauri::WebviewWindow) {
    #[cfg(windows)]
    apply_dark_window_frame(&window);
    let _ = window.show();
    let _ = window.set_focus();
}

/// Closing mid-install would leave the swap half done (recovery would put
/// things back on the next run, but there is no reason to risk it), so the
/// window stays open until setup finishes.
#[tauri::command]
fn quit(handle: AppHandle, app: State<Shared>) -> Result<(), String> {
    if *app.busy.lock().unwrap() {
        return Err("Setup is still working. It closes when it is done.".into());
    }
    if let Some(l) = app.launcher.as_ref() {
        if l.is_preparing() {
            l.cancel_prepare();
        }
        if l.is_downloading_dlss() {
            l.cancel_dlss_download();
        }
    }
    handle.exit(0);
    Ok(())
}

#[tauri::command]
async fn pick_folder(handle: AppHandle, start: Option<String>) -> Option<String> {
    use tauri_plugin_dialog::DialogExt;
    let mut dialog = handle.dialog().file();
    if let Some(start) = start.filter(|s| !s.is_empty()) {
        dialog = dialog.set_directory(start);
    }
    dialog.blocking_pick_folder().and_then(|p| p.into_path().ok()).map(|p| p.display().to_string())
}

#[tauri::command]
async fn pick_mod_files(handle: AppHandle) -> Vec<String> {
    use tauri_plugin_dialog::DialogExt;
    handle
        .dialog()
        .file()
        .add_filter("Mod files (.dll, .asi)", &["dll", "asi"])
        .blocking_pick_files()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|p| p.into_path().ok())
        .map(|p| p.display().to_string())
        .collect()
}

#[tauri::command]
fn reveal(path: String) -> Result<(), String> {
    cesium_launcher_core::reveal(std::path::Path::new(&path)).map_err(err)
}

#[tauri::command]
fn open_url(url: String) -> Result<(), String> {
    // Only the handful of links the UI shows; never arbitrary schemes.
    if !url.starts_with("https://") {
        return Err("Only https links can be opened.".into());
    }
    open_external(&url).map_err(err)
}

fn open_external(target: &str) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        std::process::Command::new("rundll32.exe")
            .args(["url.dll,FileProtocolHandler", target])
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .map(|_| ())
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open").arg(target).spawn().map(|_| ())
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        std::process::Command::new("xdg-open").arg(target).spawn().map(|_| ())
    }
}

// -------------------------------------------------------------- setup ---

fn payload(app: &App) -> Result<&Payload, String> {
    app.payload.as_ref().ok_or_else(|| "This copy of Cesium has nothing to install.".to_string())
}

#[tauri::command]
async fn setup_inspect(app: State<'_, Shared>) -> Result<SetupState, String> {
    Ok(cesium_launcher_setup::inspect(payload(&app)?))
}

#[tauri::command]
async fn setup_check_dir(app: State<'_, Shared>, dir: String) -> Result<DirCheck, String> {
    Ok(cesium_launcher_setup::check_dir(payload(&app)?, &dir))
}

#[tauri::command]
async fn setup_blockers(dir: String) -> Vec<cesium_launcher_api::Blocker> {
    cesium_launcher_setup::blockers(&dir)
}

#[tauri::command]
async fn setup_close_blockers(dir: String, force: Option<bool>) -> CloseBlockersResult {
    cesium_launcher_setup::close_blockers(&dir, force.unwrap_or(false))
}

#[tauri::command]
fn setup_install(handle: AppHandle, app: State<Shared>, opts: InstallOptions) -> Result<(), String> {
    payload(&app)?;
    {
        let mut busy = app.busy.lock().unwrap();
        if *busy {
            return Err("Setup is already running.".into());
        }
        *busy = true;
    }
    let app = Arc::clone(&app);
    std::thread::spawn(move || {
        let h = handle.clone();
        let progress = move |p| {
            let _ = h.emit("setup://progress", p);
        };
        let done: Finished = cesium_launcher_setup::install(app.payload.as_ref().expect("checked above"), &opts, &progress);
        *app.busy.lock().unwrap() = false;
        let _ = handle.emit("setup://finished", done);
    });
    Ok(())
}

#[tauri::command]
async fn setup_user_data_size(dir: String) -> UserDataSize {
    cesium_launcher_setup::user_data_size(std::path::Path::new(&dir))
}

#[tauri::command]
fn setup_uninstall(
    handle: AppHandle,
    app: State<Shared>,
    opts: UninstallOptions,
    dir: Option<String>,
) -> Result<(), String> {
    let target_dir = match app.mode {
        Mode::Uninstall => app.install_dir.clone().ok_or("No install was found to remove.")?,
        Mode::Setup => {
            let raw = dir.as_deref().ok_or("No install folder was provided to remove.")?;
            cesium_launcher_setup::validate_setup_uninstall_dir(raw)
                .ok_or("That folder does not look like a Cesium install and cannot be removed here.")?
        }
        Mode::Launcher => return Err("Uninstall is not available from the launcher window.".into()),
    };
    {
        let mut busy = app.busy.lock().unwrap();
        if *busy {
            return Err("Setup is already running.".into());
        }
        *busy = true;
    }
    let app = Arc::clone(&app);
    std::thread::spawn(move || {
        let h = handle.clone();
        let progress = move |p| {
            let _ = h.emit("uninstall://progress", p);
        };
        let done = cesium_launcher_setup::uninstall(&target_dir, &opts, &progress);
        *app.busy.lock().unwrap() = false;
        let _ = handle.emit("uninstall://finished", done);
    });
    Ok(())
}

#[tauri::command]
fn setup_launch_installed(handle: AppHandle, dir: String) -> Result<(), String> {
    cesium_launcher_setup::launch_installed(std::path::Path::new(&dir)).map_err(err)?;
    handle.exit(0);
    Ok(())
}

// ----------------------------------------------------------- launcher ---

fn launcher(app: &App) -> Result<&Launcher, String> {
    app.launcher.as_ref().ok_or_else(|| "The launcher is not available in setup.".to_string())
}

#[tauri::command]
async fn launcher_state(app: State<'_, Shared>, refresh: Option<bool>) -> Result<LauncherState, String> {
    Ok(launcher(&app)?.state(refresh.unwrap_or(false)))
}

#[tauri::command]
async fn settings_set(app: State<'_, Shared>, id: String, value: String) -> Result<LauncherState, String> {
    launcher(&app)?.set_setting(&id, &value).map_err(err)
}

#[tauri::command]
async fn settings_reset(app: State<'_, Shared>) -> Result<LauncherState, String> {
    launcher(&app)?.reset_settings().map_err(err)
}

#[tauri::command]
async fn first_run_done(app: State<'_, Shared>) -> Result<LauncherState, String> {
    launcher(&app)?.complete_first_run().map_err(err)
}

#[tauri::command]
async fn game_scan(app: State<'_, Shared>) -> Result<Vec<String>, String> {
    Ok(launcher(&app)?.scan_game_dirs())
}

#[tauri::command]
async fn game_set_dir(app: State<'_, Shared>, dir: String) -> Result<LauncherState, String> {
    launcher(&app)?.set_game_dir(&dir).map_err(err)
}

#[tauri::command]
fn play(handle: AppHandle, window: tauri::WebviewWindow, app: State<Shared>, opts: PlayOptions) -> Result<RunInfo, String> {
    use std::sync::atomic::{AtomicBool, Ordering};

    let l = launcher(&app)?;
    let after = l.after_launch();
    let handed_off = Arc::new(AtomicBool::new(false));
    let hs = handle.clone();
    let win_for_status = window;
    let on_status = Box::new(move |status: cesium_launcher_api::LaunchStatus| {
        let ready = status.phase == "ready";
        let _ = hs.emit("game://status", status);
        if ready && !handed_off.swap(true, Ordering::AcqRel) {
            match after {
                AfterLaunch::Minimize => {
                    let _ = win_for_status.minimize();
                }
                // The game keeps running on its own; cesium.exe is not our child job.
                AfterLaunch::Close => hs.exit(0),
                AfterLaunch::Stay => {}
            }
        }
    });
    let h = handle.clone();
    let on_exit = Box::new(move |exit| {
        if let Some(w) = h.get_webview_window("main") {
            let _ = w.unminimize();
            let _ = w.show();
            let _ = w.set_focus();
        }
        let _ = h.emit("game://exited", exit);
    });
    let run = l.play(opts, on_status, on_exit).map_err(err)?;
    Ok(run)
}

#[tauri::command]
fn game_stop(app: State<Shared>) -> Result<bool, String> {
    Ok(launcher(&app)?.stop_game())
}

#[tauri::command]
fn game_focus(app: State<Shared>) -> Result<(), String> {
    launcher(&app)?.focus_game();
    Ok(())
}

#[tauri::command]
async fn tools_list(app: State<'_, Shared>) -> Result<Vec<ToolDef>, String> {
    Ok(launcher(&app)?.tools())
}

#[tauri::command]
async fn tools_run(app: State<'_, Shared>, id: String) -> Result<ToolResult, String> {
    Ok(launcher(&app)?.run_tool(&id))
}

#[tauri::command]
fn shaders_prepare(
    handle: AppHandle,
    app: State<Shared>,
    repair: Option<bool>,
) -> Result<(), String> {
    let l = launcher(&app)?;
    let hp = handle.clone();
    let hf = handle;
    l.prepare_shaders(
        repair.unwrap_or(false),
        Box::new(move |progress| {
            let _ = hp.emit("shaders://progress", progress);
        }),
        Box::new(move |finished| {
            let _ = hf.emit("shaders://finished", finished);
        }),
    )
    .map_err(err)
}

#[tauri::command]
fn shaders_cancel(app: State<Shared>) -> Result<bool, String> {
    Ok(launcher(&app)?.cancel_prepare())
}

#[tauri::command]
fn dlss_download(handle: AppHandle, app: State<Shared>) -> Result<(), String> {
    let l = launcher(&app)?;
    let hp = handle.clone();
    let hf = handle;
    l.download_dlss(
        Box::new(move |progress| {
            let _ = hp.emit("dlss://progress", progress);
        }),
        Box::new(move |finished| {
            let _ = hf.emit("dlss://finished", finished);
        }),
    )
    .map_err(err)
}

#[tauri::command]
fn dlss_cancel(app: State<Shared>) -> Result<bool, String> {
    Ok(launcher(&app)?.cancel_dlss_download())
}

#[tauri::command]
async fn dlss_import_dir(app: State<'_, Shared>, dir: String) -> Result<LauncherState, String> {
    launcher(&app)?.import_dlss_dir(&dir).map_err(err)
}

#[tauri::command]
async fn mods_list(app: State<'_, Shared>) -> Result<ModsState, String> {
    Ok(launcher(&app)?.mods_state())
}

#[tauri::command]
async fn mods_set_enabled(app: State<'_, Shared>, enabled: bool) -> Result<ModsState, String> {
    launcher(&app)?.set_mods_enabled(enabled).map_err(err)
}

#[tauri::command]
async fn mods_toggle(app: State<'_, Shared>, id: String, enabled: bool) -> Result<ModsState, String> {
    launcher(&app)?.toggle_mod(&id, enabled).map_err(err)
}

#[tauri::command]
async fn mods_add(app: State<'_, Shared>, paths: Vec<String>) -> Result<ModsState, String> {
    let (state, _added) = launcher(&app)?.add_mod_files(&paths).map_err(err)?;
    Ok(state)
}

#[tauri::command]
async fn mods_remove(app: State<'_, Shared>, id: String) -> Result<ModsState, String> {
    launcher(&app)?.remove_mod(&id).map_err(err)
}

#[tauri::command]
async fn mods_set_advanced(app: State<'_, Shared>, host_name: String, asi_hosts: String) -> Result<ModsState, String> {
    launcher(&app)?.set_mod_advanced(&host_name, &asi_hosts).map_err(err)
}

// --------------------------------------------------------------- main ---

fn dev_mode() -> Option<String> {
    // Development only: run the UI of a mode without a payload or install.
    std::env::var("CESIUM_DEV_MODE").ok().filter(|_| cfg!(debug_assertions))
}

fn main() {
    if !webview2::ensure_available() {
        return;
    }
    webview2::init_loader();

    let args: Vec<String> = std::env::args().collect();
    let uninstall = args.iter().any(|a| a == "--uninstall");

    if uninstall {
        match cesium_launcher_setup::relaunch_for_uninstall() {
            Ok(true) => return,
            Ok(false) => {}
            Err(e) => {
                webview2::message_box("Cesium", &format!("Uninstall could not start: {e}"));
                return;
            }
        }
    }

    let payload = if uninstall {
        None
    } else {
        match cesium_launcher_setup::detect_payload() {
            Ok(p) => p,
            Err(e) => {
                webview2::message_box(
                    "Cesium Setup",
                    &format!("This setup file is damaged ({e}). Download it again and run the new copy."),
                );
                return;
            }
        }
    };

    let mode = match dev_mode().as_deref() {
        Some("setup") => Mode::Setup,
        Some("uninstall") => Mode::Uninstall,
        Some(_) => Mode::Launcher,
        None if uninstall => Mode::Uninstall,
        None if payload.is_some() => Mode::Setup,
        None => Mode::Launcher,
    };

    let _setup_guard = if mode == Mode::Setup {
        match cesium_launcher_setup::acquire_setup_instance_guard() {
            Some(guard) => Some(guard),
            None => {
                webview2::message_box(
                    "Cesium Setup",
                    "Another copy of Cesium Setup is already open. Switch to the open setup window or close it before trying again.",
                );
                return;
            }
        }
    } else {
        None
    };

    let dev_dir = std::env::var_os("CESIUM_DEV_INSTALL_DIR").map(PathBuf::from).filter(|_| cfg!(debug_assertions));
    let install_dir = match mode {
        Mode::Setup => None,
        Mode::Uninstall => dev_dir.or_else(cesium_launcher_setup::uninstall_target),
        Mode::Launcher => dev_dir
            .or_else(cesium_launcher_setup::current_install_dir)
            .or_else(resolve_portable_or_source_dir),
    };

    let build = match (&payload, &install_dir) {
        (Some(p), _) => p.info().build,
        (None, Some(dir)) => cesium_launcher_setup::installed_build(dir).unwrap_or_else(unknown_build),
        _ => unknown_build(),
    };

    let launcher = match (mode, &install_dir) {
        (Mode::Launcher, Some(dir)) => Some(Launcher::new(dir.clone(), build.clone())),
        _ => None,
    };

    let app: Shared = Arc::new(App { mode, build, install_dir, payload, launcher, busy: Mutex::new(false) });

    let mut builder = tauri::Builder::default().plugin(tauri_plugin_dialog::init());
    if mode == Mode::Launcher {
        // A second start of the launcher brings the open window forward.
        builder = builder.plugin(tauri_plugin_single_instance::init(|handle, _args, _cwd| {
            if let Some(w) = handle.get_webview_window("main") {
                let _ = w.unminimize();
                let _ = w.show();
                let _ = w.set_focus();
            }
        }));
    }

    let busy_app = Arc::clone(&app);
    let result = builder
        .on_window_event(move |_window, event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                if *busy_app.busy.lock().unwrap() {
                    api.prevent_close();
                } else if let Some(l) = busy_app.launcher.as_ref() {
                    if l.is_preparing() {
                        l.cancel_prepare();
                    }
                    if l.is_downloading_dlss() {
                        l.cancel_dlss_download();
                    }
                }
            }
        })
        .manage(app)
        .invoke_handler(tauri::generate_handler![
            app_info,
            ui_ready,
            quit,
            pick_folder,
            pick_mod_files,
            reveal,
            open_url,
            setup_inspect,
            setup_check_dir,
            setup_blockers,
            setup_close_blockers,
            setup_install,
            setup_user_data_size,
            setup_uninstall,
            setup_launch_installed,
            launcher_state,
            settings_set,
            settings_reset,
            first_run_done,
            game_scan,
            game_set_dir,
            play,
            game_stop,
            game_focus,
            tools_list,
            tools_run,
            shaders_prepare,
            shaders_cancel,
            dlss_download,
            dlss_cancel,
            dlss_import_dir,
            mods_list,
            mods_set_enabled,
            mods_toggle,
            mods_add,
            mods_remove,
            mods_set_advanced,
        ])
        .setup(move |tauri_app| {
            let (page, title, w, h, min) = match mode {
                Mode::Setup => ("setup.html", "Cesium Setup", 760.0, 540.0, None),
                Mode::Uninstall => ("setup.html", "Uninstall Cesium", 760.0, 540.0, None),
                Mode::Launcher => ("index.html", "Cesium", 1120.0, 700.0, Some((880.0, 580.0))),
            };
            let mut win = WebviewWindowBuilder::new(tauri_app, "main", WebviewUrl::App(page.into()))
                .title(title)
                .inner_size(w, h)
                .decorations(false)
                .shadow(true)
                .center()
                .visible(false)
                .theme(Some(tauri::Theme::Dark))
                .background_color(tauri::window::Color(15, 17, 21, 255))
                .resizable(min.is_some());
            if let Some((mw, mh)) = min {
                win = win.min_inner_size(mw, mh);
            }
            let window = win.build()?;
            #[cfg(windows)]
            apply_dark_window_frame(&window);
            // Safety net: if the page never reports ready (script error),
            // show the window anyway after a moment.
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(2500));
                #[cfg(windows)]
                apply_dark_window_frame(&window);
                let _ = window.show();
            });
            Ok(())
        })
        .build(tauri::generate_context!());

    match result {
        Ok(app) => app.run(|_handle, event| {
            if let tauri::RunEvent::Exit = event {
                // No-op unless this is the temporary uninstaller copy.
                cesium_launcher_setup::schedule_self_delete_on_exit();
            }
        }),
        Err(e) => webview2::message_box("Cesium", &format!("Cesium could not open its window: {e}")),
    }
}

fn resolve_portable_or_source_dir() -> Option<PathBuf> {
    let exe_dir = std::env::current_exe().ok()?.parent()?.to_path_buf();
    // Staged portable layout (e.g. dist\Cesium\Cesium.exe next to bin\cesium.exe).
    if exe_dir.join("bin").join("cesium.exe").is_file() {
        return Some(exe_dir);
    }
    // Running straight from a source build (e.g. launcher\target\release\Cesium.exe):
    // store runtime files under <repo_root>\run instead of cluttering target\.
    if let Some(repo_root) = cesium_launcher_core::find_repo_root(&exe_dir) {
        return Some(repo_root.join("run"));
    }
    Some(exe_dir)
}

fn unknown_build() -> BuildInfo {
    BuildInfo { version: "0".into(), commit: String::new(), branch: String::new(), built_at: String::new() }
}
