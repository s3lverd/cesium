//! Lightweight native Win32 TaskDialog UI for `Remove Cesium`.
//! Requires zero WebView2, zero GPU/DirectX, and zero external runtimes.

#![cfg(windows)]

use std::ffi::OsStr;
use std::mem::size_of;
use std::os::windows::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use windows::Win32::Foundation::{HWND, LPARAM, S_FALSE, S_OK, WPARAM};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Controls::{
    ICC_PROGRESS_CLASS, ICC_STANDARD_CLASSES, INITCOMMONCONTROLSEX, InitCommonControlsEx,
    TASKDIALOG_BUTTON, TASKDIALOG_NOTIFICATIONS, TASKDIALOGCONFIG, TASKDIALOGCONFIG_0,
    TD_ERROR_ICON, TD_INFORMATION_ICON, TD_WARNING_ICON, TDCBF_CANCEL_BUTTON, TDCBF_CLOSE_BUTTON,
    TDE_CONTENT, TDF_ALLOW_DIALOG_CANCELLATION, TDF_CALLBACK_TIMER, TDF_SHOW_PROGRESS_BAR,
    TDF_SIZE_TO_CONTENT, TDM_CLICK_BUTTON, TDM_ENABLE_BUTTON, TDM_SET_ELEMENT_TEXT,
    TDM_SET_PROGRESS_BAR_POS, TDM_SET_PROGRESS_BAR_RANGE, TDN_BUTTON_CLICKED, TDN_CREATED,
    TDN_TIMER, TaskDialogIndirect,
};
use windows::Win32::UI::WindowsAndMessaging::{
    IDCANCEL, MB_ICONERROR, MB_OK, MessageBoxW, SendMessageW,
};
use windows::core::{HRESULT, PCWSTR};

use crate::cleaner::{RemovalReport, ScanResult, remove_traces, scan_system, validate_extra_folder};
use crate::win_sys;

const BTN_REMOVE: i32 = 1001;
const BTN_PICK_FOLDER: i32 = 1002;
const BTN_RETRY: i32 = 1003;

fn to_wide(s: impl AsRef<OsStr>) -> Vec<u16> {
    s.as_ref().encode_wide().chain(Some(0)).collect()
}

fn init_controls() {
    let icc = INITCOMMONCONTROLSEX {
        dwSize: size_of::<INITCOMMONCONTROLSEX>() as u32,
        dwICC: ICC_STANDARD_CLASSES | ICC_PROGRESS_CLASS,
    };
    unsafe {
        let _ = InitCommonControlsEx(&icc);
    }
}

fn show_error_box(title: &str, text: &str) {
    let wt = to_wide(title);
    let wb = to_wide(text);
    unsafe {
        MessageBoxW(
            None,
            PCWSTR(wb.as_ptr()),
            PCWSTR(wt.as_ptr()),
            MB_OK | MB_ICONERROR,
        );
    }
}

enum ConfirmChoice {
    Remove,
    PickFolder,
    Cancel,
}

fn show_confirm_dialog(scan: &ScanResult) -> ConfirmChoice {
    let title = to_wide("Remove Cesium");
    let hinst = unsafe { GetModuleHandleW(None).unwrap_or_default() };

    if scan.is_empty() {
        let heading = to_wide("No traces of Cesium were found");
        let content = to_wide(
            "Cesium does not appear to be installed on this PC.\r\n\r\nChecked standard install folders, AppData caches, shortcuts, temporary files, and Windows registration. If Cesium is stored in a custom folder, you can select it below.",
        );
        let btn_pick_text = to_wide("Pick a Cesium folder...");
        let buttons = [TASKDIALOG_BUTTON {
            nButtonID: BTN_PICK_FOLDER,
            pszButtonText: PCWSTR(btn_pick_text.as_ptr()),
        }];

        let cfg = TASKDIALOGCONFIG {
            cbSize: size_of::<TASKDIALOGCONFIG>() as u32,
            hInstance: hinst.into(),
            dwFlags: TDF_ALLOW_DIALOG_CANCELLATION | TDF_SIZE_TO_CONTENT,
            dwCommonButtons: TDCBF_CLOSE_BUTTON,
            pszWindowTitle: PCWSTR(title.as_ptr()),
            Anonymous1: TASKDIALOGCONFIG_0 {
                pszMainIcon: TD_INFORMATION_ICON,
            },
            pszMainInstruction: PCWSTR(heading.as_ptr()),
            pszContent: PCWSTR(content.as_ptr()),
            cButtons: buttons.len() as u32,
            pButtons: buttons.as_ptr(),
            nDefaultButton: IDCANCEL.0,
            ..Default::default()
        };

        let mut clicked = 0i32;
        if unsafe { TaskDialogIndirect(&cfg, Some(&mut clicked), None, None) }.is_err() {
            return ConfirmChoice::Cancel;
        }
        return if clicked == BTN_PICK_FOLDER {
            ConfirmChoice::PickFolder
        } else {
            ConfirmChoice::Cancel
        };
    }

    let heading = to_wide("Remove every trace of Cesium from this PC?");
    let body_str = format!(
        "{}\r\n\r\nThis permanently deletes Cesium, saves, settings, mods, shader caches, shortcuts, AppData caches, and Windows registration. Your game files are not touched.",
        scan.summary_line()
    );
    let content = to_wide(&body_str);
    let details = to_wide(scan.details_text());
    let expand_open = to_wide("Hide details");
    let expand_closed = to_wide("Show what will be removed");

    let btn_remove_text = to_wide("Remove Cesium completely");
    let btn_pick_text = to_wide("Add another folder...");
    let buttons = [
        TASKDIALOG_BUTTON {
            nButtonID: BTN_REMOVE,
            pszButtonText: PCWSTR(btn_remove_text.as_ptr()),
        },
        TASKDIALOG_BUTTON {
            nButtonID: BTN_PICK_FOLDER,
            pszButtonText: PCWSTR(btn_pick_text.as_ptr()),
        },
    ];

    let cfg = TASKDIALOGCONFIG {
        cbSize: size_of::<TASKDIALOGCONFIG>() as u32,
        hInstance: hinst.into(),
        dwFlags: TDF_ALLOW_DIALOG_CANCELLATION | TDF_SIZE_TO_CONTENT,
        dwCommonButtons: TDCBF_CANCEL_BUTTON,
        pszWindowTitle: PCWSTR(title.as_ptr()),
        Anonymous1: TASKDIALOGCONFIG_0 {
            pszMainIcon: TD_WARNING_ICON,
        },
        pszMainInstruction: PCWSTR(heading.as_ptr()),
        pszContent: PCWSTR(content.as_ptr()),
        cButtons: buttons.len() as u32,
        pButtons: buttons.as_ptr(),
        // Keep Cancel as the default button so pressing Enter accidentally
        // never wipes saves or settings.
        nDefaultButton: IDCANCEL.0,
        pszExpandedInformation: PCWSTR(details.as_ptr()),
        pszExpandedControlText: PCWSTR(expand_open.as_ptr()),
        pszCollapsedControlText: PCWSTR(expand_closed.as_ptr()),
        ..Default::default()
    };

    let mut clicked = 0i32;
    if unsafe { TaskDialogIndirect(&cfg, Some(&mut clicked), None, None) }.is_err() {
        return ConfirmChoice::Cancel;
    }
    match clicked {
        BTN_REMOVE => ConfirmChoice::Remove,
        BTN_PICK_FOLDER => ConfirmChoice::PickFolder,
        _ => ConfirmChoice::Cancel,
    }
}

struct ProgressState {
    pct: u8,
    step: String,
    done: bool,
    report: Option<RemovalReport>,
}

unsafe extern "system" fn progress_callback(
    hwnd: HWND,
    msg: TASKDIALOG_NOTIFICATIONS,
    _wparam: WPARAM,
    _lparam: LPARAM,
    lprefdata: isize,
) -> HRESULT {
    let shared = unsafe { &*(lprefdata as *const Mutex<ProgressState>) };

    if msg == TDN_CREATED {
        // Range 0..100 (low word 0, high word 100) and disable Cancel while running.
        let range = (100usize << 16) as isize;
        unsafe {
            SendMessageW(
                hwnd,
                TDM_SET_PROGRESS_BAR_RANGE.0 as u32,
                Some(WPARAM(0)),
                Some(LPARAM(range)),
            );
            SendMessageW(
                hwnd,
                TDM_ENABLE_BUTTON.0 as u32,
                Some(WPARAM(IDCANCEL.0 as usize)),
                Some(LPARAM(0)),
            );
        }
        return S_OK;
    }

    if msg == TDN_BUTTON_CLICKED {
        // Ignore Cancel while removal is running; auto-close when done.
        let done = shared.lock().map(|g| g.done).unwrap_or(true);
        return if done { S_OK } else { S_FALSE };
    }

    if msg == TDN_TIMER {
        let (pct, step, done) = match shared.lock() {
            Ok(g) => (g.pct, g.step.clone(), g.done),
            Err(_) => (100, String::new(), true),
        };
        unsafe {
            SendMessageW(
                hwnd,
                TDM_SET_PROGRESS_BAR_POS.0 as u32,
                Some(WPARAM(pct as usize)),
                Some(LPARAM(0)),
            );
        }
        let wstep = to_wide(&step);
        unsafe {
            SendMessageW(
                hwnd,
                TDM_SET_ELEMENT_TEXT.0 as u32,
                Some(WPARAM(TDE_CONTENT.0 as usize)),
                Some(LPARAM(wstep.as_ptr() as isize)),
            );
        }
        if done {
            unsafe {
                SendMessageW(
                    hwnd,
                    TDM_ENABLE_BUTTON.0 as u32,
                    Some(WPARAM(IDCANCEL.0 as usize)),
                    Some(LPARAM(1)),
                );
                SendMessageW(
                    hwnd,
                    TDM_CLICK_BUTTON.0 as u32,
                    Some(WPARAM(IDCANCEL.0 as usize)),
                    Some(LPARAM(0)),
                );
            }
        }
    }

    S_OK
}

fn run_with_progress_dialog(scan: ScanResult) -> RemovalReport {
    let shared = Arc::new(Mutex::new(ProgressState {
        pct: 2,
        step: "Starting cleanup...".to_string(),
        done: false,
        report: None,
    }));

    let worker_state = Arc::clone(&shared);
    let self_exe = std::env::current_exe().ok();
    let handle = std::thread::spawn(move || {
        let report = remove_traces(&scan, self_exe.as_deref(), false, &|pct, step| {
            if let Ok(mut g) = worker_state.lock() {
                g.pct = pct;
                g.step = step.to_string();
            }
        });
        if let Ok(mut g) = worker_state.lock() {
            g.pct = 100;
            g.step = "Finishing...".to_string();
            g.report = Some(report);
            g.done = true;
        }
    });

    let title = to_wide("Remove Cesium");
    let heading = to_wide("Removing Cesium");
    let content = to_wide("Closing running Cesium apps...");
    let hinst = unsafe { GetModuleHandleW(None).unwrap_or_default() };

    let cfg = TASKDIALOGCONFIG {
        cbSize: size_of::<TASKDIALOGCONFIG>() as u32,
        hInstance: hinst.into(),
        dwFlags: TDF_SHOW_PROGRESS_BAR | TDF_CALLBACK_TIMER | TDF_SIZE_TO_CONTENT,
        dwCommonButtons: TDCBF_CANCEL_BUTTON,
        pszWindowTitle: PCWSTR(title.as_ptr()),
        Anonymous1: TASKDIALOGCONFIG_0 {
            pszMainIcon: TD_INFORMATION_ICON,
        },
        pszMainInstruction: PCWSTR(heading.as_ptr()),
        pszContent: PCWSTR(content.as_ptr()),
        pfCallback: Some(progress_callback),
        lpCallbackData: Arc::as_ptr(&shared) as isize,
        ..Default::default()
    };

    let _ = unsafe { TaskDialogIndirect(&cfg, None, None, None) };
    let _ = handle.join();

    shared
        .lock()
        .ok()
        .and_then(|mut g| g.report.take())
        .unwrap_or_default()
}

/// Returns true if the user asked to retry after partial failure.
fn show_result_dialog(report: &RemovalReport) -> bool {
    let title = to_wide("Remove Cesium");
    let hinst = unsafe { GetModuleHandleW(None).unwrap_or_default() };

    let (heading_str, icon) = if report.is_clean() {
        ("Cesium has been completely removed", TD_INFORMATION_ICON)
    } else if report.errors.is_empty() {
        ("Restart Windows to finish removal", TD_WARNING_ICON)
    } else {
        ("Some items could not be removed", TD_ERROR_ICON)
    };

    let heading = to_wide(heading_str);
    let content = to_wide(report.summary_text());
    let details = to_wide(report.details_text());
    let expand_open = to_wide("Hide details");
    let expand_closed = to_wide("Show cleanup log");

    let retry_text = to_wide("Try again");
    let retry_buttons = [TASKDIALOG_BUTTON {
        nButtonID: BTN_RETRY,
        pszButtonText: PCWSTR(retry_text.as_ptr()),
    }];

    let has_errors = !report.errors.is_empty();
    let cfg = TASKDIALOGCONFIG {
        cbSize: size_of::<TASKDIALOGCONFIG>() as u32,
        hInstance: hinst.into(),
        dwFlags: TDF_ALLOW_DIALOG_CANCELLATION | TDF_SIZE_TO_CONTENT,
        dwCommonButtons: TDCBF_CLOSE_BUTTON,
        pszWindowTitle: PCWSTR(title.as_ptr()),
        Anonymous1: TASKDIALOGCONFIG_0 { pszMainIcon: icon },
        pszMainInstruction: PCWSTR(heading.as_ptr()),
        pszContent: PCWSTR(content.as_ptr()),
        cButtons: if has_errors {
            retry_buttons.len() as u32
        } else {
            0
        },
        pButtons: if has_errors {
            retry_buttons.as_ptr()
        } else {
            std::ptr::null()
        },
        pszExpandedInformation: PCWSTR(details.as_ptr()),
        pszExpandedControlText: PCWSTR(expand_open.as_ptr()),
        pszCollapsedControlText: PCWSTR(expand_closed.as_ptr()),
        ..Default::default()
    };

    let mut clicked = 0i32;
    let _ = unsafe { TaskDialogIndirect(&cfg, Some(&mut clicked), None, None) };
    clicked == BTN_RETRY
}

pub fn run_gui(mut extra_dirs: Vec<PathBuf>) {
    init_controls();

    loop {
        let scan = scan_system(&extra_dirs);
        match show_confirm_dialog(&scan) {
            ConfirmChoice::Cancel => return,
            ConfirmChoice::PickFolder => {
                if let Some(picked) = win_sys::pick_folder_dialog() {
                    match validate_extra_folder(&picked) {
                        Ok(valid) => extra_dirs.push(valid),
                        Err(msg) => show_error_box("Remove Cesium", &msg),
                    }
                }
                continue;
            }
            ConfirmChoice::Remove => {
                let report = run_with_progress_dialog(scan);
                if let Some((exe, parent_dir)) = report.self_cleanup.as_ref() {
                    win_sys::schedule_self_delete_on_exit(exe, parent_dir.as_deref());
                }
                let retry = show_result_dialog(&report);
                if !retry {
                    return;
                }
            }
        }
    }
}
