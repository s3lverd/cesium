// Hide the console window for normal GUI launches on Windows.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! Standalone, lightweight cleanup executable (`Remove Cesium.exe`).
//!
//! Intended for when Cesium or its installers are broken or unresponsive.
//! Uses native Win32 dialogs with zero WebView2 or GPU runtime dependencies,
//! asks for explicit confirmation, and removes every trace of Cesium while
//! leaving game files untouched.

mod cleaner;
#[cfg(windows)]
mod ui_win;
mod win_sys;

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use cleaner::{remove_traces, scan_system, validate_extra_folder};

fn print_usage() {
    println!(
        "Remove Cesium: standalone cleanup utility\n\
         \n\
         Usage:\n\
         \x20 Remove Cesium.exe                   Open the confirmation dialog\n\
         \x20 Remove Cesium.exe --dry-run         List every Cesium trace found without deleting\n\
         \x20 Remove Cesium.exe --yes             Remove all detected Cesium traces without UI\n\
         \x20 Remove Cesium.exe --extra-dir DIR   Include an extra Cesium install folder\n\
         \x20 Remove Cesium.exe --help            Show this help"
    );
}

fn main() -> ExitCode {
    let mut dry_run = false;
    let mut auto_yes = false;
    let mut extra_dirs: Vec<PathBuf> = Vec::new();

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            "--dry-run" => dry_run = true,
            "--yes" | "-y" => auto_yes = true,
            "--extra-dir" => {
                let Some(val) = args.next() else {
                    eprintln!("Error: --extra-dir requires a folder path.");
                    return ExitCode::FAILURE;
                };
                match validate_extra_folder(&PathBuf::from(&val)) {
                    Ok(valid) => extra_dirs.push(valid),
                    Err(msg) => {
                        eprintln!("Error: {msg}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            other => {
                eprintln!("Unknown option: {other}");
                print_usage();
                return ExitCode::FAILURE;
            }
        }
    }

    if dry_run {
        let scan = scan_system(&extra_dirs);
        println!("{}", scan.summary_line());
        let details = scan.details_text();
        if !details.is_empty() {
            println!("\n{details}");
        }
        return ExitCode::SUCCESS;
    }

    if auto_yes {
        let scan = scan_system(&extra_dirs);
        if scan.is_empty() {
            println!("No traces of Cesium were found.");
            return ExitCode::SUCCESS;
        }
        let self_exe = env::current_exe().ok();
        let report = remove_traces(&scan, self_exe.as_deref(), false, &|pct, step| {
            println!("[{pct:3}%] {step}");
        });
        if let Some((exe, parent_dir)) = report.self_cleanup.as_ref() {
            win_sys::schedule_self_delete_on_exit(exe, parent_dir.as_deref());
        }
        println!("\n{}", report.summary_text());
        return if report.errors.is_empty() {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }

    #[cfg(windows)]
    {
        ui_win::run_gui(extra_dirs);
        ExitCode::SUCCESS
    }

    #[cfg(not(windows))]
    {
        let scan = scan_system(&extra_dirs);
        println!("Remove Cesium GUI runs on Windows. Detected on this host:");
        println!("{}", scan.summary_line());
        let details = scan.details_text();
        if !details.is_empty() {
            println!("\n{details}");
        }
        println!("\nRun with --yes to remove these items from the command line, or --dry-run to inspect.");
        ExitCode::SUCCESS
    }
}
