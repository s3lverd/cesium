//! Exports the two data symbols the D3D12 loader reads to pick the Agility
//! SDK's runtime (`src/agility.rs`) and records the built source commit.
//!
//! All shader translation and BVH-walk ray-query lifting happen dynamically at
//! runtime inside `cesium-shader` from the user's own game binaries; no
//! pre-decompiled HLSL or pre-compiled DXIL game replacement shaders are built
//! or bundled.

use std::path::PathBuf;
use std::process::Command;

/// The commit the program is built from, for the first line of its log
/// (`src/header.rs`): `CESIUM_COMMIT` where the build sets it (a source
/// archive has no repository), else what git says of the checkout, with
/// `-dirty` when tracked files differ from it. "unknown" without either.
fn source_commit() {
    println!("cargo:rerun-if-env-changed=CESIUM_COMMIT");
    println!("cargo:rerun-if-env-changed=CESIUM_BUILD");
    let git = |args: &[&str]| -> Option<String> {
        let out = Command::new("git").args(args).output().ok()?;
        let text = String::from_utf8(out.stdout).ok()?;
        (out.status.success() && !text.trim().is_empty()).then(|| text.trim().to_owned())
    };
    // A commit or a checkout moves HEAD's log (a linked worktree has its own).
    for file in ["HEAD", "logs/HEAD"] {
        if let Some(path) = git(&["rev-parse", "--git-path", file]) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    let commit = std::env::var("CESIUM_COMMIT")
        .ok()
        .filter(|c| !c.trim().is_empty())
        .or_else(|| {
            let commit = git(&["rev-parse", "--short=12", "HEAD"])?;
            let dirty = Command::new("git")
                .args(["diff", "--quiet", "HEAD"])
                .status()
                .is_ok_and(|s| !s.success());
            Some(if dirty { format!("{commit}-dirty") } else { commit })
        });
    let commit = commit.unwrap_or_else(|| "unknown".to_owned());
    let commit: String = commit
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '.' | '_'))
        .collect();
    println!("cargo:rustc-env=CESIUM_COMMIT_BUILT={commit}");
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    source_commit();
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"));
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKPath,DATA");
        // A `winmm.dll` proxy beside the program is loaded by `mods::load_all`,
        // not while Windows starts the process: mods that read the host's
        // name then see `CESIUM_HOST_NAME` (`src/host_name.rs`).
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:winmm.dll");
        // Windows reads `D3D12SDKVersion` when `d3d12.dll` is loaded: on
        // its first use, after `agility::choose` set it in `main`.
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:d3d12.dll");
        println!("cargo:rustc-link-arg-bins=delayimp.lib");
    } else if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
        && std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu")
        && std::env::var("CARGO_CFG_TARGET_ABI").as_deref() == Ok("llvm")
    {
        // `*-pc-windows-gnullvm` links via `ld.lld` in MinGW PE mode: a `.def`
        // file exports only the two Agility SDK DATA symbols without turning
        // on `--export-all-symbols`, and `-Wl,--delayload=...` moves both
        // `winmm.dll` and `d3d12.dll` into the PE Delay Import Directory
        // (resolved by `__delayLoadHelper2` in `libmingwex.a`) so
        // `agility::choose` runs in `main` before `d3d12.dll` loads and
        // `CESIUM_HOST_NAME` is set before any `winmm.dll` proxy loads.
        let def = out.join("agility.def");
        std::fs::write(&def, "EXPORTS\n    D3D12SDKVersion DATA\n    D3D12SDKPath DATA\n")
            .expect("write Agility SDK export definition");
        println!("cargo:rustc-link-arg-bins={}", def.display());
        println!("cargo:rustc-link-arg-bins=-Wl,--delayload=winmm.dll");
        println!("cargo:rustc-link-arg-bins=-Wl,--delayload=d3d12.dll");
    }
}
