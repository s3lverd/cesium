#[allow(dead_code)]
#[path = "../../../pack/src/packer.rs"]
mod packer;

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use cesium_launcher_api::{Blocker, BuildInfo, InstallOptions, InstallPhase, Relation, UninstallOptions};
use tempfile::TempDir;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

use crate::install::{
    FolderLock, InstallHooks, JournalOp, SwapJournal, install_with_hooks, read_install_manifest,
    recover_leftover,
};
use crate::paths::{ONE_GIB, TEN_GIB, check_dir_with_free_override, find_legacy_in_roots};
use crate::payload::{
    MANIFEST_ENTRY, Payload, PayloadManifest, PayloadManifestFile, TRAILER_MAGIC, build_relation,
    clean_replace_dir_for, compare_versions, is_protected_path, sanitize_relative_path,
    version_relation,
};
use crate::platform::{
    build_self_delete_raw_args, normalize_win_dir_prefix_str, normalize_win_path_for_match,
    parse_install_dir_from_uninstall_string, strip_win_extended_prefix,
};
use crate::uninstall::{
    UninstallHooks, parse_uninstall_dir_arg, uninstall_target_from_args, uninstall_with_hooks,
    validate_setup_uninstall_dir,
};
use crate::{inspect_existing_dir, installed_build, user_data_size};

fn write_bytes(path: &Path, data: &[u8]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, data).unwrap();
}

/// Captures every regular file's relative path and exact byte contents under `root`.
fn snapshot_tree(root: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(root: &Path, cur: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        let Ok(entries) = fs::read_dir(cur) else {
            return;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            let meta = fs::symlink_metadata(&p).unwrap();
            if meta.is_dir() {
                walk(root, &p, out);
            } else if meta.is_file() {
                let rel = p
                    .strip_prefix(root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/");
                out.insert(rel, fs::read(&p).unwrap());
            }
        }
    }
    let mut map = BTreeMap::new();
    walk(root, root, &mut map);
    map
}

fn build_packed_setup(
    tmp: &Path,
    name: &str,
    stub_bytes: &[u8],
    version: &str,
    runtime_files: &[(&str, &[u8])],
) -> PathBuf {
    let stub_path = tmp.join(format!("{name}-stub.exe"));
    write_bytes(&stub_path, stub_bytes);

    let rt_dir = tmp.join(format!("{name}-runtime"));
    fs::create_dir_all(rt_dir.join("bin").join("shader-replace")).unwrap();
    for (rel, content) in runtime_files {
        write_bytes(&rt_dir.join(rel), content);
    }

    let out_path = tmp.join(format!("{name}-setup.exe"));
    let summary = packer::pack_setup(&packer::PackOptions {
        stub: stub_path,
        runtime: rt_dir,
        out: out_path.clone(),
        build: packer::PackBuildInfo {
            version: version.to_string(),
            commit: "abcdef12".to_string(),
            branch: "perf/work".to_string(),
            built_at: "2026-12-13T19:00:00Z".to_string(),
        },
    })
    .expect("pack_setup failed");
    assert_eq!(summary.version, version);
    out_path
}

/// Builds a raw setup exe with arbitrary zip entries (for adversarial zip-slip
/// and protected-path tests).
fn build_raw_setup(
    path: &Path,
    stub_bytes: &[u8],
    manifest: &PayloadManifest,
    entries: &[(&str, &[u8], bool)],
) {
    let mut zip_buf = std::io::Cursor::new(Vec::new());
    {
        let mut zw = ZipWriter::new(&mut zip_buf);
        let base_opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        for (name, data, is_symlink) in entries {
            if *is_symlink {
                let target = std::str::from_utf8(data).unwrap();
                zw.add_symlink(*name, target, base_opts).unwrap();
            } else {
                zw.start_file(*name, base_opts).unwrap();
                zw.write_all(data).unwrap();
            }
        }
        zw.start_file(MANIFEST_ENTRY, base_opts).unwrap();
        zw.write_all(&serde_json::to_vec(manifest).unwrap())
            .unwrap();
        zw.finish().unwrap();
    }
    let zip_bytes = zip_buf.into_inner();
    let mut f = File::create(path).unwrap();
    f.write_all(stub_bytes).unwrap();
    f.write_all(&zip_bytes).unwrap();
    f.write_all(TRAILER_MAGIC).unwrap();
    f.write_all(&(stub_bytes.len() as u64).to_le_bytes())
        .unwrap();
    f.write_all(&(zip_bytes.len() as u64).to_le_bytes())
        .unwrap();
}

#[test]
fn version_comparison_and_relations() {
    assert_eq!(compare_versions("1.2.3", "1.2.3"), Ordering::Equal);
    assert_eq!(compare_versions("1.2", "1.2.0.0"), Ordering::Equal);
    assert_eq!(compare_versions("1.10.0", "1.2.9"), Ordering::Greater);
    assert_eq!(
        compare_versions("2026.12.13.1907", "2026.12.13.1908"),
        Ordering::Less
    );
    // Non-numeric parts treated as 0 and never panic.
    assert_eq!(compare_versions("1.abc.2", "1.0.2"), Ordering::Equal);
    assert_eq!(compare_versions("", "0"), Ordering::Equal);
    assert_eq!(compare_versions("dev", "0.0.1"), Ordering::Less);

    assert_eq!(version_relation("2.0.0", "1.9.9"), Relation::Upgrade);
    assert_eq!(version_relation("1.2.0", "1.2"), Relation::Same);
    assert_eq!(version_relation("1.1.9", "1.2.0"), Relation::Downgrade);
}

#[test]
fn trailer_parse_valid_absent_and_damaged() {
    let tmp = TempDir::new().unwrap();

    // 1. Valid packed setup (bin/shader-replace is intentionally skipped by packer).
    let setup = build_packed_setup(
        tmp.path(),
        "valid",
        b"MZ-STUB-BYTES-1234",
        "2026.12.13.1907",
        &[
            ("bin/cesium.exe", b"cesium-binary"),
            ("bin/shader-replace/a.dxil", b"shader-a"),
            ("BUILD.txt", b"build 1"),
        ],
    );
    let payload = Payload::open(&setup)
        .expect("valid setup must parse")
        .expect("valid setup must contain payload");
    let info = payload.info();
    assert_eq!(info.build.version, "2026.12.13.1907");
    assert_eq!(info.file_count, 3); // 2 runtime files (shader-replace skipped) + Cesium.exe stub
    assert_eq!(
        info.size_bytes,
        (b"MZ-STUB-BYTES-1234".len()
            + b"cesium-binary".len()
            + b"build 1".len()) as u64
    );

    // 2. Absent magic (plain exe and tiny file < 32 bytes).
    let plain = tmp.path().join("plain.exe");
    write_bytes(&plain, b"MZ-PLAIN-EXECUTABLE-WITHOUT-TRAILER-DATA-HERE");
    assert!(Payload::open(&plain).unwrap().is_none());

    let tiny = tmp.path().join("tiny.exe");
    write_bytes(&tiny, b"MZ");
    assert!(Payload::open(&tiny).unwrap().is_none());

    // 3. Present magic with wrong length (extra trailing byte).
    let mut damaged_bytes = fs::read(&setup).unwrap();
    let len = damaged_bytes.len();
    // Corrupt zip_length in trailer so offset + len + 32 != file_len.
    let bad_len = 999_999u64.to_le_bytes();
    damaged_bytes[len - 8..].copy_from_slice(&bad_len);
    let damaged_len_path = tmp.path().join("damaged-len.exe");
    write_bytes(&damaged_len_path, &damaged_bytes);
    assert!(Payload::open(&damaged_len_path).is_err());

    // 4. Truncated zip bytes with matching trailer lengths (corrupt zip).
    let corrupt_zip = tmp.path().join("corrupt-zip.exe");
    let mut f = File::create(&corrupt_zip).unwrap();
    f.write_all(b"STUB").unwrap();
    f.write_all(b"NOT-A-VALID-ZIP-ARCHIVE").unwrap();
    f.write_all(TRAILER_MAGIC).unwrap();
    f.write_all(&4u64.to_le_bytes()).unwrap();
    f.write_all(&(b"NOT-A-VALID-ZIP-ARCHIVE".len() as u64).to_le_bytes())
        .unwrap();
    assert!(Payload::open(&corrupt_zip).is_err());
}

#[test]
fn zip_slip_and_unsafe_paths_are_rejected() {
    assert!(sanitize_relative_path("../evil.dll").is_err());
    assert!(sanitize_relative_path("bin/../../evil.dll").is_err());
    assert!(sanitize_relative_path("/etc/passwd").is_err());
    assert!(sanitize_relative_path(r"\Windows\System32\a.dll").is_err());
    assert!(sanitize_relative_path(r"C:\evil.dll").is_err());
    assert!(sanitize_relative_path("bin/file.txt:ads").is_err());
    assert!(sanitize_relative_path("").is_err());
    assert_eq!(
        sanitize_relative_path("bin\\cesium.exe").unwrap(),
        "bin/cesium.exe"
    );

    let tmp = TempDir::new().unwrap();
    let build = BuildInfo {
        version: "1.0.0".into(),
        commit: "1111".into(),
        branch: "main".into(),
        built_at: "2026-12-13T00:00:00Z".into(),
    };

    // Zip entry attempting parent traversal.
    let slip_exe = tmp.path().join("slip.exe");
    let manifest = PayloadManifest {
        build: build.clone(),
        files: vec![PayloadManifestFile {
            path: "bin/cesium.exe".into(),
            size: 3,
        }],
        size_bytes: 3,
        file_count: 1,
    };
    build_raw_setup(
        &slip_exe,
        b"STUB",
        &manifest,
        &[
            ("runtime/bin/cesium.exe", b"abc", false),
            ("runtime/../../escape.txt", b"bad", false),
        ],
    );
    assert!(Payload::open(&slip_exe).is_err());

    // Zip entry with absolute path.
    let abs_exe = tmp.path().join("abs.exe");
    build_raw_setup(
        &abs_exe,
        b"STUB",
        &manifest,
        &[
            ("runtime/bin/cesium.exe", b"abc", false),
            ("/abs/evil.txt", b"bad", false),
        ],
    );
    assert!(Payload::open(&abs_exe).is_err());

    // Zip entry with drive letter.
    let drive_exe = tmp.path().join("drive.exe");
    build_raw_setup(
        &drive_exe,
        b"STUB",
        &manifest,
        &[
            ("runtime/bin/cesium.exe", b"abc", false),
            ("runtime/C:/evil.txt", b"bad", false),
        ],
    );
    assert!(Payload::open(&drive_exe).is_err());

    // Unix symlink entry inside zip.
    let sym_exe = tmp.path().join("sym.exe");
    build_raw_setup(
        &sym_exe,
        b"STUB",
        &manifest,
        &[("runtime/bin/cesium.exe", b"/etc/passwd", true)],
    );
    assert!(Payload::open(&sym_exe).is_err());
}

#[test]
fn protected_paths_are_refused() {
    let protected_cases = [
        "data/save.bin",
        "DATA/slot1/save.dat",
        "cache/pipelines/blobs.bin",
        "logs/cesium.log",
        "mods/cool.pak",
        "mfg/config.bin",
        "bin/mfg/mfg.dll",
        "bin/streamline/sl.interposer.dll",
        "bin/dittosr/ditto.dll",
        "bin/SDL3.dll",
        "bin/sdl3.dll",
        "game-dir.txt",
        "options.ini",
        "user.env",
        "user.ps1",
        "launcher.json",
        ".cesium/install.json",
        "Cesium.exe",
    ];
    for p in protected_cases {
        assert!(is_protected_path(p), "expected protected path: {p}");
    }
    // controls.ini is allowed in payload (installed only if absent).
    assert!(!is_protected_path("controls.ini"));
    assert!(!is_protected_path("bin/cesium.exe"));

    let tmp = TempDir::new().unwrap();
    let bad_exe = tmp.path().join("protected.exe");
    let manifest = PayloadManifest {
        build: BuildInfo {
            version: "1.0.0".into(),
            commit: "1111".into(),
            branch: "main".into(),
            built_at: "2026-12-13T00:00:00Z".into(),
        },
        files: vec![PayloadManifestFile {
            path: "bin/streamline/sl.dll".into(),
            size: 3,
        }],
        size_bytes: 3,
        file_count: 1,
    };
    build_raw_setup(
        &bad_exe,
        b"STUB",
        &manifest,
        &[("runtime/bin/streamline/sl.dll", b"bad", false)],
    );
    let err = Payload::open(&bad_exe).unwrap_err();
    assert!(
        err.to_string().contains("protected"),
        "unexpected error: {err}"
    );
}

#[test]
fn fresh_install_and_update_preserve_user_data_and_clean_replace_shaders() {
    let tmp = TempDir::new().unwrap();

    // Build v1 setup; include user-data files in the runtime source dir to prove
    // cesium-pack skips them automatically.
    let setup_v1 = build_packed_setup(
        tmp.path(),
        "v1",
        b"STUB-V1-BINARY",
        "2026.12.10.1000",
        &[
            ("bin/cesium.exe", b"cesium-v1"),
            ("bin/old-only.dll", b"retire-me"),
            ("bin/shader-replace/keep.dxil", b"shader-keep-v1"),
            ("bin/shader-replace/retired.dxil", b"shader-retired-v1"),
            ("BUILD.txt", b"v1"),
            ("controls.ini", b"default-controls-v1"),
            // These should all be skipped by packer:
            ("data/should-not-pack.sav", b"nope"),
            ("cache/should-not-pack.bin", b"nope"),
            ("bin/streamline/sl.dll", b"nope"),
            ("run.bat", b"@echo off"),
            ("game-dir.txt", b"C:\\Game"),
        ],
    );
    let payload_v1 = Payload::open(&setup_v1).unwrap().unwrap();
    let install_dir = tmp.path().join("install");
    let phases = Mutex::new(Vec::new());
    let hooks = InstallHooks {
        skip_system_integration: true,
        free_space_override: Some(50 * ONE_GIB),
        ..Default::default()
    };

    let res = install_with_hooks(
        &payload_v1,
        &InstallOptions {
            dir: install_dir.display().to_string(),
            desktop_shortcut: false,
            start_menu_shortcut: true,
        },
        &|p| phases.lock().unwrap().push(p.phase),
        &hooks,
    );
    assert!(res.ok, "fresh install failed: {:?}", res.error);
    assert!(!res.rolled_back);
    assert_eq!(
        fs::read(install_dir.join("Cesium.exe")).unwrap(),
        b"STUB-V1-BINARY"
    );
    assert_eq!(
        fs::read(install_dir.join("bin/cesium.exe")).unwrap(),
        b"cesium-v1"
    );
    assert_eq!(
        fs::read(install_dir.join("controls.ini")).unwrap(),
        b"default-controls-v1"
    );
    assert!(!install_dir.join("run.bat").exists());
    assert!(!install_dir.join("data/should-not-pack.sav").exists());
    assert!(install_dir.join("cache").is_dir());
    assert!(install_dir.join("data").is_dir());
    assert!(install_dir.join("logs").is_dir());
    assert!(install_dir.join("mods").is_dir());
    assert!(!install_dir.join(".cesium/staging").exists());
    assert!(!install_dir.join(".cesium/backup").exists());
    assert!(!install_dir.join(".cesium/journal.json").exists());
    assert_eq!(
        installed_build(&install_dir).unwrap().version,
        "2026.12.10.1000"
    );
    let recorded_phases = phases.lock().unwrap();
    assert!(recorded_phases.contains(&InstallPhase::Preparing));
    assert!(recorded_phases.contains(&InstallPhase::Finishing));
    assert_eq!(recorded_phases.last(), Some(&InstallPhase::Done));

    // Simulate user activity after v1 install.
    write_bytes(&install_dir.join("data/save1.bin"), b"precious-save");
    write_bytes(&install_dir.join("cache/shaders/s.dxil"), b"cached-shader");
    write_bytes(&install_dir.join("controls.ini"), b"my-custom-bindings");
    write_bytes(&install_dir.join("bin/streamline/sl.dll"), b"user-dlss-fg");
    write_bytes(&install_dir.join("bin/SDL3.dll"), b"user-sdl3");
    write_bytes(&install_dir.join("game-dir.txt"), b"D:\\MyGame\n");
    write_bytes(&install_dir.join("launcher.json"), b"{\"fps\":60}");
    // Drop an untracked extra shader inside bin/shader-replace to confirm clean-replace.
    write_bytes(
        &install_dir.join("bin/shader-replace/stale-extra.dxil"),
        b"stale",
    );

    // Build v2 setup (retires old-only.dll and retired.dxil, adds new.dxil).
    let setup_v2 = build_packed_setup(
        tmp.path(),
        "v2",
        b"STUB-V2-BINARY-NEW",
        "2026.12.13.1907",
        &[
            ("bin/cesium.exe", b"cesium-v2-faster"),
            ("bin/shader-replace/keep.dxil", b"shader-keep-v2"),
            ("bin/shader-replace/new.dxil", b"shader-new-v2"),
            ("BUILD.txt", b"v2"),
            ("controls.ini", b"default-controls-v2"),
        ],
    );
    let payload_v2 = Payload::open(&setup_v2).unwrap().unwrap();
    let res2 = install_with_hooks(
        &payload_v2,
        &InstallOptions {
            dir: install_dir.display().to_string(),
            desktop_shortcut: false,
            start_menu_shortcut: true,
        },
        &|_| {},
        &hooks,
    );
    assert!(res2.ok, "update failed: {:?}", res2.error);
    assert_eq!(
        fs::read(install_dir.join("Cesium.exe")).unwrap(),
        b"STUB-V2-BINARY-NEW"
    );
    assert_eq!(
        fs::read(install_dir.join("bin/cesium.exe")).unwrap(),
        b"cesium-v2-faster"
    );
    assert_eq!(fs::read(install_dir.join("BUILD.txt")).unwrap(), b"v2");
    assert_eq!(
        installed_build(&install_dir).unwrap().version,
        "2026.12.13.1907"
    );

    // Clean-replace removed legacy/stale shaders; packer never ships bin/shader-replace; retired dll is gone.
    assert!(!install_dir.join("bin/shader-replace/retired.dxil").exists());
    assert!(!install_dir.join("bin/shader-replace/stale-extra.dxil").exists());
    assert!(!install_dir.join("bin/shader-replace/new.dxil").exists());
    assert!(!install_dir.join("bin/shader-replace/keep.dxil").exists());
    assert!(!install_dir.join("bin/old-only.dll").exists());

    // User data and edits were untouched!
    assert_eq!(
        fs::read(install_dir.join("data/save1.bin")).unwrap(),
        b"precious-save"
    );
    assert_eq!(
        fs::read(install_dir.join("cache/shaders/s.dxil")).unwrap(),
        b"cached-shader"
    );
    assert_eq!(
        fs::read(install_dir.join("controls.ini")).unwrap(),
        b"my-custom-bindings"
    );
    assert_eq!(
        fs::read(install_dir.join("bin/streamline/sl.dll")).unwrap(),
        b"user-dlss-fg"
    );
    assert_eq!(
        fs::read(install_dir.join("bin/SDL3.dll")).unwrap(),
        b"user-sdl3"
    );
    assert_eq!(
        fs::read(install_dir.join("game-dir.txt")).unwrap(),
        b"D:\\MyGame\n"
    );
    assert_eq!(
        fs::read(install_dir.join("launcher.json")).unwrap(),
        b"{\"fps\":60}"
    );
}

#[test]
fn injected_failure_mid_swap_rolls_back_byte_identically() {
    let tmp = TempDir::new().unwrap();
    let setup_v1 = build_packed_setup(
        tmp.path(),
        "rb-v1",
        b"STUB-V1",
        "1.0.0",
        &[
            ("bin/cesium.exe", b"cesium-v1-bytes"),
            ("bin/retired.dll", b"keep-on-rollback"),
            ("bin/shader-replace/old.dxil", b"old-shader-bytes"),
            ("BUILD.txt", b"build-v1"),
        ],
    );
    let setup_v2 = build_packed_setup(
        tmp.path(),
        "rb-v2",
        b"STUB-V2",
        "2.0.0",
        &[
            ("bin/cesium.exe", b"cesium-v2-bytes"),
            ("bin/new-sub/added.dll", b"should-disappear"),
            ("bin/shader-replace/new.dxil", b"new-shader-bytes"),
            ("BUILD.txt", b"build-v2"),
        ],
    );

    let install_dir = tmp.path().join("app");
    let ok_hooks = InstallHooks {
        skip_system_integration: true,
        free_space_override: Some(50 * ONE_GIB),
        ..Default::default()
    };
    let p1 = Payload::open(&setup_v1).unwrap().unwrap();
    assert!(
        install_with_hooks(
            &p1,
            &InstallOptions {
                dir: install_dir.display().to_string(),
                desktop_shortcut: false,
                start_menu_shortcut: false,
            },
            &|_| {},
            &ok_hooks,
        )
        .ok
    );
    write_bytes(&install_dir.join("data/save.bin"), b"save-bytes");

    let before = snapshot_tree(&install_dir);

    // Inject failure on Cesium.exe — AFTER bin/shader-replace, bin/cesium.exe,
    // bin/new-sub/added.dll, and BUILD.txt have already been swapped!
    let p2 = Payload::open(&setup_v2).unwrap().unwrap();
    let fail_hooks = InstallHooks {
        skip_system_integration: true,
        free_space_override: Some(50 * ONE_GIB),
        fail_on_swap_target: Some("Cesium.exe"),
        ..Default::default()
    };
    let failed = install_with_hooks(
        &p2,
        &InstallOptions {
            dir: install_dir.display().to_string(),
            desktop_shortcut: false,
            start_menu_shortcut: false,
        },
        &|_| {},
        &fail_hooks,
    );
    assert!(!failed.ok);
    assert!(failed.rolled_back);
    assert!(failed.error.is_some());

    let after = snapshot_tree(&install_dir);
    assert_eq!(before, after, "rollback must restore byte-identical state");
    assert!(!install_dir.join("bin/new-sub").exists());
    assert!(!install_dir.join(".cesium/staging").exists());
    assert!(!install_dir.join(".cesium/backup").exists());
    assert!(!install_dir.join(".cesium/journal.json").exists());
}

#[test]
fn leftover_journal_recovery_restores_interrupted_swap() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("crashed-app");
    let meta = root.join(".cesium");
    let backup = meta.join("backup");
    let staging = meta.join("staging");

    // Simulate state right after moving old bin/cesium.exe and bin/shader-replace
    // to backup and placing new ones, then crashing before commit.
    write_bytes(&backup.join("slot_000000/old.dxil"), b"old-shader");
    write_bytes(&backup.join("slot_000001"), b"old-cesium-exe");
    write_bytes(&root.join("bin/shader-replace/new.dxil"), b"partial-new-shader");
    write_bytes(&root.join("bin/cesium.exe"), b"partial-new-cesium");
    write_bytes(&staging.join("leftover.bin"), b"staged-trash");

    let journal = SwapJournal {
        state: "swapping".into(),
        ops: vec![
            JournalOp::MovedToBackup {
                target: "bin/shader-replace".into(),
                backup: "slot_000000".into(),
            },
            JournalOp::MovedFromStaging {
                target: "bin/shader-replace".into(),
                is_dir: true,
            },
            JournalOp::MovedToBackup {
                target: "bin/cesium.exe".into(),
                backup: "slot_000001".into(),
            },
            JournalOp::MovedFromStaging {
                target: "bin/cesium.exe".into(),
                is_dir: false,
            },
        ],
    };
    write_bytes(
        &meta.join("journal.json"),
        &serde_json::to_vec_pretty(&journal).unwrap(),
    );

    let rolled_back = recover_leftover(&root).unwrap();
    assert!(rolled_back);
    assert_eq!(fs::read(root.join("bin/cesium.exe")).unwrap(), b"old-cesium-exe");
    assert_eq!(
        fs::read(root.join("bin/shader-replace/old.dxil")).unwrap(),
        b"old-shader"
    );
    assert!(!root.join("bin/shader-replace/new.dxil").exists());
    assert!(!staging.exists());
    assert!(!backup.exists());
    assert!(!meta.join("journal.json").exists());
}

#[test]
fn uninstall_with_and_without_user_data_and_missing_manifest() {
    let tmp = TempDir::new().unwrap();
    let setup = build_packed_setup(
        tmp.path(),
        "uninst",
        b"STUB-EXE",
        "1.0.0",
        &[
            ("bin/cesium.exe", b"cesium-bin"),
            ("bin/shader-replace/a.dxil", b"shader-a"),
            ("BUILD.txt", b"b1"),
            ("controls.ini", b"user-controls"),
        ],
    );
    let payload = Payload::open(&setup).unwrap().unwrap();
    let install_hooks = InstallHooks {
        skip_system_integration: true,
        free_space_override: Some(50 * ONE_GIB),
        ..Default::default()
    };
    let uninst_hooks = UninstallHooks {
        skip_system_integration: true,
        ..Default::default()
    };

    // Case 1: uninstall keeping user data + unrelated file.
    let dir1 = tmp.path().join("keep-data");
    assert!(
        install_with_hooks(
            &payload,
            &InstallOptions {
                dir: dir1.display().to_string(),
                desktop_shortcut: false,
                start_menu_shortcut: false,
            },
            &|_| {},
            &install_hooks,
        )
        .ok
    );
    write_bytes(&dir1.join("data/save.bin"), b"12345");
    write_bytes(&dir1.join("cache/c.bin"), b"1234567890");
    write_bytes(&dir1.join("logs/a.log"), b"log");
    write_bytes(&dir1.join("mods/m.pak"), b"mod12");
    write_bytes(&dir1.join("game-dir.txt"), b"D:\\Game");
    write_bytes(&dir1.join("launcher.json"), b"{}");
    write_bytes(&dir1.join("my-notes.txt"), b"keep me");

    let sizes = user_data_size(&dir1);
    assert_eq!(sizes.saves_bytes, 5);
    assert_eq!(sizes.cache_bytes, 10);
    assert_eq!(sizes.other_bytes, 8);

    let res1 = uninstall_with_hooks(
        &dir1,
        &UninstallOptions {
            remove_user_data: false,
        },
        &|_| {},
        &uninst_hooks,
    );
    assert!(res1.ok, "uninstall failed: {:?}", res1.error);
    assert!(!dir1.join("Cesium.exe").exists());
    assert!(!dir1.join("bin/cesium.exe").exists());
    assert!(!dir1.join("bin/shader-replace").exists());
    assert!(!dir1.join("bin").exists()); // empty dir removed bottom-up
    assert!(!dir1.join(".cesium").exists());
    assert!(dir1.join("data/save.bin").is_file());
    assert!(dir1.join("cache/c.bin").is_file());
    assert!(dir1.join("controls.ini").is_file());
    assert!(dir1.join("game-dir.txt").is_file());
    assert!(dir1.join("launcher.json").is_file());
    assert!(dir1.join("my-notes.txt").is_file());

    // Case 2: uninstall WITH remove_user_data, still leaving unrelated file alone.
    let dir2 = tmp.path().join("drop-data");
    assert!(
        install_with_hooks(
            &payload,
            &InstallOptions {
                dir: dir2.display().to_string(),
                desktop_shortcut: false,
                start_menu_shortcut: false,
            },
            &|_| {},
            &install_hooks,
        )
        .ok
    );
    write_bytes(&dir2.join("data/save.bin"), b"12345");
    write_bytes(&dir2.join("cache/c.bin"), b"1234567890");
    write_bytes(&dir2.join("logs/a.log"), b"log");
    write_bytes(&dir2.join("mods/m.pak"), b"mod");
    write_bytes(&dir2.join("game-dir.txt"), b"D:\\Game");
    write_bytes(&dir2.join("launcher.json"), b"{}");
    write_bytes(&dir2.join("unrelated/keep.txt"), b"do not delete");

    // Create a symlink inside cache pointing to an outside dir to ensure
    // uninstall NEVER follows symlinks when deleting.
    let outside = tmp.path().join("outside-target");
    write_bytes(&outside.join("precious.txt"), b"outside");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&outside, dir2.join("cache/escape-link")).unwrap();

    let res2 = uninstall_with_hooks(
        &dir2,
        &UninstallOptions {
            remove_user_data: true,
        },
        &|_| {},
        &uninst_hooks,
    );
    assert!(res2.ok, "uninstall failed: {:?}", res2.error);
    assert!(!dir2.join("data").exists());
    assert!(!dir2.join("cache").exists());
    assert!(!dir2.join("logs").exists());
    assert!(!dir2.join("mods").exists());
    assert!(!dir2.join("game-dir.txt").exists());
    assert!(!dir2.join("launcher.json").exists());
    assert!(!dir2.join("Cesium.exe").exists());
    assert!(dir2.join("unrelated/keep.txt").is_file());
    // Outside symlink target MUST still exist!
    assert_eq!(fs::read(outside.join("precious.txt")).unwrap(), b"outside");

    // Case 3: uninstall refuses if install.json is missing.
    let bogus = tmp.path().join("no-manifest");
    write_bytes(&bogus.join("bin/cesium.exe"), b"something");
    let res3 = uninstall_with_hooks(
        &bogus,
        &UninstallOptions {
            remove_user_data: true,
        },
        &|_| {},
        &uninst_hooks,
    );
    assert!(!res3.ok);
    assert_eq!(res3.error.unwrap().code, "missing_install_record");
    assert!(bogus.join("bin/cesium.exe").is_file());
}

#[test]
fn check_dir_rules_blockers_and_legacy_discovery() {
    let tmp = TempDir::new().unwrap();
    let setup = build_packed_setup(
        tmp.path(),
        "chk",
        b"STUB",
        "1.0.0",
        &[
            ("bin/cesium.exe", b"cesium"),
            ("bin/shader-replace/x.dxil", b"x"),
        ],
    );
    let payload = Payload::open(&setup).unwrap().unwrap();

    // Non-absolute path.
    let c = check_dir_with_free_override(&payload, "relative/path", Some(50 * ONE_GIB));
    assert_eq!(c.error.unwrap().code, "not_absolute");

    // System folders.
    for sys in [
        r"C:\",
        r"C:\Windows",
        r"C:\Windows\Temp",
        r"C:\Program Files",
        r"C:\Program Files\Cesium",
        r"C:\Program Files (x86)\Cesium",
        r"C:\ProgramData\Cesium",
    ] {
        let c = check_dir_with_free_override(&payload, sys, Some(50 * ONE_GIB));
        assert_eq!(
            c.error.as_ref().map(|e| e.code.as_str()),
            Some("system_folder"),
            "expected system_folder for {sys}"
        );
    }

    // File path -> is_file.
    let a_file = tmp.path().join("plain.txt");
    write_bytes(&a_file, b"hi");
    let c = check_dir_with_free_override(&payload, &a_file.display().to_string(), Some(50 * ONE_GIB));
    assert_eq!(c.error.unwrap().code, "is_file");

    // Inside game folder -> inside_game_folder.
    let game_dir = tmp.path().join("game");
    write_bytes(&game_dir.join("MicrosoftGame.config"), b"<Game><TitleId>1234ABCD</TitleId></Game>");
    write_bytes(&game_dir.join("title.exe"), b"game");
    let c = check_dir_with_free_override(&payload, &game_dir.display().to_string(), Some(50 * ONE_GIB));
    assert_eq!(c.error.unwrap().code, "inside_game_folder");

    // Non-empty unrelated folder -> resolved_dir appends Cesium.
    let games_dir = tmp.path().join("Games");
    write_bytes(&games_dir.join("other-game.txt"), b"hi");
    let c = check_dir_with_free_override(&payload, &games_dir.display().to_string(), Some(50 * ONE_GIB));
    assert!(c.error.is_none());
    assert_eq!(PathBuf::from(&c.resolved_dir), games_dir.join("Cesium"));

    // Legacy folder -> stays as-is (does NOT append Cesium).
    let scan_root = tmp.path().join("FakeDrive");
    let legacy_dir = scan_root.join("Games").join("OldCesium");
    write_bytes(&legacy_dir.join("bin/cesium.exe"), b"old-cesium");
    write_bytes(&legacy_dir.join("game-dir.txt"), b"D:\\Scarlett\n");
    write_bytes(&legacy_dir.join("data/save.bin"), b"1234");
    write_bytes(&legacy_dir.join("cache/c.bin"), b"56789");
    let c = check_dir_with_free_override(&payload, &legacy_dir.display().to_string(), Some(50 * ONE_GIB));
    assert!(c.error.is_none());
    assert_eq!(PathBuf::from(&c.resolved_dir), legacy_dir);

    // Path too long (> 200 chars).
    let long_dir = tmp.path().join("a".repeat(210));
    let c = check_dir_with_free_override(&payload, &long_dir.display().to_string(), Some(50 * ONE_GIB));
    assert_eq!(c.error.unwrap().code, "path_too_long");

    // No space (< needed + 1 GB).
    let ok_dir = tmp.path().join("FreshDir");
    let c = check_dir_with_free_override(&payload, &ok_dir.display().to_string(), Some(500 * 1024 * 1024));
    assert_eq!(c.error.unwrap().code, "no_space");

    // Low space (< 10 GB remaining, but >= 1 GB margin).
    let c = check_dir_with_free_override(&payload, &ok_dir.display().to_string(), Some(5 * ONE_GIB));
    assert!(c.error.is_none());
    assert!(c.warnings.iter().any(|w| w.code == "low_space"));

    // Plenty of space (>= 10 GB remaining) -> no space warning.
    let c = check_dir_with_free_override(&payload, &ok_dir.display().to_string(), Some(TEN_GIB + ONE_GIB));
    assert!(c.error.is_none());
    assert!(c.warnings.is_empty());

    // OneDrive warning.
    let od_dir = tmp.path().join("OneDrive").join("Cesium");
    let c = check_dir_with_free_override(&payload, &od_dir.display().to_string(), Some(50 * ONE_GIB));
    assert!(c.error.is_none());
    assert!(c.warnings.iter().any(|w| w.code == "onedrive"));

    // UNC network_path is a warning, not a network_path error.
    let c = check_dir_with_free_override(&payload, r"\\server\share\Cesium", Some(50 * ONE_GIB));
    assert!(c.warnings.iter().any(|w| w.code == "network_path"));

    // Blockers fail fast with code in_use.
    let blocked_res = install_with_hooks(
        &payload,
        &InstallOptions {
            dir: ok_dir.display().to_string(),
            desktop_shortcut: false,
            start_menu_shortcut: false,
        },
        &|_| {},
        &InstallHooks {
            skip_system_integration: true,
            free_space_override: Some(50 * ONE_GIB),
            blockers_override: Some(vec![Blocker {
                pid: 4242,
                name: "The game (cesium.exe)".into(),
                is_game: true,
            }]),
            ..Default::default()
        },
    );
    assert!(!blocked_res.ok);
    assert_eq!(blocked_res.error.unwrap().code, "in_use");

    // Legacy discovery finds OldCesium at depth 2 (FakeDrive/Games/OldCesium) and reports game_dir + data_bytes.
    let found = find_legacy_in_roots(
        &[],
        &[scan_root],
        Instant::now() + Duration::from_secs(1),
    )
    .expect("should find legacy install");
    assert_eq!(PathBuf::from(&found.dir), legacy_dir);
    assert_eq!(found.game_dir.as_deref(), Some(r"D:\Scarlett"));
    assert_eq!(found.data_bytes, 9);

    // Uninstall arg parsing.
    let args = vec![
        "Cesium.exe".into(),
        "--uninstall".into(),
        "--uninstall-dir".into(),
        r"C:\Games\Cesium".into(),
    ];
    assert_eq!(
        parse_uninstall_dir_arg(&args),
        Some(PathBuf::from(r"C:\Games\Cesium"))
    );

    // Confirm read_install_manifest returns None for legacy folder.
    assert!(read_install_manifest(&legacy_dir).is_none());
}

#[test]
fn install_into_legacy_folder_updates_in_place_and_keeps_saves_and_bats() {
    let tmp = TempDir::new().unwrap();
    let legacy = tmp.path().join("CesiumOld");
    write_bytes(&legacy.join("bin/cesium.exe"), b"ancient-cesium");
    write_bytes(&legacy.join("bin/shader-replace/legacy-only.dxil"), b"old");
    write_bytes(&legacy.join("data/save.dat"), b"keep-save");
    write_bytes(&legacy.join("cache/c.bin"), b"keep-cache");
    write_bytes(&legacy.join("game-dir.txt"), b"E:\\Game\n");
    write_bytes(&legacy.join("launch.bat"), b"@echo off\r\n");

    let setup = build_packed_setup(
        tmp.path(),
        "leg-up",
        b"STUB-NEW",
        "2026.12.13.1930",
        &[
            ("bin/cesium.exe", b"modern-cesium"),
            ("bin/shader-replace/modern.dxil", b"modern"),
            ("BUILD.txt", b"new-build"),
        ],
    );
    let payload = Payload::open(&setup).unwrap().unwrap();
    let res = install_with_hooks(
        &payload,
        &InstallOptions {
            dir: legacy.display().to_string(),
            desktop_shortcut: false,
            start_menu_shortcut: false,
        },
        &|_| {},
        &InstallHooks {
            skip_system_integration: true,
            free_space_override: Some(50 * ONE_GIB),
            ..Default::default()
        },
    );
    assert!(res.ok, "legacy upgrade failed: {:?}", res.error);
    assert_eq!(PathBuf::from(&res.install_dir), legacy);
    assert_eq!(fs::read(legacy.join("bin/cesium.exe")).unwrap(), b"modern-cesium");
    assert_eq!(fs::read(legacy.join("Cesium.exe")).unwrap(), b"STUB-NEW");
    assert!(!legacy.join("bin/shader-replace/legacy-only.dxil").exists());
    assert!(!legacy.join("bin/shader-replace/modern.dxil").exists());
    assert_eq!(fs::read(legacy.join("data/save.dat")).unwrap(), b"keep-save");
    assert_eq!(fs::read(legacy.join("cache/c.bin")).unwrap(), b"keep-cache");
    assert_eq!(fs::read(legacy.join("game-dir.txt")).unwrap(), b"E:\\Game\n");
    assert_eq!(fs::read(legacy.join("launch.bat")).unwrap(), b"@echo off\r\n");
    assert_eq!(installed_build(&legacy).unwrap().version, "2026.12.13.1930");
}

#[test]
fn defect1_rollback_idempotency_and_corrupt_journal_preserve_backups() {
    let tmp = TempDir::new().unwrap();

    // Part A: Corrupt journal must fail recovery AND preserve backup/ and staging/
    // for manual recovery, and install() must tell the user where their backup is.
    let corrupt_dir = tmp.path().join("corrupt-app");
    write_bytes(&corrupt_dir.join(".cesium/journal.json"), b"{not valid json");
    write_bytes(&corrupt_dir.join(".cesium/backup/slot_000000"), b"precious-v1-exe");
    write_bytes(&corrupt_dir.join(".cesium/staging/partial.bin"), b"staged");

    assert!(
        recover_leftover(&corrupt_dir).is_err(),
        "corrupt journal must return Err"
    );
    assert_eq!(
        fs::read(corrupt_dir.join(".cesium/backup/slot_000000")).unwrap(),
        b"precious-v1-exe",
        "corrupt journal must keep backup/"
    );
    assert!(
        corrupt_dir.join(".cesium/staging/partial.bin").is_file(),
        "corrupt journal must keep staging/"
    );
    assert!(
        corrupt_dir.join(".cesium/journal.json").is_file(),
        "corrupt journal must keep journal.json"
    );

    let setup = build_packed_setup(
        tmp.path(),
        "d1",
        b"STUB-V2",
        "2.0.0",
        &[("bin/cesium.exe", b"cesium-v2")],
    );
    let payload = Payload::open(&setup).unwrap().unwrap();
    let res = install_with_hooks(
        &payload,
        &InstallOptions {
            dir: corrupt_dir.display().to_string(),
            desktop_shortcut: false,
            start_menu_shortcut: false,
        },
        &|_| {},
        &InstallHooks {
            skip_system_integration: true,
            free_space_override: Some(50 * ONE_GIB),
            ..Default::default()
        },
    );
    assert!(!res.ok);
    let prob = res.error.expect("must report problem on corrupt journal");
    assert!(
        prob.message.contains(".cesium") && prob.message.contains("backup"),
        "problem message must point user to backup folder, got: {}",
        prob.message
    );
    assert!(corrupt_dir.join(".cesium/backup/slot_000000").is_file());

    // Part B: Interrupted rollback retried after one file's backup was already
    // restored must NOT unlink the restored file.
    let retry_dir = tmp.path().join("retry-app");
    let meta = retry_dir.join(".cesium");
    let backup = meta.join("backup");
    // Simulate: Cesium.exe was ALREADY restored from slot_000001 (so slot_000001
    // is gone and Cesium.exe holds v1), while bin/cesium.exe still needs rollback
    // (slot_000000 still holds v1, bin/cesium.exe holds v2).
    write_bytes(&retry_dir.join("Cesium.exe"), b"restored-v1-stub");
    write_bytes(&retry_dir.join("bin/cesium.exe"), b"staged-v2-cesium");
    write_bytes(&backup.join("slot_000000"), b"backup-v1-cesium");
    let journal = SwapJournal {
        state: "swapping".into(),
        ops: vec![
            JournalOp::MovedToBackup {
                target: "bin/cesium.exe".into(),
                backup: "slot_000000".into(),
            },
            JournalOp::MovedFromStaging {
                target: "bin/cesium.exe".into(),
                is_dir: false,
            },
            JournalOp::MovedToBackup {
                target: "Cesium.exe".into(),
                backup: "slot_000001".into(),
            },
            JournalOp::MovedFromStaging {
                target: "Cesium.exe".into(),
                is_dir: false,
            },
        ],
    };
    write_bytes(
        &meta.join("journal.json"),
        &serde_json::to_vec_pretty(&journal).unwrap(),
    );

    assert!(recover_leftover(&retry_dir).unwrap());
    assert_eq!(
        fs::read(retry_dir.join("Cesium.exe")).unwrap(),
        b"restored-v1-stub",
        "retried rollback must not delete already-restored Cesium.exe"
    );
    assert_eq!(
        fs::read(retry_dir.join("bin/cesium.exe")).unwrap(),
        b"backup-v1-cesium",
        "retried rollback must restore remaining bin/cesium.exe"
    );

    // Part C: Failed inline rollback must keep journal.json and backup/,
    // persist progress for ops already undone, and succeed on retry once unlocked.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        let locked_root = tmp.path().join("locked-rb-app");
        let setup_v1 = build_packed_setup(
            tmp.path(),
            "d1-v1",
            b"STUB-V1",
            "1.0.0",
            &[("bin/cesium.exe", b"cesium-v1"), ("BUILD.txt", b"v1")],
        );
        let setup_v2 = build_packed_setup(
            tmp.path(),
            "d1-v2",
            b"STUB-V2",
            "2.0.0",
            &[("bin/cesium.exe", b"cesium-v2"), ("BUILD.txt", b"v2")],
        );
        let p1 = Payload::open(&setup_v1).unwrap().unwrap();
        let p2 = Payload::open(&setup_v2).unwrap().unwrap();
        let ok_hooks = InstallHooks {
            skip_system_integration: true,
            free_space_override: Some(50 * ONE_GIB),
            ..Default::default()
        };
        assert!(
            install_with_hooks(
                &p1,
                &InstallOptions {
                    dir: locked_root.display().to_string(),
                    desktop_shortcut: false,
                    start_menu_shortcut: false,
                },
                &|_| {},
                &ok_hooks,
            )
            .ok
        );

        // Simulate crash mid-swap, then lock bin/ so rollback fails on bin/cesium.exe
        // AFTER already undoing later ops (BUILD.txt).
        let crashed = install_with_hooks(
            &p2,
            &InstallOptions {
                dir: locked_root.display().to_string(),
                desktop_shortcut: false,
                start_menu_shortcut: false,
            },
            &|_| {},
            &InstallHooks {
                skip_system_integration: true,
                free_space_override: Some(50 * ONE_GIB),
                fail_on_swap_target: Some("Cesium.exe"),
                simulate_crash_on_swap_error: true,
                ..Default::default()
            },
        );
        assert!(!crashed.ok);
        let bin_dir = locked_root.join("bin");
        fs::set_permissions(&bin_dir, fs::Permissions::from_mode(0o555)).unwrap();

        let rb_err = recover_leftover(&locked_root);
        // Restore permissions immediately so cleanup never fails even on panic.
        fs::set_permissions(&bin_dir, fs::Permissions::from_mode(0o755)).unwrap();

        assert!(rb_err.is_err(), "rollback must fail while bin/ is read-only");
        assert!(
            locked_root.join(".cesium/journal.json").is_file(),
            "failed rollback must keep journal.json"
        );
        assert!(
            locked_root.join(".cesium/backup").is_dir(),
            "failed rollback must keep backup/"
        );

        // Retry rollback now that bin/ is writable: everything returns to v1.
        assert!(recover_leftover(&locked_root).unwrap());
        assert_eq!(fs::read(locked_root.join("bin/cesium.exe")).unwrap(), b"cesium-v1");
        assert_eq!(fs::read(locked_root.join("BUILD.txt")).unwrap(), b"v1");
        assert_eq!(fs::read(locked_root.join("Cesium.exe")).unwrap(), b"STUB-V1");
        assert!(!locked_root.join(".cesium/journal.json").exists());
        assert!(!locked_root.join(".cesium/backup").exists());
    }
}

#[cfg(unix)]
#[test]
fn defect2_symlink_escapes_are_refused_in_install_and_uninstall() {
    let tmp = TempDir::new().unwrap();
    let setup = build_packed_setup(
        tmp.path(),
        "d2",
        b"STUB-V1",
        "1.0.0",
        &[("bin/cesium.exe", b"new-cesium")],
    );
    let payload = Payload::open(&setup).unwrap().unwrap();
    let hooks = InstallHooks {
        skip_system_integration: true,
        free_space_override: Some(50 * ONE_GIB),
        ..Default::default()
    };

    // Case 1: Symlinked bin/ inside install dir must be refused without touching outside files.
    let outside = tmp.path().join("outside");
    write_bytes(&outside.join("cesium.exe"), b"outside-precious");
    let app_dir = tmp.path().join("app-symlink-bin");
    fs::create_dir_all(&app_dir).unwrap();
    std::os::unix::fs::symlink(&outside, app_dir.join("bin")).unwrap();

    let res = install_with_hooks(
        &payload,
        &InstallOptions {
            dir: app_dir.display().to_string(),
            desktop_shortcut: false,
            start_menu_shortcut: false,
        },
        &|_| {},
        &hooks,
    );
    assert!(!res.ok, "install into symlinked bin/ must fail");
    assert_eq!(
        fs::read(outside.join("cesium.exe")).unwrap(),
        b"outside-precious",
        "outside file must not be overwritten"
    );
    assert!(
        !app_dir.join(".cesium").exists(),
        "refused install must make no changes"
    );

    // Case 2: Symlinked install dir itself must be refused by uninstall without touching real dir.
    let real_app = tmp.path().join("real-app");
    let ok = install_with_hooks(
        &payload,
        &InstallOptions {
            dir: real_app.display().to_string(),
            desktop_shortcut: false,
            start_menu_shortcut: false,
        },
        &|_| {},
        &hooks,
    );
    assert!(ok.ok);

    let linked_app = tmp.path().join("linked-app");
    std::os::unix::fs::symlink(&real_app, &linked_app).unwrap();

    let uninst = uninstall_with_hooks(
        &linked_app,
        &UninstallOptions {
            remove_user_data: true,
        },
        &|_| {},
        &UninstallHooks {
            skip_system_integration: true,
            ..Default::default()
        },
    );
    assert!(!uninst.ok, "uninstall on symlinked install dir must fail");
    assert_eq!(
        uninst.error.as_ref().map(|e| e.code.as_str()),
        Some("symlink_not_allowed")
    );
    assert!(
        real_app.join(".cesium/install.json").is_file(),
        "real install.json must not be deleted"
    );
    assert!(
        real_app.join("Cesium.exe").is_file(),
        "real Cesium.exe must not be deleted"
    );

    // Case 3: Symlinked install dir itself must also be refused by install().
    let linked_install_target = tmp.path().join("linked-install-dir");
    let real_target = tmp.path().join("real-target-dir");
    fs::create_dir_all(&real_target).unwrap();
    std::os::unix::fs::symlink(&real_target, &linked_install_target).unwrap();
    let res_sym_root = install_with_hooks(
        &payload,
        &InstallOptions {
            dir: linked_install_target.display().to_string(),
            desktop_shortcut: false,
            start_menu_shortcut: false,
        },
        &|_| {},
        &hooks,
    );
    assert!(!res_sym_root.ok);
    assert_eq!(
        res_sym_root.error.as_ref().map(|e| e.code.as_str()),
        Some("symlink_not_allowed")
    );
    assert!(!real_target.join("Cesium.exe").exists());
}

#[test]
fn defect3_manifest_dir_entry_does_not_recurse_and_install_json_rolls_back() {
    let tmp = TempDir::new().unwrap();
    let setup = build_packed_setup(
        tmp.path(),
        "d3",
        b"STUB-V1",
        "1.0.0",
        &[("bin/cesium.exe", b"cesium-v1")],
    );
    let payload = Payload::open(&setup).unwrap().unwrap();
    let app = tmp.path().join("app-dir-entry");
    let hooks = InstallHooks {
        skip_system_integration: true,
        free_space_override: Some(50 * ONE_GIB),
        ..Default::default()
    };
    assert!(
        install_with_hooks(
            &payload,
            &InstallOptions {
                dir: app.display().to_string(),
                desktop_shortcut: false,
                start_menu_shortcut: false,
            },
            &|_| {},
            &hooks,
        )
        .ok
    );
    write_bytes(&app.join("bin/SDL3.dll"), b"user-sdl3");
    write_bytes(&app.join("bin/streamline/sl.dll"), b"user-sl");

    // Poison install.json with a directory entry "bin".
    let mut manifest = read_install_manifest(&app).unwrap();
    manifest.files.push("bin".into());
    write_bytes(
        &app.join(".cesium/install.json"),
        &serde_json::to_vec_pretty(&manifest).unwrap(),
    );

    let uninst = uninstall_with_hooks(
        &app,
        &UninstallOptions {
            remove_user_data: false,
        },
        &|_| {},
        &UninstallHooks {
            skip_system_integration: true,
            ..Default::default()
        },
    );
    assert!(uninst.ok, "uninstall failed: {:?}", uninst.error);
    assert_eq!(
        fs::read(app.join("bin/SDL3.dll")).unwrap(),
        b"user-sdl3",
        "directory entry in install.json must not recursively delete bin/SDL3.dll"
    );
    assert_eq!(
        fs::read(app.join("bin/streamline/sl.dll")).unwrap(),
        b"user-sl",
        "directory entry in install.json must not recursively delete bin/streamline/"
    );

    // Part B: Crash between swapping install.json (v2) and marking journal committed
    // must restore BOTH binaries AND install.json back to v1 on recovery.
    let crash_app = tmp.path().join("app-crash-before-commit");
    assert!(
        install_with_hooks(
            &payload,
            &InstallOptions {
                dir: crash_app.display().to_string(),
                desktop_shortcut: false,
                start_menu_shortcut: false,
            },
            &|_| {},
            &hooks,
        )
        .ok
    );
    write_bytes(&crash_app.join("bin/SDL3.dll"), b"keep-sdl3-on-update");
    // Also poison old install.json with "bin" to verify old-manifest stale removal
    // never deletes directories!
    let mut old_m = read_install_manifest(&crash_app).unwrap();
    old_m.files.push("bin".into());
    write_bytes(
        &crash_app.join(".cesium/install.json"),
        &serde_json::to_vec_pretty(&old_m).unwrap(),
    );

    let setup_v2 = build_packed_setup(
        tmp.path(),
        "d3-v2",
        b"STUB-V2",
        "2.0.0",
        &[("bin/cesium.exe", b"cesium-v2")],
    );
    let p2 = Payload::open(&setup_v2).unwrap().unwrap();
    let crashed = install_with_hooks(
        &p2,
        &InstallOptions {
            dir: crash_app.display().to_string(),
            desktop_shortcut: false,
            start_menu_shortcut: false,
        },
        &|_| {},
        &InstallHooks {
            skip_system_integration: true,
            free_space_override: Some(50 * ONE_GIB),
            fail_before_commit: true,
            simulate_crash_on_swap_error: true,
            ..Default::default()
        },
    );
    assert!(!crashed.ok);
    // At the simulated crash point, install.json on disk is v2 and binaries are v2!
    assert_eq!(installed_build(&crash_app).unwrap().version, "2.0.0");
    assert_eq!(fs::read(crash_app.join("bin/cesium.exe")).unwrap(), b"cesium-v2");
    // Recovery rolls back BOTH binaries and install.json to v1, and preserved bin/SDL3.dll!
    assert!(recover_leftover(&crash_app).unwrap());
    assert_eq!(
        installed_build(&crash_app).unwrap().version,
        "1.0.0",
        "recovery must roll install.json back to v1 alongside binaries"
    );
    assert_eq!(fs::read(crash_app.join("bin/cesium.exe")).unwrap(), b"cesium-v1");
    assert_eq!(fs::read(crash_app.join("Cesium.exe")).unwrap(), b"STUB-V1");
    assert_eq!(
        fs::read(crash_app.join("bin/SDL3.dll")).unwrap(),
        b"keep-sdl3-on-update"
    );
}

#[test]
fn defect4_disk_space_check_requires_full_payload_plus_one_gib() {
    let tmp = TempDir::new().unwrap();
    let big = vec![0xABu8; 8 * 1024 * 1024]; // 8 MiB
    let setup = build_packed_setup(
        tmp.path(),
        "d4",
        b"STUB",
        "1.0.0",
        &[("bin/cesium.exe", &big)],
    );
    let payload = Payload::open(&setup).unwrap().unwrap();
    let app = tmp.path().join("space-app");
    assert!(
        install_with_hooks(
            &payload,
            &InstallOptions {
                dir: app.display().to_string(),
                desktop_shortcut: false,
                start_menu_shortcut: false,
            },
            &|_| {},
            &InstallHooks {
                skip_system_integration: true,
                free_space_override: Some(50 * ONE_GIB),
                ..Default::default()
            },
        )
        .ok
    );

    // Free space is 1 GiB + 1 MiB: enough for net (0) + 1 GiB,
    // but NOT enough for full staging payload (8 MiB) + 1 GiB.
    let c = check_dir_with_free_override(
        &payload,
        &app.display().to_string(),
        Some(ONE_GIB + 1024 * 1024),
    );
    assert_eq!(
        c.error.as_ref().map(|e| e.code.as_str()),
        Some("no_space"),
        "update must block when free < payload_size + 1 GiB"
    );

    // Free space is 10 GiB + 1 MiB: enough for full staging (8 MiB + 1 GiB),
    // and net remaining (10 GiB + 1 MiB - 0) >= 10 GiB, so NO low_space warning!
    let c2 = check_dir_with_free_override(
        &payload,
        &app.display().to_string(),
        Some(TEN_GIB + 1024 * 1024),
    );
    assert!(c2.error.is_none());
    assert!(
        !c2.warnings.iter().any(|w| w.code == "low_space"),
        "low_space warning should use net figure"
    );
}

#[test]
fn defect5_medium_edge_cases() {
    let tmp = TempDir::new().unwrap();

    // 5a: Trailing dot/space segments rejected by sanitize_relative_path and caught by is_protected_path.
    assert!(sanitize_relative_path("data./save.bin").is_err());
    assert!(sanitize_relative_path("game-dir.txt.").is_err());
    assert!(sanitize_relative_path("data /save.bin").is_err());
    assert!(sanitize_relative_path("bin/cesium.exe ").is_err());
    assert!(is_protected_path("data./save.bin"));
    assert!(is_protected_path("game-dir.txt."));
    assert!(is_protected_path("Data/save.bin"));
    assert!(is_protected_path("Data/"));
    assert_eq!(
        clean_replace_dir_for("BIN/Shader-Replace/a.dxil"),
        Some("bin/shader-replace")
    );

    // 5b: Update with no bin/shader-replace files must clean out v1 shaders.
    let v1 = build_packed_setup(
        tmp.path(),
        "d5-v1",
        b"STUB-V1",
        "1.0.0",
        &[
            ("bin/cesium.exe", b"v1"),
            ("bin/shader-replace/old.dxil", b"old-shader"),
        ],
    );
    let v2 = build_packed_setup(
        tmp.path(),
        "d5-v2",
        b"STUB-V2",
        "2.0.0",
        &[("bin/cesium.exe", b"v2")],
    );
    let app = tmp.path().join("shader-clean");
    let hooks = InstallHooks {
        skip_system_integration: true,
        free_space_override: Some(50 * ONE_GIB),
        ..Default::default()
    };
    let p1 = Payload::open(&v1).unwrap().unwrap();
    let p2 = Payload::open(&v2).unwrap().unwrap();
    assert!(
        install_with_hooks(
            &p1,
            &InstallOptions {
                dir: app.display().to_string(),
                desktop_shortcut: false,
                start_menu_shortcut: false,
            },
            &|_| {},
            &hooks,
        )
        .ok
    );
    // Simulate legacy pre-runtime-lifting install that had bin/shader-replace/old.dxil on disk.
    write_bytes(&app.join("bin/shader-replace/old.dxil"), b"old");
    assert!(app.join("bin/shader-replace/old.dxil").is_file());
    assert!(
        install_with_hooks(
            &p2,
            &InstallOptions {
                dir: app.display().to_string(),
                desktop_shortcut: false,
                start_menu_shortcut: false,
            },
            &|_| {},
            &hooks,
        )
        .ok
    );
    assert!(
        !app.join("bin/shader-replace/old.dxil").exists(),
        "stale v1 shader must be removed even when v2 has no shader-replace files"
    );

    // 5c: System folder lexical normalization + no Cesium\Cesium doubling.
    for sys in [
        r"C:\\Windows",
        r"C:\Temp\..\Windows",
        r"C:\Temp\..\Windows\System32",
    ] {
        let c = check_dir_with_free_override(&p2, sys, Some(50 * ONE_GIB));
        assert_eq!(
            c.error.as_ref().map(|e| e.code.as_str()),
            Some("system_folder"),
            "expected system_folder for {sys}"
        );
    }

    let named_lc = tmp.path().join("Cesium");
    write_bytes(&named_lc.join("notes.txt"), b"hi");
    let c = check_dir_with_free_override(&p2, &named_lc.display().to_string(), Some(50 * ONE_GIB));
    assert!(c.error.is_none());
    assert_eq!(
        PathBuf::from(&c.resolved_dir),
        named_lc,
        "must not double Cesium\\Cesium"
    );

    // 5d: --uninstall-dir rejects empty, relative, and system folders (and
    // uninstall_target_from_args returns None rather than falling back).
    for bad in ["", "   ", "relative/dir", ".", r"C:\Windows", r"C:\"] {
        let args = vec![
            "Cesium.exe".into(),
            "--uninstall".into(),
            "--uninstall-dir".into(),
            bad.into(),
        ];
        assert_eq!(
            parse_uninstall_dir_arg(&args),
            None,
            "must reject --uninstall-dir {bad:?}"
        );
        assert_eq!(
            uninstall_target_from_args(&args),
            None,
            "uninstall_target must return None for --uninstall-dir {bad:?}"
        );
    }

    // 5e: Rollback restores broken relative symlinks from backup.
    #[cfg(unix)]
    {
        let sym_root = tmp.path().join("broken-sym-rb");
        let meta = sym_root.join(".cesium");
        let backup = meta.join("backup");
        fs::create_dir_all(&backup).unwrap();
        std::os::unix::fs::symlink("nonexistent-rel-target", backup.join("slot_000000")).unwrap();
        let journal = SwapJournal {
            state: "swapping".into(),
            ops: vec![JournalOp::MovedToBackup {
                target: "bin/broken.link".into(),
                backup: "slot_000000".into(),
            }],
        };
        write_bytes(
            &meta.join("journal.json"),
            &serde_json::to_vec_pretty(&journal).unwrap(),
        );
        assert!(recover_leftover(&sym_root).unwrap());
        assert!(
            fs::symlink_metadata(sym_root.join("bin/broken.link")).is_ok(),
            "broken relative symlink must be restored from backup"
        );
    }
}

#[cfg(unix)]
#[test]
fn defect6_failed_uninstall_preserves_registry_and_shortcuts() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new().unwrap();
    let setup = build_packed_setup(
        tmp.path(),
        "d6",
        b"STUB-V1",
        "1.0.0",
        &[("bin/cesium.exe", b"cesium-v1")],
    );
    let payload = Payload::open(&setup).unwrap().unwrap();
    let app = tmp.path().join("fail-uninst-app");
    assert!(
        install_with_hooks(
            &payload,
            &InstallOptions {
                dir: app.display().to_string(),
                desktop_shortcut: false,
                start_menu_shortcut: false,
            },
            &|_| {},
            &InstallHooks {
                skip_system_integration: true,
                free_space_override: Some(50 * ONE_GIB),
                ..Default::default()
            },
        )
        .ok
    );

    // Lock bin/ so removing bin/cesium.exe fails.
    let bin_dir = app.join("bin");
    fs::set_permissions(&bin_dir, fs::Permissions::from_mode(0o555)).unwrap();

    let cleaned_system = AtomicBool::new(false);
    let cb = || {
        cleaned_system.store(true, AtomicOrdering::SeqCst);
        Ok(())
    };
    let failed = uninstall_with_hooks(
        &app,
        &UninstallOptions {
            remove_user_data: false,
        },
        &|_| {},
        &UninstallHooks {
            skip_system_integration: false,
            blockers_override: Some(Vec::new()),
            on_system_cleanup: Some(&cb),
        },
    );
    fs::set_permissions(&bin_dir, fs::Permissions::from_mode(0o755)).unwrap();

    assert!(!failed.ok, "uninstall must fail when file cannot be removed");
    assert!(
        !cleaned_system.load(AtomicOrdering::SeqCst),
        "failed uninstall must NOT remove registry entries or shortcuts"
    );
    assert!(
        app.join(".cesium/install.json").is_file(),
        "failed uninstall must keep install.json so user can retry"
    );

    // Once writable again, retry succeeds and THEN cleans up registry/shortcuts.
    let ok = uninstall_with_hooks(
        &app,
        &UninstallOptions {
            remove_user_data: false,
        },
        &|_| {},
        &UninstallHooks {
            skip_system_integration: false,
            blockers_override: Some(Vec::new()),
            on_system_cleanup: Some(&cb),
        },
    );
    assert!(ok.ok, "retry uninstall failed: {:?}", ok.error);
    assert!(
        cleaned_system.load(AtomicOrdering::SeqCst),
        "successful uninstall must remove registry entries and shortcuts"
    );
}

#[test]
fn defect7_self_delete_cmd_and_unc_prefix_mapping() {
    // Self-delete raw_arg builder: plain double quotes (no \"), retry loop, handles spaces.
    let exe = Path::new(r"C:\Users\Alice Smith\AppData\Local\Temp\cesium-uninstall-42.exe");
    let raw = build_self_delete_raw_args(exe).expect("valid temp exe path must build cmd");
    assert!(raw.starts_with("/c for /l %i in (1,1,30) do ("));
    assert!(
        raw.contains(r#"del /f /q "C:\Users\Alice Smith\AppData\Local\Temp\cesium-uninstall-42.exe""#),
        "unexpected raw args: {raw}"
    );
    assert!(
        raw.contains(r#"if not exist "C:\Users\Alice Smith\AppData\Local\Temp\cesium-uninstall-42.exe" exit"#),
        "unexpected raw args: {raw}"
    );
    assert!(!raw.contains(r#"\""#), "raw args must not contain MSVC-escaped quotes");

    // Strips \\?\ and maps \\?\UNC\ in self-delete paths too.
    let ext_exe = Path::new(r"\\?\C:\Temp\cesium-uninstall-1.exe");
    let ext_raw = build_self_delete_raw_args(ext_exe).unwrap();
    assert!(ext_raw.contains(r#""C:\Temp\cesium-uninstall-1.exe""#));

    // Rejects unsafe characters that could break cmd quoting/expansion.
    assert!(build_self_delete_raw_args(Path::new(r#"C:\Temp\bad"quote.exe"#)).is_none());
    assert!(build_self_delete_raw_args(Path::new("C:\\Temp\\bad\nline.exe")).is_none());
    assert!(build_self_delete_raw_args(Path::new(r"C:\Temp\%TEMP%\bad.exe")).is_none());

    // UNC extended-length prefix mapping (\\?\UNC\server\share -> \\server\share).
    assert_eq!(
        strip_win_extended_prefix(r"\\?\UNC\fileserver\games\Cesium"),
        r"\\fileserver\games\Cesium"
    );
    assert_eq!(
        strip_win_extended_prefix(r"\\?\unc\FileServer\Games"),
        r"\\FileServer\Games"
    );
    assert_eq!(
        strip_win_extended_prefix(r"\\?\C:\Games\Cesium"),
        r"C:\Games\Cesium"
    );
    let prefix = normalize_win_dir_prefix_str(r"\\?\UNC\FileServer\Share\Cesium");
    assert_eq!(prefix, r"\\fileserver\share\cesium\");
    let proc_img = normalize_win_path_for_match(r"\\FileServer\Share\Cesium\bin\cesium.exe");
    assert!(proc_img.starts_with(&prefix));
}

#[test]
fn build_relation_handles_same_minute_hotfix_commits() {
    let mk = |version: &str, commit: &str, built_at: &str| BuildInfo {
        version: version.into(),
        commit: commit.into(),
        branch: "main".into(),
        built_at: built_at.into(),
    };
    let a = mk("2026.12.14.1200", "aaaa111", "2026-12-14T12:00:10Z");
    let a_same = mk("2026.12.14.1200", "aaaa111", "2026-12-14T12:00:10Z");
    let b_newer = mk("2026.12.14.1200", "bbbb222", "2026-12-14T12:00:45Z");
    let c_no_commit = mk("2026.12.14.1200", "", "2026-12-14T12:00:45Z");

    assert_eq!(build_relation(&a_same, &a), Relation::Same);
    assert_eq!(build_relation(&b_newer, &a), Relation::Upgrade);
    assert_eq!(build_relation(&a, &b_newer), Relation::Downgrade);
    assert_eq!(build_relation(&c_no_commit, &a), Relation::Same);
}

#[test]
fn inspect_existing_dir_detects_healthy_damaged_and_interrupted_installs() {
    let tmp = TempDir::new().unwrap();
    let setup = build_packed_setup(
        tmp.path(),
        "inspect",
        b"MZ-STUB-V1",
        "2026.12.14.1000",
        &[("bin/cesium.exe", b"engine-v1")],
    );
    let payload = Payload::open(&setup).unwrap().unwrap();
    let app = tmp.path().join("inspect-app");
    assert!(
        install_with_hooks(
            &payload,
            &InstallOptions {
                dir: app.display().to_string(),
                desktop_shortcut: false,
                start_menu_shortcut: false,
            },
            &|_| {},
            &InstallHooks {
                skip_system_integration: true,
                free_space_override: Some(50 * ONE_GIB),
                ..Default::default()
            },
        )
        .ok
    );

    // 1. Healthy install.
    let healthy = inspect_existing_dir(&app, None, true, true).expect("must detect healthy");
    assert!(!healthy.damaged);
    assert!(!healthy.interrupted);
    assert!(healthy.has_desktop_shortcut);
    assert_eq!(healthy.build.version, "2026.12.14.1000");

    // 2. Missing core binary -> damaged.
    fs::remove_file(app.join("Cesium.exe")).unwrap();
    let missing_exe = inspect_existing_dir(&app, None, false, true).expect("must detect damaged");
    assert!(missing_exe.damaged);
    assert!(!missing_exe.interrupted);
    write_bytes(&app.join("Cesium.exe"), b"MZ-STUB-V1");

    // 3. Crashed mid-swap where install.json was moved to backup/slot_000000.
    let meta = app.join(".cesium");
    let backup = meta.join("backup");
    fs::create_dir_all(&backup).unwrap();
    fs::rename(meta.join("install.json"), backup.join("slot_000000")).unwrap();
    let journal = SwapJournal {
        state: "swapping".into(),
        ops: vec![JournalOp::MovedToBackup {
            target: ".cesium/install.json".into(),
            backup: "slot_000000".into(),
        }],
    };
    write_bytes(
        &meta.join("journal.json"),
        &serde_json::to_vec_pretty(&journal).unwrap(),
    );
    let interrupted =
        inspect_existing_dir(&app, Some("0.0.0"), false, false).expect("must detect interrupted");
    assert!(interrupted.damaged);
    assert!(interrupted.interrupted);
    assert_eq!(
        interrupted.build.version, "2026.12.14.1000",
        "must recover build version from backed-up install.json"
    );

    // 4. Corrupt install.json without journal -> damaged, uses registry fallback version.
    fs::remove_file(meta.join("journal.json")).unwrap();
    write_bytes(&meta.join("install.json"), b"{corrupt json");
    let corrupt =
        inspect_existing_dir(&app, Some("2026.12.14.1000"), false, false).expect("must detect");
    assert!(corrupt.damaged);
    assert!(!corrupt.interrupted);
    assert_eq!(corrupt.build.version, "2026.12.14.1000");
}

#[test]
fn folder_lock_prevents_concurrent_install_and_uninstall_races() {
    let tmp = TempDir::new().unwrap();
    let setup = build_packed_setup(
        tmp.path(),
        "lock",
        b"MZ-STUB",
        "1.0.0",
        &[("bin/cesium.exe", b"v1")],
    );
    let payload = Payload::open(&setup).unwrap().unwrap();
    let app = tmp.path().join("lock-app");
    let hooks = InstallHooks {
        skip_system_integration: true,
        free_space_override: Some(50 * ONE_GIB),
        ..Default::default()
    };
    assert!(
        install_with_hooks(
            &payload,
            &InstallOptions {
                dir: app.display().to_string(),
                desktop_shortcut: false,
                start_menu_shortcut: false,
            },
            &|_| {},
            &hooks,
        )
        .ok
    );

    let lock = FolderLock::acquire(&app).expect("initial lock must succeed");
    let busy_install = install_with_hooks(
        &payload,
        &InstallOptions {
            dir: app.display().to_string(),
            desktop_shortcut: false,
            start_menu_shortcut: false,
        },
        &|_| {},
        &hooks,
    );
    assert!(!busy_install.ok);
    assert_eq!(
        busy_install.error.as_ref().map(|e| e.code.as_str()),
        Some("setup_busy")
    );

    let busy_uninstall = uninstall_with_hooks(
        &app,
        &UninstallOptions {
            remove_user_data: false,
        },
        &|_| {},
        &UninstallHooks {
            skip_system_integration: true,
            blockers_override: Some(Vec::new()),
            ..Default::default()
        },
    );
    assert!(!busy_uninstall.ok);
    assert_eq!(
        busy_uninstall.error.as_ref().map(|e| e.code.as_str()),
        Some("setup_busy")
    );

    lock.release();
    assert!(
        install_with_hooks(
            &payload,
            &InstallOptions {
                dir: app.display().to_string(),
                desktop_shortcut: false,
                start_menu_shortcut: false,
            },
            &|_| {},
            &hooks,
        )
        .ok
    );
}

#[test]
fn update_handles_readonly_files_file_to_dir_transitions_and_cleanup() {
    let tmp = TempDir::new().unwrap();
    let v1 = build_packed_setup(
        tmp.path(),
        "edge-v1",
        b"MZ-STUB-V1",
        "1.0.0",
        &[
            ("bin/cesium.exe", b"engine-v1"),
            ("bin/component", b"old-file-not-dir"),
            ("bin/obsolete/old.dll", b"retired-dll"),
        ],
    );
    let v2 = build_packed_setup(
        tmp.path(),
        "edge-v2",
        b"MZ-STUB-V2",
        "2.0.0",
        &[
            ("bin/cesium.exe", b"engine-v2"),
            ("bin/component/plugin.dll", b"new-nested-dll"),
        ],
    );

    let p1 = Payload::open(&v1).unwrap().unwrap();
    let p2 = Payload::open(&v2).unwrap().unwrap();
    let app = tmp.path().join("edge-app");
    let opts = InstallOptions {
        dir: app.display().to_string(),
        desktop_shortcut: false,
        start_menu_shortcut: false,
    };
    let ok_hooks = InstallHooks {
        skip_system_integration: true,
        free_space_override: Some(50 * ONE_GIB),
        ..Default::default()
    };

    assert!(install_with_hooks(&p1, &opts, &|_| {}, &ok_hooks).ok);

    // Mark v1 shipped files read-only and plant a stale atomic temp file in .cesium.
    for rel in ["bin/cesium.exe", "bin/component", "bin/obsolete/old.dll"] {
        let p = app.join(rel);
        let mut perms = fs::metadata(&p).unwrap().permissions();
        perms.set_readonly(true);
        fs::set_permissions(&p, perms).unwrap();
    }
    write_bytes(&app.join(".cesium/install.tmp.99999"), b"stale-temp");

    let before_fail = snapshot_tree(&app);

    // Inject failure right after bin/component transitions from file -> dir,
    // verifying rollback cleanly restores the original regular file!
    let fail_hooks = InstallHooks {
        skip_system_integration: true,
        free_space_override: Some(50 * ONE_GIB),
        fail_on_swap_target: Some("Cesium.exe"),
        ..Default::default()
    };
    let failed = install_with_hooks(&p2, &opts, &|_| {}, &fail_hooks);
    assert!(!failed.ok);
    assert!(failed.rolled_back);
    assert_eq!(
        snapshot_tree(&app),
        before_fail,
        "rollback after file->dir transition must restore exact pre-update tree"
    );

    // Clean update succeeds, handles read-only files, transitions file->dir,
    // removes retired files + empty parent dir, and cleans stale .tmp.* files.
    let updated = install_with_hooks(&p2, &opts, &|_| {}, &ok_hooks);
    assert!(updated.ok, "update failed: {:?}", updated.error);
    assert_eq!(fs::read(app.join("bin/cesium.exe")).unwrap(), b"engine-v2");
    assert_eq!(
        fs::read(app.join("bin/component/plugin.dll")).unwrap(),
        b"new-nested-dll"
    );
    assert!(!app.join("bin/obsolete/old.dll").exists());
    assert!(
        !app.join("bin/obsolete").exists(),
        "empty retired parent directory must be pruned"
    );
    assert!(
        !app.join(".cesium/install.tmp.99999").exists(),
        "stale .cesium temp files must be cleaned up"
    );
}

#[test]
fn setup_mode_uninstall_validation_and_interrupted_uninstall_recovery() {
    let tmp = TempDir::new().unwrap();
    let v1 = build_packed_setup(
        tmp.path(),
        "su-v1",
        b"MZ-STUB-V1",
        "1.0.0",
        &[("bin/cesium.exe", b"engine-v1")],
    );
    let v2 = build_packed_setup(
        tmp.path(),
        "su-v2",
        b"MZ-STUB-V2",
        "2.0.0",
        &[("bin/cesium.exe", b"engine-v2")],
    );
    let p1 = Payload::open(&v1).unwrap().unwrap();
    let p2 = Payload::open(&v2).unwrap().unwrap();
    let app = tmp.path().join("setup-uninst");
    let opts = InstallOptions {
        dir: app.display().to_string(),
        desktop_shortcut: false,
        start_menu_shortcut: false,
    };

    // Non-Cesium dir and system dirs are refused by setup-mode uninstall validation.
    let random = tmp.path().join("random-dir");
    fs::create_dir_all(&random).unwrap();
    assert!(validate_setup_uninstall_dir(&random.display().to_string()).is_none());
    assert!(validate_setup_uninstall_dir(r"C:\Windows").is_none());
    assert!(validate_setup_uninstall_dir("relative/path").is_none());

    assert!(
        install_with_hooks(
            &p1,
            &opts,
            &|_| {},
            &InstallHooks {
                skip_system_integration: true,
                free_space_override: Some(50 * ONE_GIB),
                ..Default::default()
            },
        )
        .ok
    );
    assert_eq!(
        validate_setup_uninstall_dir(&app.display().to_string()),
        Some(app.clone())
    );

    // Simulate a crash mid-update before uninstalling from Setup.
    let crashed = install_with_hooks(
        &p2,
        &opts,
        &|_| {},
        &InstallHooks {
            skip_system_integration: true,
            free_space_override: Some(50 * ONE_GIB),
            fail_before_commit: true,
            simulate_crash_on_swap_error: true,
            ..Default::default()
        },
    );
    assert!(!crashed.ok);
    assert!(validate_setup_uninstall_dir(&app.display().to_string()).is_some());

    // Uninstalling recovers the interrupted journal first and removes everything cleanly.
    let removed = uninstall_with_hooks(
        &app,
        &UninstallOptions {
            remove_user_data: true,
        },
        &|_| {},
        &UninstallHooks {
            skip_system_integration: true,
            blockers_override: Some(Vec::new()),
            ..Default::default()
        },
    );
    assert!(removed.ok, "uninstall failed: {:?}", removed.error);
    assert!(!app.exists());

    // UninstallString parser handles quoted paths with spaces and unquoted paths.
    assert_eq!(
        parse_install_dir_from_uninstall_string(
            r#""C:\Users\Alice Smith\AppData\Local\Programs\Cesium\Cesium.exe" --uninstall"#
        ),
        Some(PathBuf::from(
            r"C:\Users\Alice Smith\AppData\Local\Programs\Cesium"
        ))
    );
    assert_eq!(
        parse_install_dir_from_uninstall_string(r"D:\Cesium\Cesium.exe --uninstall"),
        Some(PathBuf::from(r"D:\Cesium"))
    );
    assert_eq!(parse_install_dir_from_uninstall_string("   "), None);
}

#[test]
fn update_preserves_optional_dlss_dlls_when_new_payload_omits_them() {
    let tmp = TempDir::new().unwrap();
    let v1 = build_packed_setup(
        tmp.path(),
        "dlss-v1",
        b"STUB-V1",
        "1.0.0",
        &[
            ("bin/cesium.exe", b"v1"),
            ("bin/dlss/nvngx_dlss.dll", b"existing-dlss"),
            ("bin/dlss/nvngx_dlssg.dll", b"existing-dlssg"),
        ],
    );
    let v2 = build_packed_setup(
        tmp.path(),
        "dlss-v2",
        b"STUB-V2",
        "2.0.0",
        &[("bin/cesium.exe", b"v2")],
    );
    let app = tmp.path().join("cesium-dlss-keep");
    let hooks = InstallHooks {
        skip_system_integration: true,
        free_space_override: Some(50 * ONE_GIB),
        ..Default::default()
    };
    let p1 = Payload::open(&v1).unwrap().unwrap();
    let p2 = Payload::open(&v2).unwrap().unwrap();
    let opts = InstallOptions {
        dir: app.display().to_string(),
        desktop_shortcut: false,
        start_menu_shortcut: false,
    };
    assert!(install_with_hooks(&p1, &opts, &|_| {}, &hooks).ok);
    assert!(app.join("bin/dlss/nvngx_dlss.dll").is_file());
    assert!(app.join("bin/dlss/nvngx_dlssg.dll").is_file());

    assert!(install_with_hooks(&p2, &opts, &|_| {}, &hooks).ok);
    assert_eq!(fs::read(app.join("bin/cesium.exe")).unwrap(), b"v2");
    assert_eq!(
        fs::read(app.join("bin/dlss/nvngx_dlss.dll")).unwrap(),
        b"existing-dlss"
    );
    assert_eq!(
        fs::read(app.join("bin/dlss/nvngx_dlssg.dll")).unwrap(),
        b"existing-dlssg"
    );
}


