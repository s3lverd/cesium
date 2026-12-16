#![cfg(windows)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

struct Package(PathBuf);

impl Drop for Package {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn packaged_executable_runs_without_shader_replace_folder() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!("cesium-package-{}-{nonce}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let package = Package(root);
    let bin = package.0.join("bin");
    fs::create_dir_all(&bin).unwrap();
    let exe = bin.join("cesium.exe");
    fs::copy(env!("CARGO_BIN_EXE_cesium"), &exe).unwrap();
    let input = package.0.join("input");
    fs::create_dir(&input).unwrap();

    // No `bin/shader-replace/` directory exists at all: Cesium must succeed cleanly.
    let output = Command::new(&exe)
        .current_dir(&package.0)
        .env_remove("CESIUM_SHADER_REPLACE")
        .env("CESIUM_LOG", "warn")
        .env("NO_COLOR", "1")
        .arg("translate")
        .arg(&input)
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(output.status.success(), "{log}");
    assert!(
        !log.contains("no replacement shaders"),
        "runtime lifting should not require shader-replace folder: {log}"
    );
}
