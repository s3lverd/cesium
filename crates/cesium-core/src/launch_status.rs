//! Live startup and pipeline-preparation telemetry between `cesium.exe` and
//! the Cesium desktop launcher, plus managed-session state (`--managed`).
//!
//! When `cesium run` is launched directly by Cesium (`--managed --status-file`),
//! it writes compact JSON snapshots atomically so the launcher can show live
//! startup/pipeline progress, stay in front until the game is ready to present,
//! and hand focus over cleanly without relying on fragile stdout pipes (which
//! would break if the launcher closes after launch).

use std::fs;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

static MANAGED: AtomicBool = AtomicBool::new(false);
static READY_REPORTED: AtomicBool = AtomicBool::new(false);
static STATUS_FILE: OnceLock<PathBuf> = OnceLock::new();
static STARTED: OnceLock<Instant> = OnceLock::new();

/// Snapshot of runtime startup/pipeline warmup progress written for the launcher.
#[derive(Debug, Clone, Copy)]
pub struct LaunchSnapshot<'a> {
    pub phase: &'a str,
    pub done: u64,
    pub total: u64,
    pub loaded: u64,
    pub skipped: u64,
    pub new: u64,
    pub shader_hits: u64,
    pub shader_misses: u64,
    pub detail: &'a str,
}

/// Configures managed-launch mode and an optional atomic JSON status file.
pub fn configure(status_file: Option<PathBuf>, managed: bool) {
    MANAGED.store(managed, Ordering::Release);
    let _ = STARTED.set(Instant::now());
    if let Some(path) = status_file {
        let _ = STATUS_FILE.set(path);
    }
}

/// Returns true when this `cesium.exe` process was launched directly by the
/// Cesium desktop app (`--managed`).
pub fn is_managed() -> bool {
    MANAGED.load(Ordering::Acquire)
}

/// Returns true once `"ready"` has been reported at least once in this process.
pub fn is_ready_reported() -> bool {
    READY_REPORTED.load(Ordering::Acquire)
}

/// Reports a simple phase transition without pipeline counters.
pub fn report_phase(phase: &str, detail: &str) {
    report(LaunchSnapshot {
        phase,
        done: 0,
        total: 0,
        loaded: 0,
        skipped: 0,
        new: 0,
        shader_hits: 0,
        shader_misses: 0,
        detail,
    });
}

/// Reports `"ready"` at most once (idempotent for first-present vs hold-end hooks).
pub fn report_ready_once(
    done: u64,
    total: u64,
    loaded: u64,
    skipped: u64,
    new: u64,
    shader_hits: u64,
    shader_misses: u64,
    detail: &str,
) {
    if !READY_REPORTED.swap(true, Ordering::AcqRel) {
        report(LaunchSnapshot {
            phase: "ready",
            done,
            total,
            loaded,
            skipped,
            new,
            shader_hits,
            shader_misses,
            detail,
        });
    }
}

/// Writes `snap` atomically to the configured `--status-file`, if any.
/// Never panics or blocks gameplay on I/O errors.
pub fn report(snap: LaunchSnapshot<'_>) {
    if snap.phase == "ready" {
        READY_REPORTED.store(true, Ordering::Release);
    }
    let Some(path) = STATUS_FILE.get() else {
        return;
    };
    let elapsed_ms = STARTED
        .get()
        .map_or(0, |t| t.elapsed().as_millis() as u64);
    let json = encode_snapshot(std::process::id(), elapsed_ms, snap);
    write_atomic_best_effort(path, json.as_bytes());
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {}
            c => out.push(c),
        }
    }
    out
}

pub fn encode_snapshot(pid: u32, elapsed_ms: u64, snap: LaunchSnapshot<'_>) -> String {
    format!(
        "{{\"pid\":{pid},\"phase\":\"{}\",\"done\":{},\"total\":{},\"loaded\":{},\"skipped\":{},\"new\":{},\"shaderHits\":{},\"shaderMisses\":{},\"elapsedMs\":{},\"detail\":\"{}\"}}\n",
        escape_json(snap.phase),
        snap.done,
        snap.total,
        snap.loaded,
        snap.skipped,
        snap.new,
        snap.shader_hits,
        snap.shader_misses,
        elapsed_ms,
        escape_json(snap.detail),
    )
}

fn write_atomic_best_effort(path: &PathBuf, bytes: &[u8]) {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
    if fs::write(&tmp, bytes).is_ok() {
        if fs::rename(&tmp, path).is_ok() {
            return;
        }
        // On Windows, a concurrent reader in the launcher can briefly hold a
        // sharing lock that causes rename to fail; fall back to direct write
        // and clean up the temporary file.
        let _ = fs::write(path, bytes);
        let _ = fs::remove_file(&tmp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_snapshot_with_escaped_fields() {
        let json = encode_snapshot(
            42,
            1250,
            LaunchSnapshot {
                phase: "pipelines",
                done: 120,
                total: 500,
                loaded: 100,
                skipped: 10,
                new: 10,
                shader_hits: 95,
                shader_misses: 5,
                detail: "Preparing \"stage\" \\ ok\n",
            },
        );
        assert!(json.contains("\"pid\":42"));
        assert!(json.contains("\"phase\":\"pipelines\""));
        assert!(json.contains("\"done\":120"));
        assert!(json.contains("\"total\":500"));
        assert!(json.contains("\"loaded\":100"));
        assert!(json.contains("\"skipped\":10"));
        assert!(json.contains("\"new\":10"));
        assert!(json.contains("\"shaderHits\":95"));
        assert!(json.contains("\"shaderMisses\":5"));
        assert!(json.contains("\"elapsedMs\":1250"));
        assert!(json.contains(r#""detail":"Preparing \"stage\" \\ ok\n""#));
    }

    #[test]
    fn write_atomic_best_effort_persists_latest_snapshot() {
        let dir = std::env::temp_dir().join(format!("cesium-launch-status-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let target = dir.join("launch-status.json");
        write_atomic_best_effort(&target, b"{\"phase\":\"starting\"}\n");
        assert_eq!(fs::read_to_string(&target).unwrap(), "{\"phase\":\"starting\"}\n");
        write_atomic_best_effort(&target, b"{\"phase\":\"ready\"}\n");
        assert_eq!(fs::read_to_string(&target).unwrap(), "{\"phase\":\"ready\"}\n");
        let _ = fs::remove_dir_all(&dir);
    }
}
