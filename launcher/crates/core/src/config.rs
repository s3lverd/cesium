//! Persistent launcher configuration (`launcher.json`) with atomic writes
//! and automatic recovery from corrupt files.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use cesium_launcher_api::ExitInfo;
use serde::{Deserialize, Serialize};

use crate::ini::write_atomic;

const CONFIG_FILE: &str = "launcher.json";
const BAD_CONFIG_FILE: &str = "launcher.json.bad";

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LauncherConfig {
    /// True once `complete_first_run` has been called.
    pub first_run_done: bool,
    /// Saved game folder path (also mirrored to `game-dir.txt`).
    pub game_dir: Option<String>,
    /// User setting overrides (`id -> value`). Absent or `"auto"` means Auto.
    pub settings: BTreeMap<String, String>,
    /// File value the launcher last wrote per setting id, used to detect in-game
    /// F10 edits.
    pub last_written: BTreeMap<String, String>,
    /// Exit information from the most recent game session.
    pub last_exit: Option<ExitInfo>,
    /// Whether the launcher added the Windows Security exclusion for `cache\pipelines`.
    pub defender_excluded: bool,
    /// Master switch for loading `.dll` / `.asi` mods (when false, sets `CESIUM_NO_MODS=1`).
    #[serde(default = "default_true")]
    pub mods_enabled: bool,
    /// Optional `CESIUM_HOST_NAME` compatibility process alias while mods load.
    #[serde(default)]
    pub mod_host_name: String,
    /// Optional comma-separated `CESIUM_ASI_HOSTS` plugin host DLL names.
    #[serde(default)]
    pub mod_asi_hosts: String,
}

impl Default for LauncherConfig {
    fn default() -> Self {
        Self {
            first_run_done: false,
            game_dir: None,
            settings: BTreeMap::new(),
            last_written: BTreeMap::new(),
            last_exit: None,
            defender_excluded: false,
            mods_enabled: true,
            mod_host_name: String::new(),
            mod_asi_hosts: String::new(),
        }
    }
}

impl LauncherConfig {
    pub fn path(install_dir: &Path) -> PathBuf {
        install_dir.join(CONFIG_FILE)
    }

    /// Loads `launcher.json`. Returns `(config, existed)`.
    /// If the file is corrupt, renames it to `launcher.json.bad` and returns a
    /// fresh config with `existed = false`.
    pub fn load(install_dir: &Path) -> (Self, bool) {
        let path = Self::path(install_dir);
        let Ok(bytes) = fs::read(&path) else {
            return (Self::default(), false);
        };
        match serde_json::from_slice::<Self>(&bytes) {
            Ok(cfg) => (cfg, true),
            Err(_) => {
                let bad = install_dir.join(BAD_CONFIG_FILE);
                let _ = fs::rename(&path, &bad);
                (Self::default(), false)
            }
        }
    }

    /// Writes `launcher.json` atomically via temp file + rename.
    pub fn save(&self, install_dir: &Path) -> anyhow::Result<()> {
        let path = Self::path(install_dir);
        let mut json = serde_json::to_vec_pretty(self)?;
        json.push(b'\n');
        write_atomic(&path, &json)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corrupt_config_is_renamed_and_reset() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join(CONFIG_FILE), b"{not valid json").unwrap();

        let (cfg, existed) = LauncherConfig::load(dir.path());
        assert!(!existed);
        assert!(!cfg.first_run_done);
        assert!(!dir.path().join(CONFIG_FILE).exists());
        assert!(dir.path().join(BAD_CONFIG_FILE).exists());
    }

    #[test]
    fn atomic_save_and_reload() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = LauncherConfig {
            first_run_done: true,
            game_dir: Some("C:\\Games\\Title".into()),
            defender_excluded: true,
            ..Default::default()
        };
        cfg.settings.insert("resolution".into(), "2560x1440".into());
        cfg.last_written.insert("resolution".into(), "2560x1440".into());
        cfg.save(dir.path()).unwrap();

        let (loaded, existed) = LauncherConfig::load(dir.path());
        assert!(existed);
        assert!(loaded.first_run_done);
        assert_eq!(loaded.game_dir.as_deref(), Some("C:\\Games\\Title"));
        assert_eq!(loaded.settings.get("resolution").map(String::as_str), Some("2560x1440"));
        assert!(loaded.defender_excluded);
    }
}
