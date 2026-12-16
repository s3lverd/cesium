//! The launcher backend: hardware detection, auto settings, game folder
//! validation, launching, crash reporting, and tools.
//! Public signatures here are the contract with `src/main.rs`.

mod config;
mod dlss;
mod game;
mod hardware;
mod ini;
mod mods;
mod runner;
mod settings;
mod shaders;
mod tools;

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use anyhow::bail;
use cesium_launcher_api::{
    BuildInfo, DlssDownloadFinished, DlssDownloadProgress, ExitInfo, Hardware, LaunchStatus,
    LauncherState, ModsState, PlayOptions, RunInfo, ShaderPrepareFinished, ShaderPrepareProgress,
    StorageKind, ToolDef, ToolResult,
};

use crate::config::LauncherConfig;
use crate::dlss::DownloadControl;
use crate::shaders::PrepareControl;
use crate::tools::NvHeapStatus;

pub use crate::runner::find_repo_root;

/// What the launcher window does once the game has started.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AfterLaunch {
    Minimize,
    Close,
    Stay,
}

struct Inner {
    cfg: LauncherConfig,
    config_existed: bool,
    hardware: Hardware,
    nv_heap: NvHeapStatus,
    running: Option<RunInfo>,
    running_owned: bool,
}

/// Shared across Tauri commands; `Send + Sync`.
pub struct Launcher {
    install_dir: PathBuf,
    build: BuildInfo,
    inner: Arc<Mutex<Inner>>,
    prepare_control: Arc<PrepareControl>,
    dlss_control: Arc<DownloadControl>,
}

impl Launcher {
    pub fn new(install_dir: PathBuf, build: BuildInfo) -> Self {
        let (cfg, config_existed) = LauncherConfig::load(&install_dir);
        let mut hardware = hardware::detect();
        hardware.cache_storage = hardware::detect_storage_kind(&install_dir);
        let resolved_game = cfg
            .game_dir
            .clone()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| game::read_game_dir_txt(&install_dir));
        if let Some(g) = resolved_game.as_deref()
            && Path::new(g).is_dir()
        {
            hardware.game_storage = hardware::detect_storage_kind(Path::new(g));
        }
        hardware.readiness = hardware::compute_readiness(&hardware);
        let nv_heap = tools::query_nv_heap(&install_dir, &hardware);
        Self {
            install_dir,
            build,
            inner: Arc::new(Mutex::new(Inner {
                cfg,
                config_existed,
                hardware,
                nv_heap,
                running: None,
                running_owned: false,
            })),
            prepare_control: Arc::new(PrepareControl::default()),
            dlss_control: Arc::new(DownloadControl::default()),
        }
    }

    pub fn state(&self, refresh_hardware: bool) -> LauncherState {
        let mut inner = self.inner.lock().unwrap();
        let gdir = self.resolved_game_dir(&inner.cfg);
        if refresh_hardware {
            inner.hardware = hardware::detect();
            inner.hardware.cache_storage = hardware::detect_storage_kind(&self.install_dir);
            inner.hardware.game_storage = gdir
                .as_deref()
                .filter(|g| Path::new(g).is_dir())
                .map_or(StorageKind::Unknown, |g| hardware::detect_storage_kind(Path::new(g)));
            inner.hardware.readiness = hardware::compute_readiness(&inner.hardware);
            inner.nv_heap = tools::query_nv_heap(&self.install_dir, &inner.hardware);
        } else {
            inner.hardware.controllers = hardware::detect_controllers();
        }
        self.refresh_running_locked(&mut inner);
        let tid = game::title_id(gdir.as_deref());
        let hw_snapshot = inner.hardware.clone();
        if settings::adopt_in_game_edits(&self.install_dir, &tid, &hw_snapshot, &mut inner.cfg)
            && inner.config_existed
        {
            let _ = inner.cfg.save(&self.install_dir);
        }
        self.build_state_locked(&inner, gdir.as_deref())
    }

    pub fn set_setting(&self, id: &str, value: &str) -> anyhow::Result<LauncherState> {
        let mut inner = self.inner.lock().unwrap();
        inner.hardware.controllers = hardware::detect_controllers();
        self.refresh_running_locked(&mut inner);

        let gdir = self.resolved_game_dir(&inner.cfg);
        let tid = game::title_id(gdir.as_deref());
        let hw_snapshot = inner.hardware.clone();
        let _ = settings::adopt_in_game_edits(&self.install_dir, &tid, &hw_snapshot, &mut inner.cfg);

        let defs = settings::build_settings(&inner.hardware, &inner.cfg);
        settings::validate_setting_value(&inner.hardware, &defs, id, value)?;

        if value == "auto" {
            inner.cfg.settings.remove(id);
        } else {
            inner.cfg.settings.insert(id.to_owned(), value.to_owned());
        }

        settings::sync_to_files(&self.install_dir, &tid, &hw_snapshot, &mut inner.cfg)?;
        inner.cfg.save(&self.install_dir)?;
        inner.config_existed = true;

        let state = self.build_state_locked(&inner, gdir.as_deref());
        let running_pid = inner.running.as_ref().map(|r| r.pid);
        let live_cpu_update = if id == "shader_cpu_limit"
            && (self.prepare_control.is_active() || running_pid.is_some())
        {
            let eff = state
                .settings
                .iter()
                .find(|d| d.id == "shader_cpu_limit")
                .map(|d| d.effective.clone())
                .unwrap_or_else(|| "full".into());
            Some((eff, inner.hardware.cpu.threads))
        } else {
            None
        };
        drop(inner);

        if let Some((mode, threads)) = live_cpu_update {
            if self.prepare_control.is_active() {
                self.prepare_control.set_cpu_limit(&mode, threads);
            }
            if let Some(pid) = running_pid {
                shaders::apply_process_priority(pid, &mode);
            }
        }

        Ok(state)
    }

    pub fn reset_settings(&self) -> anyhow::Result<LauncherState> {
        let mut inner = self.inner.lock().unwrap();
        inner.hardware.controllers = hardware::detect_controllers();
        self.refresh_running_locked(&mut inner);

        let gdir = self.resolved_game_dir(&inner.cfg);
        let tid = game::title_id(gdir.as_deref());
        let hw_snapshot = inner.hardware.clone();

        inner.cfg.settings.clear();
        settings::sync_to_files(&self.install_dir, &tid, &hw_snapshot, &mut inner.cfg)?;
        inner.cfg.save(&self.install_dir)?;
        inner.config_existed = true;

        let state = self.build_state_locked(&inner, gdir.as_deref());
        let threads = inner.hardware.cpu.threads;
        drop(inner);
        if self.prepare_control.is_active() {
            self.prepare_control.set_cpu_limit("full", threads);
        }

        Ok(state)
    }

    pub fn complete_first_run(&self) -> anyhow::Result<LauncherState> {
        let mut inner = self.inner.lock().unwrap();
        inner.hardware.controllers = hardware::detect_controllers();
        self.refresh_running_locked(&mut inner);

        let gdir = self.resolved_game_dir(&inner.cfg);
        let tid = game::title_id(gdir.as_deref());
        let hw_snapshot = inner.hardware.clone();

        inner.cfg.first_run_done = true;
        settings::sync_to_files(&self.install_dir, &tid, &hw_snapshot, &mut inner.cfg)?;
        inner.cfg.save(&self.install_dir)?;
        inner.config_existed = true;

        Ok(self.build_state_locked(&inner, gdir.as_deref()))
    }

    pub fn scan_game_dirs(&self) -> Vec<String> {
        game::scan_game_dirs()
    }

    pub fn set_game_dir(&self, dir: &str) -> anyhow::Result<LauncherState> {
        let normalized = game::normalize_game_dir(dir);
        if normalized.is_empty() {
            bail!("Pick the folder that contains MicrosoftGame.config.");
        }
        let status = game::validate_game_dir(Some(&normalized));

        let mut inner = self.inner.lock().unwrap();
        inner.hardware.controllers = hardware::detect_controllers();
        self.refresh_running_locked(&mut inner);

        inner.cfg.game_dir = Some(normalized.clone());
        if status.ok {
            let _ = game::write_game_dir_txt(&self.install_dir, &normalized);
            inner.hardware.game_storage = hardware::detect_storage_kind(Path::new(&normalized));
            inner.hardware.readiness = hardware::compute_readiness(&inner.hardware);
        }
        inner.cfg.save(&self.install_dir)?;
        inner.config_existed = true;

        Ok(self.build_state_locked(&inner, Some(&normalized)))
    }

    // --------------------------------------------------------------- mods ---

    pub fn mods_state(&self) -> ModsState {
        let inner = self.inner.lock().unwrap();
        mods::scan_mods(&self.install_dir, &inner.cfg)
    }

    pub fn set_mods_enabled(&self, enabled: bool) -> anyhow::Result<ModsState> {
        let mut inner = self.inner.lock().unwrap();
        inner.cfg.mods_enabled = enabled;
        inner.cfg.save(&self.install_dir)?;
        inner.config_existed = true;
        Ok(mods::scan_mods(&self.install_dir, &inner.cfg))
    }

    pub fn toggle_mod(&self, id: &str, enabled: bool) -> anyhow::Result<ModsState> {
        let mut inner = self.inner.lock().unwrap();
        self.refresh_running_locked(&mut inner);
        if inner.running.is_some() {
            bail!("Close the game before turning individual mods on or off.");
        }
        mods::toggle_mod(&self.install_dir, &inner.cfg, id, enabled)
    }

    pub fn add_mod_files(&self, paths: &[String]) -> anyhow::Result<(ModsState, usize)> {
        let mut inner = self.inner.lock().unwrap();
        self.refresh_running_locked(&mut inner);
        if inner.running.is_some() {
            bail!("Close the game before adding mod files.");
        }
        mods::add_mod_files(&self.install_dir, &inner.cfg, paths)
    }

    pub fn remove_mod(&self, id: &str) -> anyhow::Result<ModsState> {
        let mut inner = self.inner.lock().unwrap();
        self.refresh_running_locked(&mut inner);
        if inner.running.is_some() {
            bail!("Close the game before removing mods.");
        }
        mods::remove_mod(&self.install_dir, &inner.cfg, id)
    }

    pub fn set_mod_advanced(&self, host_name: &str, asi_hosts: &str) -> anyhow::Result<ModsState> {
        let clean_host = mods::validate_host_name(host_name)?;
        let clean_asi = mods::validate_asi_hosts(asi_hosts)?;
        let mut inner = self.inner.lock().unwrap();
        inner.cfg.mod_host_name = clean_host;
        inner.cfg.mod_asi_hosts = clean_asi;
        inner.cfg.save(&self.install_dir)?;
        inner.config_existed = true;
        Ok(mods::scan_mods(&self.install_dir, &inner.cfg))
    }

    pub fn is_preparing(&self) -> bool {
        self.prepare_control.is_active()
    }

    pub fn cancel_prepare(&self) -> bool {
        self.prepare_control.request_cancel()
    }

    pub fn prepare_shaders(
        &self,
        repair: bool,
        on_progress: Box<dyn Fn(ShaderPrepareProgress) + Send + Sync>,
        on_finished: Box<dyn FnOnce(ShaderPrepareFinished) + Send>,
    ) -> anyhow::Result<()> {
        let (game_dir_str, hw_snapshot, cpu_limit) = {
            let mut inner = self.inner.lock().unwrap();
            self.refresh_running_locked(&mut inner);
            if inner.running.is_some() {
                bail!("Close the game before preparing shaders.");
            }
            let gdir = self.resolved_game_dir(&inner.cfg);
            let game = game::validate_game_dir(gdir.as_deref());
            if !game.ok {
                let msg = game
                    .problem
                    .map(|p| p.message)
                    .unwrap_or_else(|| "Select a valid game folder before preparing shaders.".into());
                bail!("{msg}");
            }
            let cache_state = shaders::inspect_shader_cache(
                &self.install_dir,
                &game,
                &inner.hardware,
                self.prepare_control.is_active(),
            );
            if matches!(cache_state.status, cesium_launcher_api::ShaderCacheStatusKind::Error) {
                let msg = cache_state
                    .reason
                    .unwrap_or_else(|| "Shader preparation cannot run on this setup.".into());
                bail!("{msg}");
            }
            let defs = settings::build_settings(&inner.hardware, &inner.cfg);
            let cpu_limit = defs
                .iter()
                .find(|d| d.id == "shader_cpu_limit")
                .map(|d| d.effective.clone())
                .unwrap_or_else(|| "full".into());
            (
                gdir.expect("validated above"),
                inner.hardware.clone(),
                cpu_limit,
            )
        };

        if self
            .prepare_control
            .active
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            bail!("Shader preparation is already running.");
        }
        self.prepare_control.cancelled.store(false, Ordering::SeqCst);

        let install_dir = self.install_dir.clone();
        let game_dir = PathBuf::from(game_dir_str);
        let control = Arc::clone(&self.prepare_control);

        std::thread::spawn(move || {
            let finished = shaders::run_prepare_blocking(
                &install_dir,
                &game_dir,
                &hw_snapshot,
                repair,
                &cpu_limit,
                &control,
                &|p| on_progress(p),
            );
            control.active.store(false, Ordering::SeqCst);
            control.cancelled.store(false, Ordering::SeqCst);
            on_finished(finished);
        });

        Ok(())
    }

    pub fn stop_game(&self) -> bool {
        let pid = {
            let mut inner = self.inner.lock().unwrap();
            self.refresh_running_locked(&mut inner);
            inner.running.as_ref().map(|r| r.pid)
        };
        let stopped = pid.is_some_and(runner::terminate_game);
        if stopped {
            // A stop the user asked for is not a crash: keep the next start
            // out of Safe Mode and its separate, cold pipeline cache.
            runner::clear_crash_marker(&self.install_dir);
        }
        stopped
    }

    pub fn focus_game(&self) {
        let pid = {
            let mut inner = self.inner.lock().unwrap();
            self.refresh_running_locked(&mut inner);
            inner.running.as_ref().map(|r| r.pid)
        };
        if let Some(pid) = pid {
            runner::focus_game_window(pid);
        }
    }

    pub fn play(
        &self,
        opts: PlayOptions,
        on_status: Box<dyn Fn(LaunchStatus) + Send + Sync>,
        on_exit: Box<dyn FnOnce(ExitInfo) + Send>,
    ) -> anyhow::Result<RunInfo> {
        if self.prepare_control.is_active() {
            bail!("Shader preparation is running. Wait for it to finish or cancel it before starting the game.");
        }

        #[cfg(not(windows))]
        {
            let _ = (opts, on_status, on_exit);
            bail!("Playing needs Windows.");
        }

        #[cfg(windows)]
        {
            use std::time::{Duration, Instant};

            let (mut child, run_info) = {
                let mut inner = self.inner.lock().unwrap();
                inner.hardware.controllers = hardware::detect_controllers();
                self.refresh_running_locked(&mut inner);

                if inner.running.is_some() {
                    bail!("The game is already running. Close it before starting another session.");
                }

                let gdir = self.resolved_game_dir(&inner.cfg);
                let status = game::validate_game_dir(gdir.as_deref());
                if !status.ok {
                    let msg = status
                        .problem
                        .map(|p| p.message)
                        .unwrap_or_else(|| "Select a valid game folder before playing.".into());
                    bail!("{msg}");
                }
                let game_dir_str = gdir.expect("validated above");
                let tid = game::title_id(Some(&game_dir_str));
                let hw_snapshot = inner.hardware.clone();

                let _ = settings::adopt_in_game_edits(
                    &self.install_dir,
                    &tid,
                    &hw_snapshot,
                    &mut inner.cfg,
                );
                settings::sync_to_files(&self.install_dir, &tid, &hw_snapshot, &mut inner.cfg)?;
                inner.cfg.save(&self.install_dir)?;
                inner.config_existed = true;

                let defs = settings::build_settings(&inner.hardware, &inner.cfg);
                let skip_intro = defs
                    .iter()
                    .find(|d| d.id == "skip_intro")
                    .is_some_and(|d| d.effective == "on");
                let mouse_camera_override = inner
                    .cfg
                    .settings
                    .get("mouse_camera")
                    .filter(|v| v.as_str() != "auto")
                    .cloned();
                let preload_is_auto = inner
                    .cfg
                    .settings
                    .get("preload_threads")
                    .is_none_or(|v| v == "auto");
                let cpu_limit = defs
                    .iter()
                    .find(|d| d.id == "shader_cpu_limit")
                    .map(|d| d.effective.as_str())
                    .unwrap_or("full");
                let preload_threads_override = if preload_is_auto && cpu_limit != "full" {
                    Some(settings::shader_prepare_jobs(cpu_limit, inner.hardware.cpu.threads))
                } else {
                    None
                };

                let (child, run_info) = runner::spawn_game(
                    &self.install_dir,
                    Path::new(&game_dir_str),
                    &opts,
                    skip_intro,
                    mouse_camera_override.as_deref(),
                    preload_threads_override,
                    inner.cfg.mods_enabled,
                    Some(inner.cfg.mod_host_name.as_str()),
                    Some(inner.cfg.mod_asi_hosts.as_str()),
                )?;

                inner.running = Some(run_info.clone());
                inner.running_owned = true;
                (child, run_info)
            };

            let shared = Arc::clone(&self.inner);
            let install_dir = self.install_dir.clone();
            let pid = run_info.pid;
            let safe_mode = run_info.safe_mode;
            let log_path = run_info.log_path.clone();
            let started = Instant::now();
            let initial_status = run_info.status.clone();

            std::thread::spawn(move || {
                let mut last_status = initial_status;
                let mut focused_on_ready = false;
                let code = loop {
                    if let Some(snap) = runner::read_launch_status(&install_dir, Some(pid))
                        && last_status.as_ref() != Some(&snap)
                    {
                        let is_ready = snap.phase == "ready";
                        last_status = Some(snap.clone());
                        {
                            let mut inner = shared.lock().unwrap();
                            if let Some(r) = inner.running.as_mut()
                                && r.pid == pid
                            {
                                r.status = Some(snap.clone());
                            }
                        }
                        if is_ready && !focused_on_ready {
                            focused_on_ready = true;
                            runner::focus_game_window(pid);
                        }
                        on_status(snap);
                    }
                    match child.try_wait() {
                        Ok(Some(status)) => break status.code().unwrap_or(-1) as i64,
                        Ok(None) => std::thread::sleep(Duration::from_millis(120)),
                        Err(_) => break -1,
                    }
                };
                runner::clear_launch_status(&install_dir);
                let duration_secs = started.elapsed().as_secs();
                let exit = runner::make_exit_info(code, safe_mode, log_path, duration_secs);
                {
                    let mut inner = shared.lock().unwrap();
                    if inner.running.as_ref().is_some_and(|r| r.pid == pid) {
                        inner.running = None;
                        inner.running_owned = false;
                    }
                    inner.cfg.last_exit = Some(exit.clone());
                    let _ = inner.cfg.save(&install_dir);
                    inner.config_existed = true;
                }
                on_exit(exit);
            });

            Ok(run_info)
        }
    }

    pub fn after_launch(&self) -> AfterLaunch {
        let inner = self.inner.lock().unwrap();
        let defs = settings::build_settings(&inner.hardware, &inner.cfg);
        match defs
            .iter()
            .find(|d| d.id == "after_launch")
            .map(|d| d.effective.as_str())
        {
            Some("close") => AfterLaunch::Close,
            Some("stay") => AfterLaunch::Stay,
            _ => AfterLaunch::Minimize,
        }
    }

    pub fn cancel_dlss_download(&self) -> bool {
        if self.dlss_control.is_active() {
            self.dlss_control.cancel();
            true
        } else {
            false
        }
    }

    pub fn is_downloading_dlss(&self) -> bool {
        self.dlss_control.is_active()
    }

    /// Starts a user-consented download of official NVIDIA DLSS DLLs directly
    /// from `github.com/NVIDIA/DLSS` into `<install_dir>\bin\dlss\`.
    pub fn download_dlss(
        &self,
        on_progress: Box<dyn Fn(DlssDownloadProgress) + Send + Sync>,
        on_finished: Box<dyn FnOnce(DlssDownloadFinished) + Send>,
    ) -> anyhow::Result<()> {
        let hw = {
            let mut inner = self.inner.lock().unwrap();
            self.refresh_running_locked(&mut inner);
            if inner.running.is_some() {
                bail!("Close the game before downloading DLSS files.");
            }
            let st = dlss::inspect(&self.install_dir, &inner.hardware, false);
            if !st.supported {
                bail!("NVIDIA DLSS requires a supported NVIDIA RTX graphics card.");
            }
            inner.hardware.clone()
        };

        if !self.dlss_control.try_begin() {
            bail!("DLSS download is already running.");
        }

        let install_dir = self.install_dir.clone();
        let control = Arc::clone(&self.dlss_control);
        std::thread::spawn(move || {
            let res = dlss::download_missing(&install_dir, &control, on_progress.as_ref());
            control.finish();
            let state = dlss::inspect(&install_dir, &hw, false);
            let finished = match res {
                Ok(()) => DlssDownloadFinished {
                    ok: true,
                    cancelled: false,
                    error: None,
                    state,
                },
                Err(prob) => {
                    let cancelled = prob.code == "cancelled";
                    DlssDownloadFinished {
                        ok: false,
                        cancelled,
                        error: (!cancelled).then_some(prob),
                        state,
                    }
                }
            };
            on_finished(finished);
        });
        Ok(())
    }

    /// Imports user-supplied DLSS DLLs from a local folder into `<install_dir>\bin\dlss\`.
    pub fn import_dlss_dir(&self, source_dir: &str) -> anyhow::Result<LauncherState> {
        let mut inner = self.inner.lock().unwrap();
        self.refresh_running_locked(&mut inner);
        if inner.running.is_some() {
            bail!("Close the game before importing DLSS files.");
        }
        let _ = dlss::import_from_dir(&self.install_dir, Path::new(source_dir))?;
        let gdir = self.resolved_game_dir(&inner.cfg);
        Ok(self.build_state_locked(&inner, gdir.as_deref()))
    }

    pub fn tools(&self) -> Vec<ToolDef> {
        let mut inner = self.inner.lock().unwrap();
        self.refresh_running_locked(&mut inner);
        let gdir = self.resolved_game_dir(&inner.cfg);
        tools::list_tools(
            &self.install_dir,
            &inner.hardware,
            &inner.cfg,
            gdir.as_deref(),
            inner.running.is_some(),
            self.prepare_control.is_active(),
            inner.nv_heap,
        )
    }

    pub fn run_tool(&self, id: &str) -> ToolResult {
        if id == "clear_cache" && self.prepare_control.is_active() {
            return ToolResult {
                ok: false,
                message: "Wait for shader preparation to finish or cancel it first.".into(),
                path: None,
            };
        }
        let (hw, mut cfg_copy, gdir, running, mut nv_heap) = {
            let mut inner = self.inner.lock().unwrap();
            self.refresh_running_locked(&mut inner);
            let gdir = self.resolved_game_dir(&inner.cfg);
            (
                inner.hardware.clone(),
                inner.cfg.clone(),
                gdir,
                inner.running.is_some(),
                inner.nv_heap,
            )
        };

        let res = tools::run_tool(
            id,
            &self.install_dir,
            &hw,
            &mut cfg_copy,
            gdir.as_deref(),
            running,
            &mut nv_heap,
        );

        let mut inner = self.inner.lock().unwrap();
        inner.nv_heap = nv_heap;
        if inner.cfg.defender_excluded != cfg_copy.defender_excluded {
            inner.cfg.defender_excluded = cfg_copy.defender_excluded;
            let _ = inner.cfg.save(&self.install_dir);
            inner.config_existed = true;
        }
        res
    }

    fn resolved_game_dir(&self, cfg: &LauncherConfig) -> Option<String> {
        cfg.game_dir
            .clone()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| game::read_game_dir_txt(&self.install_dir))
    }

    fn refresh_running_locked(&self, inner: &mut Inner) {
        if let Some(pid) = runner::find_running_cesium(&self.install_dir) {
            let live_status = runner::read_launch_status(&self.install_dir, Some(pid));
            if let Some(r) = inner.running.as_mut() {
                if let Some(st) = live_status {
                    r.status = Some(st);
                }
            } else {
                inner.running = Some(RunInfo {
                    pid,
                    started_at: runner::unix_secs(),
                    safe_mode: false,
                    log_path: self
                        .install_dir
                        .join("logs")
                        .join("play.log")
                        .display()
                        .to_string(),
                    status: live_status,
                });
                inner.running_owned = false;
            }
        } else if !inner.running_owned {
            inner.running = None;
        }
    }

    fn build_state_locked(&self, inner: &Inner, game_dir: Option<&str>) -> LauncherState {
        let game = game::validate_game_dir(game_dir);
        let defs = settings::build_settings(&inner.hardware, &inner.cfg);
        let diagnostics = settings::build_diagnostics(&inner.hardware, &defs, inner.nv_heap);
        let notes = settings::build_notes(&inner.hardware, inner.nv_heap);
        let mods_summary = mods::summary(&self.install_dir, &inner.cfg);
        let shader_cache = shaders::inspect_shader_cache(
            &self.install_dir,
            &game,
            &inner.hardware,
            self.prepare_control.is_active(),
        );
        let dlss = Some(dlss::inspect(
            &self.install_dir,
            &inner.hardware,
            self.dlss_control.is_active(),
        ));
        LauncherState {
            install_dir: self.install_dir.display().to_string(),
            build: self.build.clone(),
            game,
            hardware: inner.hardware.clone(),
            groups: settings::groups(),
            settings: defs,
            first_run: !inner.cfg.first_run_done,
            running: inner.running.clone(),
            last_exit: inner.cfg.last_exit.clone(),
            notes,
            diagnostics,
            mods_summary,
            shader_cache,
            dlss,
        }
    }
}

/// Show a file selected in Explorer, or open a folder.
pub fn reveal(path: &Path) -> anyhow::Result<()> {
    tools::reveal(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn test_build() -> BuildInfo {
        BuildInfo {
            version: "2026.12.13.1900".into(),
            commit: "abcdef12".into(),
            branch: "launcher".into(),
            built_at: "2026-12-13T19:00:00Z".into(),
        }
    }

    fn make_valid_game(dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        fs::write(dir.join("title.exe"), b"exe").unwrap();
        fs::write(
            dir.join("MicrosoftGame.config"),
            b"<Game><TitleId>1234ABCD</TitleId><ExecutableList><Executable Name=\"title.exe\"/></ExecutableList></Game>",
        )
        .unwrap();
    }

    #[test]
    fn launcher_lifecycle_first_run_settings_f10_and_reset() {
        let tmp = tempfile::tempdir().unwrap();
        let install = tmp.path().join("Cesium");
        let game_dir = tmp.path().join("Game");
        fs::create_dir_all(&install).unwrap();
        make_valid_game(&game_dir);

        let l = Launcher::new(install.clone(), test_build());
        let st = l.state(false);
        assert!(st.first_run);
        assert!(!st.game.ok);
        assert_eq!(l.after_launch(), AfterLaunch::Minimize);
        let expected_auto_res = st
            .settings
            .iter()
            .find(|s| s.id == "resolution")
            .unwrap()
            .auto_value
            .clone();
        assert!(!expected_auto_res.is_empty());

        // Set game dir via exe path -> normalized and validated.
        let st = l
            .set_game_dir(game_dir.join("title.exe").to_str().unwrap())
            .unwrap();
        assert!(st.game.ok);
        assert_eq!(st.game.dir.as_deref(), game_dir.to_str());
        assert!(install.join("game-dir.txt").is_file());

        // Complete first run writes settings + recommend_prompt = never.
        let st = l.complete_first_run().unwrap();
        assert!(!st.first_run);
        let menu_path = install.join("data").join("1234ABCD").join("menu_style.ini");
        let menu_text = fs::read_to_string(&menu_path).unwrap();
        assert!(menu_text.contains("recommend_prompt = never"));

        // Override after_launch and resolution.
        let _ = l.set_setting("after_launch", "close").unwrap();
        assert_eq!(l.after_launch(), AfterLaunch::Close);
        let st = l.set_setting("resolution", "1920x1080").unwrap();
        let res = st.settings.iter().find(|s| s.id == "resolution").unwrap();
        assert_eq!(res.value, "1920x1080");
        assert_eq!(res.effective, "1920x1080");

        // Invalid setting rejected cleanly.
        assert!(l.set_setting("resolution", "9999x9999").is_err());

        // Simulate F10 edit in settings.ini.
        let settings_path = install.join("data").join("1234ABCD").join("settings.ini");
        let mut sini = ini::IniFile::load(&settings_path).unwrap();
        sini.set("resolution", "3840x2160", Some("picture"));
        sini.save_if_dirty(&settings_path).unwrap();

        let st = l.state(false);
        let res = st.settings.iter().find(|s| s.id == "resolution").unwrap();
        assert_eq!(res.value, "3840x2160");
        assert_eq!(res.auto_value, expected_auto_res);

        // Reset puts everything back to auto.
        let st = l.reset_settings().unwrap();
        let res = st.settings.iter().find(|s| s.id == "resolution").unwrap();
        assert_eq!(res.value, "auto");
        assert_eq!(res.effective, expected_auto_res);
        assert_eq!(l.after_launch(), AfterLaunch::Minimize);

        // Tools list exists and non-Windows returns Needs Windows.
        let tools_list = l.tools();
        let has_nvidia = st
            .hardware
            .gpu
            .as_ref()
            .is_some_and(|g| g.vendor == cesium_launcher_api::GpuVendor::Nvidia);
        assert_eq!(tools_list.iter().any(|t| t.id == "nv_heap"), has_nvidia);
        assert!(tools_list.iter().any(|t| t.id == "defender"));
        assert!(tools_list.iter().any(|t| t.id == "clear_cache"));
        assert!(tools_list.iter().any(|t| t.id == "tdr"));
        assert!(tools_list.iter().any(|t| t.id == "vcredist"));

        #[cfg(not(windows))]
        {
            let r = l.run_tool("zip_logs");
            assert!(!r.ok);
            assert_eq!(r.message, "Needs Windows.");

            let play_res = l.play(
                PlayOptions { safe_mode: false },
                Box::new(|_| {}),
                Box::new(|_| {}),
            );
            assert!(play_res.is_err());
            assert_eq!(play_res.unwrap_err().to_string(), "Playing needs Windows.");
        }
    }
}
