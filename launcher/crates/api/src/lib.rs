//! The contract between the Rust side and the web UI.
//!
//! Every type here is serialised with serde to camelCase JSON and returned
//! from a Tauri command (see `main.rs` for the command list) or sent as an
//! event payload. The UI (ui/*.js) relies on these exact shapes, and so does
//! the browser mock in ui/mock.js; change all three together.

use serde::{Deserialize, Serialize};

/// What the binary is doing this run.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum Mode {
    /// A payload is appended to this exe: install, update, repair.
    Setup,
    /// Installed copy started normally.
    Launcher,
    /// Installed copy started with `--uninstall` (Apps & features).
    Uninstall,
}

/// A build of the runtime: what a payload carries, and what an install has.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct BuildInfo {
    /// Dotted numeric version, compared part by part: `2026.12.13.1907`.
    pub version: String,
    /// Short commit of the runtime source, e.g. `65163e60`.
    pub commit: String,
    /// Branch it was built from, e.g. `perf/work`.
    pub branch: String,
    /// RFC 3339 UTC time of the commit.
    pub built_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AppInfo {
    pub mode: Mode,
    /// The launcher's own build (same as the payload's in setup mode).
    pub build: BuildInfo,
    pub install_dir: Option<String>,
}

/// A problem the UI shows to the user. `code` is stable and machine-readable,
/// `message` is a complete plain-English sentence that names the fix.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Problem {
    pub code: String,
    pub message: String,
}

// ---------------------------------------------------------------- setup ---

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PayloadInfo {
    pub build: BuildInfo,
    /// Uncompressed size of everything the payload installs.
    pub size_bytes: u64,
    pub file_count: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExistingInstall {
    pub dir: String,
    pub build: BuildInfo,
    /// True when `.cesium/install.json` is missing or unreadable, or a crashed
    /// earlier setup left a recovery journal behind.
    #[serde(default)]
    pub damaged: bool,
    /// True when `.cesium/journal.json` exists from an interrupted setup and
    /// will be recovered automatically on the next install or repair.
    #[serde(default)]
    pub interrupted: bool,
    /// Whether a Desktop shortcut currently exists for Cesium.
    #[serde(default)]
    pub has_desktop_shortcut: bool,
    /// Whether a Start Menu shortcut currently exists for Cesium.
    #[serde(default)]
    pub has_start_menu_shortcut: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum Relation {
    Fresh,
    Upgrade,
    Same,
    Downgrade,
}

/// A folder set up with the old .bat launchers (has `bin\cesium.exe` and
/// usually `game-dir.txt`, `data\`, `cache\`). Setup offers to install into
/// it, which updates the runtime in place and keeps saves and shader cache.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LegacyInstall {
    pub dir: String,
    pub game_dir: Option<String>,
    /// Saves, settings and shader cache that can be brought over.
    pub data_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SetupState {
    pub payload: PayloadInfo,
    pub existing: Option<ExistingInstall>,
    pub relation: Relation,
    /// `%LOCALAPPDATA%\Programs\Cesium`, or the existing install's folder.
    pub default_dir: String,
    pub legacy: Option<LegacyInstall>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DirCheck {
    /// The folder that will actually be used. When the user picks a folder
    /// that already holds unrelated files, this is `<picked>\Cesium`.
    pub resolved_dir: String,
    pub free_bytes: u64,
    pub needed_bytes: u64,
    /// Blocking problem; install is not possible while set.
    pub error: Option<Problem>,
    /// Non-blocking notes (e.g. "This drive is nearly full").
    pub warnings: Vec<Problem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InstallOptions {
    pub dir: String,
    pub desktop_shortcut: bool,
    pub start_menu_shortcut: bool,
}

/// A running program that holds files the install needs to replace.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Blocker {
    pub pid: u32,
    /// What the user recognises: "Cesium" or "The game (cesium.exe)".
    pub name: String,
    /// True when this process is the running game (`bin\cesium.exe` /
    /// `cesium-diag.exe`), so the UI warns about unsaved progress before force closing.
    #[serde(default)]
    pub is_game: bool,
}

/// Result of attempting to close blocking processes before install, update, or uninstall.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CloseBlockersResult {
    /// Blockers still running after the close attempt.
    pub remaining: Vec<Blocker>,
    /// Number of blocking processes that exited.
    pub closed_count: u32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum InstallPhase {
    Preparing,
    Copying,
    Finishing,
    Done,
}

/// Event `setup://progress`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InstallProgress {
    pub phase: InstallPhase,
    pub done_bytes: u64,
    pub total_bytes: u64,
    /// Relative path of the file being written, for the detail line.
    pub current: String,
}

/// Event `setup://finished` (also used for uninstall: `uninstall://finished`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Finished {
    pub ok: bool,
    pub error: Option<Problem>,
    /// True when a failed install or update put everything back as it was.
    pub rolled_back: bool,
    pub install_dir: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UninstallOptions {
    /// Also delete saves, settings, mods, logs and the shader cache.
    pub remove_user_data: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UserDataSize {
    pub saves_bytes: u64,
    pub cache_bytes: u64,
    pub other_bytes: u64,
}

// ------------------------------------------------------------- hardware ---

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Other,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Gpu {
    pub name: String,
    pub vendor: GpuVendor,
    pub vram_mb: u64,
    /// Shared with the CPU (integrated graphics).
    pub integrated: bool,
    /// Installed driver version string if detectable (e.g. "566.36").
    #[serde(default)]
    pub driver_version: Option<String>,
    /// True when the GPU supports DirectX Raytracing Tier 1.1 (inline RayQuery).
    #[serde(default = "default_true")]
    pub dxr_tier_1_1: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Cpu {
    pub name: String,
    pub cores: u32,
    pub threads: u32,
    pub avx2: bool,
    pub avx512: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Display {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub refresh_hz: u32,
    pub primary: bool,
    pub hdr: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Controllers {
    /// Xbox-style (XInput) pads connected now.
    pub xbox: u32,
    /// DualSense / DualShock 4 connected now (USB or Bluetooth).
    pub playstation: u32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub enum MemoryKind {
    Ddr3,
    Lpddr3,
    Ddr4,
    Lpddr4,
    Ddr5,
    Lpddr5,
    #[default]
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub struct MemoryInfo {
    pub kind: MemoryKind,
    /// Lowest active configured transfer speed in MT/s across populated slots (e.g. 2666, 3200, 6000).
    pub configured_mts: Option<u32>,
    /// Highest SMBIOS rated transfer speed in MT/s across populated slots (e.g. 3200, 3600, 6000).
    pub rated_mts: Option<u32>,
    /// Number of populated memory slots detected via SMBIOS Type 17.
    pub populated_slots: u32,
    /// Total memory slots reported via SMBIOS Type 17.
    pub total_slots: u32,
    /// True when sticks use SO-DIMM or soldered mobile form factors.
    pub is_mobile: bool,
    /// True when populated sticks have mismatched capacities (e.g. 8 GB + 16 GB).
    pub asymmetric_sizes: bool,
    /// True when populated sticks report mismatched configured speeds.
    pub mismatched_speeds: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub enum RebarStatus {
    /// PCIe Resizable BAR is enabled and D3D12 GPU upload heaps are active.
    Active,
    /// PCIe Resizable BAR / expanded BAR1 is enabled in BIOS, but D3D12 GPUUploadHeapSupported is false
    /// (for example Windows 10, pre-24H2 Windows 11, or NVIDIA RTX 20 Turing where NVAPI CVV can be used).
    EnabledNoUploadHeap,
    /// Discrete ReBAR-capable GPU is stuck on a standard 256 MB BAR aperture (disabled in BIOS).
    Disabled,
    /// Integrated GPU or card family where PCIe Resizable BAR is not applicable.
    NotApplicable,
    #[default]
    Unknown,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub enum StorageKind {
    Ssd,
    Hdd,
    #[default]
    Unknown,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub enum HardwareReadiness {
    Strong,
    #[default]
    Capable,
    Tight,
    Suboptimal,
    Unsupported,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum DiagnosticSeverity {
    Error,
    Warn,
    Info,
}

/// Structured hardware or configuration diagnostic shown on the Play screen,
/// optionally carrying step-by-step fix instructions (such as BIOS steps for
/// Resizable BAR or XMP/EXPO) or a direct launcher action.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DiagnosticNote {
    pub code: String,
    pub severity: DiagnosticSeverity,
    pub title: String,
    pub message: String,
    /// Optional label for expandable guidance (e.g. "How to enable in BIOS").
    #[serde(default)]
    pub guide_title: Option<String>,
    /// Ordered plain-English steps shown when the user expands the guide.
    #[serde(default)]
    pub steps: Vec<String>,
    /// Optional launcher action id ("tool:nv_heap", "setting:nvapi_cvv:on", "view:settings", "reset_settings").
    #[serde(default)]
    pub action_id: Option<String>,
    /// Button label for `action_id`.
    #[serde(default)]
    pub action_label: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Hardware {
    /// The card the game will use (most dedicated memory).
    pub gpu: Option<Gpu>,
    pub cpu: Cpu,
    pub ram_mb: u64,
    pub displays: Vec<Display>,
    pub controllers: Controllers,
    pub on_battery: bool,
    /// e.g. "Windows 11 (26100)".
    pub os: String,
    /// SMBIOS Type 17 memory details (DDR generation, configured/rated MT/s, channels).
    #[serde(default)]
    pub memory: Option<MemoryInfo>,
    /// PCIe Resizable BAR / D3D12 GPU_UPLOAD availability.
    #[serde(default)]
    pub rebar: RebarStatus,
    /// Direct D3D12 `GPUUploadHeapSupported` probe result when available.
    #[serde(default)]
    pub gpu_upload_heap: Option<bool>,
    /// Storage drive kind for the selected game folder.
    #[serde(default)]
    pub game_storage: StorageKind,
    /// Storage drive kind for the Cesium install / shader cache folder.
    #[serde(default)]
    pub cache_storage: StorageKind,
    /// Whether Windows Hardware-Accelerated GPU Scheduling (HAGS) is enabled.
    #[serde(default)]
    pub hags_enabled: Option<bool>,
    /// Overall honest readiness rating for this machine.
    #[serde(default)]
    pub readiness: HardwareReadiness,
}

// ------------------------------------------------------------- settings ---

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum SettingKind {
    /// One of `options`. Rendered as a segmented control (<= 4 options) or
    /// a dropdown.
    Choice,
    /// On/off. `options` is empty; values are "on" / "off".
    Toggle,
    /// Whole number in [min, max] with `step`; `unit` shown beside it.
    Number,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SettingOption {
    pub value: String,
    pub label: String,
    /// Short note under the option when it is selected, or None.
    pub hint: Option<String>,
}

/// One row in Settings. The UI renders these generically, so all wording
/// lives in Rust (`settings.rs`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SettingDef {
    /// Stable id, also the key in launcher.json.
    pub id: String,
    /// Group id: "display" | "performance" | "controls" | "launcher".
    pub group: String,
    pub label: String,
    /// One sentence on what it changes in the game, or None.
    pub help: Option<String>,
    pub kind: SettingKind,
    pub options: Vec<SettingOption>,
    pub min: Option<i64>,
    pub max: Option<i64>,
    pub step: Option<i64>,
    pub unit: Option<String>,
    /// Hidden unless "Show advanced" is on.
    pub advanced: bool,
    /// What Auto picks on this PC (a value from `options`, or a number).
    pub auto_value: String,
    /// Plain reason for the auto pick: "Your RTX 4070 has 12 GB".
    pub auto_reason: String,
    /// The user's choice: "auto" or a value.
    pub value: String,
    /// `value` when it isn't "auto", else `auto_value`.
    pub effective: String,
    /// Greyed out with this reason when the PC can't use it.
    pub disabled_reason: Option<String>,
    /// Shown in the Home summary ("Tuned for this PC").
    pub summary: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SettingGroup {
    pub id: String,
    pub label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GameStatus {
    pub dir: Option<String>,
    pub ok: bool,
    pub problem: Option<Problem>,
}

/// Event `game://status`; live startup and pipeline-preparation telemetry from
/// a Cesium-managed `cesium.exe` session (`--managed --status-file`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct LaunchStatus {
    pub pid: u32,
    /// "starting" | "gpu_init" | "pipelines" | "ready"
    pub phase: String,
    #[serde(default)]
    pub done: u64,
    #[serde(default)]
    pub total: u64,
    #[serde(default)]
    pub loaded: u64,
    #[serde(default)]
    pub skipped: u64,
    #[serde(default)]
    pub new: u64,
    #[serde(default)]
    pub shader_hits: u64,
    #[serde(default)]
    pub shader_misses: u64,
    #[serde(default)]
    pub elapsed_ms: u64,
    #[serde(default)]
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RunInfo {
    pub pid: u32,
    /// Unix seconds.
    pub started_at: u64,
    pub safe_mode: bool,
    pub log_path: String,
    /// Live runtime phase & pipeline warmup state when managed by Cesium.
    #[serde(default)]
    pub status: Option<LaunchStatus>,
}

/// Event `game://exited`; also kept as `LauncherState::last_exit`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExitInfo {
    pub code: i64,
    /// Exit code rendered for people: "0xC0000005 (access violation)".
    pub code_text: String,
    pub crashed: bool,
    pub safe_mode: bool,
    pub log_path: String,
    pub duration_secs: u64,
}

// ----------------------------------------------------------- shader cache ---

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum ShaderCacheStatusKind {
    /// Warm runtime shader cache matches this build, GPU driver, and game install.
    Ready,
    /// First run: no cached runtime shaders yet.
    Cold,
    /// Currently lifting and compiling runtime shaders from game binaries.
    Preparing,
    /// Cache exists but needs a rebuild (driver update, GPU swap, Cesium update, or game update).
    Invalidated,
    /// Cache is usable, but one or more shaders fell back to translated walks.
    Degraded,
    /// Truncated, unreadable, or interrupted cache files detected.
    Corrupted,
    /// Blocking environment problem (missing game, unsupported GPU, low disk, read-only path).
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ShaderCacheState {
    pub status: ShaderCacheStatusKind,
    /// Stable machine code: "ready" | "cold" | "preparing" | "driver_changed" | "lifter_updated" |
    /// "game_changed" | "gpu_changed" | "degraded" | "corrupted" | "interrupted" | "missing_game" |
    /// "unsupported_gpu" | "low_disk" | "read_only" | "missing_exe".
    pub code: String,
    /// Short plain-English explanation when status is not Ready.
    pub reason: Option<String>,
    pub shader_count: u64,
    pub lifted_count: u64,
    pub fallback_count: u64,
    pub fallbacks: Vec<String>,
    pub cache_bytes: u64,
    pub free_bytes: u64,
    pub needed_bytes: u64,
    pub lifter_version: u32,
    pub updated_at: Option<u64>,
    pub gpu_driver: Option<String>,
    pub dxr_supported: bool,
    pub can_prepare: bool,
    pub can_play: bool,
    /// True when compiled D3D12 PSO blobs are already cached on disk.
    #[serde(default)]
    pub pipelines_warm: bool,
    /// True when a title pipeline catalog (`created-pipelines.bin`) exists on disk.
    #[serde(default)]
    pub has_pipeline_catalog: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum PreparePhase {
    Scanning,
    Translating,
    CompilingPipelines,
    Validating,
    Finalizing,
    Done,
    Cancelled,
    Failed,
}

/// Event `shaders://progress`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ShaderPrepareProgress {
    pub phase: PreparePhase,
    pub done: u64,
    pub total: u64,
    pub lifted: u64,
    pub fallbacks: u64,
    pub elapsed_ms: u64,
    pub current: String,
}

/// Event `shaders://finished`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ShaderPrepareFinished {
    pub ok: bool,
    pub cancelled: bool,
    pub shader_count: u64,
    pub lifted_count: u64,
    pub fallback_count: u64,
    pub error: Option<Problem>,
    pub state: ShaderCacheState,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum ModKind {
    Dll,
    Asi,
    Proxy,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum ModLocation {
    InstallMods,
    BinMods,
    LocalAppData,
    ExternalProxy,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ModEntry {
    /// Stable identifier used by toggle and remove commands.
    pub id: String,
    /// Display name (stem without extension or `.disabled`).
    pub name: String,
    /// Active filename when enabled (e.g. `my_mod.dll` or `plugin.asi`).
    pub file_name: String,
    /// Full path on disk.
    pub path: String,
    pub kind: ModKind,
    pub location: ModLocation,
    pub enabled: bool,
    /// True when the launcher can toggle or remove this file safely.
    pub managed: bool,
    pub size_bytes: u64,
    /// Optional note shown beside the mod (e.g. duplicate name or external proxy).
    #[serde(default)]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ModsSummary {
    pub enabled: bool,
    pub active_count: u32,
    pub total_count: u32,
}

impl Default for ModsSummary {
    fn default() -> Self {
        Self {
            enabled: true,
            active_count: 0,
            total_count: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ModsState {
    pub enabled: bool,
    pub mods_dir: String,
    pub mods: Vec<ModEntry>,
    pub active_count: u32,
    pub total_count: u32,
    pub host_name: String,
    pub asi_hosts: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DlssState {
    /// True on NVIDIA GPUs where DLSS runtime DLLs can be used.
    pub supported: bool,
    /// True when `nvngx_dlss.dll` is installed.
    pub has_upscaler: bool,
    /// True when `nvngx_dlssg.dll` is installed.
    pub has_frame_gen: bool,
    /// True when both DLLs are installed and ready.
    pub ready: bool,
    /// True while a user-approved download from NVIDIA's GitHub is running.
    pub downloading: bool,
    /// Target directory (`<install_dir>\bin\dlss`).
    pub dir: String,
    /// Total bytes to download for any missing DLLs.
    pub download_bytes: u64,
    /// Pinned NVIDIA DLSS SDK version label (e.g. `310.9.16`).
    pub sdk_version: String,
    /// Link to NVIDIA's official DLSS SDK license on GitHub.
    pub license_url: String,
}

/// Event `dlss://progress`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DlssDownloadProgress {
    pub file: String,
    pub done_bytes: u64,
    pub total_bytes: u64,
    pub file_index: u32,
    pub file_count: u32,
}

/// Event `dlss://finished`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DlssDownloadFinished {
    pub ok: bool,
    pub cancelled: bool,
    pub error: Option<Problem>,
    pub state: DlssState,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LauncherState {
    pub install_dir: String,
    pub build: BuildInfo,
    pub game: GameStatus,
    pub hardware: Hardware,
    pub groups: Vec<SettingGroup>,
    pub settings: Vec<SettingDef>,
    /// No launcher.json yet: show the first-run flow.
    pub first_run: bool,
    pub running: Option<RunInfo>,
    pub last_exit: Option<ExitInfo>,
    /// Runtime shader lifting & cache status.
    pub shader_cache: ShaderCacheState,
    /// Legacy flat system notes kept for compatibility.
    pub notes: Vec<Problem>,
    /// Rich hardware and configuration diagnostics with severity, BIOS guides, and fix actions.
    #[serde(default)]
    pub diagnostics: Vec<DiagnosticNote>,
    /// Summary of installed and active mods for the Play and sidebar UI.
    #[serde(default)]
    pub mods_summary: ModsSummary,
    /// Optional NVIDIA DLSS runtime DLL status (`bin\dlss\`).
    #[serde(default)]
    pub dlss: Option<DlssState>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlayOptions {
    pub safe_mode: bool,
}

// ---------------------------------------------------------------- tools ---

/// One entry on the Tools page. Wording lives in Rust (`tools.rs`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolDef {
    pub id: String,
    pub label: String,
    pub help: String,
    /// Button text, a verb: "Apply", "Open", "Make zip".
    pub action: String,
    /// Windows will ask for administrator permission.
    pub needs_admin: bool,
    /// Current state in a few words ("Set to 2048 MB", "Not set"), or None.
    pub status: Option<String>,
    /// Recommended to run on this PC and not done yet.
    pub suggested: bool,
    pub disabled_reason: Option<String>,
    /// Ask this question (with Cancel / `action`) before running, or None.
    pub confirm: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolResult {
    pub ok: bool,
    /// One sentence for a toast: "Saved to Desktop\cesium-logs-...zip".
    pub message: String,
    /// A file or folder the UI can offer to reveal.
    pub path: Option<String>,
}
