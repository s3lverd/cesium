//! Setting definitions, hardware-driven Auto rules, validation, notes,
//! runtime INI synchronization, and F10 in-game edit adoption.

use std::path::Path;

use anyhow::{Result, anyhow, bail};
use cesium_launcher_api::{
    DiagnosticNote, DiagnosticSeverity, GpuVendor, Hardware, MemoryKind, Problem, RebarStatus,
    SettingDef, SettingGroup, SettingKind, SettingOption, StorageKind,
};

use crate::config::LauncherConfig;
use crate::hardware::{
    DeviceProfile, GpuClass, GpuFamily, VramTier, gpu_family, is_rtx, is_unsupported_family,
    primary_display, rounded_gb_from_mb,
};
use crate::ini::IniFile;
use crate::tools::NvHeapStatus;

/// Matches `crates/cesium-gpu/src/pager.rs` `AUTO_FLOOR` (2400 MiB).
const STREAM_BUDGET_AUTO_FLOOR_MB: u64 = 2400;

const SUPPORTED_RESOLUTIONS: &[(u32, u32, &str, &str)] = &[
    (3840, 2160, "3840x2160", "3840 x 2160 (4K)"),
    (5120, 1440, "5120x1440", "5120 x 1440 (32:9)"),
    (3440, 1440, "3440x1440", "3440 x 1440 (21:9)"),
    (3840, 1200, "3840x1200", "3840 x 1200"),
    (2560, 1440, "2560x1440", "2560 x 1440 (1440p)"),
    (1920, 1080, "1920x1080", "1920 x 1080 (1080p)"),
    (1664, 936, "1664x936", "1664 x 936"),
    (1280, 720, "1280x720", "1280 x 720 (720p)"),
];

/// Recommended NVIDIA shader memory heap in MiB for the given VRAM size.
pub const fn recommended_nv_heap_mb(vram_mb: u64) -> u32 {
    if vram_mb < 11000 { 1024 } else { 2048 }
}

/// Worker thread count for shader preparation given the user's `shader_cpu_limit`
/// choice (`full` | `balanced` | `low`) and detected logical CPU thread count.
pub fn shader_prepare_jobs(mode: &str, cpu_threads: u32) -> usize {
    let total = cpu_threads.max(1) as usize;
    match mode {
        "low" => (total / 4).max(1),
        "balanced" => total.div_ceil(2).max(1),
        _ => total,
    }
}

pub fn groups() -> Vec<SettingGroup> {
    vec![
        SettingGroup { id: "display".into(), label: "Display".into() },
        SettingGroup { id: "performance".into(), label: "Performance".into() },
        SettingGroup { id: "visuals".into(), label: "Camera & visuals".into() },
        SettingGroup { id: "controls".into(), label: "Controls".into() },
        SettingGroup { id: "launcher".into(), label: "Launcher".into() },
    ]
}

fn opt(value: &str, label: &str, hint: Option<&str>) -> SettingOption {
    SettingOption {
        value: value.into(),
        label: label.into(),
        hint: hint.map(ToOwned::to_owned),
    }
}

fn gpu_label(hw: &Hardware) -> String {
    match &hw.gpu {
        Some(g) if !g.name.is_empty() => short_gpu_name(&g.name),
        _ => "graphics card".into(),
    }
}

/// "NVIDIA GeForce RTX 4070" -> "RTX 4070", "AMD Radeon RX 7800 XT" ->
/// "Radeon RX 7800 XT", "Intel(R) Arc(TM) A770 Graphics" -> "Arc A770".
fn short_gpu_name(name: &str) -> String {
    let mut n = name.replace("(R)", "").replace("(TM)", "").replace("(tm)", "");
    for prefix in ["NVIDIA GeForce ", "NVIDIA ", "AMD ", "Intel "] {
        if let Some(rest) = n.strip_prefix(prefix) {
            n = rest.to_owned();
            break;
        }
    }
    if let Some(rest) = n.strip_suffix(" Graphics") {
        n = rest.to_owned();
    }
    let n = n.split_whitespace().collect::<Vec<_>>().join(" ");
    if n.is_empty() { name.to_owned() } else { n }
}

fn parse_resolution(value: &str) -> Option<(u32, u32)> {
    let (w, h) = value.split_once('x').or_else(|| value.split_once('X'))?;
    Some((w.trim().parse().ok()?, h.trim().parse().ok()?))
}

fn pick_resolution(hw: &Hardware, profile: &DeviceProfile) -> (String, String) {
    let gpu = gpu_label(hw);
    let vram_gb = profile.vram_gb;
    let (dw, dh) = (profile.display_width, profile.display_height);

    let largest_fitting = |max_w: u32, max_h: u32| -> &'static str {
        SUPPORTED_RESOLUTIONS
            .iter()
            .filter(|&&(w, h, _, _)| w <= max_w && h <= max_h)
            .max_by_key(|&&(w, h, _, _)| (w as u64) * (h as u64))
            .map_or("1280x720", |&(_, _, s, _)| s)
    };

    // Under 5.5 GB or entry-level integrated graphics: stay at 936p or lower.
    if profile.tier == VramTier::Small || (profile.integrated && profile.gpu_class == GpuClass::Entry) {
        let cap_w = dw.min(1664);
        let cap_h = dh.min(936);
        let picked = largest_fitting(cap_w, cap_h);
        let reason = if hw.gpu.is_some() {
            format!("Your {gpu} has {vram_gb} GB of video memory, so {picked} keeps frame times steady")
        } else {
            format!("Your monitor is {dw} x {dh}, so {picked} keeps video memory use low")
        };
        return (picked.into(), reason);
    }

    // 6-8 GB cards: cap at 1080p so render targets and textures stay inside VRAM.
    if profile.tier <= VramTier::Gb8 {
        if dw >= 1920 && dh >= 1080 {
            let reason = if hw.gpu.is_some() {
                format!("Your {gpu} has {vram_gb} GB of video memory, so 1080p keeps memory use safe")
            } else {
                format!("Your monitor is {dw} x {dh}, and 1080p keeps video memory use low")
            };
            return ("1920x1080".into(), reason);
        }
        let picked = largest_fitting(dw, dh);
        return (
            picked.into(),
            format!("Your monitor is {dw} x {dh}, so {picked} is the largest size that fits"),
        );
    }

    let ratio_x100 = dw.saturating_mul(100).checked_div(dh).unwrap_or(0);
    let is_32_9 = ratio_x100 >= 320;
    let is_21_9 = (225..=260).contains(&ratio_x100);

    // 20 GB+ flagship cards or 16 GB High/Flagship cards can drive native 4K / 32:9.
    let can_drive_4k = profile.tier >= VramTier::Gb20Plus
        || (profile.tier == VramTier::Gb16
            && profile.gpu_class >= GpuClass::High
            && !profile.integrated);

    if is_32_9 {
        if can_drive_4k && dw >= 5120 && dh >= 1440 {
            return (
                "5120x1440".into(),
                format!(
                    "Your monitor is {dw} x {dh} (32:9) and your {gpu} has {vram_gb} GB of video memory"
                ),
            );
        }
        if dw >= 3840 && dh >= 1200 {
            return (
                "3840x1200".into(),
                format!(
                    "Your monitor is {dw} x {dh} (32:9), and 3840 x 1200 fits your {vram_gb} GB {gpu} cleanly"
                ),
            );
        }
    }

    if is_21_9 && dw >= 3440 && dh >= 1440 {
        return (
            "3440x1440".into(),
            format!(
                "Your monitor is {dw} x {dh} (21:9) and your {gpu} has {vram_gb} GB of video memory"
            ),
        );
    }

    if dw >= 3840 && dh >= 2160 {
        if can_drive_4k {
            return (
                "3840x2160".into(),
                format!(
                    "Your monitor is {dw} x {dh} and your {gpu} has {vram_gb} GB of video memory for native 4K"
                ),
            );
        }
        return (
            "2560x1440".into(),
            format!(
                "Your monitor is {dw} x {dh}, and 1440p keeps your {vram_gb} GB {gpu} smooth with high detail"
            ),
        );
    }

    if dw >= 2560 && dh >= 1440 {
        return (
            "2560x1440".into(),
            format!(
                "Your monitor is {dw} x {dh} and your {gpu} has {vram_gb} GB of video memory"
            ),
        );
    }

    let picked = largest_fitting(dw, dh);
    (
        picked.into(),
        format!("Your monitor is {dw} x {dh}, so {picked} is the largest supported size that fits"),
    )
}

fn controller_summary(hw: &Hardware) -> (bool, bool, bool) {
    let xbox = hw.controllers.xbox > 0;
    let ps = hw.controllers.playstation > 0;
    (xbox || ps, xbox, ps)
}

/// Builds the full list of `SettingDef` rows for the current hardware and config.
pub fn build_settings(hw: &Hardware, cfg: &LauncherConfig) -> Vec<SettingDef> {
    let profile = DeviceProfile::from_hardware(hw);
    let family = profile.family;
    let vram_mb = profile.vram_mb;
    let tier = profile.tier;
    let vram_gb = profile.vram_gb;
    let gpu = gpu_label(hw);
    let rtx = is_rtx(family);
    let vendor = profile.vendor;
    let disp = primary_display(hw);
    let ram_gb = profile.ram_gb;
    let (any_pad, has_xbox, has_ps) = controller_summary(hw);

    let mut out = Vec::with_capacity(24);

    let user_val = |id: &str| -> String {
        cfg.settings
            .get(id)
            .cloned()
            .unwrap_or_else(|| "auto".to_owned())
    };
    let effective_of = |val: &str, auto_val: &str| -> String {
        if val == "auto" {
            auto_val.to_owned()
        } else {
            val.to_owned()
        }
    };

    // --- Display ---
    {
        let auto_value = "borderless".to_owned();
        let auto_reason = match disp {
            Some(d) => format!("Your {} x {} monitor stays sharp, and Alt+Tab is instant", d.width, d.height),
            None => "Alt+Tab is instant in a borderless window".into(),
        };
        let value = user_val("display_mode");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "display_mode".into(),
            group: "display".into(),
            label: "Window".into(),
            help: Some("Borderless fills the screen and switches apps fast.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("borderless", "Borderless", None),
                opt("windowed", "Windowed", None),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: false,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    let effective_resolution = {
        let (auto_value, auto_reason) = pick_resolution(hw, &profile);
        let value = user_val("resolution");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "resolution".into(),
            group: "display".into(),
            label: "Resolution".into(),
            help: Some("Sets the output size the game renders to.".into()),
            kind: SettingKind::Choice,
            options: SUPPORTED_RESOLUTIONS
                .iter()
                .map(|&(_, _, val, label)| opt(val, label, None))
                .collect(),
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: false,
            auto_value,
            auto_reason,
            value,
            effective: effective.clone(),
            disabled_reason: None,
            summary: true,
        });
        effective
    };
    let (eff_res_w, eff_res_h) = parse_resolution(&effective_resolution)
        .unwrap_or((profile.display_width, profile.display_height));
    let eff_pixels = (eff_res_w as u64) * (eff_res_h as u64);

    {
        let hdr_on = disp.is_some_and(|d| d.hdr);
        let auto_value = if hdr_on { "on" } else { "off" }.to_owned();
        let auto_reason = match disp {
            Some(d) if hdr_on => {
                format!("Windows HDR is turned on for your {} x {} monitor", d.width, d.height)
            }
            Some(d) => format!("Windows HDR is off on your {} x {} monitor", d.width, d.height),
            None => "Windows HDR is off on this PC".into(),
        };
        let disabled_reason = if hdr_on {
            None
        } else {
            Some("Turn on HDR in Windows display settings to enable this.".into())
        };
        let value = if hdr_on {
            user_val("hdr")
        } else {
            let v = user_val("hdr");
            if v == "on" { "auto".into() } else { v }
        };
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "hdr".into(),
            group: "display".into(),
            label: "HDR".into(),
            help: Some("Sends HDR10 color when Windows HDR is active.".into()),
            kind: SettingKind::Toggle,
            options: Vec::new(),
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: false,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason,
            summary: false,
        });
    }

    {
        let (auto_value, auto_reason) = if hw.on_battery {
            (
                "30".to_owned(),
                "Your PC is running on battery, so 30 fps saves power".to_owned(),
            )
        } else {
            (
                "off".to_owned(),
                "Your PC is plugged in, so the frame rate stays uncapped".to_owned(),
            )
        };
        let value = user_val("frame_rate");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "frame_rate".into(),
            group: "display".into(),
            label: "Frame rate limit".into(),
            help: Some("Caps frames per second for steadier motion or longer battery life.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("off", "Off", None),
                opt("30", "30 fps", None),
                opt("40", "40 fps", None),
                opt("60", "60 fps", None),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: false,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    // Advanced display: HDR paper white, HUD placement, HUD scale
    {
        let hdr_on = disp.is_some_and(|d| d.hdr);
        let auto_value = "150".to_owned();
        let auto_reason = if hdr_on {
            "Default SDR brightness for menus and HUD on HDR screens".into()
        } else {
            "Applies only when HDR is turned on".into()
        };
        let value = user_val("hdr_paper_white");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "hdr_paper_white".into(),
            group: "display".into(),
            label: "HDR UI brightness".into(),
            help: Some("Sets brightness in nits for menus and HUD in HDR mode.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("100", "100 nits", None),
                opt("150", "150 nits", None),
                opt("203", "203 nits", None),
                opt("250", "250 nits", None),
                opt("300", "300 nits", None),
                opt("400", "400 nits", None),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: true,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: if hdr_on {
                None
            } else {
                Some("Turn on Windows HDR to adjust HDR UI brightness.".into())
            },
            summary: false,
        });
    }

    {
        let auto_value = "centered".to_owned();
        let auto_reason = "Keeps the radar inside the central 16:9 area".into();
        let value = user_val("hud_placement");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "hud_placement".into(),
            group: "display".into(),
            label: "Ultrawide HUD placement".into(),
            help: Some("Places the radar centered or pushed out to ultrawide screen edges.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("centered", "Centered", None),
                opt("screen edges", "Screen edges", None),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: true,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    {
        let auto_value = "100%".to_owned();
        let auto_reason = "Standard console radar size".into();
        let value = user_val("hud_scale");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "hud_scale".into(),
            group: "display".into(),
            label: "HUD scale".into(),
            help: Some("Scales the on-screen radar size up or down.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("75%", "75%", None),
                opt("100%", "100%", None),
                opt("125%", "125%", None),
                opt("150%", "150%", None),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: true,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    // --- Performance ---
    let effective_console = {
        let (auto_value, auto_reason) = if profile.prefers_series_x() {
            let reason = match profile.auto_stream_budget_override_mb("series-x") {
                Some(budget_mb) => format!(
                    "Your {gpu} has {vram_gb} GB of video memory, enough for Series X with a {budget_mb} MB stream budget"
                ),
                None => format!(
                    "Your {gpu} has {vram_gb} GB of video memory, enough for Series X at its full memory budget"
                ),
            };
            ("series-x".to_owned(), reason)
        } else if hw.gpu.is_some() {
            let reason = if profile.integrated {
                format!(
                    "Your {gpu} shares system memory, so Series S keeps memory use safe"
                )
            } else if tier == VramTier::Gb10 {
                if profile.low_ram {
                    format!(
                        "Your {gpu} has {vram_gb} GB of video memory with {ram_gb} GB of system memory, so Series S avoids memory pressure"
                    )
                } else {
                    format!(
                        "Your {gpu} has {vram_gb} GB of video memory, so Series S keeps {eff_res_h}p smooth with full textures"
                    )
                }
            } else {
                format!(
                    "Your {gpu} has {vram_gb} GB of video memory, so Series S avoids video memory stalls"
                )
            };
            ("series-s".to_owned(), reason)
        } else {
            (
                "series-s".to_owned(),
                "No dedicated graphics card was found, so Series S uses less memory".to_owned(),
            )
        };
        let value = user_val("console");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "console".into(),
            group: "performance".into(),
            label: "Console profile".into(),
            help: Some("Series X adds higher detail; Series S uses less video memory.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("series-x", "Series X", Some("Higher detail for 12 GB cards and above.")),
                opt("series-s", "Series S", Some("Lower video memory use for 8 GB cards and under.")),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: false,
            auto_value,
            auto_reason,
            value,
            effective: effective.clone(),
            disabled_reason: None,
            summary: true,
        });
        effective
    };

    {
        let (auto_value, auto_reason) = if rtx {
            (
                "dlss".to_owned(),
                format!("Your {gpu} supports NVIDIA DLSS"),
            )
        } else {
            (
                "fsr".to_owned(),
                format!("Your {gpu} uses AMD FSR because DLSS requires an NVIDIA RTX card"),
            )
        };
        let mut options = Vec::new();
        if rtx {
            options.push(opt("dlss", "DLSS", None));
        }
        options.push(opt("fsr", "FSR", None));
        options.push(opt("off", "Off", None));
        let value = user_val("upscaler");
        let value = if value == "dlss" && !rtx {
            "auto".into()
        } else {
            value
        };
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "upscaler".into(),
            group: "performance".into(),
            label: "Upscaler".into(),
            help: Some("Scales a lower internal resolution up to your display.".into()),
            kind: SettingKind::Choice,
            options,
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: false,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: true,
        });
    }

    {
        let is_4k_class = eff_pixels >= 3840 * 1900 || eff_pixels >= 5120 * 1440;
        let is_1080p_or_less = eff_res_w <= 1920 && eff_res_h <= 1080;
        let (auto_value, auto_reason) = if profile.on_battery && tier <= VramTier::Gb12 {
            (
                "performance".to_owned(),
                "Your PC is running on battery, so Performance saves power and heat".to_owned(),
            )
        } else {
            match tier {
                VramTier::Small | VramTier::Gb6 => (
                    "performance".to_owned(),
                    format!("Your {gpu} has {vram_gb} GB of video memory, so Performance keeps load light"),
                ),
                VramTier::Gb8 => (
                    "balanced".to_owned(),
                    format!("Your {gpu} has {vram_gb} GB of video memory, which fits Balanced"),
                ),
                VramTier::Gb10 | VramTier::Gb12 => {
                    if is_4k_class {
                        (
                            "balanced".to_owned(),
                            format!(
                                "At {eff_res_w} x {eff_res_h}, Balanced keeps your {vram_gb} GB {gpu} inside its memory limit"
                            ),
                        )
                    } else {
                        (
                            "quality".to_owned(),
                            format!("Your {gpu} has {vram_gb} GB of video memory, enough for Quality at {eff_res_h}p"),
                        )
                    }
                }
                VramTier::Gb16 => {
                    if is_4k_class {
                        (
                            "balanced".to_owned(),
                            format!(
                                "At {eff_res_w} x {eff_res_h}, Balanced keeps 4K sharp while leaving headroom on your {vram_gb} GB {gpu}"
                            ),
                        )
                    } else if is_1080p_or_less && profile.gpu_class >= GpuClass::High {
                        (
                            "ultra quality".to_owned(),
                            format!(
                                "Your {gpu} has plenty of headroom at {eff_res_h}p for Ultra quality"
                            ),
                        )
                    } else {
                        (
                            "quality".to_owned(),
                            format!("Your {gpu} has {vram_gb} GB of video memory, enough for Quality"),
                        )
                    }
                }
                VramTier::Gb20Plus => {
                    if is_4k_class {
                        (
                            "quality".to_owned(),
                            format!(
                                "Your {gpu} has {vram_gb} GB of video memory, enough for Quality at 4K"
                            ),
                        )
                    } else if profile.gpu_class >= GpuClass::Flagship || is_1080p_or_less {
                        (
                            "ultra quality".to_owned(),
                            format!(
                                "Your {gpu} has {vram_gb} GB of video memory, enough for Ultra quality at {eff_res_h}p"
                            ),
                        )
                    } else {
                        (
                            "quality".to_owned(),
                            format!("Your {gpu} has {vram_gb} GB of video memory, enough for Quality"),
                        )
                    }
                }
            }
        };
        let value = user_val("upscaler_mode");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "upscaler_mode".into(),
            group: "performance".into(),
            label: "Upscaler quality".into(),
            help: Some("Higher settings render a sharper picture before upscaling.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("native", "Native", None),
                opt("ultra quality", "Ultra quality", None),
                opt("quality", "Quality", None),
                opt("balanced", "Balanced", None),
                opt("performance", "Performance", None),
                opt("ultra performance", "Ultra performance", None),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: false,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    // Resolve frame generator first (pushed as an advanced row below) so
    // frame_generation knows whether 3x/4x multipliers are available.
    let supports_dlss_fg = matches!(family, GpuFamily::Rtx40 | GpuFamily::Rtx50);
    let fg_gen_auto = if supports_dlss_fg { "dlss" } else { "fsr" }.to_owned();
    let fg_gen_auto_reason = if supports_dlss_fg {
        format!("Your {gpu} supports built-in NVIDIA DLSS frame generation")
    } else if matches!(family, GpuFamily::Rtx20 | GpuFamily::Rtx30) {
        format!("Your {gpu} uses FSR or MVFG because DLSS frame generation needs RTX 40 or newer")
    } else {
        format!("Your {gpu} uses AMD FSR frame generation by default")
    };
    let mut fg_gen_options = Vec::new();
    if supports_dlss_fg {
        fg_gen_options.push(opt("dlss", "DLSS", None));
    }
    fg_gen_options.push(opt("fsr", "FSR", Some("Built-in 2x frame generation for any supported card.")));
    fg_gen_options.push(opt("mvfg", "MVFG", Some("Built-in motion-vector generator supporting 2x to 4x.")));
    let mut fg_gen_value = user_val("frame_generator");
    if fg_gen_value == "dlss" && !supports_dlss_fg {
        fg_gen_value = "auto".into();
    }
    let effective_fg_gen = effective_of(&fg_gen_value, &fg_gen_auto);

    let effective_fg = {
        let native_fg_card = !profile.integrated
            && matches!(
                family,
                GpuFamily::Rtx40
                    | GpuFamily::Rtx50
                    | GpuFamily::Rdna2
                    | GpuFamily::Rdna3
                    | GpuFamily::Rdna4
            );
        let (auto_value, auto_reason) = if profile.on_battery {
            (
                "off".to_owned(),
                "Your PC is running on battery, so frame generation stays off to save power"
                    .to_owned(),
            )
        } else if tier >= VramTier::Gb12 && native_fg_card {
            (
                "2x".to_owned(),
                format!(
                    "Your {gpu} has {vram_gb} GB of video memory and supports built-in 2x frame generation"
                ),
            )
        } else if tier == VramTier::Gb10 && native_fg_card && effective_console == "series-s" {
            (
                "2x".to_owned(),
                format!(
                    "Your {gpu} has {vram_gb} GB of video memory with Series S headroom for 2x frame generation"
                ),
            )
        } else if matches!(family, GpuFamily::Rtx20 | GpuFamily::Rtx30) {
            (
                "off".to_owned(),
                format!(
                    "Your {gpu} has no native DLSS frame generation; you can still try 2x with FSR or MVFG"
                ),
            )
        } else if tier < VramTier::Gb12 {
            (
                "off".to_owned(),
                format!(
                    "Your {gpu} has {vram_gb} GB of video memory, where frame generation lowers base smoothness"
                ),
            )
        } else {
            (
                "off".to_owned(),
                format!("Built-in frame generation stays off on your {gpu}"),
            )
        };
        let allow_multi_fg = family == GpuFamily::Rtx50 || effective_fg_gen == "mvfg";
        let mut options = vec![opt("off", "Off", None), opt("2x", "2x", None)];
        if allow_multi_fg {
            options.push(opt("3x", "3x", None));
            options.push(opt("4x", "4x", None));
        }
        let mut value = user_val("frame_generation");
        if !allow_multi_fg && matches!(value.as_str(), "3x" | "4x") {
            value = "auto".into();
        }
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "frame_generation".into(),
            group: "performance".into(),
            label: "Frame generation".into(),
            help: Some("Adds generated frames between rendered frames for smoother motion.".into()),
            kind: SettingKind::Choice,
            options,
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: false,
            auto_value,
            auto_reason,
            value,
            effective: effective.clone(),
            disabled_reason: None,
            summary: true,
        });
        effective
    };

    {
        let (auto_value, auto_reason) = match tier {
            VramTier::Small | VramTier::Gb6 => (
                "2 levels down".to_owned(),
                format!(
                    "Your {gpu} has {vram_gb} GB of video memory, so lowering textures two steps avoids stutter"
                ),
            ),
            VramTier::Gb8 => (
                "1 level down".to_owned(),
                format!(
                    "Your {gpu} has {vram_gb} GB of video memory, so lowering textures one step leaves headroom"
                ),
            ),
            VramTier::Gb10 => {
                if effective_console == "series-x" && eff_res_h > 1080 {
                    (
                        "1 level down".to_owned(),
                        format!(
                            "Series X at {eff_res_h}p on {vram_gb} GB stays smoother with textures one step down"
                        ),
                    )
                } else {
                    (
                        "full".to_owned(),
                        format!("Your {gpu} has {vram_gb} GB of video memory, enough for full textures"),
                    )
                }
            }
            VramTier::Gb12 | VramTier::Gb16 | VramTier::Gb20Plus => (
                "full".to_owned(),
                format!("Your {gpu} has {vram_gb} GB of video memory, enough for full textures"),
            ),
        };
        let value = user_val("texture_detail");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "texture_detail".into(),
            group: "performance".into(),
            label: "Texture detail".into(),
            help: Some("Lowering texture detail cuts video memory use sharply.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("full", "Full", None),
                opt("1 level down", "1 level down", None),
                opt("2 levels down", "2 levels down", None),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: false,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    // Advanced performance: Frame generator backend
    out.push(SettingDef {
        id: "frame_generator".into(),
        group: "performance".into(),
        label: "Frame generator".into(),
        help: Some("Chooses which frame generator runs when frame generation is on.".into()),
        kind: SettingKind::Choice,
        options: fg_gen_options,
        min: None,
        max: None,
        step: None,
        unit: None,
        advanced: true,
        auto_value: fg_gen_auto,
        auto_reason: fg_gen_auto_reason,
        value: fg_gen_value,
        effective: effective_fg_gen,
        disabled_reason: None,
        summary: false,
    });

    // Advanced performance: Global illumination quality (guards RDNA 4 car artifact at Ultra)
    {
        let auto_value = "high".to_owned();
        let auto_reason = if family == GpuFamily::Rdna4 {
            format!(
                "High avoids triangle artifacts on vehicles seen at Ultra on your {gpu}"
            )
        } else {
            "Uses the console profile default for global illumination".into()
        };
        let value = user_val("global_illumination_quality");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "global_illumination_quality".into(),
            group: "performance".into(),
            label: "Global illumination".into(),
            help: Some("Controls indirect lighting quality across the scene.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("low", "Low", None),
                opt("medium", "Medium", None),
                opt("high", "High", None),
                opt("ultra", "Ultra", None),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: true,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    // Advanced performance: Reflex (NVIDIA only)
    if vendor == GpuVendor::Nvidia {
        let auto_value = "on".to_owned();
        let auto_reason = if profile.is_laptop {
            format!("Your {gpu} supports NVIDIA Reflex without pinning laptop clocks like Boost")
        } else {
            format!("Your {gpu} supports NVIDIA Reflex for lower input delay")
        };
        let value = user_val("reflex");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "reflex".into(),
            group: "performance".into(),
            label: "NVIDIA Reflex".into(),
            help: Some("Cuts input delay on NVIDIA cards. Boost holds higher clocks.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("off", "Off", None),
                opt("on", "On", None),
                opt("boost", "Boost", None),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: true,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    // Advanced performance: Anti-Lag 2 (AMD only)
    if vendor == GpuVendor::Amd {
        let fg_active = effective_fg != "off";
        let (auto_value, auto_reason) = if fg_active {
            (
                "off".to_owned(),
                "Anti-Lag 2 stays off automatically while frame generation is active".to_owned(),
            )
        } else {
            (
                "on".to_owned(),
                format!("Your {gpu} supports AMD Anti-Lag 2 for lower input delay"),
            )
        };
        let value = user_val("antilag2");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "antilag2".into(),
            group: "performance".into(),
            label: "AMD Anti-Lag 2".into(),
            help: Some("Cuts input delay on AMD cards when frame generation is off.".into()),
            kind: SettingKind::Toggle,
            options: Vec::new(),
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: true,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    // Advanced performance: stream_budget
    {
        let (auto_value, auto_reason) = if let Some(mb) =
            profile.auto_stream_budget_override_mb(&effective_console)
        {
            (
                mb.to_string(),
                format!(
                    "Caps Series X texture streaming to {mb} MB so your {vram_gb} GB {gpu} avoids memory spills"
                ),
            )
        } else if tier <= VramTier::Gb8 || profile.integrated {
            let est = if vram_mb > 0 {
                (vram_mb / 3).clamp(STREAM_BUDGET_AUTO_FLOOR_MB, 4000)
            } else {
                STREAM_BUDGET_AUTO_FLOOR_MB
            };
            let reason = if hw.gpu.is_some() {
                format!(
                    "Cesium sizes streaming automatically for your {vram_gb} GB {gpu} (around {est} MB)"
                )
            } else {
                "Cesium picks a safe streaming limit automatically".into()
            };
            (est.to_string(), reason)
        } else {
            let console_default_mb = if effective_console == "series-x" { 6000 } else { 4000 };
            let reason = if hw.gpu.is_some() {
                format!(
                    "Your {gpu} has {vram_gb} GB of video memory, enough for the full {console_default_mb} MB streaming budget"
                )
            } else {
                "The game picks a safe streaming limit automatically".into()
            };
            (console_default_mb.to_string(), reason)
        };
        let value = user_val("stream_budget");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "stream_budget".into(),
            group: "performance".into(),
            label: "Stream budget".into(),
            help: Some("Limits texture streaming memory in megabytes.".into()),
            kind: SettingKind::Number,
            options: Vec::new(),
            min: Some(1024),
            max: Some(16384),
            step: Some(256),
            unit: Some("MB".into()),
            advanced: true,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    // Advanced performance: card_budget
    {
        let est_card = if vram_mb > 0 {
            vram_mb.clamp(2048, 32768)
        } else {
            4096
        };
        let auto_value = est_card.to_string();
        let auto_reason = if hw.gpu.is_some() {
            format!("Your {gpu} reports {vram_mb} MB of dedicated video memory")
        } else {
            "Uses the video memory limit reported by Windows".into()
        };
        let value = user_val("card_budget");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "card_budget".into(),
            group: "performance".into(),
            label: "Video memory budget".into(),
            help: Some("Caps how much video memory the game sees, in megabytes.".into()),
            kind: SettingKind::Number,
            options: Vec::new(),
            min: Some(2048),
            max: Some(32768),
            step: Some(512),
            unit: Some("MB".into()),
            advanced: true,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    // Advanced performance: preload_threads
    {
        let (auto_value, auto_reason) = if profile.integrated {
            (
                "low".to_owned(),
                format!(
                    "Your {gpu} shares system memory, so shader compiling uses fewer threads automatically"
                ),
            )
        } else if hw.cpu.threads > 0 && hw.cpu.threads <= 4 {
            (
                "low".to_owned(),
                format!(
                    "Your processor has {} threads and {} GB of system memory",
                    hw.cpu.threads, ram_gb
                ),
            )
        } else if profile.low_ram {
            (
                "low".to_owned(),
                format!(
                    "Cesium caps shader build threads for {ram_gb} GB of system memory to prevent out-of-memory crashes"
                ),
            )
        } else if (hw.cpu.threads > 0 && hw.cpu.threads <= 8)
            || (ram_gb > 0 && ram_gb <= 24)
            || (vendor == GpuVendor::Amd && hw.cpu.threads > 12)
        {
            (
                "medium".to_owned(),
                format!(
                    "Matched to your {} threads and {} GB of system memory",
                    hw.cpu.threads, ram_gb
                ),
            )
        } else {
            (
                "high".to_owned(),
                format!(
                    "Your processor has {} threads and {} GB of system memory",
                    hw.cpu.threads, ram_gb
                ),
            )
        };
        let value = user_val("preload_threads");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "preload_threads".into(),
            group: "performance".into(),
            label: "Shader build threads".into(),
            help: Some("Controls how many processor threads build shaders in the background.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("low", "Low", None),
                opt("medium", "Medium", None),
                opt("high", "High", None),
                opt("max", "Max", None),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: true,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    // Advanced performance: NVAPI CPU-Visible VRAM (NVIDIA only)
    if vendor == GpuVendor::Nvidia && !profile.integrated {
        let auto_value = "off".to_owned();
        let auto_reason = match hw.rebar {
            RebarStatus::Active => {
                "Windows already provides direct GPU upload heaps on this PC".into()
            }
            RebarStatus::EnabledNoUploadHeap => {
                "Your Resizable BAR is enabled; turning this on lets Cesium use it on this Windows build".into()
            }
            _ => "Off by default; helps when Resizable BAR is on without Windows 11 24H2".into(),
        };
        let value = user_val("nvapi_cvv");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "nvapi_cvv".into(),
            group: "performance".into(),
            label: "NVAPI CPU-Visible VRAM".into(),
            help: Some("Uses NVIDIA BAR1 memory when Direct3D 12 GPU upload heaps are unavailable.".into()),
            kind: SettingKind::Toggle,
            options: Vec::new(),
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: true,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    // Advanced performance: Built-in MFG Unlocker (NVIDIA RTX 40/50)
    if matches!(family, GpuFamily::Rtx40 | GpuFamily::Rtx50) {
        let auto_value = "off".to_owned();
        let auto_reason = "Keeps stock frame generation limits unless you want 3x to 6x".into();
        let value = user_val("mfg_unlocker");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "mfg_unlocker".into(),
            group: "performance".into(),
            label: "Multi-frame generation unlocker".into(),
            help: Some("Enables Cesium's built-in multi-frame generation unlocker on RTX 40 and 50.".into()),
            kind: SettingKind::Toggle,
            options: Vec::new(),
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: true,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    // --- Camera & visuals ---
    {
        let auto_value = "off".to_owned();
        let auto_reason = "Leaves upscaled sharpness at the driver default".into();
        let value = user_val("upscaler_sharpening");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "upscaler_sharpening".into(),
            group: "visuals".into(),
            label: "Image sharpening".into(),
            help: Some("Sharpens the upscaled picture when DLSS or FSR is active.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("off", "Off", None),
                opt("0.2", "20%", None),
                opt("0.4", "40%", None),
                opt("0.6", "60%", None),
                opt("0.8", "80%", None),
                opt("1", "100%", None),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: false,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    {
        let auto_value = "default".to_owned();
        let auto_reason = "Uses the game's standard on-foot field of view".into();
        let value = user_val("fov_third_on_foot");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "fov_third_on_foot".into(),
            group: "visuals".into(),
            label: "On-foot field of view".into(),
            help: Some("Widens the third-person camera while walking or running.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("default", "Game default", None),
                opt("80", "80 deg", None),
                opt("85", "85 deg", None),
                opt("90", "90 deg", None),
                opt("95", "95 deg", None),
                opt("100", "100 deg", None),
                opt("110", "110 deg", None),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: false,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    {
        let auto_value = "default".to_owned();
        let auto_reason = "Uses the game's standard driving field of view".into();
        let value = user_val("fov_third_vehicle");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "fov_third_vehicle".into(),
            group: "visuals".into(),
            label: "Vehicle field of view".into(),
            help: Some("Widens the third-person camera while driving.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("default", "Game default", None),
                opt("80", "80 deg", None),
                opt("85", "85 deg", None),
                opt("90", "90 deg", None),
                opt("95", "95 deg", None),
                opt("100", "100 deg", None),
                opt("110", "110 deg", None),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: false,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    {
        let auto_value = "on".to_owned();
        let auto_reason = "Matches the game's default screen-edge shading".into();
        let value = user_val("vignette");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "vignette".into(),
            group: "visuals".into(),
            label: "Vignette".into(),
            help: Some("Darkens the outer corners of the screen. Turn off for a cleaner view.".into()),
            kind: SettingKind::Toggle,
            options: Vec::new(),
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: false,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    {
        let auto_value = "on".to_owned();
        let auto_reason = "Matches the game's default motion blur".into();
        let value = user_val("motion_blur");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "motion_blur".into(),
            group: "visuals".into(),
            label: "Motion blur".into(),
            help: Some("Blurs fast camera and vehicle motion. Turn off for sharper movement.".into()),
            kind: SettingKind::Toggle,
            options: Vec::new(),
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: false,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    // Advanced camera & visuals: first person, film grain, lens flares
    {
        let auto_value = "off".to_owned();
        let auto_reason = String::new();
        let value = user_val("first_person");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "first_person".into(),
            group: "visuals".into(),
            label: "Start in first-person view".into(),
            help: Some("Switches the camera to first person on foot and while driving.".into()),
            kind: SettingKind::Toggle,
            options: Vec::new(),
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: true,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    {
        let auto_value = "on".to_owned();
        let auto_reason = "Matches the game's default grain filter".into();
        let value = user_val("film_grain");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "film_grain".into(),
            group: "visuals".into(),
            label: "Film grain".into(),
            help: Some("Experimental option to remove the film grain noise filter.".into()),
            kind: SettingKind::Toggle,
            options: Vec::new(),
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: true,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    {
        let auto_value = "on".to_owned();
        let auto_reason = "Matches the game's default sun and headlight flares".into();
        let value = user_val("lens_flares");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "lens_flares".into(),
            group: "visuals".into(),
            label: "Lens flares".into(),
            help: Some("Experimental option to turn off sun and bright-light lens flares.".into()),
            kind: SettingKind::Toggle,
            options: Vec::new(),
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: true,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    // --- Controls ---
    {
        let (auto_value, auto_reason) = if has_xbox && has_ps {
            ("pad".to_owned(), "Xbox and PlayStation controllers connected".to_owned())
        } else if has_xbox {
            ("pad".to_owned(), "Xbox controller connected".to_owned())
        } else if has_ps {
            ("pad".to_owned(), "PlayStation controller connected".to_owned())
        } else {
            ("mnk".to_owned(), "No controller found, so keyboard and mouse".to_owned())
        };
        let value = user_val("controls");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "controls".into(),
            group: "controls".into(),
            label: "Input".into(),
            help: Some("Selects keyboard and mouse or controller controls.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("mnk", "Keyboard and mouse", None),
                opt("pad", "Controller", None),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: false,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    {
        let (auto_value, auto_reason) = if has_ps && !has_xbox {
            ("playstation".to_owned(), "PlayStation controller connected".to_owned())
        } else if has_xbox {
            ("xbox".to_owned(), "Xbox controller connected".to_owned())
        } else {
            ("keys".to_owned(), "No controller found, so keyboard icons".to_owned())
        };
        let value = user_val("prompts");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "prompts".into(),
            group: "controls".into(),
            label: "Button icons".into(),
            help: Some("Sets which button icons appear on screen.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("xbox", "Xbox", None),
                opt("playstation", "PlayStation", None),
                opt("keys", "Keyboard", None),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: false,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    {
        let auto_value = "direct".to_owned();
        let auto_reason = if any_pad {
            "Applies when you use the mouse to look around".into()
        } else {
            "No controller found, so direct 1:1 mouse camera is used".into()
        };
        let value = user_val("mouse_camera");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "mouse_camera".into(),
            group: "controls".into(),
            label: "Mouse camera".into(),
            help: Some("Direct moves the camera 1:1 with the mouse instead of a virtual stick.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("direct", "Direct", None),
                opt("stick", "Stick", None),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: true,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    {
        let (auto_value, auto_reason) = if any_pad {
            ("off".to_owned(), "A controller is connected, so keyboard driving stays off".to_owned())
        } else {
            ("on".to_owned(), "No controller found, so W, A, S, D drive vehicles".to_owned())
        };
        let value = user_val("keyboard_driving");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "keyboard_driving".into(),
            group: "controls".into(),
            label: "Keyboard driving".into(),
            help: Some("Uses W, A, S, D, and Space for driving controls.".into()),
            kind: SettingKind::Toggle,
            options: Vec::new(),
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: true,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    {
        let (auto_value, auto_reason) = if any_pad {
            (
                "on".to_owned(),
                "Controller connected, so the vehicle camera centers behind the car".to_owned(),
            )
        } else {
            (
                "off".to_owned(),
                "No controller found, so the camera stays where you aim the mouse".to_owned(),
            )
        };
        let value = user_val("vehicle_auto_center");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "vehicle_auto_center".into(),
            group: "controls".into(),
            label: "Vehicle camera auto-center".into(),
            help: Some("Controls whether the camera swings back behind your vehicle.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("on", "On", None),
                opt("delayed", "After pause", Some("Centers after 1.5 seconds without mouse movement.")),
                opt("off", "Off", None),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: true,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    {
        let (auto_value, auto_reason) = if has_ps {
            ("on".to_owned(), "PlayStation controller connected".to_owned())
        } else {
            ("off".to_owned(), "No PlayStation controller connected".to_owned())
        };
        let value = user_val("ds_triggers");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "ds_triggers".into(),
            group: "controls".into(),
            label: "DualSense adaptive triggers".into(),
            help: Some("Turns PlayStation DualSense trigger resistance on or off.".into()),
            kind: SettingKind::Toggle,
            options: Vec::new(),
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: true,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    {
        let auto_value = "1".to_owned();
        let auto_reason = "Standard mouse look speed".into();
        let value = user_val("sensitivity");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "sensitivity".into(),
            group: "controls".into(),
            label: "Mouse sensitivity".into(),
            help: Some("Adjusts how fast the camera turns when moving the mouse.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("0.25", "0.25x", None),
                opt("0.5", "0.5x", None),
                opt("0.75", "0.75x", None),
                opt("1", "1.0x", None),
                opt("1.25", "1.25x", None),
                opt("1.5", "1.5x", None),
                opt("2", "2.0x", None),
                opt("3", "3.0x", None),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: false,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    {
        let auto_value = "off".to_owned();
        let auto_reason = String::new();
        let value = user_val("invert_y");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "invert_y".into(),
            group: "controls".into(),
            label: "Invert mouse Y-axis".into(),
            help: Some("Flips vertical mouse camera movement.".into()),
            kind: SettingKind::Toggle,
            options: Vec::new(),
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: true,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    {
        let auto_value = "strong".to_owned();
        let auto_reason = "Default DualSense trigger resistance strength".into();
        let value = user_val("ds_trigger_strength");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "ds_trigger_strength".into(),
            group: "controls".into(),
            label: "DualSense trigger strength".into(),
            help: Some("Sets how firm PlayStation DualSense adaptive triggers feel.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("strong", "Strong", None),
                opt("medium", "Medium", None),
                opt("weak", "Weak", None),
                opt("off", "Off", None),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: true,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    {
        let auto_value = "dynamic".to_owned();
        let auto_reason = "Matches the DualSense lightbar color to in-game state".into();
        let value = user_val("ds_lightbar");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "ds_lightbar".into(),
            group: "controls".into(),
            label: "DualSense lightbar".into(),
            help: Some("Picks a fixed color or dynamic mode for the PlayStation controller lightbar.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("dynamic", "Dynamic", None),
                opt("off", "Off", None),
                opt("blue", "Blue", None),
                opt("red", "Red", None),
                opt("amber", "Amber", None),
                opt("magenta", "Magenta", None),
                opt("white", "White", None),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: true,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    // --- Launcher ---
    {
        let auto_value = "minimize".to_owned();
        let auto_reason = "Minimizing keeps this window out of the way until you exit".to_owned();
        let value = user_val("after_launch");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "after_launch".into(),
            group: "launcher".into(),
            label: "When the game starts".into(),
            help: Some("Sets what happens to this window after the game opens.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("minimize", "Minimize this window", None),
                opt("close", "Close this window", None),
                opt("stay", "Keep it open", None),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: false,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    {
        let auto_value = "full".to_owned();
        let auto_reason = if hw.cpu.threads > 0 {
            format!(
                "Uses all {} threads so shader setup finishes as fast as possible",
                hw.cpu.threads
            )
        } else {
            "Uses all available threads so shader setup finishes quickly".to_owned()
        };
        let value = user_val("shader_cpu_limit");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "shader_cpu_limit".into(),
            group: "launcher".into(),
            label: "Shader setup CPU usage".into(),
            help: Some(
                "Limits processor use while preparing shaders so other apps stay responsive."
                    .into(),
            ),
            kind: SettingKind::Choice,
            options: vec![
                opt("full", "Full", Some("Uses all CPU threads for the fastest finish.")),
                opt(
                    "balanced",
                    "Balanced",
                    Some("Uses half your CPU threads at lower priority so browsing stays smooth."),
                ),
                opt(
                    "low",
                    "Low",
                    Some("Uses a quarter of your CPU threads at low priority to keep your PC responsive."),
                ),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: false,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    {
        let auto_value = "off".to_owned();
        let auto_reason = String::new();
        let value = user_val("skip_intro");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "skip_intro".into(),
            group: "launcher".into(),
            label: "Skip intro videos".into(),
            help: Some("Jumps straight to the main menu on startup.".into()),
            kind: SettingKind::Toggle,
            options: Vec::new(),
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: false,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    {
        let auto_value = "0".to_owned();
        let auto_reason = "Keeps the screen clear until you press F9 in game".into();
        let value = user_val("perf_overlay");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "perf_overlay".into(),
            group: "launcher".into(),
            label: "In-game FPS overlay".into(),
            help: Some("Shows live frame rate, frame time, and VRAM stats at startup.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("0", "Off", None),
                opt("mini", "Compact", Some("Small corner counter for FPS and frame times.")),
                opt("1", "Detailed", Some("Full panel with VRAM, CPU, and GPU stats.")),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: false,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    {
        let auto_value = "en".to_owned();
        let auto_reason = "Matches your Windows display language automatically".into();
        let value = user_val("language");
        let effective = effective_of(&value, &auto_value);
        out.push(SettingDef {
            id: "language".into(),
            group: "launcher".into(),
            label: "In-game menu language".into(),
            help: Some("Sets the language used by Cesium's F10 menu and overlay.".into()),
            kind: SettingKind::Choice,
            options: vec![
                opt("en", "English", None),
                opt("de", "Deutsch", None),
                opt("es", "Espanol", None),
                opt("fr", "Francais", None),
                opt("it", "Italiano", None),
                opt("pl", "Polski", None),
                opt("pt-BR", "Portugues (Brasil)", None),
                opt("ru", "Russian", None),
                opt("tr", "Turkce", None),
                opt("zh-CN", "Chinese (Simplified)", None),
                opt("zh-TW", "Chinese (Traditional)", None),
            ],
            min: None,
            max: None,
            step: None,
            unit: None,
            advanced: true,
            auto_value,
            auto_reason,
            value,
            effective,
            disabled_reason: None,
            summary: false,
        });
    }

    out
}

/// Validates a `set_setting(id, value)` call against the current PC's `SettingDef`s.
pub fn validate_setting_value(hw: &Hardware, defs: &[SettingDef], id: &str, value: &str) -> Result<()> {
    let vendor = hw.gpu.as_ref().map_or(GpuVendor::Other, |g| g.vendor);
    let family = gpu_family(hw.gpu.as_ref());

    if id == "reflex" && vendor != GpuVendor::Nvidia {
        bail!("NVIDIA Reflex is only available on NVIDIA graphics cards.");
    }
    if id == "antilag2" && vendor != GpuVendor::Amd {
        bail!("AMD Anti-Lag 2 is only available on AMD graphics cards.");
    }

    let def = defs
        .iter()
        .find(|d| d.id == id)
        .ok_or_else(|| anyhow!("Unknown setting '{id}'."))?;

    if value == "auto" {
        return Ok(());
    }

    if let Some(reason) = &def.disabled_reason
        && !(def.kind == SettingKind::Toggle && value == "off")
    {
        bail!("{reason}");
    }

    match def.kind {
        SettingKind::Choice => {
            if id == "upscaler" && value == "dlss" && !is_rtx(family) {
                bail!("DLSS requires an NVIDIA RTX graphics card.");
            }
            if id == "frame_generator"
                && value == "dlss"
                && !matches!(family, GpuFamily::Rtx40 | GpuFamily::Rtx50)
            {
                bail!("DLSS frame generation requires an NVIDIA RTX 40 or RTX 50 graphics card.");
            }
            let mvfg_active = defs
                .iter()
                .find(|d| d.id == "frame_generator")
                .is_some_and(|d| d.effective == "mvfg");
            if id == "frame_generation"
                && matches!(value, "3x" | "4x")
                && family != GpuFamily::Rtx50
                && !mvfg_active
            {
                bail!("3x and 4x frame generation require an NVIDIA RTX 50 card or the MVFG frame generator.");
            }
            if def.options.iter().any(|o| o.value == value) {
                Ok(())
            } else {
                bail!("'{value}' is not a valid option for {}.", def.label)
            }
        }
        SettingKind::Toggle => {
            if matches!(value, "on" | "off") {
                Ok(())
            } else {
                bail!("Use on, off, or auto for {}.", def.label)
            }
        }
        SettingKind::Number => {
            let parsed = value.parse::<i64>().map_err(|_| {
                anyhow!("Enter a whole number for {}.", def.label)
            })?;
            let min = def.min.unwrap_or(i64::MIN);
            let max = def.max.unwrap_or(i64::MAX);
            if (min..=max).contains(&parsed) {
                Ok(())
            } else {
                bail!(
                    "Enter a number between {min} and {max} for {}.",
                    def.label
                )
            }
        }
    }
}

/// Builds rich, honest hardware and configuration diagnostics for `LauncherState::diagnostics`.
/// Every warning reflects a real performance or stability dependency in Cesium.
pub fn build_diagnostics(
    hw: &Hardware,
    defs: &[SettingDef],
    nv_heap: NvHeapStatus,
) -> Vec<DiagnosticNote> {
    let mut out = Vec::new();
    let profile = DeviceProfile::from_hardware(hw);
    let gpu_ref = hw.gpu.as_ref();
    let family = profile.family;
    let gpu = gpu_label(hw);
    let vram_mb = profile.vram_mb;
    let vram_gb = profile.vram_gb;
    let integrated = profile.integrated;
    let ram_gb = profile.ram_gb;

    let def_eff = |id: &str| -> Option<&str> {
        defs.iter().find(|d| d.id == id).map(|d| d.effective.as_str())
    };
    let def_val = |id: &str| -> Option<&str> {
        defs.iter().find(|d| d.id == id).map(|d| d.value.as_str())
    };

    let bios_rebar_steps = || -> Vec<String> {
        vec![
            "Restart your PC and press Del, F2, or F10 during boot to open BIOS or UEFI setup.".into(),
            "Open Advanced or PCI Subsystem Settings and turn on Above 4G Decoding.".into(),
            "Turn on Resizable BAR Support (often called Smart Access Memory or Re-Size BAR on AMD boards).".into(),
            "Make sure CSM (Compatibility Support Module) is disabled so Windows boots in UEFI mode.".into(),
            "Save and exit BIOS (usually F10), then reopen Cesium to confirm ReBAR is active.".into(),
        ]
    };

    let bios_xmp_steps = || -> Vec<String> {
        vec![
            "Restart your PC and press Del, F2, or F10 during boot to open BIOS or UEFI setup.".into(),
            "Look for XMP (Intel), DOCP (ASUS AMD), or EXPO (AMD DDR5) on the main screen or under Overclocking / Memory.".into(),
            "Select Profile 1 so your memory runs at its rated speed instead of the slow fallback clock.".into(),
            "Save and exit BIOS (usually F10). If the PC resets back to defaults, update your motherboard BIOS or try a slightly lower profile.".into(),
        ]
    };

    // 1. GPU compatibility & capability checks
    let gpu_unsupported =
        is_unsupported_family(family) || gpu_ref.is_some_and(|g| !g.dxr_tier_1_1);
    if gpu_unsupported {
        let msg = match family {
            GpuFamily::ArcA => {
                "Your Intel Arc A-series card lacks a Direct3D 12 feature this game needs, so it is unlikely to start.".to_owned()
            }
            GpuFamily::NvidiaOld | GpuFamily::AmdOther if vram_mb >= 3000 && !integrated => {
                format!("Your {gpu} lacks DirectX Raytracing Tier 1.1, which this game requires to run.")
            }
            GpuFamily::NvidiaOld | GpuFamily::AmdOther | GpuFamily::IntelOther => {
                format!("Your {gpu} is integrated graphics without the hardware features this game requires.")
            }
            GpuFamily::Unknown => {
                "Your graphics hardware does not meet the Direct3D 12 ray tracing and mesh shader requirements. Use an RTX 20, Radeon RX 6000, or Arc B-series card or newer.".to_owned()
            }
            _ => {
                format!("Your {gpu} did not report DirectX Raytracing Tier 1.1 support. Update your graphics driver or check that Windows is using your dedicated GPU.")
            }
        };
        out.push(DiagnosticNote {
            code: "gpu_unsupported".into(),
            severity: DiagnosticSeverity::Error,
            title: "Graphics card not supported".into(),
            message: msg,
            guide_title: None,
            steps: Vec::new(),
            action_id: None,
            action_label: None,
        });
    } else {
        if !integrated && profile.tier == VramTier::Small && vram_mb > 0 {
            out.push(DiagnosticNote {
                code: "low_vram".into(),
                severity: DiagnosticSeverity::Error,
                title: format!("Only {vram_gb} GB of video memory"),
                message: format!(
                    "Your {gpu} has {vram_gb} GB of video memory, well below the 8 GB needed to stream textures cleanly. Expect blurry textures, heavy stutter, or out-of-memory crashes."
                ),
                guide_title: None,
                steps: Vec::new(),
                action_id: None,
                action_label: None,
            });
        } else if integrated && profile.gpu_class == GpuClass::Entry {
            out.push(DiagnosticNote {
                code: "gpu_igpu_weak".into(),
                severity: DiagnosticSeverity::Warn,
                title: "Running on integrated graphics".into(),
                message: format!(
                    "Your {gpu} shares system memory with the processor. It can launch the game at low resolution, but expect low frame rates compared to a dedicated graphics card."
                ),
                guide_title: None,
                steps: Vec::new(),
                action_id: None,
                action_label: None,
            });
        }

        if family == GpuFamily::ArcB && !integrated {
            out.push(DiagnosticNote {
                code: "gpu_arc_b".into(),
                severity: DiagnosticSeverity::Info,
                title: "Intel Arc support is experimental".into(),
                message: format!(
                    "Support for your {gpu} is experimental. Keep your Intel graphics driver updated and check Tools if the game fails to start."
                ),
                guide_title: None,
                steps: Vec::new(),
                action_id: None,
                action_label: None,
            });
        }

        // NVIDIA shader memory heap check (prevents 0x887A0005 Device Removed)
        if gpu_ref.is_some_and(|g| g.vendor == GpuVendor::Nvidia) {
            let rec = recommended_nv_heap_mb(vram_mb);
            let below = match nv_heap {
                NvHeapStatus::Default => true,
                NvHeapStatus::Set(mb) => mb < rec,
                NvHeapStatus::Unknown => false,
            };
            if below {
                out.push(DiagnosticNote {
                    code: "nv_heap".into(),
                    severity: DiagnosticSeverity::Warn,
                    title: "NVIDIA shader memory is too low".into(),
                    message: format!(
                        "Your NVIDIA driver is still using a shader heap below {rec} MB. Raising it to {rec} MB prevents most graphics device-removed crashes."
                    ),
                    guide_title: None,
                    steps: Vec::new(),
                    action_id: Some("tool:nv_heap".into()),
                    action_label: Some(format!("Set to {rec} MB")),
                });
            }
        }

        // Resizable BAR check: Cesium uses D3D12 GPU_UPLOAD (ReBAR) staging buffers
        // in cesium-copyfeed and scratch buffers for faster CPU-to-GPU transfers.
        match hw.rebar {
            RebarStatus::Disabled => {
                let is_arc = family == GpuFamily::ArcB;
                out.push(DiagnosticNote {
                    code: "rebar_off".into(),
                    severity: if is_arc {
                        DiagnosticSeverity::Error
                    } else {
                        DiagnosticSeverity::Warn
                    },
                    title: if is_arc {
                        "Resizable BAR is off (critical on Intel Arc)".into()
                    } else {
                        "Resizable BAR is disabled in BIOS".into()
                    },
                    message: if is_arc {
                        format!(
                            "Your {gpu} is stuck on a 256 MB PCIe window. Cesium uses Resizable BAR for direct GPU staging uploads, and Intel Arc cards lose major frame rate and stability without it."
                        )
                    } else {
                        format!(
                            "Your {gpu} supports Resizable BAR, but it is turned off in BIOS. Cesium uses ReBAR GPU upload memory for faster CPU-to-GPU transfers and steadier frame pacing."
                        )
                    },
                    guide_title: Some("How to enable Resizable BAR in BIOS".into()),
                    steps: bios_rebar_steps(),
                    action_id: None,
                    action_label: None,
                });
            }
            RebarStatus::EnabledNoUploadHeap
                if gpu_ref.is_some_and(|g| g.vendor == GpuVendor::Nvidia && !g.integrated)
                    && def_eff("nvapi_cvv") != Some("on") =>
            {
                out.push(DiagnosticNote {
                    code: "rebar_cvv_tip".into(),
                    severity: DiagnosticSeverity::Info,
                    title: "Resizable BAR can be unlocked via NVAPI CVV".into(),
                    message: "Resizable BAR is enabled in BIOS, but this Windows version does not expose Direct3D 12 GPU upload heaps. Turning on NVAPI CPU-Visible VRAM lets Cesium use that faster VRAM upload path.".into(),
                    guide_title: None,
                    steps: Vec::new(),
                    action_id: Some("setting:nvapi_cvv:on".into()),
                    action_label: Some("Enable NVAPI CVV".into()),
                });
            }
            _ => {}
        }
    }

    // 2. CPU capability & core count checks (Cesium builds target x86-64-v3 / AVX2,
    // and Xbox Series consoles run 8 cores / 16 threads).
    if !hw.cpu.avx2 {
        out.push(DiagnosticNote {
            code: "cpu_no_avx2".into(),
            severity: DiagnosticSeverity::Error,
            title: "Processor lacks AVX2 support".into(),
            message: "Your processor does not support AVX2 instructions required by Cesium and modern Xbox Series code. The game will likely crash on startup or run far too slowly.".into(),
            guide_title: None,
            steps: Vec::new(),
            action_id: None,
            action_label: None,
        });
    } else if hw.cpu.threads > 0 && hw.cpu.threads <= 4 {
        out.push(DiagnosticNote {
            code: "cpu_very_weak".into(),
            severity: DiagnosticSeverity::Error,
            title: format!("Processor only has {} threads", hw.cpu.threads),
            message: format!(
                "Your CPU has {} threads, far below the 16-thread console processor this game targets. Expect heavy CPU bottlenecking, long shader builds, and frequent frame drops.",
                hw.cpu.threads
            ),
            guide_title: None,
            steps: Vec::new(),
            action_id: None,
            action_label: None,
        });
    } else if hw.cpu.threads > 0 && hw.cpu.threads <= 8 {
        out.push(DiagnosticNote {
            code: "few_threads".into(),
            severity: DiagnosticSeverity::Warn,
            title: format!("Processor has {} threads", hw.cpu.threads),
            message: format!(
                "Your processor has {} threads, so shader building and busy open-world scenes can run slower.",
                hw.cpu.threads
            ),
            guide_title: None,
            steps: Vec::new(),
            action_id: None,
            action_label: None,
        });
    }

    // 3. System memory capacity & SMBIOS memory config checks
    // (Cesium's x86-64 CPU execution, staging, and texture paging depend heavily on RAM capacity and bandwidth).
    if ram_gb > 0 && ram_gb <= 10 {
        out.push(DiagnosticNote {
            code: "very_low_ram".into(),
            severity: DiagnosticSeverity::Error,
            title: format!("Only {ram_gb} GB of system memory"),
            message: format!(
                "{ram_gb} GB of RAM is below what this game needs. Expect severe paging freezes or crashes unless you close everything else or upgrade to at least 16 GB (32 GB recommended)."
            ),
            guide_title: None,
            steps: Vec::new(),
            action_id: None,
            action_label: None,
        });
    } else if ram_gb > 0 && ram_gb <= 16 {
        out.push(DiagnosticNote {
            code: "low_ram".into(),
            severity: DiagnosticSeverity::Warn,
            title: format!("{ram_gb} GB of memory is tight"),
            message: format!(
                "{ram_gb} GB of memory leaves little room for Cesium and the game. Close your browser and background apps before playing, and keep a system-managed Windows page file on an SSD."
            ),
            guide_title: None,
            steps: Vec::new(),
            action_id: None,
            action_label: None,
        });
    }

    if let Some(mem) = &hw.memory {
        if matches!(mem.kind, MemoryKind::Ddr3 | MemoryKind::Lpddr3) {
            let speed_note = mem
                .configured_mts
                .map_or_else(String::new, |s| format!(" at {s} MT/s"));
            out.push(DiagnosticNote {
                code: "ram_ddr3".into(),
                severity: DiagnosticSeverity::Error,
                title: "Legacy DDR3 memory platform".into(),
                message: format!(
                    "This PC uses DDR3 memory{speed_note}. Older DDR3 platforms starve Cesium's CPU loop and texture streaming, causing heavy stutters and low frame rates even with a newer graphics card."
                ),
                guide_title: None,
                steps: Vec::new(),
                action_id: None,
                action_label: None,
            });
        } else {
            let mut flagged_speed = false;
            if let (Some(cfg_mts), Some(rated_mts)) = (mem.configured_mts, mem.rated_mts)
                && cfg_mts.saturating_add(200) < rated_mts
            {
                flagged_speed = true;
                let mem_gen = match mem.kind {
                    MemoryKind::Ddr4 => "DDR4",
                    MemoryKind::Ddr5 => "DDR5",
                    MemoryKind::Lpddr4 => "LPDDR4",
                    MemoryKind::Lpddr5 => "LPDDR5",
                    _ => "system",
                };
                out.push(DiagnosticNote {
                    code: "ram_xmp_off".into(),
                    severity: DiagnosticSeverity::Warn,
                    title: format!("Memory running below rated speed ({cfg_mts} vs {rated_mts} MT/s)"),
                    message: format!(
                        "Your {mem_gen} memory is running at {cfg_mts} MT/s instead of its rated {rated_mts} MT/s. Slow memory holds back CPU frame times in Cesium; turning on XMP, DOCP, or EXPO in BIOS is a free fix."
                    ),
                    guide_title: Some("How to enable XMP, DOCP, or EXPO in BIOS".into()),
                    steps: bios_xmp_steps(),
                    action_id: None,
                    action_label: None,
                });
            }

            if !flagged_speed && !mem.is_mobile {
                if mem.kind == MemoryKind::Ddr4
                    && let Some(cfg_mts) = mem.configured_mts
                    && cfg_mts <= 2666
                {
                    out.push(DiagnosticNote {
                        code: "ram_slow_ddr4".into(),
                        severity: DiagnosticSeverity::Warn,
                        title: format!("Slow DDR4 speed ({cfg_mts} MT/s)"),
                        message: format!(
                            "Your desktop DDR4 memory is running at {cfg_mts} MT/s, which bottlenecks CPU-heavy scenes and causes rougher 1% lows. If your kit is rated for 3200 or 3600 MT/s, enable XMP or DOCP in BIOS."
                        ),
                        guide_title: Some("How to check XMP or DOCP in BIOS".into()),
                        steps: bios_xmp_steps(),
                        action_id: None,
                        action_label: None,
                    });
                } else if mem.kind == MemoryKind::Ddr5
                    && let Some(cfg_mts) = mem.configured_mts
                    && cfg_mts <= 4800
                {
                    out.push(DiagnosticNote {
                        code: "ram_slow_ddr5".into(),
                        severity: DiagnosticSeverity::Info,
                        title: format!("DDR5 running at base {cfg_mts} MT/s"),
                        message: format!(
                            "Your desktop DDR5 memory is running at the {cfg_mts} MT/s fallback clock. If your kit is rated for 5600 or 6000 MT/s, enabling EXPO or XMP in BIOS improves CPU frame pacing."
                        ),
                        guide_title: Some("How to enable EXPO or XMP in BIOS".into()),
                        steps: bios_xmp_steps(),
                        action_id: None,
                        action_label: None,
                    });
                }
            }
        }

        if !mem.is_mobile && mem.populated_slots == 1 && mem.total_slots >= 2 && ram_gb >= 8 {
            out.push(DiagnosticNote {
                code: "ram_single_channel".into(),
                severity: DiagnosticSeverity::Warn,
                title: "Memory is running in single-channel mode".into(),
                message: format!(
                    "Only 1 of {} memory slots is populated. Single-channel RAM cuts memory bandwidth in half and causes noticeable frame rate drops and stutter in Cesium.",
                    mem.total_slots
                ),
                guide_title: None,
                steps: Vec::new(),
                action_id: None,
                action_label: None,
            });
        } else if mem.asymmetric_sizes || mem.mismatched_speeds {
            out.push(DiagnosticNote {
                code: "ram_asymmetric".into(),
                severity: DiagnosticSeverity::Info,
                title: "Mismatched memory sticks detected".into(),
                message: "Your memory sticks have mixed capacities or speeds, which forces the system to run part of memory slower or in flex mode.".into(),
                guide_title: None,
                steps: Vec::new(),
                action_id: None,
                action_label: None,
            });
        }
    }

    // 4. Storage checks (console asset streaming + ~75,000 pipeline cache files need an SSD)
    if hw.game_storage == StorageKind::Hdd {
        out.push(DiagnosticNote {
            code: "storage_hdd".into(),
            severity: DiagnosticSeverity::Error,
            title: "Game files are on a mechanical hard drive (HDD)".into(),
            message: "This game streams world geometry and textures for a console SSD. Running from a spinning hard drive causes long loads, missing textures, and heavy streaming pauses. Move the game folder to an SSD.".into(),
            guide_title: None,
            steps: Vec::new(),
            action_id: None,
            action_label: None,
        });
    } else if hw.cache_storage == StorageKind::Hdd {
        out.push(DiagnosticNote {
            code: "cache_hdd".into(),
            severity: DiagnosticSeverity::Warn,
            title: "Shader cache is on a mechanical hard drive (HDD)".into(),
            message: "Cesium reads tens of thousands of shader and pipeline files on startup. Installing Cesium on an SSD makes launch and shader setup much faster.".into(),
            guide_title: None,
            steps: Vec::new(),
            action_id: None,
            action_label: None,
        });
    }

    // 5. Windows HAGS check when DLSS Frame Generation is active on RTX 40/50
    if hw.hags_enabled == Some(false)
        && matches!(family, GpuFamily::Rtx40 | GpuFamily::Rtx50)
        && def_eff("frame_generation").is_some_and(|v| v != "off")
        && def_eff("frame_generator") == Some("dlss")
    {
        out.push(DiagnosticNote {
            code: "hags_off".into(),
            severity: DiagnosticSeverity::Warn,
            title: "Windows GPU scheduling (HAGS) is off".into(),
            message: "NVIDIA DLSS frame generation requires Hardware-Accelerated GPU Scheduling in Windows. Turn it on in Windows Settings, then restart your PC.".into(),
            guide_title: Some("How to enable HAGS in Windows".into()),
            steps: vec![
                "Open Windows Settings -> System -> Display -> Graphics.".into(),
                "Click Change default graphics settings (or Advanced graphics settings on Windows 11 24H2).".into(),
                "Turn on Hardware-accelerated GPU scheduling, then restart Windows.".into(),
            ],
            action_id: None,
            action_label: None,
        });
    }

    // 6. Battery throttling notice
    if hw.on_battery {
        out.push(DiagnosticNote {
            code: "on_battery".into(),
            severity: DiagnosticSeverity::Info,
            title: "Running on battery power".into(),
            message: "Laptop graphics cards throttle heavily when unplugged. Plug in your charger for full speed and uncapped frame rates.".into(),
            guide_title: None,
            steps: Vec::new(),
            action_id: None,
            action_label: None,
        });
    }

    // 7. Suboptimal manual setting overrides (honest guardrails without taking away control)
    if !gpu_unsupported {
        if def_val("console") == Some("series-x") && profile.tier <= VramTier::Gb8 {
            out.push(DiagnosticNote {
                code: "config_series_x_low_vram".into(),
                severity: DiagnosticSeverity::Warn,
                title: format!("Series X is too heavy for {vram_gb} GB VRAM"),
                message: format!(
                    "You manually selected Series X on your {vram_gb} GB {gpu}. That spills video memory and usually drops performance to single-digit FPS."
                ),
                guide_title: None,
                steps: Vec::new(),
                action_id: Some("setting:console:auto".into()),
                action_label: Some("Switch to Series S (Auto)".into()),
            });
        }

        if def_val("resolution") == Some("3840x2160") && profile.tier <= VramTier::Gb8 {
            out.push(DiagnosticNote {
                code: "config_4k_low_vram".into(),
                severity: DiagnosticSeverity::Warn,
                title: format!("4K resolution will overflow {vram_gb} GB VRAM"),
                message: format!(
                    "Rendering 3840 x 2160 on your {vram_gb} GB {gpu} exhausts video memory and causes heavy stutter. Drop back to Auto for steady frame times."
                ),
                guide_title: None,
                steps: Vec::new(),
                action_id: Some("setting:resolution:auto".into()),
                action_label: Some("Use Auto resolution".into()),
            });
        }

        if def_eff("frame_generation").is_some_and(|v| v != "off")
            && def_eff("upscaler") == Some("off")
        {
            out.push(DiagnosticNote {
                code: "config_fg_needs_upscaler".into(),
                severity: DiagnosticSeverity::Warn,
                title: "Frame generation requires an upscaler".into(),
                message: "Frame generation is turned on, but Upscaler is set to Off. Turn DLSS or FSR back on so generated frames can run.".into(),
                guide_title: None,
                steps: Vec::new(),
                action_id: Some("setting:upscaler:auto".into()),
                action_label: Some("Set Upscaler to Auto".into()),
            });
        }

        if def_val("texture_detail") == Some("full") && profile.tier <= VramTier::Gb6 {
            out.push(DiagnosticNote {
                code: "config_full_tex_low_vram".into(),
                severity: DiagnosticSeverity::Warn,
                title: format!("Full textures exceed {vram_gb} GB VRAM"),
                message: format!(
                    "Full texture detail on a {vram_gb} GB card causes constant texture eviction and stutter. Let Auto lower texture detail to keep frames smooth."
                ),
                guide_title: None,
                steps: Vec::new(),
                action_id: Some("setting:texture_detail:auto".into()),
                action_label: Some("Use Auto textures".into()),
            });
        }
    }

    out.sort_by_key(|n| match n.severity {
        DiagnosticSeverity::Error => 0u8,
        DiagnosticSeverity::Warn => 1u8,
        DiagnosticSeverity::Info => 2u8,
    });

    out
}

/// Builds hardware/system notes for `LauncherState::notes` (legacy flat list).
pub fn build_notes(hw: &Hardware, nv_heap: NvHeapStatus) -> Vec<Problem> {
    let mut notes = Vec::new();
    let gpu_ref = hw.gpu.as_ref();
    let family = gpu_family(gpu_ref);
    let gpu = gpu_label(hw);
    let vram_mb = gpu_ref.map_or(0, |g| g.vram_mb);
    let integrated = gpu_ref.is_some_and(|g| g.integrated);
    let ram_gb = rounded_gb_from_mb(hw.ram_mb);

    if is_unsupported_family(family) {
        let msg = match family {
            GpuFamily::ArcA => {
                "Your Intel Arc A-series card lacks a Direct3D 12 feature this game needs, so it is unlikely to start.".to_owned()
            }
            GpuFamily::NvidiaOld | GpuFamily::AmdOther if vram_mb >= 3000 && !integrated => {
                format!("Your {gpu} lacks hardware ray tracing, so this game is unlikely to start.")
            }
            GpuFamily::NvidiaOld | GpuFamily::AmdOther | GpuFamily::IntelOther => {
                format!("Your {gpu} is integrated graphics and is unlikely to run this game.")
            }
            GpuFamily::Unknown => {
                "Your graphics hardware is unlikely to run this game. Use a supported RTX, Radeon RX 6000 or newer, or Arc B-series card.".to_owned()
            }
            _ => unreachable!(),
        };
        notes.push(Problem {
            code: "gpu_unsupported".into(),
            message: msg,
        });
    } else {
        if family == GpuFamily::ArcB {
            notes.push(Problem {
                code: "gpu_arc_b".into(),
                message: format!("Support for your {gpu} is experimental. Check Tools if the game fails to start."),
            });
        }
        if gpu_ref.is_some_and(|g| g.vendor == GpuVendor::Nvidia) {
            let rec = recommended_nv_heap_mb(vram_mb);
            let below = match nv_heap {
                NvHeapStatus::Default => true,
                NvHeapStatus::Set(mb) => mb < rec,
                NvHeapStatus::Unknown => false,
            };
            if below {
                notes.push(Problem {
                    code: "nv_heap".into(),
                    message: format!(
                        "NVIDIA shader memory is below {rec} MB. Run NVIDIA shader memory in Tools to prevent device-removed crashes."
                    ),
                });
            }
        }
    }

    if ram_gb > 0 && ram_gb <= 16 {
        notes.push(Problem {
            code: "low_ram".into(),
            message: format!(
                "{ram_gb} GB of memory is tight. Close your browser and other apps before playing."
            ),
        });
    }

    if hw.cpu.threads > 0 && hw.cpu.threads <= 8 {
        notes.push(Problem {
            code: "few_threads".into(),
            message: format!(
                "Your processor has {} threads, so shader building and busy scenes can run slower.",
                hw.cpu.threads
            ),
        });
    }

    notes
}

// ------------------------------------------------ runtime file syncing ---

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TargetFile {
    Settings(&'static str),
    MenuStyle,
    Controls,
}

fn file_target(id: &str) -> Option<(TargetFile, &'static str)> {
    match id {
        "resolution" => Some((TargetFile::Settings("picture"), "resolution")),
        "hdr" => Some((TargetFile::Settings("picture"), "hdr")),
        "hdr_paper_white" => Some((TargetFile::Settings("picture"), "hdr_paper_white")),
        "hud_placement" => Some((TargetFile::Settings("picture"), "hud_placement")),
        "hud_scale" => Some((TargetFile::Settings("picture"), "hud_scale")),
        "frame_rate" => Some((TargetFile::Settings("picture"), "frame_rate")),
        "upscaler" => Some((TargetFile::Settings("picture"), "upscaler")),
        "upscaler_mode" => Some((TargetFile::Settings("picture"), "upscaler_mode")),
        "upscaler_sharpening" => Some((TargetFile::Settings("picture"), "upscaler_sharpening")),
        "frame_generation" => Some((TargetFile::Settings("picture"), "frame_generation")),
        "frame_generator" => Some((TargetFile::Settings("picture"), "frame_generator")),
        "texture_detail" => Some((TargetFile::Settings("picture"), "texture_detail")),
        "nvapi_cvv" => Some((TargetFile::Settings("picture"), "nvapi_cvv")),
        "fov_third_on_foot" => Some((TargetFile::Settings("picture"), "fov_third_on_foot")),
        "fov_third_vehicle" => Some((TargetFile::Settings("picture"), "fov_third_vehicle")),
        "first_person" => Some((TargetFile::Settings("picture"), "first_person")),
        "vignette" => Some((TargetFile::Settings("picture"), "vignette")),
        "film_grain" => Some((TargetFile::Settings("picture"), "film_grain")),
        "lens_flares" => Some((TargetFile::Settings("picture"), "lens_flares")),
        "motion_blur" => Some((TargetFile::Settings("picture"), "motion_blur")),
        "language" => Some((TargetFile::Settings("picture"), "language")),
        "global_illumination_quality" => Some((TargetFile::Settings("untested"), "global_illumination_quality")),
        "reflex" => Some((TargetFile::Settings("picture"), "reflex")),
        "antilag2" => Some((TargetFile::Settings("picture"), "antilag2")),
        "preload_threads" => Some((TargetFile::Settings("layer"), "preload_threads")),
        "display_mode" => Some((TargetFile::MenuStyle, "display_mode")),
        "console" => Some((TargetFile::MenuStyle, "console")),
        "stream_budget" => Some((TargetFile::MenuStyle, "stream_budget")),
        "card_budget" => Some((TargetFile::MenuStyle, "card_budget")),
        "controls" => Some((TargetFile::MenuStyle, "controls")),
        "prompts" => Some((TargetFile::MenuStyle, "prompts")),
        "ds_triggers" => Some((TargetFile::MenuStyle, "ds_triggers")),
        "ds_trigger_strength" => Some((TargetFile::MenuStyle, "ds_trigger_strength")),
        "ds_lightbar" => Some((TargetFile::MenuStyle, "ds_lightbar")),
        "mfg_unlocker" => Some((TargetFile::MenuStyle, "mfg_unlocker")),
        "perf_overlay" => Some((TargetFile::MenuStyle, "perf_overlay")),
        "sensitivity" => Some((TargetFile::Controls, "sensitivity")),
        "invert_y" => Some((TargetFile::Controls, "invert_y")),
        "keyboard_driving" => Some((TargetFile::Controls, "keyboard_driving")),
        "vehicle_auto_center" => Some((TargetFile::Controls, "vehicle_auto_center")),
        _ => None,
    }
}

/// Converts a setting's `(user_value, effective_value)` into the exact string
/// written to the runtime INI file.
fn to_file_value(
    id: &str,
    user_value: &str,
    effective: &str,
    profile: &DeviceProfile,
    effective_console: &str,
) -> String {
    match id {
        "frame_rate" => {
            if effective == "off" {
                "default".into()
            } else {
                effective.to_owned()
            }
        }
        "stream_budget" => {
            if user_value == "auto" {
                match profile.auto_stream_budget_override_mb(effective_console) {
                    Some(mb) => mb.to_string(),
                    None => "default".into(),
                }
            } else {
                effective.to_owned()
            }
        }
        "global_illumination_quality" => {
            if user_value == "auto" {
                if profile.family == GpuFamily::Rdna4 {
                    "high".into()
                } else {
                    "default".into()
                }
            } else {
                effective.to_owned()
            }
        }
        "frame_generator"
        | "card_budget"
        | "preload_threads"
        | "hdr_paper_white"
        | "hud_placement"
        | "hud_scale"
        | "upscaler_sharpening"
        | "fov_third_on_foot"
        | "fov_third_vehicle"
        | "nvapi_cvv"
        | "first_person"
        | "vignette"
        | "film_grain"
        | "lens_flares"
        | "motion_blur"
        | "language"
        | "ds_trigger_strength"
        | "ds_lightbar"
        | "perf_overlay" => {
            if user_value == "auto" {
                "default".into()
            } else {
                effective.to_owned()
            }
        }
        "mfg_unlocker" => {
            if user_value == "auto" {
                "default".into()
            } else if effective == "on" {
                "1".into()
            } else {
                "0".into()
            }
        }
        "sensitivity" => {
            if user_value == "auto" {
                "default".into()
            } else {
                effective.to_owned()
            }
        }
        "invert_y" => {
            if user_value == "auto" {
                "default".into()
            } else if effective == "on" {
                "1".into()
            } else {
                "0".into()
            }
        }
        "controls" | "prompts" => {
            if user_value == "auto" {
                "auto".into()
            } else {
                effective.to_owned()
            }
        }
        "ds_triggers" => {
            if user_value == "auto" {
                "auto".into()
            } else if effective == "on" {
                "1".into()
            } else {
                "0".into()
            }
        }
        "keyboard_driving" => if effective == "on" { "1" } else { "0" }.into(),
        "vehicle_auto_center" => match effective {
            "on" => "1",
            "delayed" => "auto",
            _ => "0",
        }
        .into(),
        _ => effective.to_owned(),
    }
}

/// Converts a value read from a runtime INI file into a launcher setting value.
fn from_file_value(id: &str, raw: &str, hw: &Hardware) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("default") {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    let family = gpu_family(hw.gpu.as_ref());

    match id {
        "display_mode" => match lower.as_str() {
            "borderless" | "fullscreen" | "borderless-fullscreen" => Some("borderless".into()),
            "windowed" => Some("windowed".into()),
            _ => None,
        },
        "resolution" => SUPPORTED_RESOLUTIONS
            .iter()
            .find(|&&(_, _, s, _)| s.eq_ignore_ascii_case(&lower))
            .map(|&(_, _, s, _)| s.to_owned()),
        "hdr"
        | "antilag2"
        | "keyboard_driving"
        | "nvapi_cvv"
        | "first_person"
        | "vignette"
        | "film_grain"
        | "lens_flares"
        | "motion_blur"
        | "invert_y"
        | "mfg_unlocker" => match lower.as_str() {
            "on" | "1" | "true" | "yes" => Some("on".into()),
            "off" | "0" | "false" | "no" => Some("off".into()),
            _ => None,
        },
        "hdr_paper_white" => match lower.as_str() {
            "100" | "150" | "203" | "250" | "300" | "400" => Some(lower),
            _ => None,
        },
        "hud_placement" => match lower.as_str() {
            "centered" | "screen edges" => Some(lower),
            _ => None,
        },
        "hud_scale" => match lower.as_str() {
            "75%" | "100%" | "125%" | "150%" => Some(lower),
            _ => None,
        },
        "upscaler_sharpening" => match lower.as_str() {
            "off" | "0" | "0.0" => Some("off".into()),
            "0.2" | "0.4" | "0.6" | "0.8" | "1" => Some(lower),
            "1.0" => Some("1".into()),
            _ => None,
        },
        "fov_third_on_foot" | "fov_third_vehicle" => match lower.as_str() {
            "80" | "85" | "90" | "95" | "100" | "110" => Some(lower),
            _ => None,
        },
        "sensitivity" => match lower.as_str() {
            "0.25" | "0.5" | "0.75" | "1" | "1.25" | "1.5" | "2" | "3" => Some(lower),
            "1.0" => Some("1".into()),
            "2.0" => Some("2".into()),
            "3.0" => Some("3".into()),
            _ => None,
        },
        "ds_trigger_strength" => match lower.as_str() {
            "strong" | "medium" | "weak" | "off" => Some(lower),
            _ => None,
        },
        "ds_lightbar" => match lower.as_str() {
            "dynamic" | "off" | "blue" | "red" | "amber" | "magenta" | "white" => Some(lower),
            _ => None,
        },
        "perf_overlay" => match lower.as_str() {
            "0" | "off" => Some("0".into()),
            "mini" => Some("mini".into()),
            "1" | "on" => Some("1".into()),
            _ => None,
        },
        "language" => match trimmed {
            "en" | "de" | "es" | "fr" | "it" | "pl" | "pt-BR" | "ru" | "tr" | "zh-CN"
            | "zh-TW" => Some(trimmed.to_owned()),
            _ => None,
        },
        "frame_rate" => match lower.as_str() {
            "30" | "40" | "60" => Some(lower),
            _ => None,
        },
        "console" => match lower.as_str() {
            "series-x" | "series-s" => Some(lower),
            _ => None,
        },
        "upscaler" => match lower.as_str() {
            "dlss" | "1" if is_rtx(family) => Some("dlss".into()),
            "fsr" | "2" => Some("fsr".into()),
            "off" | "0" => Some("off".into()),
            _ => None,
        },
        "upscaler_mode" => match lower.as_str() {
            "native" | "ultra quality" | "quality" | "balanced" | "performance"
            | "ultra performance" => Some(lower),
            _ => None,
        },
        "frame_generation" => match lower.as_str() {
            "off" | "0" => Some("off".into()),
            "2x" | "1" | "2" => Some("2x".into()),
            "3x" | "3" => Some("3x".into()),
            "4x" | "4" => Some("4x".into()),
            _ => None,
        },
        "frame_generator" => match lower.as_str() {
            "dlss" | "1" if matches!(family, GpuFamily::Rtx40 | GpuFamily::Rtx50) => Some("dlss".into()),
            "fsr" | "2" => Some("fsr".into()),
            "mvfg" | "3" => Some("mvfg".into()),
            _ => None,
        },
        "global_illumination_quality" => match lower.as_str() {
            "low" | "medium" | "high" | "ultra" => Some(lower),
            _ => None,
        },
        "texture_detail" => match lower.as_str() {
            "full" | "0" => Some("full".into()),
            "1 level down" | "1" => Some("1 level down".into()),
            "2 levels down" | "2" => Some("2 levels down".into()),
            _ => None,
        },
        "reflex" => match lower.as_str() {
            "off" | "on" | "boost" => Some(lower),
            _ => None,
        },
        "stream_budget" => trimmed
            .parse::<i64>()
            .ok()
            .filter(|n| (1024..=16384).contains(n))
            .map(|n| n.to_string()),
        "card_budget" => trimmed
            .parse::<i64>()
            .ok()
            .filter(|n| (2048..=32768).contains(n))
            .map(|n| n.to_string()),
        "preload_threads" => match lower.as_str() {
            "low" => Some("low".into()),
            "medium" | "med" => Some("medium".into()),
            "high" => Some("high".into()),
            "max" | "full" => Some("max".into()),
            _ => None,
        },
        "controls" => match lower.as_str() {
            "auto" => Some("auto".into()),
            "mnk" | "kbm" | "mouse" | "keyboard" => Some("mnk".into()),
            "pad" | "gamepad" | "controller" => Some("pad".into()),
            _ => None,
        },
        "prompts" => match lower.as_str() {
            "auto" => Some("auto".into()),
            "xbox" | "pad" => Some("xbox".into()),
            "playstation" | "ps" | "ps5" | "dualsense" => Some("playstation".into()),
            "keys" | "keycaps" | "keyboard" | "kb" | "mnk" | "kbm" => Some("keys".into()),
            _ => None,
        },
        "vehicle_auto_center" => match lower.as_str() {
            "1" | "on" => Some("on".into()),
            "auto" => Some("delayed".into()),
            "0" | "off" => Some("off".into()),
            _ => None,
        },
        "ds_triggers" => match lower.as_str() {
            "auto" => Some("auto".into()),
            "1" | "on" => Some("on".into()),
            "0" | "off" => Some("off".into()),
            _ => None,
        },
        _ => None,
    }
}

pub fn settings_ini_path(install_dir: &Path, title_id: &str) -> std::path::PathBuf {
    install_dir.join("data").join(title_id).join("settings.ini")
}

pub fn menu_style_ini_path(install_dir: &Path, title_id: &str) -> std::path::PathBuf {
    install_dir.join("data").join(title_id).join("menu_style.ini")
}

pub fn controls_ini_path(install_dir: &Path) -> std::path::PathBuf {
    install_dir.join("controls.ini")
}

/// Checks `settings.ini`, `menu_style.ini`, and `controls.ini` for keys whose
/// current value differs from `cfg.last_written`. Any non-empty, non-`default`
/// change made in F10 is adopted as the user's manual setting value.
/// Returns `true` if `cfg` was updated.
pub fn adopt_in_game_edits(
    install_dir: &Path,
    title_id: &str,
    hw: &Hardware,
    cfg: &mut LauncherConfig,
) -> bool {
    if cfg.last_written.is_empty() {
        return false;
    }
    let settings_ini = IniFile::load(&settings_ini_path(install_dir, title_id)).unwrap_or_default();
    let menu_ini = IniFile::load(&menu_style_ini_path(install_dir, title_id)).unwrap_or_default();
    let controls_ini = IniFile::load(&controls_ini_path(install_dir)).unwrap_or_default();

    let defs = build_settings(hw, cfg);
    let mut changed = false;

    for def in &defs {
        let Some((target, key)) = file_target(&def.id) else {
            continue;
        };
        let Some(prev) = cfg.last_written.get(&def.id).cloned() else {
            continue;
        };
        let current = match target {
            TargetFile::Settings(_) => settings_ini.get(key),
            TargetFile::MenuStyle => menu_ini.get(key),
            TargetFile::Controls => controls_ini.get(key),
        };
        let Some(raw) = current.map(str::trim) else {
            continue;
        };
        if raw.is_empty() || raw.eq_ignore_ascii_case("default") {
            continue;
        }
        if raw.eq_ignore_ascii_case(&prev) {
            continue;
        }
        if let Some(adopted) = from_file_value(&def.id, raw, hw) {
            if adopted == "auto" {
                cfg.settings.remove(&def.id);
            } else {
                cfg.settings.insert(def.id.clone(), adopted);
            }
            cfg.last_written.insert(def.id.clone(), raw.to_owned());
            changed = true;
        }
    }

    changed
}

/// Writes effective settings to `settings.ini`, `menu_style.ini`, and
/// `controls.ini` only where a file's current value differs, and updates
/// `cfg.last_written`. Also writes `recommend_prompt = never` once first run
/// is complete.
pub fn sync_to_files(
    install_dir: &Path,
    title_id: &str,
    hw: &Hardware,
    cfg: &mut LauncherConfig,
) -> Result<()> {
    let settings_path = settings_ini_path(install_dir, title_id);
    let menu_path = menu_style_ini_path(install_dir, title_id);
    let controls_path = controls_ini_path(install_dir);

    let mut settings_ini = IniFile::load(&settings_path)?;
    let mut menu_ini = IniFile::load(&menu_path)?;
    let mut controls_ini = IniFile::load(&controls_path)?;

    let profile = DeviceProfile::from_hardware(hw);
    let defs = build_settings(hw, cfg);
    let effective_console = defs
        .iter()
        .find(|d| d.id == "console")
        .map_or("series-x", |d| d.effective.as_str());

    for def in &defs {
        let Some((target, key)) = file_target(&def.id) else {
            continue;
        };
        let desired = to_file_value(&def.id, &def.value, &def.effective, &profile, effective_console);
        let (ini, section) = match target {
            TargetFile::Settings(sec) => (&mut settings_ini, Some(sec)),
            TargetFile::MenuStyle => (&mut menu_ini, None),
            TargetFile::Controls => (&mut controls_ini, None),
        };

        let current = ini.get(key);
        let already_matches = match current {
            Some(c) => c.eq_ignore_ascii_case(&desired),
            None => desired == "default",
        };
        if !already_matches {
            ini.set(key, &desired, section);
        }
        cfg.last_written.insert(def.id.clone(), desired);
    }

    if cfg.first_run_done {
        menu_ini.set("recommend_prompt", "never", None);
    }

    settings_ini.save_if_dirty(&settings_path)?;
    menu_ini.save_if_dirty(&menu_path)?;
    controls_ini.save_if_dirty(&controls_path)?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cesium_launcher_api::{Controllers, Cpu, Display, Gpu};

    #[allow(clippy::too_many_arguments)]
    fn make_hw(
        gpu_name: &str,
        vendor: GpuVendor,
        vram_mb: u64,
        integrated: bool,
        ram_mb: u64,
        threads: u32,
        dw: u32,
        dh: u32,
        hdr: bool,
        on_battery: bool,
    ) -> Hardware {
        Hardware {
            gpu: Some(Gpu {
                name: gpu_name.into(),
                vendor,
                vram_mb,
                integrated,
                driver_version: Some("566.36".into()),
                dxr_tier_1_1: true,
            }),
            cpu: Cpu {
                name: "Test CPU".into(),
                cores: (threads / 2).max(1),
                threads,
                avx2: true,
                avx512: false,
            },
            ram_mb,
            displays: vec![Display {
                name: "Monitor".into(),
                width: dw,
                height: dh,
                refresh_hz: 144,
                primary: true,
                hdr,
            }],
            controllers: Controllers::default(),
            on_battery,
            os: "Windows 11 (26100)".into(),
            memory: None,
            rebar: RebarStatus::Active,
            gpu_upload_heap: Some(true),
            game_storage: StorageKind::Ssd,
            cache_storage: StorageKind::Ssd,
            hags_enabled: Some(true),
            readiness: cesium_launcher_api::HardwareReadiness::Capable,
        }
    }

    fn get<'a>(defs: &'a [SettingDef], id: &str) -> &'a SettingDef {
        defs.iter().find(|d| d.id == id).unwrap_or_else(|| panic!("missing setting {id}"))
    }

    #[test]
    fn auto_rules_across_hardware_matrix() {
        let cfg = LauncherConfig::default();

        // 1. RTX 4060 8GB / 1080p -> Series S, 1080p, DLSS Balanced, 1 level down, FG off
        let hw = make_hw("NVIDIA GeForce RTX 4060", GpuVendor::Nvidia, 8188, false, 32768, 12, 1920, 1080, false, false);
        let s = build_settings(&hw, &cfg);
        assert_eq!(get(&s, "console").auto_value, "series-s");
        assert_eq!(get(&s, "resolution").auto_value, "1920x1080");
        assert_eq!(get(&s, "upscaler").auto_value, "dlss");
        assert_eq!(get(&s, "upscaler_mode").auto_value, "balanced");
        assert_eq!(get(&s, "texture_detail").auto_value, "1 level down");
        assert_eq!(get(&s, "frame_generation").auto_value, "off");
        assert!(s.iter().any(|d| d.id == "reflex"));
        assert!(!s.iter().any(|d| d.id == "antilag2"));
        assert!(get(&s, "console").auto_reason.contains("RTX 4060"));
        assert!(get(&s, "console").auto_reason.contains("8 GB"));

        // 2. RTX 4070 12GB / 1440p -> Series X with tuned 4500 MB stream budget, 1440p, DLSS Quality, Full textures, 2x FG
        let hw = make_hw("NVIDIA GeForce RTX 4070", GpuVendor::Nvidia, 12282, false, 32768, 16, 2560, 1440, false, false);
        let s = build_settings(&hw, &cfg);
        assert_eq!(get(&s, "console").auto_value, "series-x");
        assert_eq!(get(&s, "stream_budget").auto_value, "4500");
        assert_eq!(get(&s, "resolution").auto_value, "2560x1440");
        assert_eq!(get(&s, "upscaler").auto_value, "dlss");
        assert_eq!(get(&s, "upscaler_mode").auto_value, "quality");
        assert_eq!(get(&s, "texture_detail").auto_value, "full");
        assert_eq!(get(&s, "frame_generation").auto_value, "2x");
        assert_eq!(get(&s, "frame_generator").auto_value, "dlss");
        assert!(get(&s, "resolution").auto_reason.contains("2560 x 1440"));
        assert!(get(&s, "frame_generation").auto_reason.contains("RTX 4070"));
        // 3x/4x not enabled on RTX 4070 with default DLSS generator
        assert!(!get(&s, "frame_generation").options.iter().any(|o| o.value == "3x"));

        // 3. RTX 4090 24GB / 4K + HDR -> Series X, native 4K, DLSS Quality, Full textures, 2x FG, HDR on
        let hw = make_hw("NVIDIA GeForce RTX 4090", GpuVendor::Nvidia, 24564, false, 65536, 24, 3840, 2160, true, false);
        let s = build_settings(&hw, &cfg);
        assert_eq!(get(&s, "console").auto_value, "series-x");
        assert_eq!(get(&s, "resolution").auto_value, "3840x2160");
        assert_eq!(get(&s, "upscaler").auto_value, "dlss");
        assert_eq!(get(&s, "upscaler_mode").auto_value, "quality");
        assert_eq!(get(&s, "texture_detail").auto_value, "full");
        assert_eq!(get(&s, "frame_generation").auto_value, "2x");
        assert_eq!(get(&s, "hdr").auto_value, "on");
        assert!(get(&s, "hdr").disabled_reason.is_none());
        assert!(get(&s, "console").auto_reason.contains("24 GB"));

        // 3b. RTX 4090 24GB / 1440p -> Ultra quality upscaler
        let hw = make_hw("NVIDIA GeForce RTX 4090", GpuVendor::Nvidia, 24564, false, 65536, 24, 2560, 1440, false, false);
        let s = build_settings(&hw, &cfg);
        assert_eq!(get(&s, "resolution").auto_value, "2560x1440");
        assert_eq!(get(&s, "upscaler_mode").auto_value, "ultra quality");

        // 3c. RTX 4080 16GB (High) vs RTX 4060 Ti 16GB (Mid) on a 4K display
        let hw4080 = make_hw("NVIDIA GeForce RTX 4080", GpuVendor::Nvidia, 16376, false, 32768, 16, 3840, 2160, false, false);
        let s = build_settings(&hw4080, &cfg);
        assert_eq!(get(&s, "console").auto_value, "series-x");
        assert_eq!(get(&s, "resolution").auto_value, "3840x2160");
        assert_eq!(get(&s, "upscaler_mode").auto_value, "balanced");

        let hw4060ti16 = make_hw("NVIDIA GeForce RTX 4060 Ti", GpuVendor::Nvidia, 16376, false, 32768, 16, 3840, 2160, false, false);
        let s = build_settings(&hw4060ti16, &cfg);
        assert_eq!(get(&s, "console").auto_value, "series-x");
        assert_eq!(get(&s, "resolution").auto_value, "2560x1440");
        assert_eq!(get(&s, "upscaler_mode").auto_value, "quality");

        // 4. RX 7800 XT 16GB / 1440p -> Series X, FSR Quality, 2x FG, Anti-Lag 2 off while FG active
        let hw = make_hw("AMD Radeon RX 7800 XT", GpuVendor::Amd, 16368, false, 32768, 16, 2560, 1440, false, false);
        let s = build_settings(&hw, &cfg);
        assert_eq!(get(&s, "console").auto_value, "series-x");
        assert_eq!(get(&s, "resolution").auto_value, "2560x1440");
        assert_eq!(get(&s, "upscaler").auto_value, "fsr");
        assert!(!get(&s, "upscaler").options.iter().any(|o| o.value == "dlss"));
        assert_eq!(get(&s, "upscaler_mode").auto_value, "quality");
        assert_eq!(get(&s, "frame_generation").auto_value, "2x");
        assert_eq!(get(&s, "antilag2").auto_value, "off");
        assert!(!s.iter().any(|d| d.id == "reflex"));

        // Turning FG off on AMD re-enables Anti-Lag 2 auto
        let mut cfg_fg_off = LauncherConfig::default();
        cfg_fg_off.settings.insert("frame_generation".into(), "off".into());
        let s_off = build_settings(&hw, &cfg_fg_off);
        assert_eq!(get(&s_off, "antilag2").auto_value, "on");

        // 4b. RX 9070 XT 16GB (RDNA 4) / 4K -> Series X, 4K, FSR Balanced, GI guarded at High
        let hw9070 = make_hw("AMD Radeon RX 9070 XT", GpuVendor::Amd, 16300, false, 32768, 16, 3840, 2160, false, false);
        let s = build_settings(&hw9070, &cfg);
        assert_eq!(get(&s, "console").auto_value, "series-x");
        assert_eq!(get(&s, "resolution").auto_value, "3840x2160");
        assert_eq!(get(&s, "upscaler_mode").auto_value, "balanced");
        assert_eq!(get(&s, "global_illumination_quality").auto_value, "high");
        assert!(get(&s, "global_illumination_quality").auto_reason.contains("triangle artifacts"));

        // 5. RTX 3060 12GB / 1080p + 16GB RAM -> Series X + 4500 MB budget, no spammy no_native_fg note
        let hw = make_hw("NVIDIA GeForce RTX 3060", GpuVendor::Nvidia, 12288, false, 16384, 8, 1920, 1080, false, false);
        let s = build_settings(&hw, &cfg);
        assert_eq!(get(&s, "console").auto_value, "series-x");
        assert_eq!(get(&s, "stream_budget").auto_value, "4500");
        assert_eq!(get(&s, "resolution").auto_value, "1920x1080");
        assert_eq!(get(&s, "upscaler").auto_value, "dlss");
        assert_eq!(get(&s, "frame_generation").auto_value, "off");
        assert_eq!(get(&s, "preload_threads").auto_value, "low");
        let notes = build_notes(&hw, NvHeapStatus::Default);
        assert!(!notes.iter().any(|n| n.code == "no_native_fg"));
        assert!(notes.iter().any(|n| n.code == "low_ram"));
        assert!(notes.iter().any(|n| n.code == "few_threads"));
        assert!(notes.iter().any(|n| n.code == "nv_heap"));

        // 5b. RTX 3080 10GB: Series X at 1080p (with 2500 MB budget), Series S at 1440p
        let hw3080_1080 = make_hw("NVIDIA GeForce RTX 3080", GpuVendor::Nvidia, 10053, false, 32768, 16, 1920, 1080, false, false);
        let s = build_settings(&hw3080_1080, &cfg);
        assert_eq!(get(&s, "console").auto_value, "series-x");
        assert_eq!(get(&s, "stream_budget").auto_value, "2500");
        assert_eq!(get(&s, "texture_detail").auto_value, "full");

        let hw3080_1440 = make_hw("NVIDIA GeForce RTX 3080", GpuVendor::Nvidia, 10053, false, 32768, 16, 2560, 1440, false, false);
        let s = build_settings(&hw3080_1440, &cfg);
        assert_eq!(get(&s, "console").auto_value, "series-s");
        assert_eq!(get(&s, "resolution").auto_value, "2560x1440");
        assert_eq!(get(&s, "texture_detail").auto_value, "full");

        // 6. GTX 1080 (unsupported, no RT)
        let hw = make_hw("NVIDIA GeForce GTX 1080", GpuVendor::Nvidia, 8192, false, 16384, 8, 1920, 1080, false, false);
        let s = build_settings(&hw, &cfg);
        assert_eq!(get(&s, "upscaler").auto_value, "fsr");
        assert_eq!(get(&s, "frame_generation").auto_value, "off");
        let notes = build_notes(&hw, NvHeapStatus::Unknown);
        assert!(notes.iter().any(|n| n.code == "gpu_unsupported" && n.message.contains("ray tracing")));

        // 7. Arc A770 (unsupported)
        let hw = make_hw("Intel(R) Arc(TM) A770 Graphics", GpuVendor::Intel, 16384, false, 32768, 16, 2560, 1440, false, false);
        let s = build_settings(&hw, &cfg);
        assert_eq!(get(&s, "upscaler").auto_value, "fsr");
        let notes = build_notes(&hw, NvHeapStatus::Unknown);
        assert!(notes.iter().any(|n| n.code == "gpu_unsupported" && n.message.contains("Arc A-series")));

        // 8. Laptop on battery (12GB laptop on battery caps FPS to 30, keeps FG off, uses Performance)
        let hw = make_hw("NVIDIA GeForce RTX 4080 Laptop GPU", GpuVendor::Nvidia, 12282, false, 32768, 16, 3840, 2400, false, true);
        let s = build_settings(&hw, &cfg);
        assert_eq!(get(&s, "frame_rate").auto_value, "30");
        assert!(get(&s, "frame_rate").auto_reason.contains("battery"));
        assert_eq!(get(&s, "frame_generation").auto_value, "off");
        assert_eq!(get(&s, "upscaler_mode").auto_value, "performance");
        // 16:10 3840x2400 on 12 GB must cap to 2560x1440, never leak 3840x2160
        assert_eq!(get(&s, "resolution").auto_value, "2560x1440");

        // 9. RTX 5090 + 21:9 3440x1440 and 32:9 5120x1440 panels
        let hw = make_hw("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32768, false, 65536, 32, 3440, 1440, false, false);
        let s = build_settings(&hw, &cfg);
        assert_eq!(get(&s, "resolution").auto_value, "3440x1440");
        assert_eq!(get(&s, "upscaler_mode").auto_value, "ultra quality");
        assert!(get(&s, "frame_generation").options.iter().any(|o| o.value == "3x"));
        assert!(get(&s, "frame_generation").options.iter().any(|o| o.value == "4x"));

        let hw_32_9 = make_hw("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32768, false, 65536, 32, 5120, 1440, false, false);
        let s = build_settings(&hw_32_9, &cfg);
        assert_eq!(get(&s, "resolution").auto_value, "5120x1440");
        assert_eq!(get(&s, "upscaler_mode").auto_value, "quality");

        // 10. 6 GB card + 1366x768 display never exceeds display size and honors 2400 MB stream floor
        let hw = make_hw("NVIDIA GeForce RTX 2060", GpuVendor::Nvidia, 6144, false, 16384, 12, 1366, 768, false, false);
        let s = build_settings(&hw, &cfg);
        assert_eq!(get(&s, "console").auto_value, "series-s");
        assert_eq!(get(&s, "resolution").auto_value, "1280x720");
        assert_eq!(get(&s, "upscaler_mode").auto_value, "performance");
        assert_eq!(get(&s, "texture_detail").auto_value, "2 levels down");
        assert_eq!(get(&s, "frame_generation").auto_value, "off");
        assert_eq!(get(&s, "stream_budget").auto_value, "2400");

        // 11. RDNA 3 APU (780M) vs Strix Halo (8060S 16GB/64GB)
        let hw_780m = make_hw("AMD Radeon 780M Graphics", GpuVendor::Amd, 4096, true, 16384, 16, 1920, 1080, false, false);
        let s = build_settings(&hw_780m, &cfg);
        assert_eq!(get(&s, "console").auto_value, "series-s");
        assert_eq!(get(&s, "resolution").auto_value, "1664x936");
        assert_eq!(get(&s, "upscaler_mode").auto_value, "performance");
        assert_eq!(get(&s, "frame_generation").auto_value, "off");
        assert_eq!(get(&s, "preload_threads").auto_value, "low");

        let hw_8060s = make_hw("AMD Radeon 8060S Graphics", GpuVendor::Amd, 16384, true, 65536, 32, 2560, 1440, false, false);
        let s = build_settings(&hw_8060s, &cfg);
        assert_eq!(get(&s, "console").auto_value, "series-x");
        assert_eq!(get(&s, "resolution").auto_value, "2560x1440");
        assert_eq!(get(&s, "upscaler_mode").auto_value, "quality");
        assert_eq!(get(&s, "texture_detail").auto_value, "full");
    }

    #[test]
    fn sync_writes_device_specific_stream_budget_and_rdna4_gi_guard() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = LauncherConfig {
            first_run_done: true,
            ..Default::default()
        };

        // 12 GB RTX 4070 -> menu_style.ini gets console = series-x and stream_budget = 4500
        let hw12 = make_hw("NVIDIA GeForce RTX 4070", GpuVendor::Nvidia, 12282, false, 32768, 16, 2560, 1440, false, false);
        sync_to_files(tmp.path(), "1234ABCD", &hw12, &mut cfg).unwrap();
        let menu = IniFile::load(&menu_style_ini_path(tmp.path(), "1234ABCD")).unwrap();
        let settings = IniFile::load(&settings_ini_path(tmp.path(), "1234ABCD")).unwrap();
        assert_eq!(menu.get("console"), Some("series-x"));
        assert_eq!(menu.get("stream_budget"), Some("4500"));
        assert_eq!(settings.get("global_illumination_quality"), None);

        // Switching console manually to series-s drops stream_budget back to default
        cfg.settings.insert("console".into(), "series-s".into());
        sync_to_files(tmp.path(), "1234ABCD", &hw12, &mut cfg).unwrap();
        let menu = IniFile::load(&menu_style_ini_path(tmp.path(), "1234ABCD")).unwrap();
        assert_eq!(menu.get("console"), Some("series-s"));
        assert_eq!(menu.get("stream_budget"), Some("default"));

        // AMD RDNA 4 (RX 9070 XT) -> writes global_illumination_quality = high
        let tmp2 = tempfile::tempdir().unwrap();
        let mut cfg2 = LauncherConfig {
            first_run_done: true,
            ..Default::default()
        };
        let hw_rdna4 = make_hw("AMD Radeon RX 9070 XT", GpuVendor::Amd, 16300, false, 32768, 16, 2560, 1440, false, false);
        sync_to_files(tmp2.path(), "1234ABCD", &hw_rdna4, &mut cfg2).unwrap();
        let settings2 = IniFile::load(&settings_ini_path(tmp2.path(), "1234ABCD")).unwrap();
        let menu2 = IniFile::load(&menu_style_ini_path(tmp2.path(), "1234ABCD")).unwrap();
        assert_eq!(settings2.get("global_illumination_quality"), Some("high"));
        assert_eq!(menu2.get("console"), Some("series-x"));
        assert_eq!(menu2.get("stream_budget"), None);
    }

    #[test]
    fn mvfg_unlocks_multi_frame_generation_on_non_rtx50_cards() {
        let hw = make_hw("AMD Radeon RX 7800 XT", GpuVendor::Amd, 16368, false, 32768, 16, 2560, 1440, false, false);
        let mut cfg = LauncherConfig::default();
        let defs = build_settings(&hw, &cfg);
        assert!(validate_setting_value(&hw, &defs, "frame_generation", "3x").is_err());

        cfg.settings.insert("frame_generator".into(), "mvfg".into());
        let defs = build_settings(&hw, &cfg);
        assert!(get(&defs, "frame_generation").options.iter().any(|o| o.value == "3x"));
        assert!(validate_setting_value(&hw, &defs, "frame_generation", "3x").is_ok());
        assert!(validate_setting_value(&hw, &defs, "frame_generation", "4x").is_ok());
    }

    #[test]
    fn controllers_update_input_prompts_and_dualsense_auto_picks() {
        let cfg = LauncherConfig::default();

        // No controller
        let mut hw = make_hw("NVIDIA GeForce RTX 4070", GpuVendor::Nvidia, 12282, false, 32768, 16, 2560, 1440, false, false);
        let s = build_settings(&hw, &cfg);
        assert_eq!(get(&s, "controls").auto_value, "mnk");
        assert!(get(&s, "controls").auto_reason.contains("No controller"));
        assert_eq!(get(&s, "prompts").auto_value, "keys");
        assert_eq!(get(&s, "ds_triggers").auto_value, "off");

        // Xbox controller
        hw.controllers = Controllers { xbox: 1, playstation: 0 };
        let s = build_settings(&hw, &cfg);
        assert_eq!(get(&s, "controls").auto_value, "pad");
        assert!(get(&s, "controls").auto_reason.contains("Xbox"));
        assert_eq!(get(&s, "prompts").auto_value, "xbox");
        assert_eq!(get(&s, "ds_triggers").auto_value, "off");

        // PlayStation controller
        hw.controllers = Controllers { xbox: 0, playstation: 1 };
        let s = build_settings(&hw, &cfg);
        assert_eq!(get(&s, "controls").auto_value, "pad");
        assert!(get(&s, "controls").auto_reason.contains("PlayStation"));
        assert_eq!(get(&s, "prompts").auto_value, "playstation");
        assert_eq!(get(&s, "ds_triggers").auto_value, "on");
    }

    #[test]
    fn validates_setting_values_and_rejects_bad_inputs() {
        let cfg = LauncherConfig::default();
        let hw = make_hw("AMD Radeon RX 7800 XT", GpuVendor::Amd, 16368, false, 32768, 16, 2560, 1440, false, false);
        let defs = build_settings(&hw, &cfg);

        assert!(validate_setting_value(&hw, &defs, "unknown_id", "auto").is_err());
        assert!(validate_setting_value(&hw, &defs, "upscaler", "dlss").is_err());
        assert!(validate_setting_value(&hw, &defs, "upscaler", "fsr").is_ok());
        assert!(validate_setting_value(&hw, &defs, "frame_generation", "3x").is_err());
        assert!(validate_setting_value(&hw, &defs, "frame_generation", "2x").is_ok());
        assert!(validate_setting_value(&hw, &defs, "reflex", "on").is_err());
        assert!(validate_setting_value(&hw, &defs, "hdr", "on").is_err());
        assert!(validate_setting_value(&hw, &defs, "hdr", "off").is_ok());
        assert!(validate_setting_value(&hw, &defs, "card_budget", "500").is_err());
        assert!(validate_setting_value(&hw, &defs, "card_budget", "12288").is_ok());
        assert!(validate_setting_value(&hw, &defs, "skip_intro", "maybe").is_err());
        assert!(validate_setting_value(&hw, &defs, "skip_intro", "on").is_ok());
        assert!(validate_setting_value(&hw, &defs, "shader_cpu_limit", "balanced").is_ok());
        assert!(validate_setting_value(&hw, &defs, "shader_cpu_limit", "low").is_ok());
        assert!(validate_setting_value(&hw, &defs, "shader_cpu_limit", "turbo").is_err());
    }

    #[test]
    fn shader_prepare_jobs_scales_cleanly_across_thread_counts() {
        assert_eq!(shader_prepare_jobs("full", 16), 16);
        assert_eq!(shader_prepare_jobs("balanced", 16), 8);
        assert_eq!(shader_prepare_jobs("low", 16), 4);

        assert_eq!(shader_prepare_jobs("full", 6), 6);
        assert_eq!(shader_prepare_jobs("balanced", 6), 3);
        assert_eq!(shader_prepare_jobs("low", 6), 1);

        assert_eq!(shader_prepare_jobs("balanced", 1), 1);
        assert_eq!(shader_prepare_jobs("low", 1), 1);
        assert_eq!(shader_prepare_jobs("low", 0), 1);
    }

    #[test]
    fn f10_in_game_edits_are_adopted_while_preserving_auto_reason() {
        let tmp = tempfile::tempdir().unwrap();
        let hw = make_hw("NVIDIA GeForce RTX 4070", GpuVendor::Nvidia, 12282, false, 32768, 16, 2560, 1440, false, false);
        let mut cfg = LauncherConfig {
            first_run_done: true,
            ..Default::default()
        };

        // Initial sync writes effective values and recommend_prompt = never.
        sync_to_files(tmp.path(), "1234ABCD", &hw, &mut cfg).unwrap();
        let menu = IniFile::load(&menu_style_ini_path(tmp.path(), "1234ABCD")).unwrap();
        assert_eq!(menu.get("recommend_prompt"), Some("never"));
        assert_eq!(menu.get("controls"), Some("auto"));

        // Simulate user editing resolution and texture_detail inside F10.
        let spath = settings_ini_path(tmp.path(), "1234ABCD");
        let mut sini = IniFile::load(&spath).unwrap();
        sini.set("resolution", "1920x1080", Some("picture"));
        sini.set("texture_detail", "1 level down", Some("picture"));
        sini.save_if_dirty(&spath).unwrap();

        assert!(adopt_in_game_edits(tmp.path(), "1234ABCD", &hw, &mut cfg));
        let defs = build_settings(&hw, &cfg);
        let res = get(&defs, "resolution");
        assert_eq!(res.value, "1920x1080");
        assert_eq!(res.effective, "1920x1080");
        assert_eq!(res.auto_value, "2560x1440");
        assert!(res.auto_reason.contains("2560 x 1440"));

        let tex = get(&defs, "texture_detail");
        assert_eq!(tex.value, "1 level down");
        assert_eq!(tex.auto_value, "full");
    }

    #[test]
    fn writing_style_constraints_hold_for_all_settings_and_notes() {
        let cfg = LauncherConfig::default();
        let banned = ["!", "\u{2014}", "\u{2013}", "seamless", "optimal", "effortless", "unleash", "boost your", "sorry"];
        let machines = [
            make_hw("NVIDIA GeForce RTX 4070", GpuVendor::Nvidia, 12282, false, 16384, 8, 2560, 1440, false, false),
            make_hw("NVIDIA GeForce RTX 3080", GpuVendor::Nvidia, 10053, false, 32768, 16, 2560, 1440, false, false),
            make_hw("NVIDIA GeForce RTX 4090", GpuVendor::Nvidia, 24564, false, 65536, 24, 3840, 2160, true, false),
            make_hw("AMD Radeon RX 9070 XT", GpuVendor::Amd, 16300, false, 32768, 16, 3840, 2160, false, false),
            make_hw("NVIDIA GeForce RTX 4060 Laptop GPU", GpuVendor::Nvidia, 8188, false, 16384, 12, 1920, 1080, false, true),
            make_hw("AMD Radeon 780M Graphics", GpuVendor::Amd, 4096, true, 16384, 16, 1920, 1080, false, false),
        ];

        for hw in &machines {
            let defs = build_settings(hw, &cfg);
            let notes = build_notes(hw, NvHeapStatus::Default);
            for d in &defs {
                if let Some(help) = &d.help {
                    assert!(help.split_whitespace().count() < 15, "help too long for {}: {help}", d.id);
                }
                for text in [&d.label, &d.auto_reason]
                    .into_iter()
                    .chain(d.help.iter())
                    .chain(d.disabled_reason.iter())
                    .chain(d.options.iter().map(|o| &o.label))
                    .chain(d.options.iter().filter_map(|o| o.hint.as_ref()))
                {
                    let lower = text.to_ascii_lowercase();
                    for word in banned {
                        assert!(!lower.contains(word), "banned token '{word}' in setting {}: {text}", d.id);
                    }
                }
            }
            for n in &notes {
                let lower = n.message.to_ascii_lowercase();
                for word in banned {
                    assert!(!lower.contains(word), "banned token '{word}' in note {}: {}", n.code, n.message);
                }
            }
            let diags = build_diagnostics(hw, &defs, NvHeapStatus::Default);
            for d in &diags {
                for text in [&d.title, &d.message]
                    .into_iter()
                    .chain(d.guide_title.iter())
                    .chain(d.steps.iter())
                    .chain(d.action_label.iter())
                {
                    let lower = text.to_ascii_lowercase();
                    for word in banned {
                        assert!(!lower.contains(word), "banned token '{word}' in diagnostic {}: {text}", d.code);
                    }
                }
            }
        }
    }

    #[test]
    fn diagnostics_catch_rebar_slow_ram_ddr3_single_channel_hdd_and_shitbox_configs() {
        let cfg = LauncherConfig::default();

        // 1. ReBAR off + slow DDR4 2666 (XMP off vs 3600) + single-channel + HDD + HAGS off
        let mut hw = make_hw("NVIDIA GeForce RTX 4070", GpuVendor::Nvidia, 12282, false, 32768, 16, 2560, 1440, false, false);
        hw.rebar = RebarStatus::Disabled;
        hw.gpu_upload_heap = Some(false);
        hw.hags_enabled = Some(false);
        hw.game_storage = StorageKind::Hdd;
        hw.memory = Some(cesium_launcher_api::MemoryInfo {
            kind: MemoryKind::Ddr4,
            configured_mts: Some(2666),
            rated_mts: Some(3600),
            populated_slots: 1,
            total_slots: 4,
            is_mobile: false,
            asymmetric_sizes: false,
            mismatched_speeds: false,
        });
        let defs = build_settings(&hw, &cfg);
        let diags = build_diagnostics(&hw, &defs, NvHeapStatus::Set(2048));
        assert!(diags.iter().any(|d| d.code == "rebar_off" && !d.steps.is_empty()));
        assert!(diags.iter().any(|d| d.code == "ram_xmp_off" && !d.steps.is_empty()));
        assert!(diags.iter().any(|d| d.code == "ram_single_channel"));
        assert!(diags.iter().any(|d| d.code == "storage_hdd" && d.severity == DiagnosticSeverity::Error));
        assert!(diags.iter().any(|d| d.code == "hags_off" && !d.steps.is_empty()));

        // 2. Desktop DDR4 at 2666 MT/s even when SMBIOS reports rated == 2666 -> catches slow DDR4
        let mut hw_2666 = make_hw("AMD Radeon RX 7800 XT", GpuVendor::Amd, 16368, false, 32768, 16, 2560, 1440, false, false);
        hw_2666.memory = Some(cesium_launcher_api::MemoryInfo {
            kind: MemoryKind::Ddr4,
            configured_mts: Some(2666),
            rated_mts: Some(2666),
            populated_slots: 2,
            total_slots: 4,
            is_mobile: false,
            asymmetric_sizes: false,
            mismatched_speeds: false,
        });
        let defs_2666 = build_settings(&hw_2666, &cfg);
        let diags_2666 = build_diagnostics(&hw_2666, &defs_2666, NvHeapStatus::Unknown);
        assert!(diags_2666.iter().any(|d| d.code == "ram_slow_ddr4" && !d.steps.is_empty()));

        // 3. DDR3 + 8 GB RAM + 4 threads + 4 GB GPU + no AVX2 shitbox
        let mut shitbox = make_hw("NVIDIA GeForce RTX 3050 Laptop GPU", GpuVendor::Nvidia, 4096, false, 8192, 4, 1920, 1080, false, false);
        shitbox.cpu.avx2 = false;
        shitbox.memory = Some(cesium_launcher_api::MemoryInfo {
            kind: MemoryKind::Ddr3,
            configured_mts: Some(1600),
            rated_mts: Some(1600),
            populated_slots: 2,
            total_slots: 2,
            is_mobile: false,
            asymmetric_sizes: false,
            mismatched_speeds: false,
        });
        let defs_sb = build_settings(&shitbox, &cfg);
        let diags_sb = build_diagnostics(&shitbox, &defs_sb, NvHeapStatus::Default);
        assert!(diags_sb.iter().any(|d| d.code == "cpu_no_avx2" && d.severity == DiagnosticSeverity::Error));
        assert!(diags_sb.iter().any(|d| d.code == "very_low_ram" && d.severity == DiagnosticSeverity::Error));
        assert!(diags_sb.iter().any(|d| d.code == "low_vram" && d.severity == DiagnosticSeverity::Error));
        assert!(diags_sb.iter().any(|d| d.code == "ram_ddr3" && d.severity == DiagnosticSeverity::Error));

        // 4. ReBAR enabled in BIOS without D3D12 GPU_UPLOAD on NVIDIA -> offers CVV tip
        let mut hw_cvv = make_hw("NVIDIA GeForce RTX 3080", GpuVendor::Nvidia, 10053, false, 32768, 16, 1920, 1080, false, false);
        hw_cvv.rebar = RebarStatus::EnabledNoUploadHeap;
        hw_cvv.gpu_upload_heap = Some(false);
        let defs_cvv = build_settings(&hw_cvv, &cfg);
        let diags_cvv = build_diagnostics(&hw_cvv, &defs_cvv, NvHeapStatus::Set(2048));
        assert!(diags_cvv.iter().any(|d| d.code == "rebar_cvv_tip" && d.action_id.as_deref() == Some("setting:nvapi_cvv:on")));

        // 5. Suboptimal manual overrides (Series X + 4K on 8 GB GPU, FG with upscaler off)
        let hw8 = make_hw("NVIDIA GeForce RTX 4060", GpuVendor::Nvidia, 8188, false, 32768, 12, 1920, 1080, false, false);
        let mut bad_cfg = LauncherConfig::default();
        bad_cfg.settings.insert("console".into(), "series-x".into());
        bad_cfg.settings.insert("resolution".into(), "3840x2160".into());
        bad_cfg.settings.insert("upscaler".into(), "off".into());
        bad_cfg.settings.insert("frame_generation".into(), "2x".into());
        let defs_bad = build_settings(&hw8, &bad_cfg);
        let diags_bad = build_diagnostics(&hw8, &defs_bad, NvHeapStatus::Set(1024));
        assert!(diags_bad.iter().any(|d| d.code == "config_series_x_low_vram"));
        assert!(diags_bad.iter().any(|d| d.code == "config_4k_low_vram"));
        assert!(diags_bad.iter().any(|d| d.code == "config_fg_needs_upscaler"));
    }
}
