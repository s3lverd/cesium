//! Hardware detection, SMBIOS memory inspection, Resizable BAR / D3D12
//! capability probing, storage-type detection, and GPU classification.
//!
//! On Windows, queries DXGI, dynamic D3D12 feature support (DXR Tier 1.1 and
//! GPU upload heaps), CfgMgr32 PCIe Large Memory Range (Resizable BAR),
//! SMBIOS Type 17 (memory generation, speed, channels), storage seek penalty
//! (SSD vs HDD), GDI, Registry, SystemInformation, Power, XInput, Raw Input,
//! and `RtlGetVersion`.
//! On non-Windows hosts, returns a fixed development machine so the UI can be
//! built and tested on macOS/Linux.

use std::path::Path;

#[cfg(not(windows))]
use cesium_launcher_api::Cpu;
use cesium_launcher_api::{
    Controllers, Display, Gpu, GpuVendor, Hardware, HardwareReadiness, MemoryInfo, MemoryKind,
    RebarStatus, StorageKind,
};

/// GPU architecture family, matching `crates/cesium-hle/src/settings/recommend.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuFamily {
    Rtx20,
    Rtx30,
    Rtx40,
    Rtx50,
    /// GTX or other non-RT NVIDIA card.
    NvidiaOld,
    Rdna2,
    Rdna3,
    Rdna4,
    /// Pre-RDNA 2 AMD card or AMD iGPU.
    AmdOther,
    ArcB,
    ArcA,
    IntelOther,
    Unknown,
}

/// Video memory tier in MiB, split finely enough to distinguish 10 GB, 12 GB,
/// 16 GB, and 20+ GB cards instead of collapsing them together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum VramTier {
    /// Under 5.5 GB (`0..5500` MiB).
    Small,
    /// 6 GB (`5500..7000` MiB).
    Gb6,
    /// 8 GB (`7000..9000` MiB).
    Gb8,
    /// 10 GB (`9000..11000` MiB, e.g. RTX 3080 10 GB, RX 6700 10 GB, Arc B570).
    Gb10,
    /// 11-12 GB (`11000..14500` MiB, e.g. RTX 2080 Ti, 3060 12 GB, 3080 Ti, 4070, 5070, RX 6700 XT, 7700 XT, Arc B580).
    Gb12,
    /// 16 GB (`14500..19500` MiB, e.g. RTX 4060 Ti 16 GB, 4070 Ti SUPER, 4080, 5070 Ti, 5080, RX 7800 XT, 9070 XT).
    Gb16,
    /// 20 GB+ (`>= 19500` MiB, e.g. RTX 3090, 4090, 5090, RX 7900 XT, 7900 XTX).
    Gb20Plus,
}

/// Relative GPU compute class inferred from the model name, family, and form
/// factor so cards with the same VRAM (for example RTX 4060 Ti 16 GB vs
/// RTX 4080 16 GB, or laptop vs desktop chips) get tailored defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum GpuClass {
    Entry,
    Mid,
    High,
    Flagship,
}

/// Derived per-device characteristics used by auto-tuning rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceProfile {
    pub vendor: GpuVendor,
    pub family: GpuFamily,
    pub vram_mb: u64,
    pub vram_gb: u64,
    pub tier: VramTier,
    pub gpu_class: GpuClass,
    pub integrated: bool,
    pub is_laptop: bool,
    pub ram_gb: u64,
    pub low_ram: bool,
    pub display_width: u32,
    pub display_height: u32,
    pub refresh_hz: u32,
    pub on_battery: bool,
}

fn number_after(upper_name: &str, tag: &str) -> Option<u32> {
    let rest = &upper_name[upper_name.find(tag)? + tag.len()..];
    let digits: String = rest
        .trim_start()
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse().ok()
}

fn has_word(upper_name: &str, word: &str) -> bool {
    upper_name
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|w| w == word)
}

/// Returns true for AMD RDNA 2 APUs with hardware ray tracing (680M, Van Gogh / Steam Deck).
pub fn is_rdna2_apu_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    has_word(&upper, "680M") || upper.contains("VAN GOGH")
}

/// Returns true for AMD RDNA 3 / 3.5 APUs that have DXR Tier 1.1 and mesh
/// shader support (740M/760M/780M, 840M/860M/880M/890M, and Strix Halo 8040S/8050S/8060S).
pub fn is_rdna3_apu_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    [
        "740M", "760M", "780M", "840M", "860M", "880M", "890M", "8040S", "8050S", "8060S",
    ]
    .iter()
    .any(|tok| has_word(&upper, tok))
}

/// Returns true for Intel Xe2 / Arc Lunar Lake & Arrow Lake integrated GPUs (130V, 140V, 140T).
pub fn is_intel_xe2_igpu_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    upper.contains("ARC")
        && ["130V", "140V", "140T", "130T"]
            .iter()
            .any(|tok| has_word(&upper, tok))
}

/// Returns true when the GPU model name indicates a mobile / laptop variant.
pub fn is_laptop_gpu(gpu: Option<&Gpu>) -> bool {
    let Some(gpu) = gpu else {
        return false;
    };
    let upper = gpu.name.to_ascii_uppercase();
    if upper.contains("LAPTOP")
        || upper.contains("MOBILE")
        || upper.contains("MAX-Q")
        || is_rdna2_apu_name(&upper)
        || ["740M", "760M", "780M", "840M", "860M", "880M", "890M"]
            .iter()
            .any(|tok| has_word(&upper, tok))
        || is_intel_xe2_igpu_name(&upper)
    {
        return true;
    }
    if gpu.vendor == GpuVendor::Amd {
        return upper.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| {
            w.len() == 5
                && w[..4].chars().all(|c| c.is_ascii_digit())
                && matches!(w.as_bytes()[4], b'M' | b'S')
                && !w.starts_with("80")
        });
    }
    false
}

pub fn gpu_family(gpu: Option<&Gpu>) -> GpuFamily {
    let Some(gpu) = gpu else {
        return GpuFamily::Unknown;
    };
    let name = gpu.name.to_ascii_uppercase();
    match gpu.vendor {
        GpuVendor::Nvidia => {
            let ada = has_word(&name, "ADA");
            let blackwell = has_word(&name, "BLACKWELL");
            match number_after(&name, "RTX") {
                _ if blackwell => GpuFamily::Rtx50,
                _ if ada => GpuFamily::Rtx40,
                Some(n) if (5000..6000).contains(&n) && !name.contains("QUADRO") => GpuFamily::Rtx50,
                Some(n) if (4000..5000).contains(&n) && !name.contains("QUADRO") => GpuFamily::Rtx40,
                Some(n) if (3000..4000).contains(&n) => GpuFamily::Rtx30,
                Some(n) if (2000..3000).contains(&n) => GpuFamily::Rtx20,
                _ if name.contains("RTX") => GpuFamily::Rtx30,
                _ => GpuFamily::NvidiaOld,
            }
        }
        GpuVendor::Amd => {
            let pro_w = number_after(&name, "PRO W");
            match number_after(&name, "RX").or(pro_w) {
                Some(n) if n >= 9000 => GpuFamily::Rdna4,
                Some(n) if n >= 7000 => GpuFamily::Rdna3,
                Some(n) if n >= 6000 => GpuFamily::Rdna2,
                _ if is_rdna3_apu_name(&name) => GpuFamily::Rdna3,
                _ if is_rdna2_apu_name(&name) => GpuFamily::Rdna2,
                _ => GpuFamily::AmdOther,
            }
        }
        GpuVendor::Intel => match name.find("ARC").map(|i| &name[i..]) {
            Some(arc)
                if arc.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| {
                    w.len() >= 3
                        && w.starts_with('B')
                        && w[1..].chars().all(|c| c.is_ascii_digit())
                        && w[1..].parse::<u32>().is_ok_and(|n| n >= 50)
                }) =>
            {
                GpuFamily::ArcB
            }
            Some(_) if is_intel_xe2_igpu_name(&name) => GpuFamily::ArcB,
            Some(arc)
                if arc
                    .split(|c: char| !c.is_ascii_alphanumeric())
                    .any(|w| w.len() >= 4 && w.starts_with('A') && w[1..4].chars().all(|c| c.is_ascii_digit())) =>
            {
                GpuFamily::ArcA
            }
            _ => GpuFamily::IntelOther,
        },
        GpuVendor::Other => GpuFamily::Unknown,
    }
}

/// True when the GPU is a discrete card whose hardware natively supports PCIe
/// Resizable BAR / Smart Access Memory (RTX 30/40/50, RX 6000/7000/9000, Arc B).
/// Excludes integrated GPUs and RTX 20 Turing (which lacks official stock ReBAR).
#[cfg_attr(not(windows), allow(dead_code))]
pub fn supports_rebar(gpu: Option<&Gpu>) -> bool {
    let Some(gpu) = gpu else {
        return false;
    };
    if gpu.integrated
        || is_rdna3_apu_name(&gpu.name)
        || is_rdna2_apu_name(&gpu.name)
        || is_intel_xe2_igpu_name(&gpu.name)
    {
        return false;
    }
    matches!(
        gpu_family(Some(gpu)),
        GpuFamily::Rtx30
            | GpuFamily::Rtx40
            | GpuFamily::Rtx50
            | GpuFamily::Rdna2
            | GpuFamily::Rdna3
            | GpuFamily::Rdna4
            | GpuFamily::ArcB
    )
}

pub const fn vram_tier(vram_mb: u64) -> VramTier {
    match vram_mb {
        0..5500 => VramTier::Small,
        5500..7000 => VramTier::Gb6,
        7000..9000 => VramTier::Gb8,
        9000..11000 => VramTier::Gb10,
        11000..14500 => VramTier::Gb12,
        14500..19500 => VramTier::Gb16,
        _ => VramTier::Gb20Plus,
    }
}

/// Classifies a GPU's relative compute performance tier from its model name,
/// family, VRAM, and desktop vs laptop form factor.
pub fn gpu_class(gpu: Option<&Gpu>) -> GpuClass {
    let Some(gpu) = gpu else {
        return GpuClass::Entry;
    };
    let name = gpu.name.to_ascii_uppercase();
    let family = gpu_family(Some(gpu));
    let tier = vram_tier(gpu.vram_mb);
    let laptop = is_laptop_gpu(Some(gpu));

    if gpu.integrated {
        if has_word(&name, "8060S") || has_word(&name, "8050S") {
            return GpuClass::Mid;
        }
        return GpuClass::Entry;
    }

    let step_down_for_laptop = |c: GpuClass| -> GpuClass {
        if !laptop {
            return c;
        }
        match c {
            GpuClass::Flagship => GpuClass::High,
            GpuClass::High => GpuClass::Mid,
            GpuClass::Mid | GpuClass::Entry => GpuClass::Entry,
        }
    };

    match gpu.vendor {
        GpuVendor::Nvidia => {
            let ti = has_word(&name, "TI");
            let super_ = has_word(&name, "SUPER");
            if let Some(n) = number_after(&name, "RTX") {
                let model = n % 100;
                let base = match family {
                    GpuFamily::Rtx50 => match model {
                        90.. => GpuClass::Flagship,
                        80..90 => GpuClass::High,
                        70..80 if ti => GpuClass::High,
                        70..80 => GpuClass::Mid,
                        60..70 if ti => GpuClass::Mid,
                        _ => GpuClass::Entry,
                    },
                    GpuFamily::Rtx40 => match model {
                        90.. => GpuClass::Flagship,
                        80..90 => GpuClass::High,
                        70..80 if ti || super_ => GpuClass::High,
                        70..80 => GpuClass::Mid,
                        60..70 if ti => GpuClass::Mid,
                        _ => GpuClass::Entry,
                    },
                    GpuFamily::Rtx30 => match model {
                        90.. => GpuClass::Flagship,
                        80..90 => GpuClass::High,
                        60..80 if ti || model >= 70 => GpuClass::Mid,
                        _ => GpuClass::Entry,
                    },
                    GpuFamily::Rtx20 => match model {
                        80.. if ti => GpuClass::High,
                        70..90 => GpuClass::Mid,
                        _ => GpuClass::Entry,
                    },
                    _ => GpuClass::Entry,
                };
                return step_down_for_laptop(base);
            }
            if tier >= VramTier::Gb20Plus {
                step_down_for_laptop(GpuClass::High)
            } else if tier >= VramTier::Gb12 {
                step_down_for_laptop(GpuClass::Mid)
            } else {
                GpuClass::Entry
            }
        }
        GpuVendor::Amd => {
            if let Some(n) = number_after(&name, "RX") {
                let base = match family {
                    GpuFamily::Rdna4 => {
                        if n >= 9070 {
                            GpuClass::High
                        } else {
                            GpuClass::Mid
                        }
                    }
                    GpuFamily::Rdna3 => match n {
                        7900.. if has_word(&name, "XTX") || (has_word(&name, "XT") && !has_word(&name, "GRE")) => {
                            GpuClass::Flagship
                        }
                        7800.. => GpuClass::High,
                        7700..7800 => GpuClass::Mid,
                        _ => GpuClass::Entry,
                    },
                    GpuFamily::Rdna2 => match n {
                        6800.. => GpuClass::High,
                        6700..6800 => GpuClass::Mid,
                        _ => GpuClass::Entry,
                    },
                    _ => GpuClass::Entry,
                };
                return step_down_for_laptop(base);
            }
            if has_word(&name, "8060S") || has_word(&name, "8050S") {
                return GpuClass::Mid;
            }
            GpuClass::Entry
        }
        GpuVendor::Intel => {
            if family == GpuFamily::ArcB && has_word(&name, "B580") {
                GpuClass::Mid
            } else {
                GpuClass::Entry
            }
        }
        GpuVendor::Other => GpuClass::Entry,
    }
}

impl DeviceProfile {
    pub fn from_hardware(hw: &Hardware) -> Self {
        let gpu = hw.gpu.as_ref();
        let vendor = gpu.map_or(GpuVendor::Other, |g| g.vendor);
        let family = gpu_family(gpu);
        let vram_mb = gpu.map_or(0, |g| g.vram_mb);
        let vram_gb = rounded_gb_from_mb(vram_mb);
        let tier = vram_tier(vram_mb);
        let gpu_class = gpu_class(gpu);
        let integrated = gpu.is_some_and(|g| {
            g.integrated
                || is_rdna3_apu_name(&g.name)
                || is_rdna2_apu_name(&g.name)
                || is_intel_xe2_igpu_name(&g.name)
        });
        let is_laptop = is_laptop_gpu(gpu) || hw.on_battery;
        let ram_gb = rounded_gb_from_mb(hw.ram_mb);
        let low_ram = ram_gb > 0 && ram_gb <= 16;
        let (display_width, display_height, refresh_hz) =
            primary_display(hw).map_or((1920, 1080, 60), |d| (d.width, d.height, d.refresh_hz));

        Self {
            vendor,
            family,
            vram_mb,
            vram_gb,
            tier,
            gpu_class,
            integrated,
            is_laptop,
            ram_gb,
            low_ram,
            display_width,
            display_height,
            refresh_hz,
            on_battery: hw.on_battery,
        }
    }

    /// True when the GPU has enough dedicated memory and compute headroom for
    /// Xbox Series X out of the box.
    ///
    /// - 16 GB+ discrete cards (and high-memory RDNA 3.5 APUs like 8060S with
    ///   >= 16 GB allocated VRAM and >= 32 GB RAM) run Series X at its full pool.
    /// - 11-12 GB discrete cards run Series X paired with a 4500 MB stream
    ///   budget so the title's 6000 MB pool fits VRAM without triggering
    ///   multi-second streaming-pause refusals during travel.
    /// - 10 GB discrete cards run Series X on 1080p displays with > 16 GB RAM
    ///   paired with a 2500 MB stream budget; on 1440p+ or tight RAM they use
    ///   Series S to preserve resolution and full textures.
    /// - 8 GB and under (or low-power integrated GPUs) always use Series S.
    pub fn prefers_series_x(&self) -> bool {
        if self.vram_mb == 0 {
            return false;
        }
        if self.integrated {
            return self.tier >= VramTier::Gb16
                && self.gpu_class >= GpuClass::Mid
                && !self.low_ram;
        }
        match self.tier {
            VramTier::Gb20Plus | VramTier::Gb16 | VramTier::Gb12 => true,
            VramTier::Gb10 => {
                !self.low_ram && self.display_width <= 1920 && self.display_height <= 1080
            }
            VramTier::Gb8 | VramTier::Gb6 | VramTier::Small => false,
        }
    }

    /// Returns an explicit stream budget in MB that the launcher should write
    /// when `stream_budget` is on Auto for `effective_console`, or `None` when
    /// `default` (Cesium's own automatic pager sizing) should be written.
    pub fn auto_stream_budget_override_mb(&self, effective_console: &str) -> Option<u32> {
        if effective_console != "series-x" || self.integrated {
            return None;
        }
        match self.tier {
            VramTier::Gb12 => Some(4500),
            VramTier::Gb10 => Some(2500),
            _ => None,
        }
    }
}

/// Rounded GiB label for display in human-readable explanations ("12 GB").
pub const fn rounded_gb_from_mb(mb: u64) -> u64 {
    (mb + 512) / 1024
}

pub const fn is_rtx(family: GpuFamily) -> bool {
    matches!(
        family,
        GpuFamily::Rtx20 | GpuFamily::Rtx30 | GpuFamily::Rtx40 | GpuFamily::Rtx50
    )
}

pub const fn is_unsupported_family(family: GpuFamily) -> bool {
    matches!(
        family,
        GpuFamily::NvidiaOld
            | GpuFamily::AmdOther
            | GpuFamily::ArcA
            | GpuFamily::IntelOther
            | GpuFamily::Unknown
    )
}

/// Primary display from `hw.displays`, or the first display if none is marked primary.
pub fn primary_display(hw: &Hardware) -> Option<&Display> {
    hw.displays
        .iter()
        .find(|d| d.primary)
        .or_else(|| hw.displays.first())
}

/// Parses raw SMBIOS table bytes (after the 8-byte `RawSMBIOSData` header) for
/// Type 17 (Memory Device) records: DDR generation, configured and rated MT/s,
/// slot counts, mobile form factor, and asymmetric / mismatched sticks.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn parse_smbios_memory(data: &[u8]) -> Option<MemoryInfo> {
    let mut i = 0usize;
    let mut total_slots = 0u32;
    let mut populated_slots = 0u32;
    let mut kind = MemoryKind::Unknown;
    let mut min_configured: Option<u32> = None;
    let mut max_configured: Option<u32> = None;
    let mut max_rated: Option<u32> = None;
    let mut first_size_mb: Option<u64> = None;
    let mut asymmetric_sizes = false;
    let mut is_mobile = false;

    while i + 4 <= data.len() {
        let rec_type = data[i];
        let len = data[i + 1] as usize;
        if len < 4 || i + len > data.len() {
            break;
        }
        // SMBIOS Type 17: Memory Device
        // 0x09: Form Factor (0x0D = SODIMM, 0x0F = Chip/soldered)
        // 0x0C: Size (u16; 0 = empty, 0xFFFF = unknown, 0x7FFF = extended at 0x1C u32 MB)
        // 0x12: Memory Type (0x18=DDR3, 0x1A=DDR4, 0x1D=LPDDR3, 0x1E=LPDDR4, 0x22=DDR5, 0x23=LPDDR5)
        // 0x15: Speed (rated MT/s, u16; 0xFFFF = extended at 0x54 u32)
        // 0x20: Configured Memory Speed (MT/s, u16, SMBIOS 2.7+; 0xFFFF = extended at 0x58 u32)
        if rec_type == 17 && len >= 0x17 {
            total_slots += 1;
            let form_factor = data[i + 0x09];
            let raw_size = u16::from_le_bytes([data[i + 0x0C], data[i + 0x0D]]);
            let size_mb: Option<u64> = if raw_size == 0 || raw_size == 0xFFFF {
                None
            } else if raw_size == 0x7FFF && len >= 0x20 {
                let ext = u32::from_le_bytes([
                    data[i + 0x1C],
                    data[i + 0x1D],
                    data[i + 0x1E],
                    data[i + 0x1F],
                ]) & 0x7FFF_FFFF;
                (ext > 0).then_some(u64::from(ext))
            } else if raw_size & 0x8000 != 0 {
                let kb = u64::from(raw_size & 0x7FFF);
                Some((kb / 1024).max(1))
            } else {
                Some(u64::from(raw_size))
            };

            if let Some(mb) = size_mb {
                populated_slots += 1;
                if matches!(form_factor, 0x0D | 0x0F) {
                    is_mobile = true;
                }
                match first_size_mb {
                    None => first_size_mb = Some(mb),
                    Some(prev) if prev != mb => asymmetric_sizes = true,
                    _ => {}
                }

                let raw_type = data[i + 0x12];
                let detected_kind = match raw_type {
                    0x18 => MemoryKind::Ddr3,
                    0x1D => {
                        is_mobile = true;
                        MemoryKind::Lpddr3
                    }
                    0x1A => MemoryKind::Ddr4,
                    0x1E => {
                        is_mobile = true;
                        MemoryKind::Lpddr4
                    }
                    0x22 => MemoryKind::Ddr5,
                    0x23 => {
                        is_mobile = true;
                        MemoryKind::Lpddr5
                    }
                    _ => MemoryKind::Unknown,
                };
                if kind == MemoryKind::Unknown && detected_kind != MemoryKind::Unknown {
                    kind = detected_kind;
                }

                let raw_rated = u16::from_le_bytes([data[i + 0x15], data[i + 0x16]]);
                let rated = if raw_rated == 0xFFFF && len >= 0x58 {
                    u32::from_le_bytes([
                        data[i + 0x54],
                        data[i + 0x55],
                        data[i + 0x56],
                        data[i + 0x57],
                    ])
                } else if raw_rated == 0xFFFF {
                    0
                } else {
                    u32::from(raw_rated)
                };
                if (600..=20000).contains(&rated) {
                    max_rated = Some(max_rated.map_or(rated, |prev| prev.max(rated)));
                }

                if len >= 0x22 {
                    let raw_cfg = u16::from_le_bytes([data[i + 0x20], data[i + 0x21]]);
                    let cfg_mts = if raw_cfg == 0xFFFF && len >= 0x5C {
                        u32::from_le_bytes([
                            data[i + 0x58],
                            data[i + 0x59],
                            data[i + 0x5A],
                            data[i + 0x5B],
                        ])
                    } else if raw_cfg == 0xFFFF {
                        0
                    } else {
                        u32::from(raw_cfg)
                    };
                    if (600..=20000).contains(&cfg_mts) {
                        min_configured =
                            Some(min_configured.map_or(cfg_mts, |prev| prev.min(cfg_mts)));
                        max_configured =
                            Some(max_configured.map_or(cfg_mts, |prev| prev.max(cfg_mts)));
                    }
                }
            }
        }

        // Advance past formatted area + double-NUL string terminator.
        let mut j = i + len;
        let mut terminated = false;
        while j + 1 < data.len() {
            if data[j] == 0 && data[j + 1] == 0 {
                j += 2;
                terminated = true;
                break;
            }
            j += 1;
        }
        if !terminated {
            break;
        }
        i = j;
    }

    if populated_slots == 0 {
        return None;
    }

    let mismatched_speeds = match (min_configured, max_configured) {
        (Some(lo), Some(hi)) => hi.saturating_sub(lo) >= 200,
        _ => false,
    };

    Some(MemoryInfo {
        kind,
        configured_mts: min_configured,
        rated_mts: max_rated,
        populated_slots,
        total_slots: total_slots.max(populated_slots),
        is_mobile,
        asymmetric_sizes,
        mismatched_speeds,
    })
}

/// Computes an honest overall readiness rating for the detected hardware.
pub fn compute_readiness(hw: &Hardware) -> HardwareReadiness {
    let profile = DeviceProfile::from_hardware(hw);
    let gpu = hw.gpu.as_ref();
    let dxr_ok = gpu.is_some_and(|g| g.dxr_tier_1_1);
    if is_unsupported_family(profile.family) || !dxr_ok || !hw.cpu.avx2 {
        return HardwareReadiness::Unsupported;
    }

    let ram_gb = profile.ram_gb;
    let is_ddr3 = hw
        .memory
        .as_ref()
        .is_some_and(|m| matches!(m.kind, MemoryKind::Ddr3 | MemoryKind::Lpddr3));
    let very_low_ram = ram_gb > 0 && ram_gb <= 10;
    let very_low_vram = !profile.integrated && profile.tier == VramTier::Small;
    let very_weak_cpu = hw.cpu.threads > 0 && hw.cpu.threads <= 4;
    let arc_no_rebar = profile.family == GpuFamily::ArcB && hw.rebar == RebarStatus::Disabled;
    let on_hdd = hw.game_storage == StorageKind::Hdd;

    if is_ddr3 || very_low_ram || very_low_vram || very_weak_cpu || arc_no_rebar || on_hdd {
        return HardwareReadiness::Suboptimal;
    }

    let ram_xmp_off = hw.memory.as_ref().is_some_and(|m| {
        matches!(
            (m.configured_mts, m.rated_mts),
            (Some(cfg), Some(rated)) if cfg.saturating_add(200) < rated
        )
    });
    let slow_ddr4 = hw.memory.as_ref().is_some_and(|m| {
        m.kind == MemoryKind::Ddr4 && !m.is_mobile && m.configured_mts.is_some_and(|s| s <= 2666)
    });
    let single_channel = hw.memory.as_ref().is_some_and(|m| {
        !m.is_mobile && m.populated_slots == 1 && m.total_slots >= 2 && ram_gb >= 8
    });
    let rebar_off = hw.rebar == RebarStatus::Disabled;
    let tight_ram = ram_gb > 0 && ram_gb <= 16;
    let few_threads = hw.cpu.threads > 0 && hw.cpu.threads <= 8;
    let small_vram = profile.tier <= VramTier::Gb8 || profile.integrated;

    if small_vram
        || tight_ram
        || few_threads
        || ram_xmp_off
        || slow_ddr4
        || single_channel
        || rebar_off
        || hw.cache_storage == StorageKind::Hdd
    {
        return HardwareReadiness::Tight;
    }

    if (profile.tier >= VramTier::Gb16
        || (profile.tier >= VramTier::Gb12 && profile.gpu_class >= GpuClass::Mid))
        && !profile.integrated
        && ram_gb >= 24
        && hw.cpu.threads >= 12
    {
        return HardwareReadiness::Strong;
    }

    HardwareReadiness::Capable
}

/// Detects whether `path` resides on an SSD or mechanical spinning HDD.
pub fn detect_storage_kind(path: &Path) -> StorageKind {
    #[cfg(windows)]
    {
        win::detect_storage_kind(path)
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        StorageKind::Ssd
    }
}

/// Full hardware detection (GPU, CPU, RAM, SMBIOS memory, ReBAR/D3D12,
/// displays, controllers, power, OS, HAGS).
pub fn detect() -> Hardware {
    #[cfg(windows)]
    {
        let mut hw = win::detect_all();
        hw.readiness = compute_readiness(&hw);
        hw
    }
    #[cfg(not(windows))]
    {
        let mut hw = dev_machine();
        hw.readiness = compute_readiness(&hw);
        hw
    }
}

/// Fast controller-only detection, called on every `state()`.
pub fn detect_controllers() -> Controllers {
    #[cfg(windows)]
    {
        win::detect_controllers()
    }
    #[cfg(not(windows))]
    {
        Controllers {
            xbox: 0,
            playstation: 0,
        }
    }
}

#[cfg(not(windows))]
fn dev_machine() -> Hardware {
    Hardware {
        gpu: Some(Gpu {
            name: "NVIDIA GeForce RTX 4070".into(),
            vendor: GpuVendor::Nvidia,
            vram_mb: 12282,
            integrated: false,
            driver_version: Some("566.36".into()),
            dxr_tier_1_1: true,
        }),
        cpu: Cpu {
            name: "AMD Ryzen 7 7800X3D".into(),
            cores: 8,
            threads: 16,
            avx2: true,
            avx512: true,
        },
        ram_mb: 32768,
        displays: vec![Display {
            name: "Primary display".into(),
            width: 2560,
            height: 1440,
            refresh_hz: 165,
            primary: true,
            hdr: false,
        }],
        controllers: Controllers {
            xbox: 0,
            playstation: 0,
        },
        on_battery: false,
        os: "Windows 11 (26100)".into(),
        memory: Some(MemoryInfo {
            kind: MemoryKind::Ddr5,
            configured_mts: Some(6000),
            rated_mts: Some(6000),
            populated_slots: 2,
            total_slots: 4,
            is_mobile: false,
            asymmetric_sizes: false,
            mismatched_speeds: false,
        }),
        rebar: RebarStatus::Active,
        gpu_upload_heap: Some(true),
        game_storage: StorageKind::Ssd,
        cache_storage: StorageKind::Ssd,
        hags_enabled: Some(true),
        readiness: HardwareReadiness::Strong,
    }
}

#[cfg(windows)]
mod win {
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::path::Path;

    use cesium_launcher_api::{
        Controllers, Cpu, Display, Gpu, GpuVendor, Hardware, HardwareReadiness, MemoryInfo,
        RebarStatus, StorageKind,
    };
    use windows::Win32::Devices::DeviceAndDriverInstallation::{
        ALLOC_LOG_CONF, CM_Free_Log_Conf_Handle, CM_Free_Res_Des_Handle,
        CM_GETIDLIST_FILTER_CLASS, CM_GETIDLIST_FILTER_PRESENT, CM_Get_Device_ID_List_SizeW,
        CM_Get_Device_ID_ListW, CM_Get_First_Log_Conf, CM_Get_Next_Res_Des,
        CM_Get_Res_Des_Data, CM_Get_Res_Des_Data_Size, CM_Locate_DevNodeW,
        CM_LOCATE_DEVNODE_NORMAL, CR_SUCCESS, MEM_LARGE_RESOURCE, MEM_RESOURCE, ResType_Mem,
        ResType_MemLarge,
    };
    use windows::Win32::Foundation::{CloseHandle, ERROR_SUCCESS};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS5, D3D12_FEATURE_D3D12_OPTIONS16,
        D3D12_FEATURE_DATA_D3D12_OPTIONS5, D3D12_FEATURE_DATA_D3D12_OPTIONS16,
        D3D12_RAYTRACING_TIER_1_1, ID3D12Device,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, DXGI_ADAPTER_DESC1, DXGI_ADAPTER_FLAG_REMOTE,
        DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IDXGIAdapter1,
        IDXGIDevice, IDXGIFactory1, IDXGIFactory6, IDXGIOutput6,
    };
    use windows::Win32::Graphics::Gdi::{
        DEVMODEW, DISPLAY_DEVICEW, ENUM_CURRENT_SETTINGS, EnumDisplayDevicesW, EnumDisplaySettingsW,
    };
    use windows::Win32::Storage::FileSystem::{
        CreateFileW, FILE_SHARE_READ, FILE_SHARE_WRITE, GetVolumePathNameW, OPEN_EXISTING,
    };
    use windows::Win32::System::IO::DeviceIoControl;
    use windows::Win32::System::Ioctl::{
        DEVICE_SEEK_PENALTY_DESCRIPTOR, IOCTL_STORAGE_QUERY_PROPERTY, PropertyStandardQuery,
        STORAGE_PROPERTY_QUERY, StorageDeviceSeekPenaltyProperty,
    };
    use windows::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    use windows::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
    use windows::Win32::System::Registry::{
        HKEY, HKEY_LOCAL_MACHINE, KEY_READ, REG_DWORD, REG_SZ, REG_VALUE_TYPE, RegCloseKey,
        RegOpenKeyExW, RegQueryValueExW,
    };
    use windows::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, GlobalMemoryStatusEx, MEMORYSTATUSEX,
        RelationProcessorCore, SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };
    use windows::Win32::UI::Input::XboxController::{XINPUT_STATE, XInputGetState};
    use windows::Win32::UI::Input::{
        GetRawInputDeviceInfoW, GetRawInputDeviceList, RAWINPUTDEVICELIST, RID_DEVICE_INFO,
        RIDI_DEVICEINFO, RIDI_DEVICENAME, RIM_TYPEHID,
    };
    use windows::core::{GUID, HRESULT, Interface, PCSTR, PCWSTR, w};

    const DISPLAY_DEVICE_ATTACHED_TO_DESKTOP: u32 = 0x0000_0001;
    const DISPLAY_DEVICE_PRIMARY_DEVICE: u32 = 0x0000_0004;
    const BAR_THRESHOLD_BYTES: u64 = 256 * 1024 * 1024;

    pub fn detect_all() -> Hardware {
        let (gpu, hdr_map, dxgi_fallback, gpu_upload_heap, rebar) = detect_gpu_and_hdr();
        let displays = detect_displays(&hdr_map, dxgi_fallback);
        Hardware {
            gpu,
            cpu: detect_cpu(),
            ram_mb: detect_ram_mb(),
            displays,
            controllers: detect_controllers(),
            on_battery: detect_on_battery(),
            os: detect_os(),
            memory: detect_memory_info(),
            rebar,
            gpu_upload_heap,
            game_storage: StorageKind::Unknown,
            cache_storage: StorageKind::Unknown,
            hags_enabled: detect_hags_enabled(),
            readiness: HardwareReadiness::Capable,
        }
    }

    fn vendor_of(id: u32) -> GpuVendor {
        match id {
            0x10DE => GpuVendor::Nvidia,
            0x1002 | 0x1022 => GpuVendor::Amd,
            0x8086 => GpuVendor::Intel,
            _ => GpuVendor::Other,
        }
    }

    fn utf16_z(slice: &[u16]) -> String {
        let end = slice.iter().position(|&c| c == 0).unwrap_or(slice.len());
        String::from_utf16_lossy(&slice[..end]).trim().to_owned()
    }

    fn probe_d3d12_features(adapter: &IDXGIAdapter1) -> (Option<bool>, Option<bool>) {
        type D3D12CreateDeviceFn = unsafe extern "system" fn(
            *mut c_void,
            i32,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT;

        unsafe {
            let Ok(dll) = LoadLibraryExW(w!("d3d12.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32)
            else {
                return (None, None);
            };
            let Some(sym) =
                GetProcAddress(dll, PCSTR::from_raw(c"D3D12CreateDevice".as_ptr().cast()))
            else {
                return (None, None);
            };
            let create_device: D3D12CreateDeviceFn = std::mem::transmute(sym);
            let mut raw_dev: *mut c_void = std::ptr::null_mut();
            let hr = create_device(
                adapter.as_raw(),
                D3D_FEATURE_LEVEL_12_0.0,
                &ID3D12Device::IID,
                &mut raw_dev,
            );
            if hr.is_err() || raw_dev.is_null() {
                return (None, None);
            }
            let device = ID3D12Device::from_raw(raw_dev);

            let mut opt5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
            let dxr_1_1 = if device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS5,
                    (&raw mut opt5).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS5>() as u32,
                )
                .is_ok()
            {
                Some(opt5.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0)
            } else {
                None
            };

            let mut opt16 = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            let gpu_upload = if device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS16,
                    (&raw mut opt16).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS16>() as u32,
                )
                .is_ok()
            {
                Some(opt16.GPUUploadHeapSupported.as_bool())
            } else {
                None
            };

            (dxr_1_1, gpu_upload)
        }
    }

    fn detect_large_bar_via_cfgmgr(vendor_id: u32, device_id: u32) -> Option<bool> {
        let display_class = w!("{4d36e968-e325-11ce-bfc1-08002be10318}");
        let flags = CM_GETIDLIST_FILTER_CLASS | CM_GETIDLIST_FILTER_PRESENT;
        let mut list_len = 0u32;
        if unsafe { CM_Get_Device_ID_List_SizeW(&mut list_len, display_class, flags) } != CR_SUCCESS
            || list_len == 0
        {
            return None;
        }
        let mut buf = vec![0u16; list_len as usize];
        if unsafe { CM_Get_Device_ID_ListW(display_class, &mut buf, flags) } != CR_SUCCESS {
            return None;
        }

        let needle = format!("PCI\\VEN_{vendor_id:04X}&DEV_{device_id:04X}");
        let mut matched_any = false;
        let mut found_large = false;

        let mut start = 0usize;
        while start < buf.len() && buf[start] != 0 {
            let end = buf[start..]
                .iter()
                .position(|&c| c == 0)
                .map_or(buf.len(), |p| start + p);
            let slice = &buf[start..end];
            let id_str = String::from_utf16_lossy(slice);
            if id_str.to_ascii_uppercase().starts_with(&needle) {
                matched_any = true;
                let mut dev_inst = 0u32;
                let mut wide_id = slice.to_vec();
                wide_id.push(0);
                if unsafe {
                    CM_Locate_DevNodeW(
                        &mut dev_inst,
                        PCWSTR(wide_id.as_ptr()),
                        CM_LOCATE_DEVNODE_NORMAL,
                    )
                } == CR_SUCCESS
                {
                    let mut log_conf = 0usize;
                    if unsafe {
                        CM_Get_First_Log_Conf(Some(&mut log_conf), dev_inst, ALLOC_LOG_CONF)
                    } == CR_SUCCESS
                    {
                        for res_type in [ResType_MemLarge, ResType_Mem] {
                            let mut cur = log_conf;
                            let mut first = true;
                            loop {
                                let mut next_res = 0usize;
                                let cr = unsafe {
                                    CM_Get_Next_Res_Des(&mut next_res, cur, res_type, None, 0)
                                };
                                if !first {
                                    let _ = unsafe { CM_Free_Res_Des_Handle(cur) };
                                }
                                if cr != CR_SUCCESS {
                                    break;
                                }
                                first = false;
                                cur = next_res;

                                let mut data_size = 0u32;
                                if unsafe { CM_Get_Res_Des_Data_Size(&mut data_size, cur, 0) }
                                    == CR_SUCCESS
                                    && data_size > 0
                                {
                                    let mut data = vec![0u8; data_size as usize];
                                    if unsafe {
                                        CM_Get_Res_Des_Data(
                                            cur,
                                            data.as_mut_ptr().cast(),
                                            data_size,
                                            0,
                                        )
                                    } == CR_SUCCESS
                                    {
                                        let span = if res_type == ResType_MemLarge
                                            && data.len() >= size_of::<MEM_LARGE_RESOURCE>()
                                        {
                                            let r = unsafe {
                                                std::ptr::read_unaligned(
                                                    data.as_ptr() as *const MEM_LARGE_RESOURCE
                                                )
                                            };
                                            r.MEM_LARGE_Header
                                                .MLD_Alloc_End
                                                .saturating_sub(r.MEM_LARGE_Header.MLD_Alloc_Base)
                                                .saturating_add(1)
                                        } else if res_type == ResType_Mem
                                            && data.len() >= size_of::<MEM_RESOURCE>()
                                        {
                                            let r = unsafe {
                                                std::ptr::read_unaligned(
                                                    data.as_ptr() as *const MEM_RESOURCE
                                                )
                                            };
                                            r.MEM_Header
                                                .MD_Alloc_End
                                                .saturating_sub(r.MEM_Header.MD_Alloc_Base)
                                                .saturating_add(1)
                                        } else {
                                            0
                                        };
                                        if span > BAR_THRESHOLD_BYTES {
                                            found_large = true;
                                        }
                                    }
                                }
                            }
                            if !first {
                                let _ = unsafe { CM_Free_Res_Des_Handle(cur) };
                            }
                        }
                        let _ = unsafe { CM_Free_Log_Conf_Handle(log_conf) };
                    }
                }
            }
            start = end + 1;
        }

        matched_any.then_some(found_large)
    }

    fn detect_memory_info() -> Option<MemoryInfo> {
        const RSMB: u32 = u32::from_be_bytes(*b"RSMB");
        unsafe extern "system" {
            fn GetSystemFirmwareTable(
                provider: u32,
                id: u32,
                buf: *mut u8,
                size: u32,
            ) -> u32;
        }
        let size = unsafe { GetSystemFirmwareTable(RSMB, 0, std::ptr::null_mut(), 0) };
        if !(16..=4 * 1024 * 1024).contains(&size) {
            return None;
        }
        let mut buf = vec![0u8; size as usize];
        let got = unsafe { GetSystemFirmwareTable(RSMB, 0, buf.as_mut_ptr(), size) };
        if got < 16 || got > size {
            return None;
        }
        super::parse_smbios_memory(&buf[8..got as usize])
    }

    pub fn detect_storage_kind(path: &Path) -> StorageKind {
        use std::os::windows::ffi::OsStrExt;

        let mut wide_path: Vec<u16> = path.as_os_str().encode_wide().collect();
        wide_path.push(0);
        let mut vol_buf = vec![0u16; 260];
        if unsafe { GetVolumePathNameW(PCWSTR(wide_path.as_ptr()), &mut vol_buf) }.is_err() {
            return StorageKind::Unknown;
        }
        let vol = utf16_z(&vol_buf);
        let drive_letter = vol.chars().next().filter(|c| c.is_ascii_alphabetic());
        let Some(letter) = drive_letter else {
            return StorageKind::Unknown;
        };
        let device_path: Vec<u16> = format!("\\\\.\\{letter}:")
            .encode_utf16()
            .chain(Some(0))
            .collect();
        let Ok(handle) = (unsafe {
            CreateFileW(
                PCWSTR(device_path.as_ptr()),
                0,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                None,
                OPEN_EXISTING,
                Default::default(),
                None,
            )
        }) else {
            return StorageKind::Unknown;
        };

        let query = STORAGE_PROPERTY_QUERY {
            PropertyId: StorageDeviceSeekPenaltyProperty,
            QueryType: PropertyStandardQuery,
            AdditionalParameters: [0],
        };
        let mut desc = DEVICE_SEEK_PENALTY_DESCRIPTOR::default();
        let mut returned = 0u32;
        let ok = unsafe {
            DeviceIoControl(
                handle,
                IOCTL_STORAGE_QUERY_PROPERTY,
                Some((&raw const query).cast()),
                size_of::<STORAGE_PROPERTY_QUERY>() as u32,
                Some((&raw mut desc).cast()),
                size_of::<DEVICE_SEEK_PENALTY_DESCRIPTOR>() as u32,
                Some(&mut returned),
                None,
            )
        }
        .is_ok();
        let _ = unsafe { CloseHandle(handle) };
        if ok && returned >= size_of::<DEVICE_SEEK_PENALTY_DESCRIPTOR>() as u32 {
            if desc.IncursSeekPenalty {
                StorageKind::Hdd
            } else {
                StorageKind::Ssd
            }
        } else {
            StorageKind::Unknown
        }
    }

    fn detect_hags_enabled() -> Option<bool> {
        let mut key = HKEY::default();
        let status = unsafe {
            RegOpenKeyExW(
                HKEY_LOCAL_MACHINE,
                w!("SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers"),
                Some(0),
                KEY_READ,
                &mut key,
            )
        };
        if status != ERROR_SUCCESS {
            return None;
        }
        let mut kind = REG_VALUE_TYPE(0);
        let mut val = 0u32;
        let mut len = size_of::<u32>() as u32;
        let res = unsafe {
            RegQueryValueExW(
                key,
                w!("HwSchMode"),
                None,
                Some(&mut kind),
                Some((&raw mut val).cast()),
                Some(&mut len),
            )
        };
        let _ = unsafe { RegCloseKey(key) };
        if res == ERROR_SUCCESS && kind == REG_DWORD {
            Some(val == 2)
        } else {
            None
        }
    }

    fn detect_gpu_and_hdr() -> (
        Option<Gpu>,
        HashMap<String, bool>,
        Option<Display>,
        Option<bool>,
        RebarStatus,
    ) {
        let mut hdr_map = HashMap::new();
        let mut fallback_display = None;

        let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
            return (None, hdr_map, None, None, RebarStatus::Unknown);
        };

        let mut found: Vec<(IDXGIAdapter1, DXGI_ADAPTER_DESC1)> = Vec::new();
        if let Ok(six) = factory.cast::<IDXGIFactory6>() {
            for i in 0..32 {
                let Ok(adapter) = (unsafe {
                    six.EnumAdapterByGpuPreference::<IDXGIAdapter1>(
                        i,
                        DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                    )
                }) else {
                    break;
                };
                if let Ok(desc) = unsafe { adapter.GetDesc1() } {
                    found.push((adapter, desc));
                }
            }
        }
        if found.is_empty() {
            for i in 0..32 {
                let Ok(adapter) = (unsafe { factory.EnumAdapters1(i) }) else {
                    break;
                };
                if let Ok(desc) = unsafe { adapter.GetDesc1() } {
                    found.push((adapter, desc));
                }
            }
        }

        for (adapter, _) in &found {
            for idx in 0..16 {
                let Ok(output) = (unsafe { adapter.EnumOutputs(idx) }) else {
                    break;
                };
                let Ok(out6) = output.cast::<IDXGIOutput6>() else {
                    continue;
                };
                let Ok(desc) = (unsafe { out6.GetDesc1() }) else {
                    continue;
                };
                let dev_name = utf16_z(&desc.DeviceName).to_ascii_uppercase();
                let hdr = desc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
                hdr_map.insert(dev_name.clone(), hdr);
                if fallback_display.is_none() {
                    let r = desc.DesktopCoordinates;
                    let w = (r.right - r.left).unsigned_abs();
                    let h = (r.bottom - r.top).unsigned_abs();
                    if w > 0 && h > 0 {
                        fallback_display = Some(Display {
                            name: if dev_name.is_empty() {
                                "Primary display".into()
                            } else {
                                dev_name
                            },
                            width: w,
                            height: h,
                            refresh_hz: 0,
                            primary: true,
                            hdr,
                        });
                    }
                }
            }
        }

        let skip = (DXGI_ADAPTER_FLAG_SOFTWARE.0 | DXGI_ADAPTER_FLAG_REMOTE.0) as u32;
        let hardware_adapters: Vec<&(IDXGIAdapter1, DXGI_ADAPTER_DESC1)> = found
            .iter()
            .filter(|(_, d)| d.Flags & skip == 0)
            .collect();
        let is_likely_integrated = |desc: &DXGI_ADAPTER_DESC1| -> bool {
            let name = utf16_z(&desc.Description);
            let vendor = vendor_of(desc.VendorId);
            let vram_mb = (desc.DedicatedVideoMemory as u64) >> 20;
            let shared = desc.SharedSystemMemory as u64;
            let upper = name.to_ascii_uppercase();
            (vendor == GpuVendor::Intel && !upper.contains("ARC"))
                || super::is_intel_xe2_igpu_name(&name)
                || super::is_rdna3_apu_name(&name)
                || super::is_rdna2_apu_name(&name)
                || (vram_mb < 2048 && shared > 0)
        };
        let picked = hardware_adapters
            .iter()
            .copied()
            .find(|(_, d)| !is_likely_integrated(d))
            .or_else(|| hardware_adapters.first().copied());
        let mut gpu_upload_heap = None;
        let mut rebar = RebarStatus::Unknown;
        let gpu = picked.map(|(adapter, desc)| {
            let name = utf16_z(&desc.Description);
            let vendor = vendor_of(desc.VendorId);
            let vram_mb = (desc.DedicatedVideoMemory as u64) >> 20;
            let integrated = is_likely_integrated(desc);
            let driver_version = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }
                .ok()
                .and_then(|raw| {
                    let v = raw as u64;
                    if v == 0 {
                        return None;
                    }
                    Some(format!(
                        "{}.{}.{}.{}",
                        (v >> 48) & 0xFFFF,
                        (v >> 32) & 0xFFFF,
                        (v >> 16) & 0xFFFF,
                        v & 0xFFFF,
                    ))
                });
            let (d3d_dxr, d3d_upload) = probe_d3d12_features(adapter);
            gpu_upload_heap = d3d_upload;
            let mut g = Gpu {
                name,
                vendor,
                vram_mb,
                integrated,
                driver_version,
                dxr_tier_1_1: true,
            };
            g.dxr_tier_1_1 = d3d_dxr
                .unwrap_or_else(|| !super::is_unsupported_family(super::gpu_family(Some(&g))));

            let can_rebar = super::supports_rebar(Some(&g));
            if d3d_upload == Some(true) {
                rebar = RebarStatus::Active;
            } else if !can_rebar {
                rebar = RebarStatus::NotApplicable;
            } else {
                rebar = match detect_large_bar_via_cfgmgr(desc.VendorId, desc.DeviceId) {
                    Some(true) => RebarStatus::EnabledNoUploadHeap,
                    Some(false) => RebarStatus::Disabled,
                    None => RebarStatus::Unknown,
                };
            }
            g
        });

        (gpu, hdr_map, fallback_display, gpu_upload_heap, rebar)
    }

    fn detect_displays(
        hdr_map: &HashMap<String, bool>,
        dxgi_fallback: Option<Display>,
    ) -> Vec<Display> {
        let mut displays = Vec::new();
        for i in 0..64 {
            let mut dev = DISPLAY_DEVICEW {
                cb: size_of::<DISPLAY_DEVICEW>() as u32,
                ..Default::default()
            };
            let ok = unsafe { EnumDisplayDevicesW(PCWSTR::null(), i, &mut dev, 0) };
            if !ok.as_bool() {
                break;
            }
            if dev.StateFlags.0 & DISPLAY_DEVICE_ATTACHED_TO_DESKTOP == 0 {
                continue;
            }
            let mut mode = DEVMODEW {
                dmSize: size_of::<DEVMODEW>() as u16,
                ..Default::default()
            };
            let mode_ok = unsafe {
                EnumDisplaySettingsW(
                    PCWSTR(dev.DeviceName.as_ptr()),
                    ENUM_CURRENT_SETTINGS,
                    &mut mode,
                )
            };
            if !mode_ok.as_bool() || mode.dmPelsWidth == 0 || mode.dmPelsHeight == 0 {
                continue;
            }
            let dev_name = utf16_z(&dev.DeviceName);
            let mut monitor = DISPLAY_DEVICEW {
                cb: size_of::<DISPLAY_DEVICEW>() as u32,
                ..Default::default()
            };
            let friendly = if unsafe {
                EnumDisplayDevicesW(PCWSTR(dev.DeviceName.as_ptr()), 0, &mut monitor, 0)
            }
            .as_bool()
            {
                let s = utf16_z(&monitor.DeviceString);
                if s.is_empty() {
                    utf16_z(&dev.DeviceString)
                } else {
                    s
                }
            } else {
                utf16_z(&dev.DeviceString)
            };
            let name = if friendly.is_empty() {
                dev_name.clone()
            } else {
                friendly
            };
            let hdr = hdr_map
                .get(&dev_name.to_ascii_uppercase())
                .copied()
                .unwrap_or(false);
            let refresh_hz = if mode.dmDisplayFrequency > 1 {
                mode.dmDisplayFrequency
            } else {
                0
            };
            let primary = dev.StateFlags.0 & DISPLAY_DEVICE_PRIMARY_DEVICE != 0;
            displays.push(Display {
                name,
                width: mode.dmPelsWidth,
                height: mode.dmPelsHeight,
                refresh_hz,
                primary,
                hdr,
            });
        }
        if displays.is_empty()
            && let Some(d) = dxgi_fallback
        {
            displays.push(d);
        }
        displays.sort_by_key(|d| !d.primary);
        displays
    }

    fn detect_ram_mb() -> u64 {
        let mut m = MEMORYSTATUSEX {
            dwLength: size_of::<MEMORYSTATUSEX>() as u32,
            ..Default::default()
        };
        if unsafe { GlobalMemoryStatusEx(&mut m) }.is_ok() {
            m.ullTotalPhys >> 20
        } else {
            0
        }
    }

    fn detect_cpu_name() -> String {
        let mut key = HKEY::default();
        let status = unsafe {
            RegOpenKeyExW(
                HKEY_LOCAL_MACHINE,
                w!("HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0"),
                Some(0),
                KEY_READ,
                &mut key,
            )
        };
        if status != ERROR_SUCCESS {
            return String::new();
        }
        let mut kind = REG_VALUE_TYPE(0);
        let mut len: u32 = 0;
        let query = unsafe {
            RegQueryValueExW(
                key,
                w!("ProcessorNameString"),
                None,
                Some(&mut kind),
                None,
                Some(&mut len),
            )
        };
        let name = if query == ERROR_SUCCESS && kind == REG_SZ && len >= 2 {
            let mut buf = vec![0u16; (len as usize).div_ceil(2)];
            let res = unsafe {
                RegQueryValueExW(
                    key,
                    w!("ProcessorNameString"),
                    None,
                    Some(&mut kind),
                    Some(buf.as_mut_ptr() as *mut u8),
                    Some(&mut len),
                )
            };
            if res == ERROR_SUCCESS {
                utf16_z(&buf)
            } else {
                String::new()
            }
        } else {
            String::new()
        };
        let _ = unsafe { RegCloseKey(key) };
        name
    }

    fn detect_cores_threads() -> (u32, u32) {
        let fallback_threads = std::thread::available_parallelism().map_or(0, |n| n.get() as u32);
        let mut len: u32 = 0;
        let _ = unsafe { GetLogicalProcessorInformationEx(RelationProcessorCore, None, &mut len) };
        if len == 0 {
            return (fallback_threads, fallback_threads);
        }
        let mut aligned = vec![0u64; (len as usize).div_ceil(8)];
        let ptr = aligned.as_mut_ptr() as *mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX;
        if unsafe { GetLogicalProcessorInformationEx(RelationProcessorCore, Some(ptr), &mut len) }
            .is_err()
        {
            return (fallback_threads, fallback_threads);
        }
        let base = aligned.as_ptr() as *const u8;
        let total = len as usize;
        let mut offset = 0usize;
        let mut cores = 0u32;
        let mut threads = 0u32;
        while offset + size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>() <= total {
            let info = unsafe {
                &*(base.add(offset) as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)
            };
            if info.Size == 0 {
                break;
            }
            if info.Relationship == RelationProcessorCore {
                cores += 1;
                let proc_rel = unsafe { &info.Anonymous.Processor };
                let group_count = proc_rel.GroupCount as usize;
                let masks_ptr = proc_rel.GroupMask.as_ptr();
                for g in 0..group_count {
                    let ga = unsafe { &*masks_ptr.add(g) };
                    threads += ga.Mask.count_ones();
                }
            }
            offset += info.Size as usize;
        }
        let threads = if threads > 0 { threads } else { fallback_threads };
        let cores = if cores > 0 { cores } else { threads };
        (cores, threads)
    }

    fn detect_cpu() -> Cpu {
        let (cores, threads) = detect_cores_threads();
        let name = detect_cpu_name();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let (avx2, avx512) = (
            std::arch::is_x86_feature_detected!("avx2"),
            std::arch::is_x86_feature_detected!("avx512f"),
        );
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let (avx2, avx512) = (false, false);

        Cpu {
            name: if name.is_empty() {
                "Unknown processor".into()
            } else {
                name
            },
            cores,
            threads,
            avx2,
            avx512,
        }
    }

    pub fn detect_controllers() -> Controllers {
        let mut xbox = 0u32;
        for slot in 0..4u32 {
            let mut state = XINPUT_STATE::default();
            if unsafe { XInputGetState(slot, &mut state) } == ERROR_SUCCESS.0 {
                xbox += 1;
            }
        }

        let mut playstation = 0u32;
        let mut count: u32 = 0;
        let entry_size = size_of::<RAWINPUTDEVICELIST>() as u32;
        let first = unsafe { GetRawInputDeviceList(None, &mut count, entry_size) };
        if first != u32::MAX && count > 0 {
            let mut list = vec![RAWINPUTDEVICELIST::default(); count as usize];
            let got = unsafe {
                GetRawInputDeviceList(Some(list.as_mut_ptr()), &mut count, entry_size)
            };
            if got != u32::MAX {
                for dev in list.into_iter().take(got as usize) {
                    if dev.dwType != RIM_TYPEHID {
                        continue;
                    }
                    let mut name_len: u32 = 0;
                    let r1 = unsafe {
                        GetRawInputDeviceInfoW(
                            Some(dev.hDevice),
                            RIDI_DEVICENAME,
                            None,
                            &mut name_len,
                        )
                    };
                    if r1 == u32::MAX || name_len == 0 {
                        continue;
                    }
                    let mut buf = vec![0u16; name_len as usize];
                    let r2 = unsafe {
                        GetRawInputDeviceInfoW(
                            Some(dev.hDevice),
                            RIDI_DEVICENAME,
                            Some(buf.as_mut_ptr() as *mut c_void),
                            &mut name_len,
                        )
                    };
                    if r2 == u32::MAX {
                        continue;
                    }
                    let name = utf16_z(&buf).to_ascii_uppercase();
                    if !name.contains("VID_054C") {
                        continue;
                    }
                    let mut info = RID_DEVICE_INFO {
                        cbSize: size_of::<RID_DEVICE_INFO>() as u32,
                        ..Default::default()
                    };
                    let mut info_size = size_of::<RID_DEVICE_INFO>() as u32;
                    let r3 = unsafe {
                        GetRawInputDeviceInfoW(
                            Some(dev.hDevice),
                            RIDI_DEVICEINFO,
                            Some(&mut info as *mut RID_DEVICE_INFO as *mut c_void),
                            &mut info_size,
                        )
                    };
                    if r3 != u32::MAX {
                        let hid = unsafe { info.Anonymous.hid };
                        // Generic Desktop (1), Joystick (4) or Gamepad (5).
                        if hid.usUsagePage == 1 && (hid.usUsage == 4 || hid.usUsage == 5) {
                            playstation += 1;
                        }
                    } else {
                        playstation += 1;
                    }
                }
            }
        }

        Controllers { xbox, playstation }
    }

    fn detect_on_battery() -> bool {
        let mut status = SYSTEM_POWER_STATUS::default();
        if unsafe { GetSystemPowerStatus(&mut status) }.is_ok() {
            status.ACLineStatus == 0
        } else {
            false
        }
    }

    fn detect_os() -> String {
        #[repr(C)]
        struct VersionInfo {
            size: u32,
            major: u32,
            minor: u32,
            build: u32,
            platform: u32,
            csd: [u16; 128],
        }
        #[link(name = "ntdll")]
        unsafe extern "system" {
            fn RtlGetVersion(info: *mut VersionInfo) -> i32;
        }
        let mut v = VersionInfo {
            size: size_of::<VersionInfo>() as u32,
            major: 0,
            minor: 0,
            build: 0,
            platform: 0,
            csd: [0; 128],
        };
        if unsafe { RtlGetVersion(&mut v) } != 0 {
            return "Windows".into();
        }
        if v.build >= 22000 {
            format!("Windows 11 ({})", v.build)
        } else if v.major == 10 {
            format!("Windows 10 ({})", v.build)
        } else {
            format!("Windows {}.{} ({})", v.major, v.minor, v.build)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cesium_launcher_api::{Controllers, Cpu, Display, Gpu, GpuVendor, Hardware};

    fn gpu(name: &str, vendor: GpuVendor, vram_mb: u64, integrated: bool) -> Gpu {
        Gpu {
            name: name.into(),
            vendor,
            vram_mb,
            integrated,
            driver_version: Some("566.36".into()),
            dxr_tier_1_1: true,
        }
    }

    #[test]
    fn classifies_gpu_families_classes_and_form_factors() {
        let g = gpu("NVIDIA GeForce RTX 4070", GpuVendor::Nvidia, 12282, false);
        assert_eq!(gpu_family(Some(&g)), GpuFamily::Rtx40);
        assert_eq!(vram_tier(g.vram_mb), VramTier::Gb12);
        assert_eq!(gpu_class(Some(&g)), GpuClass::Mid);
        assert!(!is_laptop_gpu(Some(&g)));

        let g = gpu("NVIDIA GeForce RTX 4070 SUPER", GpuVendor::Nvidia, 12282, false);
        assert_eq!(gpu_class(Some(&g)), GpuClass::High);

        let g = gpu("NVIDIA GeForce RTX 4060 Ti", GpuVendor::Nvidia, 16384, false);
        assert_eq!(vram_tier(g.vram_mb), VramTier::Gb16);
        assert_eq!(gpu_class(Some(&g)), GpuClass::Mid);

        let g = gpu("NVIDIA GeForce RTX 4080", GpuVendor::Nvidia, 16384, false);
        assert_eq!(gpu_class(Some(&g)), GpuClass::High);

        let g = gpu("NVIDIA GeForce RTX 5090", GpuVendor::Nvidia, 32768, false);
        assert_eq!(gpu_family(Some(&g)), GpuFamily::Rtx50);
        assert_eq!(vram_tier(g.vram_mb), VramTier::Gb20Plus);
        assert_eq!(gpu_class(Some(&g)), GpuClass::Flagship);

        let g = gpu("NVIDIA RTX PRO 6000 Blackwell", GpuVendor::Nvidia, 49152, false);
        assert_eq!(gpu_family(Some(&g)), GpuFamily::Rtx50);

        let g = gpu("NVIDIA GeForce RTX 4090 Laptop GPU", GpuVendor::Nvidia, 16384, false);
        assert!(is_laptop_gpu(Some(&g)));
        assert_eq!(gpu_class(Some(&g)), GpuClass::High);

        let g = gpu("NVIDIA GeForce RTX 3080", GpuVendor::Nvidia, 10053, false);
        assert_eq!(vram_tier(g.vram_mb), VramTier::Gb10);
        assert_eq!(gpu_class(Some(&g)), GpuClass::High);

        let g = gpu("AMD Radeon RX 7900 XTX", GpuVendor::Amd, 24576, false);
        assert_eq!(gpu_family(Some(&g)), GpuFamily::Rdna3);
        assert_eq!(vram_tier(g.vram_mb), VramTier::Gb20Plus);
        assert_eq!(gpu_class(Some(&g)), GpuClass::Flagship);

        let g = gpu("AMD Radeon RX 9070 XT", GpuVendor::Amd, 16300, false);
        assert_eq!(gpu_family(Some(&g)), GpuFamily::Rdna4);
        assert_eq!(gpu_class(Some(&g)), GpuClass::High);

        let g = gpu("AMD Radeon RX 9060 XT", GpuVendor::Amd, 16300, false);
        assert_eq!(gpu_family(Some(&g)), GpuFamily::Rdna4);
        assert_eq!(gpu_class(Some(&g)), GpuClass::Mid);

        let g = gpu("AMD Radeon 8060S Graphics", GpuVendor::Amd, 16384, true);
        assert_eq!(gpu_family(Some(&g)), GpuFamily::Rdna3);
        assert!(!is_unsupported_family(gpu_family(Some(&g))));
        assert_eq!(gpu_class(Some(&g)), GpuClass::Mid);

        let g = gpu("AMD Radeon 780M Graphics", GpuVendor::Amd, 4096, true);
        assert_eq!(gpu_family(Some(&g)), GpuFamily::Rdna3);
        assert!(is_laptop_gpu(Some(&g)));
        assert_eq!(gpu_class(Some(&g)), GpuClass::Entry);

        let g = gpu("AMD Radeon(TM) Graphics", GpuVendor::Amd, 512, true);
        assert_eq!(gpu_family(Some(&g)), GpuFamily::AmdOther);
        assert!(is_unsupported_family(gpu_family(Some(&g))));

        let g = gpu("Intel(R) Arc(TM) B580 Graphics", GpuVendor::Intel, 12216, false);
        assert_eq!(gpu_family(Some(&g)), GpuFamily::ArcB);
        assert_eq!(vram_tier(g.vram_mb), VramTier::Gb12);
        assert_eq!(gpu_class(Some(&g)), GpuClass::Mid);
    }

    #[test]
    fn device_profile_series_x_and_stream_budget_decisions() {
        let mk = |name: &str, vendor: GpuVendor, vram_mb: u64, integrated: bool, ram_mb: u64, dw: u32, dh: u32| {
            let hw = Hardware {
                gpu: Some(gpu(name, vendor, vram_mb, integrated)),
                cpu: Cpu { name: "CPU".into(), cores: 8, threads: 16, avx2: true, avx512: false },
                ram_mb,
                displays: vec![Display { name: "D".into(), width: dw, height: dh, refresh_hz: 144, primary: true, hdr: false }],
                controllers: Controllers::default(),
                on_battery: false,
                os: "Windows 11".into(),
                memory: None,
                rebar: RebarStatus::Active,
                gpu_upload_heap: Some(true),
                game_storage: StorageKind::Ssd,
                cache_storage: StorageKind::Ssd,
                hags_enabled: Some(true),
                readiness: HardwareReadiness::Capable,
            };
            DeviceProfile::from_hardware(&hw)
        };

        // 12 GB discrete gets Series X + 4500 MB budget
        let p = mk("NVIDIA GeForce RTX 4070", GpuVendor::Nvidia, 12282, false, 32768, 2560, 1440);
        assert!(p.prefers_series_x());
        assert_eq!(p.auto_stream_budget_override_mb("series-x"), Some(4500));
        assert_eq!(p.auto_stream_budget_override_mb("series-s"), None);

        // 10 GB discrete at 1080p + 32 GB RAM gets Series X + 2500 MB budget
        let p = mk("NVIDIA GeForce RTX 3080", GpuVendor::Nvidia, 10053, false, 32768, 1920, 1080);
        assert!(p.prefers_series_x());
        assert_eq!(p.auto_stream_budget_override_mb("series-x"), Some(2500));

        // 10 GB discrete at 1440p prefers Series S to preserve 1440p + full textures
        let p = mk("NVIDIA GeForce RTX 3080", GpuVendor::Nvidia, 10053, false, 32768, 2560, 1440);
        assert!(!p.prefers_series_x());

        // 8 GB discrete prefers Series S
        let p = mk("NVIDIA GeForce RTX 4060", GpuVendor::Nvidia, 8188, false, 32768, 1920, 1080);
        assert!(!p.prefers_series_x());

        // 16 GB discrete gets Series X at full default budget
        let p = mk("AMD Radeon RX 7800 XT", GpuVendor::Amd, 16368, false, 32768, 2560, 1440);
        assert!(p.prefers_series_x());
        assert_eq!(p.auto_stream_budget_override_mb("series-x"), None);

        // High-memory Strix Halo APU (16 GB VRAM + 64 GB RAM) can run Series X
        let p = mk("AMD Radeon 8060S Graphics", GpuVendor::Amd, 16384, true, 65536, 2560, 1440);
        assert!(p.prefers_series_x());

        // 780M APU stays Series S
        let p = mk("AMD Radeon 780M Graphics", GpuVendor::Amd, 4096, true, 16384, 1920, 1080);
        assert!(!p.prefers_series_x());
    }

    fn smbios_type17(
        form_factor: u8,
        size_mb: u16,
        mem_type: u8,
        rated: u16,
        configured: u16,
    ) -> Vec<u8> {
        let mut t = vec![0u8; 0x28];
        t[0] = 17;
        t[1] = t.len() as u8;
        t[0x09] = form_factor;
        t[0x0C..0x0E].copy_from_slice(&size_mb.to_le_bytes());
        t[0x12] = mem_type;
        t[0x15..0x17].copy_from_slice(&rated.to_le_bytes());
        t[0x20..0x22].copy_from_slice(&configured.to_le_bytes());
        t.extend_from_slice(&[0, 0]);
        t
    }

    #[test]
    fn parses_smbios_memory_ddr3_ddr4_xmp_off_single_channel_and_malformed() {
        // Empty / malformed returns None safely
        assert_eq!(parse_smbios_memory(&[]), None);
        assert_eq!(parse_smbios_memory(&[17, 2, 0, 0]), None);
        assert_eq!(parse_smbios_memory(&smbios_type17(0x09, 0, 0x1A, 3200, 2133)), None);

        // DDR4 desktop 2x16 GB running at 2666 instead of 3600 (XMP off)
        let mut t = Vec::new();
        t.extend_from_slice(&smbios_type17(0x09, 0, 0x1A, 0, 0));
        t.extend_from_slice(&smbios_type17(0x09, 16384, 0x1A, 3600, 2666));
        t.extend_from_slice(&smbios_type17(0x09, 0, 0x1A, 0, 0));
        t.extend_from_slice(&smbios_type17(0x09, 16384, 0x1A, 3600, 2666));
        let info = parse_smbios_memory(&t).unwrap();
        assert_eq!(info.kind, MemoryKind::Ddr4);
        assert_eq!(info.configured_mts, Some(2666));
        assert_eq!(info.rated_mts, Some(3600));
        assert_eq!(info.populated_slots, 2);
        assert_eq!(info.total_slots, 4);
        assert!(!info.is_mobile);
        assert!(!info.asymmetric_sizes);
        assert!(!info.mismatched_speeds);

        // Single-channel DDR3 desktop stick + empty slot
        let mut t_ddr3 = Vec::new();
        t_ddr3.extend_from_slice(&smbios_type17(0x09, 8192, 0x18, 1600, 1600));
        t_ddr3.extend_from_slice(&smbios_type17(0x09, 0, 0x18, 0, 0));
        let info3 = parse_smbios_memory(&t_ddr3).unwrap();
        assert_eq!(info3.kind, MemoryKind::Ddr3);
        assert_eq!(info3.populated_slots, 1);
        assert_eq!(info3.total_slots, 2);
        assert_eq!(info3.configured_mts, Some(1600));

        // Asymmetric sticks (8 GB + 16 GB) and laptop SODIMM DDR5
        let mut t_asym = Vec::new();
        t_asym.extend_from_slice(&smbios_type17(0x0D, 8192, 0x22, 5600, 5600));
        t_asym.extend_from_slice(&smbios_type17(0x0D, 16384, 0x22, 5600, 4800));
        let info_a = parse_smbios_memory(&t_asym).unwrap();
        assert_eq!(info_a.kind, MemoryKind::Ddr5);
        assert!(info_a.is_mobile);
        assert!(info_a.asymmetric_sizes);
        assert!(info_a.mismatched_speeds);
        assert_eq!(info_a.configured_mts, Some(4800));
        assert_eq!(info_a.rated_mts, Some(5600));
    }

    #[test]
    fn rebar_eligibility_and_extended_gpu_families() {
        // RTX 30/40/50, RX 6000/7000/9000, Arc B580 support ReBAR; RTX 20 and iGPUs do not.
        assert!(supports_rebar(Some(&gpu("NVIDIA GeForce RTX 4070", GpuVendor::Nvidia, 12282, false))));
        assert!(supports_rebar(Some(&gpu("AMD Radeon RX 7800 XT", GpuVendor::Amd, 16384, false))));
        assert!(supports_rebar(Some(&gpu("Intel(R) Arc(TM) B580 Graphics", GpuVendor::Intel, 12288, false))));
        assert!(!supports_rebar(Some(&gpu("NVIDIA GeForce RTX 2080 Ti", GpuVendor::Nvidia, 11264, false))));
        assert!(!supports_rebar(Some(&gpu("AMD Radeon 780M Graphics", GpuVendor::Amd, 4096, true))));

        // Extended workstation & APU GPU families
        assert_eq!(gpu_family(Some(&gpu("AMD Radeon PRO W7900", GpuVendor::Amd, 49152, false))), GpuFamily::Rdna3);
        assert_eq!(gpu_family(Some(&gpu("AMD Radeon 680M Graphics", GpuVendor::Amd, 4096, true))), GpuFamily::Rdna2);
        assert_eq!(gpu_family(Some(&gpu("Intel(R) Arc(TM) 140V GPU", GpuVendor::Intel, 8192, true))), GpuFamily::ArcB);
        assert_eq!(gpu_family(Some(&gpu("Intel(R) Arc(TM) Pro B60 Graphics", GpuVendor::Intel, 24576, false))), GpuFamily::ArcB);
    }
}
