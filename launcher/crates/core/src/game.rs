//! Game folder discovery, normalization, validation, `game-dir.txt`
//! compatibility, and `MicrosoftGame.config` Title ID parsing.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use cesium_launcher_api::{GameStatus, Problem};

use crate::ini::write_atomic;

pub const MANIFEST_FILE: &str = "MicrosoftGame.config";
pub const DEFAULT_TITLE_ID: &str = "00000000";
const GAME_DIR_TXT: &str = "game-dir.txt";
const SCAN_BUDGET: Duration = Duration::from_millis(2500);

/// Reads `<install>\game-dir.txt` (UTF-8 no BOM, fallback to system ANSI code
/// page on Windows like the `.bat` launchers do).
pub fn read_game_dir_txt(install_dir: &Path) -> Option<String> {
    let bytes = fs::read(install_dir.join(GAME_DIR_TXT)).ok()?;
    let raw = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&bytes);

    if let Ok(utf8) = std::str::from_utf8(raw)
        && let Some(line) = clean_game_dir_line(utf8)
    {
        if Path::new(&line).exists() {
            return Some(line);
        }
        #[cfg(windows)]
        if let Some(ansi) = decode_ansi(raw).and_then(|s| clean_game_dir_line(&s))
            && Path::new(&ansi).exists()
        {
            return Some(ansi);
        }
        return Some(line);
    }

    #[cfg(windows)]
    if let Some(ansi) = decode_ansi(raw).and_then(|s| clean_game_dir_line(&s)) {
        return Some(ansi);
    }

    clean_game_dir_line(&String::from_utf8_lossy(raw))
}

/// Writes `<install>\game-dir.txt` as UTF-8 without BOM for `.bat` compatibility.
pub fn write_game_dir_txt(install_dir: &Path, dir: &str) -> std::io::Result<()> {
    let cleaned = trim_trailing_sep(dir.trim().trim_matches('"'));
    write_atomic(&install_dir.join(GAME_DIR_TXT), cleaned.as_bytes())
}

fn clean_game_dir_line(text: &str) -> Option<String> {
    let line = text
        .lines()
        .map(|l| l.trim().trim_matches('"').trim())
        .find(|l| !l.is_empty())?;
    let trimmed = trim_trailing_sep(line);
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

fn trim_trailing_sep(s: &str) -> &str {
    // Keep drive roots like "C:\" or "/".
    if s.len() <= 1 {
        return s;
    }
    let bytes = s.as_bytes();
    if bytes.len() == 3 && bytes[1] == b':' && (bytes[2] == b'\\' || bytes[2] == b'/') {
        return s;
    }
    s.trim_end_matches(['\\', '/'])
}

#[cfg(windows)]
fn decode_ansi(bytes: &[u8]) -> Option<String> {
    use windows::Win32::Globalization::{CP_ACP, MULTI_BYTE_TO_WIDE_CHAR_FLAGS, MultiByteToWideChar};
    if bytes.is_empty() {
        return Some(String::new());
    }
    let needed = unsafe {
        MultiByteToWideChar(CP_ACP, MULTI_BYTE_TO_WIDE_CHAR_FLAGS(0), bytes, None)
    };
    if needed <= 0 {
        return None;
    }
    let mut wide = vec![0u16; needed as usize];
    let written = unsafe {
        MultiByteToWideChar(
            CP_ACP,
            MULTI_BYTE_TO_WIDE_CHAR_FLAGS(0),
            bytes,
            Some(&mut wide),
        )
    };
    if written <= 0 {
        return None;
    }
    Some(String::from_utf16_lossy(&wide[..written as usize]))
}

/// Normalizes a user-picked path: accepts the game executable itself, the
/// folder containing `MicrosoftGame.config`, a parent folder containing
/// `Content\MicrosoftGame.config`, or a single child folder containing it.
pub fn normalize_game_dir(raw: &str) -> String {
    let cleaned = trim_trailing_sep(raw.trim().trim_matches('"'));
    if cleaned.is_empty() {
        return String::new();
    }
    let path = PathBuf::from(cleaned);

    // Picked an executable directly inside a valid game folder.
    if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
        && let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && has_game_exe(parent)
    {
        return trim_trailing_sep(&parent.display().to_string()).to_owned();
    }

    // Already contains MicrosoftGame.config and a resolvable executable.
    if has_game_exe(&path) {
        return cleaned.to_owned();
    }

    if path.is_dir() {
        // Common XboxGames layout: <picked>\Content\.
        let content = path.join("Content");
        if has_game_exe(&content) {
            return trim_trailing_sep(&content.display().to_string()).to_owned();
        }

        // Single direct child (or child\Content) containing a game folder.
        if let Ok(entries) = fs::read_dir(&path) {
            let mut matches = Vec::new();
            for entry in entries.flatten().take(64) {
                let child = entry.path();
                if !child.is_dir() {
                    continue;
                }
                if has_game_exe(&child) {
                    matches.push(child);
                } else {
                    let sub_content = child.join("Content");
                    if has_game_exe(&sub_content) {
                        matches.push(sub_content);
                    }
                }
                if matches.len() > 1 {
                    break;
                }
            }
            if matches.len() == 1 {
                return trim_trailing_sep(&matches[0].display().to_string()).to_owned();
            }
        }
    }

    cleaned.to_owned()
}

fn find_manifest(dir: &Path) -> Option<PathBuf> {
    let direct = dir.join(MANIFEST_FILE);
    if direct.is_file() {
        return Some(direct);
    }
    let rd = fs::read_dir(dir).ok()?;
    for ent in rd.flatten() {
        if ent.file_name().to_string_lossy().eq_ignore_ascii_case(MANIFEST_FILE)
            && ent.path().is_file()
        {
            return Some(ent.path());
        }
    }
    None
}

fn sanitize_manifest_exe(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.starts_with(['/', '\\'])
        || trimmed.contains(':')
        || trimmed.contains('\0')
    {
        return None;
    }
    let mut parts = Vec::new();
    for seg in trimmed.split(['/', '\\']) {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return None;
        }
        parts.push(seg);
    }
    let last = parts.last()?;
    if !Path::new(last)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
    {
        return None;
    }
    Some(parts.join("/"))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ManifestExe {
    rel: String,
    is_default: bool,
    is_scarlett: bool,
    is_launcher_like: bool,
}

fn xml_attr_value<'a>(tag_raw: &'a str, tag_lower: &str, attr: &str) -> Option<&'a str> {
    let mut attr_pos = 0;
    while let Some(idx) = tag_lower[attr_pos..].find(attr) {
        let pos = attr_pos + idx;
        let before_ok = pos == 0 || tag_lower.as_bytes()[pos - 1].is_ascii_whitespace();
        let after = pos + attr.len();
        if before_ok {
            let rest = tag_raw[after..].trim_start();
            if let Some(after_eq) = rest.strip_prefix('=') {
                let after_eq = after_eq.trim_start();
                if let Some(quote) = after_eq.as_bytes().first().copied()
                    && (quote == b'"' || quote == b'\'')
                    && let Some(end_q) = after_eq[1..].find(quote as char)
                {
                    return Some(&after_eq[1..1 + end_q]);
                }
            }
        }
        attr_pos = after;
    }
    None
}

fn is_launcher_like_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let stem = lower.rsplit(['/', '\\']).next().unwrap_or(&lower);
    stem == "cesium.exe"
        || stem.starts_with("unins")
        || stem.starts_with("setup")
        || stem.starts_with("crash")
        || stem.contains("launcher")
        || stem.contains("bootstrap")
        || stem.contains("updater")
        || stem.contains("redist")
        || stem.contains("reporter")
}

/// Parses every `<Executable .../>` entry from `MicrosoftGame.config`.
fn parse_executables_xml(xml: &str) -> Vec<ManifestExe> {
    let lower = xml.to_ascii_lowercase();
    let mut offset = 0;
    let mut out = Vec::new();
    while let Some(rel_open) = lower[offset..].find("<executable") {
        let open = offset + rel_open;
        let after_tag = open + "<executable".len();
        let next_char = lower.as_bytes().get(after_tag).copied();
        if !matches!(
            next_char,
            Some(b' ' | b'\t' | b'\r' | b'\n' | b'>' | b'/')
        ) {
            offset = after_tag;
            continue;
        }
        let Some(gt_rel) = lower[open..].find('>') else {
            break;
        };
        let tag_end = open + gt_rel;
        let tag_raw = &xml[open..=tag_end];
        let tag_lower = &lower[open..=tag_end];

        let mut rel = xml_attr_value(tag_raw, tag_lower, "name").and_then(sanitize_manifest_exe);

        // Body form: <Executable>title.exe</Executable>
        if rel.is_none()
            && !tag_raw.trim_end().ends_with("/>")
            && let Some(close_rel) = lower[tag_end + 1..].find("</executable>")
        {
            let body = &xml[tag_end + 1..tag_end + 1 + close_rel];
            rel = sanitize_manifest_exe(body);
        }

        if let Some(clean) = rel {
            let is_default = xml_attr_value(tag_raw, tag_lower, "default")
                .is_some_and(|v| v.trim().eq_ignore_ascii_case("true"));
            let is_scarlett = xml_attr_value(tag_raw, tag_lower, "targetdevicefamily")
                .is_some_and(|v| v.to_ascii_lowercase().contains("scarlett"));
            let id_launcher = xml_attr_value(tag_raw, tag_lower, "id")
                .is_some_and(is_launcher_like_name);
            let is_launcher_like = id_launcher || is_launcher_like_name(&clean);
            out.push(ManifestExe {
                rel: clean,
                is_default,
                is_scarlett,
                is_launcher_like,
            });
        }
        offset = tag_end + 1;
    }
    out
}

/// Extracts the highest-priority game executable relative path from
/// `MicrosoftGame.config` (`<Executable Name="..."/>` or `<Executable>...</Executable>`).
/// Non-launcher executables, Scarlett targets, and `Default="true"` entries win
/// over auxiliary launcher or bootstrapper entries.
#[cfg_attr(not(test), allow(dead_code))]
pub fn parse_executable_xml(xml: &str) -> Option<String> {
    let entries = parse_executables_xml(xml);
    entries
        .into_iter()
        .enumerate()
        .max_by_key(|(idx, e)| {
            (
                !e.is_launcher_like,
                e.is_scarlett,
                e.is_default,
                usize::MAX - *idx,
            )
        })
        .map(|(_, e)| e.rel)
}

fn resolve_rel_case_insensitive(dir: &Path, rel: &str) -> Option<PathBuf> {
    let mut cur = dir.to_path_buf();
    for seg in rel.split('/') {
        let direct = cur.join(seg);
        if direct.exists() {
            cur = direct;
            continue;
        }
        let mut found = None;
        if let Ok(rd) = fs::read_dir(&cur) {
            for ent in rd.flatten() {
                if ent.file_name().to_string_lossy().eq_ignore_ascii_case(seg) {
                    found = Some(ent.path());
                    break;
                }
            }
        }
        cur = found?;
    }
    cur.is_file().then_some(cur)
}

fn is_ignored_helper_exe(name: &str) -> bool {
    is_launcher_like_name(name)
}

/// Fast, bounded PE64 import-table inspection (<1 ms, reads only headers and
/// the import directory) that detects Xbox Series console binaries by their
/// exclusive runtime DLL imports (`d3d12_xs.dll`, `xgameplatform.dll`,
/// `xboxbvhbuilder.dll`, `amd_fidelityfx_loader_xbox.dll`).
pub fn is_xbox_series_pe(path: &Path) -> bool {
    use std::io::{Read, Seek, SeekFrom};

    const CONSOLE_DLLS: &[&str] = &[
        "d3d12_xs.dll",
        "xgameplatform.dll",
        "xboxbvhbuilder.dll",
        "amd_fidelityfx_loader_xbox.dll",
    ];

    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    let mut dos = [0u8; 64];
    if f.read_exact(&mut dos).is_err() || &dos[0..2] != b"MZ" {
        return false;
    }
    let pe_off = u32::from_le_bytes([dos[60], dos[61], dos[62], dos[63]]) as u64;
    if pe_off > 16 * 1024 * 1024 || f.seek(SeekFrom::Start(pe_off)).is_err() {
        return false;
    }

    // PE signature (4) + COFF header (20) + PE32+ optional header up to DataDirectory[1] (128 bytes).
    let mut hdr = [0u8; 4 + 20 + 128];
    if f.read_exact(&mut hdr).is_err() || &hdr[0..4] != b"PE\0\0" {
        return false;
    }
    let machine = u16::from_le_bytes([hdr[4], hdr[5]]);
    let num_sections = u16::from_le_bytes([hdr[6], hdr[7]]) as usize;
    let opt_size = u16::from_le_bytes([hdr[20], hdr[21]]) as u64;
    let magic = u16::from_le_bytes([hdr[24], hdr[25]]);
    if machine != 0x8664 || magic != 0x020B || opt_size < 128 || num_sections == 0 || num_sections > 128 {
        return false;
    }
    let num_rvas = u32::from_le_bytes([hdr[24 + 108], hdr[24 + 109], hdr[24 + 110], hdr[24 + 111]]);
    if num_rvas < 2 {
        return false;
    }
    // DataDirectory[1] = Import Table (offset 112 + 8 = 120 inside Optional Header).
    let import_rva = u32::from_le_bytes([hdr[24 + 120], hdr[24 + 121], hdr[24 + 122], hdr[24 + 123]]);
    if import_rva == 0 {
        return false;
    }

    let sec_off = pe_off + 24 + opt_size;
    if f.seek(SeekFrom::Start(sec_off)).is_err() {
        return false;
    }
    let mut sec_buf = vec![0u8; num_sections * 40];
    if f.read_exact(&mut sec_buf).is_err() {
        return false;
    }

    let mut sections: Vec<(u32, u32, u32)> = Vec::with_capacity(num_sections);
    for chunk in sec_buf.chunks_exact(40) {
        let virt_size = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        let virt_addr = u32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
        let raw_size = u32::from_le_bytes([chunk[16], chunk[17], chunk[18], chunk[19]]);
        let raw_ptr = u32::from_le_bytes([chunk[20], chunk[21], chunk[22], chunk[23]]);
        let span = virt_size.max(raw_size);
        if span > 0 {
            sections.push((virt_addr, span, raw_ptr));
        }
    }

    let rva_to_off = |rva: u32| -> Option<u64> {
        for &(va, span, raw) in &sections {
            if rva >= va && rva < va.saturating_add(span) {
                return Some((raw as u64).saturating_add((rva - va) as u64));
            }
        }
        None
    };

    let Some(imp_off) = rva_to_off(import_rva) else {
        return false;
    };
    if f.seek(SeekFrom::Start(imp_off)).is_err() {
        return false;
    }
    // Read up to 128 IMAGE_IMPORT_DESCRIPTOR entries (20 bytes each = 2560 bytes).
    let mut descs = [0u8; 128 * 20];
    let mut total_read = 0usize;
    while total_read < descs.len() {
        match f.read(&mut descs[total_read..]) {
            Ok(0) => break,
            Ok(n) => total_read += n,
            Err(_) => break,
        }
    }

    let mut name_buf = [0u8; 64];
    for desc in descs[..total_read].chunks_exact(20) {
        if desc.iter().all(|&b| b == 0) {
            break;
        }
        let name_rva = u32::from_le_bytes([desc[12], desc[13], desc[14], desc[15]]);
        let Some(name_off) = rva_to_off(name_rva) else {
            continue;
        };
        if f.seek(SeekFrom::Start(name_off)).is_err() {
            continue;
        }
        let Ok(n) = f.read(&mut name_buf) else {
            continue;
        };
        let end = name_buf[..n].iter().position(|&b| b == 0).unwrap_or(n);
        if let Ok(dll) = std::str::from_utf8(&name_buf[..end])
            && CONSOLE_DLLS.iter().any(|c| dll.eq_ignore_ascii_case(c))
        {
            return true;
        }
    }
    false
}

/// Resolves the actual Xbox Series title executable inside `dir`, ensuring
/// Cesium always launches the real game binary directly and never delegates to
/// a separate launcher or bootstrapper sitting in the game folder.
pub fn resolve_game_exe(dir: &Path) -> Option<PathBuf> {
    let manifest_path = find_manifest(dir)?;
    let manifest_entries = fs::read(&manifest_path)
        .ok()
        .map(|bytes| parse_executables_xml(&decode_manifest(&bytes)))
        .unwrap_or_default();

    struct Candidate {
        path: PathBuf,
        from_manifest: bool,
        is_xbox_pe: bool,
        is_launcher_like: bool,
        is_scarlett: bool,
        is_default: bool,
        order: usize,
    }

    let mut seen: HashSet<String> = HashSet::new();
    let mut candidates: Vec<Candidate> = Vec::new();

    let norm_key = |p: &Path| {
        let s = p.display().to_string();
        if cfg!(windows) {
            s.to_ascii_lowercase()
        } else {
            s
        }
    };

    for (idx, entry) in manifest_entries.iter().enumerate() {
        if let Some(path) = resolve_rel_case_insensitive(dir, &entry.rel)
            && seen.insert(norm_key(&path))
        {
            let is_xbox_pe = is_xbox_series_pe(&path);
            candidates.push(Candidate {
                path,
                from_manifest: true,
                is_xbox_pe,
                is_launcher_like: entry.is_launcher_like,
                is_scarlett: entry.is_scarlett,
                is_default: entry.is_default,
                order: idx,
            });
        }
    }

    // Also inspect direct `.exe` files in `dir` so that if a manifest names an
    // external launcher executable (or omits `<Executable>`), an Xbox Series
    // game binary sitting beside it still takes priority under Cesium.
    if let Ok(rd) = fs::read_dir(dir) {
        let mut dir_exes: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("exe")))
            .collect();
        dir_exes.sort();
        for (idx, path) in dir_exes.into_iter().enumerate() {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if is_ignored_helper_exe(name) || !seen.insert(norm_key(&path)) {
                continue;
            }
            let is_xbox_pe = is_xbox_series_pe(&path);
            candidates.push(Candidate {
                path,
                from_manifest: false,
                is_xbox_pe,
                is_launcher_like: false,
                is_scarlett: false,
                is_default: false,
                order: manifest_entries.len() + idx,
            });
        }
    }

    // 1. Any real Xbox Series PE binary always wins over PC launchers/stubs.
    if let Some(best) = candidates
        .iter()
        .filter(|c| c.is_xbox_pe)
        .max_by_key(|c| {
            (
                !c.is_launcher_like,
                c.from_manifest,
                c.is_scarlett,
                c.is_default,
                usize::MAX - c.order,
            )
        })
    {
        return Some(best.path.clone());
    }

    // 2. Otherwise prefer resolved manifest entries (skipping launcher-like ones when possible).
    if let Some(best) = candidates
        .iter()
        .filter(|c| c.from_manifest)
        .max_by_key(|c| {
            (
                !c.is_launcher_like,
                c.is_scarlett,
                c.is_default,
                usize::MAX - c.order,
            )
        })
    {
        return Some(best.path.clone());
    }

    // 3. When the manifest has no `<Executable>` tag at all, accept a single non-helper `.exe`.
    if manifest_entries.is_empty() && candidates.len() == 1 {
        return Some(candidates.remove(0).path);
    }

    None
}

pub fn has_game_exe(dir: &Path) -> bool {
    resolve_game_exe(dir).is_some()
}

/// Validates a game folder and produces a `GameStatus` with plain-English fix
/// messages.
pub fn validate_game_dir(dir: Option<&str>) -> GameStatus {
    let Some(dir_str) = dir.map(str::trim).filter(|s| !s.is_empty()) else {
        return GameStatus {
            dir: None,
            ok: false,
            problem: Some(Problem {
                code: "not_set".into(),
                message: "No game folder is selected. Pick the folder that contains MicrosoftGame.config.".into(),
            }),
        };
    };

    let path = Path::new(dir_str);
    let owned = Some(dir_str.to_owned());

    if !path.is_dir() {
        return GameStatus {
            dir: owned,
            ok: false,
            problem: Some(Problem {
                code: "missing_folder".into(),
                message: "This folder does not exist. Pick the folder that contains MicrosoftGame.config.".into(),
            }),
        };
    }

    let Some(manifest_path) = find_manifest(path) else {
        return GameStatus {
            dir: owned,
            ok: false,
            problem: Some(Problem {
                code: "missing_manifest".into(),
                message: "This folder is missing MicrosoftGame.config. Pick a complete Xbox Series game folder.".into(),
            }),
        };
    };

    let manifest_text = fs::read(&manifest_path)
        .map(|b| decode_manifest(&b))
        .unwrap_or_default();
    if parse_title_id_xml(&manifest_text).is_none() {
        return GameStatus {
            dir: owned,
            ok: false,
            problem: Some(Problem {
                code: "invalid_manifest".into(),
                message: "MicrosoftGame.config is missing a valid TitleId. Pick a complete Xbox Series game folder.".into(),
            }),
        };
    }

    let Some(exe_path) = resolve_game_exe(path) else {
        return GameStatus {
            dir: owned,
            ok: false,
            problem: Some(Problem {
                code: "missing_exe".into(),
                message: "No game executable was found in this folder. Check that the executable named in MicrosoftGame.config is present.".into(),
            }),
        };
    };

    if fs::metadata(&exe_path).map_or(true, |m| m.len() == 0) {
        return GameStatus {
            dir: owned,
            ok: false,
            problem: Some(Problem {
                code: "empty_exe".into(),
                message: "The game executable in this folder is empty. Copy the game files again.".into(),
            }),
        };
    }

    GameStatus {
        dir: owned,
        ok: true,
        problem: None,
    }
}

/// Reads `<Game><TitleId>` from `<game_dir>\MicrosoftGame.config` as 8-digit
/// uppercase hex, falling back to `00000000`.
pub fn title_id(game_dir: Option<&str>) -> String {
    let Some(dir) = game_dir.filter(|s| !s.is_empty()) else {
        return DEFAULT_TITLE_ID.to_owned();
    };
    let Some(manifest_path) = find_manifest(Path::new(dir)) else {
        return DEFAULT_TITLE_ID.to_owned();
    };
    let Ok(bytes) = fs::read(&manifest_path) else {
        return DEFAULT_TITLE_ID.to_owned();
    };
    let text = decode_manifest(&bytes);
    parse_title_id_xml(&text).unwrap_or_else(|| DEFAULT_TITLE_ID.to_owned())
}

fn decode_manifest(bytes: &[u8]) -> String {
    if let Some(rest) = bytes.strip_prefix(&[0xFF, 0xFE]) {
        let units: Vec<u16> = rest
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        return String::from_utf16_lossy(&units);
    }
    if let Some(rest) = bytes.strip_prefix(&[0xFE, 0xFF]) {
        let units: Vec<u16> = rest
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_be_bytes(c))
            .collect();
        return String::from_utf16_lossy(&units);
    }
    let raw = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    String::from_utf8_lossy(raw).into_owned()
}

pub fn parse_title_id_xml(xml: &str) -> Option<String> {
    let lower = xml.to_ascii_lowercase();
    let open = lower.find("<titleid")?;
    let after_open = &xml[open..];
    let gt = after_open.find('>')?;
    let content_start = open + gt + 1;
    let close = lower[content_start..].find("</titleid>")?;
    let raw = xml[content_start..content_start + close].trim();
    let hex = raw
        .strip_prefix("0x")
        .or_else(|| raw.strip_prefix("0X"))
        .unwrap_or(raw)
        .trim();
    let value = u32::from_str_radix(hex, 16).ok()?;
    if value == 0 {
        None
    } else {
        Some(format!("{value:08X}"))
    }
}

/// Bounded (< 3 s) search for game folders on fixed drives and common user
/// directories, returning fully valid folders first.
pub fn scan_game_dirs() -> Vec<String> {
    let deadline = Instant::now() + SCAN_BUDGET;
    let mut seen = HashSet::new();
    let mut found: Vec<(bool, String)> = Vec::new();

    let mut record = |candidate: PathBuf| {
        if !has_game_exe(&candidate) {
            return;
        }
        let s = trim_trailing_sep(&candidate.display().to_string()).to_owned();
        let key = if cfg!(windows) {
            s.to_ascii_lowercase()
        } else {
            s.clone()
        };
        if seen.insert(key) {
            let valid = validate_game_dir(Some(&s)).ok;
            found.push((valid, s));
        }
    };

    #[cfg(windows)]
    {
        for drive in fixed_drives() {
            if Instant::now() >= deadline {
                break;
            }
            // X:\XboxGames\*\Content
            let xbox = drive.join("XboxGames");
            if let Ok(rd) = fs::read_dir(&xbox) {
                for ent in rd.flatten() {
                    if Instant::now() >= deadline {
                        break;
                    }
                    let p = ent.path();
                    if p.is_dir() {
                        record(p.join("Content"));
                        record(p);
                    }
                }
            }
            // X:\Games\*
            let games = drive.join("Games");
            if let Ok(rd) = fs::read_dir(&games) {
                for ent in rd.flatten() {
                    if Instant::now() >= deadline {
                        break;
                    }
                    let p = ent.path();
                    if p.is_dir() {
                        record(p.clone());
                        record(p.join("Content"));
                    }
                }
            }
            // Drive root children
            if let Ok(rd) = fs::read_dir(&drive) {
                for ent in rd.flatten() {
                    if Instant::now() >= deadline {
                        break;
                    }
                    let p = ent.path();
                    if p.is_dir() {
                        record(p.clone());
                        record(p.join("Content"));
                    }
                }
            }
        }
    }

    // Desktop / Downloads / Documents to depth 3
    if let Some(home) = user_home_dir() {
        for sub in ["Desktop", "Downloads", "Documents"] {
            if Instant::now() >= deadline {
                break;
            }
            walk_bounded(&home.join(sub), 3, deadline, &mut record);
        }
    }

    // Valid folders first, then deterministic ordering.
    found.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    found.into_iter().map(|(_, s)| s).collect()
}

fn walk_bounded(dir: &Path, depth: usize, deadline: Instant, record: &mut impl FnMut(PathBuf)) {
    if Instant::now() >= deadline || !dir.is_dir() {
        return;
    }
    record(dir.to_path_buf());
    if depth == 0 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        if Instant::now() >= deadline {
            break;
        }
        let Ok(ft) = ent.file_type() else {
            continue;
        };
        if !ft.is_dir() || ft.is_symlink() {
            continue;
        }
        let name = ent.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.') || name_str.eq_ignore_ascii_case("node_modules") {
            continue;
        }
        walk_bounded(&ent.path(), depth - 1, deadline, record);
    }
}

fn user_home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        std::env::var_os("USERPROFILE").map(PathBuf::from)
    }
    #[cfg(not(windows))]
    {
        std::env::var_os("HOME").map(PathBuf::from)
    }
}

#[cfg(windows)]
fn fixed_drives() -> Vec<PathBuf> {
    use windows::Win32::Storage::FileSystem::{GetDriveTypeW, GetLogicalDrives};
    use windows::core::PCWSTR;
    const DRIVE_FIXED: u32 = 3;

    let mask = unsafe { GetLogicalDrives() };
    let mut drives = Vec::new();
    for i in 0..26u8 {
        if mask & (1 << i) == 0 {
            continue;
        }
        let letter = (b'A' + i) as char;
        let root_str = format!("{letter}:\\");
        let wide: Vec<u16> = root_str.encode_utf16().chain(Some(0)).collect();
        let kind = unsafe { GetDriveTypeW(PCWSTR(wide.as_ptr())) };
        if kind == DRIVE_FIXED {
            drives.push(PathBuf::from(root_str));
        }
    }
    drives
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_EXE: &str = "title.exe";

    fn make_valid_game_dir(root: &Path) {
        fs::create_dir_all(root).unwrap();
        fs::write(root.join(SAMPLE_EXE), b"exe").unwrap();
        fs::write(
            root.join(MANIFEST_FILE),
            b"<Game><TitleId>1234ABCD</TitleId><ExecutableList><Executable Name=\"title.exe\"/></ExecutableList></Game>",
        )
        .unwrap();
    }

    #[test]
    fn validates_each_failure_mode_and_valid_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let missing = tmp.path().join("nope");
        let st = validate_game_dir(Some(missing.to_str().unwrap()));
        assert!(!st.ok);
        assert_eq!(st.problem.unwrap().code, "missing_folder");

        let g = tmp.path().join("game");
        fs::create_dir_all(&g).unwrap();
        let st = validate_game_dir(Some(g.to_str().unwrap()));
        assert!(!st.ok);
        assert_eq!(st.problem.unwrap().code, "missing_manifest");

        fs::write(g.join(MANIFEST_FILE), b"<Game></Game>").unwrap();
        let st = validate_game_dir(Some(g.to_str().unwrap()));
        assert_eq!(st.problem.unwrap().code, "invalid_manifest");

        fs::write(
            g.join(MANIFEST_FILE),
            b"<Game><TitleId>1234ABCD</TitleId><ExecutableList><Executable Name=\"title.exe\"/></ExecutableList></Game>",
        )
        .unwrap();
        let st = validate_game_dir(Some(g.to_str().unwrap()));
        assert_eq!(st.problem.unwrap().code, "missing_exe");

        fs::write(g.join(SAMPLE_EXE), b"").unwrap();
        let st = validate_game_dir(Some(g.to_str().unwrap()));
        assert_eq!(st.problem.unwrap().code, "empty_exe");

        fs::write(g.join(SAMPLE_EXE), b"exe").unwrap();
        let st = validate_game_dir(Some(g.to_str().unwrap()));
        assert!(st.ok);
        assert!(st.problem.is_none());
        assert_eq!(title_id(Some(g.to_str().unwrap())), "1234ABCD");
        assert_eq!(resolve_game_exe(&g), Some(g.join(SAMPLE_EXE)));
    }

    #[test]
    fn parses_executable_xml_and_rejects_traversal() {
        assert_eq!(
            parse_executable_xml(r#"<Game><ExecutableList><Executable Name="Bin\App.exe" Id="Game"/></ExecutableList></Game>"#).as_deref(),
            Some("Bin/App.exe")
        );
        assert_eq!(
            parse_executable_xml("<Game><Executable>title.exe</Executable></Game>").as_deref(),
            Some("title.exe")
        );
        assert_eq!(
            parse_executable_xml(r#"<Game><Executable Name="../escape.exe"/></Game>"#),
            None
        );
        assert_eq!(
            parse_executable_xml(r#"<Game><Executable Name="C:\abs.exe"/></Game>"#),
            None
        );
    }

    #[test]
    fn resolves_single_exe_fallback_when_manifest_omits_executable_tag() {
        let tmp = tempfile::tempdir().unwrap();
        let g = tmp.path().join("title");
        fs::create_dir_all(&g).unwrap();
        fs::write(g.join(MANIFEST_FILE), b"<Game><TitleId>1234ABCD</TitleId></Game>").unwrap();
        fs::write(g.join("game_main.exe"), b"exe").unwrap();
        assert_eq!(resolve_game_exe(&g), Some(g.join("game_main.exe")));
        assert!(validate_game_dir(Some(g.to_str().unwrap())).ok);
    }

    #[test]
    fn normalizes_exe_and_parent_folders() {
        let tmp = tempfile::tempdir().unwrap();
        let content = tmp.path().join("MyGame").join("Content");
        make_valid_game_dir(&content);

        // Picking the exe directly resolves to Content.
        let picked_exe = content.join(SAMPLE_EXE);
        assert_eq!(
            normalize_game_dir(picked_exe.to_str().unwrap()),
            content.to_str().unwrap()
        );

        // Picking MyGame resolves to MyGame/Content.
        assert_eq!(
            normalize_game_dir(tmp.path().join("MyGame").to_str().unwrap()),
            content.to_str().unwrap()
        );

        // Picking the outer parent with a single child resolves to MyGame/Content.
        assert_eq!(
            normalize_game_dir(tmp.path().to_str().unwrap()),
            content.to_str().unwrap()
        );
    }

    #[test]
    fn title_id_falls_back_when_missing_or_invalid() {
        assert_eq!(title_id(None), DEFAULT_TITLE_ID);
        assert_eq!(parse_title_id_xml("<Game><TitleId>0x1234abcd</TitleId></Game>").as_deref(), Some("1234ABCD"));
        assert_eq!(parse_title_id_xml("<Game></Game>"), None);
    }

    #[test]
    fn game_dir_txt_round_trip_without_bom() {
        let tmp = tempfile::tempdir().unwrap();
        write_game_dir_txt(tmp.path(), "C:\\Games\\Title\\").unwrap();
        let raw = fs::read(tmp.path().join(GAME_DIR_TXT)).unwrap();
        assert!(!raw.starts_with(&[0xEF, 0xBB, 0xBF]));
        assert_eq!(read_game_dir_txt(tmp.path()).as_deref(), Some("C:\\Games\\Title"));
    }

    fn make_synthetic_pe64(import_dll: &str) -> Vec<u8> {
        let mut buf = vec![0u8; 0x600];
        // DOS header
        buf[0..2].copy_from_slice(b"MZ");
        buf[60..64].copy_from_slice(&0x80u32.to_le_bytes());
        // PE header at 0x80
        let pe = 0x80;
        buf[pe..pe + 4].copy_from_slice(b"PE\0\0");
        buf[pe + 4..pe + 6].copy_from_slice(&0x8664u16.to_le_bytes()); // AMD64
        buf[pe + 6..pe + 8].copy_from_slice(&1u16.to_le_bytes()); // 1 section
        buf[pe + 20..pe + 22].copy_from_slice(&240u16.to_le_bytes()); // OptionalHeader64 size
        let opt = pe + 24;
        buf[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes()); // PE32+
        buf[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes
        // DataDirectory[1] (Import Table): RVA = 0x1000, Size = 40
        buf[opt + 120..opt + 124].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[opt + 124..opt + 128].copy_from_slice(&40u32.to_le_bytes());
        // Section header right after OptionalHeader
        let sec = opt + 240;
        buf[sec..sec + 6].copy_from_slice(b".idata");
        buf[sec + 8..sec + 12].copy_from_slice(&0x200u32.to_le_bytes()); // VirtualSize
        buf[sec + 12..sec + 16].copy_from_slice(&0x1000u32.to_le_bytes()); // VirtualAddress
        buf[sec + 16..sec + 20].copy_from_slice(&0x200u32.to_le_bytes()); // SizeOfRawData
        buf[sec + 20..sec + 24].copy_from_slice(&0x400u32.to_le_bytes()); // PointerToRawData
        // Import descriptor at file offset 0x400 (RVA 0x1000): Name RVA = 0x1040 (file offset 0x440)
        buf[0x400 + 12..0x400 + 16].copy_from_slice(&0x1040u32.to_le_bytes());
        let name = import_dll.as_bytes();
        buf[0x440..0x440 + name.len()].copy_from_slice(name);
        buf[0x440 + name.len()] = 0;
        buf
    }

    #[test]
    fn prioritizes_game_binary_over_folder_launcher_in_manifest_and_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let g = tmp.path().join("title");
        fs::create_dir_all(&g).unwrap();

        // Manifest lists a launcher executable first, then the actual title executable.
        fs::write(
            g.join(MANIFEST_FILE),
            br#"<Game><TitleId>1234ABCD</TitleId><ExecutableList>
                <Executable Name="title_launcher.exe" Id="Launcher"/>
                <Executable Name="title_game.exe" Id="Game" TargetDeviceFamily="Scarlett"/>
            </ExecutableList></Game>"#,
        )
        .unwrap();
        fs::write(g.join("title_launcher.exe"), b"stub").unwrap();
        fs::write(g.join("title_game.exe"), b"stub").unwrap();
        assert_eq!(resolve_game_exe(&g), Some(g.join("title_game.exe")));
        assert_eq!(
            parse_executable_xml(
                r#"<Game><ExecutableList><Executable Name="foo_launcher.exe"/><Executable Name="bar.exe" Default="true"/></ExecutableList></Game>"#
            )
            .as_deref(),
            Some("bar.exe")
        );

        // Even when MicrosoftGame.config only names a PC launcher exe, an Xbox Series PE
        // importing d3d12_xs.dll in the same folder takes priority under Cesium.
        let g2 = tmp.path().join("title_pe");
        fs::create_dir_all(&g2).unwrap();
        fs::write(
            g2.join(MANIFEST_FILE),
            br#"<Game><TitleId>1234ABCD</TitleId><ExecutableList><Executable Name="folder_launcher.exe"/></ExecutableList></Game>"#,
        )
        .unwrap();
        fs::write(g2.join("folder_launcher.exe"), make_synthetic_pe64("kernel32.dll")).unwrap();
        fs::write(g2.join("real_title.exe"), make_synthetic_pe64("d3d12_xs.dll")).unwrap();
        assert!(!is_xbox_series_pe(&g2.join("folder_launcher.exe")));
        assert!(is_xbox_series_pe(&g2.join("real_title.exe")));
        assert_eq!(resolve_game_exe(&g2), Some(g2.join("real_title.exe")));
    }
}
