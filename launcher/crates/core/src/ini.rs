//! Comment- and encoding-preserving INI editor for `settings.ini`,
//! `menu_style.ini`, and `controls.ini`.

use std::borrow::Cow;
use std::fs;
use std::io;
use std::path::Path;

/// Detected text encoding of an INI file, preserved on write-back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    Utf8,
    Utf8Bom,
    Utf16Le,
    Utf16Be,
}

/// Detected line ending style, preserved on write-back (CRLF for new files).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineEnding {
    Crlf,
    Lf,
}

impl LineEnding {
    fn as_str(self) -> &'static str {
        match self {
            Self::Crlf => "\r\n",
            Self::Lf => "\n",
        }
    }
}

/// An in-memory INI document that preserves comments, unknown keys, ordering,
/// inline comments, BOM/encoding, and line endings.
#[derive(Debug, Clone)]
pub struct IniFile {
    encoding: Encoding,
    line_ending: LineEnding,
    lines: Vec<String>,
    dirty: bool,
}

impl IniFile {
    /// Creates an empty INI file (UTF-8 without BOM, CRLF).
    pub fn new() -> Self {
        Self {
            encoding: Encoding::Utf8,
            line_ending: LineEnding::Crlf,
            lines: Vec::new(),
            dirty: false,
        }
    }

    /// Loads an INI file from disk. Returns an empty document if the file does
    /// not exist.
    pub fn load(path: &Path) -> io::Result<Self> {
        match fs::read(path) {
            Ok(bytes) => Ok(Self::from_bytes(&bytes)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Self::new()),
            Err(e) => Err(e),
        }
    }

    /// Decodes an INI file from raw bytes (UTF-8 with/without BOM, UTF-16 LE/BE).
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let (encoding, text) = decode_bytes(bytes);
        let line_ending = detect_line_ending(&text);
        let lines = split_lines(&text);
        Self {
            encoding,
            line_ending,
            lines,
            dirty: false,
        }
    }

    /// Encodes the document back to bytes using its original encoding and line endings.
    pub fn to_bytes(&self) -> Vec<u8> {
        let nl = self.line_ending.as_str();
        let mut text = self.lines.join(nl);
        if !self.lines.is_empty() {
            text.push_str(nl);
        }
        encode_text(&text, self.encoding)
    }

    #[cfg(test)]
    pub fn encoding(&self) -> Encoding {
        self.encoding
    }

    #[cfg(test)]
    pub fn line_ending(&self) -> LineEnding {
        self.line_ending
    }

    /// Reads the value of `key` regardless of section. If the key appears more
    /// than once, the last occurrence wins (matching the runtime parser).
    pub fn get(&self, key: &str) -> Option<&str> {
        let mut found = None;
        for line in &self.lines {
            if let Some((k, v)) = parse_entry(line)
                && k == key
            {
                found = Some(v);
            }
        }
        found
    }

    /// Updates `key` in place (at its last occurrence, preserving inline comments),
    /// or inserts it at the end of `[section]` (creating the section if missing),
    /// or appends it at the end for flat files (`section == None`).
    ///
    /// Returns `true` if the document actually changed.
    pub fn set(&mut self, key: &str, value: &str, section: Option<&str>) -> bool {
        if self.get(key) == Some(value) {
            return false;
        }
        let formatted = format!("{key} = {}", format_value(value));
        if let Some(idx) = self
            .lines
            .iter()
            .rposition(|l| parse_entry(l).is_some_and(|(k, _)| k == key))
        {
            let indent = leading_whitespace(&self.lines[idx]);
            let new_line = match inline_comment(&self.lines[idx]) {
                Some(comment) => format!("{indent}{formatted} {comment}"),
                None => format!("{indent}{formatted}"),
            };
            self.lines[idx] = new_line;
            self.dirty = true;
            return true;
        }

        match section {
            Some(sec) => {
                let header = format!("[{sec}]");
                if let Some(start) = self
                    .lines
                    .iter()
                    .position(|l| section_name(l).is_some_and(|n| n.eq_ignore_ascii_case(sec)))
                {
                    let end = self.lines[start + 1..]
                        .iter()
                        .position(|l| section_name(l).is_some())
                        .map_or(self.lines.len(), |n| start + 1 + n);
                    let after = (start + 1..end)
                        .rev()
                        .find(|&i| parse_entry(&self.lines[i]).is_some())
                        .unwrap_or(start);
                    self.lines.insert(after + 1, formatted);
                } else {
                    if !self.lines.is_empty() && !self.lines.last().is_some_and(|l| l.trim().is_empty()) {
                        self.lines.push(String::new());
                    }
                    self.lines.push(header);
                    self.lines.push(formatted);
                }
            }
            None => {
                self.lines.push(formatted);
            }
        }
        self.dirty = true;
        true
    }

    /// Writes the document atomically (temp file + rename) if modified, or
    /// unconditionally if `force` is true.
    pub fn save_if_dirty(&mut self, path: &Path) -> io::Result<bool> {
        if !self.dirty {
            return Ok(false);
        }
        write_atomic(path, &self.to_bytes())?;
        self.dirty = false;
        Ok(true)
    }
}

impl Default for IniFile {
    fn default() -> Self {
        Self::new()
    }
}

/// Writes `bytes` atomically via a sibling temporary file and rename.
/// The name in a `[section]` line, allowing a trailing `; comment` or
/// `# comment` after the bracket.
fn section_name(line: &str) -> Option<&str> {
    let t = line.trim();
    let rest = t.strip_prefix('[')?;
    let close = rest.find(']')?;
    let tail = rest[close + 1..].trim();
    if !(tail.is_empty() || tail.starts_with(';') || tail.starts_with('#')) {
        return None;
    }
    Some(rest[..close].trim())
}

pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".to_owned());
    // Unique per write: two threads saving at once must not share a temp file.
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp_name = format!(".{file_name}.{}.{seq}.tmp", std::process::id());
    let tmp_path = path.with_file_name(tmp_name);
    fs::write(&tmp_path, bytes)?;
    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    Ok(())
}

fn decode_bytes(bytes: &[u8]) -> (Encoding, String) {
    if let Some(rest) = bytes.strip_prefix(&[0xFF, 0xFE]) {
        let units: Vec<u16> = rest
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        return (Encoding::Utf16Le, String::from_utf16_lossy(&units));
    }
    if let Some(rest) = bytes.strip_prefix(&[0xFE, 0xFF]) {
        let units: Vec<u16> = rest
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_be_bytes(c))
            .collect();
        return (Encoding::Utf16Be, String::from_utf16_lossy(&units));
    }
    if let Some(rest) = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        return (Encoding::Utf8Bom, String::from_utf8_lossy(rest).into_owned());
    }
    let text = String::from_utf8_lossy(bytes);
    if let Some(stripped) = text.strip_prefix('\u{FEFF}') {
        return (Encoding::Utf8Bom, stripped.to_owned());
    }
    (Encoding::Utf8, text.into_owned())
}

fn encode_text(text: &str, encoding: Encoding) -> Vec<u8> {
    match encoding {
        Encoding::Utf8 => text.as_bytes().to_vec(),
        Encoding::Utf8Bom => {
            let mut out = Vec::with_capacity(3 + text.len());
            out.extend_from_slice(&[0xEF, 0xBB, 0xBF]);
            out.extend_from_slice(text.as_bytes());
            out
        }
        Encoding::Utf16Le => {
            let mut out = Vec::with_capacity(2 + text.len() * 2);
            out.extend_from_slice(&[0xFF, 0xFE]);
            for unit in text.encode_utf16() {
                out.extend_from_slice(&unit.to_le_bytes());
            }
            out
        }
        Encoding::Utf16Be => {
            let mut out = Vec::with_capacity(2 + text.len() * 2);
            out.extend_from_slice(&[0xFE, 0xFF]);
            for unit in text.encode_utf16() {
                out.extend_from_slice(&unit.to_be_bytes());
            }
            out
        }
    }
}

fn detect_line_ending(text: &str) -> LineEnding {
    if text.contains("\r\n") {
        LineEnding::Crlf
    } else if text.contains('\n') {
        LineEnding::Lf
    } else {
        LineEnding::Crlf
    }
}

fn split_lines(text: &str) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    text.lines().map(ToOwned::to_owned).collect()
}

fn leading_whitespace(line: &str) -> &str {
    let trimmed = line.trim_start();
    &line[..line.len() - trimmed.len()]
}

/// Splits the text after `=` into `(value, Option<inline_comment_byte_offset>)`,
/// matching `crates/cesium-hle/src/settings/file.rs`.
fn split_value(value: &str) -> (&str, Option<usize>) {
    let start = value.len() - value.trim_start().len();
    if let Some(rest) = value[start..].strip_prefix('"') {
        let mut quotes = rest.match_indices('"').map(|(at, _)| at);
        let end = quotes
            .clone()
            .find(|&at| rest[at + 1..].trim_start().starts_with([';', '#']))
            .or_else(|| quotes.next_back().filter(|&at| rest[at + 1..].trim().is_empty()));
        if let Some(end) = end {
            let after = start + 1 + end + 1;
            let comment = value[after..].find([';', '#']).map(|at| after + at);
            return (&rest[..end], comment);
        }
    }
    let comment = value.find([';', '#']);
    (value[..comment.unwrap_or(value.len())].trim(), comment)
}

fn format_value(value: &str) -> Cow<'_, str> {
    if value.contains([';', '#']) || value.trim() != value || value.starts_with('"') {
        format!("\"{value}\"").into()
    } else {
        value.into()
    }
}

fn parse_entry(line: &str) -> Option<(&str, &str)> {
    let t = line.trim();
    if t.is_empty() || t.starts_with([';', '#', '[']) {
        return None;
    }
    let (key, value) = t.split_once('=')?;
    let key = key.trim();
    if key.is_empty() {
        return None;
    }
    Some((key, split_value(value).0))
}

fn inline_comment(line: &str) -> Option<&str> {
    let (_, value) = line.split_once('=')?;
    let at = split_value(value).1?;
    Some(value[at..].trim_end())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_preserves_comments_unknown_keys_ordering_and_crlf() {
        let src = "; Header comment\r\n[picture]\r\n# inline note above\r\nresolution = 1920x1080 ; user choice\r\nunknown_custom_key = 42\r\n\r\n[layer]\r\npreload_threads = high\r\n";
        let mut ini = IniFile::from_bytes(src.as_bytes());
        assert_eq!(ini.encoding(), Encoding::Utf8);
        assert_eq!(ini.line_ending(), LineEnding::Crlf);
        assert_eq!(ini.get("resolution"), Some("1920x1080"));
        assert_eq!(ini.get("unknown_custom_key"), Some("42"));
        assert_eq!(ini.get("preload_threads"), Some("high"));

        // Update in place preserves inline comment and unknown key.
        assert!(ini.set("resolution", "2560x1440", Some("picture")));
        // Setting same value again is a no-op.
        assert!(!ini.set("resolution", "2560x1440", Some("picture")));
        // Insert new key into existing [picture] section.
        assert!(ini.set("upscaler", "dlss", Some("picture")));
        // Insert key into a section that does not exist yet.
        assert!(ini.set("extra", "1", Some("custom")));

        let out = String::from_utf8(ini.to_bytes()).unwrap();
        assert!(out.contains("\r\n"));
        assert!(!out.replace("\r\n", "").contains('\n'));
        assert!(out.starts_with("; Header comment\r\n[picture]\r\n# inline note above\r\n"));
        assert!(out.contains("resolution = 2560x1440 ; user choice\r\n"));
        assert!(out.contains("unknown_custom_key = 42\r\nupscaler = dlss\r\n"));
        assert!(out.contains("[layer]\r\npreload_threads = high\r\n\r\n[custom]\r\nextra = 1\r\n"));
    }

    #[test]
    fn utf8_bom_and_utf16_le_be_round_trip() {
        // UTF-8 with BOM
        let mut utf8_bom = vec![0xEF, 0xBB, 0xBF];
        utf8_bom.extend_from_slice(b"console = series-s\r\ncontrols = auto\r\n");
        let mut ini = IniFile::from_bytes(&utf8_bom);
        assert_eq!(ini.encoding(), Encoding::Utf8Bom);
        assert_eq!(ini.get("console"), Some("series-s"));
        ini.set("console", "series-x", None);
        let written = ini.to_bytes();
        assert!(written.starts_with(&[0xEF, 0xBB, 0xBF]));
        let reparsed = IniFile::from_bytes(&written);
        assert_eq!(reparsed.encoding(), Encoding::Utf8Bom);
        assert_eq!(reparsed.get("console"), Some("series-x"));
        assert_eq!(reparsed.get("controls"), Some("auto"));

        // UTF-16 LE
        let text = "[picture]\r\nresolution = 1920x1080\r\n";
        let mut utf16_le = vec![0xFF, 0xFE];
        for u in text.encode_utf16() {
            utf16_le.extend_from_slice(&u.to_le_bytes());
        }
        let mut ini = IniFile::from_bytes(&utf16_le);
        assert_eq!(ini.encoding(), Encoding::Utf16Le);
        assert_eq!(ini.get("resolution"), Some("1920x1080"));
        ini.set("resolution", "2560x1440", Some("picture"));
        let written = ini.to_bytes();
        assert!(written.starts_with(&[0xFF, 0xFE]));
        let reparsed = IniFile::from_bytes(&written);
        assert_eq!(reparsed.encoding(), Encoding::Utf16Le);
        assert_eq!(reparsed.get("resolution"), Some("2560x1440"));

        // UTF-16 BE
        let mut utf16_be = vec![0xFE, 0xFF];
        for u in text.encode_utf16() {
            utf16_be.extend_from_slice(&u.to_be_bytes());
        }
        let mut ini = IniFile::from_bytes(&utf16_be);
        assert_eq!(ini.encoding(), Encoding::Utf16Be);
        assert_eq!(ini.get("resolution"), Some("1920x1080"));
        ini.set("hdr", "on", Some("picture"));
        let written = ini.to_bytes();
        assert!(written.starts_with(&[0xFE, 0xFF]));
        let reparsed = IniFile::from_bytes(&written);
        assert_eq!(reparsed.encoding(), Encoding::Utf16Be);
        assert_eq!(reparsed.get("hdr"), Some("on"));
    }

    #[test]
    fn last_occurrence_wins_across_sections() {
        let src = "[picture]\nresolution = 1920x1080\n[layer]\nresolution = 2560x1440\n";
        let mut ini = IniFile::from_bytes(src.as_bytes());
        assert_eq!(ini.line_ending(), LineEnding::Lf);
        assert_eq!(ini.get("resolution"), Some("2560x1440"));
        ini.set("resolution", "3840x2160", Some("picture"));
        assert_eq!(ini.get("resolution"), Some("3840x2160"));
        let out = String::from_utf8(ini.to_bytes()).unwrap();
        assert!(out.contains("[picture]\nresolution = 1920x1080\n[layer]\nresolution = 3840x2160\n"));
    }

    #[test]
    fn flat_file_appends_new_keys_and_quotes_special_values() {
        let mut ini = IniFile::new();
        assert_eq!(ini.line_ending(), LineEnding::Crlf);
        ini.set("console", "series-s", None);
        ini.set("note", "a;b", None);
        let bytes = ini.to_bytes();
        let reparsed = IniFile::from_bytes(&bytes);
        assert_eq!(reparsed.get("console"), Some("series-s"));
        assert_eq!(reparsed.get("note"), Some("a;b"));
    }

    #[test]
    fn inserts_under_section_with_inline_comment() {
        let mut f = IniFile::from_bytes(b"[picture] ; graphics\r\nresolution = 1920x1080\r\n[layer]\r\npreload_threads = high\r\n");
        f.set("hdr", "on", Some("picture"));
        let out = String::from_utf8(f.to_bytes()).unwrap();
        let pic = out.find("[picture]").unwrap();
        let hdr = out.find("hdr = on").unwrap();
        let layer = out.find("[layer]").unwrap();
        assert!(pic < hdr && hdr < layer, "{out}");
    }
}
