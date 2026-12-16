#!/usr/bin/env python3
"""Clean-room, DMCA, trademark, and GPL-3.0-or-later repository guardrails.

Scans tracked repository files (or a directory with --no-git) and exits non-zero
if any disallowed binary/archive, leaked SDK header, removed title-specific dump,
trademarked/infringing string, incompatible GPL-3.0-only license tag, oversized
literal shader patch blob, or leaked personal home path is detected.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys

BANNED_PATHS = (
    "shaders/replace/",
    "crates/cesium-game/src/early_pipelines/",
    "crates/cesium-hle/src/actionnames.rs",
    "crates/cesium-hle/src/inputnames.rs",
    "crates/cesium-hle/src/weather.rs",
    "crates/cesium-gpu/src/dof.rs",
    "docs/weather.md",
)

ALLOWED_HLSL = frozenset({
    "crates/cesium-gpu/src/mvfg.hlsl",
    "crates/cesium-gpu/src/nis/NIS_Main.hlsl",
})

ALLOWED_BIN = frozenset({
    "crates/cesium-formats/src/bcpack-tables.bin",
})

BANNED_EXTENSIONS = frozenset({
    ".exe", ".dll", ".pdb", ".rpf", ".ttpf", ".xvd", ".xvc",
    ".dxil", ".cso", ".spv", ".so", ".dylib", ".sys", ".msi",
    ".cab", ".zip", ".7z", ".rar", ".iso", ".scr", ".com",
})

BANNED_SDK_HEADERS = frozenset({
    "xdspaudio.h", "d3d12_xs.h", "d3d12x.h", "xgame.h",
    "xgameruntime.h", "xstore.h", "xuser.h",
})

TEXT_SKIP_SUFFIXES = frozenset({
    ".bin", ".png", ".ico", ".icns", ".ttf", ".otf", ".woff", ".woff2", ".lock",
})

BANNED_CONTENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("trademark/title-specific string", re.compile(
        r"game_scarlett|appdata0\.rpf|common\.rpf|levels\.rpf|update\.rpf|"
        r"ttdb_graphics|34_411_776|34,411,776|7952987a|"
        r"\bgta\s*6\b|\bgta\s*vi\b|grand\s+theft|\brockstar\b|take-?two|"
        r"\bleonida\b|vice\s+city|vicehook|vicemenu|worldsmith|story000|"
        r"americaslauncher|vi-patch|vi-ultrawide|victory\.exe|\bfoxhound\b|"
        r"ps5-gta6|gtahub\.st|fluxer\.gg|gamingwithhomie|\bz-rox\b|\bDARNER_",
        re.IGNORECASE,
    )),
    ("leaked SDK header reference", re.compile(
        r"\b(?:xdspaudio|d3d12_xs|xgameruntime)\.h\b",
        re.IGNORECASE,
    )),
)

GPL3_ONLY_RE = re.compile(r"\bGPL-3\.0-only\b", re.IGNORECASE)

HOME_PATH_RE = re.compile(r"(?:/Users/|/home/|C:\\Users\\|C:/Users/)([A-Za-z0-9._-]+)")
ALLOWED_SYNTHETIC_USERS = frozenset({
    "alice", "bob", "example", "you", "user", "me", "steamuser",
    "host-user", "another-user", "player", "private", "someone",
    "public", "cesium", "smith", "jane", "o", "u", "x", "y", "a", "t",
    "name", "tést-user",
})

CONTENT_EXEMPT_PATHS = frozenset({
    "AGENTS.md",
    ".gitignore",
    "tools/compliance/check_cleanroom.py",
    "tools/compliance/test_check_cleanroom.py",
})


def list_files(root: pathlib.Path, use_git: bool) -> list[str]:
    if use_git:
        out = subprocess.check_output(
            ["git", "-C", str(root), "ls-files"],
            text=True,
        )
        return [line.strip() for line in out.splitlines() if line.strip()]
    files: list[str] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if any(part in (".git", "target", "node_modules") for part in p.relative_to(root).parts):
            continue
        files.append(rel)
    return files


def check_code_rs_blob_sizes(root: pathlib.Path, rel: str, text: str) -> list[str]:
    errors: list[str] = []
    stripped = "\n".join(re.sub(r"//.*", "", line) for line in text.splitlines())
    for m in re.finditer(r"words\s*:\s*&\[([^\]]*)\]", stripped):
        words = re.findall(r"0x[0-9a-fA-F_]+", m.group(1))
        if len(words) > 24:
            line_no = stripped[: m.start()].count("\n") + 1
            errors.append(
                f"{rel}:{line_no}: inline shader patch literal exceeds 24 dwords ({len(words)} words); "
                "use CodePatch::Sparse or CodePatch::Rewrite"
            )
    return errors


def audit_repo(root: pathlib.Path, use_git: bool = True) -> list[str]:
    errors: list[str] = []
    files = list_files(root, use_git=use_git)

    for rel in files:
        lower = rel.lower()
        name_lower = pathlib.PurePosixPath(rel).name.lower()
        suffix = pathlib.PurePosixPath(rel).suffix.lower()

        # 1. Banned directories / removed artifacts.
        for banned in BANNED_PATHS:
            if banned.endswith("/") and (lower.startswith(banned) or lower == banned.rstrip("/")):
                errors.append(f"{rel}: banned clean-room path prefix `{banned}`")
            elif not banned.endswith("/") and lower == banned:
                errors.append(f"{rel}: banned removed artifact `{banned}`")

        # 2. HLSL allowlist.
        if suffix in (".hlsl", ".hlsli") and rel not in ALLOWED_HLSL:
            errors.append(f"{rel}: unallowlisted HLSL shader file")

        # 3. Binary & archive guard.
        if suffix in BANNED_EXTENSIONS:
            errors.append(f"{rel}: banned binary/archive extension `{suffix}`")
        if suffix == ".bin" and rel not in ALLOWED_BIN:
            errors.append(f"{rel}: unallowlisted .bin file")

        # 4. SDK header filename guard.
        if name_lower in BANNED_SDK_HEADERS or name_lower.startswith("xbl_") and suffix == ".h":
            errors.append(f"{rel}: banned proprietary SDK header filename")

        if suffix in TEXT_SKIP_SUFFIXES or rel in CONTENT_EXEMPT_PATHS:
            continue

        full = root / rel
        if not full.is_file():
            continue
        try:
            text = full.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        # 5. Banned content terms.
        for label, pat in BANNED_CONTENT_PATTERNS:
            for i, line in enumerate(text.splitlines(), 1):
                m = pat.search(line)
                if m:
                    errors.append(f"{rel}:{i}: disallowed {label}: `{m.group(0)}`")

        # 6. GPL-3.0-only incompatibility check.
        for i, line in enumerate(text.splitlines(), 1):
            if GPL3_ONLY_RE.search(line):
                errors.append(f"{rel}:{i}: incompatible GPL-3.0-only reference (repo is GPL-3.0-or-later)")

        # 7. Oversized literal word blobs in by_hash/code.rs.
        if rel == "crates/cesium-shader/src/emit/by_hash/code.rs":
            errors.extend(check_code_rs_blob_sizes(root, rel, text))

        # 8. Personal home path leak check.
        for i, line in enumerate(text.splitlines(), 1):
            for m in HOME_PATH_RE.finditer(line):
                user = m.group(1)
                if user.lower() not in ALLOWED_SYNTHETIC_USERS and not user.startswith("<") and user != "..":
                    errors.append(f"{rel}:{i}: possible leaked personal home path `{m.group(0)}`")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[2],
        help="Repository root to audit (defaults to repo containing this script).",
    )
    parser.add_argument(
        "--no-git",
        action="store_true",
        help="Walk directory tree instead of using `git ls-files`.",
    )
    args = parser.parse_args(argv)
    errors = audit_repo(args.root, use_git=not args.no_git)
    if errors:
        for err in errors:
            print(f"::error::{err}", file=sys.stderr)
        print(f"clean-room compliance audit failed with {len(errors)} violation(s).", file=sys.stderr)
        return 1
    print("Clean-room compliance audit passed with 0 violations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
