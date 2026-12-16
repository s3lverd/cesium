#!/usr/bin/env python3
"""Unit tests for tools/compliance/check_cleanroom.py."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

import check_cleanroom


class CleanroomGuardTests(unittest.TestCase):
    def make_tree(self, files: dict[str, str | bytes]) -> tempfile.TemporaryDirectory[str]:
        td = tempfile.TemporaryDirectory()
        root = pathlib.Path(td.name)
        for rel, content in files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                p.write_bytes(content)
            else:
                p.write_text(content, encoding="utf-8")
        return td

    def test_clean_tree_passes(self) -> None:
        with self.make_tree({
            "README.md": "Generic compatibility layer using MicrosoftGame.config.\n",
            "crates/cesium-gpu/src/mvfg.hlsl": "// clean shader\n",
            "crates/cesium-formats/src/bcpack-tables.bin": b"\x00\x01",
            "src/test.rs": 'let p = r"C:\\Users\\alice\\cache";\n',
        }) as d:
            errors = check_cleanroom.audit_repo(pathlib.Path(d), use_git=False)
            self.assertEqual(errors, [])

    def test_blocks_banned_paths_and_hlsl(self) -> None:
        with self.make_tree({
            "shaders/replace/foo.hlsl": "// bad\n",
            "crates/cesium-game/src/early_pipelines/dump.txt": "0x1234\n",
            "crates/cesium-hle/src/weather.rs": "// bad\n",
            "crates/cesium-gpu/src/extra.hlsl": "// unallowlisted\n",
        }) as d:
            errors = check_cleanroom.audit_repo(pathlib.Path(d), use_git=False)
            joined = "\n".join(errors)
            self.assertIn("shaders/replace/", joined)
            self.assertIn("early_pipelines/", joined)
            self.assertIn("weather.rs", joined)
            self.assertIn("extra.hlsl", joined)

    def test_blocks_banned_binaries_and_sdk_headers(self) -> None:
        with self.make_tree({
            "data/sample.rpf": b"RPF",
            "bin/foo.dxil": b"DXBC",
            "crates/foo/unknown.bin": b"\x00",
            "include/xdspaudio.h": "// sdk\n",
        }) as d:
            errors = check_cleanroom.audit_repo(pathlib.Path(d), use_git=False)
            joined = "\n".join(errors)
            self.assertIn(".rpf", joined)
            self.assertIn(".dxil", joined)
            self.assertIn("unknown.bin", joined)
            self.assertIn("xdspaudio.h", joined)

    def test_blocks_trademarks_gpl3_only_and_personal_paths(self) -> None:
        with self.make_tree({
            "docs/note.md": "Open game_scarlett_master.exe or ttdb_graphics.ttpf.\n",
            "src/mod.rs": "// Licensed GPL-3.0-only\nlet x = \"/Users/johndoe/secret\";\n",
        }) as d:
            errors = check_cleanroom.audit_repo(pathlib.Path(d), use_git=False)
            joined = "\n".join(errors)
            self.assertIn("game_scarlett", joined)
            self.assertIn("GPL-3.0-only", joined)
            self.assertIn("/Users/johndoe", joined)

    def test_blocks_oversized_shader_code_patch_blob(self) -> None:
        words = ", ".join(f"0x{i:08X}" for i in range(30))
        with self.make_tree({
            "crates/cesium-shader/src/emit/by_hash/code.rs": (
                f"CodePatch::Range {{ from: 0, to: 120, words: &[{words}] }}\n"
            ),
        }) as d:
            errors = check_cleanroom.audit_repo(pathlib.Path(d), use_git=False)
            self.assertEqual(len(errors), 1)
            self.assertIn("exceeds 24 dwords", errors[0])

    def test_real_repository_is_clean(self) -> None:
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        errors = check_cleanroom.audit_repo(repo_root, use_git=True)
        self.assertEqual(errors, [], "\n".join(errors))


if __name__ == "__main__":
    unittest.main()
