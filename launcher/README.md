# Cesium launcher

Windows installer and launcher for Cesium, replacing manual batch scripts. One binary handles three jobs:

- Setup: `Cesium-Setup-<version>.exe` is `Cesium.exe` with the compressed runtime appended. It installs per user (no admin) to `%LOCALAPPDATA%\Programs\Cesium` or into an existing folder so saves and shader cache stay put. Running a newer installer updates in place (offering to close running Cesium apps automatically) and rolls back on failure. Running an installer whose version matches the installed copy shows a menu to Open Cesium, Repair installation, or Uninstall Cesium.
- Launcher: detects the GPU, memory, CPU, monitors, and controllers, picks matching defaults, and writes them to `settings.ini` / `menu_style.ini` so the in-game `F10` menu stays editable. Works both from an installed folder (`Cesium.exe` + `bin\cesium.exe`) and directly from a source build (`target\release\cesium.exe` + `target\shader-replace`).
- Uninstall: from Apps & features or from the setup menu. Saves stay unless the user checks the box.
- Standalone cleaner: `Remove Cesium.exe` (`remover/`) is a lightweight native Win32 executable (no WebView2 dependency) that can be downloaded separately when the app or installers are broken. It asks for confirmation, shows every trace found, and removes all Cesium folders, AppData/WebView2 caches, shortcuts, temp files, and Windows registry entries without touching game files.

Build instructions: see [BUILDING.md](BUILDING.md) or run `..\build.ps1` from the repository root.

## Layout

| Path | What |
|---|---|
| `crates/api` | Types shared by Rust and the UI (serde, camelCase) |
| `crates/setup` | Payload, install/update/rollback, uninstall, shortcuts, registry |
| `crates/core` | Hardware, auto settings, INI editing, game folder, play, tools |
| `pack/` | `cesium-pack`: appends the runtime to the launcher exe |
| `remover/` | `Remove Cesium.exe`: lightweight native cleanup tool (no WebView2) |
| `src/main.rs` | Tauri commands and windows |
| `ui/` | Plain HTML/CSS/JS, no build step |

## Working on the UI

The UI runs in a normal browser against `ui/lib/mock.js`:

```sh
python3 -m http.server -d ui 8765
# http://127.0.0.1:8765/setup.html?scenario=upgrade
#   fresh | legacy | upgrade | same | downgrade | blocked | fail, or ?mode=uninstall
# http://127.0.0.1:8765/index.html?scenario=first
#   first | ready | crash | running | nogame | unsupported
```

`cargo test --workspace` runs the Rust tests on any OS. Windows-only code is checked with `cargo check --workspace --target x86_64-pc-windows-gnu`. `cargo run -p cesium-launcher-core --example dump_state` prints what the launcher shows for the built-in dev machine.

## License

Licensed under GPL-3.0-or-later with an additional permission under GPLv3 Section 7 for linking and embedding the Microsoft Edge WebView2 SDK loader (`WebView2Loader`). See [LICENSE-EXCEPTION](LICENSE-EXCEPTION) and [../CREDITS.md](../CREDITS.md).
