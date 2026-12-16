# Building Cesium Setup

`Cesium-Setup-<version>.exe` is a single-file Windows installer built by appending a compressed runtime archive and a 32-byte trailer to the compiled `Cesium.exe` launcher binary.

## Prerequisites

### Windows (canonical release build)
- Rust toolchain with the `x86_64-pc-windows-msvc` target and Visual Studio C++ Build Tools.
- Git on `PATH` (used to stamp version, commit, branch, and commit timestamp).
- An extracted Cesium release folder containing `bin\cesium.exe`, `bin\D3D12\`, `bin\dlss\`, and `bin\fsr\`. User-data folders (`data\`, `cache\`, `logs\`, `mods\`, `*.bat`, `game-dir.txt`, etc.) are automatically skipped during packing.

### macOS / Linux (cross-build)
- Rust toolchain plus `rustup target add x86_64-pc-windows-msvc` and `cargo-xwin` (`cargo install cargo-xwin`).

## Building on Windows

Run `build.ps1` from the `launcher\` folder:

```powershell
.\build.ps1 -RuntimeDir C:\path\to\extracted-cesium-release
```

Output is written to `dist\Cesium-Setup-<version>.exe` (where `<version>` defaults to the UTC date and time of `HEAD`, `YYYY.M.D.HHMM`) alongside the standalone cleanup tool `dist\Remove Cesium.exe`.

### Optional overlays
- `-BuildCesium`: compiles `cesium.exe` in release mode from the repository root (`cargo build --release -p cesium`) and replaces `bin\cesium.exe` in the packed setup.
- `-CesiumExe <path>`: replaces `bin\cesium.exe` with a specific prebuilt binary.
- `-Version <ver>` / `-Out <path>` / `-OutRemover <path>`: override the version string or output paths.
- `-RemoverOnly`: builds only `dist\Remove Cesium.exe` without requiring `-RuntimeDir`.

Example with a fresh `cesium.exe` build:

```powershell
.\build.ps1 -RuntimeDir C:\path\to\extracted-cesium-release -BuildCesium
```

## Building on macOS / Linux

```bash
./build.sh --runtime-dir /path/to/extracted-cesium-release
```

Supports `--build-cesium`, `--cesium-exe <path>`, `--version <ver>`, `--out <path>`, `--out-remover <path>`, and `--remover-only`. If `cargo-xwin` is not installed, `build.sh` prints installation instructions and stops.

## Running an unsigned setup executable (Windows SmartScreen)

Release setup executables are unsigned. When a user double-clicks `Cesium-Setup-<version>.exe` for the first time, Microsoft Defender SmartScreen may show a blue **"Windows protected your PC"** prompt:

1. Click **More info**.
2. Confirm the file name matches the release you downloaded.
3. Click **Run anyway**.

Users can verify the download before running it with PowerShell:

```powershell
Get-FileHash .\Cesium-Setup-<version>.exe -Algorithm SHA256
```
