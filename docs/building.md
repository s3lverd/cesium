# Building from source

Requirements: Windows 10/11 x64, Rust via [rustup](https://rustup.rs) (installs the toolchain pinned in `rust-toolchain.toml`), Visual Studio 2022 C++ Build Tools, and the Windows 10/11 SDK (`dxc.exe`).

## Quick build (engine + launcher)

From the repository root:

```powershell
.\build.ps1
```

This builds `cesium.exe`, builds `launcher\` (`Cesium.exe`), and stages a ready-to-run folder at `dist\Cesium\`. Open `dist\Cesium\Cesium.exe` to configure and launch the game.

Optional flags on `.\build.ps1`:

- `-SdkDir <path>`: copies redistributable `D3D12\`, `dlss\`, and `fsr\` folders (from `<path>\bin\*` or `<path>\*`) into `dist\Cesium\bin\`.
- `-Avx2`: builds a portable `x86-64-v3` binary for CPUs without AVX-512.
- `-Pack`: also creates a single-file `dist\Cesium-Setup-<version>.exe` installer.
- `-OutDir <path>`: changes the staged output folder (defaults to `dist\Cesium`).

You can also run the launcher straight from `launcher\` (`cargo run` or `launcher\target\release\Cesium.exe`) after running `cargo build --release -p cesium`: it finds `target\release\cesium.exe` automatically and stores runtime state in `<repo>\run\`.

## Manual workspace build and tests

```powershell
cargo test --workspace
cargo build --release -p cesium
```

For the launcher workspace:

```powershell
cargo test --manifest-path launcher\Cargo.toml --workspace
```

## Building for a CPU without AVX-512

rustc targets generic x86-64 by default. If your environment enables host-native codegen (`$env:RUSTFLAGS = '-C target-cpu=native'` or the same in `.cargo\config.toml`), binaries built on an AVX-512 CPU (Ryzen 7000 and newer, Intel 11th-gen desktop) crash on AVX2-only CPUs with `0xC000001D` (invalid instruction) before writing a log. Pin `x86-64-v3` when building for those CPUs:

```powershell
$previous = $env:RUSTFLAGS
$env:RUSTFLAGS = "$previous -C target-cpu=x86-64-v3"
cargo build --release -p cesium
$env:RUSTFLAGS = $previous
```

Cargo reads `CARGO_ENCODED_RUSTFLAGS` ahead of `RUSTFLAGS`. If you already set it, append there using the unit separator `0x1f` (`[char]0x1f` in PowerShell), with `-C` and its value as separate arguments:

```powershell
$sep = [char]0x1f
$baseline = "-C${sep}target-cpu=x86-64-v3"
$previousEncoded = $env:CARGO_ENCODED_RUSTFLAGS
$env:CARGO_ENCODED_RUSTFLAGS =
    if ($previousEncoded) { "$previousEncoded$sep$baseline" } else { $baseline }
cargo build --release -p cesium
$env:CARGO_ENCODED_RUSTFLAGS = $previousEncoded
```

`x86-64-v3` enables BMI1, F16C, LZCNT, MOVBE, POPCNT, CMPXCHG16B, XSAVE, and SSE4.x alongside AVX2, BMI2, and FMA ([microarchitecture levels](https://en.wikipedia.org/wiki/X86-64#Microarchitecture_levels)). Every Intel CPU since Haswell (2013) and every AMD CPU since Excavator (2015) supports it. Changing rustc flags invalidates Cargo fingerprints, so the next build without them recompiles the workspace.

Setting `RUSTFLAGS` or `CARGO_ENCODED_RUSTFLAGS` overrides `build.rustflags` in `.cargo\config.toml`, so any linker or `--cfg` flags that only live in a config file must be moved into the env var for that build. Also strip any existing `-C target-feature` or `-C target-cpu` overrides from those variables: `-C target-feature=+avx512f` survives `-C target-cpu=x86-64-v3` and brings back `0xC000001D`, while `-C target-feature=-avx2` drops a baseline feature.

`tools\build-windows-x86-64-v3.ps1` builds both `cesium.exe` and `cesium-diag.exe` into `target\x86-64-v3\` while keeping your `RUSTFLAGS`:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tools\build-windows-x86-64-v3.ps1
```

## Runtime SDK files and CLI launch

`cargo build --release -p cesium` writes `target\release\cesium.exe`. Shaders are translated and lifted at runtime, so no bundled shader-replace folder is needed. The other runtime pieces are redistributable SDK binaries:

| Runtime piece | Lookup order | Notes |
|---|---|---|
| Shader overrides (optional) | `CESIUM_SHADER_REPLACE` | Unset by default (runtime shader lifting handles all shaders). Only set `CESIUM_SHADER_REPLACE=<dir>` when testing local compiled `.dxil` overrides. |
| Agility SDK (D3D12 runtime) | `D3D12\D3D12Core.dll` beside `cesium.exe` | Take `D3D12Core.dll` and `d3d12SDKLayers.dll` from `build\native\bin\x64\` of [`Microsoft.Direct3D.D3D12` 1.620.2](https://www.nuget.org/packages/Microsoft.Direct3D.D3D12/1.620.2) (requested by `apps/cesium/src/agility.rs`). Without it, Windows' system D3D12 runtime runs and byte-offset buffer views are disabled. |
| DLSS | `CESIUM_DLSS_PATH`, then `dlss\` beside `cesium.exe` | Place `dlss\` in `bin\` or set `CESIUM_DLSS_PATH`. |
| FSR | `CESIUM_FSR_PATH`, then `fsr\` beside `cesium.exe` | Place `fsr\` in `bin\` or set `CESIUM_FSR_PATH`. Without either, FSR is unavailable. |
| SDL3 (optional pads) | `CESIUM_SDL_PATH`'s folder, then `SDL3.dll` beside `cesium.exe` | Optional. For Switch Pro, 8BitDo, and generic pads, take `SDL3.dll` from an official SDL 3.4.x or newer Windows x64 release and put it beside `cesium.exe` or set `CESIUM_SDL_PATH`. DualSense pads read through SDL lose adaptive triggers and lightbar effects. Without SDL3, the built-in backend reads XInput pads and DualSense/DualShock 4 pads over HID (`CESIUM_DUALSENSE=1` reads both, `CESIUM_DUALSENSE=0` disables PlayStation pads). |

`cesium.exe` dynamically links the Visual C++ runtime (`MSVCP140.dll`, `VCRUNTIME140.dll`), so target machines need the [Visual C++ 2015-2022 x64 Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe).

Without a DLSS or FSR folder, the title falls back to its own upscaler path, which can leave the 3D scene black on NVIDIA with `series-s`. Provide `dlss\` (or `CESIUM_UPSCALER=dlss` with `CESIUM_DLSS_PATH`) before debugging a black picture from a source build.

Manual CLI launch from the repository root:

```powershell
$env:CESIUM_DLSS_PATH = 'C:\path\to\dlss'      # folder with nvngx_dlss.dll
$env:CESIUM_UPSCALER  = 'dlss'
& .\target\release\cesium.exe run "C:\path\to\game\title.exe" --execute --console series-s
```
