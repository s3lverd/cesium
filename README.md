# cesium

cesium is a performance-focused fork of `larpcity/larp` for running an Xbox Series title natively on Windows from your own game files. Compared to upstream `larpcity/larp` `main`, it delivers 32-39% higher frame rates, 22-28% lower p99 frame times, over 1 GB less VRAM usage, 58% less shared system GPU memory, and 19 ms warm starts while keeping the graphics identical. Nothing is turned down to get those numbers: resolution, LODs, shadows, lighting, and ray tracing stay untouched, with zero unsafe fast-math flags and zero skipped render passes. It also ships with a built-in GUI launcher (`Cesium.exe`) that detects your GPU, memory, and controllers, tunes settings automatically, and starts `cesium.exe` directly without batch scripts.

This repository contains no game files, code, keys, or assets. Bring your own unpacked copy of the game. It is not affiliated with or endorsed by any game developer or publisher.

> **Early testing release (`v0.1.0`):** Cesium is ready for broader testing across more CPUs, GPUs, drivers, and Linux/Proton setups. We are aware of some minor issues (such as occasional flickering or shimmering in certain scenes) and are actively tracking fixes. If you hit a visual glitch, crash, or performance quirk, please open an issue with your hardware details and a `zip-logs` archive.

## Benchmarks vs upstream `larpcity/larp`

All baseline numbers below were measured on the same PC (NVIDIA RTX 4070 SUPER 12 GB, AMD Ryzen 9 5900X, 32 GB RAM, Windows 11, driver 621.24) at 2560x1440 with DLSS Quality, Xbox Series X profile, and warm shader/PSO caches.

Graphics output matches upstream `larpcity/larp`. Every shader pass in `cesium-shader` is bit-exact and IEEE/NaN-preserving with zero `FastMathFlags` (native SM 6.2 `f16` lowers only instructions that are already half-precision on console), and `cesium-gpu` applies no resolution, LOD, shadow, or ray-tracing downgrades. Every optimization wave was checked against upstream using full-frame captures plus 1:1 center and HUD crops, with 0 dropped draws and 0 D3D12 Debug Layer gameplay errors.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench-throughput-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/bench-throughput-light.png">
  <img alt="Frame rate and frame-time pacing comparison between cesium and upstream larpcity/larp" src="docs/assets/bench-throughput-light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench-subsystems-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/bench-subsystems-light.png">
  <img alt="GPU render phases, CPU submission overhead, and memory footprint comparison between cesium and upstream larpcity/larp" src="docs/assets/bench-subsystems-light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench-bottleneck-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/bench-bottleneck-light.png">
  <img alt="CPU vs GPU bottleneck breakdown on Ryzen 9 5900X and RTX 4070 SUPER and CPU scaling factors" src="docs/assets/bench-bottleneck-light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench-soak-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/bench-soak-light.png">
  <img alt="Five-minute continuous soak telemetry for cesium showing flat frame rate and zero VRAM drift against upstream larpcity/larp baselines" src="docs/assets/bench-soak-light.png" width="100%">
</picture>

| Metric (1440p DLSS Quality, Series X profile) | larpcity v1.3.1 | larpcity main (`1543b9a6`) | cesium | Gain vs main |
|---|---:|---:|---:|---:|
| Native FPS (~4k-draw scene) | 20.5-22.5 | 24.9-25.0 | 34.3 avg (35.2 peak) | +37% |
| Native FPS (~6k-draw heavy scene) | 20.5-22.5 | 24.9-25.0 | 32.2-32.9 | +30% to +32% |
| DLSS 2x Frame Generation FPS | 41-45 | 49.5 | 65.7 heavy / 68.7 avg (69.9 peak) | +33% to +39% |
| Native frame time (median / p99) | - | 40.1 / 46.3 ms | 28.2 / 33.2 ms (~4k), 30.3 / 34.9 ms (~5k) | -25% to -28% p99 |
| DLSS 2x shown frame pacing (median / p99) | - | - | 14.5 / 18.7 ms (0 late frames) | - |
| Active GPU graphics queue (excl. FG) | - | 30.95 ms | 22.21 ms | -28% (-8.74 ms) |
| `ExecuteCommandLists` title-thread stall | - | 6.41 ms | 0.42 ms | -93% (15x faster) |
| `Present` title-thread overhead | - | 1.28 ms | 0.10 ms | -92% |
| CPU `preparing` overhead | 8.9 ms | 5.0 ms | 4.8-5.4 ms | -46% vs v1.3.1 |
| VRAM (DXGI local, FG on) | 8,611 MB | 8,560 MB | 7,451 MB (6,973 MB FG off) | -1,109 MB (-13%) |
| Shared system GPU memory | 971 MB | 982 MB | 409 MB (404 MB FG off) | -573 MB (-58%) |
| Gameplay private RAM | 11,298 MB | - | 7,897 MB (5,588 MB post-shedding) | -3.4 GB (-30% vs v1.3.1) |
| Warm pipeline manifest load (83.6k PSOs) | - | 60s+ warm stalls | 17-19 ms (0 cache misses) | Instant warm start |
| 5-minute continuous soak drift | - | - | 0.0 MB VRAM drift, 0 crashes, 0 drops | Stable |
| Graphics output and render passes | Full quality | Full quality | Identical (bit-exact shaders, 0 drops) | Same image |

### CPU bottleneck and hardware scaling

The reference PC above (Ryzen 9 5900X + RTX 4070 SUPER) is **CPU-bound**, not GPU-bound. Active GPU graphics-queue time is `22.21 ms` (~45 FPS GPU ceiling), while total native frame time sits at `28.2-30.4 ms` (`32.9-34.3 FPS`), leaving the RTX 4070 SUPER at `72-82%` utilization (and as low as `56%` in lighter ~4.3k-draw windows). Because `cesium.exe` itself accounts for only `6.1%` of CPU samples, the remaining ceiling is the title's own CPU simulation, culling, `Render` + 8 `SubRender` threads, and D3D12 driver recording.

Better CPUs unlock significantly higher frame rates and tighter 1% lows in four specific ways:

- **8 cores on a single CCD:** The Ryzen 9 5900X splits its cores 6+6 across two CCDs, forcing the title's 8 `SubRender` threads to communicate across Infinity Fabric. Single-CCD 8-core chips (5800X3D, 7800X3D, 9800X3D) and monolithic Intel P-core rings keep all 8 recording threads on one L3 cache domain.
- **Large L3 cache (3D V-Cache):** Workloads pushing 4,000-11,000 draw calls and ~105k descriptor entries per frame scale heavily with 96 MB L3 cache (3x the 5900X's 32 MB per CCD) during culling and command recording.
- **Higher single-thread IPC and lower memory latency:** Serial title `Render` coordination and D3D12 driver calls scale directly with Zen 4/5 or modern Intel single-core IPC, clocks, and DDR5 latency.
- **Dedicated secondary cores (CCD1 / E-cores):** On dual-CCD X3D (7950X3D, 9950X3D) and hybrid CPUs, Cesium automatically pins audio/Opus, `cesium-copyfeed`, DirectStorage, and NVIDIA background compiler threads off the primary render cores for steadier p99 pacing during streaming.

Since the 5900X live baseline above was captured, `v0.1.0` also adds generic PE static-TLS thunk elision, per-list byte-view and scratch inline caches, `FastMap` descriptor views, allocator rollover reuse, five additional bit-exact DXIL passes (uniformity/barrier/LDS/wave-split/descriptor hoisting, aligned vector loads, integer-range folding, and Wave32 VGPR occupancy recovery), and expanded runtime DXR lifting. Fresh multi-hardware benchmarks from testers on X3D, Intel, AMD RDNA, and RTX 50-series systems are welcome.

## What's inside

- Async D3D12 submission (`cesium-submit`) decoupling `ExecuteCommandLists` and `Present`, parallel `FlushBatch`, TLS-sharded `heapfeed` with lock-free `cesium-copyfeed` staging, per-list inline byte-view/scratch caches, coalesced command lists and barriers, Agility SDK `ID3D12Device15` fast paths, and ReBAR `GPU_UPLOAD` staging.
- Bit-exact AOT shader compiler passes (SM 6.2 native `f16`, LICM, float-fact tracking, uniformity/barrier/LDS/wave-split/descriptor hoisting, aligned vector load/store coalescing, integer-range folding, Wave32 register-pressure recovery, and reduced compile memory) paired with runtime BVH and ray-query lifting with zero bundled replacement shaders.
- Automatic alias pool sharing on 12 GB GPUs, warm LIFO pager block pooling, RAM-gated world-load pipeline residency, and post-warmup DXIL RAM shedding, keeping VRAM and system memory flat across multi-minute play sessions.
- Generic PE `.pdata` static-TLS thunk elision, zero-syscall AVX2 `safecopy`, cached SIMD micro-tile detiling, rewritten XMA2/DSP audio paths, DirectStorage hot-path tuning, and CCD-aware isolation for audio and NVIDIA background compiler threads.
- Integrated installer and GUI launcher (`launcher/`) with hardware auto-detection, live `settings.ini` sync with the in-game `F10` menu, NVIDIA shader heap setup, save-folder tools, and one-click log collection.

See [docs/performance.md](docs/performance.md) for the technical breakdown. Runtime features include Raw Input mouse and keyboard, native DualSense/DualShock 4 HID, DLSS/FSR/Streamline/MFG Unlocker, HDR10, 11-language UI, `mods\` loading, `nv-profile`, and `zip-logs`.

## Build and launch

Requires Windows 10/11 x64, Rust via [rustup](https://rustup.rs) (`rust-toolchain.toml`), Visual Studio 2022 C++ Build Tools, and the Windows 10/11 SDK (`dxc.exe`).

```powershell
.\build.ps1
```

This builds `cesium.exe` and the `Cesium.exe` launcher, and stages everything into `dist\Cesium\`. Pass `-SdkDir C:\path\to\sdks` if you have the redistributable `D3D12\`, `dlss\`, and `fsr\` folders, or `-Pack` to build a single-file `Cesium-Setup-<version>.exe` installer.

Open `dist\Cesium\Cesium.exe`, point it at your unpacked Xbox Series game folder (containing `MicrosoftGame.config`), and press Play. Wait for the shader bar at the top of the window to reach 100% before pressing anything; input is held until compilation finishes.

Hotkeys: `F10` opens in-game settings and live control bindings, `F7` toggles first-person view, and `Backspace` opens the MFG Unlocker multiplier menu (when `CESIUM_MFG_UNLOCKER=1`).

See [docs/building.md](docs/building.md) for portable `x86-64-v3` builds (non-AVX-512 CPUs), SDK files, and manual CLI launches.

## Logs

Use the bug report button in the launcher's Tools tab, or run:

```powershell
& "C:\path\to\Cesium\bin\cesium.exe" zip-logs
```

On Linux/Proton, run `./linux/run.sh --zip-logs` from the package root instead of calling `bin/cesium.exe` directly. Review the zip before sharing even though common profile paths are masked.

## License and credits

Licensed under GPL-3.0-or-later. See [LICENSE](LICENSE) and [CREDITS.md](CREDITS.md).
