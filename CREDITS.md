# Credits and third-party notices

## License and lineage

`cesium` is free software licensed under `GPL-3.0-or-later` (see [`LICENSE`](LICENSE)). It builds on prior open-source `GPL-3.0-or-later` Xbox Series to Windows D3D12 compatibility-layer work and community contributions across D3D12 submission, shader lifting and optimization, AMD RDNA debugging, Linux/Proton support, DualSense/Raw Input handling, HDR10, UI, and localization.

## Third-party libraries and assets

- [AMD D3D12 Memory Allocator (D3D12MA)](https://github.com/GPUOpen-LibrariesAndSDKs/D3D12MemoryAllocator) (`MIT`, vendored in `crates/cesium-gpu/d3d12ma/`).
- [NVIDIA Image Scaling (NIS)](https://github.com/NVIDIAGameWorks/NVIDIAImageScaling) (`MIT`, vendored in `crates/cesium-gpu/src/nis/`).
- [Archivo font](https://github.com/Omnibus-Type/Archivo) by Omnibus-Type (`SIL OFL 1.1`, `launcher/ui/fonts/Archivo.ttf`).
- [FFmpeg `wmaprodec`](https://ffmpeg.org/) (`LGPL-2.1-or-later`, used under `GPL-3.0-or-later`) as the reference for the XMA2 decoder.
- `fast-bcpack` / `bcpack-rs` (`MIT` / `Apache-2.0`) and Microsoft `silicon-rans` (`MIT`) for BCPack rANS decoding.
- [Microsoft Edge WebView2 SDK (`WebView2Loader`)](https://learn.microsoft.com/en-us/microsoft-edge/webview2/) (Copyright © Microsoft Corporation; redistributed under the Microsoft Edge WebView2 SDK License, covered by the GPL-3.0 Section 7 exception in [`launcher/LICENSE-EXCEPTION`](launcher/LICENSE-EXCEPTION)).
- [Microsoft Direct3D 12 Agility SDK](https://devblogs.microsoft.com/directx/directx12agility/) (bundled from the official SHA-256-verified NuGet package in official release builds).
