# Credits and upstream

## Upstream project

- [larp](https://github.com/larpcity/larp) (`GPL-3.0-or-later`), the project `cesium` is forked from.

## Third-party libraries and assets

- [AMD D3D12 Memory Allocator (D3D12MA)](https://github.com/GPUOpen-LibrariesAndSDKs/D3D12MemoryAllocator) (`MIT`, vendored in `crates/cesium-gpu/d3d12ma/`).
- [NVIDIA Image Scaling (NIS)](https://github.com/NVIDIAGameWorks/NVIDIAImageScaling) (`MIT`, vendored in `crates/cesium-gpu/src/nis/`).
- [Archivo font](https://github.com/Omnibus-Type/Archivo) by Omnibus-Type (`SIL OFL 1.1`, `launcher/ui/fonts/Archivo.ttf`).
- [FFmpeg `wmaprodec`](https://ffmpeg.org/) (`LGPL-2.1-or-later`, used under `GPL-3.0-or-later`) as the reference for the XMA2 decoder.
- `fast-bcpack` / `bcpack-rs` (`MIT` / `Apache-2.0`) and Microsoft `silicon-rans` (`MIT`) for BCPack rANS decoding.
- [Microsoft Edge WebView2 SDK (`WebView2Loader`)](https://learn.microsoft.com/en-us/microsoft-edge/webview2/) (Copyright © Microsoft Corporation; redistributed under the Microsoft Edge WebView2 SDK License, covered by the GPL-3.0 Section 7 exception in [`launcher/LICENSE-EXCEPTION`](launcher/LICENSE-EXCEPTION)).
- [Microsoft Direct3D 12 Agility SDK](https://devblogs.microsoft.com/directx/directx12agility/) (bundled from the official SHA-256-verified NuGet package in official release builds).

## Upstream `larp` contributors

- Core reviewers, GPU, shaders, memory, and stability: `@vanya890`, `@ZerefDragnee1l`, `@Kal0s-design`, `@weidana678-star`, `@snakeed`, `@erdtreefaithful`, `@yyc160`, `@kadiratesdev`, `@ambrosia-works`, `@Lakanya`, `@smacket-dev`, `@prikhi`, `@SteamEngineAmur`, `@ExzoTikStyle`, `@unluckiestly`, `@mikakod`, `@az1111mb`, `@HolyRoses`, `@DriifterSelf`, `@Logan1h`, `@iws322112`, `@rtho782`, `@kirksw`, `@talfour`, `@Sans0001010`, `@owsware`, `@Bud-Open`, and Mitto (`drawn-pipelines.txt` hot-PSO residency design).
- AMD RDNA debugging, live-quads fixes, and community forks: `@Dyll-Dot`, `@Skilletz-ttv`, `@Spo7ty`, `@iceboerg00`, `@Bov3rs`, `@Zelbrad`, `@StormicK`, `@MrStuffnStuff`.
- Linux, SteamOS, and Proton: `@cadae`, `@r32601366`.
- Controls, input, ultrawide, UI, and localisation: `@greedtv92`, `@IndianStalker`, `@Kassadd`, `@860776819`, `@Logard0`, `@Lynat1k`, `@Wraithstalker90`, `@H-Bole`, `@Magn-coder`, `@SheppardX`, `@Omnicrash`, `@compl3xity1337`.
