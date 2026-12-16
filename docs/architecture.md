# Contributor architecture

This is a source-tree map for contributors to the compatibility layer. For installation and user-facing options, see [the documentation hub](../README.md#documentation-hub). Start with [CONTRIBUTING.md](../CONTRIBUTING.md) and [AGENTS.md](../AGENTS.md) before changing code or opening a PR.

## Workspace map

The root [Cargo.toml](../Cargo.toml) defines a Rust workspace containing `apps/*` and `crates/*`. The following entry points are useful when tracing a bug to its owning subsystem.

| Component | Responsibility |
| --- | --- |
| [`apps/cesium`](../apps/cesium/src/main.rs) | Command-line front end: dispatch, inspection, translation, runtime startup and diagnostic reports. |
| [`cesium-core`](../crates/cesium-core/src/lib.rs) | Shared configuration, filesystem policy, logging, localization and switches. |
| [`cesium-pe`](../crates/cesium-pe/src/lib.rs) | Read-only PE32+ analysis in [`image.rs`](../crates/cesium-pe/src/image.rs) and COFF import-library analysis in [`implib.rs`](../crates/cesium-pe/src/implib.rs); not the place for executable patching. |
| [`cesium-loader`](../crates/cesium-loader/src/lib.rs) | Image preparation, native module loading, import resolution and TLS/thread lifecycle. |
| [`cesium-hle`](../crates/cesium-hle/src/lib.rs) | Console system API implementations, import registry and host pass-through policy. |
| [`cesium-gpu`](../crates/cesium-gpu/src/lib.rs) | Console graphics API implementation on host D3D12: resources, descriptors, queues, pipeline states and frame pacing. |
| [`cesium-shader`](../crates/cesium-shader/src/lib.rs) | Shader container parsing, GFX10 translation and host shader emission. |
| [`cesium-formats`](../crates/cesium-formats/src/lib.rs) | Pure platform data-format transformations: texture layouts in [`texture.rs`](../crates/cesium-formats/src/texture.rs), BCPack in [`bcpack.rs`](../crates/cesium-formats/src/bcpack.rs), and XMA in [`xma.rs`](../crates/cesium-formats/src/xma.rs). |
| [`cesium-pipeline`](../crates/cesium-pipeline/src/lib.rs) | Deterministic offline converters and content-addressed caching of their outputs. |
| [`cesium-game`](../crates/cesium-game/src/lib.rs) | Title-specific build identification, container formats, settings and hook definitions. |
| [`cesium-tracy`](../crates/cesium-tracy/src/lib.rs) | Optional profiling instrumentation shared across subsystems. |

## How the pieces fit together

- The CLI coordinates commands and runtime startup. Shared configuration and logging live in `cesium-core`, rather than in individual commands.
- `cesium-pe` reads image metadata. `cesium-loader` handles native loading and import binding; `cesium-hle` supplies console API implementations and decides which host imports are allowed. Keep parsing separate from runtime side effects.
- Graphics calls cross into `cesium-gpu`. Shader translation is a separate concern in `cesium-shader`; pure format transformations belong in `cesium-formats`. Do not assume the offline conversion cache in `cesium-pipeline` is the same as the GPU's runtime pipeline or shader caches.
- The `cesium-hle` DirectStorage submit-capacity benchmark and the limits of its measurements are described in [the benchmark guide](dstorage-submit-benchmark.md).
- For offline `cesium translate`, `CESIUM_HOST_MAX_WAVE=32` selects the 32-lane host path and `CESIUM_HOST_NVIDIA=1` enables NVIDIA-specific shader emission. These are translation overrides; they do not replace runtime GPU detection in `cesium-gpu` (`apps/cesium/src/translate.rs:180-190`).
- Title-specific behavior belongs in `cesium-game` where appropriate. Profiling instrumentation is exposed through `cesium-tracy` and the corresponding build feature.

## Choosing a first change

1. Locate the report in the grouped issue backlog and look for overlapping pull requests using the catalogs linked in [AGENTS.md](../AGENTS.md).
2. Follow the relevant entry point above to the owning module. Reproduce the problem on current `main` and add a focused regression test for code fixes. Prefer synthetic test inputs when practical.
3. Keep platform-specific work gated or on the correct track. Preserve adapter/driver/PIX scoping of Windows pipeline blobs and follow the shader-cache rules in `AGENTS.md`.
4. Keep user-supplied files and generated data outside the repository. Never commit game data, binaries, proprietary assets, dumps or keys.

## Verification

The contribution guide specifies these workspace checks:

```text
cargo test --workspace
cargo check --workspace --features diagnostics
cargo build --release -p cesium
```

Report which checks actually ran and distinguish unit tests from in-game and hardware verification. Performance changes need measured before/after evidence; shader changes need the cache-impact classification described in [CONTRIBUTING.md](../CONTRIBUTING.md) and [AGENTS.md](../AGENTS.md). Keep the PR limited to one change.
