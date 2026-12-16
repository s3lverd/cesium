## Summary
<!-- What changed and why. Link the issue (Fixes #…). -->

## Should This Land? (Required — see `AGENTS.md` §3)
<!-- Keep short; evidence in attachments. -->
- **Linked issue & reproduction:** *(repro on current `main`; no repro = parked)*
- **Why this is the smallest fix:** *(why needed; why not smaller, or already covered)*
- **Project Goal (`goal:*`):**
- **Net cost:** *(lines ±; new `CESIUM_*` or "none"; hot-path work; `unsafe`)*
- **Overlapping open PRs:** *(none, or numbers + how this fits)*

## Root Cause / Motivation
<!-- Bug fixes: code path, spec rule, or driver behaviour. Delete if the Summary covers it. -->

## Shader / Pipeline Cache Impact
<!-- Delete if this PR touches no shader translator, replacement shader, or `crates/cesium-gpu/src/shader_cache.rs`. Check ONE: -->
- [ ] **NONE** — nothing in the shader cache key
- [ ] **PARTIAL** — scoped translator module, rule by hash, or replacement shader (re-translating: ~)
- [ ] **FULL** — core translator file (`cesium_shader::sources()`), `shader_cache.rs`, or a translator switch default

## Before / After Evidence (Required for `perf`, `shader`, or `gpu` PRs)
<!-- Delete for other PRs. Measured numbers only. -->
- **Measured impact:** *(wall time, DXIL delta, frame-time, VRAM/RAM)*
- **Spec check:** *(wave32 + wave64; debug layer / validation / DRED)*

## Target Track & Risk Scope
<!-- Delete lines that do not apply. -->
- [ ] Windows NVIDIA Stable (`main`)
- [ ] AMD-specific
- [ ] Linux / Proton-specific

## Testing & Verification
- [ ] Regression test added (or "docs only")
- [ ] `cargo test --workspace` passes; state anything not run
- [ ] Tested on hardware: *(GPU, driver, OS — or "unit-tested only")*

## PR Quality & Hygiene Checklist
- [ ] One focused change; every line reviewed by the author
- [ ] No binaries, game assets, dumps, or repack links; `linux/*.sh` edits LF-only
- [ ] Preserves native Windows PSO blob scoping (`crates/cesium-gpu/src/pipeline/blobs.rs`, PR #376)
