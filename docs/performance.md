# Performance changes in cesium

Summary of the performance engineering built into `cesium`, all kept clean-room and bit-exact with zero visual downgrades.

## D3D12 submission, recording, and memory

- Dedicated async `cesium-submit` FIFO worker decoupling `ExecuteCommandLists` (`6.41 ms -> 0.42 ms`) and `Present` (`1.28 ms -> 0.10 ms`), paired with parallel `FlushBatch`.
- TLS-sharded `heapfeed` and lock-free async `cesium-copyfeed` staging with 4 KiB coalescing and ReBAR `GPU_UPLOAD` staging buffers.
- Command-list coalescing and deferred, targeted barriers, including `GROUP_BUFFER` barriers, batched RTAS and depth transitions, and hardened alias-pool RTAS pre-compute/pre-build/post-build sync.
- Per-list `PlacedByteViewCache` and `OwnScratchCache` inline caches in `draw.rs`, `FastMap` descriptor view tables, coarsened staging recency touches, cache-line-isolated allocator pools with rollover reuse, and lossless pre-serialization canonical root-signature caching.
- 32 MiB D3D12MA and PC heaps, automatic alias pool sharing on 12 GB GPUs, warm LIFO pager block pool, post-warmup DXIL RAM shedding, RAM-gated world-load pipeline residency (`CESIUM_KEEP_WORLD_LOAD`), and instant `17-19 ms` warm manifest loads (`83.6k` PSOs).

## Bit-exact AOT shader compiler and runtime ray-tracing lifting

- Zero bundled replacement HLSL shaders: ray-tracing BVH walks and candidate bodies are lifted cleanly at runtime from the user's own title shaders into host DXR `RayQuery` instructions (`LIFTER_VERSION = 14`), with sound EXEC, liveness, nonuniform-index, and alpha-test commit verification.
- SM 6.2 native `f16` lowering (only for instructions already half-precision on console) and strictly IEEE/NaN-preserving DXIL passes with zero `FastMathFlags`:
  - LICM, float-fact tracking, `f16` chain elimination, op and bound folding, single-pass BDD, and VALU lane-mask specialization.
  - 3-level CFG/SSA uniformity analysis (`GroupUniform > WaveUniform > Varying`) driving safe fence coalescing (`MEMFENCE`), redundant barrier elimination (`BARRIER`), proof-based LDS bounds-check removal (`LDSRANGE`), Wave64-on-Wave32 split-wave specialization (`WAVESPLIT`), and descriptor hoisting (`DESCHOIST`).
  - Alignment-lattice vector load coalescing (`Load2`/`Load3`/`Load4`), unsigned integer-range and known-bits simplification, and exact SSA live-range Wave32 register-pressure occupancy-cliff recovery (`80/96/128/168` VGPR tiers).

## Loader, HLE, audio, and threading

- Generic PE `.pdata` + `iced-x86` static-TLS liveness analysis and keep-index thunk elision (zero hardcoded title RVAs, with safe fallback to thunking when a site cannot be proven).
- Zero-syscall AVX2 `safecopy` and cached SIMD micro-tile detile/tile kernels.
- Rewritten XMA2 bit-cache and f32 radix-4 IMDCT with AoSoA-8 AVX2 DSP and batched audio queue draining.
- DirectStorage hot-path tuning and CCD-aware thread isolation for audio, `cesium-copyfeed`, DirectStorage, and NVIDIA background compiler threads.

## CPU bottleneck and hardware scaling

Live D3D12 hardware timestamps on the reference PC (**RTX 4070 SUPER 12 GB + AMD Ryzen 9 5900X, 1440p DLSS Quality, Series X profile**) show that the test system is **CPU-bound**, not GPU-bound:

- Active GPU graphics-queue time is **`22.21 ms`** (~45 FPS GPU ceiling), while native frame time averages **`28.2-30.4 ms`** (`32.9-34.3 FPS`), leaving the RTX 4070 SUPER at **`72-82%` utilization** (and as low as **`56%`** in lighter ~4.3k-draw windows).
- `cesium.exe` itself accounts for only **`6.1%`** of CPU samples; the remaining CPU time sits inside the title's own simulation, culling, `Render` + 8 `SubRender` recording threads, and the D3D12 driver.

Because of that split, faster CPUs deliver large native and frame-generation gains in four concrete ways:

1. **8 cores on one CCD (no cross-CCD Infinity Fabric hops):** A Ryzen 9 5900X splits its cores 6+6 across two CCDs, forcing the title's 8 `SubRender` threads to bounce cache lines across Infinity Fabric. Single-CCD 8-core CPUs (5800X3D, 7800X3D, 9800X3D) or monolithic Intel P-core rings keep all 8 recording threads on one shared L3 cache.
2. **Large L3 cache (96 MB 3D V-Cache vs 32 MB/CCD):** Scenes issuing `4,000-11,000` draw calls and `~105k` descriptor entries per frame scale strongly with L3 capacity during scene traversal, culling, and command-list recording.
3. **Higher single-thread IPC and lower memory latency (Zen 4/5, Raptor Lake / Arrow Lake):** Serial title `Render` coordination and D3D12 driver calls scale directly with single-core IPC, boost clocks, and DDR5 latency.
4. **Dedicated secondary cores (7950X3D / 9950X3D / hybrid E-cores):** Cesium automatically pins background audio/Opus, `cesium-copyfeed`, DirectStorage, and NVIDIA background compiler threads off the primary render CCD, keeping all 8 primary cores clean for tighter p99 / 1% lows during heavy streaming.
