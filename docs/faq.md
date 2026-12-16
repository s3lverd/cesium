# Frequently Asked Questions (Community Q&A)

Answers to the most common questions from Reddit and GitHub Issues.

---

### 1. Why is `cesium`'s RAM usage (~10 GB) and FPS so much better than earlier builds? How does it handle UMA?
Console titles expect a 16 GB **Unified Memory Architecture (UMA)** where CPU and GPU share the same physical RAM. Earlier layers spent heavy CPU/PCIe time comparing, guarding, and mirroring memory pages every frame. `cesium` avoids that overhead in four ways:
1. **Direct Graphics Heap Feed (`heapfeed.rs`):** Feeds the title's graphics heap (`0x10340000+0xae00000`) into a single GPU buffer over the async copy queue at title announcements — no page guards, no byte-by-byte CPU diffing, and no readbacks.
2. **D3D12 Tiled / Reserved Resources (`sparse.rs`):** Ray-tracing acceleration structures (BVH), triangle position pools, and streamed geometry use hardware tiled resources (`Tier 2+`), mapping physical VRAM tiles only where used.
3. **Pooled Placed Textures (`texheap.rs`):** Cuts textures from 64 MB `D3D12MemAlloc` heaps within your GPU's VRAM budget.
4. **Disk-Backed PSO Release + Hot Drawn-Pipeline Residency (`pipeline/make.rs`):** Unasked graphics pipelines are compiled once to disk blobs and immediately freed from host RAM — saving **~11.7 GB of system RAM** compared to keeping all ~95,000 PSOs resident. Since **v1.1.11**, `cesium` records only the graphics pipelines actual draws use (`drawn-pipelines.txt`) and keeps that hot subset resident from your 2nd launch onward (with an automatic 4 GiB Windows commit-headroom guard for 16–32 GB PCs; opt-out via `CESIUM_KEEP_DRAWN_PIPELINES=0`).

---

### 2. Is Ray Tracing on by default? What resolution does `series-s` vs `series-x` run at?
- **Ray Tracing:** **Yes!** Hardware Ray Tracing (DXR `Tier 1.1+` via `bvh.rs` / `rt.rs`) is **enabled automatically** in both `series-s` and `series-x`; it needs DXR tier 1.1. On a tier 1.0 GPU the game runs with host ray tracing off (dark indirect lighting), and on a GPU with no DXR cesium stops at start (exit code 78, see the troubleshooting guide).
- **Resolution:**
  - **`series-s.cmd`** outputs a `1920x1080` picture (upscaled via DLSS or FSR from internal render scale, e.g. 720p at Quality or 540p at Performance).
  - **`series-x.cmd`** defaults to `3840x2160` (4K) output (upscaled via DLSS or FSR from internal render scale, e.g. 1440p at Quality or 1080p at Performance).
  - **Playing Series X below 4K (to reduce VRAM usage):** You can set output resolution to `2560x1440` (`1440p`), `1920x1080` (`1080p`), `1664x936` (`936p`), or `1280x720` (`720p`) via **`F10` → Picture → `Resolution`** (requires restart), `settings.ini` (`resolution = 1440p`), or `$env:CESIUM_RESOLUTION = '1440p'`. The retail UI pool (`+0x247AD4A`) is patched automatically so HUD/menus stay scaled properly while render-target/G-buffer VRAM drops substantially. Combine with **`--card-budget <MB>`** / **`--stream-budget <MB>`** or **`Texture Detail`** in `F10` if needed.
  - **Custom output sizes:** `CESIUM_RESOLUTION` accepts only the seven listed output sizes (plus `4k`/`2160p`, `1440p`, `1080p`, `936p`, and `720p` aliases); arbitrary sizes such as `854x480` are ignored. For a smaller internal render, keep a supported output size and lower **`Upscaler Scale`** in `F10`.
  - When you press **`Alt + Enter`** for Borderless Fullscreen, the window stretches cleanly to fill your monitor.

---

### 3. How do I go Fullscreen?
Press `Alt + Enter` in-game to toggle borderless fullscreen. To start that way every time, add `$env:CESIUM_DISPLAY_MODE = 'borderless'` to `Cesium\bin\launch.ps1`.

---

### 4. I don't see `series-s.cmd`, `series-x.cmd`, or `configure.cmd`!
- **Windows may be hiding the file extensions.** Look for `configure`, `series-s` and `series-x` in your `Cesium\` folder.
- **You may have the source code instead of the program.** Download the `...-FULL.zip` from [Releases](https://github.com/s3lverd/cesium/releases), not "Source code (zip)". The `...-UPDATE.zip` is only for updating an existing `Cesium\` folder. See [which release to download](releases.md).

---

### 5. Do I still need NVIDIA Profile Inspector? Why did Profile Inspector not stop my crashes?
- **With Cesium's `cesium.exe`:** **No** — just run `& "C:\path\to\Cesium\bin\cesium.exe" nv-profile --mb 2048` (or `1024` on 8 GB GPUs) once from an **Administrator PowerShell**.
- **Why manual Profile Inspector failed for many people:** Earlier guides told users to attach an older compatibility layer executable name instead of **`cesium.exe`**, leaving `cesium.exe` at the default 512 MiB heap (our startup `[advisor]` warns you if `cesium.exe` is still at 512 MiB).
- **Manual NVIDIA Profile Inspector steps (if using stock `cesium.exe`):**
  1. Open `nvidiaProfileInspector.exe`, click **Create new profile** (sun/star icon), name it `cesium`.
  2. Enable the **Show unknown settings** filter icon (top bar) so hidden driver hex keys appear.
  3. Find **`0x001ABC0F`** and set it to **`0x80000000`** (2 GB, for 12 GB+ GPUs) or **`0x40000000`** (1 GB, for 8-10 GB GPUs).
  4. Click **Add application to current profile** and select **`Cesium\bin\cesium.exe`**.
  5. Click **Apply changes** (top right).
- **If an NVIDIA device-removal crash persists after correcting the shader heap:** follow the [D3D12 device-removal diagnostics](troubleshooting-and-crashes.md#2-detailed-fixes-for-common-errors). `CESIUM_D3D12_DRED=1` records the command list and faulting GPU address. In older logs, `no breadcrumbs (0x887A0004)` means DRED data was unavailable; it is not necessarily the device-removal reason.

---

### 6. Why does my game crash after 5–10 minutes on an 8 GB GPU (e.g., RTX 3070 Laptop / 4060), or have random frame drops while driving?
- **Crashes after 5–10 minutes:**
  1. Verify the NVIDIA shader heap (`0x001ABC0F`) is actually applied to **`cesium.exe`** (`& "C:\path\to\Cesium\bin\cesium.exe" nv-profile` should say `1024 MiB` or `2048 MiB`, not `512 MiB`).
  2. Leave **`stream_budget`** unset in `Cesium\options.ini` on 8 GB cards (and, if you use F10's new look (Menu style = new), Memory → Memory budgets → Streaming budget = default): on cards under 10 GiB the layer auto-picks a value (see the [setup guide](setup-and-quickstart.md)'s table for the numbers), and a manual value replaces the automatic one rather than only lowering it — so do not set a manual value on 8 GB. That automatic value is the sane default on 8 GB, but it is not yet measured there; if you see trouble with it unset, report it rather than assuming your config is wrong. (A manual lower value may still be needed on cards under 8 GiB.)
  3. Press **`F10`** in-game and set **Texture Detail** to **`-1`** if VRAM still hits 100%.
  4. On 16 GB RAM PCs, keep your Windows **Pagefile (Virtual Memory)** enabled on an SSD — **System managed size** is the default guidance. The page file is a commit-limit/stability fallback, not a performance optimization and not a substitute for physical RAM: a larger page file can prevent commit-allocation failures, but if the working set is actively paged to disk it can still cause severe stalls. Only use a fixed size (such as 16–32 GB) when a measured commit-limit problem justifies it.
- **Stutters / frame drops in new areas:**
  - Update to **v1.1.11+** (or **v1.1.11-amd** on AMD). On 16–32 GB PCs, repeat launches can reuse previously drawn pipelines, reducing first-use hitches. If frame drops continue, include the Cesium version, GPU/driver, and whether they recur on the same route in your report.
  - Optional tuning flags that **actually exist in `cesium`**: `CESIUM_PIPELINE_WAIT_MS=8` (8 ms per-frame graphics pipeline wait budget), `CESIUM_KEPT_MIPS_MB=512` (8–12 GB VRAM relief), `CESIUM_KEEP_GRAPHICS_PIPELINES=1` (keep *all* ~100k warmed graphics PSOs — **64 GB+ RAM only**), and `CESIUM_WAIT_SPIN_US=50` (opt-in polling for all title-imported non-alertable single-object waits; no caller-RVA filter yet; set it in the process environment before launch; off by default, capped at 200 µs; start at 50 µs and benchmark the same route because longer spins can hurt frame time). Finite wait timeouts can be extended by the configured spin window plus one in-flight polling call. *(The older `CESIUM_WAIT_SPIN` name without `_US`, plus flags copied from other chats/forks such as `CESIUM_SUBMIT_SPLIT`, `CESIUM_PASSES_HOT`, `CESIUM_QUIET_WAITS`, `CESIUM_TEXTURE_ROOM_PERCENT`, or `CESIUM_KEEP_PIPELINES`, remain no-ops in `cesium`.)*
  - Ensure the game and `Cesium\cache` are on an **NVMe SSD** (you can move `cache\pipelines` to another SSD with `CESIUM_PIPELINE_CACHE_DIR` or `pipeline_cache_dir` in `settings.ini`), and optionally run `2b-Optional-Defender-Exclusion-RunAsAdmin.bat` to stop Windows Defender from scanning 75,000 `.blob` writes.
  - Native Windows pipeline caches are automatically scoped by GPU and driver version (`blobs-windows-v1-...`), so you do not need to manually wipe `cache\` after updating GPU drivers (though you can delete old legacy `cache\pipelines\blobs\` folders afterwards to reclaim disk space).

---

### 7. How do I switch between Gamepad and Keyboard/Mouse?
Both work at the same time by default: press a controller button or move the mouse.

- **To use only one:** set **Input mode** under `F10` → Controls → Controller and restart the game, or set `$env:CESIUM_CONTROLS = 'pad'` (or `'mnk'`) in `Cesium\bin\launch.ps1`. The button icons can be changed beside it in `F10`.
- **Mouse camera:** the mouse moves the camera directly. Set `CESIUM_MOUSE_CAMERA=stick` to emulate the right stick instead.

---

### 8. Copying saves crashed Cesium or started a new game from scratch!
- **Started from scratch:** The active profile directory is `Cesium\data\<TitleId>\` (where `<TitleId>` comes from the title's `MicrosoftGame.config`) when using the bundled launchers, which set `CESIUM_DATA_DIR` to the package's `data` folder. For a custom launcher, check its `CESIUM_DATA_DIR`; `cesium.exe config` prints the effective `data_dir` when run in the same environment. If `CESIUM_DATA_DIR` is unset, the Windows default is `%LOCALAPPDATA%\cesium\data`. Follow the [save migration steps](setup-and-quickstart.md#4-backing-up-and-moving-game-saves) to back up the destination and copy both folders without merging save slots.
- **Crashed on launch after copying:** Do **NOT** copy `settings.ini` or `temp\` from another installation or compatibility layer. Only copy the **`saves`** and **`storage`** folders. If you accidentally copied an incompatible `settings.ini`, close the game and move that file from the destination profile to a backup folder.

---

### 9. Where is the source code, and what if I don't trust prebuilt `.exe` files?
All source code for Cesium is published in this repository under `GPL-3.0-or-later` (see [`LICENSE`](../LICENSE) and [`CREDITS.md`](../CREDITS.md)).

If you'd rather not run a prebuilt `.exe`, [build it from source](../README.md#build-and-launch).

---

### 10. Can I disable lens flares or the vignette effect?
Yes, on game build 1.0.2.1. The `F10` menu has a **Vignette** row (`vignette` in `settings.ini`) that leaves out the darkened corners and edges, and experimental **Lens flares** (`lens_flares`) and **Film grain** (`film_grain`) rows; the last two are not yet confirmed in game. Each is on by default (the title's own look), changes while playing, and is set in the menu or `settings.ini` only (no variable). **Motion blur** has its own rows (`motion_blur`, `motion_blur_limit`, `motion_blur_scale`). There is no switch yet for depth of field or chromatic aberration. The **Untested** option **Lens flare resolution shift** (`lens_flares_screen_res_div_exponent`, values `0`–`4`) is a resolution control, not an on/off switch. For a useful bug report, include the Cesium build, GPU/driver, HDR state, frame-generation mode, and a comparison with the row at its default.

---

### 11. Why does one key trigger two actions (for example, Space both jumps and confirms)?
On foot, `controls.ini` bindings are independent, not context-sensitive overrides: if the same physical key is assigned to several actions, every matching Xbox button is sent while that key is held. (In a vehicle some keys change role: the handbrake key sends **A**, and Shift and Ctrl lean.) In the reported configuration, `sprint = SPACE` and `confirm = SPACE` both send **A**, while `jump = SPACE` sends **X**, which is melee in this title, not jump; together, Space sends **A + X**. The **Classic PC** layout (the default) binds `sprint = SPACE` on purpose, because under the title's Default pad scheme **A** jumps: keep `sprint` on Space and give `confirm` and `jump` other keys, as Classic ships them (`confirm = ENTER`, `jump = B`). On the **Modern PC** layout, give actions that should stay separate different keys, for example `sprint = SHIFT`, `confirm = ENTER` and `jump = SPACE` (`jump` is Xbox X), as that layout ships. See [Controls & Input](controls-and-input.md) for the default layout and custom binding instructions.

### 12. Where are the cache and data folders, and can I move them?
- **Defaults:** a direct `cesium.exe` run uses `%LOCALAPPDATA%\cesium\cache` for derived data and `%LOCALAPPDATA%\cesium\data` for saves and settings; on Linux both default under `$XDG_CACHE_HOME/cesium`, else `~/.cache/cesium`. The packaged Windows launchers set them to `Cesium\cache` and `Cesium\data`.
- **Moving them:** set `CESIUM_CACHE_DIR` and `CESIUM_DATA_DIR` in the environment that starts `cesium.exe`, or launch `cesium.exe` directly. The compiled pipeline cache can be moved separately with `CESIUM_PIPELINE_CACHE_DIR` or `pipeline_cache_dir` in `data\<title id>\settings.ini`. `cesium.exe config` prints the paths actually in use.
- **What is safe:** `cache` is derived data and can be recreated; `data` holds saves and must be kept. Both must stay outside the cesium source tree, which refuses game-derived output inside it.
- **If disk space is low:** Check which cache subfolder is growing. The decoded DirectStorage cache (`cache\dstorage`) stops adding decoded results when another write would bring free space below 10 GiB, based on its latest free-space check. It checks again after roughly 256 MiB of writes and stops adding results if it cannot read the drive's free space. This guard leaves existing files in place and applies only to `dstorage`. To reclaim space, exit Cesium and remove the derived cache files you no longer need. The next run may rebuild them.
- **Pipeline cache growth:** The 10 GiB free-space guard above applies only to `cache\dstorage`; it is not a total cache-size cap. `cache\pipelines\blobs-windows-v1-*` directories are scoped by GPU and driver, so older driver directories can remain after an update. Close all `cesium` processes, keep the directories for GPUs/drivers you still use, and remove only directories for adapters/drivers you no longer use. If you switch back later, the pipeline blobs will be rebuilt.
- **Shader cache cleanup:** The `shaders` folder under the configured cache root has no disk size limit or automatic eviction. The 32 MiB limit covers queued writes in memory only. Old translations can accumulate across updates. To reclaim space, check the cache root with `cesium.exe config`, close all processes sharing that cache, then remove only its `shaders` folder. Translations rebuild on demand, so first use may take longer.
- **F10 playtime.** The counter measures elapsed time after the title starts, including loading and time spent paused or minimized. With all instances of `cesium` closed, copy `<data_dir>\<title id>\playtime.txt` to back up the total, or delete just that file to reset it to zero.

---

### 13. Can I change the title's recording-thread count?
On builds with a supported recording-thread hook, `CESIUM_SUBRENDER_WORKERS` can request 6–8 recording threads. Leave it unset to use the highest supported count, or set it to `5` to keep the title's built-in count. Values outside the supported range are ignored; unsupported title builds stay at five threads.

---

### 14. Why do pipelines still take a long time to load at the menu on repeat launches with NVIDIA on Windows?

Even when `cesium` finds its pipeline blobs, NVIDIA's driver can have more work to do. Its separate disk cache holds compiled shaders and evicts older entries when it approaches its size limit. In **NVIDIA Control Panel → Manage 3D settings → Global Settings → Shader Cache Size**, try a larger limit that fits your free disk space, or **Unlimited** if you have room. Keep the caches intact and compare repeat launches with the same build and settings. [NVIDIA's Shader Cache Size reference](https://www.nvidia.com/content/Control-Panel-Help/vLatest/en-us/mergedProjects/nv3D/Manage_3D_Settings_%28reference%29.htm)

Keeping extra pipelines resident and setting **Shader Cache Size** to **Unlimited** helps avoid repeated driver cache eviction on repeat launches.

---

### 15. Why does `cesium.exe` connect to the internet (an Akamai address) with frame generation on?
- That connection is the NVIDIA Streamline runtime's, not Cesium's: `cesium` has no HTTP client, update check, or telemetry of its own, and the title's own imports cannot reach out either. With frame generation active, Streamline runs inside `cesium.exe`, so its traffic shows the `cesium.exe` process name and an Akamai CDN address; runs without frame generation make no connection.
- To stop it: turn frame generation off in `F10 → Picture`, or block outbound traffic for `cesium.exe` in Windows Firewall. Note the second can break frame generation itself — Streamline is a vendor runtime inside the process, and cesium does not intercept its network stack to filter it selectively.

---

### 16. Why do textures stay low-detail/blurry for a while after loading?
The title's streamer upgrades only a limited number of texture detail levels per frame; the title's own default is **5**. The setting is **F10 → Picture → Texture upgrades a frame** (`texture_upgrades_a_frame` in `settings.ini`).

In one matched live test (v1.3.0, RTX 3090, 3440×1440, Series X, same street view and camera), the foliage and facades at the default stayed coarse until about **35–45 s** after gameplay began; with **40** the same view was sharp by about **20 s**. So a higher value can shorten the low-detail phase, but how much depends on the scene and how many textures are pending, and moving into a new area starts the newly seen assets coarse again.

Cautions: higher values use more card memory and GPU time. The frame-rate cost was not cleanly measured here (run-to-run scene and order differences), so treat it as "small but real", not free. On a smaller card, try **10** and watch the VRAM row in F9 rather than raising it blind; if the pager is already near its budget, a higher value can push streaming into eviction. This is the title's per-frame cap, not `stream_budget`; if VRAM is full, lower `stream_budget` or **Texture Detail** instead. If detail is low only while pipelines are still compiling at launch, that is the one-time pipeline warm-up, not this setting. If it returns after leaving and re-entering an area, that is a retention issue, not the per-frame cap.

---

### 17. How do I reset Cesium settings on Windows without losing my saves?

If F10 is unavailable, you can reset the saved settings from File Explorer.

1. Close Cesium and open the title's data folder. With the bundled Windows launchers, this is `Cesium\data\<TitleId>\`. With a custom launcher, check `CESIUM_DATA_DIR` or the `title` line in `play.log`; the title's data folder is the parent of the `storage` path shown there.
2. Move `settings.ini` and `menu_style.ini` from that folder to a separate backup folder. Keep `saves\` and `storage\` in place.
3. Launch the same profile again. Cesium uses defaults for the missing settings files. If an old value returns, check `Cesium\options.ini` and any `CESIUM_*` variables set by your launcher. To undo the reset, close Cesium and restore the original files, replacing any copies created since the reset.

This does not reset key bindings, which are kept in `controls.ini`. The `loaded custom controls.ini` line in `play.log` shows which file is in use. To reset the keys too, move each loaded file to a distinct backup filename or a separate backup subfolder, and record its original path. Do not put multiple copies with the same name into one backup folder: one can overwrite the other and make it unclear which original path to restore. Restart and recheck the log; if a different fallback `controls.ini` is loaded, back up that copy separately as well. Cesium uses default bindings only when no readable `controls.ini` candidate remains; see the `CESIUM_CONTROLS_INI` entry in [Environment Variables](environment-variables.md) for the search order.
