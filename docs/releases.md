# Releases — which one do I download?

**Cesium** releases are published on [GitHub Releases](https://github.com/s3lverd/cesium/releases). Release builds stamp their tag at compile time (`CESIUM_BUILD`) and show `Cesium vX.Y.Z` in the window title bar and the first line of `play.log` (local source builds show `dev`).

## Versioning & channels

Tags follow semantic versioning (`vMAJOR.MINOR.PATCH` with an optional pre-release suffix):

| Channel | Tag pattern | Marked on GitHub as | Who it is for |
|---|---|---|---|
| **Stable** | `vX.Y.Z` | **Latest** | Default release for Windows (NVIDIA & portable `x86-64-v3`) and Linux/Proton |
| **Pre-release** | `vX.Y.Z-rc.N`, `vX.Y.Z-beta.N`, `vX.Y.Z-amd`, `vX.Y.Z-linux` | **Pre-release** | Early test builds, release candidates, and platform-specific test tracks |

Every release binary is compiled for portable `x86-64-v3` (AVX2-safe on all modern Intel and AMD CPUs without AVX-512 `0xC000001D` crashes).

## Files in each release

| File | Use it when |
|---|---|
| `Cesium-Setup-vX.Y.Z.exe` | **Recommended on Windows** — single-file per-user installer + GUI launcher (installs to `%LOCALAPPDATA%\Programs\Cesium` or updates an existing folder in place without touching saves or caches) |
| `cesium-vX.Y.Z-windows-x64-portable.zip` | Portable Windows install — extract the `Cesium\` folder anywhere and run `Cesium.exe` |
| `cesium-vX.Y.Z-windows-x64-update.zip` | Updating an existing portable Windows folder — extract over `Cesium\` to replace `Cesium.exe`, `bin\cesium.exe`, `locales\`, and `BUILD.txt` |
| `cesium-vX.Y.Z-linux-proton.zip` | Linux / SteamOS / Proton — includes `bin/cesium.exe`, `linux/*.sh` (Unix `100755` executable metadata verified), `locales\`, and `BUILD.txt` |
| `cesium-vX.Y.Z-windows-x64-diag.zip` | Diagnostics engine build (`bin\cesium-diag.exe`) for collecting detailed logs and captures |
| `Remove-Cesium-vX.Y.Z.exe` | Standalone Windows cleanup utility (no WebView2 dependency), included when available |
| `SHA256SUMS.txt` | SHA-256 checksums for every asset in the release |

Releases contain zero game files, dumps, or proprietary assets. Bring your own unpacked Xbox Series game folder (`MicrosoftGame.config`). Microsoft Direct3D 12 Agility SDK `1.620.2` (`bin\D3D12\`) is bundled from the official NuGet package (SHA-256 verified during CI). Optional upscaler runtimes (`dlss\`, `fsr\`) can be placed under `bin\` if desired.

## Updating without recompiling shaders

- With `Cesium-Setup-vX.Y.Z.exe`: run the new installer and point it at your existing install directory (default `%LOCALAPPDATA%\Programs\Cesium`). Saves (`data\`), shader/PSO caches (`cache\`), and `settings.ini` stay intact.
- With `cesium-vX.Y.Z-windows-x64-update.zip`: close Cesium and extract over your existing `Cesium\` folder.
- With `cesium-vX.Y.Z-windows-x64-portable.zip`: extract to a new folder and copy `cache\`, `data\`, and `game-dir.txt` from the old folder. Starting from an empty `cache\` forces a full shader recompile.

Shaders are lifted and cached at runtime, so no replacement-shader folder is shipped. If an older installation left a stale `bin\shader-replace\` folder behind, remove it so Cesium uses runtime shader lifting cleanly.

Native Windows pipeline blobs are stored per adapter, driver version, and PIX mode (`cache\pipelines\blobs-windows-v1-<adapter>-<driver>-plain`), so driver updates automatically start a clean cache folder without colliding with older driver blobs. You can also relocate `cache\pipelines` to another drive with `CESIUM_PIPELINE_CACHE_DIR` or `pipeline_cache_dir` in `settings.ini`.

## Shader/pipeline cache label (in every release's notes)

Every release states, right under its title, what updating from the previous release does to your cache:

| Label | Meaning |
|---|---|
| **INITIAL** | First release tag (first launch builds shader and PSO caches from your game files). |
| **NONE** | No shader/pipeline recompile. Drop-in update; cached CPU translations (`cache\shaders\`) and driver PSO blobs (`cache\pipelines\blobs-*`) stay valid. |
| **PARTIAL** | Only affected shaders and/or pipelines invalidate and rebuild (scoped subsystem edits, per-hash rule tables, or localized pipeline/descriptor changes). Unaffected cached shaders and driver PSO blobs are reused. |
| **FULL** | Core shader-translator/optimizer code, global shader-cache settings (`shader_cache.rs`), descriptor view-heap limits (`descriptor/host.rs`), or global pipeline state/root-signature hashing changed. Keep your `cache\` folder — it invalidates automatically where needed. |

## Cutting a release (maintainers)

Releases are built and published automatically by `.github/workflows/release.yml` whenever a semver tag (`vMAJOR.MINOR.PATCH` or `vMAJOR.MINOR.PATCH-<pre>`) is pushed.

1. Cut and push an annotated tag with the helper script (runs clean-room and Markdown XML checks first):

```bash
./tools/release/cut_release.sh v0.1.0 --push
```

2. Or trigger a test build without publishing a GitHub Release via **Actions -> Release -> Run workflow** with `dry_run: true` (or CLI):

```bash
gh workflow run release.yml -R s3lverd/cesium -f tag=v0.1.0-rc.1 -f dry_run=true
```

3. Set the repository variable `RELEASE_AS_DRAFT=true` if you want tag pushes to create Draft releases for manual review before publishing.

### Linux ZIP executable permissions

`.github/workflows/release.yml` automatically repairs and verifies Linux ZIP metadata. If you ever repack a Linux ZIP manually on Windows, run:

```sh
python3 tools/release/fix_linux_zip_permissions.py path/to/cesium-vX.Y.Z-linux-proton.zip --fix
python3 tools/release/fix_linux_zip_permissions.py path/to/cesium-vX.Y.Z-linux-proton.zip --check
```

## Verifying a download

Hash the downloaded file before running or extracting it and compare against `SHA256SUMS.txt` (or the table in the release notes).

PowerShell:

```powershell
Get-FileHash .\Cesium-Setup-vX.Y.Z.exe -Algorithm SHA256
```

Linux:

```bash
sha256sum -c SHA256SUMS.txt
```

Release executables are unsigned. On Windows SmartScreen ("Windows protected your PC"), click **More info**, confirm the filename and SHA-256 match the release, and click **Run anyway**.
