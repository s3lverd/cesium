#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
SCRIPT_PATH="$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"
# shellcheck source=/dev/null
source "$SCRIPT_DIR/common.sh"

REPO_ROOT="$(cesium_repo_root)"
cesium_load_config "$REPO_ROOT"

DRY_RUN=0
RUN_SETUP=0
NO_TAIL=0
PRINT_ENV=0
ZIP_LOGS=0
PROFILE="release"
GAME_ARG=""
PASS_ARGS=()

usage() {
  cat <<'EOF'
Usage: linux/run.sh [options] [game_exe_or_dir] [-- extra cesium args...]

Launch an Xbox Series title via cesium.exe inside Proton (umu-run).

Options:
  --dry-run                Prepare without passing --execute to cesium.exe
  --zip-logs               Collect logs from the configured Linux run without starting a game
  --setup                  Run linux/setup.sh before launching
  --profile <name>         Binary profile: release (default), diag, or tracy
  --gpu <auto|nvidia|amd>  Override GPU vendor detection
  --no-tail                Do not stream play.log to stdout while running
  --print-env              Print resolved environment and command, then exit
  -h, --help               Show this help message
EOF
}

ORIG_ARGS=("$@")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --zip-logs)
      ZIP_LOGS=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --setup)
      RUN_SETUP=1
      shift
      ;;
    --profile)
      if [[ $# -lt 2 ]]; then
        printf 'error: --profile requires an argument.\n' >&2
        exit 1
      fi
      PROFILE="$2"
      shift 2
      ;;
    --gpu)
      if [[ $# -lt 2 ]]; then
        printf 'error: --gpu requires auto, nvidia, or amd.\n' >&2
        exit 1
      fi
      export CESIUM_LINUX_GPU="$2"
      shift 2
      ;;
    --no-tail)
      NO_TAIL=1
      shift
      ;;
    --print-env)
      PRINT_ENV=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      PASS_ARGS+=("$@")
      break
      ;;
    -*)
      PASS_ARGS+=("$1")
      shift
      ;;
    *)
      if [[ -z "$GAME_ARG" ]]; then
        GAME_ARG="$1"
      else
        PASS_ARGS+=("$1")
      fi
      shift
      ;;
  esac
done

case "$PROFILE" in
  release|diag|tracy) ;;
  *)
    printf 'error: invalid profile "%s" (expected release, diag, or tracy).\n' "$PROFILE" >&2
    exit 1
    ;;
esac

if [[ "$ZIP_LOGS" -eq 1 && ( "$RUN_SETUP" -ne 0 || "$DRY_RUN" -ne 0 || "$PRINT_ENV" -ne 0 ) ]]; then
  printf 'error: use --zip-logs separately from --setup, --dry-run or --print-env.\n' >&2
  exit 1
fi

if [[ "$RUN_SETUP" -eq 1 && "$PRINT_ENV" -eq 0 ]]; then
  "$SCRIPT_DIR/setup.sh"
fi

if [[ "$PRINT_ENV" -eq 0 ]] && ! command -v umu-run >/dev/null 2>&1; then
  cesium_reexec_in_nix "$REPO_ROOT" "$SCRIPT_PATH" "${ORIG_ARGS[@]}" || true
  printf 'error: umu-run is required to launch cesium under Proton.\n' >&2
  if [[ -f "$REPO_ROOT/flake.nix" ]]; then
    printf 'Install umu-launcher or run: nix develop "%s"\n' "$REPO_ROOT" >&2
  else
    printf 'Install umu-launcher.\n' >&2
  fi
  exit 1
fi

CESIUM_EXE="$REPO_ROOT/target/x86_64-pc-windows-msvc/$PROFILE/cesium.exe"
if [[ ! -f "$CESIUM_EXE" && -f "$REPO_ROOT/bin/cesium.exe" ]]; then
  # Release package layout: prebuilt binary beside the linux/ folder.
  CESIUM_EXE="$REPO_ROOT/bin/cesium.exe"
fi
if [[ ! -f "$CESIUM_EXE" ]]; then
  printf 'error: cesium.exe not found at %s\n' "$CESIUM_EXE" >&2
  printf 'Build it first with: %s/build.sh%s, or use a release package (bin/cesium.exe).\n' "$SCRIPT_DIR" "$([[ "$PROFILE" == "release" ]] || printf ' --%s' "$PROFILE")" >&2
  exit 1
fi

PROTON_DIR="$(cesium_find_proton || true)"
if [[ -z "$PROTON_DIR" ]]; then
  printf 'error: no Steam Proton installation found. Set PROTONPATH=/path/to/proton.\n' >&2
  exit 1
fi

export GAMEID="${GAMEID:-umu-default}"
export PROTONPATH="$PROTON_DIR"
export CESIUM_CACHE_DIR="${CESIUM_CACHE_DIR:-$(cesium_to_wine_path "$CESIUM_LINUX_CACHE")}"
export CESIUM_DATA_DIR="${CESIUM_DATA_DIR:-$(cesium_to_wine_path "$CESIUM_LINUX_DATA/data")}"

if [[ "$ZIP_LOGS" -eq 1 ]]; then
  log_args=()
  log_mount=()
  if [[ -f "$CESIUM_LINUX_LOG" ]]; then
    log_args=(--play-log "$(cesium_to_wine_path "$CESIUM_LINUX_LOG")")
    log_mount=("$CESIUM_LINUX_LOG")
  else
    printf 'warning: play log missing at %s; collecting remaining diagnostics.\n' "$CESIUM_LINUX_LOG" >&2
  fi
  data_mount="$(cesium_wine_dir_on_host "$CESIUM_DATA_DIR" "$WINEPREFIX")"
  # As in a normal launch, expose the cache so a pipeline directory named
  # in settings.ini can be reached. The CLI selects its diagnostic text files.
  cache_mount="$(cesium_wine_dir_on_host "$CESIUM_CACHE_DIR" "$WINEPREFIX")"
  pipeline_mount="$(cesium_wine_dir_on_host "${CESIUM_PIPELINE_CACHE_DIR:-}" "$WINEPREFIX")"
  PV_RW="$(cesium_collect_pv_paths "$REPO_ROOT" "$CESIUM_LINUX_DATA" "$CESIUM_LINUX_CACHE" "$WINEPREFIX" "$data_mount" "$cache_mount" "$pipeline_mount" "${log_mount[@]}")"
  if [[ -n "$PV_RW" ]]; then
    export PRESSURE_VESSEL_FILESYSTEMS_RW="$PV_RW"
  fi
  exec umu-run "$CESIUM_EXE" zip-logs "${log_args[@]}"
fi

cesium_find_exe_in_dir() {
  local dir="$1"
  local manifest="" exe_rel="" f
  for f in "$dir/MicrosoftGame.config" "$dir/microsoftgame.config"; do
    [[ -f "$f" ]] && { manifest="$f"; break; }
  done
  if [[ -n "$manifest" ]]; then
    local content exe_re
    content="$(<"$manifest")"
    exe_re='<[Ee][Xx][Ee][Cc][Uu][Tt][Aa][Bb][Ll][Ee][^>]*[Nn][Aa][Mm][Ee]=["'\'']([^"'\'']+)["'\'']'
    if [[ "$content" =~ $exe_re ]]; then
      exe_rel="${BASH_REMATCH[1]//\\//}"
      if [[ "$exe_rel" != /* && "$exe_rel" != *..* && -f "$dir/$exe_rel" ]]; then
        printf '%s\n' "$dir/$exe_rel"
        return 0
      fi
    fi
  fi
  local -a exes=()
  shopt -s nullglob nocaseglob
  for f in "$dir"/*.exe; do
    [[ -f "$f" ]] || continue
    local base="${f##*/}"
    [[ "${base,,}" == "cesium.exe" ]] && continue
    exes+=("$f")
  done
  shopt -u nullglob nocaseglob
  if [[ "${#exes[@]}" -eq 1 ]]; then
    printf '%s\n' "${exes[0]}"
    return 0
  fi
  return 1
}

GAME_INPUT="${GAME_ARG:-${CESIUM_GAME_EXE:-}}"
if [[ -z "$GAME_INPUT" ]]; then
  printf 'error: no game executable specified.\n' >&2
  printf 'Pass /path/to/game-folder (containing MicrosoftGame.config) or /path/to/title.exe, or set CESIUM_GAME_EXE in ~/.config/cesium/linux.env.\n' >&2
  exit 1
fi

if [[ -d "$GAME_INPUT" ]]; then
  if GAME_EXE="$(cesium_find_exe_in_dir "$GAME_INPUT")"; then
    :
  elif [[ -d "$GAME_INPUT/Content" ]] && GAME_EXE="$(cesium_find_exe_in_dir "$GAME_INPUT/Content")"; then
    :
  elif [[ -d "$GAME_INPUT/game" ]] && GAME_EXE="$(cesium_find_exe_in_dir "$GAME_INPUT/game")"; then
    :
  else
    printf 'error: could not resolve a game executable inside directory "%s". Pass the executable path or a folder with MicrosoftGame.config.\n' "$GAME_INPUT" >&2
    exit 1
  fi
else
  GAME_EXE="$GAME_INPUT"
fi

if [[ ! -f "$GAME_EXE" ]]; then
  printf 'error: game executable not found: %s\n' "$GAME_EXE" >&2
  exit 1
fi
GAME_EXE="$(cesium_abspath "$GAME_EXE")"
GAME_DIR="$(dirname "$GAME_EXE")"

if [[ ! -f "$WINEPREFIX/pfx/system.reg" ]]; then
  printf 'warning: Proton prefix %s is not initialized yet; run %s/setup.sh first for best results.\n' "$WINEPREFIX" "$SCRIPT_DIR" >&2
elif cesium_has_old_d3dcompiler; then
  printf 'warning: d3dcompiler_47.dll is an outdated 2013 version; run %s/setup.sh to update it for host ray tracing.\n' "$SCRIPT_DIR" >&2
elif ! cesium_has_native_d3dcompiler; then
  printf 'warning: native d3dcompiler_47.dll is not installed in %s/pfx; host ray tracing will stay disabled until %s/setup.sh runs.\n' "$WINEPREFIX" "$SCRIPT_DIR" >&2
fi

if [[ -n "${CESIUM_RESOLUTION:-}" ]]; then
  printf 'warning: CESIUM_RESOLUTION=%s is set; Xbox Series X builds allocate a fixed 64 MiB 4K backbuffer arena and can assert on lower resolutions.\n' "$CESIUM_RESOLUTION" >&2
fi

GPU_VENDOR="$(cesium_detect_gpu)"
CPUS="$(nproc 2>/dev/null || echo 8)"
PRELOAD_DEFAULT="$(( (CPUS * 3) / 4 ))"
[[ "$PRELOAD_DEFAULT" -lt 4 ]] && PRELOAD_DEFAULT=4
[[ "$PRELOAD_DEFAULT" -gt 18 ]] && PRELOAD_DEFAULT=18

DSTORAGE_DEFAULT="$(( (CPUS * 2) / 3 ))"
[[ "$DSTORAGE_DEFAULT" -lt 4 ]] && DSTORAGE_DEFAULT=4
[[ "$DSTORAGE_DEFAULT" -gt 16 ]] && DSTORAGE_DEFAULT=16

# When CESIUM_PIPELINE_BLOBS=0 (#732 RADV/RDNA2 workaround), avoid forcing
# vkd3d-proton's pipeline_library_app_cache unless the user set VKD3D_CONFIG.
_blobs_lower="${CESIUM_PIPELINE_BLOBS:-1}"
_blobs_lower="${_blobs_lower,,}"
if [[ "$_blobs_lower" != "0" && "$_blobs_lower" != "off" ]]; then
  export VKD3D_CONFIG="${VKD3D_CONFIG:-pipeline_library_app_cache}"
fi

# Runtime shader lifting needs no bundled shader-replace directory.
# If the user explicitly sets CESIUM_SHADER_REPLACE, pass it through unchanged.

export CESIUM_FRAME_RATE="${CESIUM_FRAME_RATE:-60}"
# Leave CESIUM_PRELOAD_THREADS unset unless the user chose one so cesium's
# RAM- and UMA-aware worker cap protects 16 GB systems and handhelds (#456, #755).
export CESIUM_DSTORAGE_WORKERS="${CESIUM_DSTORAGE_WORKERS:-$DSTORAGE_DEFAULT}"
export CESIUM_DSTORAGE_STAGING_MB="${CESIUM_DSTORAGE_STAGING_MB:-128}"
export CESIUM_DSTORAGE_CACHE_GB="${CESIUM_DSTORAGE_CACHE_GB:-64}"

# Discover libraries without pinning the upscaler or its mode over settings.ini/F10.
dlss_symlinks=()
case "$GPU_VENDOR" in
  nvidia)
    export PROTON_FORCE_NVAPI="${PROTON_FORCE_NVAPI:-1}"
    export VKD3D_FILTER_DEVICE_NAME="${VKD3D_FILTER_DEVICE_NAME:-NVIDIA}"
    export DXVK_FILTER_DEVICE_NAME="${DXVK_FILTER_DEVICE_NAME:-NVIDIA}"
    export __GL_SHADER_DISK_CACHE="${__GL_SHADER_DISK_CACHE:-1}"
    export __GL_SHADER_DISK_CACHE_SKIP_CLEANUP="${__GL_SHADER_DISK_CACHE_SKIP_CLEANUP:-1}"
    export __GL_SHADER_DISK_CACHE_PATH="${__GL_SHADER_DISK_CACHE_PATH:-$CESIUM_LINUX_CACHE/gl-shader-cache}"

    if [[ -e "$CESIUM_LINUX_DLSS_DIR/nvngx_dlss.dll" ]]; then
      export CESIUM_DLSS_PATH="${CESIUM_DLSS_PATH:-$(cesium_to_wine_path "$CESIUM_LINUX_DLSS_DIR")}"
      export CESIUM_REFLEX="${CESIUM_REFLEX:-boost}"
      dlss_symlinks+=("$CESIUM_LINUX_DLSS_DIR/nvngx_dlss.dll")
      if [[ -e "$CESIUM_LINUX_DLSS_DIR/nvngx_dlssg.dll" ]]; then
        export CESIUM_FRAME_GENERATION="${CESIUM_FRAME_GENERATION:-2x}"
        # The generator is left unnamed on purpose: one named here is never
        # replaced when it fails, and DLSS's cannot generate on RTX 20/30 (it
        # needs an RTX 40 or newer card; NGX answers 0xBAD00001
        # FeatureNotSupported), so naming it leaves frame generation off for
        # the whole run. Unnamed, the layer takes DLSS's where it can generate
        # and FSR's where it cannot. Name one here
        # (CESIUM_FRAME_GENERATOR=dlss|fsr|mvfg|ditto) to pin it.
        dlss_symlinks+=("$CESIUM_LINUX_DLSS_DIR/nvngx_dlssg.dll")
      fi
      if [[ -e "$CESIUM_LINUX_DLSS_DIR/nvngx_dlssd.dll" ]]; then
        dlss_symlinks+=("$CESIUM_LINUX_DLSS_DIR/nvngx_dlssd.dll")
      fi
    fi
    ;;
  amd)
    export AMD_VULKAN_ICD="${AMD_VULKAN_ICD:-RADV}"
    # The glass prepass is left out for AMD's Windows compiler (amdxc64), which
    # RADV is not: keep it.
    export CESIUM_AMD_GLASS_PREPASS="${CESIUM_AMD_GLASS_PREPASS:-1}"
    # FSR 4 in place of FSR 3.1, when this Proton can (cesium_proton_has_fsr4).
    if cesium_proton_has_fsr4 "$PROTON_DIR"; then
      export PROTON_FSR4_UPGRADE="${PROTON_FSR4_UPGRADE:-1}"
    fi
    if [[ -z "${CESIUM_FSR_PATH:-}" && -f "$CESIUM_LINUX_FSR_DIR/amd_fidelityfx_loader_dx12.dll" ]]; then
      CESIUM_FSR_PATH="$(cesium_to_wine_path "$CESIUM_LINUX_FSR_DIR")"
      export CESIUM_FSR_PATH
    elif [[ -z "${CESIUM_FSR_PATH:-}" && -f "$REPO_ROOT/bin/fsr/amd_fidelityfx_loader_dx12.dll" ]]; then
      # Release package: the DLLs it ships.
      CESIUM_FSR_PATH="$(cesium_to_wine_path "$REPO_ROOT/bin/fsr")"
      export CESIUM_FSR_PATH
    fi
    if [[ "${CESIUM_RADV_TRANSFER_QUEUE:-0}" == "1" ]]; then
      case ",${RADV_EXPERIMENTAL:-}," in
        *,transfer_queue,*) ;;
        ,,) export RADV_EXPERIMENTAL="transfer_queue" ;;
        *) export RADV_EXPERIMENTAL="${RADV_EXPERIMENTAL},transfer_queue" ;;
      esac
    fi
    ;;
esac

PV_RW="$(cesium_collect_pv_paths \
  "$REPO_ROOT" \
  "$GAME_DIR" \
  "$CESIUM_LINUX_DATA" \
  "$CESIUM_LINUX_CACHE" \
  "$WINEPREFIX" \
  "$CESIUM_LINUX_DLSS_DIR" \
  "${dlss_symlinks[@]}")"
if [[ -n "$PV_RW" ]]; then
  export PRESSURE_VESSEL_FILESYSTEMS_RW="$PV_RW"
fi

CESIUM_EXE_WIN="$(cesium_to_wine_path "$CESIUM_EXE")"
GAME_EXE_WIN="$(cesium_to_wine_path "$GAME_EXE")"
LOG_WIN="$(cesium_to_wine_path "$CESIUM_LINUX_LOG")"

RUN_ARGS=("run" "$GAME_EXE_WIN")
if [[ "$DRY_RUN" -eq 0 ]]; then
  RUN_ARGS+=("--execute")
fi
RUN_ARGS+=("${PASS_ARGS[@]}")

if [[ "$PRINT_ENV" -eq 1 ]]; then
  cat <<EOF
GPU vendor:                   $GPU_VENDOR
PROTONPATH:                   $PROTONPATH
WINEPREFIX:                   $WINEPREFIX
CESIUM_LINUX_DATA:              $CESIUM_LINUX_DATA
CESIUM_LINUX_CACHE:             $CESIUM_LINUX_CACHE
PRESSURE_VESSEL_FILESYSTEMS_RW=${PRESSURE_VESSEL_FILESYSTEMS_RW:-}
CESIUM_CACHE_DIR:               $CESIUM_CACHE_DIR
CESIUM_DATA_DIR:                $CESIUM_DATA_DIR
CESIUM_SHADER_REPLACE:          ${CESIUM_SHADER_REPLACE:-}
CESIUM_DLSS_PATH:               ${CESIUM_DLSS_PATH:-}
CESIUM_UPSCALER:                ${CESIUM_UPSCALER:-}
CESIUM_UPSCALER_SCALE:          ${CESIUM_UPSCALER_SCALE:-}
CESIUM_FRAME_GENERATION:        ${CESIUM_FRAME_GENERATION:-}
CESIUM_FRAME_GENERATOR:         ${CESIUM_FRAME_GENERATOR:-}
CESIUM_REFLEX:                  ${CESIUM_REFLEX:-}
CESIUM_DISPLAY_MODE:            ${CESIUM_DISPLAY_MODE:-}
CESIUM_PRELOAD_THREADS:         ${CESIUM_PRELOAD_THREADS:-}
CESIUM_DSTORAGE_WORKERS:        ${CESIUM_DSTORAGE_WORKERS:-}
CESIUM_EXE_WIN:                 $CESIUM_EXE_WIN
GAME_EXE_WIN:                 $GAME_EXE_WIN
LOG_WIN:                      $LOG_WIN
EOF
  exit 0
fi

mkdir -p "$(dirname "$CESIUM_LINUX_LOG")" "$CESIUM_LINUX_DATA/data" "$CESIUM_LINUX_CACHE/gl-shader-cache"
: > "$CESIUM_LINUX_LOG"

BATCH_ARGS=()
for arg in "${RUN_ARGS[@]}"; do
  # Quote any argument that contains spaces for cmd.exe.
  if [[ "$arg" == *[[:space:]]* ]]; then
    BATCH_ARGS+=("\"$arg\"")
  else
    BATCH_ARGS+=("$arg")
  fi
done

BATCH_FILE="$(mktemp -p "$CESIUM_LINUX_CACHE" cesium-launch.XXXXXX.cmd)"
BATCH_WIN="$(cesium_to_wine_path "$BATCH_FILE")"

cat > "$BATCH_FILE" <<EOF
@echo off
"$CESIUM_EXE_WIN" ${BATCH_ARGS[*]} > "$LOG_WIN" 2>&1
set CESIUM_RC=%ERRORLEVEL%
echo [cesium exited with code %CESIUM_RC%] >> "$LOG_WIN"
exit /b %CESIUM_RC%
EOF

TAIL_PID=""
cleanup() {
  cesium_inhibit_idle_stop
  if [[ -n "$TAIL_PID" ]]; then
    kill "$TAIL_PID" 2>/dev/null || true
    wait "$TAIL_PID" 2>/dev/null || true
  fi
  rm -f "$BATCH_FILE"
}
trap cleanup EXIT

if [[ "$NO_TAIL" -eq 0 ]]; then
  tail -n +1 -f "$CESIUM_LINUX_LOG" &
  TAIL_PID=$!
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
  cesium_inhibit_idle_start || true
fi

# AMD's FidelityFX frame generation reads the Windows build and does not start on a Windows 10
# build, which is what a Proton prefix reports ("the context could not be made (FidelityFX 6)").
# Report Windows 11 to cesium.exe only (Wine's per-program setting), once per prefix.
# CESIUM_WIN11=0 leaves the prefix as it is.
if [[ "$DRY_RUN" -eq 0 && "$GPU_VENDOR" == "amd" && -n "${CESIUM_FSR_PATH:-}" && "${CESIUM_WIN11:-1}" != "0" ]]     && ! cesium_has_win11_appdefault "$WINEPREFIX/pfx/user.reg"; then
  printf 'Reporting Windows 11 to cesium.exe for FSR frame generation (CESIUM_WIN11=0 skips this)...
'
  if ! umu-run reg add 'HKCU\Software\Wine\AppDefaults\cesium.exe' /v Version /t REG_SZ /d win11 /f >/dev/null 2>&1; then
    printf 'warning: could not set Windows 11 for cesium.exe: FSR frame generation may not start.
' >&2
  fi
fi

set +e
umu-run cmd /c "$BATCH_WIN"
UMU_RC=$?
set -e

sleep 0.2
CESIUM_RC="$(sed -n 's/^\[cesium exited with code \([0-9-]*\)\].*/\1/p' "$CESIUM_LINUX_LOG" | tail -n 1 | tr -d '\r')"

# A run that ended before its first frame (#4000): say what is known and which
# Proton to try, whatever the exit status was.
cesium_no_first_frame_hint "$CESIUM_LINUX_LOG" "$PROTON_DIR"

if [[ "$UMU_RC" -ne 0 ]]; then
  exit "$UMU_RC"
fi
if [[ -n "$CESIUM_RC" && "$CESIUM_RC" -ne 0 ]]; then
  exit "$CESIUM_RC"
fi
