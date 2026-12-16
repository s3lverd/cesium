#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

RUNTIME_DIR=""
BUILD_CESIUM=0
CESIUM_EXE=""
VERSION=""
OUT=""
OUT_REMOVER=""
REMOVER_ONLY=0

usage() {
  cat <<'EOF'
Usage: ./build.sh --runtime-dir <dir> [options]
       ./build.sh --remover-only [--out-remover <path>]

Options:
  --runtime-dir <dir>      Extracted Cesium release folder (required unless --remover-only)
  --build-cesium           Cross-build bin/cesium.exe from repo root with cargo-xwin
  --cesium-exe <path>      Overlay a prebuilt cesium.exe onto bin/cesium.exe
  --version <ver>          Dotted numeric version (default: UTC HEAD YYYY.M.D.HHMM)
  --out <path>             Output setup exe path (default: dist/Cesium-Setup-<version>.exe)
  --out-remover <path>     Output remover exe path (default: dist/Remove Cesium.exe)
  --remover-only           Build only the standalone Remove Cesium.exe cleanup tool
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --runtime-dir)
      RUNTIME_DIR="${2:-}"
      shift 2
      ;;
    --build-cesium)
      BUILD_CESIUM=1
      shift
      ;;
    --cesium-exe)
      CESIUM_EXE="${2:-}"
      shift 2
      ;;
    --version)
      VERSION="${2:-}"
      shift 2
      ;;
    --out)
      OUT="${2:-}"
      shift 2
      ;;
    --out-remover)
      OUT_REMOVER="${2:-}"
      shift 2
      ;;
    --remover-only)
      REMOVER_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if ! cargo xwin --version >/dev/null 2>&1; then
  cat >&2 <<'EOF'
Error: cargo-xwin is required to cross-compile Windows launcher binaries from macOS/Linux.

Install it first:
  rustup target add x86_64-pc-windows-msvc
  cargo install cargo-xwin

On Windows, run build.ps1 instead (it uses the native MSVC toolchain directly).
EOF
  exit 1
fi

if [[ -z "$OUT_REMOVER" ]]; then
  OUT_REMOVER="$SCRIPT_DIR/dist/Remove Cesium.exe"
fi

echo "Cross-building Remove Cesium.exe (x86_64-pc-windows-msvc)..."
(cd "$SCRIPT_DIR" && cargo xwin build --release --target x86_64-pc-windows-msvc -p cesium-remover --bin remove-cesium)
REMOVER_EXE="$SCRIPT_DIR/target/x86_64-pc-windows-msvc/release/remove-cesium.exe"
if [[ ! -f "$REMOVER_EXE" ]]; then
  echo "Error: remover binary not found at $REMOVER_EXE" >&2
  exit 1
fi
mkdir -p "$(dirname "$OUT_REMOVER")"
cp -f "$REMOVER_EXE" "$OUT_REMOVER"
echo "Built $OUT_REMOVER"

if [[ "$REMOVER_ONLY" -eq 1 ]]; then
  exit 0
fi

if [[ -z "$RUNTIME_DIR" ]]; then
  echo "Error: --runtime-dir is required." >&2
  usage >&2
  exit 1
fi

if [[ ! -d "$RUNTIME_DIR" ]]; then
  echo "Error: runtime directory not found: $RUNTIME_DIR" >&2
  exit 1
fi

if [[ "$BUILD_CESIUM" -eq 1 && -n "$CESIUM_EXE" ]]; then
  echo "Error: pass either --build-cesium or --cesium-exe, not both." >&2
  exit 1
fi

if [[ -n "$CESIUM_EXE" && ! -f "$CESIUM_EXE" ]]; then
  echo "Error: --cesium-exe file not found: $CESIUM_EXE" >&2
  exit 1
fi

COMMIT="$(git -C "$REPO_ROOT" rev-parse --short HEAD)"
BRANCH="$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD)"
BUILT_AT="$(TZ=UTC git -C "$REPO_ROOT" show -s --format=%cd --date=format-local:%Y-%m-%dT%H:%M:%SZ HEAD)"

if [[ -z "$VERSION" ]]; then
  YEAR="$(TZ=UTC git -C "$REPO_ROOT" show -s --format=%cd --date=format-local:%Y HEAD)"
  MONTH="$(TZ=UTC git -C "$REPO_ROOT" show -s --format=%cd --date=format-local:%m HEAD)"
  DAY="$(TZ=UTC git -C "$REPO_ROOT" show -s --format=%cd --date=format-local:%d HEAD)"
  HHMM="$(TZ=UTC git -C "$REPO_ROOT" show -s --format=%cd --date=format-local:%H%M HEAD)"
  VERSION="${YEAR}.${MONTH#0}.${DAY#0}.${HHMM}"
fi

if [[ -z "$OUT" ]]; then
  OUT="$SCRIPT_DIR/dist/Cesium-Setup-${VERSION}.exe"
fi

OVERLAY_CESIUM_EXE="$CESIUM_EXE"
if [[ "$BUILD_CESIUM" -eq 1 ]]; then
  echo "Cross-building cesium.exe (x86_64-pc-windows-msvc)..."
  (cd "$REPO_ROOT" && cargo xwin build --release -p cesium --target x86_64-pc-windows-msvc)
  OVERLAY_CESIUM_EXE="$REPO_ROOT/target/x86_64-pc-windows-msvc/release/cesium.exe"
  if [[ ! -f "$OVERLAY_CESIUM_EXE" ]]; then
    echo "Error: built cesium.exe not found at $OVERLAY_CESIUM_EXE" >&2
    exit 1
  fi
fi

echo "Cross-building Cesium launcher stub (x86_64-pc-windows-msvc)..."
(cd "$SCRIPT_DIR" && cargo xwin build --release --target x86_64-pc-windows-msvc --bin Cesium)

echo "Building native cesium-pack..."
(cd "$SCRIPT_DIR" && cargo build --release -p cesium-pack)

STUB_EXE="$SCRIPT_DIR/target/x86_64-pc-windows-msvc/release/Cesium.exe"
PACK_BIN="$SCRIPT_DIR/target/release/cesium-pack"

if [[ ! -f "$STUB_EXE" ]]; then
  echo "Error: launcher stub not found at $STUB_EXE" >&2
  exit 1
fi

TEMP_STAGE=""
cleanup() {
  if [[ -n "$TEMP_STAGE" && -d "$TEMP_STAGE" ]]; then
    rm -rf "$TEMP_STAGE"
  fi
}
trap cleanup EXIT

PACK_RUNTIME_DIR="$RUNTIME_DIR"
if [[ -n "$OVERLAY_CESIUM_EXE" ]]; then
  TEMP_STAGE="$(mktemp -d "${TMPDIR:-/tmp}/cesium-pack-stage.XXXXXX")"
  cp -R "$RUNTIME_DIR/." "$TEMP_STAGE/"
  mkdir -p "$TEMP_STAGE/bin"
  cp -f "$OVERLAY_CESIUM_EXE" "$TEMP_STAGE/bin/cesium.exe"
  PACK_RUNTIME_DIR="$TEMP_STAGE"
fi

mkdir -p "$(dirname "$OUT")"

echo "Packing $OUT (version $VERSION, commit $COMMIT, branch $BRANCH)..."
"$PACK_BIN" \
  --stub "$STUB_EXE" \
  --runtime "$PACK_RUNTIME_DIR" \
  --out "$OUT" \
  --version "$VERSION" \
  --commit "$COMMIT" \
  --branch "$BRANCH" \
  --built-at "$BUILT_AT"
