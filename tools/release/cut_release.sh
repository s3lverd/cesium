#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

TAG=""
PUSH=0
ALLOW_DIRTY=0
MESSAGE=""

usage() {
  cat <<'EOF'
Usage: ./tools/release/cut_release.sh <tag> [options]

Creates a validated, annotated semver tag (e.g. v0.1.0 or v0.1.0-rc.1) after
running clean-room and Markdown XML checks locally. Pushing the tag triggers
the GitHub Actions Release workflow.

Options:
  --push            Push the tag to origin after creating it
  --message <text>  Custom annotated tag message (default: "Cesium <tag>")
  --allow-dirty     Allow tagging when tracked files have uncommitted edits
  -h, --help        Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --push)
      PUSH=1
      shift
      ;;
    --message)
      MESSAGE="${2:-}"
      shift 2
      ;;
    --allow-dirty)
      ALLOW_DIRTY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
    *)
      if [[ -n "$TAG" ]]; then
        echo "Unexpected extra argument: $1" >&2
        usage >&2
        exit 1
      fi
      TAG="$1"
      shift
      ;;
  esac
done

if [[ -z "$TAG" ]]; then
  echo "Error: release tag is required (e.g. v0.1.0)." >&2
  usage >&2
  exit 1
fi

tag_re='^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$'
if [[ ! "$TAG" =~ $tag_re ]]; then
  echo "Error: tag '$TAG' must match vMAJOR.MINOR.PATCH[-prerelease] (e.g. v0.1.0 or v0.1.0-rc.1)." >&2
  exit 1
fi

cd "$REPO_ROOT"

if [[ "$ALLOW_DIRTY" -eq 0 ]]; then
  if ! git diff --quiet || ! git diff --cached --quiet; then
    echo "Error: tracked files have uncommitted changes. Commit or stash first (or pass --allow-dirty)." >&2
    exit 1
  fi
fi

if git rev-parse -q --verify "refs/tags/$TAG" >/dev/null; then
  echo "Error: tag '$TAG' already exists locally." >&2
  exit 1
fi

if git ls-remote --exit-code --tags origin "refs/tags/$TAG" >/dev/null 2>&1; then
  echo "Error: tag '$TAG' already exists on origin." >&2
  exit 1
fi

echo "Running clean-room compliance and Markdown XML checks..."
python3 tools/compliance/check_cleanroom.py
python3 tools/markdown-xml/check_markdown_xml.py

PREV_TAG="$(git tag --merged HEAD --sort=-v:refname 'v*' | head -n 1 || true)"
HEAD_SHA="$(git rev-parse --short=12 HEAD)"
BRANCH="$(git rev-parse --abbrev-ref HEAD)"

echo ""
echo "Release summary:"
echo "  Tag:          $TAG"
echo "  Branch:       $BRANCH"
echo "  Commit:       $HEAD_SHA"
echo "  Previous tag: ${PREV_TAG:-<none (initial release)>}"
if [[ -n "$PREV_TAG" ]]; then
  COMMIT_COUNT="$(git rev-list --count "${PREV_TAG}..HEAD")"
  echo "  Commits:      $COMMIT_COUNT since $PREV_TAG"
fi

if [[ -z "$MESSAGE" ]]; then
  MESSAGE="Cesium $TAG"
fi

git tag -a "$TAG" -m "$MESSAGE"
echo ""
echo "Created annotated tag '$TAG' at $HEAD_SHA."

if [[ "$PUSH" -eq 1 ]]; then
  echo "Pushing tag '$TAG' to origin..."
  git push origin "$TAG"
  echo "Tag pushed. Watch the Release workflow with: gh run watch -R s3lverd/cesium"
else
  echo "Next step: git push origin $TAG"
fi
