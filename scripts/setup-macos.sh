#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
    echo "Run this setup from a native ARM64 shell on Apple Silicon." >&2
    exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required. Add an existing native uv executable to PATH." >&2
    exit 1
fi

python_version="$(cat .python-version)"
bash scripts/uv-local.sh python install --no-bin --no-registry "$python_version"
bash scripts/uv-local.sh sync --locked --no-build --python "$python_version"
