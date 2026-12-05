#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root="$(pwd -P)"
export npm_config_cache="$root/.npm-cache"
export CARGO_HOME="$root/.cargo-cache"
export CARGO_TARGET_DIR="$root/desktop/src-tauri/target"
export TMPDIR="$root/tmp"
mkdir -p "$TMPDIR"
cd "$root/desktop"

case "${1:-dev}" in
    setup)
        npm ci --no-audit --no-fund
        cargo fetch --locked --target aarch64-apple-darwin --manifest-path src-tauri/Cargo.toml
        ;;
    check)
        npm run check
        npm run build
        cargo check --locked --manifest-path src-tauri/Cargo.toml
        ;;
    dev) npm run desktop ;;
    *) echo "Usage: bash scripts/desktop-dev.sh [setup|check|dev]" >&2; exit 2 ;;
esac
