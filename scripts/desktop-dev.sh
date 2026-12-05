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

app="$CARGO_TARGET_DIR/debug/bundle/macos/Vextra.app"

build_app() {
    node_modules/.bin/tauri build --debug --bundles app --no-sign --ci \
        --config '{"bundle":{"icon":["icons/icon.png"]}}' -- --locked --offline
}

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
    app) build_app ;;
    launch)
        if [[ ! -x "$app/Contents/MacOS/vextra-desktop" || ! -f "$app/Contents/Info.plist" ]]; then
            if [[ ! -x node_modules/.bin/tauri ]]; then
                bash "$root/scripts/desktop-dev.sh" setup
            fi
            build_app
        fi
        exec "$app/Contents/MacOS/vextra-desktop"
        ;;
    *) echo "Usage: bash scripts/desktop-dev.sh [setup|check|dev|app|launch]" >&2; exit 2 ;;
esac
