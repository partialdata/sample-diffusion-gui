#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root="$(pwd -P)"
project="$root"
if [[ "${1-}" == "--stable-audio" ]]; then
    project="$root/runtimes/stable-audio"
    shift
fi
export UV_PROJECT_ENVIRONMENT="$project/.venv"
export UV_CACHE_DIR="$root/.uv-cache"
export UV_PYTHON_CACHE_DIR="$UV_CACHE_DIR/python"
export UV_PYTHON_INSTALL_DIR="$root/.uv-python"
export UV_PYTHON_BIN_DIR="$root/.uv-bin"
export UV_NO_MODIFY_PATH=1
export UV_MANAGED_PYTHON=1
export UV_PYTHON_DOWNLOADS=manual
export TMPDIR="$root/tmp"
export XDG_CACHE_HOME="$UV_CACHE_DIR/xdg"
export XDG_CONFIG_HOME="$UV_CACHE_DIR/config"
export NUMBA_CACHE_DIR="$UV_CACHE_DIR/numba"
export TORCH_HOME="$UV_CACHE_DIR/torch"
export PYTHONNOUSERSITE=1
mkdir -p "$TMPDIR"

# Use the repository paths above even when another environment is active.
unset VIRTUAL_ENV CONDA_PREFIX UV_CONFIG_FILE UV_NO_CONFIG UV_PYTHON
if [[ "${1-}" == "--exec-python" ]]; then
    shift
    exec "$UV_PROJECT_ENVIRONMENT/bin/python" "$@"
fi
exec uv --project "$project" "$@"
