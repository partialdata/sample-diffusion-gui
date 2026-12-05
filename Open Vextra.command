#!/bin/bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
exec bash scripts/desktop-dev.sh launch
