#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
UR10_PYTHON="${UR10_PYTHON:-/home/syr/anaconda3/envs/pi05/bin/python}"
exec "$UR10_PYTHON" scripts/preview_ur10_task3_cameras.py "$@"
