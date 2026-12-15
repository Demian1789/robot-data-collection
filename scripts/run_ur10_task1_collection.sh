#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
UR10_PYTHON="${UR10_PYTHON:-/home/syr/anaconda3/envs/pi05/bin/python}"
export PYTHONFAULTHANDLER="${PYTHONFAULTHANDLER:-1}"
exec "$UR10_PYTHON" scripts/collect_ur10_task1.py "$@"
