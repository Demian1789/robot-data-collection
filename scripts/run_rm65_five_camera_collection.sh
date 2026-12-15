#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source scripts/activate_rm65_env.sh
exec python -u -m scripts.run_rm65_five_camera_collection "$@"
