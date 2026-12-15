#!/usr/bin/env bash
# Compatibility entrypoint for the batch whose observed task was corrected.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
echo "This batch was relabeled: T05-I03 basket variant (left cup, then right plate)."
echo "Using scripts/run_rm65_T05_I03_basket_video.sh and the corrected fixed dataset."
exec bash "$REPO_ROOT/scripts/run_rm65_T05_I03_basket_video.sh" "$@"
