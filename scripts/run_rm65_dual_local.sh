#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/scripts/activate_rm65_env.sh"
CONFIG="$REPO_ROOT/config/data_collection/rm65-dual-uarm-local.toml"
OUTPUT="$REPO_ROOT/captures/rm65-dual-$(date +%Y%m%d-%H%M%S)-$$"
if [[ "${1:-}" == "--check" ]]; then
    exec python scripts/collect_rm65_dual_uarm.py --config "$CONFIG" --no-cameras \
        --controls keypad --root "$OUTPUT" --check-hardware
fi
python scripts/collect_rm65_dual_uarm.py --config "$CONFIG" --no-cameras \
    --controls keypad --root "$OUTPUT" --check-hardware
echo "Output: $OUTPUT"
echo "Starting: automatic homing and gripper opening, then USB keypad Start (S) to follow/record."
exec python scripts/collect_rm65_dual_uarm.py --config "$CONFIG" --no-cameras \
    --controls keypad --root "$OUTPUT" --episodes 100 --execute
