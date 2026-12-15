#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/scripts/activate_rm65_env.sh"
CONFIG="$REPO_ROOT/config/data_collection/rm65-dual-T05-I01-basket-four-cameras.toml"
OUTPUT="$REPO_ROOT/captures/rm65-dual-T05-I01-basket-video"
SESSION_LOG="$OUTPUT-$(date +%Y%m%d-%H%M%S)-$$.log"
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--check" ) ]]; then
    echo "Usage: bash scripts/run_rm65_T05_I01_basket_video.sh [--check]" >&2
    exit 2
fi
mkdir -p "$REPO_ROOT/captures"
exec > >(tee -a "$SESSION_LOG") 2>&1
echo "Session log: $SESSION_LOG"
RESUME=()
if [[ -f "$OUTPUT/meta/info.json" ]]; then
    RESUME=(--resume)
fi
if [[ "${1:-}" == "--check" ]]; then
    exec python scripts/collect_rm65_dual_uarm.py --config "$CONFIG" \
        --controls keypad --root "$OUTPUT" "${RESUME[@]}" --check-hardware
fi
echo "Task T05-I01 basket variant: left plate first, then right cup; cumulative target 50 saved episodes."
echo "Four cameras enabled. Confirm framing before pressing S."
echo "Cameras: 640x480 at 30 FPS; persistent workers; camera faults pause until a manual S retry."
echo "Keypad: S=start, E=save, D=discard, H=return home (idle), I=delete latest with backup (idle), Q=quit."
echo "Async save: after validation and homing, S may start the next episode while encoding continues; max 2 pending saves. I waits for pending saves; Q drains them."
echo "Output: $OUTPUT"
echo "Startup automatically homes both arms and opens grippers; waits for S."
exec python -u scripts/collect_rm65_dual_uarm.py --config "$CONFIG" \
    --controls keypad --root "$OUTPUT" "${RESUME[@]}" --total-episodes 50 --execute
