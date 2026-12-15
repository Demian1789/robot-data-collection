#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--check" && "$1" != "--check-config" ) ]]; then
    echo "Usage: bash scripts/run_rm65_dual_five_camera_test.sh [--check|--check-config]" >&2
    exit 2
fi
source "$REPO_ROOT/scripts/activate_rm65_env.sh"
CONFIG="$REPO_ROOT/config/data_collection/rm65-dual-five-camera-test.toml"
OUTPUT="$REPO_ROOT/captures/tests/rm65-dual-five-camera-20261113"
RESUME=()
if [[ -f "$OUTPUT/meta/info.json" ]]; then
    RESUME=(--resume)
fi
ARGS=(--config "$CONFIG" --controls keypad --root "$OUTPUT" "${RESUME[@]}" --total-episodes 5)
if [[ "${1:-}" == "--check-config" ]]; then
    exec python scripts/collect_rm65_dual_uarm.py "${ARGS[@]}"
fi
mkdir -p "$REPO_ROOT/captures/tests"
SESSION_LOG="$OUTPUT-$(date +%Y%m%d-%H%M%S)-$$.log"
exec > >(tee -a "$SESSION_LOG") 2>&1
echo "Session log: $SESSION_LOG"
echo "Test output: $OUTPUT"
echo "Exit the standalone teleop with Q before running this collector."
if [[ "${1:-}" == "--check" ]]; then
    echo "Read-only hardware check: five camera streams, both leaders, both followers and grippers. No arm motion."
    exec python -u scripts/collect_rm65_dual_uarm.py "${ARGS[@]}" --check-hardware
fi
echo "Dual RM65 test: cumulative target 5 saved episodes; restarting resumes this test dataset."
echo "Cameras: two wrists + three external views, 640x480 at 30 FPS; dataset 15 FPS; smooth teleop 50 Hz."
echo "Task: left arm plate into basket, then right arm cup into basket."
echo "Keypad: S=start, E=save, D=discard, H=home (idle), Q=quit. Each saved episode must last at least 5 seconds."
echo "Startup automatically homes both arms and opens grippers; E/D return both arms home. Wait for ready before S."
echo "Checking hardware before starting collection..."
python -u scripts/collect_rm65_dual_uarm.py "${ARGS[@]}" --check-hardware
exec python -u scripts/collect_rm65_dual_uarm.py "${ARGS[@]}" --execute
