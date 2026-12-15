#!/usr/bin/env bash
# Read-only checks for the current remaining single-arm batches.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
for instruction in I03 I04; do
  bash scripts/run_ur10_task6_collection.sh --instruction "$instruction" --recollect --check-config
done
for instruction in I01 I02; do
  bash scripts/run_ur10_task7_collection.sh --instruction "$instruction" --check-config
done
for instruction in I01 I02 I03 I04 I05; do
  bash scripts/run_ur10_task8_collection.sh --instruction "$instruction" --check-config
done
