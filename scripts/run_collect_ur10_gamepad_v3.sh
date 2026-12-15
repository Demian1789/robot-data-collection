#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

CONDA_ENV="${CONDA_ENV:-pi05}"
CONFIG="${CONFIG:-${REPO_ROOT}/config/data_collection/ur10-gamepad-all-objects.toml}"

cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${REPO_ROOT}/packages/openpi-client/src${PYTHONPATH:+:${PYTHONPATH}}"

if ! command -v conda >/dev/null 2>&1; then
  if [[ -f "${HOME}/anaconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck source=/dev/null
    set +u
    source "${HOME}/anaconda3/etc/profile.d/conda.sh"
    set -u
  else
    echo "conda not found. Set CONDA_ENV or source conda before running." >&2
    exit 1
  fi
else
  set +u
  eval "$(conda shell.bash hook)"
  set -u
fi

if [[ "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV}" ]]; then
  set +u
  conda activate "${CONDA_ENV}"
  set -u
fi

exec python scripts/collect_ur10_gamepad_v3.py --config "${CONFIG}" "$@"
