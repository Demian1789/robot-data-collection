from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np

try:
    from datetime import UTC
except ImportError:
    from datetime import timezone

    UTC = timezone.utc  # noqa: UP017 - Python 3.10 compatibility for xrsvc-build.
GRIPPER_KEY = "gripper.pos"
ACTION_GRIPPER_INDEX = 6
STATE_GRIPPER_INDEX = 6
OFFICIAL_GRIPPER_SEMANTICS = "0=open, 1=closed"
UR10_HARDWARE_GRIPPER_SEMANTICS = "0=closed, 1=open"
MARKER_FILENAME = "ur10_gripper_semantics.json"


def _clip01(value: Any) -> Any:
    return np.clip(value, 0.0, 1.0)


def legacy_signed_gripper_to_official(value: float) -> float:
    """Convert legacy teleop command -1=closed, +1=open to official 0=open, 1=closed."""
    return float(_clip01((1.0 - float(value)) / 2.0))


def hardware_width_gripper_to_official(value: float) -> float:
    """Convert UR10 follower normalized width 0=closed, 1=open to official 0=open, 1=closed."""
    return float(_clip01(1.0 - float(value)))


def official_gripper_to_ur10_hardware(value: float) -> float:
    """Convert official 0=open, 1=closed to UR10 follower normalized width 0=closed, 1=open."""
    return float(_clip01(1.0 - float(value)))


def teleop_action_to_official_dataset_action(action: Mapping[str, Any]) -> dict[str, Any]:
    converted = dict(action)
    if GRIPPER_KEY in converted:
        converted[GRIPPER_KEY] = legacy_signed_gripper_to_official(converted[GRIPPER_KEY])
    return converted


def hardware_observation_to_official_dataset_observation(observation: Mapping[str, Any]) -> dict[str, Any]:
    converted = dict(observation)
    if GRIPPER_KEY in converted:
        converted[GRIPPER_KEY] = hardware_width_gripper_to_official(converted[GRIPPER_KEY])
    return converted


def official_action_to_ur10_hardware_action(action: Mapping[str, Any]) -> dict[str, Any]:
    converted = dict(action)
    if GRIPPER_KEY in converted:
        converted[GRIPPER_KEY] = official_gripper_to_ur10_hardware(converted[GRIPPER_KEY])
    return converted


def legacy_signed_action_array_to_official(
    actions: np.ndarray, *, gripper_index: int = ACTION_GRIPPER_INDEX
) -> np.ndarray:
    converted = np.array(actions, copy=True)
    converted[..., gripper_index] = _clip01((1.0 - converted[..., gripper_index]) / 2.0)
    return converted


def hardware_state_array_to_official(states: np.ndarray, *, gripper_index: int = STATE_GRIPPER_INDEX) -> np.ndarray:
    converted = np.array(states, copy=True)
    converted[..., gripper_index] = _clip01(1.0 - converted[..., gripper_index])
    return converted


def official_action_array_to_ur10_hardware(
    actions: np.ndarray, *, gripper_index: int = ACTION_GRIPPER_INDEX
) -> np.ndarray:
    converted = np.array(actions, copy=True)
    converted[..., gripper_index] = _clip01(1.0 - converted[..., gripper_index])
    return converted


def marker_path(root: Path) -> Path:
    return root / "meta" / MARKER_FILENAME


def has_official_gripper_marker(root: Path) -> bool:
    path = marker_path(root)
    if not path.is_file():
        return False
    try:
        marker = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        marker.get(f"action.{GRIPPER_KEY}") == OFFICIAL_GRIPPER_SEMANTICS
        and marker.get(f"observation.state.{GRIPPER_KEY}") == OFFICIAL_GRIPPER_SEMANTICS
    )


def write_official_gripper_metadata(root: Path, *, source: str) -> Path:
    path = marker_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    marker = {
        "version": 1,
        f"action.{GRIPPER_KEY}": OFFICIAL_GRIPPER_SEMANTICS,
        f"observation.state.{GRIPPER_KEY}": OFFICIAL_GRIPPER_SEMANTICS,
        "ur10_hardware_command.gripper.pos": UR10_HARDWARE_GRIPPER_SEMANTICS,
        "source": source,
        "updated_at_utc": datetime.now(UTC).isoformat(),
    }
    path.write_text(json.dumps(marker, indent=2, sort_keys=True), encoding="utf-8")
    return path
