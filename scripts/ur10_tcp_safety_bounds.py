"""Validated TCP safety bounds loaded from LeRobot dataset statistics."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any

import numpy as np

TCP_POSITION_KEYS = ("tcp.x", "tcp.y", "tcp.z")


@dataclass(frozen=True)
class TCPSafetyBounds:
    source: str
    stat: str
    action_lower_xyz: tuple[float, float, float]
    action_upper_xyz: tuple[float, float, float]
    observation_lower_xyz: tuple[float, float, float]
    observation_upper_xyz: tuple[float, float, float]


def _stats_keys(stat: str) -> tuple[str, str]:
    if stat == "minmax":
        return "min", "max"
    if stat == "q01q99":
        return "q01", "q99"
    raise ValueError(f"unsupported safety stat: {stat}")


def _triple(values: Sequence[Any], indexes: Sequence[int]) -> tuple[float, float, float]:
    try:
        result = tuple(float(values[index]) for index in indexes)
    except (IndexError, OverflowError, TypeError, ValueError) as error:
        raise ValueError("TCP safety statistics must contain the required numeric entries") from error
    return result  # type: ignore[return-value]


def _validated_bounds_pair(
    lower: Sequence[Any],
    upper: Sequence[Any],
    *,
    label: str,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    try:
        lower_array = np.asarray(lower, dtype=np.float64)
        upper_array = np.asarray(upper, dtype=np.float64)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{label} safety bounds must be numeric triples") from error
    if lower_array.shape != (3,) or upper_array.shape != (3,):
        raise ValueError(
            f"{label} safety bounds must be numeric triples, got {lower_array.shape} and {upper_array.shape}"
        )
    if not np.all(np.isfinite(lower_array)) or not np.all(np.isfinite(upper_array)):
        raise ValueError(f"{label} safety bounds contain non-finite values")
    invalid_axes = np.flatnonzero(lower_array > upper_array)
    if len(invalid_axes):
        axis = int(invalid_axes[0])
        raise ValueError(
            f"{label} lower bound for {TCP_POSITION_KEYS[axis]} exceeds upper bound: "
            f"{lower_array[axis]:.6f} > {upper_array[axis]:.6f}"
        )
    return (
        tuple(float(value) for value in lower_array),
        tuple(float(value) for value in upper_array),
    )  # type: ignore[return-value]


def validate_tcp_safety_bounds(bounds: TCPSafetyBounds) -> TCPSafetyBounds:
    action_lower, action_upper = _validated_bounds_pair(
        bounds.action_lower_xyz,
        bounds.action_upper_xyz,
        label="action",
    )
    observation_lower, observation_upper = _validated_bounds_pair(
        bounds.observation_lower_xyz,
        bounds.observation_upper_xyz,
        label="observation",
    )
    return replace(
        bounds,
        action_lower_xyz=action_lower,
        action_upper_xyz=action_upper,
        observation_lower_xyz=observation_lower,
        observation_upper_xyz=observation_upper,
    )


def load_dataset_tcp_safety_bounds(stats_path: Path, *, stat: str = "minmax") -> TCPSafetyBounds:
    lower_key, upper_key = _stats_keys(stat)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    action_stats = stats["action"]
    observation_stats = stats["observation.state"]
    return validate_tcp_safety_bounds(
        TCPSafetyBounds(
            source=str(stats_path),
            stat=stat,
            action_lower_xyz=_triple(action_stats[lower_key], (0, 1, 2)),
            action_upper_xyz=_triple(action_stats[upper_key], (0, 1, 2)),
            observation_lower_xyz=_triple(observation_stats[lower_key], (7, 8, 9)),
            observation_upper_xyz=_triple(observation_stats[upper_key], (7, 8, 9)),
        )
    )
