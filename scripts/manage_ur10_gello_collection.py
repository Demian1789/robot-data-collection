#!/usr/bin/env python3
"""Manage one configured UR10 GELLO collection task without hiding execution permission in config."""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from openpi.shared.ml_config import ConfigError  # noqa: E402
from openpi.shared.ml_config import load_config  # noqa: E402

_PROFILE_NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_MANIFEST_NAME = re.compile(r"^[a-z0-9][a-z0-9_]*\.json$")
_PYTHON_NAME = re.compile(r"^python(?:3(?:\.\d+)?)?$")
_MANAGED_COLLECTOR_NAME = re.compile(r"^collect_ur10_gello(?:_[a-z0-9_]+)?\.py$")
_ALLOWED_INTERPRETER_FLAGS = frozenset({"-B", "-E", "-I", "-O", "-OO", "-s", "-S", "-u", "-v", "-x"})
_TOP_LEVEL_KEYS = frozenset({"schema_version", "kind", "manager", "collector"})
_MANAGER_KEYS = frozenset(
    {
        "python",
        "lerobot_root",
        "managed_dataset_root",
        "logs_dir",
        "alignment_script",
        "alignment_speed",
        "alignment_acceleration",
        "alignment_max_delta",
        "stop_timeout_s",
        "startup_timeout_s",
        "poll_interval_s",
        "ready_marker",
        "monitor_lan_url",
        "monitor_local_url",
    }
)
_COLLECTOR_KEYS = frozenset(
    {
        "profile",
        "task_prompts",
        "start_speech",
        "target_total_episodes",
        "dataset_root",
        "repo_id",
        "collector_script",
        "manifest_name",
        "fps",
        "control_hz",
        "episode_time_s",
        "controls",
        "joint_mapping_mode",
        "episode_gated_teleop",
        "capture_startup_pose_as_initial",
        "return_tcp_pose",
        "auto_reset_after_episode_end",
        "keypad_device",
        "binary_gripper",
        "gripper_command_mode",
        "master_camera",
        "follower_camera",
        "third_camera_serial",
        "wrist_camera_serial",
        "max_camera_lag_ms",
        "max_action_lag_ms",
        "camera_poll_interval_ms",
        "async_save_queue_size",
        "max_dropped_camera_lag",
        "max_dropped_camera_fraction",
        "max_dropped_action_lag",
        "max_dropped_action_fraction",
        "safety_stats_path",
        "safety_stat",
        "robot_host",
        "gripper_ip",
        "monitor_host",
        "monitor_port",
    }
)
_COLLECTOR_CONTRACTS = {
    "memory-color-button-s2-keypad": {
        "collector_script": "collect_ur10_gello_four_balls.py",
        "task_prompts": (
            "Place the colored block into the opaque box, then press the button with the same color as the block.",
        ),
        "start_speech": ("投入方块后按同色按钮任务录制开始",),
        "binary_gripper": True,
        "gripper_command_mode": "binary_gello_open_fraction",
        "joint_mapping_mode": "relative_startup_offset",
        "episode_gated_teleop": True,
        "capture_startup_pose_as_initial": False,
        "return_tcp_pose": (
            -0.10549222944716659,
            -0.8441038403223722,
            0.4428036080419342,
            -0.17834359813635614,
            3.0916529051101613,
            -0.34312966955496493,
        ),
        "auto_reset_after_episode_end": True,
        "manifest_name": "gello_memory_color_button_s2_manifest.json",
        "target_total_episodes": 100,
        "max_dropped_camera_lag": 2,
        "max_dropped_camera_fraction": 0.01,
        "max_dropped_action_lag": 2,
        "max_dropped_action_fraction": 0.01,
    },
    "sequential-placement-keypad": {
        "collector_script": "collect_ur10_gello_four_balls.py",
        "task_prompts": (
            "First place the apple in the basket, then place the banana on the plate.",
            "First place the banana on the plate, then place the apple in the basket.",
        ),
        "start_speech": ("苹果先录制开始", "香蕉先录制开始"),
        "binary_gripper": True,
        "gripper_command_mode": "binary_gello_open_fraction",
        "joint_mapping_mode": "relative_startup_offset",
        "episode_gated_teleop": True,
        "capture_startup_pose_as_initial": False,
        "return_tcp_pose": (
            -0.10549222944716659,
            -0.8441038403223722,
            0.4428036080419342,
            -0.17834359813635614,
            3.0916529051101613,
            -0.34312966955496493,
        ),
        "auto_reset_after_episode_end": True,
        "manifest_name": "gello_sequential_placement_manifest.json",
        "target_total_episodes": 200,
        "max_dropped_camera_lag": 2,
        "max_dropped_camera_fraction": 0.005,
        "max_dropped_action_lag": 2,
        "max_dropped_action_fraction": 0.005,
    },
    "yellow-cylinder-one-round-keypad": {
        "collector_script": "collect_ur10_gello_four_balls.py",
        "task_prompts": (
            "Move the yellow cylinder from the pink tray to the blue tray and back to the pink tray to complete one "
            "round, then press the button.",
        ),
        "start_speech": ("录制开始",),
        "binary_gripper": True,
        "gripper_command_mode": "binary_gello_open_fraction",
        "joint_mapping_mode": "relative_startup_offset",
        "episode_gated_teleop": True,
        "capture_startup_pose_as_initial": False,
        "return_tcp_pose": (
            -0.10549222944716659,
            -0.8441038403223722,
            0.4428036080419342,
            -0.17834359813635614,
            3.0916529051101613,
            -0.34312966955496493,
        ),
        "auto_reset_after_episode_end": True,
        "manifest_name": "gello_yellow_cylinder_one_round_manifest.json",
        "target_total_episodes": 50,
        "max_dropped_camera_lag": 2,
        "max_dropped_camera_fraction": 0.005,
        "max_dropped_action_lag": 2,
        "max_dropped_action_fraction": 0.005,
    },
    "balanced-keypad": {
        "collector_script": "collect_ur10_gello_balanced_keypad.py",
        "task_prompts": (
            "Pick up all objects on the table and place them into the basket.",
            "Pick up the apple and place it into the basket.",
            "Pick up the persimmon and place it into the basket.",
            "Pick up the banana and place it into the basket.",
            "Pick up the yellow cylinder and place it into the basket.",
            "Pick up the ball of yarn and place it into the basket.",
        ),
        "start_speech": (
            "全部物体录制开始",
            "苹果录制开始",
            "柿子录制开始",
            "香蕉录制开始",
            "黄色圆柱体录制开始",
            "毛线球录制开始",
        ),
        "binary_gripper": False,
        "gripper_command_mode": "continuous_gello_open_fraction",
        "joint_mapping_mode": "absolute_calibrated",
        "episode_gated_teleop": False,
        "capture_startup_pose_as_initial": False,
        "auto_reset_after_episode_end": False,
        "manifest_name": "gello_balanced_keypad_manifest.json",
        "target_total_episodes": 110,
        "max_dropped_camera_lag": 0,
        "max_dropped_camera_fraction": 0.0,
        "max_dropped_action_lag": 0,
        "max_dropped_action_fraction": 0.0,
    },
    "four-balls-keypad": {
        "collector_script": "collect_ur10_gello_four_balls.py",
        "task_prompts": ("Put any four balls from the table into the basket.",),
        "start_speech": ("四球任务录制开始",),
        "binary_gripper": True,
        "gripper_command_mode": "binary_gello_open_fraction",
        "joint_mapping_mode": "absolute_calibrated",
        "episode_gated_teleop": False,
        "capture_startup_pose_as_initial": False,
        "auto_reset_after_episode_end": False,
        "manifest_name": "gello_four_balls_manifest.json",
        "target_total_episodes": 30,
        "max_dropped_camera_lag": 0,
        "max_dropped_camera_fraction": 0.0,
        "max_dropped_action_lag": 0,
        "max_dropped_action_fraction": 0.0,
    },
    "four-balls-then-apple-keypad": {
        "collector_script": "collect_ur10_gello_four_balls.py",
        "task_prompts": ("Put any four balls from the table into the basket, then put the apple into the basket.",),
        "start_speech": ("四个球加苹果任务录制开始",),
        "binary_gripper": True,
        "gripper_command_mode": "binary_gello_open_fraction",
        "joint_mapping_mode": "absolute_calibrated",
        "episode_gated_teleop": False,
        "capture_startup_pose_as_initial": False,
        "auto_reset_after_episode_end": False,
        "manifest_name": "gello_four_balls_then_apple_keypad_manifest.json",
        "target_total_episodes": 30,
        "max_dropped_camera_lag": 2,
        "max_dropped_camera_fraction": 0.005,
        "max_dropped_action_lag": 2,
        "max_dropped_action_fraction": 0.005,
    },
    "all-objects-to-basket-keypad": {
        "collector_script": "collect_ur10_gello_four_balls.py",
        "task_prompts": ("Pick up all objects on the table and place them into the basket.",),
        "start_speech": ("全部桌面物品放回篮子任务录制开始",),
        "binary_gripper": True,
        "gripper_command_mode": "binary_gello_open_fraction",
        "joint_mapping_mode": "relative_startup_offset",
        "episode_gated_teleop": True,
        "capture_startup_pose_as_initial": False,
        "return_tcp_pose": (
            -0.10549222944716659,
            -0.8441038403223722,
            0.4428036080419342,
            -0.17834359813635614,
            3.0916529051101613,
            -0.34312966955496493,
        ),
        "auto_reset_after_episode_end": True,
        "manifest_name": "gello_all_objects_to_basket_manifest.json",
        "target_total_episodes": 100,
        "max_dropped_camera_lag": 2,
        "max_dropped_camera_fraction": 0.005,
        "max_dropped_action_lag": 2,
        "max_dropped_action_fraction": 0.005,
    },
}

_QUANTITY_PLACEMENT_CONTRACTS = {
    "quantity-placement-one-ball-keypad": (
        "Place one ball in the transparent box.",
        "一个球任务录制开始",
    ),
    "quantity-placement-two-balls-keypad": (
        "Place two balls in the transparent box.",
        "两个球任务录制开始",
    ),
    "quantity-placement-three-balls-keypad": (
        "Place three balls in the transparent box.",
        "三个球任务录制开始",
    ),
    "quantity-placement-four-balls-keypad": (
        "Place four balls in the transparent box.",
        "四个球任务录制开始",
    ),
    "quantity-placement-five-balls-keypad": (
        "Place five balls in the transparent box.",
        "五个球任务录制开始",
    ),
}

_COLOR_GRASP_CONTRACTS = {
    "color-grasp-blue-block-to-blue-plate-keypad": (
        "Place the blue block on the blue plate.",
        "蓝色方块放到蓝色盘子任务录制开始",
    ),
    "color-grasp-red-block-to-red-plate-keypad": (
        "Place the red block on the red plate.",
        "红色方块放到红色盘子任务录制开始",
    ),
    "color-grasp-blue-block-to-red-plate-keypad": (
        "Place the blue block on the red plate.",
        "蓝色方块放到红色盘子任务录制开始",
    ),
    "color-grasp-red-block-to-blue-plate-keypad": (
        "Place the red block on the blue plate.",
        "红色方块放到蓝色盘子任务录制开始",
    ),
}

_WET_DRY_SPONGE_TWO_PLATES_PROFILE = "wet-dry-sponge-two-plates-keypad"

for _profile_name, (_task_prompt, _start_speech) in _QUANTITY_PLACEMENT_CONTRACTS.items():
    _COLLECTOR_CONTRACTS[_profile_name] = {
        "collector_script": "collect_ur10_gello_four_balls.py",
        "task_prompts": (_task_prompt,),
        "start_speech": (_start_speech,),
        "binary_gripper": True,
        "gripper_command_mode": "binary_gello_open_fraction",
        "joint_mapping_mode": "relative_startup_offset",
        "episode_gated_teleop": True,
        "capture_startup_pose_as_initial": False,
        "return_tcp_pose": (
            -0.10549222944716659,
            -0.8441038403223722,
            0.4428036080419342,
            -0.17834359813635614,
            3.0916529051101613,
            -0.34312966955496493,
        ),
        "auto_reset_after_episode_end": True,
        "manifest_name": f"gello_{_profile_name.removesuffix('-keypad').replace('-', '_')}_manifest.json",
        "target_total_episodes": 50,
        "max_dropped_camera_lag": 2,
        "max_dropped_camera_fraction": 0.01,
        "max_dropped_action_lag": 2,
        "max_dropped_action_fraction": 0.01,
    }

for _profile_name, (_task_prompt, _start_speech) in _COLOR_GRASP_CONTRACTS.items():
    _COLLECTOR_CONTRACTS[_profile_name] = {
        "collector_script": "collect_ur10_gello_four_balls.py",
        "task_prompts": (_task_prompt,),
        "start_speech": (_start_speech,),
        "binary_gripper": True,
        "gripper_command_mode": "binary_gello_open_fraction",
        "joint_mapping_mode": "relative_startup_offset",
        "episode_gated_teleop": True,
        "capture_startup_pose_as_initial": False,
        "return_tcp_pose": (
            -0.10549222944716659,
            -0.8441038403223722,
            0.4428036080419342,
            -0.17834359813635614,
            3.0916529051101613,
            -0.34312966955496493,
        ),
        "auto_reset_after_episode_end": True,
        "manifest_name": f"gello_{_profile_name.removesuffix('-keypad').replace('-', '_')}_manifest.json",
        "target_total_episodes": 50,
        "max_dropped_camera_lag": 2,
        "max_dropped_camera_fraction": 0.01,
        "max_dropped_action_lag": 2,
        "max_dropped_action_fraction": 0.01,
    }

_COLLECTOR_CONTRACTS[_WET_DRY_SPONGE_TWO_PLATES_PROFILE] = {
    "collector_script": "collect_ur10_gello_four_balls.py",
    "task_prompts": ("Wipe both plates first with the wet sponge, then with the dry sponge.",),
    "start_speech": ("先用湿海绵依次擦两个盘子，再用干海绵依次擦两个盘子，任务录制开始",),  # noqa: RUF001
    "binary_gripper": True,
    "gripper_command_mode": "binary_gello_open_fraction",
    "joint_mapping_mode": "relative_startup_offset",
    "episode_gated_teleop": True,
    "capture_startup_pose_as_initial": False,
    "return_tcp_pose": (
        -0.10549222944716659,
        -0.8441038403223722,
        0.4428036080419342,
        -0.17834359813635614,
        3.0916529051101613,
        -0.34312966955496493,
    ),
    "auto_reset_after_episode_end": True,
    "manifest_name": "gello_wet_dry_sponge_two_plates_manifest.json",
    "target_total_episodes": 100,
    "max_dropped_camera_lag": 2,
    "max_dropped_camera_fraction": 0.01,
    "max_dropped_action_lag": 2,
    "max_dropped_action_fraction": 0.01,
}


class CollectionManagerError(RuntimeError):
    """Raised when a collection-management safety invariant fails."""


@dataclass(frozen=True)
class ManagerSettings:
    repo_root: Path
    python: Path
    lerobot_root: Path
    managed_dataset_root: Path
    logs_dir: Path
    alignment_script: Path
    alignment_speed: float
    alignment_acceleration: float
    alignment_max_delta: float
    stop_timeout_s: float
    startup_timeout_s: float
    poll_interval_s: float
    ready_marker: str
    monitor_lan_url: str
    monitor_local_url: str


@dataclass(frozen=True)
class CollectorSettings:
    profile: str
    task_prompts: tuple[str, ...]
    start_speech: tuple[str, ...]
    target_total_episodes: int
    dataset_root: Path
    repo_id: str
    collector_script: Path
    manifest_name: str
    fps: int
    control_hz: float
    episode_time_s: float
    controls: str
    joint_mapping_mode: str
    episode_gated_teleop: bool
    capture_startup_pose_as_initial: bool
    return_tcp_pose: tuple[float, ...]
    auto_reset_after_episode_end: bool
    keypad_device: Path
    binary_gripper: bool
    gripper_command_mode: str
    master_camera: str
    follower_camera: str
    third_camera_serial: str
    wrist_camera_serial: str
    max_camera_lag_ms: float
    max_action_lag_ms: float
    camera_poll_interval_ms: float
    async_save_queue_size: int
    max_dropped_camera_lag: int
    max_dropped_camera_fraction: float
    max_dropped_action_lag: int
    max_dropped_action_fraction: float
    safety_stats_path: Path
    safety_stat: str
    robot_host: str
    gripper_ip: str
    monitor_host: str
    monitor_port: int


@dataclass(frozen=True)
class CollectionProfile:
    config_path: Path
    manager: ManagerSettings
    collector: CollectorSettings


@dataclass(frozen=True)
class DatasetState:
    exists: bool
    episodes: int
    frames: int
    tasks: int
    parquet_present: bool

    def is_complete(self, target_total_episodes: int) -> bool:
        return self.episodes >= target_total_episodes


@dataclass(frozen=True)
class ProcessRecord:
    pid: int
    start_time_ticks: int
    collector_script: Path
    config_path: Path | None


def _require_exact_keys(values: Mapping[str, Any], expected: frozenset[str], label: str) -> None:
    unknown = sorted(set(values) - expected)
    missing = sorted(expected - set(values))
    if unknown:
        raise ConfigError(f"{label} contains unsupported keys: {unknown}")
    if missing:
        raise ConfigError(f"{label} is missing required keys: {missing}")


def _mapping(values: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = values.get(key)
    if not isinstance(value, Mapping):
        raise ConfigError(f"config section {key!r} must be a table")
    return value


def _string(values: Mapping[str, Any], key: str) -> str:
    value = values.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"config key {key!r} must be a non-empty string")
    return value


def _string_tuple(values: Mapping[str, Any], key: str) -> tuple[str, ...]:
    value = values.get(key)
    if not isinstance(value, list) or not value or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ConfigError(f"config key {key!r} must be a non-empty list of non-empty strings")
    return tuple(value)


def _number_tuple(values: Mapping[str, Any], key: str) -> tuple[float, ...]:
    value = values.get(key)
    if not isinstance(value, list) or any(type(item) not in {int, float} for item in value):
        raise ConfigError(f"config key {key!r} must be an array of numbers, got {value!r}")
    result = tuple(float(item) for item in value)
    if any(not math.isfinite(item) for item in result):
        raise ConfigError(f"config key {key!r} must contain only finite numbers")
    return result


def _integer(values: Mapping[str, Any], key: str) -> int:
    value = values.get(key)
    if type(value) is not int:
        raise ConfigError(f"config key {key!r} must be an integer")
    return value


def _number(values: Mapping[str, Any], key: str) -> float:
    value = values.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"config key {key!r} must be numeric")
    return float(value)


def _boolean(values: Mapping[str, Any], key: str) -> bool:
    value = values.get(key)
    if type(value) is not bool:
        raise ConfigError(f"config key {key!r} must be a boolean")
    return value


def _path(values: Mapping[str, Any], key: str) -> Path:
    value = Path(_string(values, key))
    if not value.is_absolute() or ".." in value.parts:
        raise ConfigError(f"config key {key!r} must be a normalized absolute path: {value}")
    return value


def _validate_url(value: str, key: str) -> str:
    parsed = urllib.parse.urlparse(value)
    if (
        parsed.scheme != "http"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ConfigError(f"config key {key!r} must be a plain HTTP base URL without credentials or query: {value}")
    return value.rstrip("/")


def _validate_dataset_location(dataset_root: Path, managed_root: Path) -> None:
    managed_resolved = managed_root.resolve()
    if dataset_root == managed_root:
        raise ConfigError(
            "dataset_root must be below managed_dataset_root; "
            f"got dataset_root={dataset_root}, managed_dataset_root={managed_root}"
        )
    try:
        dataset_root.relative_to(managed_root)
        dataset_root.parent.resolve().relative_to(managed_resolved)
    except ValueError as error:
        raise ConfigError(
            "dataset_root must stay below managed_dataset_root; "
            f"got dataset_root={dataset_root}, managed_dataset_root={managed_root}"
        ) from error
    if not dataset_root.name or dataset_root.name in {".", ".."}:
        raise ConfigError(f"invalid managed dataset basename: {dataset_root.name!r}")


def _validate_repo_script(path: Path, repo_root: Path, *, alignment: bool = False) -> None:
    expected_parent = (repo_root / "scripts").resolve()
    if path.parent.resolve() != expected_parent:
        raise ConfigError(f"managed script must be a direct child of {expected_parent}: {path}")
    if alignment:
        if path.name != "align_ur10_to_gello.py":
            raise ConfigError(f"unexpected UR10 alignment script: {path}")
    elif path.name not in {str(contract["collector_script"]) for contract in _COLLECTOR_CONTRACTS.values()}:
        raise ConfigError(f"collector_script is not an approved configured GELLO collector: {path}")


def _validate_profile(profile: CollectionProfile) -> None:
    manager = profile.manager
    collector = profile.collector
    expected_config_parent = (manager.repo_root / "config" / "data_collection").resolve()
    if profile.config_path.parent != expected_config_parent or profile.config_path.suffix != ".toml":
        raise ConfigError(f"collection config must be a TOML file directly below {expected_config_parent}")
    if manager.managed_dataset_root.exists() and (
        manager.managed_dataset_root.is_symlink()
        or not manager.managed_dataset_root.is_dir()
        or manager.managed_dataset_root.resolve() != manager.managed_dataset_root
    ):
        raise ConfigError(f"managed_dataset_root must be a real, normalized directory: {manager.managed_dataset_root}")
    if manager.logs_dir.resolve() != (manager.repo_root / "logs").resolve():
        raise ConfigError(f"logs_dir must be the repository logs directory: {manager.logs_dir}")
    _validate_repo_script(manager.alignment_script, manager.repo_root, alignment=True)
    _validate_repo_script(collector.collector_script, manager.repo_root)
    _validate_dataset_location(collector.dataset_root, manager.managed_dataset_root)
    try:
        collector.safety_stats_path.resolve().relative_to(manager.managed_dataset_root.resolve())
    except ValueError as error:
        raise ConfigError(
            f"safety_stats_path must stay below managed_dataset_root: {collector.safety_stats_path}"
        ) from error
    try:
        collector.keypad_device.relative_to("/dev/input")
    except ValueError as error:
        raise ConfigError(f"keypad_device must stay below /dev/input: {collector.keypad_device}") from error
    if not _PROFILE_NAME.fullmatch(collector.profile):
        raise ConfigError(f"invalid collection profile name: {collector.profile!r}")
    if not _MANIFEST_NAME.fullmatch(collector.manifest_name):
        raise ConfigError(f"manifest_name must be a safe JSON basename: {collector.manifest_name!r}")
    if collector.fps != 15:
        raise ConfigError("UR10 GELLO collection fps must remain 15 to match the training schema")
    if collector.control_hz < collector.fps:
        raise ConfigError("control_hz must be at least fps")
    if collector.target_total_episodes <= 0 or collector.async_save_queue_size <= 0:
        raise ConfigError("target_total_episodes and async_save_queue_size must be positive")
    if collector.controls != "keypad":
        raise ConfigError("these managed collection profiles require keypad controls")
    if collector.return_tcp_pose and len(collector.return_tcp_pose) != 6:
        raise ConfigError("return_tcp_pose must be empty or contain exactly 6 TCP values [x,y,z,rx,ry,rz]")
    if collector.capture_startup_pose_as_initial and collector.return_tcp_pose:
        raise ConfigError("capture_startup_pose_as_initial and return_tcp_pose are mutually exclusive")
    if collector.auto_reset_after_episode_end and not (
        collector.capture_startup_pose_as_initial or collector.return_tcp_pose
    ):
        raise ConfigError("automatic return requires capture_startup_pose_as_initial or a fixed return_tcp_pose")
    if collector.master_camera == collector.follower_camera:
        raise ConfigError("master_camera and follower_camera must be different")
    if collector.safety_stat not in {"minmax", "q01q99"}:
        raise ConfigError(f"unsupported safety_stat: {collector.safety_stat!r}")
    if not 1 <= collector.monitor_port <= 65535:
        raise ConfigError("monitor_port must be between 1 and 65535")
    positive_values = {
        "alignment_speed": manager.alignment_speed,
        "alignment_acceleration": manager.alignment_acceleration,
        "alignment_max_delta": manager.alignment_max_delta,
        "stop_timeout_s": manager.stop_timeout_s,
        "startup_timeout_s": manager.startup_timeout_s,
        "poll_interval_s": manager.poll_interval_s,
        "max_camera_lag_ms": collector.max_camera_lag_ms,
        "max_action_lag_ms": collector.max_action_lag_ms,
        "camera_poll_interval_ms": collector.camera_poll_interval_ms,
    }
    invalid_positive = sorted(name for name, value in positive_values.items() if value <= 0)
    if invalid_positive:
        raise ConfigError(f"these config values must be positive: {invalid_positive}")
    for key, value in {
        "max_dropped_camera_fraction": collector.max_dropped_camera_fraction,
        "max_dropped_action_fraction": collector.max_dropped_action_fraction,
    }.items():
        if not 0.0 <= value <= 1.0:
            raise ConfigError(f"{key} must be between 0 and 1")
    if collector.max_dropped_camera_lag < 0 or collector.max_dropped_action_lag < 0:
        raise ConfigError("dropped-lag event tolerances must be non-negative")
    contract = _COLLECTOR_CONTRACTS.get(collector.profile)
    if contract is None:
        raise ConfigError(f"unsupported collection profile: {collector.profile!r}")
    for key, expected in contract.items():
        actual = collector.collector_script.name if key == "collector_script" else getattr(collector, key)
        if actual != expected:
            raise ConfigError(
                f"profile value {key}={actual!r} does not match {collector.profile} contract {expected!r}"
            )
    if len(collector.task_prompts) != len(collector.start_speech):
        raise ConfigError("task_prompts and start_speech must contain the same number of entries")


def load_collection_profile(
    path: str | Path,
    *,
    repo_root: str | Path = PROJECT_ROOT,
) -> CollectionProfile:
    """Load and strictly validate one canonical data-collection profile."""
    root = Path(repo_root).resolve()
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = root / config_path
    config_path = config_path.resolve()
    payload = load_config(path, expected_kind="data_collection", repo_root=root)
    _require_exact_keys(payload, _TOP_LEVEL_KEYS, "data_collection config")
    manager_values = _mapping(payload, "manager")
    collector_values = _mapping(payload, "collector")
    _require_exact_keys(manager_values, _MANAGER_KEYS, "manager section")
    _require_exact_keys(collector_values, _COLLECTOR_KEYS, "collector section")

    manager = ManagerSettings(
        repo_root=root,
        python=_path(manager_values, "python"),
        lerobot_root=_path(manager_values, "lerobot_root"),
        managed_dataset_root=_path(manager_values, "managed_dataset_root"),
        logs_dir=_path(manager_values, "logs_dir"),
        alignment_script=_path(manager_values, "alignment_script"),
        alignment_speed=_number(manager_values, "alignment_speed"),
        alignment_acceleration=_number(manager_values, "alignment_acceleration"),
        alignment_max_delta=_number(manager_values, "alignment_max_delta"),
        stop_timeout_s=_number(manager_values, "stop_timeout_s"),
        startup_timeout_s=_number(manager_values, "startup_timeout_s"),
        poll_interval_s=_number(manager_values, "poll_interval_s"),
        ready_marker=_string(manager_values, "ready_marker"),
        monitor_lan_url=_validate_url(_string(manager_values, "monitor_lan_url"), "monitor_lan_url"),
        monitor_local_url=_validate_url(_string(manager_values, "monitor_local_url"), "monitor_local_url"),
    )
    collector = CollectorSettings(
        profile=_string(collector_values, "profile"),
        task_prompts=_string_tuple(collector_values, "task_prompts"),
        start_speech=_string_tuple(collector_values, "start_speech"),
        target_total_episodes=_integer(collector_values, "target_total_episodes"),
        dataset_root=_path(collector_values, "dataset_root"),
        repo_id=_string(collector_values, "repo_id"),
        collector_script=_path(collector_values, "collector_script"),
        manifest_name=_string(collector_values, "manifest_name"),
        fps=_integer(collector_values, "fps"),
        control_hz=_number(collector_values, "control_hz"),
        episode_time_s=_number(collector_values, "episode_time_s"),
        controls=_string(collector_values, "controls"),
        joint_mapping_mode=_string(collector_values, "joint_mapping_mode"),
        episode_gated_teleop=_boolean(collector_values, "episode_gated_teleop"),
        capture_startup_pose_as_initial=_boolean(collector_values, "capture_startup_pose_as_initial"),
        return_tcp_pose=_number_tuple(collector_values, "return_tcp_pose"),
        auto_reset_after_episode_end=_boolean(collector_values, "auto_reset_after_episode_end"),
        keypad_device=_path(collector_values, "keypad_device"),
        binary_gripper=_boolean(collector_values, "binary_gripper"),
        gripper_command_mode=_string(collector_values, "gripper_command_mode"),
        master_camera=_string(collector_values, "master_camera"),
        follower_camera=_string(collector_values, "follower_camera"),
        third_camera_serial=_string(collector_values, "third_camera_serial"),
        wrist_camera_serial=_string(collector_values, "wrist_camera_serial"),
        max_camera_lag_ms=_number(collector_values, "max_camera_lag_ms"),
        max_action_lag_ms=_number(collector_values, "max_action_lag_ms"),
        camera_poll_interval_ms=_number(collector_values, "camera_poll_interval_ms"),
        async_save_queue_size=_integer(collector_values, "async_save_queue_size"),
        max_dropped_camera_lag=_integer(collector_values, "max_dropped_camera_lag"),
        max_dropped_camera_fraction=_number(collector_values, "max_dropped_camera_fraction"),
        max_dropped_action_lag=_integer(collector_values, "max_dropped_action_lag"),
        max_dropped_action_fraction=_number(collector_values, "max_dropped_action_fraction"),
        safety_stats_path=_path(collector_values, "safety_stats_path"),
        safety_stat=_string(collector_values, "safety_stat"),
        robot_host=_string(collector_values, "robot_host"),
        gripper_ip=_string(collector_values, "gripper_ip"),
        monitor_host=_string(collector_values, "monitor_host"),
        monitor_port=_integer(collector_values, "monitor_port"),
    )
    profile = CollectionProfile(config_path=config_path, manager=manager, collector=collector)
    _validate_profile(profile)
    return profile


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CollectionManagerError(f"cannot read valid {label} JSON at {path}: {error}") from error
    if not isinstance(value, dict):
        raise CollectionManagerError(f"{label} must contain a JSON object: {path}")
    return value


def _json_int(values: Mapping[str, Any], key: str, label: str, *, default: int | None = None) -> int:
    value = values.get(key, default)
    if type(value) is not int:
        raise CollectionManagerError(f"{label} field {key!r} must be an integer, got {value!r}")
    return value


def _validate_manifest(profile: CollectionProfile, manifest: Mapping[str, Any], path: Path) -> None:
    collector = profile.collector
    manifest_fps = manifest.get("fps")
    if type(manifest_fps) is not int or manifest_fps != collector.fps:
        raise CollectionManagerError(f"manifest fps mismatch in {path}: {manifest_fps!r} != {collector.fps}")
    target = manifest.get("total_episodes", manifest.get("target_total_episodes"))
    if type(target) is not int or target != collector.target_total_episodes:
        raise CollectionManagerError(
            f"manifest episode target mismatch in {path}: {target!r} != {collector.target_total_episodes}"
        )
    binary = manifest.get("binary_gripper")
    if type(binary) is not bool or binary is not collector.binary_gripper:
        raise CollectionManagerError(
            f"manifest binary_gripper mismatch in {path}: {binary!r} != {collector.binary_gripper!r}"
        )
    task = manifest.get("task")
    if collector.profile == "sequential-placement-keypad":
        if task != collector.task_prompts[0] or manifest.get("tasks") != list(collector.task_prompts):
            raise CollectionManagerError(f"manifest tasks do not match configured task prompts in {path}")
    elif task is not None and (len(collector.task_prompts) != 1 or task != collector.task_prompts[0]):
        raise CollectionManagerError(f"manifest task does not match configured task prompt in {path}")
    safety_path = manifest.get("safety_stats_path")
    if isinstance(safety_path, str) and Path(safety_path).resolve() != collector.safety_stats_path.resolve():
        raise CollectionManagerError(f"manifest safety_stats_path does not match the configured path in {path}")


def inspect_dataset(profile: CollectionProfile) -> DatasetState:
    """Inspect metadata without changing the managed dataset."""
    collector = profile.collector
    root = collector.dataset_root
    _validate_dataset_location(root, profile.manager.managed_dataset_root)
    if not root.exists():
        return DatasetState(exists=False, episodes=0, frames=0, tasks=0, parquet_present=False)
    if root.is_symlink() or not root.is_dir() or root.resolve() != root:
        raise CollectionManagerError(f"managed dataset root must be a real, normalized directory: {root}")
    data_dir = root / "data"
    parquet_present = data_dir.is_dir() and next(data_dir.rglob("*.parquet"), None) is not None
    info_path = root / "meta" / "info.json"
    manifest_path = root / "meta" / collector.manifest_name
    if not info_path.is_file():
        if parquet_present:
            raise CollectionManagerError(f"dataset has parquet data but no metadata; refusing cleanup: {root}")
        if manifest_path.is_file():
            _validate_manifest(profile, _read_json_object(manifest_path, "manifest"), manifest_path)
        return DatasetState(exists=True, episodes=0, frames=0, tasks=0, parquet_present=False)

    info = _read_json_object(info_path, "dataset info")
    episodes = _json_int(info, "total_episodes", "dataset info")
    frames = _json_int(info, "total_frames", "dataset info", default=0)
    tasks = _json_int(info, "total_tasks", "dataset info", default=0)
    fps = _json_int(info, "fps", "dataset info")
    if min(episodes, frames, tasks) < 0:
        raise CollectionManagerError(f"dataset counts must be non-negative: {info_path}")
    if fps != collector.fps:
        raise CollectionManagerError(f"dataset fps mismatch: {fps} != {collector.fps}")
    if episodes > collector.target_total_episodes:
        raise CollectionManagerError(
            f"dataset has {episodes} episodes, above configured target {collector.target_total_episodes}"
        )
    if episodes == 0 and parquet_present:
        raise CollectionManagerError(f"zero episodes are reported but parquet data exists; refusing cleanup: {root}")
    if episodes > 0 and not manifest_path.is_file():
        raise CollectionManagerError(f"non-empty dataset is missing its configured manifest: {manifest_path}")
    if manifest_path.is_file():
        _validate_manifest(profile, _read_json_object(manifest_path, "manifest"), manifest_path)
    return DatasetState(
        exists=True,
        episodes=episodes,
        frames=frames,
        tasks=tasks,
        parquet_present=parquet_present,
    )


def _require_runtime_paths(profile: CollectionProfile, *, require_keypad: bool) -> None:
    manager = profile.manager
    collector = profile.collector
    required = {
        "collection config": profile.config_path,
        "Python": manager.python,
        "LeRobot package": manager.lerobot_root / "src" / "lerobot",
        "collector": collector.collector_script,
        "alignment script": manager.alignment_script,
        "safety stats": collector.safety_stats_path,
        "managed dataset root": manager.managed_dataset_root,
    }
    if require_keypad:
        required["USB keypad"] = collector.keypad_device
    missing = [f"{label}: {path}" for label, path in required.items() if not path.exists()]
    if missing:
        raise CollectionManagerError("missing required collection paths:\n  " + "\n  ".join(missing))
    if not manager.python.is_file() or not os.access(manager.python, os.X_OK):
        raise CollectionManagerError(f"configured Python is not executable: {manager.python}")
    if not collector.collector_script.is_file() or collector.collector_script.is_symlink():
        raise CollectionManagerError(f"collector must be a regular repository script: {collector.collector_script}")
    if not manager.alignment_script.is_file() or manager.alignment_script.is_symlink():
        raise CollectionManagerError(
            f"alignment script must be a regular repository script: {manager.alignment_script}"
        )


def _python_environment(profile: CollectionProfile) -> dict[str, str]:
    env = dict(os.environ)
    prefixes = [
        str(profile.manager.repo_root),
        str(profile.manager.repo_root / "src"),
        str(profile.manager.repo_root / "packages" / "openpi-client" / "src"),
        str(profile.manager.lerobot_root / "src"),
    ]
    if current := env.get("PYTHONPATH"):
        prefixes.append(current)
    env["PYTHONPATH"] = os.pathsep.join(prefixes)
    env["PYTHONUNBUFFERED"] = "1"
    # Hugging Face Datasets caches local parquet inputs by fingerprint. After an
    # episode is deleted and collection resumes, a stale cache can omit newly
    # appended episodes and make LeRobot incorrectly attempt a Hub download for
    # a local-only repo_id. Give every managed subprocess a fresh local cache so
    # the on-disk LeRobot dataset remains the source of truth.
    cache_nonce = f"{os.getpid()}-{time.time_ns()}"
    env["HF_DATASETS_CACHE"] = str(
        Path("/tmp")
        / f"openpi-hf-datasets-cache-uid-{os.getuid()}"
        / profile.collector.profile
        / cache_nonce
    )
    env["HF_HUB_OFFLINE"] = "1"
    return env


def build_collector_command(
    profile: CollectionProfile,
    *,
    resume: bool,
    execute: bool,
) -> list[str]:
    """Build an argv; only the caller's explicit execute flag can add ``--execute``."""
    manager = profile.manager
    collector = profile.collector
    command = [
        str(manager.python),
        "-u",
        str(collector.collector_script),
        "--config",
        str(profile.config_path),
    ]
    if resume:
        command.append("--resume")
    if execute:
        command.append("--execute")
    return command


def build_alignment_command(profile: CollectionProfile, *, execute: bool) -> list[str]:
    manager = profile.manager
    collector = profile.collector
    command = [
        str(manager.python),
        "-u",
        str(manager.alignment_script),
        "--robot-host",
        collector.robot_host,
        "--speed",
        str(manager.alignment_speed),
        "--acceleration",
        str(manager.alignment_acceleration),
        "--max-delta",
        str(manager.alignment_max_delta),
        "--safety-stats-path",
        str(collector.safety_stats_path),
        "--safety-stat",
        collector.safety_stat,
        "--joint-mapping-mode",
        collector.joint_mapping_mode,
        "--collection-profile",
        collector.profile,
    ]
    if execute:
        command.append("--execute")
    return command


def _next_task(profile: CollectionProfile, state: DatasetState) -> str:
    collector = profile.collector
    if state.is_complete(collector.target_total_episodes):
        return "complete"
    if len(collector.task_prompts) == 1:
        return collector.task_prompts[0]
    if collector.profile == "sequential-placement-keypad":
        return collector.task_prompts[0 if state.episodes < 100 else 1]
    manifest_path = collector.dataset_root / "meta" / collector.manifest_name
    if not manifest_path.is_file():
        return collector.task_prompts[0]
    manifest = _read_json_object(manifest_path, "manifest")
    all_objects_episodes = manifest.get("all_objects_episodes")
    order = manifest.get("individual_recording_order")
    if (
        type(all_objects_episodes) is not int
        or not isinstance(order, list)
        or len(order) != len(collector.task_prompts) - 1
    ):
        return collector.task_prompts[0]
    if state.episodes < all_objects_episodes:
        return collector.task_prompts[0]
    task_index = (state.episodes - all_objects_episodes) % len(order)
    return collector.task_prompts[task_index + 1]


def _print_dataset_summary(profile: CollectionProfile, state: DatasetState | None = None) -> None:
    collector = profile.collector
    state = inspect_dataset(profile) if state is None else state
    print(f"profile={collector.profile}")
    print(f"dataset={collector.dataset_root}")
    print(f"episodes={state.episodes}/{collector.target_total_episodes}")
    print(f"frames={state.frames}")
    print(f"tasks={state.tasks}")
    print(f"fps={collector.fps}")
    print(f"next_episode={state.episodes if not state.is_complete(collector.target_total_episodes) else 'complete'}")
    print(f"next_task={_next_task(profile, state)}")
    print(f"binary_gripper={str(collector.binary_gripper).lower()}")
    print(f"gripper_command_mode={collector.gripper_command_mode}")
    print(f"joint_mapping_mode={collector.joint_mapping_mode}")


def preflight(profile: CollectionProfile) -> None:
    _require_runtime_paths(profile, require_keypad=True)
    state = inspect_dataset(profile)
    _print_dataset_summary(profile, state)
    command = build_collector_command(profile, resume=state.exists, execute=False)
    if "--execute" in command:
        raise AssertionError("read-only preflight constructed an executing collector command")
    subprocess.run(
        command,
        check=True,
        cwd=profile.manager.repo_root,
        env=_python_environment(profile),
    )
    print("Collector read-only preflight passed; no hardware motion was requested.")


def _script_arg_from_python_command(argv: Sequence[str]) -> str | None:
    if not argv or not _PYTHON_NAME.fullmatch(Path(argv[0]).name):
        return None
    for argument in argv[1:]:
        if argument in _ALLOWED_INTERPRETER_FLAGS:
            continue
        if argument.startswith("-"):
            return None
        return argument
    return None


def match_managed_collector(
    argv: Sequence[str],
    *,
    cwd: Path,
    repo_root: Path,
) -> Path | None:
    """Return the exact managed collector script represented by a process argv."""
    script_arg = _script_arg_from_python_command(argv)
    if script_arg is None:
        return None
    script = Path(script_arg)
    if not script.is_absolute():
        script = cwd / script
    script = script.resolve()
    scripts_root = (repo_root / "scripts").resolve()
    if script.parent != scripts_root or not _MANAGED_COLLECTOR_NAME.fullmatch(script.name):
        return None
    return script


def match_collection_config(
    argv: Sequence[str],
    *,
    cwd: Path,
    repo_root: Path,
) -> Path | None:
    """Return a canonical data-collection config explicitly named in process argv."""
    value = None
    for index, argument in enumerate(argv):
        if argument == "--config" and index + 1 < len(argv):
            value = argv[index + 1]
            break
        if argument.startswith("--config="):
            value = argument.removeprefix("--config=")
            break
    if value is None:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = cwd / path
    path = path.resolve()
    if path.parent != (repo_root / "config" / "data_collection").resolve() or path.suffix != ".toml":
        return None
    return path


def _process_start_time(pid: int) -> int:
    text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    remainder = text[text.rfind(")") + 2 :].split()
    return int(remainder[19])


def _read_process_record(pid: int, repo_root: Path) -> ProcessRecord | None:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        argv = tuple(part.decode(errors="surrogateescape") for part in raw.split(b"\0") if part)
        cwd = Path(os.readlink(f"/proc/{pid}/cwd"))
        collector = match_managed_collector(argv, cwd=cwd, repo_root=repo_root)
        if collector is None:
            return None
        config_path = match_collection_config(argv, cwd=cwd, repo_root=repo_root)
        return ProcessRecord(
            pid=pid,
            start_time_ticks=_process_start_time(pid),
            collector_script=collector,
            config_path=config_path,
        )
    except (FileNotFoundError, PermissionError, ProcessLookupError, ValueError):
        return None


def discover_managed_collectors(repo_root: Path) -> tuple[ProcessRecord, ...]:
    records = []
    for proc_path in Path("/proc").iterdir():
        if not proc_path.name.isdigit() or int(proc_path.name) == os.getpid():
            continue
        if record := _read_process_record(int(proc_path.name), repo_root):
            records.append(record)
    return tuple(sorted(records, key=lambda record: record.pid))


def _same_process(record: ProcessRecord, repo_root: Path) -> bool:
    current = _read_process_record(record.pid, repo_root)
    return current == record


def _process_matches_profile(record: ProcessRecord, profile: CollectionProfile) -> bool:
    if record.collector_script != profile.collector.collector_script.resolve():
        return False
    if profile.collector.collector_script.name == "collect_ur10_gello_four_balls.py":
        return record.config_path == profile.config_path
    return record.config_path is None


def stop_managed_collectors(profile: CollectionProfile) -> None:
    """SIGINT only strictly identified repository GELLO collector processes."""
    repo_root = profile.manager.repo_root
    records = discover_managed_collectors(repo_root)
    if not records:
        print("Managed GELLO collectors are already stopped.")
        return
    for record in records:
        if not _same_process(record, repo_root):
            raise CollectionManagerError(f"collector PID changed before SIGINT; refusing signal: {record.pid}")
    print("Sending SIGINT to managed GELLO collector PID(s): " + " ".join(str(record.pid) for record in records))
    for record in records:
        os.kill(record.pid, signal.SIGINT)
    deadline = time.monotonic() + profile.manager.stop_timeout_s
    while time.monotonic() < deadline:
        remaining = [record for record in records if _same_process(record, repo_root)]
        if not remaining:
            print("Managed collectors stopped; completed data was given time to flush.")
            return
        time.sleep(profile.manager.poll_interval_s)
    remaining_pids = [record.pid for record in records if _same_process(record, repo_root)]
    raise CollectionManagerError(
        f"collectors did not stop within {profile.manager.stop_timeout_s:.1f}s; "
        f"no stronger signal was sent: {remaining_pids}"
    )


def _require_execute(command: str, *, execute: bool) -> None:
    if not execute:
        raise CollectionManagerError(
            f"{command} changes live robot/collection state; rerun the explicit {command} command with --execute"
        )


def prepare_dataset_for_restart(profile: CollectionProfile, *, execute: bool) -> bool:
    """Return whether to resume, deleting only a verified zero-episode residue when authorized."""
    _require_execute("restart", execute=execute)
    state = inspect_dataset(profile)
    collector = profile.collector
    if state.is_complete(collector.target_total_episodes):
        raise CollectionManagerError(
            f"dataset is already complete ({state.episodes}/{collector.target_total_episodes}); refusing robot motion"
        )
    if state.episodes > 0:
        print(f"Preserving {state.episodes} complete episode(s); collection will resume.")
        return True
    if not state.exists:
        return False
    root = collector.dataset_root
    _validate_dataset_location(root, profile.manager.managed_dataset_root)
    if root.is_symlink() or root.resolve() != root:
        raise CollectionManagerError(f"refusing to remove symlinked or non-normalized dataset path: {root}")
    print(f"Removing verified zero-episode startup residue (not recoverable from this command): {root}")
    shutil.rmtree(root)
    return False


def run_alignment(profile: CollectionProfile, *, execute: bool) -> None:
    _require_execute("align", execute=execute)
    active = discover_managed_collectors(profile.manager.repo_root)
    if active:
        raise CollectionManagerError(
            "managed GELLO collector is still running; refusing alignment: "
            + " ".join(str(record.pid) for record in active)
        )
    subprocess.run(
        build_alignment_command(profile, execute=True),
        check=True,
        cwd=profile.manager.repo_root,
        env=_python_environment(profile),
    )


def _log_pointer(profile: CollectionProfile) -> Path:
    return Path("/tmp") / f"openpi-ur10-gello-{profile.collector.profile}-uid-{os.getuid()}-collection.logpath"


def _write_log_pointer(profile: CollectionProfile, log_path: Path) -> None:
    pointer = _log_pointer(profile)
    temporary = pointer.with_suffix(".tmp")
    temporary.write_text(f"{log_path}\n", encoding="utf-8")
    temporary.replace(pointer)


def launch_collector(profile: CollectionProfile, *, resume: bool, execute: bool) -> tuple[Path, int]:
    _require_execute("restart", execute=execute)
    logs_dir = profile.manager.logs_dir
    if logs_dir.exists() and (logs_dir.is_symlink() or not logs_dir.is_dir()):
        raise CollectionManagerError(f"logs_dir must be a real directory: {logs_dir}")
    logs_dir.mkdir(parents=False, exist_ok=True)
    timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
    log_path = logs_dir / f"ur10-gello-{profile.collector.profile}-collect-{timestamp}.log"
    command = build_collector_command(profile, resume=resume, execute=True)
    with log_path.open("xb") as stream:
        # Publish the log before starting the detached hardware process. If the
        # pointer cannot be written, fail without leaving an unmanaged collector.
        _write_log_pointer(profile, log_path)
        process = subprocess.Popen(
            command,
            cwd=profile.manager.repo_root,
            env=_python_environment(profile),
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    print(f"Collector log: {log_path}")
    return log_path, process.pid


def _tail_text(path: Path, lines: int) -> str:
    with path.open(encoding="utf-8", errors="replace") as stream:
        return "".join(deque(stream, maxlen=lines))


def wait_until_ready(profile: CollectionProfile, log_path: Path, pid: int) -> None:
    deadline = time.monotonic() + profile.manager.startup_timeout_s
    while time.monotonic() < deadline:
        record = _read_process_record(pid, profile.manager.repo_root)
        if record is None or not _process_matches_profile(record, profile):
            break
        if profile.manager.ready_marker in log_path.read_text(encoding="utf-8", errors="replace"):
            print(f"Collector PID: {pid}")
            return
        time.sleep(profile.manager.poll_interval_s)
    tail = _tail_text(log_path, 100) if log_path.is_file() else "<collector log unavailable>"
    raise CollectionManagerError(
        f"collector exited or did not report readiness within {profile.manager.startup_timeout_s:.1f}s:\n{tail}"
    )


def supervise_collector_foreground(profile: CollectionProfile, log_path: Path, pid: int) -> None:
    """Stream one detached collector's log and stop it safely on Ctrl-C."""
    print("Collector is attached to this terminal; Ctrl-C requests a safe collector shutdown.")
    initial_tail = _tail_text(log_path, 20)
    if initial_tail:
        print(initial_tail, end="")
    with log_path.open(encoding="utf-8", errors="replace") as stream:
        stream.seek(0, os.SEEK_END)
        try:
            while True:
                line = stream.readline()
                if line:
                    print(line, end="", flush=True)
                    continue
                record = _read_process_record(pid, profile.manager.repo_root)
                if record is None or not _process_matches_profile(record, profile):
                    break
                time.sleep(min(profile.manager.poll_interval_s, 0.25))
        except KeyboardInterrupt:
            print("\nCtrl-C received; safely stopping the managed collector...")
            stop_managed_collectors(profile)
        finally:
            remainder = stream.read()
            if remainder:
                print(remainder, end="", flush=True)
    print("Foreground collector session ended.")
    _print_dataset_summary(profile)


def restart_collection(profile: CollectionProfile, *, execute: bool, foreground: bool = False) -> None:
    """Preserve the old stop -> residue check -> align -> launch -> readiness safety order."""
    _require_execute("restart", execute=execute)
    _require_runtime_paths(profile, require_keypad=True)
    stop_managed_collectors(profile)
    resume = prepare_dataset_for_restart(profile, execute=True)
    if profile.collector.joint_mapping_mode == "relative_startup_offset":
        print("Checking hardware and validating six-axis GELLO startup-offset calibration...")
    else:
        print("Checking hardware and slowly aligning UR10 to GELLO...")
    run_alignment(profile, execute=True)
    log_path, pid = launch_collector(profile, resume=resume, execute=True)
    wait_until_ready(profile, log_path, pid)
    print(f"LAN monitor: {profile.manager.monitor_lan_url}/")
    print(f"Server-local monitor: {profile.manager.monitor_local_url}/")
    if foreground:
        supervise_collector_foreground(profile, log_path, pid)


def align_only(profile: CollectionProfile, *, execute: bool) -> None:
    _require_execute("align", execute=execute)
    _require_runtime_paths(profile, require_keypad=False)
    run_alignment(profile, execute=True)


def stop_only(profile: CollectionProfile, *, execute: bool) -> None:
    _require_execute("stop", execute=execute)
    stop_managed_collectors(profile)
    _print_dataset_summary(profile)


def _current_log(profile: CollectionProfile) -> Path:
    pointer = _log_pointer(profile)
    if not pointer.is_file() or pointer.is_symlink():
        raise CollectionManagerError(f"current collector log pointer is unavailable: {pointer}")
    lines = pointer.read_text(encoding="utf-8").splitlines()
    if len(lines) != 1 or not lines[0]:
        raise CollectionManagerError(f"invalid collector log pointer: {pointer}")
    path = Path(lines[0])
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise CollectionManagerError(f"collector log pointer does not name a regular file: {path}")
    resolved = path.resolve()
    try:
        resolved.relative_to(profile.manager.logs_dir.resolve())
    except ValueError as error:
        raise CollectionManagerError(f"collector log escapes configured logs_dir: {resolved}") from error
    return resolved


def show_log(profile: CollectionProfile, lines: int) -> None:
    if lines <= 0:
        raise CollectionManagerError("log line count must be a positive integer")
    log_path = _current_log(profile)
    print(f"Log: {log_path}")
    print(_tail_text(log_path, lines), end="")


def follow_log(profile: CollectionProfile) -> None:
    log_path = _current_log(profile)
    tail = shutil.which("tail")
    if tail is None:
        raise CollectionManagerError("tail executable is unavailable")
    print(f"Following {log_path}; Ctrl-C stops only this viewer.")
    subprocess.run([tail, "-n", "80", "-f", "--", str(log_path)], check=True)


def show_monitor(profile: CollectionProfile) -> None:
    manager = profile.manager
    print(f"LAN monitor: {manager.monitor_lan_url}/")
    print(f"Server-local monitor: {manager.monitor_local_url}/")
    status_url = f"{manager.monitor_local_url}/status.json"
    try:
        with urllib.request.urlopen(status_url, timeout=3) as response:
            print(response.read().decode("utf-8"))
    except (OSError, urllib.error.URLError) as error:
        raise CollectionManagerError(f"monitor is not responding at {status_url}: {error}") from error


def show_status(profile: CollectionProfile) -> None:
    records = discover_managed_collectors(profile.manager.repo_root)
    selected = [record for record in records if _process_matches_profile(record, profile)]
    print("Collector status: " + ("running" if selected else "stopped"))
    for record in selected:
        print(f"pid={record.pid} collector={record.collector_script}")
    conflicting = [record for record in records if record not in selected]
    for record in conflicting:
        print(f"other_managed_collector_pid={record.pid} collector={record.collector_script}")
    _print_dataset_summary(profile)
    try:
        show_monitor(profile)
    except CollectionManagerError as error:
        print(str(error), file=sys.stderr)


def validate_integrity(profile: CollectionProfile) -> None:
    if records := discover_managed_collectors(profile.manager.repo_root):
        raise CollectionManagerError(
            "managed collector is running; stop it before integrity validation: "
            + " ".join(str(record.pid) for record in records)
        )
    state = inspect_dataset(profile)
    if state.episodes <= 0:
        raise CollectionManagerError("integrity validation requires a non-empty dataset")
    code = """
import json
from pathlib import Path
import sys
from scripts.collect_ur10_gamepad_v3 import validate_lerobot_v3_dataset
summary = validate_lerobot_v3_dataset(Path(sys.argv[1]), expected_fps=int(sys.argv[2]), allow_empty=False)
print(json.dumps(summary, indent=2, sort_keys=True))
""".strip()
    subprocess.run(
        [str(profile.manager.python), "-c", code, str(profile.collector.dataset_root), str(profile.collector.fps)],
        check=True,
        cwd=profile.manager.repo_root,
        env=_python_environment(profile),
    )


def _parse_cli(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Canonical config/data_collection TOML profile.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight", help="Run read-only path, dataset, manifest, and collector checks.")
    restart = commands.add_parser("restart", help="Stop, validate residue, align, launch, and wait for readiness.")
    restart.add_argument("--execute", action="store_true", help="Authorize process signals and real robot motion.")
    restart.add_argument(
        "--foreground",
        action="store_true",
        help="Keep the collector attached, stream its log, and stop it safely on Ctrl-C.",
    )
    align = commands.add_parser("align", help="Run standalone slow alignment after refusing active collectors.")
    align.add_argument("--execute", action="store_true", help="Authorize real robot motion.")
    commands.add_parser("status", help="Show managed processes, dataset counts, and monitor status.")
    commands.add_parser("monitor", help="Show monitor URLs and fetch status.json.")
    log = commands.add_parser("log", help="Print the current collector log tail.")
    log.add_argument("lines", nargs="?", type=int, default=80)
    commands.add_parser("follow", help="Follow the current collector log until Ctrl-C.")
    stop = commands.add_parser("stop", help="SIGINT managed GELLO collectors and wait for clean shutdown.")
    stop.add_argument("--execute", action="store_true", help="Authorize process signals.")
    commands.add_parser("dataset", help="Show dataset episode/frame counts and collection contract.")
    commands.add_parser("integrity", help="Validate a stopped LeRobot v3 dataset without modifying it.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_cli(argv)
    try:
        profile = load_collection_profile(args.config)
        if args.command == "preflight":
            preflight(profile)
        elif args.command == "restart":
            restart_collection(profile, execute=args.execute, foreground=args.foreground)
        elif args.command == "align":
            align_only(profile, execute=args.execute)
        elif args.command == "status":
            show_status(profile)
        elif args.command == "monitor":
            show_monitor(profile)
        elif args.command == "log":
            show_log(profile, args.lines)
        elif args.command == "follow":
            follow_log(profile)
        elif args.command == "stop":
            stop_only(profile, execute=args.execute)
        elif args.command == "dataset":
            _print_dataset_summary(profile)
        elif args.command == "integrity":
            validate_integrity(profile)
        else:
            raise AssertionError(f"unhandled command: {args.command}")
    except (CollectionManagerError, ConfigError, FileNotFoundError, subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
