#!/usr/bin/env python3
"""Collect one config-defined UR10 gamepad task with explicit motion authorization."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import ipaddress
import json
import math
from pathlib import Path
import re
import shutil
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from openpi.shared.ml_config import ConfigError  # noqa: E402
from openpi.shared.ml_config import load_config  # noqa: E402

try:
    from scripts.ur10_aligned_recorder import record_aligned_gamepad_v3
    from scripts.ur10_gripper_semantics import write_official_gripper_metadata
except ModuleNotFoundError:
    from ur10_aligned_recorder import record_aligned_gamepad_v3
    from ur10_gripper_semantics import write_official_gripper_metadata

DEFAULT_LEROBOT_ROOT = Path("/home/syr/code/lerobot")
DEFAULT_REPO_ID = "local/ur10_pi05_gamepad"
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "data_collection" / "ur10-gamepad-all-objects.toml"
EXPECTED_ACTION_NAMES = [
    "tcp.x",
    "tcp.y",
    "tcp.z",
    "tcp.rx",
    "tcp.ry",
    "tcp.rz",
    "gripper.pos",
]
DEFAULT_INITIAL_TCP_POSE = [
    0.4965617058612575,
    -0.21394581573759364,
    0.6232698119688392,
    -2.098002083087124,
    2.324574860702409,
    -0.006031524294359959,
]
_PROFILE_NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "kind",
        "runtime",
        "robot",
        "camera",
        "recording",
        "alignment",
        "display",
        "monitor",
        "dataset",
    }
)
_TABLE_KEYS = {
    "runtime": frozenset({"lerobot_root", "managed_dataset_root"}),
    "robot": frozenset(
        {
            "host",
            "gripper_ip",
            "initial_tcp_pose",
            "tcp_servo_time_s",
            "reset_tcp_speed_scale",
            "reset_tcp_acceleration_scale",
            "reset_tcp_max_step_m",
            "reset_tcp_max_step_rad",
        }
    ),
    "camera": frozenset({"wrist_serial", "third_serial", "width", "height", "fps"}),
    "recording": frozenset({"fps", "episode_time_s"}),
    "alignment": frozenset(
        {
            "master_camera",
            "follower_camera",
            "max_camera_lag_ms",
            "max_action_lag_ms",
            "camera_poll_interval_ms",
            "async_save_queue_size",
        }
    ),
    "display": frozenset({"enabled", "ip", "port", "play_sounds"}),
    "monitor": frozenset({"enabled", "host", "port", "terminal"}),
    "dataset": frozenset({"profile", "root", "repo_id", "task", "num_episodes"}),
}


@dataclass(frozen=True)
class CollectionArgs:
    root: Path
    task: str
    repo_id: str = DEFAULT_REPO_ID
    num_episodes: int = 50
    fps: int = 15
    episode_time_s: float = 0.0
    lerobot_root: Path = DEFAULT_LEROBOT_ROOT
    resume: bool = False
    overwrite: bool = False
    display_data: bool = False
    display_ip: str | None = None
    display_port: int | None = None
    play_sounds: bool = False
    master_camera: str = "third"
    follower_camera: str = "wrist"
    max_camera_lag_ms: float = 25.0
    max_action_lag_ms: float = 30.0
    camera_poll_interval_ms: float = 2.0
    async_save_queue_size: int = 1
    monitor: bool = True
    monitor_host: str = "127.0.0.1"
    monitor_port: int = 8765
    monitor_terminal: bool = True
    robot_host: str = "192.168.1.50"
    gripper_ip: str = "192.168.1.1"
    initial_tcp_pose: tuple[float, ...] = tuple(DEFAULT_INITIAL_TCP_POSE)
    tcp_servo_time_s: float = 0.05
    reset_tcp_speed_scale: float = 0.05
    reset_tcp_acceleration_scale: float = 0.05
    reset_tcp_max_step_m: float = 0.025
    reset_tcp_max_step_rad: float = 0.25
    wrist_camera_serial: str = "013222073886"
    additional_camera_serials: tuple[tuple[str, str], ...] = ()
    third_camera_serial: str = "243322071744"
    camera_width: int = 320
    camera_height: int = 240
    camera_fps: int = 30


@dataclass(frozen=True)
class CommandArgs:
    config: Path
    resume: bool
    overwrite: bool
    execute: bool


@dataclass(frozen=True)
class GamepadCollectionProfile:
    config_path: Path
    profile: str
    managed_dataset_root: Path
    collection: CollectionArgs


@dataclass(frozen=True)
class DatasetRootPlan:
    root: Path
    action: str

    @property
    def removes_existing_directory(self) -> bool:
        return self.action in {"remove-empty-v3", "overwrite"}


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


def _string(values: Mapping[str, Any], key: str, *, allow_empty: bool = False) -> str:
    value = values.get(key)
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        qualifier = "a string" if allow_empty else "a non-empty string"
        raise ConfigError(f"config key {key!r} must be {qualifier}")
    return value


def _boolean(values: Mapping[str, Any], key: str) -> bool:
    value = values.get(key)
    if type(value) is not bool:
        raise ConfigError(f"config key {key!r} must be a boolean")
    return value


def _integer(values: Mapping[str, Any], key: str) -> int:
    value = values.get(key)
    if type(value) is not int:
        raise ConfigError(f"config key {key!r} must be an integer")
    return value


def _number(values: Mapping[str, Any], key: str) -> float:
    value = values.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"config key {key!r} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigError(f"config key {key!r} must be finite")
    return number


def _absolute_path(values: Mapping[str, Any], key: str) -> Path:
    value = Path(_string(values, key))
    if not value.is_absolute() or ".." in value.parts:
        raise ConfigError(f"config key {key!r} must be a normalized absolute path: {value}")
    return value


def _bounded_number(
    values: Mapping[str, Any],
    key: str,
    *,
    minimum: float,
    maximum: float,
    minimum_inclusive: bool = True,
) -> float:
    value = _number(values, key)
    lower_ok = value >= minimum if minimum_inclusive else value > minimum
    if not lower_ok or value > maximum:
        left = "[" if minimum_inclusive else "("
        raise ConfigError(f"config key {key!r} must be in {left}{minimum}, {maximum}], got {value}")
    return value


def _bounded_integer(values: Mapping[str, Any], key: str, *, minimum: int, maximum: int) -> int:
    value = _integer(values, key)
    if not minimum <= value <= maximum:
        raise ConfigError(f"config key {key!r} must be in [{minimum}, {maximum}], got {value}")
    return value


def _ip_address(values: Mapping[str, Any], key: str) -> str:
    value = _string(values, key)
    try:
        ipaddress.ip_address(value)
    except ValueError as error:
        raise ConfigError(f"config key {key!r} must be an IP address: {value!r}") from error
    return value


def _validate_dataset_location(dataset_root: Path, managed_root: Path) -> None:
    if not managed_root.is_dir() or managed_root.is_symlink():
        raise ConfigError(f"managed_dataset_root must be an existing real directory: {managed_root}")
    if dataset_root == managed_root or dataset_root.parent.resolve() != managed_root.resolve():
        raise ConfigError(
            "dataset root must be one direct child of managed_dataset_root; "
            f"got dataset_root={dataset_root}, managed_dataset_root={managed_root}"
        )
    if dataset_root.is_symlink():
        raise ConfigError(f"dataset root must not be a symlink: {dataset_root}")


def _validate_profile(profile: GamepadCollectionProfile) -> None:
    args = profile.collection
    _validate_dataset_location(args.root, profile.managed_dataset_root)
    if not (args.lerobot_root / "src" / "lerobot").is_dir():
        raise ConfigError(f"lerobot_root is missing src/lerobot: {args.lerobot_root}")
    if args.master_camera == args.follower_camera:
        raise ConfigError("master_camera and follower_camera must be different")
    if {args.master_camera, args.follower_camera} != {"third", "wrist"}:
        raise ConfigError("gamepad collection camera roles must be exactly 'third' and 'wrist'")
    if args.fps > args.camera_fps:
        raise ConfigError(f"recording fps {args.fps} cannot exceed camera fps {args.camera_fps}")


def load_collection_profile(
    path: str | Path,
    *,
    resume: bool = False,
    overwrite: bool = False,
    repo_root: str | Path = PROJECT_ROOT,
) -> GamepadCollectionProfile:
    root = Path(repo_root).resolve()
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = root / config_path
    payload = load_config(config_path, expected_kind="data_collection", repo_root=root)
    _require_exact_keys(payload, _TOP_LEVEL_KEYS, "gamepad collection config")
    tables = {name: _mapping(payload, name) for name in _TABLE_KEYS}
    for name, keys in _TABLE_KEYS.items():
        _require_exact_keys(tables[name], keys, f"config section {name!r}")

    runtime = tables["runtime"]
    robot = tables["robot"]
    camera = tables["camera"]
    recording = tables["recording"]
    alignment = tables["alignment"]
    display = tables["display"]
    monitor = tables["monitor"]
    dataset = tables["dataset"]

    profile_name = _string(dataset, "profile")
    if not _PROFILE_NAME.fullmatch(profile_name):
        raise ConfigError(f"dataset profile must use semantic kebab-case: {profile_name!r}")
    initial_pose_value = robot.get("initial_tcp_pose")
    if not isinstance(initial_pose_value, list) or len(initial_pose_value) != 6:
        raise ConfigError("config key 'initial_tcp_pose' must be a six-element numeric list")
    initial_pose: list[float] = []
    for index, value in enumerate(initial_pose_value):
        if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(float(value)):
            raise ConfigError(f"initial_tcp_pose[{index}] must be a finite number")
        initial_pose.append(float(value))

    display_ip = _string(display, "ip", allow_empty=True) or None
    display_port_value = _bounded_integer(display, "port", minimum=0, maximum=65535)
    display_port = display_port_value or None
    collection = CollectionArgs(
        root=_absolute_path(dataset, "root"),
        task=_string(dataset, "task"),
        repo_id=_string(dataset, "repo_id"),
        num_episodes=_bounded_integer(dataset, "num_episodes", minimum=1, maximum=1_000_000),
        fps=_bounded_integer(recording, "fps", minimum=1, maximum=120),
        episode_time_s=_number(recording, "episode_time_s"),
        lerobot_root=_absolute_path(runtime, "lerobot_root"),
        resume=resume,
        overwrite=overwrite,
        display_data=_boolean(display, "enabled"),
        display_ip=display_ip,
        display_port=display_port,
        play_sounds=_boolean(display, "play_sounds"),
        master_camera=_string(alignment, "master_camera"),
        follower_camera=_string(alignment, "follower_camera"),
        max_camera_lag_ms=_bounded_number(alignment, "max_camera_lag_ms", minimum=0.0, maximum=1000.0),
        max_action_lag_ms=_bounded_number(alignment, "max_action_lag_ms", minimum=0.0, maximum=1000.0),
        camera_poll_interval_ms=_bounded_number(
            alignment, "camera_poll_interval_ms", minimum=0.0, maximum=1000.0, minimum_inclusive=False
        ),
        async_save_queue_size=_bounded_integer(alignment, "async_save_queue_size", minimum=1, maximum=64),
        monitor=_boolean(monitor, "enabled"),
        monitor_host=_string(monitor, "host"),
        monitor_port=_bounded_integer(monitor, "port", minimum=1, maximum=65535),
        monitor_terminal=_boolean(monitor, "terminal"),
        robot_host=_ip_address(robot, "host"),
        gripper_ip=_ip_address(robot, "gripper_ip"),
        initial_tcp_pose=tuple(initial_pose),
        tcp_servo_time_s=_bounded_number(robot, "tcp_servo_time_s", minimum=0.0, maximum=0.2, minimum_inclusive=False),
        reset_tcp_speed_scale=_bounded_number(
            robot, "reset_tcp_speed_scale", minimum=0.0, maximum=0.25, minimum_inclusive=False
        ),
        reset_tcp_acceleration_scale=_bounded_number(
            robot, "reset_tcp_acceleration_scale", minimum=0.0, maximum=0.25, minimum_inclusive=False
        ),
        reset_tcp_max_step_m=_bounded_number(
            robot, "reset_tcp_max_step_m", minimum=0.0, maximum=0.05, minimum_inclusive=False
        ),
        reset_tcp_max_step_rad=_bounded_number(
            robot, "reset_tcp_max_step_rad", minimum=0.0, maximum=0.5, minimum_inclusive=False
        ),
        wrist_camera_serial=_string(camera, "wrist_serial"),
        third_camera_serial=_string(camera, "third_serial"),
        camera_width=_bounded_integer(camera, "width", minimum=1, maximum=4096),
        camera_height=_bounded_integer(camera, "height", minimum=1, maximum=4096),
        camera_fps=_bounded_integer(camera, "fps", minimum=1, maximum=120),
    )
    managed_root = _absolute_path(runtime, "managed_dataset_root")
    profile = GamepadCollectionProfile(
        config_path=config_path.resolve(),
        profile=profile_name,
        managed_dataset_root=managed_root,
        collection=collection,
    )
    _validate_profile(profile)
    return profile


def parse_args(argv: Sequence[str] | None = None) -> CommandArgs:
    parser = argparse.ArgumentParser(description="Collect UR10 gamepad demonstrations as LeRobot v3.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Connect hardware and permit robot motion. Omit for a read-only preflight.",
    )
    ns = parser.parse_args(argv)
    return CommandArgs(
        config=ns.config,
        resume=ns.resume,
        overwrite=ns.overwrite,
        execute=ns.execute,
    )


def preflight_dataset_root(args: CollectionArgs) -> DatasetRootPlan:
    """Resolve the dataset-root action without mutating the filesystem."""
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite cannot be used together")
    if not args.root.exists():
        if args.resume:
            raise FileNotFoundError(f"cannot resume missing dataset root: {args.root}")
        return DatasetRootPlan(args.root, "create")
    if args.root.is_symlink() or not args.root.is_dir():
        raise FileExistsError(f"dataset root must be a real directory: {args.root}")
    if args.overwrite:
        return DatasetRootPlan(args.root, "overwrite")
    if args.resume:
        return DatasetRootPlan(args.root, "resume")
    if not any(args.root.iterdir()):
        return DatasetRootPlan(args.root, "use-empty-directory")
    if is_empty_lerobot_v3_root(args.root):
        return DatasetRootPlan(args.root, "remove-empty-v3")
    raise FileExistsError(f"dataset root already exists: {args.root}; use --resume to append or --overwrite to replace")


def apply_dataset_root_plan(profile: GamepadCollectionProfile, plan: DatasetRootPlan) -> None:
    """Apply an already displayed destructive plan after CLI execution authorization."""
    _validate_dataset_location(plan.root, profile.managed_dataset_root)
    if plan.root != profile.collection.root:
        raise RuntimeError(f"dataset-root plan target changed: {plan.root} != {profile.collection.root}")
    current = preflight_dataset_root(profile.collection)
    if current != plan:
        raise RuntimeError(
            f"dataset-root state changed after preflight: planned={plan.action}, current={current.action}"
        )
    if plan.action == "remove-empty-v3":
        if not is_empty_lerobot_v3_root(plan.root):
            raise RuntimeError(f"refusing to remove a non-empty LeRobot root: {plan.root}")
        shutil.rmtree(plan.root)
    elif plan.action == "overwrite":
        shutil.rmtree(plan.root)


def is_empty_lerobot_v3_root(root: Path) -> bool:
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        return False
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    try:
        total_episodes = int(info.get("total_episodes", -1))
        total_frames = int(info.get("total_frames", -1))
    except (TypeError, ValueError):
        return False
    version = str(info.get("codebase_version", ""))
    return version.startswith("v3") and total_episodes == 0 and total_frames == 0


def prepare_lerobot_checkout(lerobot_root: Path) -> Path:
    src = lerobot_root / "src"
    if not (src / "lerobot").is_dir():
        raise FileNotFoundError(f"local LeRobot checkout not found or missing src/lerobot: {lerobot_root}")
    src_text = str(src)
    if sys.path[:1] != [src_text]:
        sys.path = [p for p in sys.path if p != src_text]
        sys.path.insert(0, src_text)
    return src


def build_pure_record_settings(args: CollectionArgs) -> dict[str, Any]:
    return {
        "robot": {
            "type": "ur10_follower",
            "control_mode": "tcp",
            "tcp_command_mode": "servol",
            "tcp_servo_time": args.tcp_servo_time_s,
            "reset_tcp_speed_scale": args.reset_tcp_speed_scale,
            "reset_tcp_acceleration_scale": args.reset_tcp_acceleration_scale,
            "reset_tcp_max_step_m": args.reset_tcp_max_step_m,
            "reset_tcp_max_step_rad": args.reset_tcp_max_step_rad,
            "host": args.robot_host,
            "initial_pose": list(args.initial_tcp_pose),
            "use_gripper": True,
            "gripper_ip": args.gripper_ip,
            "cameras": {
                "wrist": {
                    "type": "intelrealsense",
                    "serial_number_or_name": args.wrist_camera_serial,
                    "width": args.camera_width,
                    "height": args.camera_height,
                    "fps": args.camera_fps,
                },
                "third": {
                    "type": "intelrealsense",
                    "serial_number_or_name": args.third_camera_serial,
                    "width": args.camera_width,
                    "height": args.camera_height,
                    "fps": args.camera_fps,
                },
                **{
                    name: {
                        "type": "intelrealsense",
                        "serial_number_or_name": serial,
                        "width": args.camera_width,
                        "height": args.camera_height,
                        "fps": args.camera_fps,
                    }
                    for name, serial in args.additional_camera_serials
                },
            },
        },
        "dataset": {
            "repo_id": args.repo_id,
            "root": str(args.root),
            "num_episodes": args.num_episodes,
            "single_task": args.task,
            "reset_time_s": 0,
            "episode_time_s": args.episode_time_s,
            "fps": args.fps,
            "push_to_hub": False,
            "post_record_integrity_check": True,
        },
        "teleop": {"type": "gamepad_6dof", "use_gripper": True},
        "display_data": args.display_data,
        "display_ip": args.display_ip,
        "display_port": args.display_port,
        "play_sounds": args.play_sounds,
        "resume": args.resume,
        "alignment": {
            "master_camera": args.master_camera,
            "follower_camera": args.follower_camera,
            "max_camera_lag_s": args.max_camera_lag_ms / 1000.0,
            "max_action_lag_s": args.max_action_lag_ms / 1000.0,
            "camera_poll_interval_s": args.camera_poll_interval_ms / 1000.0,
            "async_save_queue_size": args.async_save_queue_size,
        },
        "monitor": {
            "enabled": args.monitor,
            "host": args.monitor_host,
            "port": args.monitor_port,
            "terminal": args.monitor_terminal,
        },
    }


def _feature_shape(feature: dict[str, Any]) -> list[int]:
    return list(feature.get("shape", []))


def _episode_template_values(episode_index: int, chunks_size: int) -> dict[str, int]:
    chunk_index = episode_index // chunks_size
    return {
        "chunk_index": chunk_index,
        "episode_chunk": chunk_index,
        "file_index": episode_index,
        "episode_index": episode_index,
    }


def _check_template_files(root: Path, info: dict[str, Any], episodes: int, features: dict[str, Any]) -> None:
    chunks_size = int(info.get("chunks_size", 1000))
    data_path_template = info.get("data_path")
    if isinstance(data_path_template, str):
        for episode_index in range(episodes):
            values = _episode_template_values(episode_index, chunks_size)
            data_path = root / data_path_template.format(**values)
            if not data_path.is_file():
                raise FileNotFoundError(f"missing episode data file: {data_path}")

    video_path_template = info.get("video_path")
    if isinstance(video_path_template, str):
        video_keys = [key for key, feature in features.items() if feature.get("dtype") == "video"]
        for episode_index in range(episodes):
            values = _episode_template_values(episode_index, chunks_size)
            for video_key in video_keys:
                video_path = root / video_path_template.format(**values, video_key=video_key)
                if not video_path.is_file():
                    raise FileNotFoundError(f"missing episode video file: {video_path}")


def validate_lerobot_v3_dataset(root: Path, *, expected_fps: int, allow_empty: bool) -> dict[str, int]:
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"missing metadata file: {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    version = str(info.get("codebase_version", ""))
    if not version.startswith("v3"):
        raise ValueError(f"expected LeRobot v3 metadata, got codebase_version={version!r}")
    if int(info.get("fps", -1)) != int(expected_fps):
        raise ValueError(f"dataset fps mismatch: expected {expected_fps}, got {info.get('fps')}")
    if info.get("robot_type") not in {"ur10_follower", "ur10_follower_safe"}:
        raise ValueError(f"unexpected robot_type: {info.get('robot_type')!r}")

    features = info.get("features", {})
    action = features.get("action")
    if not isinstance(action, dict):
        raise ValueError("missing action feature")
    if _feature_shape(action) != [7]:
        raise ValueError(f"unexpected action shape: {_feature_shape(action)}")
    if list(action.get("names", [])) != EXPECTED_ACTION_NAMES:
        raise ValueError(f"unexpected action names: {action.get('names')}")

    state = features.get("observation.state")
    if not isinstance(state, dict) or _feature_shape(state) != [13]:
        shape = None if not isinstance(state, dict) else _feature_shape(state)
        raise ValueError(f"unexpected observation.state shape: {shape}")

    for camera_key in ("observation.images.wrist", "observation.images.third"):
        camera = features.get(camera_key)
        if not isinstance(camera, dict):
            raise ValueError(f"missing camera feature: {camera_key}")
        if camera.get("dtype") != "video":
            raise ValueError(f"{camera_key} must be a video feature")

    episodes = int(info.get("total_episodes", 0))
    frames = int(info.get("total_frames", 0))
    if not allow_empty and (episodes <= 0 or frames <= 0):
        raise ValueError(f"dataset is empty: episodes={episodes}, frames={frames}")
    _check_template_files(root, info, episodes, features)
    return {"episodes": episodes, "frames": frames}


def import_lerobot_recording_symbols() -> dict[str, Any]:
    from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
    from lerobot.robots.ur10_follower.config_ur10_follower import UR10FollowerRobotConfig
    from lerobot.scripts.lerobot_record import DatasetRecordConfig
    from lerobot.scripts.lerobot_record import RecordConfig
    from lerobot.scripts.lerobot_record_decoupled_gamepad import record_decoupled_gamepad
    from lerobot.teleoperators.gamepad.configuration_gamepad_6dof import GamepadTeleop6DOFConfig

    return {
        "RealSenseCameraConfig": RealSenseCameraConfig,
        "UR10FollowerRobotConfig": UR10FollowerRobotConfig,
        "DatasetRecordConfig": DatasetRecordConfig,
        "RecordConfig": RecordConfig,
        "GamepadTeleop6DOFConfig": GamepadTeleop6DOFConfig,
        "record_decoupled_gamepad": record_decoupled_gamepad,
    }


def build_record_config(args: CollectionArgs, symbols: dict[str, Any]) -> Any:
    settings = build_pure_record_settings(args)
    camera_cls = symbols["RealSenseCameraConfig"]
    robot_cls = symbols["UR10FollowerRobotConfig"]
    dataset_cls = symbols["DatasetRecordConfig"]
    teleop_cls = symbols["GamepadTeleop6DOFConfig"]
    record_cls = symbols["RecordConfig"]

    cameras = {
        name: camera_cls(
            serial_number_or_name=cfg["serial_number_or_name"],
            width=cfg["width"],
            height=cfg["height"],
            fps=cfg["fps"],
        )
        for name, cfg in settings["robot"]["cameras"].items()
    }
    robot = robot_cls(
        host=settings["robot"]["host"],
        cameras=cameras,
        control_mode=settings["robot"]["control_mode"],
        tcp_command_mode=settings["robot"]["tcp_command_mode"],
        use_gripper=settings["robot"]["use_gripper"],
        gripper_ip=settings["robot"]["gripper_ip"],
        tcp_servo_time=settings["robot"]["tcp_servo_time"],
        reset_tcp_speed_scale=settings["robot"]["reset_tcp_speed_scale"],
        reset_tcp_acceleration_scale=settings["robot"]["reset_tcp_acceleration_scale"],
        reset_tcp_max_step_m=settings["robot"]["reset_tcp_max_step_m"],
        reset_tcp_max_step_rad=settings["robot"]["reset_tcp_max_step_rad"],
        initial_pose=settings["robot"]["initial_pose"],
    )
    dataset = dataset_cls(
        repo_id=settings["dataset"]["repo_id"],
        root=settings["dataset"]["root"],
        single_task=settings["dataset"]["single_task"],
        fps=settings["dataset"]["fps"],
        num_episodes=settings["dataset"]["num_episodes"],
        episode_time_s=settings["dataset"]["episode_time_s"],
        reset_time_s=settings["dataset"]["reset_time_s"],
        push_to_hub=settings["dataset"]["push_to_hub"],
        post_record_integrity_check=settings["dataset"]["post_record_integrity_check"],
    )
    teleop = teleop_cls(use_gripper=settings["teleop"]["use_gripper"])
    return record_cls(
        robot=robot,
        dataset=dataset,
        teleop=teleop,
        display_data=settings["display_data"],
        display_ip=settings["display_ip"],
        display_port=settings["display_port"],
        play_sounds=settings["play_sounds"],
        resume=settings["resume"],
    )


def _preflight_payload(profile: GamepadCollectionProfile, plan: DatasetRootPlan) -> dict[str, Any]:
    args = profile.collection
    return {
        "config": str(profile.config_path),
        "profile": profile.profile,
        "dataset_root": str(args.root),
        "dataset_action": plan.action,
        "repo_id": args.repo_id,
        "task": args.task,
        "num_episodes": args.num_episodes,
        "fps": args.fps,
        "episode_time_s": args.episode_time_s,
        "lerobot_root": str(args.lerobot_root),
        "resume": args.resume,
        "overwrite": args.overwrite,
        "robot_host": args.robot_host,
        "gripper_ip": args.gripper_ip,
        "camera_roles": {"master": args.master_camera, "follower": args.follower_camera},
        "camera_serials": {"third": args.third_camera_serial, "wrist": args.wrist_camera_serial},
        "monitor": {"enabled": args.monitor, "host": args.monitor_host, "port": args.monitor_port},
    }


def run_collection(
    profile: GamepadCollectionProfile,
    *,
    execute: bool,
    plan: DatasetRootPlan | None = None,
) -> dict[str, int]:
    if not execute:
        raise PermissionError("real gamepad collection requires explicit execute=True")
    args = profile.collection
    resolved_plan = preflight_dataset_root(args) if plan is None else plan
    apply_dataset_root_plan(profile, resolved_plan)
    prepare_lerobot_checkout(args.lerobot_root)
    symbols = import_lerobot_recording_symbols()
    cfg = build_record_config(args, symbols)
    settings = build_pure_record_settings(args)
    record_aligned_gamepad_v3(cfg, settings["alignment"], settings["monitor"])
    summary = validate_lerobot_v3_dataset(args.root, expected_fps=args.fps, allow_empty=False)
    write_official_gripper_metadata(args.root, source="collect_ur10_gamepad_v3.py")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    command = parse_args(argv)
    profile = load_collection_profile(
        command.config,
        resume=command.resume,
        overwrite=command.overwrite,
    )
    plan = preflight_dataset_root(profile.collection)
    print("Resolved UR10 gamepad collection contract:")
    print(json.dumps(_preflight_payload(profile, plan), indent=2, ensure_ascii=False))
    if not command.execute:
        print("Read-only preflight complete; add --execute to connect hardware and permit robot motion.")
        return 0
    summary = run_collection(profile, execute=True, plan=plan)
    print(f"Validated LeRobot v3 dataset: episodes={summary['episodes']} frames={summary['frames']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
