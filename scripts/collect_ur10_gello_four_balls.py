#!/usr/bin/env python3
"""Collect one config-defined UR10 GELLO four-balls task."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
from dataclasses import dataclass
from datetime import UTC
from datetime import datetime
import json
import logging
from pathlib import Path
from typing import Any

try:
    from scripts.collect_ur10_gamepad_v3 import CollectionArgs
    from scripts.collect_ur10_gamepad_v3 import build_pure_record_settings
    from scripts.collect_ur10_gamepad_v3 import build_record_config
    from scripts.collect_ur10_gamepad_v3 import import_lerobot_recording_symbols
    from scripts.collect_ur10_gamepad_v3 import prepare_lerobot_checkout
    from scripts.collect_ur10_gamepad_v3 import validate_lerobot_v3_dataset
    from scripts.manage_ur10_gello_collection import load_collection_profile
    from scripts.ur10_tcp_safety_bounds import load_dataset_tcp_safety_bounds
    from scripts.ur10_aligned_recorder import record_aligned_gamepad_v3
    from scripts.ur10_gello_input import SafeUr10GelloTeleop
    from scripts.ur10_gello_input import make_control_reader
    from scripts.ur10_gripper_semantics import write_official_gripper_metadata
except ModuleNotFoundError:
    from collect_ur10_gamepad_v3 import CollectionArgs
    from collect_ur10_gamepad_v3 import build_pure_record_settings
    from collect_ur10_gamepad_v3 import build_record_config
    from collect_ur10_gamepad_v3 import import_lerobot_recording_symbols
    from collect_ur10_gamepad_v3 import prepare_lerobot_checkout
    from collect_ur10_gamepad_v3 import validate_lerobot_v3_dataset
    from manage_ur10_gello_collection import load_collection_profile
    from rollout_ur10_policy import load_dataset_tcp_safety_bounds
    from ur10_aligned_recorder import record_aligned_gamepad_v3
    from ur10_gello_input import SafeUr10GelloTeleop
    from ur10_gello_input import make_control_reader
    from ur10_gripper_semantics import write_official_gripper_metadata


# The historical four-ball tasks need the positive-Y extension recorded in
# their manifests. New single-task profiles retain the dataset-derived bounds.
FOUR_BALLS_POSITIVE_Y_WORKSPACE_EXTENSION_M = 0.50
YELLOW_CYLINDER_ONE_ROUND_PROFILE = "yellow-cylinder-one-round-keypad"
GELLO_ADDITIONAL_CAMERAS = (
    ("side_left", "152122078389"),
    ("side_right", "261222076549"),
)
_POSITIVE_Y_EXTENSION_PROFILES = frozenset(
    {"four-balls-keypad", "four-balls-then-apple-keypad", YELLOW_CYLINDER_ONE_ROUND_PROFILE}
)
ALL_OBJECTS_STARTUP_CENTERED_WORKSPACE_HALF_EXTENT_XYZ_M = (0.60, 0.60, 0.30)
ALL_OBJECTS_STARTUP_CENTERED_WORKSPACE_UPPER_EXTENSION_XYZ_M = (0.0, 0.0, 0.10)
SEQUENTIAL_PLACEMENT_PROFILE = "sequential-placement-keypad"
SEQUENTIAL_PLACEMENT_EPISODES_PER_TASK = 100
QUANTITY_PLACEMENT_PROFILES = {
    "quantity-placement-one-ball-keypad": ("T08-I01", 1),
    "quantity-placement-two-balls-keypad": ("T08-I02", 2),
    "quantity-placement-three-balls-keypad": ("T08-I03", 3),
    "quantity-placement-four-balls-keypad": ("T08-I04", 4),
    "quantity-placement-five-balls-keypad": ("T08-I05", 5),
}
QUANTITY_PLACEMENT_EPISODES_PER_TASK = 50
COLOR_GRASP_PROFILES = {
    "color-grasp-blue-block-to-blue-plate-keypad": (
        "T02-I01",
        "Blue block and blue plate are both within the reachable workspace.",
    ),
    "color-grasp-red-block-to-red-plate-keypad": (
        "T02-I02",
        "Red block and red plate are both within the reachable workspace.",
    ),
    "color-grasp-blue-block-to-red-plate-keypad": (
        "T02-I03",
        "Blue block and red plate are both within the reachable workspace.",
    ),
    "color-grasp-red-block-to-blue-plate-keypad": (
        "T02-I04",
        "Red block and blue plate are both within the reachable workspace.",
    ),
}
COLOR_GRASP_EPISODES_PER_TASK = 50
MEMORY_COLOR_BUTTON_PROFILE = "memory-color-button-s2-keypad"
MEMORY_COLOR_BUTTON_EPISODES = 100
WET_DRY_SPONGE_TWO_PLATES_PROFILE = "wet-dry-sponge-two-plates-keypad"
WET_DRY_SPONGE_TWO_PLATES_EPISODES = 100
SILENT_PROFILES = frozenset({SEQUENTIAL_PLACEMENT_PROFILE})


@dataclass(frozen=True)
class FourBallsCollectionArgs:
    profile: str
    config_path: Path
    task: str
    start_speech: str
    task_prompts: tuple[str, ...]
    start_speeches: tuple[str, ...]
    target_total_episodes: int
    root: Path
    repo_id: str
    manifest_name: str
    fps: int
    control_hz: float
    episode_time_s: float
    lerobot_root: Path
    safety_stats_path: Path | None
    safety_stat: str
    robot_host: str
    gripper_ip: str
    monitor_host: str
    monitor_port: int
    controls: str
    keypad_device: str | None
    binary_gripper: bool
    gripper_command_mode: str
    joint_mapping_mode: str
    episode_gated_teleop: bool
    capture_startup_pose_as_initial: bool
    return_tcp_pose: tuple[float, ...]
    auto_reset_after_episode_end: bool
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
    resume: bool = False
    execute: bool = False


def _args_from_config(config_path: Path, *, resume: bool, execute: bool) -> FourBallsCollectionArgs:
    profile = load_collection_profile(config_path)
    collector = profile.collector
    if collector.collector_script.resolve() != Path(__file__).resolve():
        raise ValueError(
            f"collection profile {profile.config_path} selects {collector.collector_script}, not {Path(__file__).resolve()}"
        )
    expected_prompt_count = 2 if collector.profile == SEQUENTIAL_PLACEMENT_PROFILE else 1
    if len(collector.task_prompts) != expected_prompt_count or len(collector.start_speech) != expected_prompt_count:
        raise ValueError(
            f"profile {collector.profile!r} requires exactly {expected_prompt_count} task prompt(s) "
            f"and {expected_prompt_count} start-speech string(s)"
        )
    return FourBallsCollectionArgs(
        profile=collector.profile,
        config_path=profile.config_path,
        task=collector.task_prompts[0],
        start_speech=collector.start_speech[0],
        task_prompts=collector.task_prompts,
        start_speeches=collector.start_speech,
        target_total_episodes=collector.target_total_episodes,
        root=collector.dataset_root,
        repo_id=collector.repo_id,
        manifest_name=collector.manifest_name,
        fps=collector.fps,
        control_hz=collector.control_hz,
        episode_time_s=collector.episode_time_s,
        lerobot_root=profile.manager.lerobot_root,
        safety_stats_path=collector.safety_stats_path,
        safety_stat=collector.safety_stat,
        robot_host=collector.robot_host,
        gripper_ip=collector.gripper_ip,
        monitor_host=collector.monitor_host,
        monitor_port=collector.monitor_port,
        controls=collector.controls,
        keypad_device=str(collector.keypad_device),
        binary_gripper=collector.binary_gripper,
        gripper_command_mode=collector.gripper_command_mode,
        joint_mapping_mode=collector.joint_mapping_mode,
        episode_gated_teleop=collector.episode_gated_teleop,
        capture_startup_pose_as_initial=collector.capture_startup_pose_as_initial,
        return_tcp_pose=collector.return_tcp_pose,
        auto_reset_after_episode_end=collector.auto_reset_after_episode_end,
        master_camera=collector.master_camera,
        follower_camera=collector.follower_camera,
        third_camera_serial=collector.third_camera_serial,
        wrist_camera_serial=collector.wrist_camera_serial,
        max_camera_lag_ms=collector.max_camera_lag_ms,
        max_action_lag_ms=collector.max_action_lag_ms,
        camera_poll_interval_ms=collector.camera_poll_interval_ms,
        async_save_queue_size=collector.async_save_queue_size,
        max_dropped_camera_lag=collector.max_dropped_camera_lag,
        max_dropped_camera_fraction=collector.max_dropped_camera_fraction,
        max_dropped_action_lag=collector.max_dropped_action_lag,
        max_dropped_action_fraction=collector.max_dropped_action_fraction,
        resume=resume,
        execute=execute,
    )


def parse_args(argv: Sequence[str] | None = None) -> FourBallsCollectionArgs:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Connect hardware and enable motion. Omit for a read-only preflight.",
    )
    ns = parser.parse_args(argv)
    return _args_from_config(ns.config, resume=ns.resume, execute=ns.execute)


def _existing_episode_count(root: Path, target_total_episodes: int) -> int:
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        return 0
    info = json.loads(info_path.read_text(encoding="utf-8"))
    count = int(info.get("total_episodes", 0))
    if not 0 <= count <= target_total_episodes:
        raise ValueError(f"dataset contains {count} episodes; expected at most {target_total_episodes}")
    return count


def _validate_args(args: FourBallsCollectionArgs) -> int:
    if args.fps != 15:
        raise ValueError("GELLO collection must stay at 15 Hz to match the training data")
    if args.control_hz < args.fps:
        raise ValueError("control_hz must be at least the dataset fps")
    if not 1 <= args.monitor_port <= 65535:
        raise ValueError("monitor_port must be between 1 and 65535")
    if args.target_total_episodes <= 0:
        raise ValueError("target_total_episodes must be positive")
    if (
        args.profile == SEQUENTIAL_PLACEMENT_PROFILE
        and args.target_total_episodes != 2 * SEQUENTIAL_PLACEMENT_EPISODES_PER_TASK
    ):
        raise ValueError("sequential placement collection must contain exactly 200 episodes")
    if (
        args.profile in QUANTITY_PLACEMENT_PROFILES
        and args.target_total_episodes != QUANTITY_PLACEMENT_EPISODES_PER_TASK
    ):
        raise ValueError("each quantity placement collection must contain exactly 50 episodes")
    if args.profile in COLOR_GRASP_PROFILES and args.target_total_episodes != COLOR_GRASP_EPISODES_PER_TASK:
        raise ValueError("each color grasp collection must contain exactly 50 episodes")
    if args.profile == MEMORY_COLOR_BUTTON_PROFILE and args.target_total_episodes != MEMORY_COLOR_BUTTON_EPISODES:
        raise ValueError("the S2 memory color-button collection must contain exactly 100 episodes")
    if (
        args.profile == WET_DRY_SPONGE_TWO_PLATES_PROFILE
        and args.target_total_episodes != WET_DRY_SPONGE_TWO_PLATES_EPISODES
    ):
        raise ValueError("the wet/dry sponge two-plate collection must contain exactly 100 episodes")
    if args.binary_gripper != (args.gripper_command_mode == "binary_gello_open_fraction"):
        raise ValueError("binary_gripper and gripper_command_mode disagree")
    if args.joint_mapping_mode not in {"absolute_calibrated", "relative_startup_offset"}:
        raise ValueError(f"unsupported joint_mapping_mode: {args.joint_mapping_mode!r}")
    if args.return_tcp_pose and len(args.return_tcp_pose) != 6:
        raise ValueError("return_tcp_pose must be empty or contain exactly 6 TCP values")
    if args.capture_startup_pose_as_initial and args.return_tcp_pose:
        raise ValueError("capture_startup_pose_as_initial and return_tcp_pose are mutually exclusive")
    if args.auto_reset_after_episode_end and not (args.capture_startup_pose_as_initial or args.return_tcp_pose):
        raise ValueError("auto_reset_after_episode_end requires a captured or fixed return TCP pose")
    if args.auto_reset_after_episode_end and not args.episode_gated_teleop:
        raise ValueError("auto_reset_after_episode_end requires episode_gated_teleop")
    if args.controls == "keypad":
        if args.keypad_device is None or not args.keypad_device.strip():
            raise ValueError("keypad_device must not be empty when keypad controls are selected")
        if args.execute and not Path(args.keypad_device).exists():
            raise FileNotFoundError(f"keypad input device not found: {args.keypad_device}")
    if args.resume and not args.root.is_dir():
        raise FileNotFoundError(f"cannot resume missing dataset root: {args.root}")
    if not args.resume and args.root.exists() and any(args.root.iterdir()):
        raise FileExistsError(f"dataset root already exists: {args.root}; pass --resume or choose another root")
    return _existing_episode_count(args.root, args.target_total_episodes) if args.resume else 0


def _collection_args(
    args: FourBallsCollectionArgs,
    remaining_episodes: int,
    *,
    resume_dataset: bool,
) -> CollectionArgs:
    return CollectionArgs(
        root=args.root,
        repo_id=args.repo_id,
        task=args.task,
        num_episodes=remaining_episodes,
        fps=args.fps,
        episode_time_s=args.episode_time_s,
        lerobot_root=args.lerobot_root,
        resume=resume_dataset,
        overwrite=False,
        display_data=False,
        play_sounds=args.controls == "keypad" and args.profile not in SILENT_PROFILES,
        master_camera=args.master_camera,
        follower_camera=args.follower_camera,
        max_camera_lag_ms=args.max_camera_lag_ms,
        max_action_lag_ms=args.max_action_lag_ms,
        camera_poll_interval_ms=args.camera_poll_interval_ms,
        async_save_queue_size=args.async_save_queue_size,
        monitor=True,
        monitor_terminal=True,
        monitor_host=args.monitor_host,
        monitor_port=args.monitor_port,
        additional_camera_serials=GELLO_ADDITIONAL_CAMERAS,
    )


def _positive_y_workspace_extension_m(profile: str) -> float:
    return FOUR_BALLS_POSITIVE_Y_WORKSPACE_EXTENSION_M if profile in _POSITIVE_Y_EXTENSION_PROFILES else 0.0


def _symmetric_workspace_extension_xyz_m(profile: str) -> tuple[float, float, float]:
    return (0.0, 0.0, 0.0)


def _workspace_translation_xyz_m(profile: str) -> tuple[float, float, float]:
    return (0.0, 0.0, 0.0)


def _startup_centered_workspace_half_extent_xyz_m(profile: str) -> tuple[float, float, float] | None:
    if profile in {
        "all-objects-to-basket-keypad",
        SEQUENTIAL_PLACEMENT_PROFILE,
        *QUANTITY_PLACEMENT_PROFILES,
        *COLOR_GRASP_PROFILES,
        MEMORY_COLOR_BUTTON_PROFILE,
        WET_DRY_SPONGE_TWO_PLATES_PROFILE,
    }:
        return ALL_OBJECTS_STARTUP_CENTERED_WORKSPACE_HALF_EXTENT_XYZ_M
    return None


def _startup_centered_workspace_upper_extension_xyz_m(profile: str) -> tuple[float, float, float]:
    if profile in {
        "all-objects-to-basket-keypad",
        SEQUENTIAL_PLACEMENT_PROFILE,
        *QUANTITY_PLACEMENT_PROFILES,
        *COLOR_GRASP_PROFILES,
        MEMORY_COLOR_BUTTON_PROFILE,
        WET_DRY_SPONGE_TWO_PLATES_PROFILE,
    }:
        return ALL_OBJECTS_STARTUP_CENTERED_WORKSPACE_UPPER_EXTENSION_XYZ_M
    return (0.0, 0.0, 0.0)


def _startup_centered_workspace_absolute_lower_z_m(profile: str) -> float | None:
    return None


def _episode_control_settings(args: FourBallsCollectionArgs) -> dict[str, bool]:
    settings = {
        "episode_gated_teleop": args.episode_gated_teleop,
        "capture_startup_pose_as_initial": args.capture_startup_pose_as_initial,
        "reset_on_startup": bool(args.return_tcp_pose),
        "auto_reset_after_episode_end": args.auto_reset_after_episode_end,
    }
    return {key: value for key, value in settings.items() if value}


def _effective_workspace_bounds(
    bounds: Any | None,
    *,
    positive_y_extension_m: float,
    symmetric_extension_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    translation_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[tuple[float, ...] | None, tuple[float, ...] | None]:
    if bounds is None:
        return None, None
    lower = tuple(
        float(value) - float(extension) + float(translation)
        for value, extension, translation in zip(
            bounds.action_lower_xyz,
            symmetric_extension_xyz_m,
            translation_xyz_m,
            strict=True,
        )
    )
    upper_values = [
        float(value) + float(extension) + float(translation)
        for value, extension, translation in zip(
            bounds.action_upper_xyz,
            symmetric_extension_xyz_m,
            translation_xyz_m,
            strict=True,
        )
    ]
    upper_values[1] += positive_y_extension_m
    return lower, tuple(upper_values)


def _workspace_bounds_for_profile(
    profile: str,
    bounds: Any | None,
) -> tuple[tuple[float, ...] | None, tuple[float, ...] | None]:
    if _startup_centered_workspace_half_extent_xyz_m(profile) is not None:
        return None, None
    return _effective_workspace_bounds(
        bounds,
        positive_y_extension_m=_positive_y_workspace_extension_m(profile),
        symmetric_extension_xyz_m=_symmetric_workspace_extension_xyz_m(profile),
        translation_xyz_m=_workspace_translation_xyz_m(profile),
    )


def task_for_episode(args: FourBallsCollectionArgs, episode_index: int) -> str:
    if not 0 <= episode_index < args.target_total_episodes:
        raise ValueError(f"episode index must be in [0, {args.target_total_episodes - 1}], got {episode_index}")
    if args.profile == SEQUENTIAL_PLACEMENT_PROFILE:
        return args.task_prompts[0 if episode_index < SEQUENTIAL_PLACEMENT_EPISODES_PER_TASK else 1]
    return args.task


def start_speech_for_episode(args: FourBallsCollectionArgs, episode_index: int) -> str:
    if not 0 <= episode_index < args.target_total_episodes:
        raise ValueError(f"episode index must be in [0, {args.target_total_episodes - 1}], got {episode_index}")
    if args.profile == SEQUENTIAL_PLACEMENT_PROFILE:
        return args.start_speeches[0 if episode_index < SEQUENTIAL_PLACEMENT_EPISODES_PER_TASK else 1]
    return args.start_speech


def _manifest_payload(args: FourBallsCollectionArgs, bounds: Any | None) -> dict[str, Any]:
    positive_y_extension_m = _positive_y_workspace_extension_m(args.profile)
    symmetric_extension_xyz_m = _symmetric_workspace_extension_xyz_m(args.profile)
    translation_xyz_m = _workspace_translation_xyz_m(args.profile)
    startup_workspace_half_extent = _startup_centered_workspace_half_extent_xyz_m(args.profile)
    startup_workspace_upper_extension = _startup_centered_workspace_upper_extension_xyz_m(args.profile)
    startup_workspace_absolute_lower_z = _startup_centered_workspace_absolute_lower_z_m(args.profile)
    mappings = {
        "keyboard": {"s": "start", "e": "end_and_save", "d": "discard", "h": "return_home", "q": "quit"},
        "keypad": {
            "s": "start",
            "e": "end_and_save",
            "d": "discard",
            "h": "return_home",
            "q": "quit",
            "i": "DAgger_takeover",
        },
        "gamepad": {"B": "start", "Y": "end_and_save", "X": "discard", "Home": "return_home", "Back": "quit"},
    }
    payload = {
        "schema_version": 1,
        "method": "gello-demonstration",
        "recording_contract": "rate-limited-servoj-with-fk-tcp-label-v1",
        "task": args.task,
        "target_total_episodes": args.target_total_episodes,
        "fps": args.fps,
        "control_hz": args.control_hz,
        "robot_host": args.robot_host,
        "gripper_ip": args.gripper_ip,
        "binary_gripper": args.binary_gripper,
        "joint_mapping_mode": args.joint_mapping_mode,
        "gripper_binary_threshold_open_fraction": 0.5 if args.binary_gripper else None,
        "gello_torque_required": "disabled",
        "initial_joint_delta_limit_rad": 0.50,
        "max_joint_speed_rad_s": 0.40,
        "reset_before_episode": False,
        "function_controls": {
            "device": args.controls,
            **({"device_path": args.keypad_device} if args.controls == "keypad" else {}),
            "mapping": mappings[args.controls],
        },
        "safety_stats_path": None if args.safety_stats_path is None else str(args.safety_stats_path.resolve()),
        "safety_stat": args.safety_stat,
        "tcp_safety_bounds": None if bounds is None else json.loads(json.dumps(asdict(bounds))),
        "workspace_bound_adjustment": {
            "axis": "y",
            "side": "upper",
            "extension_m": positive_y_extension_m,
            **(
                {"symmetric_extension_xyz_m": list(symmetric_extension_xyz_m)}
                if any(symmetric_extension_xyz_m)
                else {}
            ),
            **({"translation_xyz_m": list(translation_xyz_m)} if any(translation_xyz_m) else {}),
            **(
                {
                    "mode": "startup_tcp_centered_box",
                    "half_extent_xyz_m": list(startup_workspace_half_extent),
                    "upper_extension_xyz_m": list(startup_workspace_upper_extension),
                    **(
                        {"absolute_lower_z_m": startup_workspace_absolute_lower_z}
                        if startup_workspace_absolute_lower_z is not None
                        else {}
                    ),
                }
                if startup_workspace_half_extent is not None
                else {}
            ),
        },
        "alignment_validation": {
            "max_camera_lag_ms": args.max_camera_lag_ms,
            "max_action_lag_ms": args.max_action_lag_ms,
            "max_dropped_camera_lag": args.max_dropped_camera_lag,
            "max_dropped_camera_fraction": args.max_dropped_camera_fraction,
            "max_dropped_action_lag": args.max_dropped_action_lag,
            "max_dropped_action_fraction": args.max_dropped_action_fraction,
        },
        "cameras": {
            "third": args.third_camera_serial,
            "wrist": args.wrist_camera_serial,
            **dict(GELLO_ADDITIONAL_CAMERAS),
        },
        "gripper_semantics": "dataset 0=open, 1=closed; hardware 0=closed, 1=open",
    }
    if args.profile == SEQUENTIAL_PLACEMENT_PROFILE:
        payload["tasks"] = list(args.task_prompts)
        payload["task_schedule"] = [
            {
                "task": args.task_prompts[0],
                "first_episode": 0,
                "last_episode": SEQUENTIAL_PLACEMENT_EPISODES_PER_TASK - 1,
                "episode_count": SEQUENTIAL_PLACEMENT_EPISODES_PER_TASK,
            },
            {
                "task": args.task_prompts[1],
                "first_episode": SEQUENTIAL_PLACEMENT_EPISODES_PER_TASK,
                "last_episode": 2 * SEQUENTIAL_PLACEMENT_EPISODES_PER_TASK - 1,
                "episode_count": SEQUENTIAL_PLACEMENT_EPISODES_PER_TASK,
            },
        ]
    return payload


def _validate_resume_manifest(
    args: FourBallsCollectionArgs,
    expected: dict[str, Any],
    existing_episodes: int,
) -> None:
    if not args.resume:
        return
    manifest_path = args.root / "meta" / args.manifest_name
    if existing_episodes > 0 and not manifest_path.is_file():
        raise FileNotFoundError(f"cannot resume non-empty four-balls dataset without {manifest_path}")
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        mismatches = {key: (existing.get(key), value) for key, value in expected.items() if existing.get(key) != value}
        migrated_fields: dict[str, Any] = {}
        # Datasets recorded before lag-tolerance metadata was introduced have no
        # alignment_validation field. Preserve that one-way compatibility, but
        # keep validating the field strictly whenever the manifest declares it.
        if "alignment_validation" not in existing:
            mismatches.pop("alignment_validation", None)
        elif "alignment_validation" in mismatches and _is_alignment_tolerance_relaxation(
            existing["alignment_validation"],
            expected["alignment_validation"],
        ):
            mismatches.pop("alignment_validation")
            migrated_fields["alignment_validation"] = expected["alignment_validation"]
        if "workspace_bound_adjustment" in mismatches and _is_safe_workspace_adjustment(
            existing.get("workspace_bound_adjustment"),
            expected["workspace_bound_adjustment"],
        ):
            mismatches.pop("workspace_bound_adjustment")
            migrated_fields["workspace_bound_adjustment"] = expected["workspace_bound_adjustment"]
        if mismatches:
            raise ValueError(f"four-balls resume manifest mismatch: {mismatches}")
        if args.execute and migrated_fields:
            migrated = {**existing, **migrated_fields}
            temporary = manifest_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(migrated, indent=2, sort_keys=True), encoding="utf-8")
            temporary.replace(manifest_path)
            print(f"Updated dataset manifest with safe tolerance relaxations: {migrated_fields}", flush=True)


def _is_alignment_tolerance_relaxation(existing: Any, expected: Any) -> bool:
    if not isinstance(existing, dict) or not isinstance(expected, dict):
        return False
    fixed_keys = {"max_camera_lag_ms", "max_action_lag_ms"}
    tolerance_keys = {
        "max_dropped_camera_lag",
        "max_dropped_camera_fraction",
        "max_dropped_action_lag",
        "max_dropped_action_fraction",
    }
    required = fixed_keys | tolerance_keys
    if set(existing) != required or set(expected) != required:
        return False
    if any(existing[key] != expected[key] for key in fixed_keys):
        return False
    try:
        return all(float(expected[key]) >= float(existing[key]) for key in tolerance_keys)
    except (TypeError, ValueError):
        return False


def _is_safe_workspace_adjustment(existing: Any, expected: Any) -> bool:
    if not isinstance(existing, dict) or not isinstance(expected, dict):
        return False
    old = dict(existing)
    new = dict(expected)
    old_extension = old.pop("upper_extension_xyz_m", [0.0, 0.0, 0.0])
    new_extension = new.pop("upper_extension_xyz_m", [0.0, 0.0, 0.0])
    old_lower_z = old.pop("absolute_lower_z_m", None)
    new_lower_z = new.pop("absolute_lower_z_m", None)
    if old != new:
        return False
    if not isinstance(old_extension, list) or not isinstance(new_extension, list):
        return False
    if len(old_extension) != 3 or len(new_extension) != 3:
        return False
    try:
        upper_is_relaxed = all(
            float(new_value) >= float(old_value)
            for old_value, new_value in zip(old_extension, new_extension, strict=True)
        )
        lower_is_safe = new_lower_z is None or (
            old_lower_z is None or float(new_lower_z) >= float(old_lower_z)
        )
        return upper_is_relaxed and lower_is_safe
    except (TypeError, ValueError):
        return False


def _write_manifest(root: Path, manifest_name: str, payload: dict[str, Any]) -> Path:
    path = root / "meta" / manifest_name
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    body = dict(payload)
    body["created_at_utc"] = datetime.now(UTC).isoformat()
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
    temp.replace(path)
    return path


def _write_quantity_instruction(args: FourBallsCollectionArgs) -> Path | None:
    """Write a human-readable batch contract beside each T08 dataset."""
    quantity = QUANTITY_PLACEMENT_PROFILES.get(args.profile)
    if quantity is None:
        return None
    task_id, ball_count = quantity
    noun = "ball" if ball_count == 1 else "balls"
    body = (
        f"task_id={task_id}\n"
        f"instruction={args.task}\n"
        "scene=Six identical balls and one transparent box.\n"
        f"expected_action=Place exactly {ball_count} {noun} in the transparent box.\n"
        f"expected_valid_episodes={args.target_total_episodes}\n"
        "audio_recording=false\n"
    )
    path = args.root / "INSTRUCTION.txt"
    if path.is_file():
        existing = path.read_text(encoding="utf-8")
        if existing != body:
            raise ValueError(f"quantity instruction contract mismatch: {path}")
        return path
    temporary = path.with_suffix(".tmp")
    temporary.write_text(body, encoding="utf-8")
    temporary.replace(path)
    return path


def _write_color_grasp_instruction(args: FourBallsCollectionArgs) -> Path | None:
    """Write the fixed T02 instruction and scene contract beside its dataset."""
    color_grasp = COLOR_GRASP_PROFILES.get(args.profile)
    if color_grasp is None:
        return None
    task_id, scene = color_grasp
    body = (
        f"task_id={task_id}\n"
        f"instruction={args.task}\n"
        f"scene={scene}\n"
        f"expected_valid_episodes={args.target_total_episodes}\n"
        "audio_recording=false\n"
    )
    path = args.root / "INSTRUCTION.txt"
    if path.is_file():
        existing = path.read_text(encoding="utf-8")
        if existing != body:
            raise ValueError(f"color grasp instruction contract mismatch: {path}")
        return path
    temporary = path.with_suffix(".tmp")
    temporary.write_text(body, encoding="utf-8")
    temporary.replace(path)
    return path


def _write_memory_color_button_instruction(args: FourBallsCollectionArgs) -> Path | None:
    """Write the fixed pure-visual memory contract beside the S2 dataset."""
    if args.profile != MEMORY_COLOR_BUTTON_PROFILE:
        return None
    body = (
        "task_id=S2\n"
        f"instruction={args.task}\n"
        "scene=One randomly colored block, one opaque feed box, and one button for each possible block color.\n"
        "memory_requirement=Remember the block's initial color after it disappears inside the opaque box.\n"
        "memory_type=pure_visual\n"
        f"expected_valid_episodes={args.target_total_episodes}\n"
        "audio_recording=false\n"
    )
    path = args.root / "INSTRUCTION.txt"
    if path.is_file():
        existing = path.read_text(encoding="utf-8")
        if existing != body:
            raise ValueError(f"memory color-button instruction contract mismatch: {path}")
        return path
    temporary = path.with_suffix(".tmp")
    temporary.write_text(body, encoding="utf-8")
    temporary.replace(path)
    return path


def _write_wet_dry_sponge_instruction(args: FourBallsCollectionArgs) -> Path | None:
    """Write the fixed wet-then-dry wiping sequence beside the dataset."""
    if args.profile != WET_DRY_SPONGE_TWO_PLATES_PROFILE:
        return None
    body = (
        "task_id=wet-dry-sponge-two-plates\n"
        f"instruction={args.task}\n"
        "initial_state=Wet and dry sponges are in their trays; gripper is empty; robot is at the waiting pose.\n"
        "step_1=Pick up the wet sponge; wipe plate A; then wipe plate B.\n"
        "step_2=Return the wet sponge to its original tray; release it; return to the waiting pose.\n"
        "step_3=Pick up the dry sponge; wipe plate A; then wipe plate B.\n"
        "step_4=Return the dry sponge to its original tray; release it; return to the waiting pose.\n"
        "step_5=Press keypad E once to end and save the valid episode.\n"
        f"expected_valid_episodes={args.target_total_episodes}\n"
        "audio_recording=false\n"
    )
    path = args.root / "INSTRUCTION.txt"
    if path.is_file():
        existing = path.read_text(encoding="utf-8")
        if existing != body:
            raise ValueError(f"wet/dry sponge instruction contract mismatch: {path}")
        return path
    temporary = path.with_suffix(".tmp")
    temporary.write_text(body, encoding="utf-8")
    temporary.replace(path)
    return path


def run_collection(args: FourBallsCollectionArgs) -> dict[str, Any]:
    existing_episodes = _validate_args(args)
    remaining_episodes = args.target_total_episodes - existing_episodes
    prepare_lerobot_checkout(args.lerobot_root)
    bounds = None
    if args.safety_stats_path is not None:
        bounds = load_dataset_tcp_safety_bounds(args.safety_stats_path, stat=args.safety_stat)
    manifest = _manifest_payload(args, bounds)
    _validate_resume_manifest(args, manifest, existing_episodes)

    if not args.execute or remaining_episodes == 0:
        return {
            "mode": "complete" if remaining_episodes == 0 else "preflight_only",
            "execute": False,
            "dataset_root": str(args.root),
            "repo_id": args.repo_id,
            "task": args.task,
            "controls": args.controls,
            "keypad_device": args.keypad_device,
            "binary_gripper": args.binary_gripper,
            "joint_mapping_mode": args.joint_mapping_mode,
            "target_total_episodes": args.target_total_episodes,
            "existing_episodes": existing_episodes,
            "remaining_episodes": remaining_episodes,
            "message": (
                f"Dataset already contains all {args.target_total_episodes} episodes."
                if remaining_episodes == 0
                else "No hardware was connected and no dataset files were created. Pass --execute to collect."
            ),
        }

    # A manifest-only or zero-episode directory is recreated instead of using
    # LeRobot's resume path, which expects finalized episode metadata.
    resume_dataset = args.resume and existing_episodes > 0
    collection_args = _collection_args(args, remaining_episodes, resume_dataset=resume_dataset)
    symbols = import_lerobot_recording_symbols()
    cfg = build_record_config(collection_args, symbols)
    if args.controls == "keypad" and args.profile not in SILENT_PROFILES:
        cfg.play_sounds = True
        cfg.voice_language = "cmn"
    elif args.profile in SILENT_PROFILES:
        cfg.play_sounds = False
    cfg.robot.host = args.robot_host
    cfg.robot.gripper_ip = args.gripper_ip
    cfg.robot.gripper_max_width = 100.0
    cfg.robot.gripper_max_force = 20.0
    cfg.robot.control_freq = args.control_hz
    if args.return_tcp_pose:
        cfg.robot.initial_pose = list(args.return_tcp_pose)
    cfg.robot.cameras["third"].serial_number_or_name = args.third_camera_serial
    cfg.robot.cameras["wrist"].serial_number_or_name = args.wrist_camera_serial
    settings = build_pure_record_settings(collection_args)
    settings["monitor"]["target_total_episodes"] = args.target_total_episodes
    alignment = dict(settings["alignment"])
    alignment["reset_before_episode"] = False
    alignment.update(_episode_control_settings(args))
    if args.profile == YELLOW_CYLINDER_ONE_ROUND_PROFILE:
        cfg.dataset.encoder_threads = 2
        cfg.dataset.num_image_writer_threads_per_camera = 1
        alignment["wait_for_save_before_recording"] = True
    alignment["max_dropped_camera_lag"] = args.max_dropped_camera_lag
    alignment["max_dropped_camera_fraction"] = args.max_dropped_camera_fraction
    alignment["max_dropped_action_lag"] = args.max_dropped_action_lag
    alignment["max_dropped_action_fraction"] = args.max_dropped_action_fraction
    lower, upper = _workspace_bounds_for_profile(args.profile, bounds)
    startup_workspace_half_extent = _startup_centered_workspace_half_extent_xyz_m(args.profile)
    startup_workspace_upper_extension = _startup_centered_workspace_upper_extension_xyz_m(args.profile)
    startup_workspace_absolute_lower_z = _startup_centered_workspace_absolute_lower_z_m(args.profile)

    _write_manifest(args.root, args.manifest_name, manifest)
    _write_quantity_instruction(args)
    _write_color_grasp_instruction(args)
    _write_memory_color_button_instruction(args)
    _write_wet_dry_sponge_instruction(args)
    record_aligned_gamepad_v3(
        cfg,
        alignment,
        settings["monitor"],
        teleop_factory=lambda robot: SafeUr10GelloTeleop(
            robot,
            control_hz=args.control_hz,
            workspace_lower_xyz=lower,
            workspace_upper_xyz=upper,
            workspace_half_extent_xyz=startup_workspace_half_extent,
            workspace_upper_extension_xyz=startup_workspace_upper_extension,
            workspace_absolute_lower_z=startup_workspace_absolute_lower_z,
            key_reader=make_control_reader(args.controls, args.keypad_device),
            binary_gripper=args.binary_gripper,
            joint_mapping_mode=args.joint_mapping_mode,
        ),
        episode_task_provider=lambda episode_index: task_for_episode(args, episode_index),
        episode_start_speech_provider=(
            None
            if args.profile in SILENT_PROFILES
            else lambda episode_index: start_speech_for_episode(args, episode_index)
        ),
    )
    summary = validate_lerobot_v3_dataset(args.root, expected_fps=args.fps, allow_empty=True)
    write_official_gripper_metadata(args.root, source="collect_ur10_gello_four_balls.py")
    return {
        **summary,
        "mode": "executed",
        "execute": True,
        "task": args.task,
        "controls": args.controls,
        "keypad_device": args.keypad_device,
        "binary_gripper": args.binary_gripper,
        "joint_mapping_mode": args.joint_mapping_mode,
        "target_total_episodes": args.target_total_episodes,
    }


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, force=True)
    summary = run_collection(parse_args(argv))
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
