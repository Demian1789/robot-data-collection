#!/usr/bin/env python3
"""Collect a balanced 110-episode UR10 GELLO dataset with a USB keypad."""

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


PROFILE_NAME = "balanced-keypad"
MANIFEST_NAME = "gello_balanced_keypad_manifest.json"
ALL_OBJECTS_EPISODES = 30
PREVIOUS_INDIVIDUAL_ROUNDS = 6
ADDITIONAL_INDIVIDUAL_ROUNDS = 10
EPISODES_PER_INDIVIDUAL_TASK = PREVIOUS_INDIVIDUAL_ROUNDS + ADDITIONAL_INDIVIDUAL_ROUNDS
ALL_OBJECTS_TASK = "Pick up all objects on the table and place them into the basket."
INDIVIDUAL_TASKS = (
    ("apple", "Apple", "Pick up the apple and place it into the basket."),
    ("persimmon", "Persimmon", "Pick up the persimmon and place it into the basket."),
    ("banana", "Banana", "Pick up the banana and place it into the basket."),
    ("yellow_cylinder", "Yellow cylinder", "Pick up the yellow cylinder and place it into the basket."),
    ("ball_of_yarn", "Ball of yarn", "Pick up the ball of yarn and place it into the basket."),
)
CHINESE_OBJECT_NAMES = {
    "all_objects": "全部物体",
    "apple": "苹果",
    "persimmon": "柿子",
    "banana": "香蕉",
    "yellow_cylinder": "黄色圆柱体",
    "ball_of_yarn": "毛线球",
}
INDIVIDUAL_EPISODES = len(INDIVIDUAL_TASKS) * EPISODES_PER_INDIVIDUAL_TASK
TOTAL_EPISODES = ALL_OBJECTS_EPISODES + INDIVIDUAL_EPISODES
PREVIOUS_TOTAL_EPISODES = ALL_OBJECTS_EPISODES + len(INDIVIDUAL_TASKS) * PREVIOUS_INDIVIDUAL_ROUNDS
ADDITIONAL_INDIVIDUAL_EPISODES = len(INDIVIDUAL_TASKS) * ADDITIONAL_INDIVIDUAL_ROUNDS
WORKSPACE_BOUND_EXTENSION_M = 0.30
GELLO_ADDITIONAL_CAMERAS = (
    ("side_left", "152122078389"),
    ("side_right", "261222076549"),
)


@dataclass(frozen=True)
class BalancedKeypadCollectionArgs:
    profile: str
    config_path: Path
    task_prompts: tuple[str, ...]
    start_speech: tuple[str, ...]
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


def _args_from_config(config_path: Path, *, resume: bool, execute: bool) -> BalancedKeypadCollectionArgs:
    profile = load_collection_profile(config_path)
    collector = profile.collector
    if collector.collector_script.resolve() != Path(__file__).resolve():
        raise ValueError(
            f"collection profile {profile.config_path} selects {collector.collector_script}, not {Path(__file__).resolve()}"
        )
    if collector.profile != PROFILE_NAME:
        raise ValueError(f"the balanced collector requires profile {PROFILE_NAME!r}, got {collector.profile!r}")
    if collector.manifest_name != MANIFEST_NAME:
        raise ValueError(f"the balanced collector requires manifest {MANIFEST_NAME!r}, got {collector.manifest_name!r}")
    expected_prompts = (ALL_OBJECTS_TASK, *(task[2] for task in INDIVIDUAL_TASKS))
    expected_speech = (
        f"{CHINESE_OBJECT_NAMES['all_objects']}录制开始",
        *(f"{CHINESE_OBJECT_NAMES[object_id]}录制开始" for object_id, _name, _task in INDIVIDUAL_TASKS),
    )
    if collector.task_prompts != expected_prompts or collector.start_speech != expected_speech:
        raise ValueError("the balanced profile task schedule does not match this collector implementation")
    if collector.target_total_episodes != TOTAL_EPISODES:
        raise ValueError(
            f"the balanced collector requires {TOTAL_EPISODES} episodes, got {collector.target_total_episodes}"
        )
    return BalancedKeypadCollectionArgs(
        profile=collector.profile,
        config_path=profile.config_path,
        task_prompts=collector.task_prompts,
        start_speech=collector.start_speech,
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


def parse_args(argv: Sequence[str] | None = None) -> BalancedKeypadCollectionArgs:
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


def task_for_episode(args: BalancedKeypadCollectionArgs, episode_index: int) -> str:
    if not 0 <= episode_index < args.target_total_episodes:
        raise ValueError(f"episode index must be in [0, {args.target_total_episodes - 1}], got {episode_index}")
    if episode_index < ALL_OBJECTS_EPISODES:
        return args.task_prompts[0]
    individual_index = (episode_index - ALL_OBJECTS_EPISODES) % len(INDIVIDUAL_TASKS)
    return args.task_prompts[individual_index + 1]


def start_speech_for_episode(args: BalancedKeypadCollectionArgs, episode_index: int) -> str:
    if not 0 <= episode_index < args.target_total_episodes:
        raise ValueError(f"episode index must be in [0, {args.target_total_episodes - 1}], got {episode_index}")
    if episode_index < ALL_OBJECTS_EPISODES:
        return args.start_speech[0]
    individual_index = (episode_index - ALL_OBJECTS_EPISODES) % len(INDIVIDUAL_TASKS)
    return args.start_speech[individual_index + 1]


def _schedule(
    args: BalancedKeypadCollectionArgs,
    episodes_per_individual_task: int = EPISODES_PER_INDIVIDUAL_TASK,
) -> list[dict[str, Any]]:
    schedule = [
        {
            "category": "all_objects",
            "object_id": "all_objects",
            "display_name": "All objects",
            "task": args.task_prompts[0],
            "first_episode": 0,
            "last_episode": ALL_OBJECTS_EPISODES - 1,
            "episode_count": ALL_OBJECTS_EPISODES,
        }
    ]
    for task_offset, (object_id, display_name, _task) in enumerate(INDIVIDUAL_TASKS):
        episode_indices = [
            ALL_OBJECTS_EPISODES + task_offset + round_index * len(INDIVIDUAL_TASKS)
            for round_index in range(episodes_per_individual_task)
        ]
        schedule.append(
            {
                "category": "individual_object",
                "object_id": object_id,
                "display_name": display_name,
                "task": args.task_prompts[task_offset + 1],
                "first_episode": episode_indices[0],
                "last_episode": episode_indices[-1],
                "episode_indices": episode_indices,
                "episode_count": episodes_per_individual_task,
            }
        )
    return schedule


def _legacy_contiguous_schedule(args: BalancedKeypadCollectionArgs) -> list[dict[str, Any]]:
    schedule = [_schedule(args, PREVIOUS_INDIVIDUAL_ROUNDS)[0]]
    for task_offset, (object_id, display_name, _task) in enumerate(INDIVIDUAL_TASKS):
        first_episode = ALL_OBJECTS_EPISODES + task_offset * PREVIOUS_INDIVIDUAL_ROUNDS
        schedule.append(
            {
                "category": "individual_object",
                "object_id": object_id,
                "display_name": display_name,
                "task": args.task_prompts[task_offset + 1],
                "first_episode": first_episode,
                "last_episode": first_episode + PREVIOUS_INDIVIDUAL_ROUNDS - 1,
                "episode_count": PREVIOUS_INDIVIDUAL_ROUNDS,
            }
        )
    return schedule


def _existing_episode_count(root: Path) -> int:
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        return 0
    count = int(json.loads(info_path.read_text(encoding="utf-8")).get("total_episodes", 0))
    if not 0 <= count <= TOTAL_EPISODES:
        raise ValueError(f"dataset contains {count} episodes; expected at most {TOTAL_EPISODES}")
    return count


def _validate_args(args: BalancedKeypadCollectionArgs) -> int:
    if args.fps != 15:
        raise ValueError("GELLO collection must stay at 15 Hz to match the training data")
    if args.control_hz < args.fps:
        raise ValueError("control_hz must be at least the dataset fps")
    if not 1 <= args.monitor_port <= 65535:
        raise ValueError("monitor_port must be between 1 and 65535")
    if args.target_total_episodes != TOTAL_EPISODES:
        raise ValueError(f"balanced collection must contain exactly {TOTAL_EPISODES} episodes")
    if args.binary_gripper or args.gripper_command_mode != "continuous_gello_open_fraction":
        raise ValueError("balanced collection requires continuous GELLO gripper commands")
    if args.controls != "keypad":
        raise ValueError("balanced collection requires keypad controls")
    if args.keypad_device is None or not args.keypad_device.strip():
        raise ValueError("keypad_device must not be empty when keypad controls are selected")
    if args.execute and not Path(args.keypad_device).exists():
        raise FileNotFoundError(f"keypad input device not found: {args.keypad_device}")
    if args.resume and not args.root.is_dir():
        raise FileNotFoundError(f"cannot resume missing dataset root: {args.root}")
    if not args.resume and args.root.exists() and any(args.root.iterdir()):
        raise FileExistsError(f"dataset root already exists: {args.root}; pass --resume or choose another root")
    return _existing_episode_count(args.root) if args.resume else 0


def _collection_args(
    args: BalancedKeypadCollectionArgs,
    remaining_episodes: int,
    *,
    resume_dataset: bool,
) -> CollectionArgs:
    return CollectionArgs(
        root=args.root,
        repo_id=args.repo_id,
        task=args.task_prompts[0],
        num_episodes=remaining_episodes,
        fps=args.fps,
        episode_time_s=args.episode_time_s,
        lerobot_root=args.lerobot_root,
        resume=resume_dataset,
        overwrite=False,
        display_data=False,
        play_sounds=args.controls == "keypad",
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


def _effective_workspace_bounds(
    bounds: Any | None,
) -> tuple[tuple[float, ...] | None, tuple[float, ...] | None]:
    if bounds is None:
        return None, None
    lower = tuple(float(value) - WORKSPACE_BOUND_EXTENSION_M for value in bounds.action_lower_xyz)
    upper = tuple(float(value) + WORKSPACE_BOUND_EXTENSION_M for value in bounds.action_upper_xyz)
    return lower, upper


def _manifest_payload(args: BalancedKeypadCollectionArgs, bounds: Any | None) -> dict[str, Any]:
    return {
        "schema_version": 3,
        "method": "gello-balanced-multi-task-demonstration",
        "recording_contract": "rate-limited-servoj-with-fk-tcp-label-v1",
        "total_episodes": args.target_total_episodes,
        "all_objects_episodes": ALL_OBJECTS_EPISODES,
        "individual_episodes": INDIVIDUAL_EPISODES,
        "episodes_per_individual_task": EPISODES_PER_INDIVIDUAL_TASK,
        "previous_total_episodes": PREVIOUS_TOTAL_EPISODES,
        "additional_individual_episodes": ADDITIONAL_INDIVIDUAL_EPISODES,
        "additional_individual_rounds": ADDITIONAL_INDIVIDUAL_ROUNDS,
        "individual_recording_order": [task[0] for task in INDIVIDUAL_TASKS],
        "schedule": _schedule(args),
        "fps": args.fps,
        "control_hz": args.control_hz,
        "robot_host": args.robot_host,
        "gripper_ip": args.gripper_ip,
        "binary_gripper": args.binary_gripper,
        "gripper_command_mode": args.gripper_command_mode,
        "gello_torque_required": "disabled",
        "initial_joint_delta_limit_rad": 0.50,
        "max_joint_speed_rad_s": 0.40,
        "reset_before_episode": False,
        "function_controls": {
            "device": args.controls,
            "device_path": args.keypad_device,
            "mapping": {
                "s": "start",
                "e": "end_and_save",
                "d": "discard",
                "h": "return_home",
                "q": "quit",
                "i": "DAgger_takeover_reserved",
            },
        },
        "safety_stats_path": None if args.safety_stats_path is None else str(args.safety_stats_path.resolve()),
        "safety_stat": args.safety_stat,
        "tcp_safety_bounds": None if bounds is None else json.loads(json.dumps(asdict(bounds))),
        "workspace_bound_adjustment": {
            "axes": ["x", "y", "z"],
            "lower_extension_m": WORKSPACE_BOUND_EXTENSION_M,
            "upper_extension_m": WORKSPACE_BOUND_EXTENSION_M,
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


def _previous_60_episode_manifest(
    args: BalancedKeypadCollectionArgs,
    expected: dict[str, Any],
) -> dict[str, Any]:
    previous = dict(expected)
    previous.update(
        {
            "schema_version": 2,
            "total_episodes": PREVIOUS_TOTAL_EPISODES,
            "individual_episodes": len(INDIVIDUAL_TASKS) * PREVIOUS_INDIVIDUAL_ROUNDS,
            "episodes_per_individual_task": PREVIOUS_INDIVIDUAL_ROUNDS,
            "schedule": _schedule(args, PREVIOUS_INDIVIDUAL_ROUNDS),
        }
    )
    for key in (
        "previous_total_episodes",
        "additional_individual_episodes",
        "additional_individual_rounds",
        "binary_gripper",
        "gripper_command_mode",
    ):
        previous.pop(key)
    return previous


def _validate_resume_manifest(
    args: BalancedKeypadCollectionArgs,
    expected: dict[str, Any],
    existing_episodes: int,
) -> None:
    if not args.resume:
        return
    manifest_path = args.root / "meta" / args.manifest_name
    if existing_episodes > 0 and not manifest_path.is_file():
        raise FileNotFoundError(f"cannot resume non-empty balanced dataset without {manifest_path}")
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))

        def matches(candidate: dict[str, Any]) -> bool:
            return all(
                existing.get(key) == value or (key == "alignment_validation" and key not in existing)
                for key, value in candidate.items()
            )

        mismatches = {
            key: (existing.get(key), value)
            for key, value in expected.items()
            if existing.get(key) != value and not (key == "alignment_validation" and key not in existing)
        }
        if not mismatches:
            return
        previous_expected = _previous_60_episode_manifest(args, expected)
        if existing_episodes <= PREVIOUS_TOTAL_EPISODES and matches(previous_expected):
            logging.info("Accepted completed 60-episode manifest; it will be extended to 110 episodes.")
            return
        legacy_expected = dict(previous_expected)
        legacy_expected["schema_version"] = 1
        legacy_expected["schedule"] = _legacy_contiguous_schedule(args)
        legacy_expected.pop("individual_recording_order")
        if existing_episodes <= ALL_OBJECTS_EPISODES and matches(legacy_expected):
            logging.info("Accepted legacy contiguous schedule manifest; it will be upgraded before collection.")
            return
        raise ValueError(f"balanced keypad resume manifest mismatch: {mismatches}")


def _write_manifest(root: Path, manifest_name: str, payload: dict[str, Any]) -> Path:
    path = root / "meta" / manifest_name
    body = dict(payload)
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if all(existing.get(key) == value for key, value in payload.items()):
            return path
        body["created_at_utc"] = existing.get("created_at_utc", datetime.now(UTC).isoformat())
        logging.info("Updating balanced keypad manifest to schema %s.", payload["schema_version"])
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        body["created_at_utc"] = datetime.now(UTC).isoformat()
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
    temp.replace(path)
    return path


def run_collection(args: BalancedKeypadCollectionArgs) -> dict[str, Any]:
    existing_episodes = _validate_args(args)
    remaining_episodes = args.target_total_episodes - existing_episodes
    prepare_lerobot_checkout(args.lerobot_root)
    bounds = None
    if args.safety_stats_path is not None:
        bounds = load_dataset_tcp_safety_bounds(args.safety_stats_path, stat=args.safety_stat)
    manifest = _manifest_payload(args, bounds)
    _validate_resume_manifest(args, manifest, existing_episodes)
    next_task = None if remaining_episodes == 0 else task_for_episode(args, existing_episodes)

    if not args.execute or remaining_episodes == 0:
        return {
            "mode": "complete" if remaining_episodes == 0 else "preflight_only",
            "execute": False,
            "dataset_root": str(args.root),
            "repo_id": args.repo_id,
            "controls": args.controls,
            "keypad_device": args.keypad_device,
            "target_total_episodes": args.target_total_episodes,
            "existing_episodes": existing_episodes,
            "remaining_episodes": remaining_episodes,
            "next_episode": None if remaining_episodes == 0 else existing_episodes,
            "next_task": next_task,
            "schedule": _schedule(args),
            "message": (
                "Dataset already contains all 110 episodes."
                if remaining_episodes == 0
                else "Preflight complete; no hardware was connected. Pass --execute to collect."
            ),
        }

    resume_dataset = args.resume and existing_episodes > 0
    collection_args = _collection_args(args, remaining_episodes, resume_dataset=resume_dataset)
    symbols = import_lerobot_recording_symbols()
    cfg = build_record_config(collection_args, symbols)
    if args.controls == "keypad":
        cfg.play_sounds = True
        cfg.voice_language = "cmn"
    cfg.robot.host = args.robot_host
    cfg.robot.gripper_ip = args.gripper_ip
    cfg.robot.gripper_max_width = 100.0
    cfg.robot.gripper_max_force = 20.0
    cfg.robot.control_freq = args.control_hz
    cfg.robot.cameras["third"].serial_number_or_name = args.third_camera_serial
    cfg.robot.cameras["wrist"].serial_number_or_name = args.wrist_camera_serial
    settings = build_pure_record_settings(collection_args)
    alignment = dict(settings["alignment"])
    alignment["reset_before_episode"] = False
    alignment["max_dropped_camera_lag"] = args.max_dropped_camera_lag
    alignment["max_dropped_camera_fraction"] = args.max_dropped_camera_fraction
    alignment["max_dropped_action_lag"] = args.max_dropped_action_lag
    alignment["max_dropped_action_fraction"] = args.max_dropped_action_fraction
    monitor = dict(settings["monitor"])
    monitor["target_total_episodes"] = args.target_total_episodes
    lower, upper = _effective_workspace_bounds(bounds)

    _write_manifest(args.root, args.manifest_name, manifest)
    record_aligned_gamepad_v3(
        cfg,
        alignment,
        monitor,
        teleop_factory=lambda robot: SafeUr10GelloTeleop(
            robot,
            control_hz=args.control_hz,
            workspace_lower_xyz=lower,
            workspace_upper_xyz=upper,
            key_reader=make_control_reader(args.controls, args.keypad_device),
            binary_gripper=args.binary_gripper,
        ),
        episode_task_provider=lambda episode_index: task_for_episode(args, episode_index),
        episode_start_speech_provider=lambda episode_index: start_speech_for_episode(args, episode_index),
    )
    summary = validate_lerobot_v3_dataset(args.root, expected_fps=args.fps, allow_empty=True)
    write_official_gripper_metadata(args.root, source="collect_ur10_gello_balanced_keypad.py")
    return {
        **summary,
        "mode": "executed",
        "execute": True,
        "controls": args.controls,
        "keypad_device": args.keypad_device,
        "target_total_episodes": args.target_total_episodes,
        "schedule": _schedule(args),
    }


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, force=True)
    summary = run_collection(parse_args(argv))
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
