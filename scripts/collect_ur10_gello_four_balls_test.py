#!/usr/bin/env python3
# ruff: noqa: SLF001

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import collect_ur10_gello_four_balls as collector

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FOUR_BALLS_CONFIG = PROJECT_ROOT / "config" / "data_collection" / "ur10-gello-four-balls-keypad.toml"
FOUR_BALLS_THEN_APPLE_CONFIG = (
    PROJECT_ROOT / "config" / "data_collection" / "ur10-gello-four-balls-then-apple-keypad.toml"
)
ALL_OBJECTS_CONFIG = PROJECT_ROOT / "config" / "data_collection" / "ur10-gello-all-objects-to-basket-keypad.toml"
YELLOW_CYLINDER_CONFIG = (
    PROJECT_ROOT / "config" / "data_collection" / "ur10-gello-yellow-cylinder-one-round-keypad.toml"
)
SEQUENTIAL_PLACEMENT_CONFIG = (
    PROJECT_ROOT / "config" / "data_collection" / "ur10-gello-sequential-placement-keypad.toml"
)
BALANCED_CONFIG = PROJECT_ROOT / "config" / "data_collection" / "ur10-gello-balanced-keypad.toml"


def _args(config: Path = FOUR_BALLS_CONFIG, *extra: str) -> collector.FourBallsCollectionArgs:
    return collector.parse_args(["--config", str(config), *extra])


def test_four_balls_profile_resolves_complete_collector_contract():
    args = _args()

    assert args.profile == "four-balls-keypad"
    assert args.task == "Put any four balls from the table into the basket."
    assert args.start_speech == "四球任务录制开始"
    assert args.target_total_episodes == 30
    assert args.root == Path(
        "/mnt/sda/syr/datasets/20260825-ur10-four-balls-to-basket-real-gello-binary-gripper-15hz-v2"
    )
    assert args.repo_id == "local/ur10-put-four-balls-in-basket-real-gello-keypad-15hz-v2"
    assert args.controls == "keypad"
    assert args.keypad_device == ("/dev/input/by-id/usb-STMicroelectronics_Keyboard_V71026_48F85F783838-event-kbd")
    assert args.binary_gripper is True
    assert args.gripper_command_mode == "binary_gello_open_fraction"
    assert args.manifest_name == "gello_four_balls_manifest.json"
    assert args.max_dropped_camera_lag == 0
    assert args.max_dropped_camera_fraction == 0.0
    assert args.max_dropped_action_lag == 0
    assert args.max_dropped_action_fraction == 0.0


def test_four_balls_then_apple_profile_resolves_complete_collector_contract():
    args = _args(FOUR_BALLS_THEN_APPLE_CONFIG)

    assert args.profile == "four-balls-then-apple-keypad"
    assert args.task == "Put any four balls from the table into the basket, then put the apple into the basket."
    assert args.start_speech == "四个球加苹果任务录制开始"
    assert args.target_total_episodes == 30
    assert args.root == Path("/mnt/sda/syr/datasets/20260826-ur10-four-balls-then-apple-to-basket-real-gello-15hz-v1")
    assert args.repo_id == "local/ur10-put-four-balls-then-apple-in-basket-real-gello-keypad-15hz-v1"
    assert args.controls == "keypad"
    assert args.binary_gripper is True
    assert args.manifest_name == "gello_four_balls_then_apple_keypad_manifest.json"
    assert args.max_dropped_camera_lag == 2
    assert args.max_dropped_camera_fraction == 0.005
    assert args.max_dropped_action_lag == 2
    assert args.max_dropped_action_fraction == 0.005


def test_sequential_placement_profile_switches_task_after_100_saved_episodes():
    args = _args(SEQUENTIAL_PLACEMENT_CONFIG)

    assert args.profile == "sequential-placement-keypad"
    assert args.target_total_episodes == 200
    assert collector.task_for_episode(args, 0) == (
        "First place the apple in the basket, then place the banana on the plate."
    )
    assert collector.task_for_episode(args, 99) == args.task_prompts[0]
    assert collector.task_for_episode(args, 100) == (
        "First place the banana on the plate, then place the apple in the basket."
    )
    assert collector.task_for_episode(args, 199) == args.task_prompts[1]
    assert collector.start_speech_for_episode(args, 99) == "苹果先录制开始"
    assert collector.start_speech_for_episode(args, 100) == "香蕉先录制开始"

    payload = collector._manifest_payload(args, None)
    assert payload["tasks"] == list(args.task_prompts)
    assert payload["task_schedule"][0]["episode_count"] == 100
    assert payload["task_schedule"][1]["first_episode"] == 100


def test_sequential_placement_profile_uses_startup_centered_workspace():
    profile = "sequential-placement-keypad"

    assert collector._startup_centered_workspace_half_extent_xyz_m(profile) == (0.60, 0.60, 0.30)
    assert collector._startup_centered_workspace_upper_extension_xyz_m(profile) == (0.0, 0.0, 0.10)
    assert collector._workspace_bounds_for_profile(profile, object()) == (None, None)


def test_resume_and_execute_permissions_are_cli_only():
    read_only = _args()
    executing = _args(FOUR_BALLS_CONFIG, "--resume", "--execute")

    assert read_only.resume is False
    assert read_only.execute is False
    assert executing.resume is True
    assert executing.execute is True


def test_collector_rejects_hyperparameter_cli_override():
    with pytest.raises(SystemExit):
        _args(FOUR_BALLS_CONFIG, "--root", "/tmp/not-configured")


def test_collector_rejects_profile_owned_by_balanced_implementation():
    with pytest.raises(ValueError, match="selects .*balanced_keypad"):
        _args(BALANCED_CONFIG)


def test_resume_records_only_remaining_episodes(tmp_path: Path):
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"total_episodes": 12}), encoding="utf-8")
    args = replace(_args(), root=root, resume=True)

    existing = collector._validate_args(args)
    record_args = collector._collection_args(
        args,
        args.target_total_episodes - existing,
        resume_dataset=existing > 0,
    )

    assert existing == 12
    assert record_args.num_episodes == 18
    assert record_args.task == args.task
    assert record_args.resume is True
    assert record_args.master_camera == args.master_camera
    assert record_args.follower_camera == args.follower_camera
    assert record_args.max_camera_lag_ms == args.max_camera_lag_ms
    assert record_args.max_action_lag_ms == args.max_action_lag_ms


def test_zero_episode_resume_uses_create_path(tmp_path: Path):
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"total_episodes": 0}), encoding="utf-8")
    args = replace(_args(), root=root, resume=True)

    existing = collector._validate_args(args)
    record_args = collector._collection_args(
        args,
        args.target_total_episodes,
        resume_dataset=existing > 0,
    )

    assert existing == 0
    assert record_args.resume is False


def test_existing_episode_count_rejects_more_than_profile_target(tmp_path: Path):
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"total_episodes": 31}), encoding="utf-8")

    with pytest.raises(ValueError, match="expected at most 30"):
        collector._existing_episode_count(root, 30)


def test_resume_manifest_rejects_changed_task(tmp_path: Path):
    args = _args()
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    manifest_path = root / "meta" / args.manifest_name
    manifest_path.write_text(json.dumps({"task": "Different task"}), encoding="utf-8")
    args = replace(args, root=root, resume=True)

    with pytest.raises(ValueError, match="resume manifest mismatch"):
        collector._validate_resume_manifest(args, {"task": args.task}, existing_episodes=1)


def test_resume_manifest_accepts_legacy_missing_alignment_validation_without_rewrite(tmp_path: Path):
    args = _args()
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    manifest_path = root / "meta" / args.manifest_name
    legacy = {"task": args.task, "fps": 15}
    original = json.dumps(legacy, indent=2)
    manifest_path.write_text(original, encoding="utf-8")
    args = replace(args, root=root, resume=True)
    expected = {
        **legacy,
        "alignment_validation": {
            "max_camera_lag_ms": 25.0,
            "max_action_lag_ms": 30.0,
        },
    }

    collector._validate_resume_manifest(args, expected, existing_episodes=1)

    assert manifest_path.read_text(encoding="utf-8") == original


def test_resume_manifest_rejects_declared_alignment_validation_mismatch(tmp_path: Path):
    args = _args()
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    manifest_path = root / "meta" / args.manifest_name
    manifest_path.write_text(
        json.dumps({"task": args.task, "alignment_validation": {"max_camera_lag_ms": 99.0}}),
        encoding="utf-8",
    )
    args = replace(args, root=root, resume=True)
    expected = {"task": args.task, "alignment_validation": {"max_camera_lag_ms": 25.0}}

    with pytest.raises(ValueError, match="alignment_validation"):
        collector._validate_resume_manifest(args, expected, existing_episodes=1)


def test_resume_manifest_migrates_only_bounded_tolerance_relaxation(tmp_path: Path):
    args = _args(ALL_OBJECTS_CONFIG, "--resume", "--execute")
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    manifest_path = root / "meta" / args.manifest_name
    strict = {
        "max_camera_lag_ms": 25.0,
        "max_action_lag_ms": 30.0,
        "max_dropped_camera_lag": 0,
        "max_dropped_camera_fraction": 0.0,
        "max_dropped_action_lag": 0,
        "max_dropped_action_fraction": 0.0,
    }
    relaxed = {
        **strict,
        "max_dropped_camera_lag": 2,
        "max_dropped_camera_fraction": 0.005,
        "max_dropped_action_lag": 2,
        "max_dropped_action_fraction": 0.005,
    }
    manifest_path.write_text(json.dumps({"alignment_validation": strict}), encoding="utf-8")
    args = replace(args, root=root)

    collector._validate_resume_manifest(
        args,
        {"alignment_validation": relaxed},
        existing_episodes=1,
    )

    assert json.loads(manifest_path.read_text(encoding="utf-8"))["alignment_validation"] == relaxed


def test_resume_manifest_migrates_safe_workspace_adjustment(tmp_path: Path):
    args = _args(ALL_OBJECTS_CONFIG, "--resume", "--execute")
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    manifest_path = root / "meta" / args.manifest_name
    old_workspace = {
        "axis": "y",
        "side": "upper",
        "extension_m": 0.0,
        "mode": "startup_tcp_centered_box",
        "half_extent_xyz_m": [0.6, 0.6, 0.3],
    }
    fixed_lower_workspace = {
        **old_workspace,
        "upper_extension_xyz_m": [0.0, 0.0, 0.1],
        "absolute_lower_z_m": 0.2763979794493602,
    }
    new_workspace = {
        **old_workspace,
        "upper_extension_xyz_m": [0.0, 0.0, 0.1],
    }
    manifest_path.write_text(json.dumps({"workspace_bound_adjustment": fixed_lower_workspace}), encoding="utf-8")
    args = replace(args, root=root)

    collector._validate_resume_manifest(
        args,
        {"workspace_bound_adjustment": new_workspace},
        existing_episodes=1,
    )

    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert saved["workspace_bound_adjustment"] == new_workspace


@pytest.mark.parametrize("config", [FOUR_BALLS_CONFIG, FOUR_BALLS_THEN_APPLE_CONFIG])
def test_manifest_records_profile_task_target_controls_cameras_and_lag_contract(config: Path):
    args = replace(_args(config), safety_stats_path=None)

    payload = collector._manifest_payload(args, None)

    assert payload["task"] == args.task
    assert payload["target_total_episodes"] == args.target_total_episodes
    assert payload["binary_gripper"] is args.binary_gripper
    assert payload["function_controls"]["device"] == args.controls
    assert payload["function_controls"]["device_path"] == args.keypad_device
    assert payload["alignment_validation"] == {
        "max_camera_lag_ms": args.max_camera_lag_ms,
        "max_action_lag_ms": args.max_action_lag_ms,
        "max_dropped_camera_lag": args.max_dropped_camera_lag,
        "max_dropped_camera_fraction": args.max_dropped_camera_fraction,
        "max_dropped_action_lag": args.max_dropped_action_lag,
        "max_dropped_action_fraction": args.max_dropped_action_fraction,
    }
    assert payload["cameras"] == {
        "third": args.third_camera_serial,
        "wrist": args.wrist_camera_serial,
        "side_left": "152122078389",
        "side_right": "261222076549",
    }


@pytest.mark.parametrize("config", [FOUR_BALLS_CONFIG, FOUR_BALLS_THEN_APPLE_CONFIG])
def test_start_speech_uses_profile_contract(config: Path):
    args = _args(config)

    assert collector.start_speech_for_episode(args, 0) == args.start_speech
    assert collector.start_speech_for_episode(args, args.target_total_episodes - 1) == args.start_speech

    with pytest.raises(ValueError, match="episode index"):
        collector.start_speech_for_episode(args, args.target_total_episodes)


def test_keypad_controls_require_device_path():
    args = replace(_args(), keypad_device=None)

    with pytest.raises(ValueError, match="keypad_device"):
        collector._validate_args(args)


def test_binary_gripper_and_command_mode_must_agree():
    args = replace(_args(), gripper_command_mode="continuous_gello_open_fraction")

    with pytest.raises(ValueError, match="disagree"):
        collector._validate_args(args)


@pytest.mark.parametrize("config", [FOUR_BALLS_CONFIG, FOUR_BALLS_THEN_APPLE_CONFIG])
def test_execute_path_applies_profile_camera_lag_and_speech_contract(
    config: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    keypad = tmp_path / "keypad"
    keypad.touch()
    args = replace(
        _args(config),
        root=tmp_path / "dataset",
        keypad_device=str(keypad),
        safety_stats_path=None,
        execute=True,
    )
    cameras = {
        "third": SimpleNamespace(serial_number_or_name="old-third"),
        "wrist": SimpleNamespace(serial_number_or_name="old-wrist"),
    }
    robot = SimpleNamespace(cameras=cameras)
    cfg = SimpleNamespace(robot=robot, play_sounds=False, voice_language=None)
    captured = {}

    monkeypatch.setattr(collector, "prepare_lerobot_checkout", lambda _root: None)
    monkeypatch.setattr(collector, "import_lerobot_recording_symbols", dict)
    monkeypatch.setattr(collector, "build_record_config", lambda _args, _symbols: cfg)
    monkeypatch.setattr(collector, "build_pure_record_settings", lambda _args: {"alignment": {}, "monitor": {}})

    def record(
        _cfg,
        alignment,
        _monitor,
        *,
        teleop_factory,
        episode_task_provider,
        episode_start_speech_provider,
    ):
        captured["alignment"] = alignment
        captured["teleop_factory"] = teleop_factory
        captured["task"] = episode_task_provider(0)
        captured["speech"] = episode_start_speech_provider(0)

    monkeypatch.setattr(collector, "record_aligned_gamepad_v3", record)
    monkeypatch.setattr(
        collector,
        "validate_lerobot_v3_dataset",
        lambda _root, *, expected_fps, allow_empty: {"episodes": 1, "frames": expected_fps, "empty": allow_empty},
    )
    monkeypatch.setattr(collector, "write_official_gripper_metadata", lambda *_args, **_kwargs: None)

    summary = collector.run_collection(args)

    assert cameras["third"].serial_number_or_name == args.third_camera_serial
    assert cameras["wrist"].serial_number_or_name == args.wrist_camera_serial
    assert captured["alignment"] == {
        "reset_before_episode": False,
        "max_dropped_camera_lag": args.max_dropped_camera_lag,
        "max_dropped_camera_fraction": args.max_dropped_camera_fraction,
        "max_dropped_action_lag": args.max_dropped_action_lag,
        "max_dropped_action_fraction": args.max_dropped_action_fraction,
    }
    assert callable(captured["teleop_factory"])
    assert captured["speech"] == args.start_speech
    assert captured["task"] == args.task
    assert summary["task"] == args.task
    assert summary["target_total_episodes"] == args.target_total_episodes


def test_effective_workspace_extends_only_positive_y():
    bounds = SimpleNamespace(
        action_lower_xyz=(0.448, -0.624, 0.274),
        action_upper_xyz=(1.015, 0.226, 0.707),
    )

    lower, upper = collector._effective_workspace_bounds(bounds, positive_y_extension_m=0.50)

    assert lower == bounds.action_lower_xyz
    assert upper == pytest.approx((1.015, 0.726, 0.707))


def test_all_objects_profile_uses_startup_centered_workspace():
    args = _args(ALL_OBJECTS_CONFIG)
    bounds = SimpleNamespace(
        action_lower_xyz=(0.448, -0.624, 0.274),
        action_upper_xyz=(1.015, 0.226, 0.707),
    )

    half_extent = collector._startup_centered_workspace_half_extent_xyz_m(args.profile)
    lower, upper = collector._workspace_bounds_for_profile(args.profile, bounds)

    assert half_extent == (0.60, 0.60, 0.30)
    assert lower is None
    assert upper is None


def test_all_objects_profile_gates_teleop_and_returns_after_end():
    args = _args(ALL_OBJECTS_CONFIG)

    assert collector._episode_control_settings(args) == {
        "episode_gated_teleop": True,
        "reset_on_startup": True,
        "auto_reset_after_episode_end": True,
    }
    assert args.capture_startup_pose_as_initial is False
    assert args.return_tcp_pose == pytest.approx(
        (
            -0.10549222944716659,
            -0.8441038403223722,
            0.4428036080419342,
            -0.17834359813635614,
            3.0916529051101613,
            -0.34312966955496493,
        )
    )
    assert collector._episode_control_settings(_args(FOUR_BALLS_CONFIG)) == {}


def test_all_objects_profile_uses_bounded_alignment_drop_tolerance():
    args = _args(ALL_OBJECTS_CONFIG)

    assert args.max_dropped_camera_lag == 2
    assert args.max_dropped_camera_fraction == 0.005
    assert args.max_dropped_action_lag == 2
    assert args.max_dropped_action_fraction == 0.005


def test_all_objects_manifest_records_relative_six_axis_startup_mapping():
    args = replace(_args(ALL_OBJECTS_CONFIG), safety_stats_path=None)

    payload = collector._manifest_payload(args, None)

    assert args.joint_mapping_mode == "relative_startup_offset"
    assert payload["joint_mapping_mode"] == "relative_startup_offset"
    adjustment = payload["workspace_bound_adjustment"]
    assert adjustment["mode"] == "startup_tcp_centered_box"
    assert adjustment["half_extent_xyz_m"] == [0.60, 0.60, 0.30]
    assert adjustment["upper_extension_xyz_m"] == [0.0, 0.0, 0.10]
    assert "absolute_lower_z_m" not in adjustment


def test_yellow_cylinder_round_trip_profile_preserves_first_batch_contract():
    args = replace(_args(YELLOW_CYLINDER_CONFIG), safety_stats_path=None)

    payload = collector._manifest_payload(args, None)
    settings = collector._collection_args(args, 50, resume_dataset=False)

    assert args.target_total_episodes == 50
    assert args.joint_mapping_mode == "relative_startup_offset"
    assert args.episode_gated_teleop is True
    assert args.capture_startup_pose_as_initial is False
    assert args.auto_reset_after_episode_end is True
    assert args.max_dropped_camera_lag == 2
    assert args.max_dropped_camera_fraction == 0.005
    assert args.max_dropped_action_lag == 2
    assert args.max_dropped_action_fraction == 0.005
    assert args.return_tcp_pose == pytest.approx(
        (
            -0.10549222944716659,
            -0.8441038403223722,
            0.4428036080419342,
            -0.17834359813635614,
            3.0916529051101613,
            -0.34312966955496493,
        )
    )
    assert collector._episode_control_settings(args) == {
        "episode_gated_teleop": True,
        "reset_on_startup": True,
        "auto_reset_after_episode_end": True,
    }
    assert args.task == (
        "Move the yellow cylinder from the pink tray to the blue tray and back to the pink tray to complete one "
        "round, then press the button."
    )
    assert args.root == Path(
        "/mnt/sdb/datasets/20261010-ur10-yellow-cylinder-one-round-button-gello-15hz-v1"
    )
    assert payload["workspace_bound_adjustment"]["extension_m"] == 0.50
    assert payload["cameras"] == {
        "third": args.third_camera_serial,
        "wrist": args.wrist_camera_serial,
        "side_left": "152122078389",
        "side_right": "261222076549",
    }
    assert settings.additional_camera_serials == collector.GELLO_ADDITIONAL_CAMERAS
