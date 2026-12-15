#!/usr/bin/env python3
# ruff: noqa: SLF001

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import collect_ur10_gello_balanced_keypad as collector

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BALANCED_CONFIG = PROJECT_ROOT / "config" / "data_collection" / "ur10-gello-balanced-keypad.toml"
FOUR_BALLS_CONFIG = PROJECT_ROOT / "config" / "data_collection" / "ur10-gello-four-balls-keypad.toml"


def _args(*extra: str) -> collector.BalancedKeypadCollectionArgs:
    return collector.parse_args(["--config", str(BALANCED_CONFIG), *extra])


@pytest.mark.parametrize(
    ("episode_index", "expected_text"),
    [
        (0, "all objects"),
        (29, "all objects"),
        (30, "apple"),
        (31, "persimmon"),
        (32, "banana"),
        (33, "yellow cylinder"),
        (34, "ball of yarn"),
        (35, "apple"),
        (57, "banana"),
        (59, "ball of yarn"),
        (60, "apple"),
        (109, "ball of yarn"),
    ],
)
def test_task_for_episode_uses_balanced_schedule(episode_index, expected_text):
    assert expected_text in collector.task_for_episode(_args(), episode_index).lower()


@pytest.mark.parametrize("episode_index", [-1, 110])
def test_task_for_episode_rejects_out_of_range_index(episode_index):
    with pytest.raises(ValueError, match="episode index"):
        collector.task_for_episode(_args(), episode_index)


def test_schedule_is_thirty_all_plus_eighty_individual():
    schedule = collector._schedule(_args())

    assert collector.TOTAL_EPISODES == 110
    assert schedule[0]["first_episode"] == 0
    assert schedule[0]["last_episode"] == 29
    assert schedule[0]["episode_count"] == 30
    assert [entry["first_episode"] for entry in schedule[1:]] == [30, 31, 32, 33, 34]
    assert [entry["last_episode"] for entry in schedule[1:]] == [105, 106, 107, 108, 109]
    assert [entry["episode_indices"] for entry in schedule[1:]] == [
        list(range(30, 110, 5)),
        list(range(31, 110, 5)),
        list(range(32, 110, 5)),
        list(range(33, 110, 5)),
        list(range(34, 110, 5)),
    ]
    assert sum(entry["episode_count"] for entry in schedule[1:]) == 80


def test_individual_tasks_repeat_the_five_object_order_sixteen_times():
    expected_round = [task for _, _, task in collector.INDIVIDUAL_TASKS]

    args = _args()
    actual = [collector.task_for_episode(args, index) for index in range(30, 110)]

    assert actual == expected_round * 16


@pytest.mark.parametrize(
    ("episode_index", "expected_message"),
    [
        (0, "全部物体录制开始"),
        (30, "苹果录制开始"),
        (31, "柿子录制开始"),
        (32, "香蕉录制开始"),
        (33, "黄色圆柱体录制开始"),
        (34, "毛线球录制开始"),
        (59, "毛线球录制开始"),
        (60, "苹果录制开始"),
        (109, "毛线球录制开始"),
    ],
)
def test_start_speech_names_current_object(episode_index, expected_message):
    assert collector.start_speech_for_episode(_args(), episode_index) == expected_message


def test_profile_resolves_complete_balanced_collector_contract():
    args = _args()

    assert args.profile == "balanced-keypad"
    assert args.root == Path("/mnt/sda/syr/datasets/20260825-ur10-pick-all-and-individual-to-basket-real-gello-15hz-v1")
    assert args.repo_id == "local/ur10-pick-all-and-individual-balanced-real-gello-keypad-15hz-v1"
    assert args.keypad_device.endswith("48F85F783838-event-kbd")
    assert args.monitor_host == "0.0.0.0"
    assert args.monitor_port == 8765
    assert args.control_hz == 25.0
    assert args.master_camera == "third"
    assert args.follower_camera == "wrist"
    assert args.third_camera_serial == "243322071744"
    assert args.wrist_camera_serial == "013222073886"
    assert args.max_camera_lag_ms == 25.0
    assert args.max_action_lag_ms == 30.0
    assert args.async_save_queue_size == 1
    assert not args.execute


def test_resume_and_execute_permissions_are_cli_only():
    read_only = _args()
    executing = _args("--resume", "--execute")

    assert read_only.resume is False
    assert read_only.execute is False
    assert executing.resume is True
    assert executing.execute is True


def test_collector_rejects_hyperparameter_cli_override():
    with pytest.raises(SystemExit):
        _args("--root", "/tmp/not-configured")


def test_collector_rejects_profile_owned_by_four_balls_implementation():
    with pytest.raises(ValueError, match="selects .*four_balls"):
        collector.parse_args(["--config", str(FOUR_BALLS_CONFIG)])


def test_resume_records_only_remaining_episodes(tmp_path):
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"total_episodes": 42}), encoding="utf-8")
    args = replace(_args(), root=root, resume=True)

    existing = collector._validate_args(args)
    recording = collector._collection_args(
        args,
        collector.TOTAL_EPISODES - existing,
        resume_dataset=True,
    )

    assert existing == 42
    assert recording.num_episodes == 68
    assert recording.task == args.task_prompts[0]
    assert recording.master_camera == args.master_camera
    assert recording.follower_camera == args.follower_camera
    assert recording.additional_camera_serials == collector.GELLO_ADDITIONAL_CAMERAS
    assert recording.max_camera_lag_ms == args.max_camera_lag_ms
    assert recording.max_action_lag_ms == args.max_action_lag_ms
    assert collector.task_for_episode(args, existing) == "Pick up the banana and place it into the basket."


def test_manifest_records_keypad_mapping():
    args = replace(_args(), safety_stats_path=None)

    manifest = collector._manifest_payload(args, bounds=None)

    assert manifest["function_controls"]["device"] == "keypad"
    assert manifest["function_controls"]["mapping"]["s"] == "start"
    assert manifest["function_controls"]["mapping"]["e"] == "end_and_save"
    assert manifest["total_episodes"] == 110
    assert manifest["schema_version"] == 3
    assert manifest["previous_total_episodes"] == 60
    assert manifest["additional_individual_episodes"] == 50
    assert manifest["additional_individual_rounds"] == 10
    assert manifest["binary_gripper"] is False
    assert manifest["gripper_command_mode"] == "continuous_gello_open_fraction"
    assert manifest["alignment_validation"] == {
        "max_camera_lag_ms": args.max_camera_lag_ms,
        "max_action_lag_ms": args.max_action_lag_ms,
        "max_dropped_camera_lag": args.max_dropped_camera_lag,
        "max_dropped_camera_fraction": args.max_dropped_camera_fraction,
        "max_dropped_action_lag": args.max_dropped_action_lag,
        "max_dropped_action_fraction": args.max_dropped_action_fraction,
    }
    assert manifest["cameras"] == {
        "third": args.third_camera_serial,
        "wrist": args.wrist_camera_serial,
        "side_left": "152122078389",
        "side_right": "261222076549",
    }
    assert manifest["individual_recording_order"] == [
        "apple",
        "persimmon",
        "banana",
        "yellow_cylinder",
        "ball_of_yarn",
    ]
    assert manifest["workspace_bound_adjustment"] == {
        "axes": ["x", "y", "z"],
        "lower_extension_m": 0.30,
        "upper_extension_m": 0.30,
    }


def test_effective_workspace_bounds_extends_all_axes_in_both_directions():
    bounds = type(
        "Bounds",
        (),
        {
            "action_lower_xyz": (0.45, -0.62, 0.27),
            "action_upper_xyz": (1.01, 0.23, 0.71),
        },
    )()

    lower, upper = collector._effective_workspace_bounds(bounds)

    assert lower == pytest.approx((0.15, -0.92, -0.03))
    assert upper == pytest.approx((1.31, 0.53, 1.01))


def test_resume_accepts_legacy_schedule_before_individual_recording(tmp_path):
    args = replace(_args(), root=tmp_path, resume=True, safety_stats_path=None)
    manifest = collector._manifest_payload(args, bounds=None)
    legacy = collector._previous_60_episode_manifest(args, manifest)
    legacy["schema_version"] = 1
    legacy["schedule"] = collector._legacy_contiguous_schedule(args)
    legacy.pop("individual_recording_order")
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / args.manifest_name).write_text(json.dumps(legacy), encoding="utf-8")

    collector._validate_resume_manifest(args, manifest, existing_episodes=30)


def test_resume_rejects_legacy_schedule_after_individual_recording_started(tmp_path):
    args = replace(_args(), root=tmp_path, resume=True, safety_stats_path=None)
    manifest = collector._manifest_payload(args, bounds=None)
    legacy = collector._previous_60_episode_manifest(args, manifest)
    legacy["schema_version"] = 1
    legacy["schedule"] = collector._legacy_contiguous_schedule(args)
    legacy.pop("individual_recording_order")
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / args.manifest_name).write_text(json.dumps(legacy), encoding="utf-8")

    with pytest.raises(ValueError, match="resume manifest mismatch"):
        collector._validate_resume_manifest(args, manifest, existing_episodes=31)


def test_resume_accepts_completed_60_episode_manifest_for_extension(tmp_path):
    args = replace(_args(), root=tmp_path, resume=True, safety_stats_path=None)
    manifest = collector._manifest_payload(args, bounds=None)
    previous = collector._previous_60_episode_manifest(args, manifest)
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / args.manifest_name).write_text(json.dumps(previous), encoding="utf-8")

    collector._validate_resume_manifest(args, manifest, existing_episodes=60)


def test_resume_accepts_current_manifest_without_new_alignment_metadata(tmp_path):
    args = replace(_args(), root=tmp_path, resume=True, safety_stats_path=None)
    manifest = collector._manifest_payload(args, bounds=None)
    legacy = dict(manifest)
    legacy.pop("alignment_validation")
    (tmp_path / "meta").mkdir()
    path = tmp_path / "meta" / args.manifest_name
    original = json.dumps(legacy, indent=2)
    path.write_text(original, encoding="utf-8")

    collector._validate_resume_manifest(args, manifest, existing_episodes=100)

    assert path.read_text(encoding="utf-8") == original


def test_resume_rejects_declared_alignment_validation_mismatch(tmp_path):
    args = replace(_args(), root=tmp_path, resume=True, safety_stats_path=None)
    manifest = collector._manifest_payload(args, bounds=None)
    existing = dict(manifest)
    existing["alignment_validation"] = {**manifest["alignment_validation"], "max_camera_lag_ms": 99.0}
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / args.manifest_name).write_text(json.dumps(existing), encoding="utf-8")

    with pytest.raises(ValueError, match="alignment_validation"):
        collector._validate_resume_manifest(args, manifest, existing_episodes=61)


def test_execute_path_applies_profile_camera_alignment_controls_and_schedule(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    keypad = tmp_path / "keypad"
    keypad.touch()
    args = replace(
        _args(),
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

    def build_config(recording_args, _symbols):
        captured["recording_args"] = recording_args
        return cfg

    monkeypatch.setattr(collector, "build_record_config", build_config)
    monkeypatch.setattr(collector, "build_pure_record_settings", lambda _args: {"alignment": {}, "monitor": {}})

    def record(
        _cfg,
        alignment,
        monitor,
        *,
        teleop_factory,
        episode_task_provider,
        episode_start_speech_provider,
    ):
        captured["alignment"] = alignment
        captured["monitor"] = monitor
        captured["teleop_factory"] = teleop_factory
        captured["task"] = episode_task_provider(32)
        captured["speech"] = episode_start_speech_provider(32)

    monkeypatch.setattr(collector, "record_aligned_gamepad_v3", record)
    monkeypatch.setattr(
        collector,
        "validate_lerobot_v3_dataset",
        lambda _root, *, expected_fps, allow_empty: {"episodes": 1, "frames": expected_fps, "empty": allow_empty},
    )
    monkeypatch.setattr(collector, "write_official_gripper_metadata", lambda *_args, **_kwargs: None)

    summary = collector.run_collection(args)

    recording_args = captured["recording_args"]
    assert recording_args.master_camera == args.master_camera
    assert recording_args.follower_camera == args.follower_camera
    assert recording_args.max_camera_lag_ms == args.max_camera_lag_ms
    assert recording_args.max_action_lag_ms == args.max_action_lag_ms
    assert recording_args.camera_poll_interval_ms == args.camera_poll_interval_ms
    assert recording_args.async_save_queue_size == args.async_save_queue_size
    assert cameras["third"].serial_number_or_name == args.third_camera_serial
    assert cameras["wrist"].serial_number_or_name == args.wrist_camera_serial
    assert captured["alignment"] == {
        "reset_before_episode": False,
        "max_dropped_camera_lag": args.max_dropped_camera_lag,
        "max_dropped_camera_fraction": args.max_dropped_camera_fraction,
        "max_dropped_action_lag": args.max_dropped_action_lag,
        "max_dropped_action_fraction": args.max_dropped_action_fraction,
    }
    assert captured["monitor"]["target_total_episodes"] == args.target_total_episodes
    assert callable(captured["teleop_factory"])
    assert captured["task"] == "Pick up the banana and place it into the basket."
    assert captured["speech"] == "香蕉录制开始"
    assert summary["controls"] == args.controls
    assert summary["target_total_episodes"] == args.target_total_episodes
