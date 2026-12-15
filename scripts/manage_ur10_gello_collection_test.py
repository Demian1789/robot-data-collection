from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from openpi.shared.ml_config import ConfigError
from scripts import manage_ur10_gello_collection as manager

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BALANCED_CONFIG = PROJECT_ROOT / "config" / "data_collection" / "ur10-gello-balanced-keypad.toml"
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


def _profile_with_dataset(tmp_path: Path, name: str = "20260827-ur10-test-real-gello-15hz-v1"):
    profile = manager.load_collection_profile(BALANCED_CONFIG)
    managed_root = tmp_path / "datasets"
    managed_root.mkdir()
    settings = replace(profile.manager, managed_dataset_root=managed_root)
    collector = replace(profile.collector, dataset_root=managed_root / name)
    return replace(profile, manager=settings, collector=collector)


def _write_dataset(
    profile: manager.CollectionProfile,
    *,
    episodes: int,
    parquet: bool = False,
) -> None:
    root = profile.collector.dataset_root
    meta = root / "meta"
    meta.mkdir(parents=True)
    info = {
        "total_episodes": episodes,
        "total_frames": episodes * 10,
        "total_tasks": 1 if episodes else 0,
        "fps": profile.collector.fps,
    }
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    manifest = {
        "fps": profile.collector.fps,
        "total_episodes": profile.collector.target_total_episodes,
        "binary_gripper": profile.collector.binary_gripper,
        "safety_stats_path": str(profile.collector.safety_stats_path),
    }
    (meta / profile.collector.manifest_name).write_text(json.dumps(manifest), encoding="utf-8")
    if parquet:
        data = root / "data" / "chunk-000"
        data.mkdir(parents=True)
        (data / "episode_000000.parquet").write_bytes(b"not-a-real-parquet")


def test_repository_profiles_resolve_current_dataset_directories_and_full_contract():
    expected = {
        "ur10-gello-balanced-keypad.toml": (
            "balanced-keypad",
            "20260825-ur10-pick-all-and-individual-to-basket-real-gello-15hz-v1",
            110,
            False,
            "collect_ur10_gello_balanced_keypad.py",
            "gello_balanced_keypad_manifest.json",
            "Pick up all objects on the table and place them into the basket.",
        ),
        "ur10-gello-four-balls-keypad.toml": (
            "four-balls-keypad",
            "20260825-ur10-four-balls-to-basket-real-gello-binary-gripper-15hz-v2",
            30,
            True,
            "collect_ur10_gello_four_balls.py",
            "gello_four_balls_manifest.json",
            "Put any four balls from the table into the basket.",
        ),
        "ur10-gello-four-balls-then-apple-keypad.toml": (
            "four-balls-then-apple-keypad",
            "20260826-ur10-four-balls-then-apple-to-basket-real-gello-15hz-v1",
            30,
            True,
            "collect_ur10_gello_four_balls.py",
            "gello_four_balls_then_apple_keypad_manifest.json",
            "Put any four balls from the table into the basket, then put the apple into the basket.",
        ),
        "ur10-gello-all-objects-to-basket-keypad.toml": (
            "all-objects-to-basket-keypad",
            "20260922-ur10-all-objects-to-basket-real-gello-binary-gripper-15hz-v1",
            100,
            True,
            "collect_ur10_gello_four_balls.py",
            "gello_all_objects_to_basket_manifest.json",
            "Pick up all objects on the table and place them into the basket.",
        ),
        "ur10-gello-yellow-cylinder-one-round-keypad.toml": (
            "yellow-cylinder-one-round-keypad",
            "20261010-ur10-yellow-cylinder-one-round-button-gello-15hz-v1",
            50,
            True,
            "collect_ur10_gello_four_balls.py",
            "gello_yellow_cylinder_one_round_manifest.json",
            "Move the yellow cylinder from the pink tray to the blue tray and back to the pink tray to complete one "
            "round, then press the button.",
        ),
        "ur10-gello-sequential-placement-keypad.toml": (
            "sequential-placement-keypad",
            "20261026-ur10-sequential-apple-banana-real-gello-binary-gripper-15hz-v1",
            200,
            True,
            "collect_ur10_gello_four_balls.py",
            "gello_sequential_placement_manifest.json",
            "First place the apple in the basket, then place the banana on the plate.",
        ),
    }
    for path in (
        BALANCED_CONFIG,
        FOUR_BALLS_CONFIG,
        FOUR_BALLS_THEN_APPLE_CONFIG,
        ALL_OBJECTS_CONFIG,
        YELLOW_CYLINDER_CONFIG,
        SEQUENTIAL_PLACEMENT_CONFIG,
    ):
        profile = manager.load_collection_profile(path)
        profile_name, dataset_name, target, binary, script_name, manifest_name, task = expected[path.name]
        assert profile.collector.profile == profile_name
        assert profile.collector.dataset_root.name == dataset_name
        assert profile.collector.target_total_episodes == target
        assert profile.collector.binary_gripper is binary
        assert profile.collector.collector_script.name == script_name
        assert profile.collector.manifest_name == manifest_name
        assert profile.collector.task_prompts[0] == task
        assert profile.collector.task_prompts
        assert len(profile.collector.task_prompts) == len(profile.collector.start_speech)
        assert profile.collector.controls == "keypad"
        assert profile.collector.manifest_name.endswith(".json")
        assert profile.collector.max_camera_lag_ms == 25.0
        assert profile.collector.max_action_lag_ms == 30.0


def test_all_objects_profile_uses_wb_dataset_storage_and_physical_safety_stats():
    profile = manager.load_collection_profile(ALL_OBJECTS_CONFIG)

    assert profile.manager.managed_dataset_root == Path("/mnt/sdb/datasets")
    assert profile.collector.dataset_root == Path(
        "/mnt/sdb/datasets/20260922-ur10-all-objects-to-basket-real-gello-binary-gripper-15hz-v1"
    )
    assert profile.collector.safety_stats_path == Path(
        "/mnt/sdb/datasets/20260825-ur10-pick-all-and-individual-to-basket-real-gello-15hz-v1/meta/stats.json"
    )
    assert profile.collector.capture_startup_pose_as_initial is False
    assert profile.collector.return_tcp_pose == pytest.approx(
        (
            -0.10549222944716659,
            -0.8441038403223722,
            0.4428036080419342,
            -0.17834359813635614,
            3.0916529051101613,
            -0.34312966955496493,
        )
    )


@pytest.mark.parametrize("forbidden", ["execute = true", "restart = true"])
def test_profile_schema_rejects_config_granted_runtime_permission(tmp_path: Path, forbidden: str):
    common = tmp_path / "config" / "common" / "ur10-collection.toml"
    task = tmp_path / "config" / "data_collection" / "task.toml"
    common.parent.mkdir(parents=True)
    task.parent.mkdir(parents=True)
    common.write_text((PROJECT_ROOT / "config" / "common" / "ur10-collection.toml").read_text(), encoding="utf-8")
    body = BALANCED_CONFIG.read_text(encoding="utf-8")
    task.write_text(f"{body}\n{forbidden}\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="unsupported keys"):
        manager.load_collection_profile(task, repo_root=tmp_path)


def test_profile_rejects_dataset_root_equal_to_managed_root():
    profile = manager.load_collection_profile(BALANCED_CONFIG)
    escaped = replace(profile.collector, dataset_root=profile.manager.managed_dataset_root)

    with pytest.raises(ConfigError, match="below managed_dataset_root"):
        manager._validate_profile(replace(profile, collector=escaped))  # noqa: SLF001


def test_profile_accepts_nested_dataset_below_managed_root(tmp_path: Path):
    profile = _profile_with_dataset(tmp_path)
    nested = profile.manager.managed_dataset_root / "task-2" / "T02-I01"

    manager._validate_dataset_location(nested, profile.manager.managed_dataset_root)  # noqa: SLF001


def test_profile_rejects_nested_dataset_escaping_through_symlink(tmp_path: Path):
    profile = _profile_with_dataset(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    linked_group = profile.manager.managed_dataset_root / "task-2"
    linked_group.symlink_to(outside, target_is_directory=True)

    with pytest.raises(ConfigError, match="stay below managed_dataset_root"):
        manager._validate_dataset_location(  # noqa: SLF001
            linked_group / "T02-I01", profile.manager.managed_dataset_root
        )


def test_profile_rejects_symlinked_managed_dataset_root(tmp_path: Path):
    profile = manager.load_collection_profile(BALANCED_CONFIG)
    actual_root = tmp_path / "actual"
    actual_root.mkdir()
    linked_root = tmp_path / "linked"
    linked_root.symlink_to(actual_root, target_is_directory=True)
    settings = replace(profile.manager, managed_dataset_root=linked_root)
    collector = replace(profile.collector, dataset_root=linked_root / "20260827-ur10-test-real-gello-15hz-v1")

    with pytest.raises(ConfigError, match="real, normalized directory"):
        manager._validate_profile(replace(profile, manager=settings, collector=collector))  # noqa: SLF001


def test_profile_rejects_unapproved_collector_script():
    profile = manager.load_collection_profile(BALANCED_CONFIG)
    collector = replace(profile.collector, collector_script=profile.manager.repo_root / "scripts" / "train.py")

    with pytest.raises(ConfigError, match="approved configured GELLO collector"):
        manager._validate_profile(replace(profile, collector=collector))  # noqa: SLF001


def test_read_only_commands_never_gain_execute_from_config():
    profile = manager.load_collection_profile(BALANCED_CONFIG)

    preflight = manager.build_collector_command(profile, resume=True, execute=False)
    collector_execute = manager.build_collector_command(profile, resume=True, execute=True)
    alignment_precheck = manager.build_alignment_command(profile, execute=False)
    alignment_execute = manager.build_alignment_command(profile, execute=True)

    assert "--resume" in preflight
    assert "--execute" not in preflight
    assert collector_execute.count("--execute") == 1
    assert "--execute" not in alignment_precheck
    assert alignment_execute.count("--execute") == 1


@pytest.mark.parametrize("config", [BALANCED_CONFIG, FOUR_BALLS_CONFIG, FOUR_BALLS_THEN_APPLE_CONFIG])
def test_canonical_collector_command_passes_only_config_and_cli_permissions(config: Path):
    profile = manager.load_collection_profile(config)

    read_only = manager.build_collector_command(profile, resume=True, execute=False)
    executing = manager.build_collector_command(profile, resume=True, execute=True)

    assert read_only == [
        str(profile.manager.python),
        "-u",
        str(profile.collector.collector_script),
        "--config",
        str(profile.config_path),
        "--resume",
    ]
    assert executing == [*read_only, "--execute"]
    assert "--root" not in read_only
    assert "--binary-gripper" not in read_only


def test_alignment_command_uses_configured_current_safety_stats():
    profile = manager.load_collection_profile(BALANCED_CONFIG)

    command = manager.build_alignment_command(profile, execute=False)

    stats_index = command.index("--safety-stats-path") + 1
    stat_index = command.index("--safety-stat") + 1
    assert command[stats_index] == str(profile.collector.safety_stats_path)
    assert command[stat_index] == "minmax"
    assert "--execute" not in command


def test_all_objects_alignment_command_selects_relative_startup_offset():
    profile = manager.load_collection_profile(ALL_OBJECTS_CONFIG)

    command = manager.build_alignment_command(profile, execute=True)

    mode_index = command.index("--joint-mapping-mode") + 1
    profile_index = command.index("--collection-profile") + 1
    assert command[mode_index] == "relative_startup_offset"
    assert command[profile_index] == "all-objects-to-basket-keypad"
    assert command.count("--execute") == 1


def test_sequential_placement_summary_switches_next_task_at_episode_100(tmp_path: Path):
    profile = manager.load_collection_profile(SEQUENTIAL_PLACEMENT_CONFIG)
    profile = replace(
        profile,
        collector=replace(profile.collector, dataset_root=tmp_path / "sequential-dataset"),
    )

    first = manager.DatasetState(exists=True, episodes=99, frames=1, tasks=1, parquet_present=True)
    second = replace(first, episodes=100)

    assert manager._next_task(profile, first) == profile.collector.task_prompts[0]  # noqa: SLF001
    assert manager._next_task(profile, second) == profile.collector.task_prompts[1]  # noqa: SLF001


def test_sequential_placement_manifest_accepts_exact_two_task_contract(tmp_path: Path):
    profile = manager.load_collection_profile(SEQUENTIAL_PLACEMENT_CONFIG)
    manifest = {
        "fps": profile.collector.fps,
        "target_total_episodes": profile.collector.target_total_episodes,
        "binary_gripper": profile.collector.binary_gripper,
        "task": profile.collector.task_prompts[0],
        "tasks": list(profile.collector.task_prompts),
        "safety_stats_path": str(profile.collector.safety_stats_path),
    }

    manager._validate_manifest(profile, manifest, tmp_path / "manifest.json")  # noqa: SLF001


def test_sequential_placement_manifest_rejects_changed_second_task(tmp_path: Path):
    profile = manager.load_collection_profile(SEQUENTIAL_PLACEMENT_CONFIG)
    manifest = {
        "fps": profile.collector.fps,
        "target_total_episodes": profile.collector.target_total_episodes,
        "binary_gripper": profile.collector.binary_gripper,
        "task": profile.collector.task_prompts[0],
        "tasks": [profile.collector.task_prompts[0], "changed task"],
        "safety_stats_path": str(profile.collector.safety_stats_path),
    }

    with pytest.raises(manager.CollectionManagerError, match="manifest tasks"):
        manager._validate_manifest(profile, manifest, tmp_path / "manifest.json")  # noqa: SLF001


def test_log_pointer_is_scoped_to_effective_user(monkeypatch: pytest.MonkeyPatch):
    profile = manager.load_collection_profile(YELLOW_CYLINDER_CONFIG)
    monkeypatch.setattr(manager.os, "getuid", lambda: 1002)

    pointer = manager._log_pointer(profile)  # noqa: SLF001

    assert pointer == Path(
        "/tmp/openpi-ur10-gello-yellow-cylinder-one-round-keypad-uid-1002-collection.logpath"
    )


def test_collector_python_environment_is_self_contained(monkeypatch: pytest.MonkeyPatch):
    profile = manager.load_collection_profile(FOUR_BALLS_CONFIG)
    monkeypatch.setenv("PYTHONPATH", "/existing/pythonpath")

    environment = manager._python_environment(profile)  # noqa: SLF001

    assert environment["PYTHONPATH"].split(":") == [
        str(PROJECT_ROOT),
        str(PROJECT_ROOT / "src"),
        str(PROJECT_ROOT / "packages" / "openpi-client" / "src"),
        str(profile.manager.lerobot_root / "src"),
        "/existing/pythonpath",
    ]
    assert environment["PYTHONUNBUFFERED"] == "1"


def test_process_match_requires_python_and_exact_repo_collector_path():
    repo = PROJECT_ROOT
    collector = repo / "scripts" / "collect_ur10_gello_balanced_keypad.py"

    assert (
        manager.match_managed_collector(
            ["/home/syr/anaconda3/envs/pi05/bin/python", "-u", str(collector), "--resume"],
            cwd=repo,
            repo_root=repo,
        )
        == collector.resolve()
    )
    assert (
        manager.match_managed_collector(
            ["python", "-u", "scripts/collect_ur10_gello_balanced_keypad.py", "--resume"],
            cwd=repo,
            repo_root=repo,
        )
        == collector.resolve()
    )
    assert (
        manager.match_managed_collector(
            ["bash", str(collector)],
            cwd=repo,
            repo_root=repo,
        )
        is None
    )
    assert (
        manager.match_managed_collector(
            ["python", "-c", f"runpy.run_path('{collector}')"],
            cwd=repo,
            repo_root=repo,
        )
        is None
    )
    assert (
        manager.match_managed_collector(
            ["python", "/tmp/collect_ur10_gello_balanced_keypad.py"],
            cwd=repo,
            repo_root=repo,
        )
        is None
    )


def test_canonical_collector_process_match_distinguishes_task_config():
    profile = manager.load_collection_profile(FOUR_BALLS_CONFIG)
    other = manager.load_collection_profile(FOUR_BALLS_THEN_APPLE_CONFIG)
    argv = [
        str(profile.manager.python),
        "-u",
        str(profile.collector.collector_script),
        "--config",
        str(profile.config_path),
        "--resume",
        "--execute",
    ]

    assert manager.match_collection_config(argv, cwd=PROJECT_ROOT, repo_root=PROJECT_ROOT) == profile.config_path
    record = manager.ProcessRecord(
        pid=123,
        start_time_ticks=456,
        collector_script=profile.collector.collector_script,
        config_path=profile.config_path,
    )
    assert manager._process_matches_profile(record, profile) is True  # noqa: SLF001
    assert manager._process_matches_profile(record, other) is False  # noqa: SLF001


def test_dataset_inspection_accepts_complete_episode_metadata(tmp_path: Path):
    profile = _profile_with_dataset(tmp_path)
    _write_dataset(profile, episodes=3, parquet=True)

    state = manager.inspect_dataset(profile)

    assert state.exists is True
    assert state.episodes == 3
    assert state.frames == 30
    assert state.parquet_present is True


def test_balanced_next_task_uses_manifest_round_robin_order(tmp_path: Path):
    profile = _profile_with_dataset(tmp_path)
    _write_dataset(profile, episodes=3, parquet=True)
    manifest_path = profile.collector.dataset_root / "meta" / profile.collector.manifest_name
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["all_objects_episodes"] = 2
    manifest["individual_recording_order"] = ["apple", "persimmon", "banana", "yellow_cylinder", "ball_of_yarn"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    state = manager.inspect_dataset(profile)

    assert manager._next_task(profile, state) == "Pick up the persimmon and place it into the basket."  # noqa: SLF001


def test_dataset_inspection_refuses_zero_episode_parquet_residue(tmp_path: Path):
    profile = _profile_with_dataset(tmp_path)
    _write_dataset(profile, episodes=0, parquet=True)

    with pytest.raises(manager.CollectionManagerError, match="zero episodes.*parquet"):
        manager.inspect_dataset(profile)


def test_zero_episode_cleanup_requires_cli_permission_and_stays_in_managed_root(tmp_path: Path):
    profile = _profile_with_dataset(tmp_path)
    _write_dataset(profile, episodes=0)

    with pytest.raises(manager.CollectionManagerError, match="with --execute"):
        manager.prepare_dataset_for_restart(profile, execute=False)
    assert profile.collector.dataset_root.is_dir()

    resume = manager.prepare_dataset_for_restart(profile, execute=True)

    assert resume is False
    assert not profile.collector.dataset_root.exists()


def test_completed_dataset_refuses_restart_before_alignment(tmp_path: Path):
    profile = _profile_with_dataset(tmp_path)
    _write_dataset(profile, episodes=profile.collector.target_total_episodes, parquet=True)

    with pytest.raises(manager.CollectionManagerError, match="already complete"):
        manager.prepare_dataset_for_restart(profile, execute=True)


def test_restart_preserves_original_safety_order(monkeypatch: pytest.MonkeyPatch):
    profile = manager.load_collection_profile(BALANCED_CONFIG)
    events: list[str] = []

    monkeypatch.setattr(manager, "_require_runtime_paths", lambda *_args, **_kwargs: events.append("paths"))
    monkeypatch.setattr(manager, "stop_managed_collectors", lambda _profile: events.append("stop"))

    def prepare(_profile, *, execute):
        assert execute is True
        events.append("validate-residue")
        return True

    def align(_profile, *, execute):
        assert execute is True
        events.append("slow-align")

    def launch(_profile, *, resume, execute):
        assert resume is True
        assert execute is True
        events.append("collector-execute")
        return Path("/tmp/test-collector.log"), 123

    monkeypatch.setattr(manager, "prepare_dataset_for_restart", prepare)
    monkeypatch.setattr(manager, "run_alignment", align)
    monkeypatch.setattr(manager, "launch_collector", launch)
    monkeypatch.setattr(
        manager,
        "wait_until_ready",
        lambda _profile, _log, _pid: events.append("readiness-check"),
    )

    manager.restart_collection(profile, execute=True)

    assert events == [
        "paths",
        "stop",
        "validate-residue",
        "slow-align",
        "collector-execute",
        "readiness-check",
    ]


def test_restart_without_execute_has_no_side_effect_calls(monkeypatch: pytest.MonkeyPatch):
    profile = manager.load_collection_profile(BALANCED_CONFIG)
    called = False

    def should_not_run(*_args, **_kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(manager, "_require_runtime_paths", should_not_run)
    monkeypatch.setattr(manager, "stop_managed_collectors", should_not_run)

    with pytest.raises(manager.CollectionManagerError, match="with --execute"):
        manager.restart_collection(profile, execute=False)
    assert called is False


def test_foreground_supervisor_stops_collector_safely_on_ctrl_c(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    profile = manager.load_collection_profile(BALANCED_CONFIG)
    log_path = tmp_path / "collector.log"
    log_path.write_text("ready\n", encoding="utf-8")
    record = object()
    stopped = []

    monkeypatch.setattr(manager, "_read_process_record", lambda _pid, _root: record)
    monkeypatch.setattr(manager, "_process_matches_profile", lambda _record, _profile: True)
    monkeypatch.setattr(manager.time, "sleep", lambda _seconds: (_ for _ in ()).throw(KeyboardInterrupt()))
    monkeypatch.setattr(manager, "stop_managed_collectors", lambda current: stopped.append(current))
    monkeypatch.setattr(manager, "_print_dataset_summary", lambda _profile: None)

    manager.supervise_collector_foreground(profile, log_path, 123)

    assert stopped == [profile]


def test_current_log_rejects_pointer_outside_configured_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    profile = manager.load_collection_profile(BALANCED_CONFIG)
    logs = tmp_path / "logs"
    logs.mkdir()
    profile = replace(profile, manager=replace(profile.manager, logs_dir=logs))
    outside = tmp_path / "outside.log"
    outside.write_text("secret\n", encoding="utf-8")
    pointer = tmp_path / "pointer"
    pointer.write_text(f"{outside}\n", encoding="utf-8")
    monkeypatch.setattr(manager, "_log_pointer", lambda _profile: pointer)

    with pytest.raises(manager.CollectionManagerError, match="escapes configured logs_dir"):
        manager._current_log(profile)  # noqa: SLF001
