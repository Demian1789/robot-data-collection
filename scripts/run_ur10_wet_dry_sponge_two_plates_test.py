from dataclasses import replace
from pathlib import Path

import pytest

from scripts import align_ur10_to_gello as align
from scripts import collect_ur10_gello_four_balls as collector
from scripts import manage_ur10_gello_collection as manager
from scripts import run_ur10_wet_dry_sponge_two_plates as runner


def test_config_resolves_fixed_100_episode_wiping_contract():
    profile = manager.load_collection_profile(runner.CONFIG)
    args = collector.parse_args(["--config", str(runner.CONFIG)])

    assert profile.collector.profile == collector.WET_DRY_SPONGE_TWO_PLATES_PROFILE
    assert profile.collector.target_total_episodes == 100
    assert profile.collector.task_prompts == (
        "Wipe both plates first with the wet sponge, then with the dry sponge.",
    )
    assert args.root == Path(
        "/mnt/sdb/datasets/20261031-ur10-wet-dry-sponge-two-plates-real-gello-binary-gripper-15hz-v1"
    )
    collection = collector._collection_args(args, 100, resume_dataset=False)  # noqa: SLF001
    assert collection.additional_camera_serials == collector.GELLO_ADDITIONAL_CAMERAS


def test_profile_is_accepted_by_alignment_precheck():
    args = align.parse_args(
        [
            "--safety-stats-path",
            "/tmp/stats.json",
            "--collection-profile",
            collector.WET_DRY_SPONGE_TWO_PLATES_PROFILE,
        ]
    )

    assert args.collection_profile == collector.WET_DRY_SPONGE_TWO_PLATES_PROFILE
    half_extent = align._startup_centered_workspace_half_extent_xyz_m(args.collection_profile)  # noqa: SLF001
    assert half_extent == (0.60, 0.60, 0.30)


def test_start_command_enables_execution_permission():
    command = runner.manager_command("start")

    assert command[-3:] == ["restart", "--execute", "--foreground"]


def test_background_is_only_valid_for_start():
    with pytest.raises(SystemExit):
        runner.parse_args(["status", "--background"])


def test_dataset_gets_human_readable_ordered_contract(tmp_path):
    args = collector.parse_args(["--config", str(runner.CONFIG)])
    root = tmp_path / "wet-dry-sponge"
    root.mkdir()

    path = collector._write_wet_dry_sponge_instruction(replace(args, root=root))  # noqa: SLF001

    assert path == root / "INSTRUCTION.txt"
    text = path.read_text(encoding="utf-8")
    assert "step_1=Pick up the wet sponge; wipe plate A; then wipe plate B." in text
    assert "step_3=Pick up the dry sponge; wipe plate A; then wipe plate B." in text
    assert "step_5=Press keypad E once to end and save the valid episode." in text
    assert "expected_valid_episodes=100" in text
