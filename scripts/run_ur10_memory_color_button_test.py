from dataclasses import replace
from pathlib import Path

import pytest

from scripts import align_ur10_to_gello as align
from scripts import collect_ur10_gello_four_balls as collector
from scripts import manage_ur10_gello_collection as manager
from scripts import run_ur10_memory_color_button as runner


def test_s2_config_resolves_100_episode_pure_visual_memory_contract():
    profile = manager.load_collection_profile(runner.CONFIG)
    args = collector.parse_args(["--config", str(runner.CONFIG)])

    assert profile.collector.profile == collector.MEMORY_COLOR_BUTTON_PROFILE
    assert profile.collector.target_total_episodes == 100
    assert profile.collector.task_prompts == (
        "Place the colored block into the opaque box, then press the button with the same color as the block.",
    )
    assert args.root == Path(
        "/mnt/sdb/datasets/20261031-ur10-s2-feed-then-press-same-color-button-real-gello-binary-gripper-15hz-v1"
    )
    collection = collector._collection_args(args, 100, resume_dataset=False)  # noqa: SLF001
    assert collection.additional_camera_serials == collector.GELLO_ADDITIONAL_CAMERAS


def test_s2_profile_is_accepted_by_alignment_precheck():
    args = align.parse_args(
        [
            "--safety-stats-path",
            "/tmp/stats.json",
            "--collection-profile",
            collector.MEMORY_COLOR_BUTTON_PROFILE,
        ]
    )

    assert args.collection_profile == collector.MEMORY_COLOR_BUTTON_PROFILE
    half_extent = align._startup_centered_workspace_half_extent_xyz_m(args.collection_profile)  # noqa: SLF001
    assert half_extent == (0.60, 0.60, 0.30)


def test_start_command_enables_execution_permission():
    command = runner.manager_command("start")

    assert command[-3:] == ["restart", "--execute", "--foreground"]


def test_read_only_preflight_never_gains_execute_permission():
    command = runner.manager_command("preflight")

    assert "--execute" not in command


def test_background_is_only_valid_for_start():
    with pytest.raises(SystemExit):
        runner.parse_args(["status", "--background"])


def test_s2_dataset_gets_human_readable_memory_contract(tmp_path):
    args = collector.parse_args(["--config", str(runner.CONFIG)])
    root = tmp_path / "s2-memory"
    root.mkdir()

    path = collector._write_memory_color_button_instruction(replace(args, root=root))  # noqa: SLF001

    assert path == root / "INSTRUCTION.txt"
    assert path.read_text(encoding="utf-8") == (
        "task_id=S2\n"
        "instruction=Place the colored block into the opaque box, then press the button with the same color as the block.\n"
        "scene=One randomly colored block, one opaque feed box, and one button for each possible block color.\n"
        "memory_requirement=Remember the block's initial color after it disappears inside the opaque box.\n"
        "memory_type=pure_visual\n"
        "expected_valid_episodes=100\n"
        "audio_recording=false\n"
    )
