from dataclasses import replace
from pathlib import Path

import pytest

from scripts import collect_ur10_gello_four_balls as collector
from scripts import manage_ur10_gello_collection as manager
from scripts import run_ur10_color_grasp as runner


def test_all_four_color_grasp_batches_are_present_in_collection_order():
    assert tuple(runner.BATCH_CONFIGS) == ("T02-I01", "T02-I02", "T02-I03", "T02-I04")
    assert all(path.is_file() for path in runner.BATCH_CONFIGS.values())


def test_start_command_requires_explicit_batch_and_execution_permission():
    args = runner.parse_args(["start", "--task", "I03"])
    command = runner.manager_command(args.command, args.task)

    assert args.task == "T02-I03"
    assert command[-3:] == ["restart", "--execute", "--foreground"]

    with pytest.raises(SystemExit):
        runner.parse_args(["start"])


def test_read_only_commands_never_gain_execute_permission():
    command = runner.manager_command("preflight", "T02-I01")

    assert "--execute" not in command
    assert Path(command[1]).name == "manage_ur10_gello_collection.py"


@pytest.mark.parametrize(
    ("task_id", "instruction"),
    [
        ("T02-I01", "Place the blue block on the blue plate."),
        ("T02-I02", "Place the red block on the red plate."),
        ("T02-I03", "Place the blue block on the red plate."),
        ("T02-I04", "Place the red block on the blue plate."),
    ],
)
def test_color_grasp_configs_resolve_independent_50_episode_contracts(task_id, instruction):
    config = runner.BATCH_CONFIGS[task_id]
    profile = manager.load_collection_profile(config)
    args = collector.parse_args(["--config", str(config)])

    assert profile.collector.target_total_episodes == 50
    assert profile.collector.task_prompts == (instruction,)
    assert args.root.parent == Path(
        "/mnt/sdb/datasets/20261031-ur10-color-grasp-task2-real-gello-binary-gripper-15hz-v1"
    )
    assert collector.COLOR_GRASP_PROFILES[args.profile][0] == task_id
    assert args.max_dropped_camera_lag == 2
    assert args.max_dropped_camera_fraction == 0.01
    assert args.max_dropped_action_lag == 2
    assert args.max_dropped_action_fraction == 0.01
    collection = collector._collection_args(args, 50, resume_dataset=False)  # noqa: SLF001
    assert collection.additional_camera_serials == (
        ("side_left", "152122078389"),
        ("side_right", "261222076549"),
    )


def test_color_grasp_dataset_gets_human_readable_instruction_contract(tmp_path):
    args = collector.parse_args(["--config", str(runner.BATCH_CONFIGS["T02-I03"])])
    root = tmp_path / "color-blue-to-red"
    root.mkdir()

    path = collector._write_color_grasp_instruction(replace(args, root=root))  # noqa: SLF001

    assert path == root / "INSTRUCTION.txt"
    assert path.read_text(encoding="utf-8") == (
        "task_id=T02-I03\n"
        "instruction=Place the blue block on the red plate.\n"
        "scene=Blue block and red plate are both within the reachable workspace.\n"
        "expected_valid_episodes=50\n"
        "audio_recording=false\n"
    )
