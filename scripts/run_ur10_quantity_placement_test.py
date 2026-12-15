from dataclasses import replace
from pathlib import Path

import pytest

from scripts import collect_ur10_gello_four_balls as collector
from scripts import manage_ur10_gello_collection as manager
from scripts import run_ur10_quantity_placement as runner


def test_all_five_quantity_batches_are_present_in_collection_order():
    assert tuple(runner.BATCH_CONFIGS) == ("T08-I01", "T08-I02", "T08-I03", "T08-I04", "T08-I05")
    assert all(path.is_file() for path in runner.BATCH_CONFIGS.values())


def test_start_command_requires_explicit_batch_and_execution_permission():
    args = runner.parse_args(["start", "--task", "I03"])
    command = runner.manager_command(args.command, args.task)

    assert args.task == "T08-I03"
    assert command[-3:] == ["restart", "--execute", "--foreground"]

    with pytest.raises(SystemExit):
        runner.parse_args(["start"])


def test_read_only_commands_never_gain_execute_permission():
    command = runner.manager_command("preflight", "T08-I01")

    assert "--execute" not in command
    assert Path(command[1]).name == "manage_ur10_gello_collection.py"


@pytest.mark.parametrize(
    ("task_id", "count_word", "ball_count"),
    [
        ("T08-I01", "one ball", 1),
        ("T08-I02", "two balls", 2),
        ("T08-I03", "three balls", 3),
        ("T08-I04", "four balls", 4),
        ("T08-I05", "five balls", 5),
    ],
)
def test_quantity_configs_resolve_independent_50_episode_contracts(task_id, count_word, ball_count):
    config = runner.BATCH_CONFIGS[task_id]
    profile = manager.load_collection_profile(config)
    args = collector.parse_args(["--config", str(config)])

    assert profile.collector.target_total_episodes == 50
    assert count_word in profile.collector.task_prompts[0].lower()
    assert args.root.parent == Path("/mnt/sdb/datasets")
    assert collector.QUANTITY_PLACEMENT_PROFILES[args.profile] == (task_id, ball_count)
    assert args.profile not in collector.SILENT_PROFILES
    assert args.max_dropped_camera_lag == 2
    assert args.max_dropped_camera_fraction == 0.01
    assert args.max_dropped_action_lag == 2
    assert args.max_dropped_action_fraction == 0.01


def test_quantity_dataset_gets_human_readable_instruction_contract(tmp_path):
    args = collector.parse_args(["--config", str(runner.BATCH_CONFIGS["T08-I03"])])
    root = tmp_path / "quantity-three"
    root.mkdir()

    path = collector._write_quantity_instruction(replace(args, root=root))  # noqa: SLF001

    assert path == root / "INSTRUCTION.txt"
    assert path.read_text(encoding="utf-8") == (
        "task_id=T08-I03\n"
        "instruction=Place three balls in the transparent box.\n"
        "scene=Six identical balls and one transparent box.\n"
        "expected_action=Place exactly 3 balls in the transparent box.\n"
        "expected_valid_episodes=50\n"
        "audio_recording=false\n"
    )
