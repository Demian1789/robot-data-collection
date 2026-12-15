import numpy as np
import pytest

from scripts.ur10_delete_latest_episode import delete_latest_episode


def test_delete_and_reuse_last_index_without_changing_earlier_frames(tmp_path):
    module = pytest.importorskip("lerobot.datasets.lerobot_dataset")
    dataset_type = module.LeRobotDataset
    features = {key: {"dtype": "float32", "shape": (1,), "names": ["x"]} for key in ("observation.state", "action")}
    root = tmp_path / "dataset"
    dataset = dataset_type.create("local/delete-test", 15, features, root=root, use_videos=False)

    def add_episode(dataset, value):
        for _ in range(3):
            dataset.add_frame(
                {
                    "observation.state": np.array([value], dtype=np.float32),
                    "action": np.array([value], dtype=np.float32),
                    "task": "test",
                }
            )
        dataset.save_episode()

    for i in range(3):
        add_episode(dataset, i)
    dataset.finalize()
    (root / "INSTRUCTION.txt").write_text("fixed task")
    dataset = dataset_type("local/delete-test", root=root)
    number, backup = delete_latest_episode(dataset)
    assert number == 3
    assert backup.is_dir()
    assert (root / "INSTRUCTION.txt").read_text() == "fixed task"
    dataset = dataset_type("local/delete-test", root=root)
    assert dataset.num_episodes == 2
    assert dataset.num_frames == 6
    assert sorted({int(x) for x in dataset.hf_dataset["episode_index"]}) == [0, 1]
    add_episode(dataset, 9)
    dataset.finalize()
    dataset = dataset_type("local/delete-test", root=root)
    assert dataset.num_episodes == 3
    assert dataset.num_frames == 9
    assert int(dataset.hf_dataset[-1]["episode_index"]) == 2
    assert float(dataset.hf_dataset[-1]["action"]) == 9
    # Also support repeated undo and the only remaining episode.
    for expected in (3, 2, 1):
        number, backup = delete_latest_episode(dataset)
        assert number == expected
        assert backup.is_dir()
        if expected > 1:
            dataset = dataset_type("local/delete-test", root=root)
            assert dataset.num_episodes == expected - 1
    dataset = dataset_type.create("local/delete-test", 15, features, root=root, use_videos=False)
    add_episode(dataset, 7)
    dataset.finalize()
    dataset = dataset_type("local/delete-test", root=root)
    assert dataset.num_episodes == 1
    assert dataset.num_frames == 3
    assert (root / "INSTRUCTION.txt").read_text() == "fixed task"


def test_empty_dataset_is_never_deleted():
    from types import SimpleNamespace

    pytest.importorskip("lerobot.datasets.dataset_tools")
    with pytest.raises(ValueError, match="no saved episodes"):
        delete_latest_episode(SimpleNamespace(num_episodes=0))
