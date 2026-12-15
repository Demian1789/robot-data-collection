"""Exercise T08 quantities with real four-view media and the shared async session."""

from copy import deepcopy
import json
import tomllib
from unittest.mock import Mock

import pytest

from scripts import collect_ur10_task8 as tool
from scripts.collect_ur10_task3_test import FourManualCameras
from scripts.collect_ur10_task3_test import images
from scripts.collect_ur10_task3_test import make_store as task3_store
from scripts.collect_ur10_three_camera_test import fake_encoder
from scripts.collect_ur10_three_camera_test import payload
from scripts.record_replay_ur10_gello_test import SimBackend
from scripts.run_ur10_quantity_placement import BATCH_CONFIGS
from scripts.ur10_async_camera_session import AsyncCameraSession
from scripts.ur10_async_camera_session_test import blocked_writer
from scripts.ur10_async_camera_session_test import record
from scripts.ur10_async_camera_session_test import submit
from scripts.ur10_async_camera_session_test import wait_until
from scripts.ur10_task8_episode import DEFAULT_CAMERAS
from scripts.ur10_task8_episode import INSTRUCTIONS
from scripts.ur10_task8_episode import Task8Store
from scripts.ur10_task8_episode import collection_contract

# These existing motion/media fixtures intentionally simulate subsecond episodes.
pytestmark = pytest.mark.usefixtures("subsecond_collection_saves")


def make_store(root, instruction="I01"):
    args = tool.parse_args(["--root", str(root), "--instruction", instruction])
    contract = collection_contract(args)
    contract["camera_shape"] = [48, 64, 3]
    store = Task8Store(root, contract)
    store.initialize()
    return store


@pytest.mark.parametrize(("instruction", "ball_count"), [("I01", 1), ("I02", 2), ("I03", 3), ("I04", 4), ("I05", 5)])
def test_quantity_labels_and_four_real_videos_match_existing_tasks(tmp_path, instruction, ball_count):
    import av

    store = make_store(tmp_path, instruction)
    path = store.save(payload(), images(), 10.0)
    meta = json.loads((path / "episode.json").read_text())
    trajectory = json.loads((path / "trajectory.json").read_text())
    original = tomllib.loads(BATCH_CONFIGS["T08-" + instruction].read_text())
    assert meta["task_id"] == trajectory["task_id"] == "T08"
    assert meta["instruction_id"] == trajectory["instruction_id"] == "T08-" + instruction
    assert meta["task"] == trajectory["task"] == original["collector"]["task_prompts"][0]
    assert (path / "instruction.txt").read_text().strip() == meta["task"]
    assert store.contract["expected_ball_count"] == ball_count
    assert store.contract["scene_ball_count"] == 6
    assert store.capacity == 50
    assert set(path.iterdir()) == {path / name for name in store.files}
    for name, samples in images().items():
        expected = [s.timestamp_s - 10 for s in samples]
        with av.open(str(path / f"{name}.mp4")) as video:
            actual = [float(f.pts * f.time_base) for f in video.decode(video=0)]
        assert actual == pytest.approx(expected, abs=0.002)
        stamps = json.loads((path / f"{name}_timestamps.json").read_text())
        assert [f["t"] for f in stamps["frames"]] == pytest.approx(expected)


@pytest.mark.parametrize("missing", list(DEFAULT_CAMERAS))
def test_any_missing_view_prevents_a_quantity_episode_commit(tmp_path, missing):
    store, views = make_store(tmp_path), images()
    del views[missing]
    encoder = Mock()
    with pytest.raises(ValueError, match=missing):
        store.save(payload(), views, 10.0, encoder=encoder)
    encoder.assert_not_called()
    assert store.count == 0


def test_failed_fourth_video_rolls_back_and_retry_counts_once(tmp_path):
    store = make_store(tmp_path)

    def fail(path, *args):
        fake_encoder(path, *args)
        if path.name == "wrist.mp4":
            raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        store.save(payload(), images(), 10.0, encoder=fail)
    assert {p.name for p in tmp_path.iterdir()} == {"collection.json"}
    saved = store.save(payload(), images(), 10.0, encoder=fake_encoder)
    assert store.save(payload(), images(), 10.0, encoder=fail) == saved
    assert store.count == 1


def test_resume_keeps_prior_episodes_and_rejects_other_quantity_or_task(tmp_path):
    store = make_store(tmp_path / "task8")
    first = store.save(payload(), images(), 10.0, encoder=fake_encoder)
    original = (first / "instruction.txt").read_bytes()
    resumed = make_store(store.root)
    assert resumed.count == 1
    assert resumed.save(payload("second"), images(), 10.0, encoder=fake_encoder).name == "episode_0002"
    with pytest.raises(ValueError, match="differs"):
        make_store(store.root, "I02")
    wrong_quantity = deepcopy(store.contract)
    wrong_quantity["expected_ball_count"] = 5
    with pytest.raises(ValueError, match="differs"):
        Task8Store(store.root, wrong_quantity).episodes()
    old = task3_store(tmp_path / "task3")
    with pytest.raises(ValueError, match="differs"):
        Task8Store(old.root, store.contract).episodes()
    assert (first / "instruction.txt").read_bytes() == original


def test_async_quantity_session_records_next_while_saving_and_quit_drains_both(tmp_path, monkeypatch):
    store = make_store(tmp_path, "I05")
    backend = SimBackend()
    backend.home_stationary.return_value = True
    cameras, clock = FourManualCameras(), Mock(return_value=0.0)
    session = AsyncCameraSession(backend, store, cameras, monotonic=clock)
    started, release = blocked_writer(monkeypatch, store)
    try:
        record(session, cameras, clock, value=17)
        submit(session, clock)
        assert started.wait(1)
        first = session.save_jobs[0]
        record(session, cameras, clock, value=83)
        assert not first.future.done()
        assert backend.follow_count == 10
        submit(session, clock)
        session.tick(["q"])
        assert session.running
        release.set()
        wait_until(session, lambda: not session.running)
        assert store.count == 2
        assert store.latest()["instruction_id"] == "T08-I05"
    finally:
        release.set()
        session.close()


def test_final_episode_stops_after_fifty_and_full_restart_never_connects_hardware(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    for i in range(49):
        store.save(payload(str(i)), images(), 10.0, encoder=fake_encoder)
    backend = SimBackend()
    backend.home_stationary.return_value = True
    cameras, clock = FourManualCameras(), Mock(return_value=0.0)
    session = AsyncCameraSession(backend, store, cameras, monotonic=clock)
    try:
        record(session, cameras, clock)
        submit(session, clock)
        wait_until(session, lambda: not session.running)
        assert store.count == 50
    finally:
        session.close()
    with pytest.raises(ValueError, match="50 episode slots"):
        store.save(payload("extra"), images(), 10.0, encoder=fake_encoder)
    run = Mock()
    monkeypatch.setattr(tool, "run_collection", run)
    monkeypatch.setattr(tool, "collection_contract", lambda _args: store.contract)
    assert tool.main(["--root", str(tmp_path), "--execute"]) == 0
    run.assert_not_called()


@pytest.mark.parametrize("instruction", list(INSTRUCTIONS))
def test_offline_check_never_creates_directory_or_connects_and_roots_are_independent(
    tmp_path, monkeypatch, instruction
):
    root = tmp_path / "not-created"
    run = Mock()
    monkeypatch.setattr(tool, "run_collection", run)
    assert tool.main(["--root", str(root), "--instruction", instruction, "--check-config"]) == 0
    assert not root.exists()
    run.assert_not_called()
    args = tool.parse_args(["--instruction", instruction])
    assert args.root == tool.DEFAULT_ROOT / f"T08-{instruction}-{INSTRUCTIONS[instruction]['name']}"
    assert args.robot_host == "192.168.1.50"


def test_entry_passes_current_async_session_and_queue_size_to_shared_runner(tmp_path, monkeypatch):
    run = Mock(return_value=0)
    monkeypatch.setattr(tool, "run_collection", run)
    assert tool.main(["--root", str(tmp_path), "--instruction", "I03", "--max-pending-saves", "3", "--execute"]) == 0
    args, store = run.call_args.args
    factory = run.call_args.kwargs["session_factory"]
    assert factory.func is AsyncCameraSession
    assert factory.keywords == {"max_pending_saves": 3}
    assert args.instruction == "I03"
    assert store.contract["expected_ball_count"] == 3


@pytest.mark.parametrize(
    "argv",
    [
        ["--instruction", "I06"],
        ["--wrist-camera-serial", DEFAULT_CAMERAS["third"]],
        ["--max-pending-saves", "0"],
        ["--control-hz", "nan"],
    ],
)
def test_invalid_instruction_camera_or_runtime_configuration_is_rejected(argv):
    with pytest.raises(SystemExit):
        tool.parse_args(argv)
