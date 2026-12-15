"""Check task identity, four-camera media and the 100-episode sequential quota."""

from copy import deepcopy
import json
from unittest.mock import Mock

import pytest

from scripts import collect_ur10_task4 as tool
from scripts.collect_ur10_task3_test import FourManualCameras
from scripts.collect_ur10_task3_test import images
from scripts.collect_ur10_task3_test import make_store as task3_store
from scripts.collect_ur10_three_camera_test import fake_encoder
from scripts.collect_ur10_three_camera_test import payload
from scripts.record_replay_ur10_gello_test import SimBackend
from scripts.ur10_async_camera_session import AsyncCameraSession
from scripts.ur10_async_camera_session_test import blocked_writer
from scripts.ur10_async_camera_session_test import record
from scripts.ur10_async_camera_session_test import submit
from scripts.ur10_async_camera_session_test import wait_until
from scripts.ur10_task4_episode import DEFAULT_CAMERAS
from scripts.ur10_task4_episode import INSTRUCTIONS
from scripts.ur10_task4_episode import Task4Store
from scripts.ur10_task4_episode import collection_contract

# These existing motion/media fixtures intentionally simulate subsecond episodes.
pytestmark = pytest.mark.usefixtures("subsecond_collection_saves")


def make_store(root, instruction="I01"):
    args = tool.parse_args(["--root", str(root), "--instruction", instruction])
    contract = collection_contract(args)
    contract["camera_shape"] = [48, 64, 3]
    store = Task4Store(root, contract)
    store.initialize()
    return store


@pytest.mark.parametrize("instruction", list(INSTRUCTIONS))
def test_real_four_videos_and_labels_follow_existing_sequential_definition(tmp_path, instruction):
    import av

    store = make_store(tmp_path, instruction)
    path = store.save(payload(), images(), 10.0)
    meta = json.loads((path / "episode.json").read_text())
    trajectory = json.loads((path / "trajectory.json").read_text())
    assert meta["task_id"] == trajectory["task_id"] == "T04"
    assert meta["instruction_id"] == trajectory["instruction_id"] == "T04-" + instruction
    assert (path / "instruction.txt").read_text().strip() == meta["task"] == trajectory["task"]
    original_config = (tool.ROOT / "config/data_collection/ur10-gello-sequential-placement-keypad.toml").read_text()
    assert '"' + meta["task"] + '"' in original_config
    assert store.capacity == 100
    assert set(path.iterdir()) == {path / name for name in store.files}
    for name, samples in images().items():
        expected = [s.timestamp_s - 10 for s in samples]
        with av.open(str(path / f"{name}.mp4")) as video:
            actual = [float(f.pts * f.time_base) for f in video.decode(video=0)]
        assert actual == pytest.approx(expected, abs=0.002)
        stamps = json.loads((path / f"{name}_timestamps.json").read_text())
        assert [f["t"] for f in stamps["frames"]] == pytest.approx(expected)


@pytest.mark.parametrize("missing", list(DEFAULT_CAMERAS))
def test_missing_view_never_commits_a_sequential_episode(tmp_path, missing):
    store, views = make_store(tmp_path), images()
    del views[missing]
    encoder = Mock()
    with pytest.raises(ValueError, match=missing):
        store.save(payload(), views, 10.0, encoder=encoder)
    encoder.assert_not_called()
    assert store.count == 0


def test_fourth_video_failure_rolls_back_and_retry_commits_once(tmp_path):
    store = make_store(tmp_path)

    def fail(path, *args):
        fake_encoder(path, *args)
        if path.name == "wrist.mp4":
            raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        store.save(payload(), images(), 10.0, encoder=fail)
    assert store.count == 0
    assert {p.name for p in tmp_path.iterdir()} == {"collection.json"}
    saved = store.save(payload(), images(), 10.0, encoder=fake_encoder)
    assert store.save(payload(), images(), 10.0, encoder=fail) == saved
    assert store.count == 1


def test_resume_rejects_a_different_order_or_task_without_relabelling(tmp_path):
    store = make_store(tmp_path / "task4")
    path = store.save(payload(), images(), 10.0, encoder=fake_encoder)
    original = (path / "instruction.txt").read_bytes()
    with pytest.raises(ValueError, match="differs"):
        make_store(store.root, "I02")
    old = task3_store(tmp_path / "task3")
    with pytest.raises(ValueError, match="differs"):
        Task4Store(old.root, store.contract).episodes()
    wrong_steps = deepcopy(store.contract)
    wrong_steps["sequence_steps"].reverse()
    with pytest.raises(ValueError, match="differs"):
        Task4Store(store.root, wrong_steps).episodes()
    assert (path / "instruction.txt").read_bytes() == original


@pytest.mark.parametrize("previous_count", [49, 99])
def test_session_continues_after_fifty_and_stops_at_one_hundred(tmp_path, previous_count):
    store = make_store(tmp_path)
    for i in range(previous_count):
        store.save(payload(str(i)), images(), 10.0, encoder=fake_encoder)
    backend = SimBackend()
    backend.home_stationary.return_value = True
    cameras = FourManualCameras()
    clock = Mock(return_value=0.0)
    session = AsyncCameraSession(backend, store, cameras, monotonic=clock)
    try:
        record(session, cameras, clock)
        submit(session, clock)
        wait_until(session, lambda: not session.save_jobs)
        assert session.saved_count == store.count == previous_count + 1
        assert session.running == (previous_count < 99)
        if session.running:
            session.tick(["s"])
            assert session.phase == "recording"
    finally:
        session.close()


def test_next_task4_episode_records_while_prior_save_is_blocked(tmp_path, monkeypatch):
    store = make_store(tmp_path)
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
        assert store.latest()["instruction_id"] == "T04-I01"
    finally:
        release.set()
        session.close()


def test_full_one_hundred_does_not_connect_hardware_or_accept_an_extra_save(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    for i in range(100):
        store.save(payload(str(i)), images(), 10.0, encoder=fake_encoder)
    with pytest.raises(ValueError, match="100 episode slots"):
        store.save(payload("extra"), images(), 10.0, encoder=fake_encoder)
    run = Mock()
    monkeypatch.setattr(tool, "run_collection", run)
    monkeypatch.setattr(tool, "collection_contract", lambda _args: store.contract)
    assert tool.main(["--root", str(tmp_path), "--execute"]) == 0
    run.assert_not_called()


@pytest.mark.parametrize("instruction", list(INSTRUCTIONS))
def test_check_config_is_read_only_and_uses_separate_instruction_roots(tmp_path, monkeypatch, instruction):
    root = tmp_path / "not-created"
    run = Mock()
    monkeypatch.setattr(tool, "run_collection", run)
    assert tool.main(["--root", str(root), "--instruction", instruction, "--check-config"]) == 0
    assert not root.exists()
    run.assert_not_called()
    args = tool.parse_args(["--instruction", instruction])
    assert args.root.parent == tool.DEFAULT_ROOT
    assert args.root.name.startswith("T04-" + instruction)
    assert args.robot_host == "192.168.1.50"


def test_invalid_instruction_or_duplicate_view_is_rejected():
    with pytest.raises(SystemExit):
        tool.parse_args(["--instruction", "I03"])
    with pytest.raises(SystemExit):
        tool.parse_args(["--wrist-camera-serial", DEFAULT_CAMERAS["third"]])
