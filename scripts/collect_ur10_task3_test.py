"""Verify labelled four-camera commits and reuse of the tested UR10 controller."""

from copy import deepcopy
import json
import time
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import collect_ur10_task3 as tool
from scripts.collect_ur10_three_camera import run_collection
from scripts.collect_ur10_three_camera_test import ThreadCameraSource
from scripts.collect_ur10_three_camera_test import fake_encoder
from scripts.collect_ur10_three_camera_test import payload
from scripts.record_replay_ur10_gello_test import SimBackend
from scripts.rm65_camera_errors import CameraStreamError
from scripts.ur10_aligned_recorder import EpisodeCaptureBuffer
from scripts.ur10_aligned_recorder import TimestampedSample
from scripts.ur10_async_camera_session import AsyncCameraSession
from scripts.ur10_task3_episode import DEFAULT_CAMERAS
from scripts.ur10_task3_episode import INSTRUCTIONS
from scripts.ur10_task3_episode import Task3Store
from scripts.ur10_task3_episode import collection_contract

# These existing motion/media fixtures intentionally simulate subsecond episodes.
pytestmark = pytest.mark.usefixtures("subsecond_collection_saves")


def make_store(root, instruction="I01"):
    args = tool.parse_args(["--root", str(root), "--instruction", instruction])
    contract = collection_contract(args)
    contract["camera_shape"] = [48, 64, 3]
    store = Task3Store(root, contract)
    store.initialize()
    return store


def images(start=10.0):
    return {
        name: [
            TimestampedSample(start + t + view * 0.001, np.full((48, 64, 3), 30 + view * 40, dtype=np.uint8))
            for t in (0.01, 0.06, 0.105, 0.15, 0.19)
        ]
        for view, name in enumerate(DEFAULT_CAMERAS)
    }


@pytest.mark.parametrize("instruction", list(INSTRUCTIONS))
def test_four_real_videos_preserve_native_time_feedback_and_instruction(tmp_path, instruction):
    import av

    store = make_store(tmp_path, instruction)
    saved = store.save(payload(), images(), 10.0)
    assert {p.name for p in saved.iterdir()} == set(store.files)
    for name, samples in images().items():
        expected = [s.timestamp_s - 10.0 for s in samples]
        with av.open(str(saved / f"{name}.mp4")) as video:
            actual = [float(f.pts * f.time_base) for f in video.decode(video=0)]
        assert actual == pytest.approx(expected, abs=0.002)
        stamps = json.loads((saved / f"{name}_timestamps.json").read_text())
        assert [r["t"] for r in stamps["frames"]] == pytest.approx(expected)
    meta = json.loads((saved / "episode.json").read_text())
    trajectory = json.loads((saved / "trajectory.json").read_text())
    assert meta["instruction_id"] == trajectory["instruction_id"] == "T03-" + instruction
    assert meta["task"] == trajectory["task"] == INSTRUCTIONS[instruction]["task"]
    assert (saved / "instruction.txt").read_text().strip() == meta["task"]
    frames = tool.base.load_trajectory(saved / "trajectory.json", tool.base.DEFAULT_HOME)
    assert frames[1].joints_rad != frames[1].command_joints_rad
    assert meta["camera_serials"] == DEFAULT_CAMERAS


@pytest.mark.parametrize("missing", list(DEFAULT_CAMERAS))
def test_missing_any_of_four_views_rejects_entire_save_before_encoding(tmp_path, missing):
    store = make_store(tmp_path)
    samples = images()
    del samples[missing]
    encoder = Mock()
    with pytest.raises(ValueError, match=missing):
        store.save(payload(), samples, 10.0, encoder=encoder)
    encoder.assert_not_called()
    assert store.count == 0
    assert {p.name for p in tmp_path.iterdir()} == {"collection.json"}


def test_failed_fourth_video_rolls_back_all_files_and_retry_does_not_duplicate(tmp_path):
    store = make_store(tmp_path)

    def failure(path, *args):
        fake_encoder(path, *args)
        if path.name == "wrist.mp4":
            raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        store.save(payload(), images(), 10.0, encoder=failure)
    assert store.count == 0
    assert {p.name for p in tmp_path.iterdir()} == {"collection.json"}
    saved = store.save(payload(), images(), 10.0, encoder=fake_encoder)
    assert store.save(payload(), images(), 10.0, encoder=failure) == saved
    assert store.count == 1


def test_resume_rejects_different_task_or_wrist_and_never_relabels_prior_data(tmp_path):
    store = make_store(tmp_path)
    saved = store.save(payload(), images(), 10.0, encoder=fake_encoder)
    original = (saved / "instruction.txt").read_bytes()
    for field in ["instruction_id", "task", "cameras"]:
        contract = deepcopy(store.contract)
        if field == "cameras":
            contract[field]["wrist"] = "other-wrist"
        else:
            contract[field] = "different instruction"
        with pytest.raises(ValueError, match="differs"):
            Task3Store(tmp_path, contract).episodes()
    assert (saved / "instruction.txt").read_bytes() == original


class FourManualCameras:
    def __init__(self):
        self.capture = EpisodeCaptureBuffer()
        self.recording = False

    def check(self):
        pass

    def begin(self):
        self.capture.begin(list(DEFAULT_CAMERAS))
        self.recording = True

    def end(self, *, strict=False):
        self.capture.end()
        self.recording = False


@pytest.mark.parametrize("previous_count", [19, 49])
def test_session_continues_after_twenty_but_stops_after_fifty(tmp_path, previous_count):
    store = make_store(tmp_path)
    for i in range(previous_count):
        store.save(payload(str(i)), images(), 10.0, encoder=fake_encoder)
    backend = SimBackend()
    backend.home_stationary.return_value = True
    cameras = FourManualCameras()
    clock = Mock(return_value=0.0)
    session = AsyncCameraSession(backend, store, cameras, monotonic=clock)
    try:
        session.tick(["s"])
        assert session.phase == "recording"
        for stamp in (0.04, 0.08, 0.12, 0.16, 0.20):
            clock.return_value = session.started + stamp
            for name in DEFAULT_CAMERAS:
                cameras.capture.add_camera_frame(name, clock.return_value, np.zeros((48, 64, 3), dtype=np.uint8))
            session.tick([])
        clock.return_value += 0.04
        session.tick(["e"])
        deadline = time.perf_counter() + 5
        while session.save_jobs:
            session.tick([])
            time.sleep(0.005)
            assert time.perf_counter() < deadline
        assert session.saved_count == previous_count + 1
        assert session.running == (previous_count != 49)
        assert len(json.loads(session.path.read_text())["frames"]) > 1
    finally:
        session.close()


def test_full_fifty_does_not_construct_hardware_and_extra_save_cannot_overwrite(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    for i in range(50):
        store.save(payload(str(i)), images(), 10.0, encoder=fake_encoder)
    original = (tmp_path / "episode_0001/trajectory.json").read_bytes()
    with pytest.raises(ValueError, match="50 episode slots"):
        store.save(payload("extra"), images(), 10.0, encoder=fake_encoder)
    run = Mock()
    monkeypatch.setattr(tool, "run_collection", run)
    # Match the command's real camera shape to this small-media fixture only.
    monkeypatch.setattr(tool, "collection_contract", lambda _args: store.contract)
    assert tool.main(["--root", str(tmp_path), "--execute"]) == 0
    run.assert_not_called()
    assert (tmp_path / "episode_0001/trajectory.json").read_bytes() == original


def test_missing_wrist_prevents_robot_creation_and_closes_camera_group(tmp_path):
    store = make_store(tmp_path)
    args = tool.parse_args(["--root", str(tmp_path)])
    source = ThreadCameraSource(DEFAULT_CAMERAS, EpisodeCaptureBuffer(), 10000, fps=30)
    source.connect = Mock(side_effect=CameraStreamError("wrist disconnected"))
    backend_factory = Mock()
    with pytest.raises(CameraStreamError, match="wrist"):
        run_collection(args, store, backend_factory=backend_factory, camera_factory=lambda *_a, **_kw: source)
    backend_factory.assert_not_called()
    assert source.closed
    assert store.count == 0


def test_check_config_does_not_create_data_or_construct_hardware(tmp_path, monkeypatch):
    root = tmp_path / "not-created"
    run = Mock()
    monkeypatch.setattr(tool, "run_collection", run)
    assert tool.main(["--root", str(root), "--instruction", "I03", "--check-config"]) == 0
    assert not root.exists()
    run.assert_not_called()
    with pytest.raises(SystemExit):
        tool.parse_args(["--wrist-camera-serial", DEFAULT_CAMERAS["third"]])
    with pytest.raises(SystemExit):
        tool.parse_args(["--instruction", "I04"])
