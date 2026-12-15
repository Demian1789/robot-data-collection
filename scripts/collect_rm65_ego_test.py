"""Episode transaction, controls, timestamps and spawned dual-arm simulation tests."""

from copy import deepcopy
import json
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import collect_rm65_ego as tool
from scripts import collection_episode_store
from scripts import rm65_ego_episode as storage
from scripts.record_replay_rm65_dual_test import SimBackend
from scripts.record_replay_rm65_dual_test import feedback
from scripts.record_replay_rm65_dual_test import trajectory
from scripts.record_replay_rm65_right_left_press_test import FakeAutomaticHardware
from scripts.record_replay_rm65_right_left_press_test import plan
from scripts.rm65_camera_errors import CameraStreamError
from scripts.rm65_smooth_follow_test import SimSmoothHardware
from scripts.ur10_aligned_recorder import EpisodeCaptureBuffer
from scripts.ur10_aligned_recorder import TimestampedSample

# These existing motion/media fixtures intentionally simulate subsecond episodes.
pytestmark = pytest.mark.usefixtures("subsecond_collection_saves")


@pytest.fixture
def raw():
    settings, _ = tool.load_configuration(tool.parse_args([]))
    return settings


def frames(start=10.0):
    return [
        TimestampedSample(start + t, np.full((48, 64, 3), i, dtype=np.uint8))
        for i, t in enumerate((0.01, 0.04, 0.105, 0.14, 0.19))
    ]


def data(raw, recording_id="first"):
    result = trajectory(raw)
    result["recording_id"] = recording_id
    return result


def dummy_encoder(path, _frames, _times, _fps):
    path.write_bytes(b"stand-in video; transaction tests do not exercise the codec")


def store_at(raw, root, press_plan=None):
    store = storage.EpisodeStore(root, storage.collection_contract(raw, press_plan))
    store.initialize()
    return store


def test_twenty_successes_persist_across_restarts_and_never_overwrite(raw, tmp_path):
    store = store_at(raw, tmp_path)
    for i in range(20):
        store = storage.EpisodeStore(tmp_path, storage.collection_contract(raw))
        assert store.count == i
        saved = store.save(data(raw, str(i)), frames(), 10.0, encoder=dummy_encoder)
        assert saved.name == f"episode_{i + 1:04d}"
    original = (tmp_path / "episode_0001/trajectory.json").read_bytes()
    with pytest.raises(ValueError, match="20 episode slots"):
        store.save(data(raw, "twenty-first"), frames(), 10.0, encoder=dummy_encoder)
    assert store.count == 20
    assert (tmp_path / "episode_0001/trajectory.json").read_bytes() == original


def test_encode_failure_cannot_commit_and_retry_is_idempotent(raw, tmp_path):
    store = store_at(raw, tmp_path)

    def broken(path, *_args):
        path.write_bytes(b"incomplete video")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        store.save(data(raw), frames(), 10.0, encoder=broken)
    assert store.count == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["collection.json"]
    saved = store.save(data(raw), frames(), 10.0, encoder=dummy_encoder)
    assert store.save(data(raw), frames(), 10.0, encoder=broken) == saved
    assert store.count == 1


def test_retry_after_rename_fsync_error_cannot_duplicate(raw, tmp_path, monkeypatch):
    store = store_at(raw, tmp_path)
    real_sync = collection_episode_store.sync_directory

    def fail_root(path):
        if Path(path) == store.root:
            raise OSError("directory sync failed")
        real_sync(path)

    monkeypatch.setattr(collection_episode_store, "sync_directory", fail_root)
    with pytest.raises(OSError, match="directory sync"):
        store.save(data(raw), frames(), 10.0, encoder=dummy_encoder)
    assert store.count == 1
    monkeypatch.setattr(collection_episode_store, "sync_directory", real_sync)
    assert store.save(data(raw), frames(), 10.0, encoder=dummy_encoder).name == "episode_0001"
    assert store.count == 1


@pytest.mark.parametrize("defect", ["serial", "mode", "hardware"])
def test_resume_rejects_different_hardware_camera_or_mode(raw, tmp_path, defect):
    store = store_at(raw, tmp_path)
    contract = deepcopy(store.contract)
    if defect == "serial":
        contract["cameras"]["ego"] = "another camera"
    elif defect == "mode":
        contract["mode"] = "left-press"
    else:
        contract["hardware"]["arms"]["left"]["robot_ip"] = "another arm"
    with pytest.raises(ValueError, match="differs"):
        storage.EpisodeStore(tmp_path, contract).episodes()


def test_incomplete_directory_is_rejected_and_stale_staging_does_not_count(raw, tmp_path):
    store = store_at(raw, tmp_path)
    (tmp_path / ".pending-crash").mkdir()
    assert store.count == 0
    (tmp_path / "episode_0001").mkdir()
    with pytest.raises(ValueError, match="incomplete"):
        store.episodes()


def test_real_video_uses_native_host_times_with_both_actual_arm_paths(raw, tmp_path):
    import av

    store = store_at(raw, tmp_path)
    samples = [TimestampedSample(9.9, frames()[0].value), *frames(), TimestampedSample(10.3, frames()[0].value)]
    saved = store.save(data(raw), samples, 10.0)
    times = json.loads((saved / "ego_timestamps.json").read_text())["frames"]
    expected = [s.timestamp_s - 10.0 for s in frames()]
    assert [t["t"] for t in times] == pytest.approx(expected)
    with av.open(str(saved / "ego.mp4")) as video:
        decoded = list(video.decode(video=0))
    assert [float(f.pts * f.time_base) for f in decoded] == pytest.approx(expected, abs=0.002)
    recorded = json.loads((saved / "trajectory.json").read_text())
    tool.base.validate_trajectory(recorded, raw)
    for side in tool.base.SIDES:
        assert recorded["arms"][side] == data(raw)["arms"][side]
        assert (
            recorded["arms"][side]["samples"][0]["joints_deg"]
            != recorded["arms"][side]["samples"][0]["command_joints_deg"]
        )


@pytest.mark.parametrize("times", [(0.01,), (0.01, 0.18), (0.01, 0.01, 0.19), (0.1, 0.05, 0.19)])
def test_missing_or_invalid_camera_frames_never_consume_slot(raw, tmp_path, times):
    store = store_at(raw, tmp_path)
    samples = [TimestampedSample(10 + t, frames()[0].value) for t in times]
    with pytest.raises(ValueError, match="ego"):
        store.save(data(raw), samples, 10.0, encoder=dummy_encoder)
    assert store.count == 0


class FakeCameras:
    def __init__(self, *, realtime=False):
        self.capture = EpisodeCaptureBuffer()
        self.recording = self.closed = False
        self.realtime, self.last = realtime, 0.0
        self.error = None

    def connect(self):
        self.check()

    def begin(self):
        self.recording = True
        self.capture.begin(["ego"])
        self.last = time.perf_counter()

    def check(self):
        if self.error:
            raise CameraStreamError(self.error)
        now = time.perf_counter()
        if self.realtime and self.recording and now - self.last >= 1 / 30:
            self.capture.add_camera_frame("ego", now, np.zeros((48, 64, 3), dtype=np.uint8))
            self.last = now

    def end(self, *, strict=False):
        self.recording = False
        self.capture.end()

    def close(self):
        self.closed = True


def make_session(raw, tmp_path):
    store = store_at(raw, tmp_path)
    cameras, backend = FakeCameras(), SimBackend()
    session = tool.EgoSession(raw, store, backend, cameras)
    backend.messages.append({"kind": "connected"})
    session.tick([])
    backend.complete(session)
    return session, backend, cameras


def start(session, backend, cameras):
    session.tick(["s"])
    backend.complete(session)
    backend.messages.append({"kind": "started", "start_time": 10.0})
    session.tick([])
    for t in (0.01, 0.10, 0.20):
        for side in tool.base.SIDES:
            backend.messages.append(feedback(session.raw, side, 10.0 + t))
    for sample in frames():
        cameras.capture.add_camera_frame("ego", sample.timestamp_s, sample.value)
    session.tick([])


@pytest.mark.parametrize("key", ["d", "q"])
def test_discard_and_quit_write_no_episode_or_video(raw, tmp_path, key):
    session, backend, cameras = make_session(raw, tmp_path)
    try:
        start(session, backend, cameras)
        session.tick([key])
        if key == "d":
            backend.complete(session)
            backend.complete(session)
            assert session.phase == "idle"
            assert [op for op, _ in backend.operations] == ["home", "home", "follow", "home"]
        session.close()
        assert session.store.count == 0
        assert cameras.capture.counts() == ({}, 0)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["collection.json"]
    finally:
        session.close()


def wait_until(session, predicate, timeout=10.0):
    deadline = time.perf_counter() + timeout
    while not predicate():
        session.tick([])
        assert time.perf_counter() < deadline, session.phase
        time.sleep(0.005)


def test_subsecond_simulation_save_then_home(raw, tmp_path):
    session, backend, cameras = make_session(raw, tmp_path)
    try:
        start(session, backend, cameras)
        session.tick(["e"])
        assert session.phase == "stopping"
        assert backend.cancel_count == 1
        backend.complete(session)
        wait_until(session, lambda: session.phase != "saving")
        assert session.phase == "homing"
        backend.complete(session)
        assert session.phase == "idle"
        assert session.saved_count == 1
        assert session.saved["duration_s"] == pytest.approx(0.2)
        assert cameras.capture.counts() == ({}, 0)
    finally:
        session.close()


@pytest.mark.parametrize("retry", [False, True])
def test_save_failure_retains_buffers_for_retry_or_discard(raw, tmp_path, monkeypatch, retry):
    session, backend, cameras = make_session(raw, tmp_path)
    real_save = session.store.save
    monkeypatch.setattr(session.store, "save", Mock(side_effect=OSError("disk full")))
    try:
        start(session, backend, cameras)
        session.tick(["e"])
        backend.complete(session)
        wait_until(session, lambda: session.phase == "save_failed")
        assert session.saved_count == 0
        assert len(session.frames) == 5
        assert session.capture is not None
        if retry:
            monkeypatch.setattr(session.store, "save", real_save)
            session.tick(["e"])
            wait_until(session, lambda: session.phase != "saving")
        else:
            session.tick(["d"])
        backend.complete(session)
        assert session.phase == "idle"
        assert session.capture is session.frames is None
        assert session.store.count == int(retry)
    finally:
        session.close()


def test_q_during_committed_save_finishes_only_the_submitted_episode(raw, tmp_path):
    session, backend, cameras = make_session(raw, tmp_path)
    try:
        start(session, backend, cameras)
        session.tick(["e"])
        backend.complete(session)
        session.tick(["q"])
        session.close()
        assert session.store.count == session.saved_count == 1
        assert backend.operations[-1][0] == "follow"  # No home command after Q.
    finally:
        session.close()


def test_missing_camera_fails_before_opening_or_moving_arms(raw, tmp_path):
    session, backend, cameras = make_session(raw, tmp_path)
    backend.open = Mock()
    cameras.error = "ego not connected"
    args = SimpleNamespace()
    keys = SimpleNamespace(connect=Mock(), disconnect=Mock())
    with pytest.raises(CameraStreamError, match="ego not connected"):
        tool.run_session(raw, args, session.store, keys, backend, cameras, session)
    backend.open.assert_not_called()
    keys.connect.assert_not_called()
    assert cameras.closed
    assert session.store.count == 0


def test_camera_fault_during_teleop_stops_backend_before_releasing_cameras(raw, tmp_path):
    stopped = []

    class AutoBackend(SimBackend):
        def open(self):
            self.messages.append({"kind": "connected"})

        def begin(self, operation, payload=None):
            super().begin(operation, payload)
            if operation == "home":
                self.busy = False
                self.messages.append({"kind": "completed"})
            else:
                self.messages.append({"kind": "started", "start_time": time.perf_counter() + 0.1})

        def close(self):
            stopped.append("arms")

    class FaultCamera(FakeCameras):
        def check(self):
            if self.recording:
                raise CameraStreamError("ego disconnected during teleop")

        def close(self):
            assert stopped == ["arms"]
            stopped.append("camera")

    store = store_at(raw, tmp_path)
    backend, cameras = AutoBackend(), FaultCamera()
    session = tool.EgoSession(raw, store, backend, cameras)
    keys = SimpleNamespace(connect=Mock(), disconnect=Mock(), poll=lambda: ["s"] if session.phase == "idle" else [])
    with pytest.raises(CameraStreamError, match="during teleop"):
        tool.run_session(raw, SimpleNamespace(), store, keys, backend, cameras, session)
    assert stopped == ["arms", "camera"]
    assert store.count == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["collection.json"]


def test_final_camera_drain_can_fail_a_save_instead_of_silently_omitting_frames(monkeypatch):
    camera = object.__new__(tool.ProcessCameras)
    camera.capture = EpisodeCaptureBuffer()
    monkeypatch.setattr(camera, "_drain", Mock(side_effect=CameraStreamError("final ring overrun")))
    for strict in (False, True):
        camera.recording = True
        camera.capture.begin(["ego"])
        if strict:
            with pytest.raises(CameraStreamError, match="final ring overrun"):
                camera.end(strict=True)
        else:
            camera.end()
        assert not camera.recording


def test_immediate_q_after_e_preserves_the_save_requested_before_workers_stop(raw, tmp_path):
    session, backend, cameras = make_session(raw, tmp_path)
    try:
        start(session, backend, cameras)
        session.tick(["e", "q"])
        assert session.phase == "stopping"
        assert not session.quit
        backend.complete(session)
        wait_until(session, lambda: session.quit)
        assert session.store.count == 1
        assert backend.operations[-1][0] == "follow"
    finally:
        session.close()


def test_twentieth_save_homes_and_exits_without_accepting_a_twenty_first(raw, tmp_path):
    store = store_at(raw, tmp_path)
    for i in range(19):
        store.save(data(raw, str(i)), frames(), 10.0, encoder=dummy_encoder)
    session, backend, cameras = make_session(raw, tmp_path)
    try:
        start(session, backend, cameras)
        session.tick(["e"])
        backend.complete(session)
        wait_until(session, lambda: session.phase != "saving")
        assert session.phase == "homing"
        assert session.saved_count == 20
        backend.complete(session)
        assert session.quit
        old_count = len(backend.operations)
        session.tick(["s"])
        assert len(backend.operations) == old_count
        assert store.count == 20
    finally:
        session.close()


@pytest.mark.parametrize("automatic", [False, True])
def test_spawned_smooth_workers_record_video_save_replay_and_discard(raw, tmp_path, monkeypatch, automatic):
    monkeypatch.setattr(tool.base, "START_DELAY_S", 0.01)
    press_plan = plan(raw, delay=0.05) if automatic else None
    options = (
        {
            "hardware_factories": {"left": FakeAutomaticHardware},
            "follow_factories": {"left": tool.press.left_press_factory},
        }
        if automatic
        else {}
    )
    backend = tool.base.DualArmBackend(raw, hardware_factory=SimSmoothHardware, **options)
    store = store_at(raw, tmp_path, press_plan)
    cameras = FakeCameras(realtime=True)
    session = tool.EgoSession(raw, store, backend, cameras, press_plan=press_plan)
    try:
        backend.open()
        wait_until(session, lambda: session.phase == "idle")
        session.tick(["s"])
        wait_until(session, lambda: session.phase == "recording")
        if automatic:
            wait_until(session, lambda: any(e["phase"] == "hold" for e in session.capture.automatic_events["left"]))
        wait_until(session, lambda: all(len(session.capture.samples[s]) >= 6 for s in tool.base.SIDES))
        session.tick(["e"])
        wait_until(session, lambda: session.phase in {"idle", "save_failed"})
        assert session.phase == "idle"
        assert store.count == 1
        if automatic:
            assert session.saved["special_task"]["left_press_completed"]
        else:
            assert session.saved["arms"]["right"]["command_timing"]["mean_ms"] == pytest.approx(20, abs=8)
        session.tick(["h"])
        wait_until(session, lambda: session.phase == "replaying")
        wait_until(session, lambda: session.phase == "idle")
        session.tick(["s"])
        wait_until(session, lambda: session.phase == "recording")
        session.tick(["d"])
        wait_until(session, lambda: session.phase == "idle")
        assert store.count == 1
    finally:
        backend.close()
        session.close()
    assert all(not process.is_alive() for process in backend.processes.values())


def test_default_cli_is_readonly_ego_only_and_full_collection_never_opens_hardware(raw, tmp_path, monkeypatch):
    unused = tmp_path / "new-output"
    assert tool.main(["--root", str(unused), "--check-config"]) == 0
    assert not unused.exists()
    assert raw["cameras"] == {"ego": "152122078389"}
    store = store_at(raw, tmp_path / "full")
    for i in range(20):
        store.save(data(raw, str(i)), frames(), 10.0, encoder=dummy_encoder)
    make_backend = Mock(side_effect=AssertionError("hardware opened"))
    monkeypatch.setattr(tool.base, "DualArmBackend", make_backend)
    assert tool.main(["--root", str(store.root), "--execute"]) == 0
    make_backend.assert_not_called()
