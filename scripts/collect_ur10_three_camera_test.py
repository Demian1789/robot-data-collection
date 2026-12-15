"""Three-camera video transactions and single-arm control without physical devices."""

from copy import deepcopy
from dataclasses import replace
import json
import threading
import time
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import collect_ur10_three_camera as tool
from scripts.camera_capture_pump import CameraCapturePump
from scripts.record_replay_ur10_gello_test import SimBackend
from scripts.rm65_camera_errors import CameraStreamError
from scripts.ur10_aligned_recorder import EpisodeCaptureBuffer
from scripts.ur10_aligned_recorder import TimestampedSample
from scripts.ur10_three_camera_episode import DEFAULT_CAMERAS
from scripts.ur10_three_camera_episode import ThreeCameraStore
from scripts.ur10_three_camera_episode import collection_contract

# These existing motion/media fixtures intentionally simulate subsecond episodes.
pytestmark = pytest.mark.usefixtures("subsecond_collection_saves")


def payload(recording_id="one"):
    frames = [
        tool.base.Frame(t, (t / 10,) * 6, 1.0, tuple(tool.base.DEFAULT_HOME), (t / 10 + 0.01,) * 6)
        for t in (0.0, 0.1, 0.2)
    ]
    result = tool.base.trajectory_payload(frames, tool.base.DEFAULT_HOME, 25)
    result.update(recording_id=recording_id, duration_s=0.2, robot_type="ur10_gello")
    return result


def images(start=10.0):
    return {
        name: [
            TimestampedSample(start + t + view * 0.001, np.full((48, 64, 3), i + 30 * view, dtype=np.uint8))
            for i, t in enumerate((0.01, 0.06, 0.105, 0.15, 0.19))
        ]
        for view, name in enumerate(DEFAULT_CAMERAS)
    }


def fake_encoder(path, _frames, _times, _fps):
    path.write_bytes(b"fake video for transaction tests")


def make_store(root):
    args = tool.parse_args(["--root", str(root)])
    store = ThreeCameraStore(root, collection_contract(args))
    store.initialize()
    return store


def test_real_three_view_encoding_preserves_each_native_time_and_actual_trajectory(tmp_path):
    import av

    store = make_store(tmp_path)
    saved = store.save(payload(), images(), 10.0)
    assert sorted(p.name for p in saved.iterdir()) == sorted(store.files)
    for name, frames in images().items():
        expected = [f.timestamp_s - 10 for f in frames]
        stamps = json.loads((saved / f"{name}_timestamps.json").read_text())
        assert [f["t"] for f in stamps["frames"]] == pytest.approx(expected)
        with av.open(str(saved / f"{name}.mp4")) as video:
            actual = [float(f.pts * f.time_base) for f in video.decode(video=0)]
        assert actual == pytest.approx(expected, abs=0.002)
    trajectory = tool.base.load_trajectory(saved / "trajectory.json", tool.base.DEFAULT_HOME)
    assert len(trajectory) == 3
    assert trajectory[1].joints_rad != trajectory[1].command_joints_rad
    assert not (saved / "wrist.mp4").exists()
    assert json.loads((saved / "episode.json").read_text())["camera_serials"] == DEFAULT_CAMERAS


@pytest.mark.parametrize("missing", list(DEFAULT_CAMERAS))
def test_any_missing_view_rejects_the_entire_episode(tmp_path, missing):
    store, views = make_store(tmp_path), images()
    del views[missing]
    encoder = Mock()
    with pytest.raises(ValueError, match=missing):
        store.save(payload(), views, 10.0, encoder=encoder)
    encoder.assert_not_called()
    assert store.count == 0
    assert [p.name for p in tmp_path.iterdir()] == ["collection.json"]


def test_failure_encoding_second_view_leaves_no_partial_episode_and_retry_is_idempotent(tmp_path):
    store = make_store(tmp_path)

    def broken(path, *args):
        fake_encoder(path, *args)
        if path.name == "side_left.mp4":
            raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        store.save(payload(), images(), 10.0, encoder=broken)
    assert store.count == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["collection.json"]
    saved = store.save(payload(), images(), 10.0, encoder=fake_encoder)
    assert store.save(payload(), images(), 10.0, encoder=broken) == saved
    assert store.count == 1


def test_twenty_slots_resume_across_runs_and_full_execute_never_constructs_hardware(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    for i in range(20):
        store = ThreeCameraStore(tmp_path, store.contract)
        assert store.count == i
        store.save(payload(str(i)), images(), 10.0, encoder=fake_encoder)
    first = (tmp_path / "episode_0001/trajectory.json").read_bytes()
    with pytest.raises(ValueError, match="20 episode slots"):
        store.save(payload("twenty-one"), images(), 10.0, encoder=fake_encoder)
    assert (tmp_path / "episode_0001/trajectory.json").read_bytes() == first
    backend, camera = Mock(), Mock()
    monkeypatch.setattr(tool.base, "make_backend", backend)
    monkeypatch.setattr(tool, "ProcessCameras", camera)
    assert tool.main(["--root", str(tmp_path), "--execute"]) == 0
    backend.assert_not_called()
    camera.assert_not_called()


@pytest.mark.parametrize("field", ["robot_host", "home_tcp_pose", "cameras"])
def test_resume_rejects_changed_robot_or_camera_contract(tmp_path, field):
    store = make_store(tmp_path)
    contract = deepcopy(store.contract)
    if field == "cameras":
        contract[field]["third"] = "another serial"
    elif field == "home_tcp_pose":
        contract[field][0] += 0.01
    else:
        contract[field] = "another robot"
    with pytest.raises(ValueError, match="differs"):
        ThreeCameraStore(tmp_path, contract).episodes()


class ManualCameras:
    def __init__(self):
        self.capture = EpisodeCaptureBuffer()
        self.recording = False
        self.error = None

    def check(self):
        if self.error:
            raise CameraStreamError(self.error)

    def begin(self):
        self.capture.begin(list(DEFAULT_CAMERAS))
        self.recording = True

    def end(self, *, strict=False):
        self.recording = False
        self.capture.end()
        if strict:
            self.check()


def make_session(root):
    store, backend, cameras = make_store(root), SimBackend(), ManualCameras()
    backend.home_stationary.return_value = True
    clock = Mock(return_value=0.0)
    session = tool.ThreeCameraSession(backend, store, cameras, monotonic=clock)
    return session, backend, cameras, clock


def record(session, cameras, clock):
    session.tick(["s"])
    assert session.phase == "recording"
    for stamp in (0.04, 0.08, 0.12, 0.16, 0.20):
        clock.return_value = session.started + stamp
        for name in DEFAULT_CAMERAS:
            cameras.capture.add_camera_frame(name, clock.return_value, np.zeros((48, 64, 3), dtype=np.uint8))
        session.tick([])


def wait_save(session):
    deadline = time.perf_counter() + 5
    while session.save_future is not None:
        session.tick([])
        assert time.perf_counter() < deadline
        time.sleep(0.005)


def test_start_save_discard_replay_preserve_prior_episodes_and_three_second_countdown(tmp_path):
    session, backend, cameras, clock = make_session(tmp_path)
    try:
        record(session, cameras, clock)
        clock.return_value += 0.04
        session.tick(["e"])
        wait_save(session)
        assert session.phase == "idle"
        assert session.saved_count == 1
        old_path = session.path
        old_contents = old_path.read_bytes()
        record(session, cameras, clock)
        session.tick(["d"])
        assert session.phase == "idle"
        assert session.store.count == 1
        assert old_path.read_bytes() == old_contents
        assert cameras.capture.counts() == ({}, 0)
        session.tick(["h"])
        for _ in range(1000):
            if session.phase == "replay_waiting":
                break
            clock.return_value += session.step_period
            session.tick([])
        assert session.phase == "replay_waiting"
        assert session.replay_wait_deadline - clock.return_value == pytest.approx(3)
        for _ in range(1000):
            if session.phase == "idle":
                break
            clock.return_value += session.step_period
            session.tick([])
        assert session.phase == "idle"
        assert session.store.count == 1
        assert backend.commands
    finally:
        session.close()


@pytest.mark.parametrize("key", ["d", "q"])
def test_unsaved_recording_discard_and_quit_never_write_video_or_trajectory(tmp_path, key):
    session, backend, cameras, clock = make_session(tmp_path)
    try:
        record(session, cameras, clock)
        session.tick([key])
        session.close()
        backend.stop.assert_called()
        assert session.store.count == 0
        assert sorted(p.name for p in tmp_path.iterdir()) == ["collection.json"]
        assert cameras.capture.counts() == ({}, 0)
    finally:
        session.close()


def test_save_failure_keeps_all_three_views_for_retry_and_q_waits_for_submitted_save(tmp_path, monkeypatch):
    session, _, cameras, clock = make_session(tmp_path)
    real_save = session.store.save
    try:
        record(session, cameras, clock)
        clock.return_value += 0.04
        monkeypatch.setattr(session.store, "save", Mock(side_effect=OSError("disk full")))
        session.tick(["e"])
        wait_save(session)
        assert session.phase == "save_failed"
        assert len(session.video_frames) == 3
        assert session.store.count == 0
        monkeypatch.setattr(session.store, "save", real_save)
        session.tick(["e"])
        session.tick(["q"])
        wait_save(session)
        assert not session.running
        assert session.store.count == 1
    finally:
        session.close()


def test_feedback_gap_cannot_be_bypassed_by_retrying_save(tmp_path):
    session, _, cameras, clock = make_session(tmp_path)
    try:
        record(session, cameras, clock)
        session.pending[2] = replace(session.pending[2], t=0.3)
        session.pending = session.pending[:3]
        session.phase = "save_failed"
        for _ in range(2):
            session.tick(["e"])
            assert session.phase == "save_failed"
            assert session.unsaved is None
            assert session.store.count == 0
    finally:
        session.close()


def test_input_failure_freezes_video_and_saves_only_the_executed_fragment(tmp_path):
    session, _, cameras, clock = make_session(tmp_path)
    try:
        record(session, cameras, clock)
        clock.return_value += 0.04
        session.input_unavailable("GELLO disconnected")
        duration = session.pending[-1].t
        assert not cameras.recording
        assert session.phase == "input_failed"
        clock.return_value += 20.0
        session.tick(["e"])
        wait_save(session)
        assert session.store.latest()["duration_s"] == pytest.approx(duration)
    finally:
        session.close()


def test_twentieth_save_returns_home_then_exits(tmp_path):
    store = make_store(tmp_path)
    for i in range(19):
        store.save(payload(str(i)), images(), 10, encoder=fake_encoder)
    session, _, cameras, clock = make_session(tmp_path)
    try:
        record(session, cameras, clock)
        clock.return_value += 0.04
        session.tick(["e"])
        wait_save(session)
        assert session.saved_count == 20
        assert not session.running
        assert session.phase == "idle"
    finally:
        session.close()


class ThreadCameraSource(ManualCameras):
    def __init__(self, serials, capture, budget, *, fps):
        super().__init__()
        self.serials, self.capture, self.budget, self.fps = serials, capture, budget, fps
        self.last = 0.0
        self.threads = []
        self.closed = False

    def connect(self):
        pass

    def check(self):
        super().check()
        self.threads.append(threading.current_thread().name)
        now = time.perf_counter()
        if self.recording and now - self.last >= 1 / self.fps:
            for name in self.serials:
                self.capture.add_camera_frame(name, now, np.zeros((48, 64, 3), dtype=np.uint8))
            self.last = now

    def close(self):
        self.closed = True


def test_camera_pump_drains_in_background_and_surfaces_faults_without_a_main_thread_copy():
    source = ThreadCameraSource(DEFAULT_CAMERAS, EpisodeCaptureBuffer(), 10000, fps=30)
    camera = CameraCapturePump(source)
    try:
        camera.connect()
        camera.begin()
        deadline = time.perf_counter() + 3
        while min(source.capture.counts()[0].values()) < 3:
            camera.check()
            assert time.perf_counter() < deadline
            time.sleep(0.005)
        assert set(source.threads) == {"three-camera-capture"}
        source.error = "side_right disconnected"
        while camera.error is None:
            assert time.perf_counter() < deadline
            time.sleep(0.005)
        with pytest.raises(CameraStreamError, match="side_right"):
            camera.check()
    finally:
        camera.close()
    assert source.closed


def test_ur10_ring_preserves_frames_after_a_third_of_a_second_stall():
    source = tool.UR10ProcessCameras({"third": "serial"}, EpisodeCaptureBuffer(), 1000000, fps=30)
    slots = source.ring_slots
    source.channels["third"] = channel = {
        "frames": np.zeros((slots, 1, 1, 3), dtype=np.uint8),
        "stamps": np.zeros(slots),
        "head": Mock(value=40),
        "lock": threading.Lock(),
        "cursor": 29,
        "process": Mock(),
    }
    source.capture.begin(["third"])
    source.recording = True
    start = time.perf_counter() - 40 / 30
    try:
        for number in range(30, 41):
            slot = (number - 1) % slots
            channel["frames"][slot].fill(number)
            channel["stamps"][slot] = start + number / 30
        source.check()
        frames = source.capture.snapshot()[0]["third"]
        assert [(sample.timestamp_s, int(sample.value[0, 0, 0])) for sample in frames] == [
            (start + n / 30, n) for n in range(30, 41)
        ]
        assert channel["cursor"] == 40
        channel["head"].value += slots + 1
        with pytest.raises(CameraStreamError, match="ring overrun"):
            source.check()
    finally:
        source.events.close()


def test_absent_camera_prevents_constructing_or_opening_robot(tmp_path):
    store = make_store(tmp_path)
    args = tool.parse_args(["--root", str(tmp_path)])
    source = ThreadCameraSource(DEFAULT_CAMERAS, EpisodeCaptureBuffer(), 10000, fps=30)
    source.connect = Mock(side_effect=CameraStreamError("third not connected"))
    backend_factory = Mock()
    with pytest.raises(CameraStreamError, match="third not connected"):
        tool.run_collection(args, store, backend_factory=backend_factory, camera_factory=lambda *_a, **_kw: source)
    backend_factory.assert_not_called()
    assert source.closed
    assert store.count == 0


def test_active_camera_failure_stops_and_closes_robot_before_cameras(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    args = tool.parse_args(["--root", str(tmp_path)])
    backend, trace = SimBackend(), []
    backend.home_stationary.return_value = True
    source = ThreadCameraSource(DEFAULT_CAMERAS, EpisodeCaptureBuffer(), 1000000, fps=30)
    gc_was_enabled = tool.gc.isenabled()
    collect = Mock(side_effect=lambda: trace.append("gc"))
    monkeypatch.setattr(tool.gc, "collect", collect)

    def keys():
        assert not tool.gc.isenabled()
        if backend.rebase_count == 0:
            return ["s"]
        if backend.follow_count >= 3:
            source.error = "side_left disconnected while following"
        return []

    backend.read_keys.side_effect = keys
    backend.stop.side_effect = lambda: trace.append("stop")
    backend.close.side_effect = lambda: trace.append("robot")
    source.close = lambda: trace.append("camera")
    with pytest.raises(CameraStreamError, match="while following"):
        tool.run_collection(args, store, backend_factory=lambda _: backend, camera_factory=lambda *_a, **_kw: source)
    assert trace[-3:] == ["stop", "robot", "camera"]
    assert tool.gc.isenabled() == gc_was_enabled
    assert store.count == 0


def test_cyclic_gc_is_deferred_until_the_robot_is_idle(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    args = tool.parse_args(["--root", str(tmp_path)])
    backend = SimBackend()
    source = ThreadCameraSource(DEFAULT_CAMERAS, EpisodeCaptureBuffer(), 1000000, fps=30)
    session = Mock(running=True, phase="startup", step_period=0.0)
    session.return_home.side_effect = lambda: setattr(session, "phase", "homing")
    phases = iter(("idle", "homing", "recording", "recording", "homing", "idle"))
    collections = []

    def tick(_keys):
        assert not tool.gc.isenabled()
        new_phase = next(phases, None)
        if new_phase is None:
            return False
        session.phase = new_phase
        return True

    session.tick.side_effect = tick
    monkeypatch.setattr(tool.gc, "collect", lambda: collections.append(session.phase))
    gc_was_enabled = tool.gc.isenabled()
    try:
        tool.gc.enable()
        tool.run_collection(
            args,
            store,
            backend_factory=lambda _: backend,
            camera_factory=lambda *_a, **_kw: source,
            session_factory=lambda *_: session,
        )
        assert tool.gc.isenabled()
        assert collections == ["startup", "idle", "idle"]
    finally:
        if not gc_was_enabled:
            tool.gc.disable()


def test_cli_check_is_readonly_and_duplicate_serials_are_rejected(tmp_path):
    root = tmp_path / "not-created"
    assert tool.main(["--root", str(root), "--check-config"]) == 0
    assert not root.exists()
    with pytest.raises(SystemExit):
        tool.parse_args(["--side-left-camera-serial", DEFAULT_CAMERAS["third"]])
