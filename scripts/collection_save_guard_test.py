"""Test the real 3-second operator boundary without scaled simulation timing."""
# ruff: noqa: SLF001

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import collect_rm65_dual_uarm
from scripts import collect_rm65_ego
from scripts import collect_ur10_task6 as task6
from scripts import collect_ur10_task7 as task7
from scripts import collection_save_guard as guard
from scripts import record_replay_rm65_dual as rm65
from scripts import record_replay_rm65_right_left_press as special
from scripts import record_replay_ur10_gello as ur10
from scripts import ur10_aligned_recorder as aligned
from scripts.collect_ur10_remaining_single_arm_test import make_store as remaining_store
from scripts.collect_ur10_task3_test import FourManualCameras
from scripts.collect_ur10_task3_test import make_store as task3_store
from scripts.collect_ur10_task4_test import make_store as task4_store
from scripts.collect_ur10_task8_test import make_store as task8_store
from scripts.collect_ur10_three_camera import ThreeCameraSession
from scripts.collect_ur10_three_camera_test import ManualCameras
from scripts.collect_ur10_three_camera_test import fake_encoder
from scripts.collect_ur10_three_camera_test import make_store as three_store
from scripts.record_replay_rm65_dual_test import SimBackend as DualBackend
from scripts.record_replay_ur10_gello_test import SimBackend
from scripts.ur10_aligned_recorder_test import TeleopEvents
from scripts.ur10_aligned_recorder_test import _install_control_loop_stubs
from scripts.ur10_aligned_recorder_test import _run_one_control_cycle
from scripts.ur10_async_camera_session import AsyncCameraSession
from scripts.ur10_async_camera_session_test import wait_until


@pytest.mark.parametrize(
    ("duration", "allowed"),
    [(0.0, False), (2.999, False), (3.0, True), (3.001, True), (float("nan"), False), (float("inf"), False)],
)
def test_shared_threshold_is_three_seconds(duration, allowed):
    assert guard.MIN_EPISODE_SAVE_S == 3.0
    notify = Mock()
    assert guard.can_save_episode(duration, notify=notify) is allowed
    assert notify.called is not allowed


def test_formal_dual_arm_collector_uses_the_same_three_second_default():
    assert collect_rm65_dual_uarm.MIN_EPISODE_SAVE_S == guard.MIN_EPISODE_SAVE_S == 3.0


def camera_session(kind, root, monkeypatch):
    backend = SimBackend()
    backend.home_stationary.return_value = True
    clock = Mock(return_value=100.0)
    if kind == "trajectory":
        return (
            ur10.RecordReplaySession(backend, root / "latest.json", ur10.DEFAULT_HOME, 25, monotonic=clock),
            None,
            clock,
        )
    stores = {
        "task3": task3_store,
        "task4": task4_store,
        "task6": lambda root: remaining_store(task6, root),
        "task7": lambda root: remaining_store(task7, root),
        "task8": task8_store,
        "three": three_store,
    }
    store = stores[kind](root)
    original = store.save
    monkeypatch.setattr(store, "save", lambda *args: original(*args, encoder=fake_encoder))
    cameras = ManualCameras() if kind == "three" else FourManualCameras()
    session_type = ThreeCameraSession if kind == "three" else AsyncCameraSession
    return session_type(backend, store, cameras, monotonic=clock), cameras, clock


def advance(session, cameras, clock, seconds, keys=()):
    clock.return_value = session.started + seconds
    if cameras is not None and cameras.recording:
        for name in session.store.contract["cameras"]:
            cameras.capture.add_camera_frame(name, clock.return_value, np.zeros((48, 64, 3), dtype=np.uint8))
    session.tick(keys)


@pytest.mark.parametrize("kind", ["task3", "task4", "task6", "task7", "task8", "three", "trajectory"])
@pytest.mark.parametrize("save_at", [3.0, 3.2])
def test_repeated_early_saves_keep_recording_and_only_a_new_press_after_three_seconds_saves(
    tmp_path, monkeypatch, kind, save_at
):
    session, cameras, clock = camera_session(kind, tmp_path, monkeypatch)
    try:
        session.tick(["s"])
        assert session.phase == "recording"
        stops = session.backend.stop.call_count
        for i in range(1, 75):
            advance(session, cameras, clock, i * 0.04, ["e"])
            assert session.phase == "recording"
        advance(session, cameras, clock, 2.999, ["e"])
        assert session.backend.follow_count == 75
        assert session.backend.stop.call_count == stops
        if cameras:
            assert cameras.recording
            assert session.store.count == 0
            assert not list(tmp_path.glob("episode_*"))
        # Ignored saves are never scheduled for later. Continue normally past 3s.
        if save_at > 3.0:
            for t in (3.04, 3.08, 3.12, 3.16):
                advance(session, cameras, clock, t)
                assert session.phase == "recording"
                if cameras:
                    assert session.store.count == 0
        advance(session, cameras, clock, save_at, ["e"])
        assert session.phase != "recording"
        if cameras:
            wait_until(session, lambda: session.store.count == 1)
            assert session.store.latest()["duration_s"] == pytest.approx(save_at)
        else:
            assert session.path.is_file()
            assert session.saved[-1].t == pytest.approx(save_at)
    finally:
        if cameras:
            session.close()


@pytest.mark.parametrize("kind", ["task3", "task6", "task7", "three", "trajectory"])
def test_waiting_after_input_failure_does_not_make_a_frozen_short_episode_saveable(tmp_path, monkeypatch, kind):
    session, cameras, clock = camera_session(kind, tmp_path, monkeypatch)
    try:
        session.tick(["s"])
        for i in range(1, 13):
            advance(session, cameras, clock, i * 0.04)
        session.input_unavailable("simulated input loss")
        pending = list(session.pending)
        clock.return_value = session.started + 30.0
        session.tick(["e"])
        assert session.phase == "input_failed"
        assert session.pending == pending
        if cameras:
            assert session.store.count == 0
        else:
            assert not session.path.exists()
        session.tick(["d"])
        assert not session.pending
    finally:
        if cameras:
            session.close()


@pytest.mark.parametrize("keys", [["q"], ["q", "e"], ["d", "e"]])
def test_short_recording_never_blocks_quit_or_discard(tmp_path, monkeypatch, keys):
    session, cameras, clock = camera_session("task8", tmp_path, monkeypatch)
    try:
        session.tick(["s"])
        advance(session, cameras, clock, 0.04, keys)
        assert not session.pending
        assert not cameras.recording
        assert session.store.count == 0
        assert not session.save_jobs
        if "q" in keys:
            assert not session.running
    finally:
        session.close()


@pytest.mark.parametrize("kind", ["dual", "special", "ego"])
def test_rm65_save_guard_runs_before_cancelling_workers_or_ending_camera_capture(tmp_path, kind):
    raw = rm65.load_settings(rm65.DEFAULT_CONFIG, no_cameras=True)
    clock, backend = Mock(return_value=100.0), DualBackend()
    cameras = Mock(recording=True)
    if kind == "ego":
        store = Mock(root=tmp_path, count=0)
        store.latest.return_value = None
        session = collect_rm65_ego.EgoSession(raw, store, backend, cameras, monotonic=clock)
    elif kind == "special":
        session = special.SpecialSession(raw, tmp_path / "latest.json", backend, press_plan={}, monotonic=clock)
    else:
        session = rm65.RecordReplaySession(raw, tmp_path / "latest.json", backend, monotonic=clock)
    try:
        session.record_started(100.0)
        for duration in (0.0, 2.0, 2.999):
            clock.return_value = 100.0 + duration
            session.key("e")
            assert session.phase == "recording"
            assert session.stop_action is None
            assert backend.cancel_count == 0
            cameras.end.assert_not_called()
        clock.return_value = 103.0
        session.key("e")
        assert session.phase == "stopping"
        assert session.stop_action == "save"
        assert backend.cancel_count == 1
    finally:
        if kind == "ego":
            session.close()


@pytest.mark.parametrize("duration", [2.999, 3.0])
def test_aligned_save_key_continues_control_before_boundary_and_requests_reset_only_when_allowed(monkeypatch, duration):
    stop = threading.Event()

    def apply_events(teleop_events, events, **_kwargs):
        if teleop_events.get(TeleopEvents.END_EPISODE):
            events.update(end_current_episode=True, exit_early=True, episode_end_reason="end_episode")

    _install_control_loop_stubs(monkeypatch, stop_event=stop, apply_events=apply_events)
    monkeypatch.setattr(aligned.time, "perf_counter", lambda: 100.0 + duration)
    teleop = SimpleNamespace(
        is_input_ready=lambda: True,
        get_connection_generation=lambda: 0,
        read_control_sample=lambda: ({TeleopEvents.END_EPISODE: True}, {"linear_x.vel": 1.0}),
    )
    robot = SimpleNamespace(send_action=Mock(return_value={}))
    capture = Mock()
    events = {"is_recording": True, "episode_started_at": 100.0, "stop_recording": False}
    _run_one_control_cycle(
        teleop=teleop,
        events=events,
        stop_event=stop,
        capture=capture,
        robot=robot,
        episode_gated_teleop=True,
        auto_reset_after_episode_end=True,
    )
    assert bool(events.get("exit_early")) == (duration >= 3.0)
    assert bool(events.get("auto_reset_after_episode_end")) == (duration >= 3.0)
    assert robot.send_action.called == (duration < 3.0)
    assert capture.add_action.called == (duration < 3.0)


def test_aligned_capture_ignores_early_save_without_queueing_and_accepts_later_new_save(monkeypatch):
    clock = [100.0]
    events = {"episode_end_reason": None}
    capture = aligned.EpisodeCaptureBuffer()
    ignored = []

    def sleep(_seconds):
        elapsed = round(clock[0] - 100.0, 3)
        if elapsed in (1.0, 2.999, 3.0):
            ignored.append(not events.get("exit_early") and capture._active)
        if elapsed == 0.0:
            clock[0] = 101.0
            events.update(exit_early=True, end_current_episode=True)
        elif elapsed == 1.0:
            clock[0] = 102.999
            events.update(exit_early=True, end_current_episode=True)
        elif elapsed == 2.999:
            clock[0] = 103.0  # No new save: must still record.
        else:
            clock[0] = 103.2
            events.update(exit_early=True, end_current_episode=True)

    monkeypatch.setattr(aligned.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(aligned.time, "sleep", sleep)
    reason = aligned._capture_episode(
        capture=capture,
        camera_names=[],
        events=events,
        event_lock=threading.Lock(),
        stop_event=threading.Event(),
        control_time_s=0,
    )
    assert reason == "manual"
    assert all(ignored)
    assert clock[0] == 103.2
    assert "episode_started_at" not in events
