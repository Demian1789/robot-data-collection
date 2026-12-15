"""Exercise capture while a real transactional writer is deliberately blocked."""

import json
import threading
import time
from unittest.mock import Mock

import numpy as np
import pytest

from scripts.collect_ur10_task3_test import FourManualCameras
from scripts.collect_ur10_task3_test import make_store
from scripts.collect_ur10_three_camera_test import fake_encoder
from scripts.record_replay_ur10_gello_test import SimBackend
from scripts.ur10_async_camera_session import AsyncCameraSession
from scripts.ur10_task3_episode import DEFAULT_CAMERAS

# These existing motion/media fixtures intentionally simulate subsecond episodes.
pytestmark = pytest.mark.usefixtures("subsecond_collection_saves")


def make_session(root, *, limit=2):
    store = make_store(root)
    backend = SimBackend()
    backend.home_stationary.return_value = True
    cameras = FourManualCameras()
    clock = Mock(return_value=0.0)
    session = AsyncCameraSession(backend, store, cameras, max_pending_saves=limit, monotonic=clock)
    return session, backend, cameras, clock


def record(session, cameras, clock, value=17):
    session.tick(["s"])
    assert session.phase == "recording"
    for t in (0.04, 0.08, 0.12, 0.16, 0.20):
        clock.return_value = session.started + t
        for name in DEFAULT_CAMERAS:
            cameras.capture.add_camera_frame(name, clock.return_value, np.full((48, 64, 3), value, dtype=np.uint8))
        session.tick([])


def submit(session, clock):
    clock.return_value += 0.04
    session.tick(["e"])


def wait_until(session, predicate):
    deadline = time.perf_counter() + 5
    while not predicate():
        session.tick([])
        time.sleep(0.002)
        assert time.perf_counter() < deadline


def blocked_writer(monkeypatch, store):
    original = store.save
    started, release = threading.Event(), threading.Event()

    def save(*args):
        started.set()
        assert release.wait(5), "test did not release writer"
        return original(*args, encoder=fake_encoder)

    monkeypatch.setattr(store, "save", save)
    return started, release


def test_terminal_progress_counts_a_pending_episode_only_after_it_commits(tmp_path, monkeypatch, capsys):
    session, _, cameras, clock = make_session(tmp_path)
    started, release = blocked_writer(monkeypatch, session.store)
    try:
        record(session, cameras, clock)
        submit(session, clock)
        assert started.wait(1)
        assert session.store.count == session.saved_count == 0
        queued = capsys.readouterr().out
        assert "已保存 0/50；剩余未保存 50 条；后台待保存 1 条" in queued  # noqa: RUF001
        assert "保存成功" not in queued
        release.set()
        wait_until(session, lambda: not session.save_jobs)
        assert session.store.count == session.saved_count == 1
        committed = capsys.readouterr().out
        assert "保存成功：已保存 1/50；剩余未保存 49 条；后台待保存 0 条" in committed  # noqa: RUF001
    finally:
        release.set()
        session.close()


def test_record_next_while_first_encodes_and_backpressure_keeps_two_isolated_jobs(tmp_path, monkeypatch):
    session, backend, cameras, clock = make_session(tmp_path)
    started, release = blocked_writer(monkeypatch, session.store)
    try:
        record(session, cameras, clock, value=17)
        submit(session, clock)
        assert started.wait(1)
        assert session.phase == "idle"
        assert session.saved_count == 0
        first = session.save_jobs[0]
        record(session, cameras, clock, value=83)
        assert backend.follow_count == 10
        assert not first.future.done()
        assert np.all(first.video_frames["wrist"][0].value == 17)
        submit(session, clock)
        assert len(session.save_jobs) == 2
        assert session.save_jobs[1].payload["recording_id"] != first.payload["recording_id"]
        assert np.all(session.save_jobs[1].video_frames["wrist"][0].value == 83)
        rebase_count = backend.rebase_count
        session.tick(["s"])
        assert backend.rebase_count == rebase_count
        assert not cameras.recording
        release.set()
        wait_until(session, lambda: not session.save_jobs)
        assert session.saved_count == 2
        assert session.store.count == 2
    finally:
        release.set()
        session.close()


def test_quit_waits_for_both_submitted_episodes_without_further_motion(tmp_path, monkeypatch):
    session, backend, cameras, clock = make_session(tmp_path)
    started, release = blocked_writer(monkeypatch, session.store)
    try:
        record(session, cameras, clock)
        submit(session, clock)
        assert started.wait(1)
        record(session, cameras, clock)
        submit(session, clock)
        session.tick(["q"])
        assert session.exiting
        assert session.running
        assert not cameras.recording
        moves = len(backend.commands)
        release.set()
        wait_until(session, lambda: not session.running)
        assert session.saved_count == 2
        assert session.store.count == 2
        assert len(backend.commands) == moves
    finally:
        release.set()
        session.close()


def test_discard_does_not_cancel_an_already_submitted_save(tmp_path, monkeypatch):
    session, _, cameras, clock = make_session(tmp_path)
    started, release = blocked_writer(monkeypatch, session.store)
    try:
        record(session, cameras, clock)
        submit(session, clock)
        assert started.wait(1)
        first_id = session.save_jobs[0].payload["recording_id"]
        record(session, cameras, clock)
        session.tick(["d"])
        assert not session.pending
        assert len(session.save_jobs) == 1
        release.set()
        wait_until(session, lambda: not session.save_jobs)
        meta = json.loads((session.store.episodes()[0] / "episode.json").read_text())
        assert meta["recording_id"] == first_id
        assert session.saved_count == 1
    finally:
        release.set()
        session.close()


def test_input_failure_still_stops_active_capture_while_earlier_save_runs(tmp_path, monkeypatch):
    session, backend, cameras, clock = make_session(tmp_path)
    started, release = blocked_writer(monkeypatch, session.store)
    try:
        record(session, cameras, clock)
        submit(session, clock)
        assert started.wait(1)
        record(session, cameras, clock)
        clock.return_value += 0.04
        session.input_unavailable("GELLO disconnected")
        assert session.phase == "input_failed"
        assert not cameras.recording
        backend.stop.assert_called()
        duration = session.pending[-1].t
        clock.return_value += 20.0
        session.tick(["e"])
        release.set()
        wait_until(session, lambda: not session.save_jobs)
        assert session.store.latest()["duration_s"] == pytest.approx(duration)
        assert session.saved_count == 2
    finally:
        release.set()
        session.close()


def test_background_failure_freezes_next_recording_and_retry_preserves_both_episodes(tmp_path, monkeypatch):
    session, backend, cameras, clock = make_session(tmp_path)
    original = session.store.save
    started, fail = threading.Event(), threading.Event()
    calls = []

    def once(*args):
        calls.append(args[0]["recording_id"])
        if len(calls) == 1:
            started.set()
            assert fail.wait(5)
            raise OSError("disk full")
        return original(*args, encoder=fake_encoder)

    monkeypatch.setattr(session.store, "save", once)
    try:
        record(session, cameras, clock)
        submit(session, clock)
        assert started.wait(1)
        first_id = session.save_jobs[0].payload["recording_id"]
        record(session, cameras, clock, value=83)
        second_id = session.recording_id
        clock.return_value += 0.04
        fail.set()
        wait_until(session, lambda: session.phase == "save_failed")
        assert not cameras.recording
        assert session.pending
        backend.stop.assert_called()
        assert session.saved_count == 0
        session.tick(["e"])
        wait_until(session, lambda: not session.save_jobs)
        assert session.phase == "input_failed"
        assert session.recording_id == second_id
        session.tick(["e"])
        wait_until(session, lambda: not session.save_jobs)
        ids = [json.loads((p / "episode.json").read_text())["recording_id"] for p in session.store.episodes()]
        assert ids == [first_id, second_id]
        assert session.saved_count == 2
    finally:
        fail.set()
        session.close()


def test_failed_writer_prevents_later_queued_job_from_writing_until_retry(tmp_path, monkeypatch):
    session, _, cameras, clock = make_session(tmp_path)
    original = session.store.save
    started, fail = threading.Event(), threading.Event()
    attempts = []

    def once(*args):
        attempts.append(args[0]["recording_id"])
        if len(attempts) == 1:
            started.set()
            assert fail.wait(5)
            raise OSError("disk full")
        return original(*args, encoder=fake_encoder)

    monkeypatch.setattr(session.store, "save", once)
    try:
        record(session, cameras, clock)
        submit(session, clock)
        assert started.wait(1)
        record(session, cameras, clock)
        submit(session, clock)
        fail.set()
        wait_until(session, lambda: session.phase == "save_failed")
        assert len(attempts) == 1
        assert session.saved_count == 0
        session.tick(["e"])
        wait_until(session, lambda: not session.save_jobs)
        assert len(attempts) == 3
        assert session.saved_count == 2
    finally:
        fail.set()
        session.close()


def test_quota_reserves_pending_job_instead_of_allowing_extra_recording(tmp_path, monkeypatch):
    session, backend, cameras, clock = make_session(tmp_path)
    session.capacity = 1
    started, release = blocked_writer(monkeypatch, session.store)
    try:
        record(session, cameras, clock)
        submit(session, clock)
        assert started.wait(1)
        previous = backend.rebase_count
        session.tick(["s"])
        assert backend.rebase_count == previous
        assert session.reserved_count == 1
        release.set()
        wait_until(session, lambda: not session.running)
        assert session.saved_count == 1
    finally:
        release.set()
        session.close()


def test_completed_save_does_not_clear_the_current_recording(tmp_path, monkeypatch):
    session, _, cameras, clock = make_session(tmp_path)
    started, release = blocked_writer(monkeypatch, session.store)
    try:
        record(session, cameras, clock)
        submit(session, clock)
        assert started.wait(1)
        record(session, cameras, clock, value=83)
        pending = session.pending
        started_at = session.started
        camera_counts = cameras.capture.counts()
        release.set()
        # The simulated clock is frozen here. Running another control tick
        # would advance the fake joints without advancing their timestamp.
        session.save_jobs[0].future.result(timeout=5)
        session.poll_save()
        assert session.saved_count == 1
        assert session.phase == "recording"
        assert session.pending is pending
        assert session.started == started_at
        assert cameras.recording
        assert cameras.capture.counts() == camera_counts
        submit(session, clock)
        wait_until(session, lambda: not session.save_jobs)
        assert session.saved_count == 2
    finally:
        release.set()
        session.close()


def test_quit_on_background_failure_retains_data_until_retry_succeeds(tmp_path, monkeypatch):
    session, _, cameras, clock = make_session(tmp_path)
    original = session.store.save
    calls = []

    def once(*args):
        calls.append(args[0]["recording_id"])
        if len(calls) == 1:
            raise OSError("disk full")
        return original(*args, encoder=fake_encoder)

    monkeypatch.setattr(session.store, "save", once)
    try:
        record(session, cameras, clock)
        submit(session, clock)
        wait_until(session, lambda: session.phase == "save_failed")
        session.tick(["q"])
        assert session.running
        assert len(session.save_jobs) == 1
        session.tick(["e"])
        wait_until(session, lambda: not session.running)
        assert session.saved_count == 1
        assert calls[0] == calls[1]
    finally:
        session.close()


def test_discard_failed_job_retries_later_queued_job_without_counting_failure(tmp_path, monkeypatch):
    session, _, cameras, clock = make_session(tmp_path)
    original = session.store.save
    started, fail = threading.Event(), threading.Event()
    calls = []

    def once(*args):
        calls.append(args[0]["recording_id"])
        if len(calls) == 1:
            started.set()
            assert fail.wait(5)
            raise OSError("disk full")
        return original(*args, encoder=fake_encoder)

    monkeypatch.setattr(session.store, "save", once)
    try:
        record(session, cameras, clock)
        submit(session, clock)
        assert started.wait(1)
        record(session, cameras, clock)
        submit(session, clock)
        second_id = session.save_jobs[1].payload["recording_id"]
        fail.set()
        wait_until(session, lambda: session.phase == "save_failed")
        session.tick(["d"])
        wait_until(session, lambda: not session.save_jobs)
        assert session.saved_count == 1
        assert session.store.latest()["recording_id"] == second_id
    finally:
        fail.set()
        session.close()


def test_new_commit_cannot_replace_a_replay_already_aligned_to_an_earlier_episode(tmp_path, monkeypatch):
    session, backend, cameras, clock = make_session(tmp_path)
    release = threading.Event()
    try:
        record(session, cameras, clock)
        submit(session, clock)
        wait_until(session, lambda: session.saved_count == 1)
        first_frames = session.latest_replay_frames
        started, release = blocked_writer(monkeypatch, session.store)
        record(session, cameras, clock, value=83)
        submit(session, clock)
        assert started.wait(1)
        session.tick(["h"])
        wait_until(session, lambda: session.phase == "replay_waiting")
        assert session.saved is first_frames
        release.set()
        wait_until(session, lambda: session.saved_count == 2)
        assert session.saved is first_frames
        assert backend.commands[-1] == first_frames[0]
        assert session.latest_replay_frames[0].joints_rad != first_frames[0].joints_rad
        session.tick(["d"])
        session.tick(["h"])
        assert session.saved is session.latest_replay_frames
    finally:
        release.set()
        session.close()


def test_slow_stop_keeps_real_end_time_and_allows_two_consecutive_saves(tmp_path):
    session, backend, cameras, clock = make_session(tmp_path)

    def slow_stop():
        if cameras.recording:
            for offset in (0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28):
                for name in DEFAULT_CAMERAS:
                    cameras.capture.add_camera_frame(
                        name, clock.return_value + offset, np.full((48, 64, 3), 129, dtype=np.uint8)
                    )
        clock.return_value += 0.3

    backend.stop.side_effect = slow_stop
    try:
        for value in (17, 83):
            record(session, cameras, clock, value=value)
            submit(session, clock)
            assert session.phase == "idle"
            job = session.save_jobs[-1]
            assert job.payload["duration_s"] == pytest.approx(0.24)
            assert job.replay_frames[-1].t == pytest.approx(0.24)
            assert max(np.diff([f.t for f in job.replay_frames])) < 0.15
        wait_until(session, lambda: not session.save_jobs)
        assert session.saved_count == session.store.count == 2
        for ep in session.store.episodes():
            trajectory = json.loads((ep / "trajectory.json").read_text())
            assert trajectory["duration_s"] == pytest.approx(0.24)
            for name in DEFAULT_CAMERAS:
                stamps = json.loads((ep / f"{name}_timestamps.json").read_text())["frames"]
                assert len(stamps) == 5
                assert stamps[-1]["t"] <= trajectory["duration_s"]
    finally:
        session.close()


def test_input_loss_records_last_feedback_before_blocking_stop(tmp_path):
    session, backend, cameras, clock = make_session(tmp_path)
    try:
        record(session, cameras, clock)
        clock.return_value += 0.04

        def slow_stop():
            clock.return_value += 0.3

        backend.stop.side_effect = slow_stop
        session.input_unavailable("GELLO disconnected")
        assert session.pending[-1].t == pytest.approx(0.24)
        assert not cameras.recording
        clock.return_value += 20
        session.tick(["e"])
        wait_until(session, lambda: not session.save_jobs)
        assert session.saved_count == 1
        assert session.store.latest()["duration_s"] == pytest.approx(0.24)
    finally:
        session.close()


@pytest.mark.parametrize("gap_position", ["middle", "end"])
def test_real_gap_still_rejects_homes_and_retains_fragment_until_discard(tmp_path, gap_position, capsys):
    from scripts.record_replay_ur10_gello_test import finish_motion

    session, backend, cameras, clock = make_session(tmp_path)
    try:
        record(session, cameras, clock)
        clock.return_value += 0.25
        if gap_position == "middle":
            session.tick([])
        backend.home_stationary.return_value = False
        record_id = session.recording_id
        submit(session, clock)
        assert session.phase == "homing"
        assert session.after_home == "capture_failed"
        assert session.recording_id == record_id
        assert not cameras.recording
        assert not session.save_jobs
        assert session.store.count == 0
        assert max(np.diff([f.t for f in session.pending])) > 0.15
        original = list(session.pending)
        finish_motion(session)
        assert session.phase == "capture_failed"
        assert session.pending == original
        homes = backend.home_count
        session.tick(["e"])
        assert backend.home_count == homes
        assert session.pending == original
        session.tick(["s"])
        assert session.phase == "capture_failed"
        assert session.pending == original
        output = capsys.readouterr().out
        assert "最大间隔" in output
        expected_source = "follow" if gap_position == "middle" else "final"
        assert f"source={expected_source}" in output
        assert ("endpoint_read_ms=" in output) == (gap_position == "end")
        assert "D" in output
        backend.home_stationary.return_value = True
        session.tick(["d"])
        assert not session.pending
        session.tick(["s"])
        assert session.phase == "recording"
        assert session.recording_id != record_id
    finally:
        session.close()


def test_failed_endpoint_read_still_stops_robot_and_never_saves(tmp_path):
    session, backend, cameras, clock = make_session(tmp_path)
    try:
        record(session, cameras, clock)
        backend.measured = Mock(side_effect=RuntimeError("RTDE disconnected"))
        previous_stops = backend.stop.call_count
        with pytest.raises(RuntimeError, match="RTDE disconnected"):
            submit(session, clock)
        assert backend.stop.call_count == previous_stops + 1
        assert not session.save_jobs
        assert session.saved_count == 0
    finally:
        session.close()
