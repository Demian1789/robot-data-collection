"""Regression tests for phase lag and lossless cross-process fault reporting."""

from collections import deque
import json
import multiprocessing as mp
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import record_replay_rm65_dual as tool
from scripts import rm65_record_replay_backend as backend
from scripts.record_replay_rm65_dual_test import FakeHardware
from scripts.record_replay_rm65_dual_test import until


@pytest.fixture
def raw():
    raw = tool.load_settings(tool.DEFAULT_CONFIG, no_cameras=True)
    tool.configure_imports(raw)
    return raw


def tracking_stream(raw, monkeypatch):
    now = 1000.0
    monkeypatch.setattr(backend.time, "perf_counter", lambda: now)
    hardware = FakeHardware(raw["left"], raw["control"])
    token = SimpleNamespace(is_set=lambda: False)
    stream = backend.ArmStream(hardware, raw["control"], token, Mock())
    hardware.streaming = True
    # Six joints must match the same historical point, not separate times.
    stream.command_history = deque((now - 0.2 + i * 0.02, stream.actual - 60 * (0.2 - i * 0.02)) for i in range(11))
    stream.previous = stream.command_history[-1][1].copy()
    stream.actual = stream.previous - 7.2  # 120 ms of phase lag at 60 deg/s.
    return stream, hardware


def test_expected_controller_lag_is_not_mistaken_for_path_departure(raw, monkeypatch):
    stream, _ = tracking_stream(raw, monkeypatch)
    stream.check(replay=True)
    assert stream.tracking["current_error_deg"] == pytest.approx(7.2)
    assert stream.tracking["path_error_deg"] < 1e-8
    assert stream.tracking["matched_lag_s"] == pytest.approx(0.12)


def test_same_time_path_match_does_not_hide_cross_joint_deviation(raw, monkeypatch):
    stream, _ = tracking_stream(raw, monkeypatch)
    stream.actual[0] += 6.0
    stream.actual[1] -= 6.0
    with pytest.raises(backend.MotionError, match="recent_path") as error:
        stream.check(replay=True)
    assert error.value.diagnostics["tracking"]["path_error_deg"] >= 6.0


def test_hard_tracking_limit_stops_even_when_recent_path_matches(raw, monkeypatch):
    stream, _ = tracking_stream(raw, monkeypatch)
    stream.command_history[0] = (999.80, stream.previous - 13.0)
    stream.actual = stream.previous - 13.0
    with pytest.raises(backend.MotionError, match="limit 12"):
        stream.check(replay=True)


def test_old_matching_point_cannot_hide_a_stalled_arm(raw, monkeypatch):
    stream, _ = tracking_stream(raw, monkeypatch)
    old = stream.actual.copy()
    stream.command_history = deque([(999.79, old), (999.95, stream.previous), (1000.0, stream.previous)])
    with pytest.raises(backend.MotionError, match="recent_path"):
        stream.check(replay=True)


def test_joint_feedback_expiration_still_stops_before_path_matching(raw, monkeypatch):
    stream, _ = tracking_stream(raw, monkeypatch)
    stream.state_time -= 0.151
    with pytest.raises(backend.MotionError, match="joint feedback expired") as error:
        stream.check(replay=True)
    assert error.value.diagnostics["state_age_ms"] == pytest.approx(151.0)


def fault_message(error="joint tracking error"):
    return {
        "side": "left",
        "stage": "replay",
        "fault_time": 123.0,
        "error": error,
        "diagnostics": {"replay": {"play_t": 2.4}, "actual_joints_deg": [0.0] * 6},
    }


def test_stop_before_queue_delivery_still_reports_the_original_cause(raw):
    dual = backend.DualArmBackend(raw, hardware_factory=FakeHardware)
    try:
        backend.store_fault(dual.faults["left"], fault_message())
        dual.stop.set()  # No Queue message has been delivered.
        with pytest.raises(backend.WorkerFailureError, match=r"left \[replay\]: joint tracking error") as error:
            dual.poll()
        assert error.value.diagnostics["faults"][0]["diagnostics"]["replay"]["play_t"] == 2.4
    finally:
        dual.close()


def test_cleanup_error_does_not_overwrite_first_fault(raw):
    dual = backend.DualArmBackend(raw, hardware_factory=FakeHardware)
    try:
        backend.store_fault(dual.faults["left"], fault_message())
        backend.store_fault(dual.faults["left"], fault_message("cleanup failed"))
        assert backend.read_fault(dual.faults["left"])["error"] == "joint tracking error"
    finally:
        dual.close()


def test_diagnostic_file_preserves_the_trajectory(raw, tmp_path):
    path = tmp_path / "latest.json"
    path.write_text("original trajectory")
    dual = backend.DualArmBackend(raw, hardware_factory=FakeHardware)
    try:
        backend.store_fault(dual.faults["left"], fault_message())
        tool.save_failure_report(
            SimpleNamespace(trajectory=path), dual, SimpleNamespace(phase="replaying"), RuntimeError("worker stopped")
        )
        report = json.loads(path.with_suffix(".replay.json").read_text())
        assert report["faults"][0]["stage"] == "replay"
        assert report["faults"][0]["error"] == "joint tracking error"
        assert path.read_text() == "original trajectory"
    finally:
        dual.close()


class BlockedCleanupHardware(FakeHardware):
    def send(self, command, grip):
        if self.arm["robot_ip"].endswith(".17"):
            self.failed = True
            raise RuntimeError("simulated replay write failure")
        return super().send(command, grip)

    def stop(self):
        if getattr(self, "failed", False):
            self.arm["cleanup_started"].set()
            self.arm["allow_cleanup"].wait(3.0)


def test_worker_failure_stops_peer_before_slow_cleanup_finishes(raw, tmp_path):
    ctx = mp.get_context("spawn")
    cleanup_started, allow_cleanup = ctx.Event(), ctx.Event()
    raw["left"]["cleanup_started"], raw["left"]["allow_cleanup"] = cleanup_started, allow_cleanup
    dual = backend.DualArmBackend(raw, hardware_factory=BlockedCleanupHardware)
    session = tool.RecordReplaySession(raw, tmp_path / "latest.json", dual)
    try:
        dual.open()
        until(session, lambda: session.phase == "idle")
        session.tick(["s"])
        with pytest.raises(backend.WorkerFailureError, match="simulated replay write failure"):
            until(session, lambda: False)
        assert dual.stop.is_set()
        assert cleanup_started.wait(1.0)
        assert not allow_cleanup.is_set()
        assert dual.processes["left"].is_alive()
    finally:
        allow_cleanup.set()
        dual.close()
