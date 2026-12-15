"""Offline tests; the SDK and serial devices are never opened."""

from copy import deepcopy
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import collection_episode_store
from scripts import record_replay_rm65_dual as tool
from scripts import rm65_record_replay_backend as backend

# These existing motion/media fixtures intentionally simulate subsecond episodes.
pytestmark = pytest.mark.usefixtures("subsecond_collection_saves")


@pytest.fixture
def raw():
    raw = tool.load_settings(tool.DEFAULT_CONFIG, no_cameras=True)
    tool.configure_imports(raw)
    return raw


def trajectory(raw):
    data = {
        "schema_version": 1,
        "robot_type": "rm65_dual",
        "trajectory_source": "measured_joint_feedback",
        "hardware": tool.hardware_contract(raw),
        "duration_s": 0.2,
        "arms": {},
    }
    for side in tool.SIDES:
        initial = np.asarray(raw[side]["initial_joints_deg"])
        data["arms"][side] = {
            "samples": [
                {
                    "t": t,
                    "joints_deg": (initial + t).tolist(),
                    "command_joints_deg": (initial + t + 0.2).tolist(),
                    "command_t": t,
                    "gripper_feedback_t": t,
                    "gripper_actual_closed": 0.0,
                }
                for t in (0.0, 0.1, 0.2)
            ],
            "gripper_events": [{"t": 0.0, "closed": 0.0}, {"t": 0.1, "closed": 1.0}],
        }
    return data


class SimBackend:
    def __init__(self):
        self.busy = False
        self.operations = []
        self.messages = []
        self.cancel_count = 0

    def begin(self, operation, payload=None):
        assert not self.busy
        self.busy = True
        self.operations.append((operation, payload))

    def cancel(self):
        self.cancel_count += 1

    def poll(self):
        result, self.messages = self.messages, []
        return result

    def complete(self, session):
        self.busy = False
        self.messages.append({"kind": "completed"})
        session.tick([])


def make_session(raw, tmp_path):
    sim = SimBackend()
    clock = Mock(return_value=0.0)
    session = tool.RecordReplaySession(raw, tmp_path / "latest.json", sim, monotonic=clock)
    sim.messages.append({"kind": "connected"})
    session.tick([])
    sim.complete(session)
    return session, sim, clock


def start_recording(session, sim, start=10.0):
    session.tick(["s"])
    sim.complete(session)
    sim.messages.append({"kind": "started", "start_time": start})
    session.tick([])


def feedback(raw, side, stamp, *, command=0.0, grip=0.0):
    return {
        "kind": "sample",
        "side": side,
        "state_time": stamp,
        "command_time": stamp,
        "gripper_time": stamp,
        "gripper_command_time": stamp,
        "joints_deg": raw[side]["initial_joints_deg"],
        "command_joints_deg": [command] * 6,
        "gripper_closed": grip,
        "gripper_actual_closed": grip,
    }


def test_startup_home_and_start_barrier(raw, tmp_path):
    session, sim, _ = make_session(raw, tmp_path)
    assert session.phase == "idle"
    assert [op for op, _ in sim.operations] == ["home"]
    session.tick(["s"])
    assert session.phase == "homing"
    assert session.capture is None
    sim.complete(session)
    assert session.phase == "anchoring"
    assert sim.operations[-1][0] == "follow"


def test_save_waits_for_both_stops_then_uses_measured_feedback(raw, tmp_path):
    session, sim, _ = make_session(raw, tmp_path)
    start_recording(session, sim)
    for stamp in (10.01, 10.09, 10.17):
        sim.messages.extend(feedback(raw, side, stamp, command=50.0, grip=float(stamp > 10.1)) for side in tool.SIDES)
    session.tick([])
    session.tick(["e"])
    assert session.phase == "stopping"
    assert not session.path.exists()
    # The final stopped feedback must be included before serialization.
    sim.messages.extend(feedback(raw, side, 10.2, command=50.0, grip=1.0) for side in tool.SIDES)
    sim.complete(session)
    data = json.loads(session.path.read_text())
    assert session.phase == "homing"
    assert data["arms"]["left"]["samples"][-1]["t"] == pytest.approx(0.2)
    assert data["arms"]["left"]["samples"][-1]["joints_deg"] == raw["left"]["initial_joints_deg"]
    assert data["arms"]["left"]["samples"][-1]["command_joints_deg"] == [50.0] * 6
    assert len(data["arms"]["left"]["gripper_events"]) == 2


def test_replay_home_align_countdown_and_auto_home(raw, tmp_path):
    session, sim, clock = make_session(raw, tmp_path)
    session.saved = trajectory(raw)
    session.tick(["h"])
    sim.complete(session)
    assert session.phase == "aligning"
    assert sim.operations[-1][1]["left"]["joints_deg"] == trajectory(raw)["arms"]["left"]["samples"][0]["joints_deg"]
    sim.complete(session)
    clock.return_value = 2.99
    session.tick(["h", "e"])
    assert session.phase == "replay_waiting"
    clock.return_value = 3.0
    session.tick([])
    assert session.phase == "replaying"
    sim.complete(session)
    assert session.phase == "homing"
    sim.complete(session)
    assert session.phase == "idle"
    assert session.saved is not None


@pytest.mark.parametrize("phase", ["replaying", "aligning", "recording", "anchoring"])
def test_discard_cancels_active_operation_before_home(raw, tmp_path, phase):
    session, sim, _ = make_session(raw, tmp_path)
    session.phase, sim.busy = phase, True
    session.tick(["d"])
    assert sim.cancel_count == 1
    assert session.phase == "stopping"
    sim.complete(session)
    assert session.phase == "homing"
    assert sim.operations[-1][0] == "home"


def test_discard_countdown_and_quit_never_start_replay(raw, tmp_path):
    session, sim, clock = make_session(raw, tmp_path)
    session.phase, session.replay_at = "replay_waiting", 10.0
    clock.return_value = 11.0
    session.tick(["d"])
    assert session.phase == "homing"
    session.tick(["q"])
    assert session.quit
    assert all(op != "replay" for op, _ in sim.operations)


def test_start_discard_preserves_previous_successful_save(raw, tmp_path):
    session, sim, _ = make_session(raw, tmp_path)
    session.saved = trajectory(raw)
    tool.atomic_save(session.path, session.saved)
    before = session.path.read_bytes()
    start_recording(session, sim)
    session.tick(["d"])
    sim.complete(session)
    assert session.path.read_bytes() == before


def test_failed_save_retains_memory_and_retries_without_moving(raw, tmp_path, monkeypatch):
    session, sim, _ = make_session(raw, tmp_path)
    session.unsaved = trajectory(raw)
    session.phase = "save_failed"
    save = tool.atomic_save
    monkeypatch.setattr(tool, "atomic_save", Mock(side_effect=OSError("disk full")))
    session.tick(["e"])
    assert session.phase == "save_failed"
    assert not sim.busy
    assert session.unsaved
    monkeypatch.setattr(tool, "atomic_save", save)
    session.tick(["e"])
    assert session.phase == "homing"
    assert session.path.exists()


def test_capture_deduplicates_cached_feedback_and_uses_independent_arm_times(raw):
    capture = tool.Capture(raw, 10.0)
    for side, offset in (("left", 0.01), ("right", 0.02)):
        first = feedback(raw, side, 10.0 + offset)
        capture.add(first)
        capture.add(first)
        capture.add(feedback(raw, side, 10.1 + offset))
    data = capture.finish()
    assert len(data["arms"]["left"]["samples"]) == 2
    assert data["arms"]["left"]["samples"][0]["t"] == pytest.approx(0.01)
    assert data["arms"]["right"]["samples"][0]["t"] == pytest.approx(0.02)


def test_gripper_events_follow_gripper_write_time(raw):
    capture = tool.Capture(raw, 10.0)
    for side in tool.SIDES:
        capture.add(feedback(raw, side, 10.01, grip=0.0))
        message = feedback(raw, side, 10.11, grip=1.0)
        message["gripper_command_time"] = 10.08
        capture.add(message)
    data = capture.finish()
    assert data["arms"]["left"]["gripper_events"][1]["t"] == pytest.approx(0.08)


def test_capture_keeps_each_sent_command_when_joint_feedback_is_cached(raw):
    capture = tool.Capture(raw, 10.0)
    for side in tool.SIDES:
        message = feedback(raw, side, 10.01)
        for command_t in (10.02, 10.04, 10.06):
            message["command_time"] = command_t
            capture.add(message)
        message["state_time"] = 10.08
        capture.add(message)
    data = capture.finish()
    for side in tool.SIDES:
        arm = data["arms"][side]
        assert len(arm["commands"]) == 3
        assert len(arm["samples"]) == 2
        assert arm["command_timing"]["mean_ms"] == pytest.approx(20.0)
        assert arm["command_timing"]["overruns"] == 0


@pytest.mark.parametrize("defect", ["nan", "time", "gap", "limit", "calibration", "swap", "gripper", "source"])
def test_bad_recordings_rejected_before_connect(raw, defect):
    data = trajectory(raw)
    if defect == "nan":
        data["arms"]["left"]["samples"][0]["joints_deg"][0] = float("nan")
    elif defect == "time":
        data["arms"]["left"]["samples"][1]["t"] = 0.0
    elif defect == "gap":
        data["duration_s"] = 2.0
    elif defect == "limit":
        data["arms"]["left"]["samples"][1]["joints_deg"][2] = 135.0
    elif defect == "calibration":
        data["hardware"]["arms"]["left"]["robot_gripper_open"] = 0
    elif defect == "swap":
        data["hardware"]["arm_order"] = ["right", "left"]
    elif defect == "gripper":
        data["arms"]["left"]["gripper_events"][1]["closed"] = 2.0
    elif defect == "source":
        data["trajectory_source"] = "commands"
    with pytest.raises(ValueError, match="finite|must|gaps|violation|match|fraction|requires"):
        tool.validate_trajectory(data, raw)


def test_legal_teleop_speed_uses_original_timing_and_requested_speed(raw):
    data = trajectory(raw)
    initial = np.array(data["arms"]["left"]["samples"][0]["joints_deg"])
    for frame in data["arms"]["left"]["samples"]:
        frame["joints_deg"] = (initial - 60 * frame["t"]).tolist()
    timing = tool.replay_timing(data, raw, 1.0)
    assert timing["duration_s"] == pytest.approx(0.2)
    assert timing["play_times"] == pytest.approx(timing["record_times"])
    assert timing["limited_segments"] == 0
    slower = tool.replay_timing(data, raw, 0.5)
    assert slower["duration_s"] == pytest.approx(0.4)


def test_one_short_feedback_interval_only_stretches_that_interval(raw):
    data = trajectory(raw)
    initial = np.array(data["arms"]["left"]["samples"][0]["joints_deg"])
    data["arms"]["left"]["samples"] = [
        {"t": 0.0, "joints_deg": initial.tolist()},
        {"t": 0.01, "joints_deg": (initial - 2.72).tolist()},
        {"t": 0.1, "joints_deg": (initial - 2.72).tolist()},
        {"t": 0.2, "joints_deg": (initial - 2.72).tolist()},
    ]
    timing = tool.replay_timing(data, raw, 1.0)
    assert timing["duration_s"] == pytest.approx(0.2 + 2.72 / 75.0 - 0.01)
    assert timing["limited_segments"] == 1
    assert timing["play_times"][1] == pytest.approx(2.72 / 75.0)
    # The pause and later motion retain their original lengths, for both arms.
    assert np.diff(timing["play_times"])[1:] == pytest.approx(np.diff(timing["record_times"])[1:])


def test_common_time_mapping_preserves_both_paths_and_velocity_bounds(raw):
    data = trajectory(raw)
    for side, speed in (("left", 120.0), ("right", 60.0)):
        initial = np.array(data["arms"][side]["samples"][0]["joints_deg"])
        for frame in data["arms"][side]["samples"]:
            frame["joints_deg"] = (initial - speed * frame["t"]).tolist()
    timing = tool.replay_timing(data, raw, 1.0)
    assert timing["duration_s"] == pytest.approx(0.32)
    assert float(np.interp(0.1, timing["record_times"], timing["play_times"])) == pytest.approx(0.16)
    for side in tool.SIDES:
        frames = data["arms"][side]["samples"]
        q = np.array([f["joints_deg"] for f in frames])
        t = np.array([f["t"] for f in frames])
        play_t = np.interp(t, timing["record_times"], timing["play_times"])
        assert np.max(np.abs(np.diff(q, axis=0) / np.diff(play_t)[:, None])) <= 75.0 + 1e-8


def test_local_timing_obeys_per_joint_collection_limits(raw):
    raw["control"]["max_velocity_deg_s"][0] = 0.5
    timing = tool.replay_timing(trajectory(raw), raw, 1.0)
    assert timing["duration_s"] == pytest.approx(0.4)


def test_atomic_write_failure_keeps_existing_file(tmp_path, monkeypatch):
    path = tmp_path / "latest.json"
    path.write_text("old")
    monkeypatch.setattr(collection_episode_store.os, "replace", Mock(side_effect=OSError("replace failed")))
    with pytest.raises(OSError, match="replace failed"):
        tool.atomic_save(path, {"new": 1})
    assert path.read_text() == "old"
    assert list(tmp_path.iterdir()) == [path]


class FakeLeader:
    def __init__(self, arm):
        self.count = 0
        self.arm = arm

    def read(self):
        self.count += 1
        trigger = self.arm["leader_gripper_closed"] if self.count % 20 >= 10 else self.arm["leader_gripper_open"]
        return np.full(6, 1000.0 + min(self.count, 12)), trigger

    def check_health(self):
        pass


class FakeHardware:
    """Used in spawned workers too; implements no SDK/serial operations."""

    def __init__(self, arm, control):
        self.arm, self.control = arm, control
        self.leader = FakeLeader(arm)
        self.actual = np.asarray(arm["initial_joints_deg"], dtype=float)
        self.grip = float(arm["robot_gripper_open"])
        self.started = False

    def connect(self):
        pass

    def prepare_home(self):
        pass

    def home(self, token):
        token.is_set()
        self.actual = np.asarray(self.arm["initial_joints_deg"], dtype=float)

    def open_gripper(self, token):
        token.is_set()
        self.grip = self.arm["robot_gripper_open"]

    def read_joints(self):
        return self.actual.copy(), time.perf_counter()

    def read_gripper(self):
        return self.grip, time.perf_counter()

    def send(self, command, grip):
        self.actual = np.asarray(command).copy()
        if grip is not None:
            self.grip = grip
        return time.perf_counter()

    def stop(self):
        pass

    def close(self):
        pass


class FaultHardware(FakeHardware):
    def send(self, command, grip):
        if self.arm["robot_ip"].endswith(".17"):
            raise RuntimeError("simulated left write failure")
        return super().send(command, grip)


def until(session, predicate, timeout=10.0):
    deadline = time.perf_counter() + timeout
    while not predicate():
        session.tick([])
        if time.perf_counter() > deadline:
            pytest.fail(f"timed out in phase {session.phase}")
        time.sleep(0.005)


@pytest.mark.parametrize("smoothing", [False, True])
def test_spawned_dual_workers_record_save_reload_and_replay(raw, tmp_path, monkeypatch, smoothing):
    monkeypatch.setattr(tool, "START_DELAY_S", 0.02)
    raw = deepcopy(raw)
    raw["control"]["trajectory_smoothing"] = smoothing
    dual = backend.DualArmBackend(raw, hardware_factory=FakeHardware)
    session = tool.RecordReplaySession(raw, tmp_path / "latest.json", dual)
    try:
        dual.open()
        until(session, lambda: session.phase == "idle")
        session.tick(["s"])
        until(session, lambda: session.phase == "recording")
        until(session, lambda: all(len(session.capture.samples[s]) >= 5 for s in tool.SIDES))
        session.tick(["e"])
        until(session, lambda: session.phase in {"idle", "save_failed"})
        assert session.phase == "idle"
        session.saved = tool.validate_trajectory(json.loads(session.path.read_text()), raw)
        session.tick(["h"])
        until(session, lambda: session.phase == "replaying")
        until(session, lambda: session.phase == "idle")
    finally:
        dual.close()
    assert all(not p.is_alive() for p in dual.processes.values())


def test_fault_on_one_spawned_worker_stops_both(raw, tmp_path):
    raw = deepcopy(raw)
    raw["control"]["trajectory_smoothing"] = False
    dual = backend.DualArmBackend(raw, hardware_factory=FaultHardware)
    session = tool.RecordReplaySession(raw, tmp_path / "latest.json", dual)
    try:
        dual.open()
        until(session, lambda: session.phase == "idle")
        session.tick(["s"])
        with pytest.raises(RuntimeError, match="worker|write failure"):
            until(session, lambda: False)
        assert dual.stop.is_set()
    finally:
        dual.close()
    assert all(not p.is_alive() for p in dual.processes.values())


def test_heartbeat_loss_interrupts_native_motion():
    token = backend.MotionToken(
        threading.Event(), threading.Event(), SimpleNamespace(value=time.perf_counter() - 1), 0.2
    )
    with pytest.raises(RuntimeError, match="heartbeat"):
        token.wait(0.01)


def test_replay_uses_continuous_interpolation_and_event_time(raw):
    hardware = FakeHardware(raw["left"], raw["control"])
    token = backend.MotionToken(threading.Event(), threading.Event(), SimpleNamespace(value=time.perf_counter()), 1.0)
    stream = backend.ArmStream(hardware, raw["control"], token, Mock())
    stream.send = Mock()
    data = trajectory(raw)
    tick = stream.replay(data["arms"]["left"], tool.replay_timing(data, raw, 0.5))
    assert tick(0.1) is False
    command, grip = stream.send.call_args.args
    assert command == pytest.approx(np.asarray(raw["left"]["initial_joints_deg"]) + 0.05)
    assert grip == raw["left"]["robot_gripper_open"]
    tick(0.2)
    assert stream.send.call_args.args[1] == raw["left"]["robot_gripper_closed"]


def test_replay_send_grid_absorbs_subcycle_clock_jitter(raw):
    data = trajectory(raw)
    initial = np.array(data["arms"]["left"]["samples"][0]["joints_deg"])
    for frame in data["arms"]["left"]["samples"]:
        frame["joints_deg"] = (initial - 75.0 * frame["t"]).tolist()
    hardware = FakeHardware(raw["left"], raw["control"])
    token = backend.MotionToken(threading.Event(), threading.Event(), SimpleNamespace(value=time.perf_counter()), 1.0)
    stream = backend.ArmStream(hardware, raw["control"], token, Mock())
    tick = stream.replay(data["arms"]["left"], tool.replay_timing(data, raw, 1.0))
    assert tick(0.001) is False
    assert tick(0.021) is False
    assert tick(0.043) is False
    assert tick(0.061) is False
    assert hardware.actual == pytest.approx(initial - 4.5)


def test_step_tracking_and_stale_feedback_prevent_writes(raw):
    hardware = FakeHardware(raw["left"], raw["control"])
    hardware.send = Mock(wraps=hardware.send)
    token = backend.MotionToken(threading.Event(), threading.Event(), SimpleNamespace(value=time.perf_counter()), 1.0)
    stream = backend.ArmStream(hardware, raw["control"], token, Mock())
    with pytest.raises(RuntimeError, match="step"):
        stream.send(stream.actual + 2.0, 1000.0)
    stream.state_time -= 1.0
    with pytest.raises(RuntimeError, match="feedback expired"):
        stream.send(stream.actual, 1000.0)
    stream.state_time = time.perf_counter()
    stream.previous[0] += 6.0
    with pytest.raises(RuntimeError, match="tracking error"):
        stream.send(stream.previous, 1000.0, replay=True)
    hardware.send.assert_not_called()


def test_default_and_check_config_never_open_hardware(raw, tmp_path, monkeypatch):
    monkeypatch.setattr(tool, "DualArmBackend", Mock(side_effect=AssertionError("hardware opened")))
    assert tool.main(["--trajectory", str(tmp_path / "absent.json")]) == 0
    assert tool.main(["--check-config", "--trajectory", str(tmp_path / "absent.json")]) == 0


@pytest.mark.parametrize("speed", ["0", "-1", "1.1", "nan", "inf"])
def test_invalid_replay_speed_rejected(speed):
    with pytest.raises(SystemExit):
        tool.parse_args(["--replay-speed", speed])
