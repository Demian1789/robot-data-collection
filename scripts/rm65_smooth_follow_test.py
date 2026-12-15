"""Exercise background follow I/O with slow simulated serial/SDK devices."""

from contextlib import ExitStack
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import record_replay_rm65_dual as tool
from scripts import rm65_record_replay_backend as backend
from scripts.rm65_smooth_follow import SmoothFollowHardware


class SimLeader:
    def __init__(self, owner):
        self.owner = owner
        self.count = 0

    def read(self):
        self.owner.trace.append(("leader", threading.current_thread().name, time.perf_counter()))
        if self.owner.fail_leader:
            raise RuntimeError("simulated input failure")
        time.sleep(0.003)
        self.count += 1
        return np.full(6, 1000.0 + min(self.count, 20)), self.owner.arm["leader_gripper_open"]

    def check_health(self):
        self.owner.trace.append(("health", threading.current_thread().name, time.perf_counter()))
        time.sleep(0.050)

    def close(self):
        pass


class SimClient:
    def __init__(self, owner, role):
        self.owner, self.role = owner, role
        self._robot = self

    def note(self, name):
        self.owner.trace.append((name, threading.current_thread().name, time.perf_counter()))

    def rm_get_current_arm_state(self):
        assert self.role == "feedback"
        self.note("read_joints")
        time.sleep(self.owner.io_delay)
        if self.owner.fail_feedback:
            raise RuntimeError("simulated feedback failure")
        return 0, {"joint": self.owner.actual.tolist(), "err": {"err_len": 1, "err": ["0"]}}

    def rm_get_rm_plus_state_info(self):
        assert self.role == "feedback"
        self.note("read_gripper")
        time.sleep(self.owner.io_delay)
        return 0, {"dof_err": [0], "pos": [self.owner.grip]}

    def command_joints_deg(self, joints):
        if self.owner.streaming:
            assert self.role == "sender"
        self.note("send_joints")
        self.owner.actual = np.asarray(joints).copy()

    def command_gripper_position(self, position):
        assert self.role == "feedback"
        self.note("send_gripper")
        time.sleep(self.owner.io_delay)
        self.owner.grip = float(position)

    def stop(self):
        self.note("stop")

    def close(self):
        assert not any(thread.is_alive() for thread in self.owner.threads)


class SimSmoothHardware(SmoothFollowHardware):
    """Retains real streaming/stop code; replaces only device construction/home."""

    def __init__(self, arm, control):
        self.arm = arm
        self.control = {**control, "leader_hz": control["hz"], "leader_stale_s": control["stale_after_s"]}
        self.actual = np.asarray(arm["initial_joints_deg"])
        self.grip = float(arm["robot_gripper_open"])
        self.trace = []
        self.io_delay = 0.02
        self.fail_feedback = self.fail_leader = False
        self.stack = ExitStack()
        self.started = self.gripper_started = False

    def connect(self):
        self.streaming = False
        self.background_error = None
        self.background_stop = threading.Event()
        self.threads = []
        self.grip_pending = None
        self.grip_generation = 0
        self.grip_hold_requested = self.motion_enabled = False
        self.leader = SimLeader(self)
        self.robot, self.sender = SimClient(self, "feedback"), SimClient(self, "sender")
        self.base_info = {"pos_low": [0], "pos_up": [1000]}
        self.stack.callback(self.leader.close)
        self.stack.callback(self.robot.close)
        self.stack.callback(self.sender.close)

    def prepare_home(self):
        pass

    def home(self, token):
        token.is_set()
        self.actual = np.asarray(self.arm["initial_joints_deg"])

    def open_gripper(self, token):
        token.is_set()
        self.grip = float(self.arm["robot_gripper_open"])


@pytest.fixture
def raw():
    raw = tool.load_settings(tool.DEFAULT_CONFIG, no_cameras=True)
    tool.configure_imports(raw)
    return raw


def test_slow_serial_and_sdk_queries_do_not_run_in_joint_sender(raw):
    hardware = SimSmoothHardware(raw["left"], raw["control"])
    hardware.connect()
    stop = threading.Event()
    events = Mock()
    heartbeat = SimpleNamespace(value=time.perf_counter())
    token = backend.MotionToken(stop, threading.Event(), heartbeat, 0.2)
    try:
        hardware.start_streaming(stop, events, "sim", follow=True)
        stream = backend.ArmStream(hardware, raw["control"], token, Mock())
        follow = stream.follow()
        active_start = deadline = time.perf_counter()
        durations = []
        for _ in range(65):
            heartbeat.value = time.perf_counter()
            started = time.perf_counter()
            follow(started - active_start)
            durations.append(time.perf_counter() - started)
            deadline += 0.02
            time.sleep(max(0.0, deadline - time.perf_counter()))
        active_end = time.perf_counter()
        active = [(name, thread) for name, thread, stamp in hardware.trace if active_start < stamp < active_end]
        assert sum(name == "send_joints" for name, _ in active) == 65
        assert any(name == "health" for name, _ in active)
        for name, thread in active:
            if name in {"read_joints", "read_gripper", "send_gripper"}:
                assert thread == "rm65-sim-feedback"
            elif name in {"leader", "health"}:
                assert thread == "rm65-sim-leader"
        # Each simulated SDK read costs 20 ms and health costs 50 ms; the joint
        # sender must not wait for any of those calls.
        assert np.quantile(durations, 0.95) < 0.02
        events.put.assert_not_called()
        snapshot = hardware.end_streaming()
        assert snapshot is not None
        assert not hardware.streaming
        assert all(not thread.is_alive() for thread in hardware.threads)
        assert hardware.leader is hardware.serial_leader
    finally:
        hardware.close()


def test_replay_background_does_not_read_leader_and_gripper_is_acknowledged(raw):
    hardware = SimSmoothHardware(raw["left"], raw["control"])
    hardware.connect()
    hardware.fail_leader = True
    stop, events = threading.Event(), Mock()
    try:
        hardware.start_streaming(stop, events, "sim", follow=False)
        old_grip, old_stamp = hardware.latest_gripper_command
        sent_at = hardware.send(hardware.actual, raw["left"]["robot_gripper_closed"])
        assert hardware.latest_gripper_command == (old_grip, old_stamp)
        deadline = time.perf_counter() + 1.0
        while hardware.latest_gripper_command[1] <= sent_at:
            assert time.perf_counter() < deadline
            time.sleep(0.002)
        assert hardware.latest_gripper_command[0] == raw["left"]["robot_gripper_closed"]
        assert all(name not in {"leader", "health"} for name, _, _ in hardware.trace)
        hardware.end_streaming()
        # A new operation may restart the same handles only after old I/O stops.
        hardware.start_streaming(stop, events, "sim", follow=False)
        assert hardware.grip_pending is None
        assert hardware.motion_enabled is False
        hardware.end_streaming()
    finally:
        hardware.close()


@pytest.mark.parametrize("failure", ["fail_feedback", "fail_leader"])
def test_background_fault_trips_common_stop_and_refuses_more_commands(raw, failure):
    hardware = SimSmoothHardware(raw["left"], raw["control"])
    hardware.connect()
    stop, events = threading.Event(), Mock()
    try:
        hardware.start_streaming(stop, events, "sim", follow=True)
        setattr(hardware, failure, True)
        assert stop.wait(1.0)
        with pytest.raises(RuntimeError, match="background I/O failed"):
            hardware.send(hardware.actual, None)
        assert events.put.call_args.args[0]["side"] == "sim"
    finally:
        hardware.close()


def test_cache_tracking_compares_against_command_at_feedback_time(raw):
    hardware = SimSmoothHardware(raw["left"], raw["control"])
    hardware.connect()
    token = backend.MotionToken(threading.Event(), threading.Event(), SimpleNamespace(value=time.perf_counter()), 1.0)
    stream = backend.ArmStream(hardware, raw["control"], token, Mock())
    hardware.streaming = True
    try:
        first = stream.actual.copy()
        stream.previous = first - 6.0
        stream.command_history.append((stream.state_time + 0.08, stream.previous.copy()))
        stream.check(replay=True)  # Old feedback is compared with the old target.
        # Once the old matching path expires, holding the arm must still stop.
        stream.command_history.clear()
        stream.command_history.extend([(stream.state_time - 0.3, first), (stream.state_time, stream.previous.copy())])
        hardware.read_joints = Mock(return_value=(first, stream.state_time))
        with pytest.raises(RuntimeError, match="tracking error"):
            stream.check(replay=True)
        stream.grip_time -= 1.0
        with pytest.raises(RuntimeError, match="gripper feedback expired"):
            stream.check(replay=True)
    finally:
        hardware.streaming = False
        hardware.close()


@pytest.mark.usefixtures("subsecond_collection_saves")
def test_spawned_workers_use_background_hardware_for_record_and_replay(raw, tmp_path, monkeypatch):
    monkeypatch.setattr(tool, "START_DELAY_S", 0.01)
    dual = backend.DualArmBackend(raw, hardware_factory=SimSmoothHardware)
    session = tool.RecordReplaySession(raw, tmp_path / "latest.json", dual)

    def until(predicate):
        deadline = time.perf_counter() + 10.0
        while not predicate():
            session.tick([])
            assert time.perf_counter() < deadline, session.phase
            time.sleep(0.005)

    try:
        dual.open()
        until(lambda: session.phase == "idle")
        session.tick(["s"])
        until(lambda: session.phase == "recording")
        until(lambda: all(len(session.capture.samples[side]) >= 5 for side in tool.SIDES))
        session.tick(["e"])
        until(lambda: session.phase in {"idle", "save_failed"})
        assert session.phase == "idle"
        for side in tool.SIDES:
            arm = session.saved["arms"][side]
            assert len(arm["commands"]) > len(arm["samples"])
            assert arm["command_timing"]["mean_ms"] == pytest.approx(20.0, abs=8.0)
        session.tick(["h"])
        until(lambda: session.phase == "replaying")
        until(lambda: session.phase == "idle")
    finally:
        dual.close()
    assert all(not process.is_alive() for process in dual.processes.values())
