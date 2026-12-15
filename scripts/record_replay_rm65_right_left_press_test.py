"""Simulated delayed-left-press workflow; no physical devices are opened."""

from contextlib import ExitStack
from copy import deepcopy
import json
import math
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import record_replay_rm65_dual as base
from scripts import record_replay_rm65_right_left_press as task
from scripts import rm65_dual_backend as collection
from scripts import rm65_record_replay_backend as backend
from scripts.record_replay_rm65_dual_test import FakeHardware
from scripts.record_replay_rm65_dual_test import SimBackend
from scripts.record_replay_rm65_dual_test import feedback
from scripts.rm65_smooth_follow_test import SimSmoothHardware

# These existing motion/media fixtures intentionally simulate subsecond episodes.
pytestmark = pytest.mark.usefixtures("subsecond_collection_saves")


@pytest.fixture
def raw():
    raw = base.load_settings(base.DEFAULT_CONFIG, no_cameras=True)
    base.configure_imports(raw)
    return raw


def target(raw):
    return {
        "schema_version": 1,
        "kind": "rm65_left_press_target",
        "hardware": base.hardware_contract(raw)["arms"]["left"],
        "joints_deg": (np.asarray(raw["left"]["initial_joints_deg"]) - 0.2).tolist(),
        "pose": [0.2, -0.4, 0.3, 0.0, 0.0, 0.0],
        "gripper_closed": 0.0,
        "tool_frame": {"name": "Tool", "pose": [0.0] * 6},
        "work_frame": {"name": "Base", "pose": [0.0] * 6},
    }


def plan(raw, delay=5.0):
    return {
        "target": target(raw),
        "axis": "base-z",
        "delay_s": delay,
        "depth_m": 0.005,
        "move_speed": 5,
        "press_speed": 1,
        "press_timeout_s": 45.0,
    }


def test_default_plan_is_five_seconds_and_five_mm(raw):
    assert task.DELAY_S == 5.0
    assert task.DEPTH_M == 0.005
    pose = target(raw)["pose"]
    pressed = task.press_pose(pose)
    assert np.asarray(pressed) - pose == pytest.approx([0.0, 0.0, -0.005, 0.0, 0.0, 0.0])
    rotated = pose[:3] + [math.pi / 2, 0.0, 0.0]
    delta = np.asarray(task.press_pose(rotated, "tool-z")) - rotated
    assert delta[:3] == pytest.approx([0.0, 0.005, 0.0])


@pytest.mark.parametrize("defect", ["frame", "endpoint", "joints", "gripper"])
def test_bad_target_rejected_before_hardware(raw, defect):
    data = target(raw)
    if defect == "frame":
        data["work_frame"]["pose"][5] = 0.5
    elif defect == "endpoint":
        data["hardware"]["robot_ip"] = "wrong"
    elif defect == "joints":
        data["joints_deg"][2] = 135.0
    else:
        data["gripper_closed"] = 2.0
    with pytest.raises((ValueError, RuntimeError), match="Base|differs|violation|gripper"):
        task.validate_target(data, raw)


def test_no_left_leader_is_claimed_connected_or_closed(raw, monkeypatch):
    claim = Mock()
    monkeypatch.setattr(collection, "claim", claim)
    hardware = object.__new__(collection.ArmHardware)
    hardware.arm, hardware.control = raw["left"], raw["control"]
    hardware.stack = ExitStack()
    hardware.leader = SimpleNamespace(
        connect=Mock(side_effect=AssertionError("left leader used")),
        close=Mock(side_effect=AssertionError("unopened left leader closed")),
    )
    hardware.robot = SimpleNamespace(
        connect=Mock(),
        close=Mock(),
        _robot=SimpleNamespace(
            rm_get_rm_plus_base_info=lambda: (0, {"type": 1, "dof": 1, "pos_low": [0], "pos_up": [1000]})
        ),
    )
    hardware.connect(connect_leader=False)
    hardware.stack.close()
    hardware.leader.connect.assert_not_called()
    hardware.leader.close.assert_not_called()
    assert claim.call_count == 1
    assert claim.call_args.args[1] == f"{raw['left']['robot_ip']}:{raw['left']['robot_port']}"


class NativeFake(FakeHardware):
    def __init__(self, arm, control, clock):
        super().__init__(arm, control)
        self.clock = clock
        self.streaming = True
        self.calls = []
        self.grip_generation = 0
        self.grip_pending = None
        self.latest_gripper_command = (self.grip, clock.value)
        self.pose = [0.2, -0.4, 0.3, 0.0, 0.0, 0.0]
        self.leader = SimpleNamespace(read=Mock(side_effect=AssertionError("left leader read")))

    def prepare_press(self, data, axis):
        self.data = data

    def read_joints(self):
        if self.grip_pending is not None:
            self.latest_gripper_command = (float(self.grip_pending[1]), self.clock.value)
            self.grip_pending = None
        return self.actual.copy(), self.clock.value

    def read_gripper(self):
        return self.latest_gripper_command[0], self.clock.value

    def send(self, q, grip):
        self.actual = np.asarray(q).copy()
        if grip is not None:
            self.latest_gripper_command = (float(grip), self.clock.value)
        return self.clock.value

    def native_move(self, method, destination, speed):
        self.calls.append((method, list(destination), speed, self.clock.value))
        if method == "rm_movej":
            self.actual = np.asarray(destination).copy()
            self.pose = list(self.data["pose"])
        else:
            self.pose = list(destination)
            self.actual[2] -= 0.05

    def native_state(self):
        return 0, {"joints_deg": self.actual.tolist(), "pose": self.pose}


def test_left_waits_five_seconds_then_approaches_presses_and_holds(raw, monkeypatch):
    clock = SimpleNamespace(value=1000.0)
    monkeypatch.setattr(task.time, "perf_counter", lambda: clock.value)
    hardware = NativeFake(raw["left"], raw["control"], clock)
    stream = backend.ArmStream(hardware, raw["control"], SimpleNamespace(is_set=lambda: False), Mock())
    tick = task.DelayedLeftPress(stream, {"left_press": plan(raw)})
    for elapsed in (0.0, 1.0, 4.999):
        clock.value = 1000.0 + elapsed
        assert tick(elapsed) is False
        assert hardware.calls == []
        assert hardware.actual == pytest.approx(raw["left"]["initial_joints_deg"])
    for elapsed in np.arange(5.0, 6.0, 0.11):
        clock.value = 1000.0 + elapsed
        assert tick(float(elapsed)) is False
    assert [call[0] for call in hardware.calls] == ["rm_movej", "rm_movel"]
    assert hardware.calls[0][3] == 1005.0
    assert hardware.calls[1][1] == pytest.approx(task.press_pose(target(raw)["pose"]))
    assert hardware.calls[1][2] == 1
    assert tick.phase == "hold"
    hardware.leader.read.assert_not_called()


def test_cancel_during_native_status_query_cannot_start_the_press(raw, monkeypatch):
    clock = SimpleNamespace(value=1000.0)
    monkeypatch.setattr(task.time, "perf_counter", lambda: clock.value)
    hardware = NativeFake(raw["left"], raw["control"], clock)
    cancelled = SimpleNamespace(value=False)

    def check():
        if cancelled.value:
            raise backend.CancelledError("cancelled during status query")
        return False

    stream = backend.ArmStream(hardware, raw["control"], SimpleNamespace(is_set=check), Mock())
    tick = task.DelayedLeftPress(stream, {"left_press": plan(raw)})
    original = hardware.native_state

    def native_state():
        result = original()
        if tick.stable == 2:
            cancelled.value = True
        return result

    hardware.native_state = native_state
    for elapsed in (5.0, 5.11):
        clock.value = 1000.0 + elapsed
        tick(elapsed)
    clock.value = 1005.22
    with pytest.raises(backend.CancelledError, match="status query"):
        tick(5.22)
    assert [call[0] for call in hardware.calls] == ["rm_movej"]


def test_press_waits_for_tcp_arrival_even_if_joints_are_in_tolerance(raw, monkeypatch):
    clock = SimpleNamespace(value=1000.0)
    monkeypatch.setattr(task.time, "perf_counter", lambda: clock.value)
    hardware = NativeFake(raw["left"], raw["control"], clock)
    stream = backend.ArmStream(hardware, raw["control"], SimpleNamespace(is_set=lambda: False), Mock())
    tick = task.DelayedLeftPress(stream, {"left_press": plan(raw)})
    original = hardware.native_state

    def native_state():
        planning, state = original()
        state["pose"] = list(state["pose"])
        state["pose"][2] += 0.001
        return planning, state

    hardware.native_state = native_state
    for elapsed in np.arange(5.0, 6.0, 0.11):
        clock.value = 1000.0 + elapsed
        tick(float(elapsed))
    assert tick.phase == "approach"
    assert [call[0] for call in hardware.calls] == ["rm_movej"]


class KinematicsFake:
    def __init__(self, data):
        self.target = deepcopy(data)
        self.frames = {key: deepcopy(data[key]) for key in ("tool_frame", "work_frame")}
        self.rm_algo_set_toolframe = Mock()
        self.rm_algo_set_workframe = Mock()
        self.rm_movej = Mock(side_effect=AssertionError("preflight issued motion"))
        self.rm_movel = Mock(side_effect=AssertionError("preflight issued motion"))
        self.ik_poses = []
        self.ik_fails = False

    def rm_get_current_tool_frame(self):
        return 0, self.frames["tool_frame"]

    def rm_get_current_work_frame(self):
        return 0, self.frames["work_frame"]

    def rm_algo_forward_kinematics(self, joints):
        pose = list(self.target["pose"])
        pose[2] += 0.001 * (joints[2] - self.target["joints_deg"][2])
        return pose

    def rm_algo_inverse_kinematics(self, params):
        pose = params.q_pose
        self.ik_poses.append([pose.position.x, pose.position.y, pose.position.z])
        if self.ik_fails:
            return 1, []
        q = list(self.target["joints_deg"])
        q[2] += (pose.position.z - self.target["pose"][2]) / 0.001
        return 0, q


def test_press_preflight_checks_every_half_mm_without_moving(raw):
    data = target(raw)
    robot = KinematicsFake(data)
    hardware = object.__new__(task.LeftPressHardware)
    hardware.control = raw["control"]
    hardware.sender = SimpleNamespace(_robot=robot)
    hardware.prepare_press(data, "base-z")
    assert len(robot.ik_poses) == 11
    assert robot.ik_poses[0][2] == pytest.approx(data["pose"][2])
    assert robot.ik_poses[-1][2] == pytest.approx(data["pose"][2] - 0.005)
    robot.rm_movej.assert_not_called()
    robot.rm_movel.assert_not_called()
    robot.frames["tool_frame"]["pose"][2] = 0.01
    with pytest.raises(RuntimeError, match="frame changed"):
        hardware.prepare_press(data, "base-z")


def test_unreachable_press_is_rejected_before_any_motion(raw):
    data = target(raw)
    robot = KinematicsFake(data)
    robot.ik_fails = True
    hardware = object.__new__(task.LeftPressHardware)
    hardware.control = raw["control"]
    hardware.sender = SimpleNamespace(_robot=robot)
    with pytest.raises(RuntimeError, match="press IK failed"):
        hardware.prepare_press(data, "base-z")
    robot.rm_movej.assert_not_called()
    robot.rm_movel.assert_not_called()


@pytest.mark.parametrize("stale", [False, True])
def test_native_planner_uses_control_heartbeat_while_command_is_not_streamed(raw, stale):
    dual = backend.DualArmBackend(raw, hardware_factory=FakeHardware)
    now = task.time.perf_counter()
    dual.busy = True
    dual.operation = "follow"
    dual.ready = set(base.SIDES)
    dual.deadline = math.inf
    dual.stream_started = now - 1.0
    dual.stream_samples = {
        "left": {"command_time": now - 5.0, "control_time": now - (0.3 if stale else 0.0)},
        "right": {"command_time": now},
    }
    try:
        if stale:
            with pytest.raises(RuntimeError, match="command stream is stale"):
                dual.poll()
        else:
            assert dual.poll() == []
    finally:
        dual.close()


def test_readonly_target_capture_never_homes_or_sends_motion(raw, tmp_path, monkeypatch):
    point = target(raw)
    robot = SimpleNamespace(
        rm_get_current_arm_state=lambda: (
            0,
            {"joint": point["joints_deg"], "pose": point["pose"], "err": {"err_len": 1, "err": ["0"]}},
        ),
        rm_get_current_tool_frame=lambda: (0, point["tool_frame"]),
        rm_get_current_work_frame=lambda: (0, point["work_frame"]),
    )
    hardware = SimpleNamespace(
        connect=Mock(),
        close=Mock(),
        planning_type=lambda: 0,
        read_gripper=lambda: (1000.0, 0.0),
        robot=SimpleNamespace(_robot=robot),
    )
    monkeypatch.setattr(task.time, "sleep", lambda _: None)
    saved = task.capture_target(raw, tmp_path / "point.json", hardware_factory=lambda *_: hardware)
    assert saved["pose"] == point["pose"]
    assert json.loads((tmp_path / "point.json").read_text())["joints_deg"] == point["joints_deg"]
    hardware.close.assert_called_once()


class FakeAutomaticHardware(SimSmoothHardware):
    def connect(self):
        super().connect()
        self.fail_leader = True

    def prepare_press(self, data, axis):
        self.target = data
        self.pose = data["pose"]

    def native_move(self, method, destination, speed):
        self.started = self.motion_enabled = True
        if method == "rm_movej":
            self.actual = np.asarray(destination).copy()
        else:
            self.pose = list(destination)
            self.actual[2] -= 0.05

    def native_state(self):
        return 0, {"joints_deg": self.actual.tolist(), "pose": self.pose}


def test_spawned_special_recording_saves_both_arms_and_replays_both(raw, tmp_path, monkeypatch):
    monkeypatch.setattr(base, "START_DELAY_S", 0.01)
    dual = backend.DualArmBackend(
        raw,
        hardware_factory=SimSmoothHardware,
        hardware_factories={"left": FakeAutomaticHardware},
        follow_factories={"left": task.left_press_factory},
    )
    session = task.SpecialSession(raw, tmp_path / "latest.json", dual, press_plan=plan(raw, delay=0.05))

    def until(predicate):
        deadline = task.time.perf_counter() + 10.0
        while not predicate():
            session.tick([])
            assert task.time.perf_counter() < deadline, session.phase
            task.time.sleep(0.005)

    try:
        dual.open()
        until(lambda: session.phase == "idle")
        session.tick(["s"])
        until(lambda: session.phase == "recording")
        until(lambda: any(event["phase"] == "hold" for event in session.capture.automatic_events["left"]))
        session.tick(["e"])
        until(lambda: session.phase in {"idle", "save_failed"})
        assert session.phase == "idle"
        data = json.loads(session.path.read_text())
        assert data["special_task"]["left_press_completed"] is True
        assert set(data["arms"]) == {"left", "right"}
        assert len(data["arms"]["left"]["samples"]) > 2
        assert len(data["arms"]["right"]["samples"]) > 2
        session.tick(["h"])
        until(lambda: session.phase == "replaying")
        until(lambda: session.phase == "idle")
    finally:
        dual.close()
    assert all(not process.is_alive() for process in dual.processes.values())


def test_existing_cancel_and_home_behavior_is_preserved(raw, tmp_path):
    sim = SimBackend()
    session = task.SpecialSession(raw, tmp_path / "latest.json", sim, press_plan=plan(raw))
    session.phase = "idle"
    session.tick(["s"])
    assert sim.operations[-1][0] == "home"
    sim.complete(session)
    assert sim.operations[-1][0] == "follow"
    assert sim.operations[-1][1]["left"]["left_press"]["delay_s"] == 5.0
    sim.messages.append({"kind": "started", "start_time": 10.0})
    session.tick([])
    for side in base.SIDES:
        sim.messages.extend([feedback(raw, side, 10.01), feedback(raw, side, 10.11)])
    session.tick([])
    session.tick(["d"])
    assert session.phase == "stopping"
    sim.complete(session)
    assert session.phase == "homing"
    assert not session.path.exists()


def test_default_check_is_offline_and_missing_target_blocks_execution(raw, tmp_path, monkeypatch):
    factory = Mock(side_effect=AssertionError("hardware opened"))
    monkeypatch.setattr(task, "DualArmBackend", factory)
    args = ["--left-target", str(tmp_path / "missing.json"), "--trajectory", str(tmp_path / "latest.json")]
    assert task.main([*args, "--check-config"]) == 0
    with pytest.raises(ValueError, match="target missing"):
        task.main([*args, "--execute"])
    factory.assert_not_called()
