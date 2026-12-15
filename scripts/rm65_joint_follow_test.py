"""Read-only encoder tests and simulated per-joint follow diagnostics."""
# Inject reader internals to avoid opening real serial devices; check Chinese output.
# ruff: noqa: SLF001, RUF001

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import record_replay_rm65_dual as tool
from scripts import rm65_record_replay_backend as backend
from scripts.record_replay_rm65_dual_test import FakeHardware
from scripts.record_replay_rm65_dual_test import feedback
from scripts.record_replay_rm65_dual_test import make_session
from scripts.rm65_smooth_follow_test import SimLeader
from scripts.rm65_smooth_follow_test import SimSmoothHardware


@pytest.fixture
def raw():
    raw = tool.load_settings(tool.DEFAULT_CONFIG, no_cameras=True)
    tool.configure_imports(raw)
    return raw


@pytest.mark.parametrize("jump", [[-91, 645, -545, 0, -38, 2, 1], [-582, 962, -292, -111, 403, -293, -266]])
def test_idle_reanchor_accepts_logged_reposition_but_active_jump_guard_remains(raw, jump):
    from uarm_rm65 import teleop

    values = np.array([2000] * 6 + [3806])
    reader = object.__new__(teleop.UArmReader)
    reader.config = SimpleNamespace(gripper_id=7)
    reader._ids = tuple(range(1, 8))
    reader._previous_raw = values.copy()
    reader._unwrapped = values.copy()
    reader._reader = SimpleNamespace(
        txRxPacket=lambda: teleop.scs.COMM_SUCCESS,
        isAvailable=lambda *args: True,
        getData=lambda motor_id, *args: int(values[motor_id - 1]),
    )
    values += np.asarray(jump)
    with pytest.raises(RuntimeError, match="implausible U-Arm encoder jump"):
        reader.read()
    reader.reset_tracking()
    joints, trigger = reader.read()
    assert joints == pytest.approx(values[:6])
    assert trigger == values[-1]
    values[2] += 600
    with pytest.raises(RuntimeError, match="implausible U-Arm encoder jump"):
        reader.read()


class IdleMovedLeader(SimLeader):
    def __init__(self, owner):
        super().__init__(owner)
        self.position = 1000.0
        self.previous = None
        self.resets = 0

    def reset_tracking(self):
        self.previous = None
        self.resets += 1

    def read(self):
        if self.previous is not None and abs(self.position - self.previous) > 512:
            raise RuntimeError("implausible U-Arm encoder jump")
        self.previous = self.position
        return np.full(6, self.position), self.owner.arm["leader_gripper_open"]


def test_background_restarts_reset_passive_reader_only_after_threads_stop(raw):
    import threading

    hardware = SimSmoothHardware(raw["left"], raw["control"])
    hardware.connect()
    leader = IdleMovedLeader(hardware)
    hardware.leader = leader
    stop, events = threading.Event(), Mock()
    try:
        hardware.start_streaming(stop, events, "sim", follow=True)
        assert leader.resets == 1
        with pytest.raises(RuntimeError, match="already active"):
            hardware.start_streaming(stop, events, "sim", follow=True)
        assert leader.resets == 1
        hardware.end_streaming()
        leader.position += 1000.0
        hardware.start_streaming(stop, events, "sim", follow=True)
        assert leader.resets == 2
        assert hardware.latest_leader[0] == pytest.approx(np.full(6, 2000.0))
        hardware.end_streaming()
        events.put.assert_not_called()
    finally:
        hardware.close()


def test_j3_limit_hold_is_reported_while_j4_continues_following(raw):
    raw["control"]["trajectory_smoothing"] = False
    hardware = FakeHardware(raw["left"], raw["control"])
    ticks = np.full(6, 1000.0)
    hardware.leader = SimpleNamespace(
        read=lambda: (ticks.copy(), raw["left"]["leader_gripper_open"]), check_health=lambda: None
    )
    emit = Mock()
    stream = backend.ArmStream(hardware, raw["control"], SimpleNamespace(is_set=lambda: False), emit)
    follow = stream.follow()
    ticks[2] -= 100
    ticks[3] += 50
    follow(0.0)
    assert stream.follow_context["held_joints"] == [3]
    assert stream.follow_context["requested_deg"][2] > 134.0
    assert hardware.actual[2] == raw["left"]["initial_joints_deg"][2]
    assert hardware.actual[3] < raw["left"]["initial_joints_deg"][3]
    events = [call for call in emit.call_args_list if call.args[0] == "joint_limit_hold"]
    assert len(events) == 1
    assert events[0].kwargs["details"][0]["joint"] == 3
    ticks[2] = 1050.0
    follow(0.02)
    assert stream.follow_context["held_joints"] == []
    assert hardware.actual[2] < raw["left"]["initial_joints_deg"][2]


def test_live_joint_status_shows_input_goal_command_feedback_and_hold(raw, tmp_path, capsys):
    session, _, _ = make_session(raw, tmp_path)
    session.joint_status = True
    capsys.readouterr()
    message = feedback(raw, "left", 10.0)
    message["follow"] = {
        "leader_delta_deg": [0.0, 0.0, -10.0, 4.0, 0.0, 0.0],
        "requested_deg": [0.0, 0.0, 140.0, 5.0, 0.0, 0.0],
        "held_joints": [3],
    }
    session.show_joint_status(message)
    session.show_joint_status(message)
    output = capsys.readouterr().out
    assert output.count("left：") == 1
    assert "J3 主臂Δ=-10.00° 请求=140.00°" in output
    assert "J4 主臂Δ=+4.00° 请求=5.00°" in output
    assert "指令=" in output
    assert "实际=" in output
    assert "限位保持" in output


def test_capture_preserves_input_and_hold_context_with_each_command(raw):
    capture = tool.Capture(raw, 10.0)
    for side in tool.SIDES:
        for stamp in (10.01, 10.10):
            message = feedback(raw, side, stamp)
            message["follow"] = {"requested_deg": [0.0, 0.0, 140.0, 0.0, 0.0, 0.0], "held_joints": [3]}
            capture.add(message)
    data = capture.finish()
    assert data["arms"]["left"]["commands"][0]["follow"]["held_joints"] == [3]
