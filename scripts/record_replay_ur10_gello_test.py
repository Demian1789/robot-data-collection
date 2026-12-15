from dataclasses import dataclass
from dataclasses import replace
import json
import sys
from types import ModuleType
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import record_replay_ur10_gello as module
from scripts.record_replay_ur10_gello import DEFAULT_HOME
from scripts.record_replay_ur10_gello import Frame
from scripts.record_replay_ur10_gello import RecordReplaySession

# These existing motion/media fixtures intentionally simulate subsecond episodes.
pytestmark = pytest.mark.usefixtures("subsecond_collection_saves")


class SimBackend:
    def __init__(self):
        self.frame = Frame(0, (0.0,) * 6, 1.0)
        self.commands = []
        self.follow_count = 0
        self.home_count = 0
        self.rebase_count = 0
        self.stop = Mock()
        self.open = Mock()
        self.close = Mock()
        self.home_reached = Mock(return_value=True)
        self.home_stationary = Mock(return_value=False)
        self.validate_replay = Mock()
        self.replay_reached = Mock(return_value=True)
        self.replay_speed_scaling = Mock(return_value=1.0)
        self.note_replay_gap = Mock()
        self.read_keys = Mock(return_value=[])
        self.teleop_ready = Mock(return_value=True)

    def current(self):
        return self.frame

    def measured(self):
        pose = tuple(np.array(DEFAULT_HOME) + np.array(self.frame.joints_rad) * 0.1)
        return replace(self.frame, tcp_pose=pose, command_joints_rad=self.frame.joints_rad)

    def rebase(self, *, for_teleop=False):
        self.rebase_count += 1

    def follow(self):
        self.follow_count += 1
        self.frame = Frame(0, tuple(q + 0.005 for q in self.frame.joints_rad), float(self.follow_count % 2))
        return self.measured()

    def command(self, frame, **kwargs):
        self.commands.append(frame)
        self.frame = frame

    def prepare_home(self, home):
        assert tuple(home) == DEFAULT_HOME
        self.home_count += 1
        return self.frame, Frame(0, (0.0,) * 6, 1.0)


@pytest.fixture
def session(tmp_path):
    clock = Mock(return_value=0.0)
    return RecordReplaySession(SimBackend(), tmp_path / "latest.json", DEFAULT_HOME, 25, monotonic=clock)


def finish_motion(session):
    for _ in range(1000):
        if session.phase not in {"homing", "aligning", "replay_waiting", "replaying"}:
            return
        session.monotonic.return_value += session.step_period
        session.tick([])
    pytest.fail("motion did not finish")


def record_and_save(session):
    session.tick(["s"])
    finish_motion(session)
    session.tick([])
    session.tick([])
    session.monotonic.return_value = session.started + 0.12
    session.tick(["e"])
    finish_motion(session)


def test_startup_home_then_idle_never_follows(session):
    session.return_home()
    finish_motion(session)
    session.tick([])
    assert session.phase == "idle"
    assert session.backend.home_count == 1
    assert session.backend.follow_count == 0
    session.backend.home_reached.assert_called_once_with(DEFAULT_HOME)


def test_start_waits_for_home_and_rebases_before_follow(session):
    session.tick(["s"])
    session.tick(["h", "e", "s"])  # Busy home ignores start/save/replay.
    assert session.backend.follow_count == 0
    finish_motion(session)
    assert session.phase == "recording"
    assert session.backend.rebase_count == 1
    assert session.pending[0].t == 0
    session.tick([])
    assert session.backend.follow_count == 1


def test_save_roundtrip_and_home_excludes_reset_commands(session):
    record_and_save(session)
    loaded = module.load_trajectory(session.path, DEFAULT_HOME)
    assert loaded == session.saved
    assert len(loaded) == 4  # Initial pose, two controls, final hold.
    assert [f.gripper_open for f in loaded] == [1, 1, 0, 0]
    assert loaded[-1].t == pytest.approx(0.12)
    assert loaded[-1].joints_rad == (0.01,) * 6
    assert session.backend.current().joints_rad == (0,) * 6
    assert session.backend.home_count == 2
    assert session.phase == "idle"


def test_start_overwrites_saved_and_drop_cancels_new_recording(session):
    record_and_save(session)
    session.tick(["s"])
    assert session.saved is None
    assert not session.path.exists()
    finish_motion(session)
    session.tick([])
    session.tick(["d", "e", "s"])
    finish_motion(session)
    assert session.pending == []
    assert session.saved is None
    assert session.phase == "idle"
    session.tick(["h"])
    assert session.phase == "idle"


def test_start_while_recording_restarts_from_home(session):
    session.tick(["s"])
    finish_motion(session)
    session.tick([])
    assert len(session.pending) == 2
    session.tick(["s"])
    assert session.pending == []
    finish_motion(session)
    assert session.phase == "recording"
    assert len(session.pending) == 1
    assert session.backend.current().joints_rad == (0,) * 6


def test_replay_repeats_arm_and_gripper_without_live_follow(session):
    record_and_save(session)
    saved = session.path.read_bytes()
    count = session.backend.follow_count
    home_count = session.backend.home_count
    session.backend.commands.clear()
    session.tick(["h"])
    finish_motion(session)
    assert session.backend.follow_count == count
    assert any(
        frame.joints_rad == session.saved[-1].joints_rad and frame.gripper_open == 0
        for frame in session.backend.commands
    )
    assert session.backend.commands[-1].joints_rad == (0,) * 6
    assert session.backend.commands[-1].gripper_open == 1
    assert session.backend.home_count == home_count + 2
    assert session.path.read_bytes() == saved
    assert {f.gripper_open for f in session.backend.commands} == {0, 1}
    assert session.phase == "idle"
    session.tick(["h"])
    finish_motion(session)
    assert session.backend.follow_count == count
    assert session.backend.commands[-1].joints_rad == (0,) * 6
    assert session.path.read_bytes() == saved


def test_replay_completion_homes_before_accepting_next_episode(session):
    record_and_save(session)
    saved = session.path.read_bytes()
    enter_continuous_replay(session)
    while session.phase == "replaying":
        session.monotonic.return_value += session.step_period
        session.tick([])
    assert session.phase == "homing"
    assert session.after_home == "idle"
    assert session.path.read_bytes() == saved
    finish_motion(session)
    assert session.phase == "idle"
    assert session.backend.current().joints_rad == (0,) * 6


def test_drop_during_replay_stops_then_homes_and_preserves_saved(session):
    record_and_save(session)
    saved = list(session.saved)
    session.tick(["h"])
    while session.phase == "homing":
        session.tick([])
    session.tick(["d"])
    finish_motion(session)
    assert session.saved == saved
    assert session.path.exists()
    assert session.backend.current().joints_rad == (0,) * 6
    assert session.phase == "idle"


def test_disk_failure_still_homes_and_can_retry(session, monkeypatch):
    session.tick(["s"])
    finish_motion(session)
    session.tick([])
    original = module.save_trajectory
    monkeypatch.setattr(module, "save_trajectory", Mock(side_effect=OSError("disk full")))
    session.tick(["e"])
    finish_motion(session)
    assert session.phase == "idle"
    assert session.pending
    assert session.saved is None
    monkeypatch.setattr(module, "save_trajectory", original)
    session.tick(["e"])
    finish_motion(session)
    assert session.saved is not None
    assert session.pending == []


@pytest.mark.parametrize("phase", ["idle", "recording", "homing", "replay_waiting", "replaying"])
def test_quit_has_priority_and_sends_no_motion(session, phase):
    session.phase = phase
    assert not session.tick(["q", "s", "d", "e", "h"])
    assert session.backend.commands == []
    assert session.backend.follow_count == 0
    assert session.backend.home_count == 0


@pytest.mark.parametrize("failure", ["input lost", "servo rejected", "tracking error", "workspace exceeded"])
def test_runtime_failure_closes_hardware(session, failure):
    session.backend.read_keys.side_effect = RuntimeError(failure)
    with pytest.raises(RuntimeError, match=failure):
        module.run_session(session, sleep=lambda _: None)
    session.backend.close.assert_called_once()
    assert session.backend.follow_count == 0


def test_failed_open_also_closes_hardware(session):
    session.backend.open.side_effect = RuntimeError("connection failed")
    with pytest.raises(RuntimeError, match="connection failed"):
        module.run_session(session)
    session.backend.close.assert_called_once()


def test_restart_loads_saved_trajectory(session):
    record_and_save(session)
    other = RecordReplaySession(SimBackend(), session.path, DEFAULT_HOME, 25)
    assert other.saved == session.saved


@pytest.mark.parametrize(
    "frames",
    [
        [Frame(0, (0,) * 6, 1)],
        [Frame(0, (0,) * 6, 1), Frame(0, (0,) * 6, 1)],
        [Frame(0, (0,) * 6, 1), Frame(0.04, (float("nan"),) * 6, 1)],
        [Frame(0, (0,) * 6, 1), Frame(0.04, (0,) * 5, 1)],
        [Frame(0, (0,) * 6, 1), Frame(0.04, (0,) * 6, 0.5)],
        [Frame(0, (0,) * 6, 1), Frame(0.04, (0.1,) * 6, 1)],
        [Frame(0.04, (0,) * 6, 1), Frame(0.08, (0,) * 6, 1)],
    ],
)
def test_bad_recordings_are_rejected(frames):
    with pytest.raises(ValueError, match="trajectory"):
        module.validate_frames(frames)


def test_different_home_rejected_before_hardware(session):
    record_and_save(session)
    with pytest.raises(ValueError, match="different default"):
        module.load_trajectory(session.path, (0,) * 6)


def test_replay_keeps_recorded_timeline_without_per_segment_rounding():
    frames = [Frame(i * 0.0401, (i * 0.005,) * 6, float(i % 2)) for i in range(101)]
    timeline = module.ReplayTimeline(frames)
    assert timeline.duration == frames[-1].t
    for frame in frames:
        assert timeline.sample(frame.t).joints_rad == frame.joints_rad
    paused = [frames[0], replace(frames[0], t=2), replace(frames[0], t=2.04, gripper_open=1)]
    timeline = module.ReplayTimeline(paused)
    assert timeline.sample(1.99).gripper_open == 0
    assert timeline.sample(2.04).gripper_open == 1


def test_home_interpolation_has_bounded_speed_and_acceleration():
    start, end = Frame(0, (0,) * 6, 1), Frame(0, (0.5,) * 6, 1)
    frames = [start, *module.transition_targets(start, end, 0.04)]
    q = np.array([f.joints_rad for f in frames])
    velocity = np.diff(q, axis=0) / 0.04
    acceleration = np.diff(velocity, axis=0) / 0.04
    assert np.max(np.abs(velocity)) <= module.HOME_SPEED
    assert np.max(np.abs(acceleration)) <= module.HOME_ACCELERATION
    assert frames[-1] == end


def test_preflight_never_constructs_hardware(tmp_path, monkeypatch):
    factory = Mock(side_effect=AssertionError("hardware must not be constructed"))
    monkeypatch.setattr(module, "make_backend", factory)
    assert module.main(["--trajectory", str(tmp_path / "latest.json")]) == 0
    factory.assert_not_called()


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "15"])
def test_invalid_control_frequency(value):
    with pytest.raises(SystemExit):
        module.parse_args([f"--control-hz={value}"])


@pytest.fixture
def backend(tmp_path, monkeypatch):
    # Stub only the factory imports. The adapter still inherits the real GELLO
    # implementation, so command/ramp/event integration is tested directly.
    from scripts import ur10_gello_input

    robot = Mock()
    robots = ModuleType("lerobot.robots")
    robots.make_robot_from_config = Mock(return_value=robot)
    config = ModuleType("lerobot.robots.ur10_follower.config_ur10_follower")
    config.UR10FollowerRobotConfig = lambda **kwargs: SimpleNamespace(**kwargs)
    monkeypatch.setitem(sys.modules, "lerobot.robots", robots)
    monkeypatch.setitem(sys.modules, "lerobot.robots.ur10_follower.config_ur10_follower", config)
    (tmp_path / "src" / "lerobot").mkdir(parents=True)
    args = module.parse_args(["--lerobot-root", str(tmp_path), "--trajectory", str(tmp_path / "latest.json")])
    result = module.make_backend(args)
    result.sample = SimpleNamespace()
    result.poll = Mock()
    result.is_input_ready = Mock(return_value=True)
    result._actual_gripper_open = Mock(return_value=1)  # noqa: SLF001
    result._actual_joints = Mock(return_value=np.zeros(6))  # noqa: SLF001
    result._read_gello = Mock(return_value=(np.zeros(6), 1.0))  # noqa: SLF001
    result._check_robot_safety = Mock()  # noqa: SLF001
    result._send_gripper = Mock()  # noqa: SLF001
    result._forward_kinematics = Mock(return_value=np.array(DEFAULT_HOME))  # noqa: SLF001
    result._check_workspace = Mock()  # noqa: SLF001
    result.execute_control_sample = Mock()
    result.sync_hold_pose_to_robot = Mock()
    result.robot.rtde_receive.getActualTCPPose.return_value = DEFAULT_HOME
    result.robot.rtde_receive.getActualQd.return_value = [0.0] * 6
    result.robot.rtde_receive.getTimestamp.return_value = 1.0
    result.robot.rtde_receive.getSpeedScaling.return_value = 1.0
    result.robot.rtde_receive.getTargetSpeedFraction.return_value = 1.0
    result.robot._tcp_pose_error.return_value = (0.0, 0.0)  # noqa: SLF001
    result.robot._test_parent = ur10_gello_input.SafeUr10GelloTeleop  # noqa: SLF001
    return result


def test_backend_startup_does_not_follow_or_send_gello_gripper(backend, monkeypatch):
    parent = backend.robot._test_parent  # noqa: SLF001
    worker = Mock()
    monkeypatch.setattr(parent, "_start_gripper_worker", worker)
    backend._run_initial_ramp(np.ones(6), 0)  # noqa: SLF001
    backend.robot.rtde_control.servoJ.assert_not_called()
    backend.robot.gripper.set_position.assert_not_called()
    backend._start_gripper_worker(0)  # noqa: SLF001
    worker.assert_called_once_with(1)


def test_backend_lock_precedes_robot_connection(backend, monkeypatch):
    parent = backend.robot._test_parent  # noqa: SLF001
    calls = []
    monkeypatch.setattr(backend, "_acquire_control_lock", lambda: calls.append("lock"))
    backend.robot.connect.side_effect = lambda: calls.append("robot")
    monkeypatch.setattr(parent, "connect", lambda _: calls.append("teleop"))
    backend.open()
    assert calls == ["lock", "robot", "teleop"]


def test_backend_decodes_real_collection_events_and_quit(backend):
    backend.key_reader = Mock()
    backend.key_reader.poll.return_value = ["S", "e", "d", "h", "q"]
    backend.key_reader.is_input_ready.return_value = True
    assert set(backend.read_keys()) == {"s", "e", "d", "h", "q"}
    backend.is_input_ready.return_value = False
    assert "q" in backend.read_keys()
    backend.poll.assert_not_called()
    backend.key_reader.is_input_ready.return_value = False
    with pytest.raises(module.ControlInputUnavailableError, match="小键盘断连"):
        backend.read_keys()


def test_backend_automatic_motion_substitutes_replay_for_live_gello(backend):
    @dataclass
    class Sample:
        joint_target_rad: tuple
        gripper_open_fraction: float

    backend.sample = Sample((1,) * 6, 1)
    target = Frame(0, (0,) * 6, 0)
    backend.command(target)
    backend.execute_control_sample.assert_not_called()
    values = backend.robot.rtde_control.servoJ.call_args.args
    assert values[0] == list(target.joints_rad)
    assert values[3] == 1 / 25  # Servo duration covers the whole command cycle.
    backend._send_gripper.assert_called_once_with(0)  # noqa: SLF001


def test_backend_rejects_invalid_home_ik(backend):
    backend.robot.rtde_control.getInverseKinematics.return_value = []
    with pytest.raises(RuntimeError, match="no valid IK"):
        backend.prepare_home(DEFAULT_HOME)


def test_home_duration_is_halved_without_speeding_up_replay_alignment():
    start, end = Frame(0, (0,) * 6, 1), Frame(0, (0.5,) * 6, 1)
    slow = list(module.transition_targets(start, end, 0.04, speed=0.08, acceleration=0.08))
    fast = list(module.transition_targets(start, end, 0.04))
    assert len(fast) == pytest.approx(len(slow) / 2, abs=1)
    assert module.ALIGN_SPEED == 0.08


def test_saved_file_uses_feedback_and_keeps_command_diagnostics(session):
    record_and_save(session)
    data = json.loads(session.path.read_text())
    assert data["schema_version"] == 2
    assert data["trajectory_source"] == "measured_joint_and_tcp_feedback"
    assert all(frame["tcp_pose"] and frame["command_joints_rad"] for frame in data["frames"])


def test_legacy_recording_loads_but_cannot_replay_or_move(session):
    data = {
        "schema_version": 1,
        "gripper_convention": "0=closed,1=open",
        "home_tcp_pose": DEFAULT_HOME,
        "frames": [{"t": t, "joints_rad": [0] * 6, "gripper_open": 1} for t in (0, 0.04)],
    }
    session.path.write_text(json.dumps(data))
    session.saved = module.load_trajectory(session.path, DEFAULT_HOME)
    session.tick(["h"])
    assert session.phase == "idle"
    assert session.backend.home_count == 0
    assert session.path.exists()


def enter_continuous_replay(session):
    session.tick(["h"])
    for _ in range(1000):
        if session.phase == "replaying":
            return
        session.monotonic.return_value += session.step_period
        session.tick([])
    pytest.fail("continuous replay did not start")


def test_replay_advances_continuously_without_per_waypoint_wait(session):
    record_and_save(session)
    enter_continuous_replay(session)
    session.backend.replay_reached.return_value = False
    count = session.backend.replay_reached.call_count
    session.tick([])
    target = session.replay_target
    session.monotonic.return_value += module.REPLAY_PERIOD_S
    session.tick([])
    assert session.replay_target.t > target.t
    assert session.backend.replay_reached.call_count == count
    assert session.phase == "replaying"


def test_replay_waits_only_at_final_pose_then_times_out(session):
    record_and_save(session)
    enter_continuous_replay(session)
    session.backend.replay_reached.return_value = False
    session.replay_started = session.monotonic() - session.replay_timeline.duration
    session.replay_elapsed = session.replay_timeline.duration
    session.replay_last_update = session.monotonic()
    session.tick([])

    def wait_for_final_pose():
        for _ in range(500):
            session.monotonic.return_value += module.REPLAY_PERIOD_S
            session.tick([])

    with pytest.raises(RuntimeError, match="final pose did not settle"):
        wait_for_final_pose()


def test_feedback_capture_uses_measured_joints_instead_of_commanded(backend):
    backend._actual_joints.return_value = np.full(6, 0.05)  # noqa: SLF001
    frame = backend.follow()
    assert frame.joints_rad == (0.05,) * 6
    assert frame.command_joints_rad == (0.0,) * 6
    assert frame.tcp_pose == DEFAULT_HOME


def test_replay_readiness_requires_joint_tcp_position_and_rotation(backend):
    target = Frame(0, (0.0,) * 6, 1)
    assert backend.replay_reached(target)
    backend.robot._tcp_pose_error.return_value = (0.003, 0.0)  # noqa: SLF001
    assert not backend.replay_reached(target)
    backend.robot._tcp_pose_error.return_value = (0.0, 0.02)  # noqa: SLF001
    assert not backend.replay_reached(target)
    backend.robot._tcp_pose_error.return_value = (0.0, 0.0)  # noqa: SLF001
    backend._actual_joints.return_value = np.full(6, 0.011)  # noqa: SLF001
    assert not backend.replay_reached(target)


def test_replay_stops_before_sending_below_recorded_floor(backend):
    target = Frame(0, (0.0,) * 6, 1)
    with pytest.raises(RuntimeError, match="below recorded minimum"):
        backend.command(target, floor_z=DEFAULT_HOME[2] + 0.001)
    backend.robot.rtde_control.servoJ.assert_not_called()


def test_replay_stops_on_actual_tcp_below_floor_even_if_target_is_safe(backend):
    actual = list(DEFAULT_HOME)
    actual[2] -= 0.005
    backend.robot.rtde_receive.getActualTCPPose.return_value = actual
    with pytest.raises(RuntimeError, match="below recorded minimum"):
        backend.command(Frame(0, (0,) * 6, 1), floor_z=DEFAULT_HOME[2] - 0.001)
    backend.robot.rtde_control.servoJ.assert_not_called()


def test_tool_offset_mismatch_prevents_replay_before_motion(backend):
    frame = Frame(0, (0,) * 6, 1, DEFAULT_HOME, (0,) * 6)
    backend.robot._tcp_pose_error.return_value = (0.01, 0.0)  # noqa: SLF001
    with pytest.raises(RuntimeError, match="tool offset"):
        backend.validate_replay([frame], DEFAULT_HOME[2] - 0.001)
    backend.robot.rtde_control.servoJ.assert_not_called()


def test_replay_rejects_tcp_deviation_before_sending_next_command(backend):
    backend.robot._tcp_pose_error.return_value = (0.021, 0.0)  # noqa: SLF001
    with pytest.raises(RuntimeError, match="deviated"):
        backend.command(Frame(0, (0,) * 6, 1), floor_z=DEFAULT_HOME[2] - 0.001)
    backend.robot.rtde_control.servoJ.assert_not_called()


def test_replay_fails_if_servo_rejects_command(backend):
    backend.robot.rtde_control.servoJ.return_value = False
    with pytest.raises(RuntimeError, match="rejected automatic"):
        backend.command(Frame(0, (0,) * 6, 1))


def test_measured_feedback_catchup_uses_one_global_speed_scale():
    start = Frame(0, (0,) * 6, 1, DEFAULT_HOME, (0,) * 6)
    end = replace(start, t=0.04, joints_rad=(0.04,) * 6)
    timeline = module.ReplayTimeline([start, end])
    assert timeline.sample(timeline.duration) == end
    assert timeline.time_scale == pytest.approx(1 / module.REPLAY_SPEED_LIMIT_RAD_S)
    assert timeline.duration == pytest.approx(0.04 / module.REPLAY_SPEED_LIMIT_RAD_S)


def test_home_rejects_a_downward_bowing_joint_path_before_sending_motion(backend):
    backend.robot.rtde_control.getInverseKinematics.return_value = [0.1] * 6

    def forward(joints):
        pose = np.array(DEFAULT_HOME)
        if 0.04 < joints[0] < 0.06:
            pose[2] -= 0.06
        return pose

    backend._forward_kinematics.side_effect = forward  # noqa: SLF001
    with pytest.raises(RuntimeError, match="home joint path dips"):
        backend.prepare_home(DEFAULT_HOME)
    backend.robot.rtde_control.servoJ.assert_not_called()


def test_home_runtime_checks_actual_tcp_against_planned_height_envelope(backend):
    backend.home_floor_z = DEFAULT_HOME[2] - 0.001
    pose = list(DEFAULT_HOME)
    pose[2] -= 0.01
    backend.robot.rtde_receive.getActualTCPPose.return_value = pose
    with pytest.raises(RuntimeError, match="home height envelope"):
        backend.command(Frame(0, (0,) * 6, 1))
    backend.robot.rtde_control.servoJ.assert_not_called()


def exhaust_home_targets(session):
    session.return_home()
    while session.home_settle_started is None:
        session.monotonic.return_value += session.period
        session.tick([])


def test_home_waits_with_same_final_target_then_completes(session):
    session.backend.home_reached.side_effect = [False, False, True]
    exhaust_home_targets(session)
    target = session.home_target
    assert session.phase == "homing"
    assert session.backend.home_reached.call_count == 1
    session.tick([])
    assert session.backend.commands[-1] is target
    assert session.phase == "homing"
    session.tick([])
    assert session.phase == "idle"
    assert session.backend.home_reached.call_count == 3


@pytest.mark.parametrize("after", ["recording", "replaying"])
def test_home_does_not_enable_next_phase_while_actual_pose_lags(session, after):
    if after == "replaying":
        record_and_save(session)
    session.backend.home_reached.return_value = False
    session.return_home(after)
    while session.home_settle_started is None:
        session.tick([])
    for _ in range(3):
        session.monotonic.return_value += session.period
        session.tick([])
    assert session.phase == "homing"
    assert session.backend.follow_count == (2 if after == "replaying" else 0)
    assert session.pending == []
    session.backend.home_reached.return_value = True
    session.tick([])
    assert session.phase == ("aligning" if after == "replaying" else after)


def test_home_timeout_preserves_saved_file_and_allows_h_retry(session):
    record_and_save(session)
    saved = session.path.read_bytes()
    session.backend.home_reached.return_value = False
    exhaust_home_targets(session)
    session.monotonic.return_value += module.HOME_SETTLE_TIMEOUT_S
    session.tick([])
    assert session.phase == "home_failed"
    assert session.path.read_bytes() == saved
    commands = len(session.backend.commands)
    for _ in range(3):
        session.tick([])
    assert len(session.backend.commands) == commands
    session.backend.home_reached.return_value = True
    session.tick(["h"])
    finish_motion(session)
    assert session.phase == "idle"
    assert session.path.read_bytes() == saved


@pytest.mark.parametrize("key", ["q", "d"])
def test_q_and_d_remain_responsive_while_home_is_settling(session, key):
    session.backend.home_reached.return_value = False
    exhaust_home_targets(session)
    count = len(session.backend.commands)
    running = session.tick([key])
    assert len(session.backend.commands) == count
    assert running == (key != "q")
    if key == "d":
        assert session.home_settle_started is None
        assert session.after_home == "idle"


def test_logged_home_error_10_5_mm_waits_instead_of_relaxing_tolerance(backend):
    backend.robot._tcp_pose_error.return_value = (0.0105, 0.0203)  # noqa: SLF001
    assert not backend.home_reached(DEFAULT_HOME)
    backend.robot._tcp_pose_error.return_value = (0.009, 0.0203)  # noqa: SLF001
    assert backend.home_reached(DEFAULT_HOME)


def test_invalid_home_feedback_still_fails_closed(backend):
    backend.robot.rtde_receive.getActualTCPPose.return_value = [float("nan")] * 6
    with pytest.raises(RuntimeError, match="invalid measured TCP"):
        backend.home_reached(DEFAULT_HOME)


def test_start_at_rest_at_home_skips_redundant_ik_and_home_servo(session):
    session.backend.home_stationary.return_value = True
    session.tick(["s"])
    assert session.phase == "recording"
    assert session.backend.home_count == 0
    session.backend.stop.assert_not_called()
    assert session.backend.rebase_count == 1
    session.tick([])
    assert session.backend.follow_count == 1


def test_fast_start_still_requires_stationary_robot(backend):
    assert backend.home_stationary(DEFAULT_HOME)
    backend.robot.rtde_receive.getActualQd.return_value = [0.02] * 6
    assert not backend.home_stationary(DEFAULT_HOME)
    backend.robot.rtde_receive.getActualQd.return_value = [0.0] * 6
    backend.robot._tcp_pose_error.return_value = (0.02, 0.0)  # noqa: SLF001
    assert not backend.home_stationary(DEFAULT_HOME)


def test_rebase_uses_received_pose_without_fk_roundtrip(backend):
    backend.rebase()
    backend._forward_kinematics.assert_not_called()  # noqa: SLF001


def test_joint_tcp_feedback_retries_packet_boundary_instead_of_mixing_packets(backend):
    backend.robot.rtde_receive.getTimestamp.side_effect = [1.0, 1.008, 1.008, 1.008]
    backend._actual_joints.side_effect = [np.ones(6), np.full(6, 0.2)]  # noqa: SLF001
    assert backend.measured().joints_rad == (0.2,) * 6


def test_incoherent_feedback_fails_closed(backend):
    backend.robot.rtde_receive.getTimestamp.side_effect = [i * 0.008 for i in range(8)]
    with pytest.raises(RuntimeError, match="coherent RTDE"):
        backend.measured()


def test_new_recording_stores_and_roundtrips_tool_offset(session):
    record_and_save(session)
    offset = (0, 0, 0.15, 0, 0, 0)
    frames = [replace(frame, tcp_offset=offset) for frame in session.saved]
    module.save_trajectory(session.path, frames, DEFAULT_HOME, 25)
    data = json.loads(session.path.read_text())
    assert data["schema_version"] == 3
    assert data["tcp_offset"] == list(offset)
    assert module.load_trajectory(session.path, DEFAULT_HOME) == frames


def test_moving_legacy_feedback_does_not_trigger_per_tick_calibration_rejection(backend):
    # A legacy q/TCP packet mismatch over 1mm must not be diagnosed as a tool
    # change on every moving tick. Actual tool changes remain checked at H.
    backend.robot._tcp_pose_error.return_value = (0.002, 0.0)  # noqa: SLF001
    frame = Frame(0, (0,) * 6, 1, DEFAULT_HOME, (0,) * 6)
    backend.command(frame, floor_z=DEFAULT_HOME[2] - 0.001, servo_period=module.REPLAY_PERIOD_S)
    backend._forward_kinematics.assert_not_called()  # noqa: SLF001
    values = backend.robot.rtde_control.servoJ.call_args.args
    assert values[3:] == (0.008, 0.1, 300)


def test_real_tool_offset_change_is_still_rejected_before_moving(backend):
    frame = Frame(0, (0,) * 6, 1, DEFAULT_HOME, (0,) * 6, (0, 0, 0.15, 0, 0, 0))
    backend.robot.rtde_control.getTCPOffset.return_value = [0, 0, 0.16, 0, 0, 0]
    with pytest.raises(RuntimeError, match="tool offset differs"):
        backend.validate_replay([frame], DEFAULT_HOME[2] - 0.001)
    backend.robot.rtde_control.servoJ.assert_not_called()


def test_short_control_stall_holds_target_and_resumes_without_jumping_ahead(session):
    record_and_save(session)
    enter_continuous_replay(session)
    session.tick([])
    target = session.replay_target
    elapsed = session.replay_elapsed
    session.monotonic.return_value += 0.166
    session.tick([])
    assert session.phase == "replaying"
    assert session.replay_target == target
    assert session.replay_elapsed == elapsed
    assert session.backend.commands[-1] == target
    assert session.replay_gap_count == 1
    assert session.backend.note_replay_gap.call_args.kwargs["recoverable"] is True
    session.monotonic.return_value += module.REPLAY_PERIOD_S
    session.tick([])
    assert session.replay_elapsed == pytest.approx(elapsed + module.REPLAY_PERIOD_S)


def test_delay_inside_command_freezes_next_tick_instead_of_catching_up(session):
    record_and_save(session)
    saved = session.path.read_bytes()
    enter_continuous_replay(session)
    original = session.backend.command

    def delayed_command(frame, **kwargs):
        original(frame, **kwargs)
        session.monotonic.return_value += 0.166

    session.backend.command = delayed_command
    session.tick([])
    target = session.replay_target
    session.backend.command = original
    session.tick([])
    assert session.phase == "replaying"
    assert session.replay_target == target
    assert session.replay_gap_count == 1
    assert session.path.read_bytes() == saved
    finish_motion(session)
    assert session.phase == "idle"


def test_long_control_stall_stops_but_preserves_controls_and_file(session):
    record_and_save(session)
    saved = session.path.read_bytes()
    enter_continuous_replay(session)
    session.tick([])
    count = len(session.backend.commands)
    session.monotonic.return_value += 0.6
    assert session.tick([])
    assert session.phase == "replay_failed"
    assert len(session.backend.commands) == count
    assert session.path.read_bytes() == saved
    assert session.backend.note_replay_gap.call_args.kwargs["recoverable"] is False
    session.tick([])
    assert len(session.backend.commands) == count
    session.tick(["h"])
    finish_motion(session)
    assert session.phase == "idle"
    assert session.path.read_bytes() == saved


def test_short_stall_still_stops_if_actual_motion_is_off_path(session):
    record_and_save(session)
    enter_continuous_replay(session)
    session.tick([])
    session.monotonic.return_value += 0.166
    session.backend.command = Mock(side_effect=module.ReplayTrackingError("off path 30mm"))
    session.tick([])
    assert session.phase == "replay_failed"


def test_short_stall_at_final_pose_can_finish_and_home(session):
    record_and_save(session)
    enter_continuous_replay(session)
    session.replay_started = session.monotonic()
    session.replay_last_update = session.monotonic()
    session.replay_elapsed = session.replay_timeline.duration
    session.backend.replay_reached.return_value = False
    session.tick([])
    assert session.phase == "replaying"
    session.monotonic.return_value += 0.166
    session.backend.replay_reached.return_value = True
    session.tick([])
    assert session.phase == "homing"
    assert session.replay_gap_count == 1
    finish_motion(session)
    assert session.phase == "idle"


def test_gap_diagnostics_are_saved_even_when_no_motion_sample_is_available(backend, tmp_path):
    backend.diagnostic_path = tmp_path / "latest.replay.json"
    backend.note_replay_gap(0.166, 0.05, 27.253, recoverable=True)
    backend.note_replay_gap(0.6, 0.05, 27.253, recoverable=False)
    backend.flush_replay_diagnostics()
    data = json.loads(backend.diagnostic_path.read_text())
    assert data["samples"] == []
    assert [item["recoverable"] for item in data["events"]] == [True, False]
    assert data["events"][0]["gap_s"] == 0.166
    assert data["events"][0]["motion_elapsed_s"] == 27.253


@pytest.mark.parametrize("scaling", [1.0, 0.5, 0.1])
def test_continuous_replay_duration_matches_controller_scaling_with_blocking_servo(session, scaling):
    record_and_save(session)
    saved = session.path.read_bytes()
    session.backend.home_stationary.return_value = True
    session.backend.replay_speed_scaling.return_value = scaling
    session.backend.read_keys.reset_mock(side_effect=True)
    first = True
    issued = []
    clock = [0.0]
    session.monotonic = lambda: clock[0]

    def read_keys():
        nonlocal first
        if first:
            first = False
            return ["h"]
        return ["q"] if session.phase == "idle" else []

    def command(frame, *, servo_period=None, **kwargs):
        if servo_period is not None:
            issued.append((clock[0], frame))
        session.backend.frame = frame
        clock[0] += servo_period / scaling if servo_period is not None else session.period

    def sleep(duration):
        clock[0] += duration

    session.backend.read_keys.side_effect = read_keys
    session.backend.command = command
    module.run_session(session, sleep=sleep, monotonic=lambda: clock[0])
    assert len(issued) > len(session.saved)
    assert issued[-1][0] - issued[0][0] == pytest.approx(
        session.saved[-1].t / scaling,
        abs=module.REPLAY_PERIOD_S / scaling,
    )
    assert issued[-1][1].joints_rad == session.saved[-1].joints_rad
    assert session.path.read_bytes() == saved
    session.backend.close.assert_called_once()


def straight_path_frame(t):
    return Frame(t, (0.3 * t,) * 6, 1, (0.5 * t, 0, 0.4, 0, 0, 0.4 * t))


def test_path_guard_accepts_a_120ms_phase_lag_with_over_2cm_instant_error():
    guard = module.ReplayPathGuard()
    result = None
    for t in np.arange(0, 2, 0.008):
        target = straight_path_frame(t)
        actual = straight_path_frame(max(0, t - 0.12))
        result = guard.observe(t, target, np.array(actual.joints_rad), np.array(actual.tcp_pose))
        assert result.safe
    assert result.current_position_m == pytest.approx(0.06)
    assert result.path_position_m < 1e-8
    assert result.lag_s == pytest.approx(0.12)
    assert len(guard.history) <= 39


def test_path_guard_rejects_lateral_deviation_even_with_normal_phase_lag():
    guard = module.ReplayPathGuard()
    for t in np.arange(0, 0.5, 0.008):
        target = straight_path_frame(t)
        actual = straight_path_frame(max(0, t - 0.12))
        pose = np.array(actual.tcp_pose)
        pose[1] += 0.021
        result = guard.observe(t, target, np.array(actual.joints_rad), pose)
    assert not result.safe
    assert result.path_position_m >= 0.021


def test_path_guard_rejects_rotation_and_joint_path_deviation():
    target = straight_path_frame(0)
    guard = module.ReplayPathGuard()
    rotated = np.array(target.tcp_pose)
    rotated[3] = 0.11
    assert not guard.observe(0, target, np.array(target.joints_rad), rotated).safe
    guard = module.ReplayPathGuard()
    assert not guard.observe(0, target, np.full(6, 0.11), np.array(target.tcp_pose)).safe


def test_path_guard_does_not_accept_indefinite_lag_at_old_start_position():
    guard = module.ReplayPathGuard()
    actual = straight_path_frame(0)
    for t in np.arange(0, 0.5, 0.008):
        error = guard.observe(t, straight_path_frame(t), np.array(actual.joints_rad), np.array(actual.tcp_pose))
    assert not error.safe
    assert guard.history[0][0] >= t - module.REPLAY_MAX_LAG_S


def test_speed_scaling_combines_slider_and_controller_limiter(backend):
    backend.robot.rtde_receive.getSpeedScaling.return_value = 0.5
    backend.robot.rtde_receive.getTargetSpeedFraction.return_value = 0.8
    assert backend.replay_speed_scaling() == pytest.approx(0.4)
    backend.robot.rtde_receive.getSpeedScaling.return_value = float("nan")
    with pytest.raises(RuntimeError, match="invalid UR speed scaling"):
        backend.replay_speed_scaling()


def test_speed_scaling_zero_pauses_recorded_clock_without_a_future_jump(session):
    record_and_save(session)
    enter_continuous_replay(session)
    session.backend.replay_speed_scaling.return_value = 0
    session.tick([])
    for _ in range(20):
        session.monotonic.return_value += module.REPLAY_PERIOD_S
        session.tick([])
    assert session.replay_elapsed == 0
    session.backend.replay_speed_scaling.return_value = 1
    session.tick([])
    session.monotonic.return_value += module.REPLAY_PERIOD_S
    session.tick([])
    assert session.replay_elapsed == pytest.approx(module.REPLAY_PERIOD_S)


def test_real_path_fault_keeps_saved_trajectory_and_controls_for_retry(session):
    record_and_save(session)
    saved = session.path.read_bytes()
    enter_continuous_replay(session)
    session.backend.command = Mock(side_effect=module.ReplayTrackingError("path error 25mm"))
    assert session.tick([])
    assert session.phase == "replay_failed"
    assert session.path.read_bytes() == saved
    session.backend.command = SimBackend.command.__get__(session.backend)
    session.tick(["h"])
    finish_motion(session)
    assert session.phase == "idle"
    assert session.path.read_bytes() == saved


def test_path_fault_reports_actual_metrics_and_saves_diagnostics_before_retry(backend, tmp_path):
    trajectory = tmp_path / "latest.json"
    trajectory.write_text("preserved recording")
    backend.diagnostic_path = tmp_path / "latest.replay.json"
    actual_pose = list(DEFAULT_HOME)
    actual_pose[1] += 0.025
    backend.robot.rtde_receive.getActualTCPPose.return_value = actual_pose
    target = Frame(0, (0,) * 6, 1, DEFAULT_HOME)
    with pytest.raises(module.ReplayTrackingError, match="position=25.0mm"):
        backend.command(target, floor_z=DEFAULT_HOME[2] - 0.001, servo_period=module.REPLAY_PERIOD_S)
    backend.robot.rtde_control.servoJ.assert_not_called()
    backend.stop()
    diagnostics = json.loads(backend.diagnostic_path.read_text())
    assert diagnostics["samples"][-1]["path_position_m"] == pytest.approx(0.025)
    assert diagnostics["samples"][-1]["actual_tcp"] == actual_pose
    assert trajectory.read_text() == "preserved recording"


def enter_replay_countdown(session):
    session.tick(["h"])
    for _ in range(1000):
        if session.phase == "replay_waiting":
            return
        session.monotonic.return_value += session.step_period
        session.tick([])
    pytest.fail("replay countdown did not start")


def test_replay_holds_start_for_10_seconds_before_motion_clock_starts(session):
    record_and_save(session)
    saved = session.path.read_bytes()
    enter_replay_countdown(session)
    start = session.monotonic()
    assert session.replay_wait_deadline == start + 10
    for offset in (0, 1, 5, 9.999):
        session.monotonic.return_value = start + offset
        session.tick([])
        assert session.phase == "replay_waiting"
        assert session.replay_started is None
        assert session.backend.commands[-1] == session.saved[0]
    session.monotonic.return_value = start + 10
    session.tick([])
    assert session.phase == "replaying"
    assert session.replay_started is None
    session.tick([])
    assert session.replay_target.t == 0
    assert session.replay_elapsed == 0
    assert session.path.read_bytes() == saved


@pytest.mark.parametrize("key", ["q", "d"])
def test_countdown_can_be_cancelled_without_sending_recorded_motion(session, key):
    record_and_save(session)
    saved = session.path.read_bytes()
    enter_replay_countdown(session)
    commands = len(session.backend.commands)
    assert session.tick([key]) == (key != "q")
    assert len(session.backend.commands) == commands
    assert session.path.read_bytes() == saved
    if key == "d":
        assert session.phase == "homing"
        assert session.replay_wait_deadline is None
        finish_motion(session)
        assert session.phase == "idle"


def test_repeat_h_during_countdown_does_not_restart_wait(session):
    record_and_save(session)
    enter_replay_countdown(session)
    deadline = session.replay_wait_deadline
    session.monotonic.return_value += 2
    session.tick(["h"])
    assert session.phase == "replay_waiting"
    assert session.replay_wait_deadline == deadline


def test_replay_delay_is_wall_time_even_if_robot_speed_scaling_is_zero(session):
    record_and_save(session)
    enter_replay_countdown(session)
    session.backend.replay_speed_scaling.return_value = 0
    session.monotonic.return_value = session.replay_wait_deadline
    session.tick([])
    assert session.phase == "replaying"
    session.tick([])
    assert session.replay_elapsed == 0


def test_home_default_dip_is_5cm_and_accepts_previous_2cm_rejection(backend):
    assert module.parse_args([]).home_max_dip_m == 0.05
    backend.robot.rtde_control.getInverseKinematics.return_value = [0.1] * 6

    def forward(joints):
        pose = np.array(DEFAULT_HOME)
        if 0.04 < joints[0] < 0.06:
            pose[2] -= 0.02
        return pose

    backend._forward_kinematics.side_effect = forward  # noqa: SLF001
    _, target = backend.prepare_home(DEFAULT_HOME)
    assert target.joints_rad == (0.1,) * 6
    assert backend.home_floor_z == pytest.approx(DEFAULT_HOME[2] - 0.05)
    backend.robot.rtde_control.servoJ.assert_not_called()
    backend.home_max_dip_m = 0.001
    with pytest.raises(module.HomePlanningError, match="dip=20.0mm allowed=1.0mm"):
        backend.prepare_home(DEFAULT_HOME)


def test_relaxed_home_dip_keeps_workspace_precheck(backend):
    backend.robot.rtde_control.getInverseKinematics.return_value = [0.1] * 6
    backend._check_workspace.side_effect = RuntimeError("outside TCP workspace")  # noqa: SLF001
    with pytest.raises(module.HomePlanningError, match="outside configured workspace"):
        backend.prepare_home(DEFAULT_HOME)
    backend.robot.rtde_control.servoJ.assert_not_called()


def test_relaxed_home_dip_runtime_accepts_3cm_but_rejects_6cm(backend):
    backend.home_floor_z = DEFAULT_HOME[2] - 0.05
    actual_pose = list(DEFAULT_HOME)
    actual_pose[2] -= 0.03
    backend.robot.rtde_receive.getActualTCPPose.return_value = actual_pose
    backend.command(Frame(0, (0,) * 6, 1))
    backend.robot.rtde_control.servoJ.assert_called_once()
    backend.robot.rtde_control.servoJ.reset_mock()
    actual_pose[2] = DEFAULT_HOME[2] - 0.06
    with pytest.raises(RuntimeError, match="home height envelope"):
        backend.command(Frame(0, (0,) * 6, 1))
    backend.robot.rtde_control.servoJ.assert_not_called()


@pytest.mark.parametrize("value", ["-0.01", "nan", "inf"])
def test_home_dip_option_rejects_invalid_values(value):
    with pytest.raises(SystemExit):
        module.parse_args([f"--home-max-dip-m={value}"])


def test_home_dip_option_can_be_set_explicitly():
    assert module.parse_args(["--home-max-dip-m", "0.08"]).home_max_dip_m == 0.08


def test_startup_path_rejection_keeps_program_available_for_quit(session):
    record_and_save(session)
    saved = session.path.read_bytes()
    session.backend.prepare_home = Mock(side_effect=module.HomePlanningError("dip=60mm allowed=50mm"))
    session.backend.read_keys.return_value = ["q"]
    commands = len(session.backend.commands)
    module.run_session(session, sleep=lambda _: None)
    assert session.phase == "home_failed"
    assert len(session.backend.commands) == commands
    assert session.path.read_bytes() == saved
    session.backend.read_keys.assert_called_once()
    session.backend.close.assert_called_once()


@pytest.mark.parametrize("key", ["d", "h"])
def test_home_path_rejection_retains_file_and_can_retry(session, key):
    record_and_save(session)
    saved = session.path.read_bytes()
    session.backend.prepare_home = Mock(side_effect=module.HomePlanningError("dip=60mm allowed=50mm"))
    session.return_home()
    assert session.phase == "home_failed"
    assert session.motion is None
    count = len(session.backend.commands)
    session.tick([])
    assert len(session.backend.commands) == count
    assert session.path.read_bytes() == saved
    session.backend.prepare_home = SimBackend.prepare_home.__get__(session.backend)
    session.tick([key])
    finish_motion(session)
    assert session.phase == "idle"
    assert session.path.read_bytes() == saved


def test_rtde_failure_during_home_planning_still_exits_and_disconnects(session):
    session.backend.prepare_home = Mock(side_effect=RuntimeError("RTDE connection lost"))
    with pytest.raises(RuntimeError, match="RTDE connection lost"):
        module.run_session(session)
    session.backend.close.assert_called_once()
    session.backend.read_keys.assert_not_called()


def test_gello_timeouts_never_block_keypad_or_automatic_rebase(backend):
    backend.is_input_ready.return_value = False
    backend.poll.side_effect = RuntimeError("GELLO background sample timed out after 2s")
    backend.key_reader = Mock()
    backend.key_reader.poll.return_value = ["h", "q"]
    backend.key_reader.is_input_ready.return_value = True
    backend._read_gello_leader = Mock(side_effect=RuntimeError("GELLO sync read failed: -3001"))  # noqa: SLF001
    assert backend.read_keys() == ["h", "q"]
    backend.rebase()
    backend.poll.assert_not_called()
    backend._read_gello_leader.assert_not_called()  # noqa: SLF001


def test_gello_timeout_during_follow_stops_before_sending_motion(backend):
    backend.is_input_ready.return_value = False
    with pytest.raises(module.ControlInputUnavailableError, match="样本超时"):
        backend.follow()
    backend.execute_control_sample.assert_not_called()
    backend._read_gello.assert_not_called()  # noqa: SLF001


def test_recording_rebase_requires_fresh_gello_but_automatic_rebase_does_not(backend):
    backend.is_input_ready.return_value = False
    backend.rebase()
    with pytest.raises(module.ControlInputUnavailableError, match="无法标定"):
        backend.rebase(for_teleop=True)


def test_start_with_stale_gello_preserves_saved_file_and_can_still_replay(session):
    record_and_save(session)
    original = session.path.read_bytes()
    session.backend.teleop_ready.return_value = False
    home_count = session.backend.home_count
    session.tick(["s"])
    assert session.phase == "idle"
    assert session.path.read_bytes() == original
    assert session.backend.home_count == home_count
    session.tick(["h"])
    finish_motion(session)
    assert session.phase == "idle"
    assert session.path.read_bytes() == original


def test_recording_fault_stops_once_keeps_partial_recording_and_requires_explicit_restart(session):
    session.tick(["s"])
    finish_motion(session)
    session.tick([])
    partial = list(session.pending)
    session.backend.stop.reset_mock()
    error = module.ControlInputUnavailableError("GELLO receive timeout -3001")
    session.input_unavailable(error)
    assert session.phase == "input_failed"
    assert session.pending[: len(partial)] == partial
    assert len(session.pending) == len(partial) + 1  # Final measured stop pose.
    session.backend.stop.assert_called_once()
    session.input_unavailable(error)
    session.backend.stop.assert_called_once()
    count = session.backend.follow_count
    session.backend.teleop_ready.return_value = True
    session.tick([])
    assert session.backend.follow_count == count
    assert session.phase == "input_failed"
    session.tick(["e"])
    finish_motion(session)
    assert session.path.exists()
    assert session.phase == "idle"


def test_keypad_disconnect_waits_for_reconnect_instead_of_closing_program(session):
    record_and_save(session)
    original = session.path.read_bytes()
    session.backend.home_stationary.return_value = True
    session.backend.read_keys.side_effect = [
        module.ControlInputUnavailableError("keypad disconnected"),
        module.ControlInputUnavailableError("keypad disconnected"),
        [],
        ["q"],
    ]
    session.backend.stop.reset_mock()
    module.run_session(session, sleep=lambda _: None)
    assert session.phase == "input_failed"
    assert session.path.read_bytes() == original
    session.backend.stop.assert_called_once()
    session.backend.close.assert_called_once()


def test_complete_replay_uses_real_backend_without_any_live_gello_read(session, backend):
    record_and_save(session)
    original = session.path.read_bytes()
    backend.open = Mock()
    backend.is_input_ready.return_value = False
    backend.poll.side_effect = AssertionError("automatic motion must not call teleop.poll")
    backend._read_gello_leader = Mock(side_effect=AssertionError("automatic motion must not read GELLO"))  # noqa: SLF001
    backend.key_reader = Mock()
    backend.key_reader.is_input_ready.return_value = True
    session.backend = backend
    clock = [0.0]
    session.monotonic = lambda: clock[0]
    first = True

    def keys():
        nonlocal first
        if first:
            first = False
            return ["h"]
        assert clock[0] < 20, "replay did not finish"
        return ["q"] if session.phase == "idle" else []

    def sleep(duration):
        clock[0] += duration

    backend.key_reader.poll.side_effect = keys
    module.run_session(session, sleep=sleep, monotonic=lambda: clock[0])
    assert session.phase == "idle"
    assert clock[0] >= 10  # Countdown was preserved.
    backend.robot.rtde_control.servoJ.assert_called()
    backend.poll.assert_not_called()
    backend._read_gello_leader.assert_not_called()  # noqa: SLF001
    assert session.path.read_bytes() == original


def test_robot_and_gripper_faults_are_not_masked_as_gello_recovery(backend):
    backend._check_robot_safety.side_effect = RuntimeError("UR protective stop")  # noqa: SLF001
    with pytest.raises(RuntimeError, match="UR protective stop"):
        backend.read_keys()
    backend._check_robot_safety.side_effect = None  # noqa: SLF001
    backend._gripper_error = RuntimeError("RG2 connection failed")  # noqa: SLF001
    with pytest.raises(RuntimeError, match="RG2 connection failed"):
        backend.read_keys()


def test_gripper_rollback_restores_shared_gello_sender_and_original_force(backend):
    from scripts.ur10_gello_input import SafeUr10GelloTeleop

    assert type(backend)._send_gripper_sync is SafeUr10GelloTeleop._send_gripper_sync  # noqa: SLF001
    factory = sys.modules["lerobot.robots"].make_robot_from_config
    assert factory.call_args.args[0].gripper_max_force == 20
    assert factory.call_args.args[0].gripper_max_width == 100


def test_gripper_rollback_accepts_records_with_optional_event_metadata(session):
    record_and_save(session)
    data = json.loads(session.path.read_text())
    assert "gripper_mode" not in data
    assert "gripper_events" not in data
    data["gripper_mode"] = "binary_gello_open_close_events"
    data["gripper_events"] = [{"t": 0, "gripper_open": 1}, {"t": 0.08, "gripper_open": 0}]
    session.path.write_text(json.dumps(data))
    original = session.path.read_bytes()
    session.saved = module.load_trajectory(session.path, DEFAULT_HOME)
    session.tick(["h"])
    finish_motion(session)
    assert session.phase == "idle"
    assert session.path.read_bytes() == original
