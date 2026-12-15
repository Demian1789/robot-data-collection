# ruff: noqa: SLF001

from enum import Enum
import queue
import sys
import threading
import time
import types
from typing import ClassVar

import pytest

from scripts import ur10_aligned_recorder as aligned

# These existing motion/media fixtures intentionally simulate subsecond episodes.
pytestmark = pytest.mark.usefixtures("subsecond_collection_saves")


class TeleopEvents(Enum):
    RESET_TO_INITIAL = "reset_to_initial"
    START_EPISODE = "start_episode"
    END_EPISODE = "end_episode"


def sample(ts: float, value: str) -> aligned.TimestampedSample:
    return aligned.TimestampedSample(timestamp_s=ts, value=value)


def strict_alignment_result(accepted: int = 1) -> aligned.AlignmentResult:
    return aligned.AlignmentResult(
        frames=[],
        report=aligned.AlignmentReport(
            master_total=accepted,
            master_considered=accepted,
            accepted=accepted,
            dropped_camera_lag=0,
            dropped_action_lag=0,
        ),
    )


def test_reset_during_recording_ends_episode_before_robot_reset():
    events = {"reset_to_initial": False}

    handled = aligned._defer_reset_until_episode_boundary(
        {TeleopEvents.RESET_TO_INITIAL: True},
        events,
        is_recording=True,
    )

    assert handled is True
    assert events["end_current_episode"] is True
    assert events["exit_early"] is True
    assert events["episode_end_reason"] == "reset_to_initial"
    assert events["reset_to_initial"] is False
    assert events["deferred_reset_to_initial"] is True


def test_reset_outside_recording_is_not_deferred():
    events = {"reset_to_initial": False}

    handled = aligned._defer_reset_until_episode_boundary(
        {TeleopEvents.RESET_TO_INITIAL: True},
        events,
        is_recording=False,
    )

    assert handled is False
    assert events == {"reset_to_initial": False}


def test_auto_reset_starts_after_validation_but_discard_still_returns_home():
    assert aligned._should_auto_reset_after_episode(
        outcome="validation_passed",
        auto_reset_requested=True,
        dataset_auto_reset=False,
    )
    assert aligned._should_auto_reset_after_episode(
        outcome="discarded",
        auto_reset_requested=True,
        dataset_auto_reset=False,
    )
    assert not aligned._should_auto_reset_after_episode(
        outcome="validation_failed",
        auto_reset_requested=True,
        dataset_auto_reset=True,
    )
    assert not aligned._should_auto_reset_after_episode(
        outcome="save_failed",
        auto_reset_requested=True,
        dataset_auto_reset=True,
    )


def test_wait_for_episode_start_rejects_start_until_gamepad_is_ready():
    events = {"start_episode": True, "stop_recording": False, "teleop_ready": False}
    event_lock = threading.Lock()
    stop_event = threading.Event()

    def arm_controller():
        time.sleep(0.05)
        with event_lock:
            events["teleop_ready"] = True

    thread = threading.Thread(target=arm_controller)
    thread.start()
    try:
        assert aligned._wait_for_episode_start(events, event_lock, stop_event) is True
    finally:
        thread.join(timeout=1.0)

    assert events["start_episode"] is False


def test_wait_for_episode_start_drains_background_events_while_idle():
    events = {"start_episode": False, "stop_recording": False, "teleop_ready": True}
    event_lock = threading.Lock()
    stop_event = threading.Event()
    callback_count = 0

    def idle_callback():
        nonlocal callback_count
        callback_count += 1
        if callback_count == 2:
            with event_lock:
                events["start_episode"] = True

    assert (
        aligned._wait_for_episode_start(
            events,
            event_lock,
            stop_event,
            idle_callback=idle_callback,
        )
        is True
    )
    assert callback_count == 2


def test_wait_for_episode_start_blocks_until_delete_and_speech_complete():
    events = {"start_episode": True, "teleop_ready": True, "delete_latest_busy": True}
    lock = threading.Lock()
    stop = threading.Event()
    callbacks = []

    def finish_deletion():
        callbacks.append("delete-and-speech-finished")
        with lock:
            events["delete_latest_busy"] = False

    assert aligned._wait_for_episode_start(events, lock, stop, idle_callback=finish_deletion)
    assert callbacks == ["delete-and-speech-finished"]


def test_status_speech_queue_serializes_and_isolates_tts_failure():
    attempts = []

    def fake_say(text, *, blocking, language):
        attempts.append((text, blocking, language))
        if text == "bad":
            raise RuntimeError("speaker unavailable")

    speech = aligned.StatusSpeechQueue(enabled=True, say_fn=fake_say)
    speech.speak("bad", language="cmn")
    speech.speak("good", language="cmn")
    speech.close(timeout_s=1.0)

    assert attempts == [("bad", True, "cmn"), ("good", True, "cmn")]


def test_critical_status_speech_replaces_stale_pending_messages():
    attempts = []
    first_started = threading.Event()
    release_first = threading.Event()

    def fake_say(text, *, blocking, language):
        attempts.append(text)
        if text == "active":
            first_started.set()
            assert release_first.wait(timeout=1.0)

    speech = aligned.StatusSpeechQueue(enabled=True, say_fn=fake_say)
    speech.speak("active")
    assert first_started.wait(timeout=1.0)
    speech.speak("stale")
    speech.speak(
        "critical",
        priority=aligned.SPEECH_PRIORITY_CRITICAL,
        replace_pending=True,
    )
    release_first.set()
    speech.close(timeout_s=1.0)

    assert attempts == ["active", "critical"]


def test_capture_episode_drains_background_events_during_recording():
    capture = aligned.EpisodeCaptureBuffer()
    events = {"stop_recording": False}
    event_lock = threading.Lock()
    stop_event = threading.Event()
    callback_count = 0

    def idle_callback():
        nonlocal callback_count
        callback_count += 1
        if callback_count == 2:
            with event_lock:
                events["exit_early"] = True
                events["episode_end_reason"] = "end_episode"

    reason = aligned._capture_episode(
        capture=capture,
        camera_names=[],
        events=events,
        event_lock=event_lock,
        stop_event=stop_event,
        control_time_s=0,
        idle_callback=idle_callback,
    )

    assert reason == "end_episode"
    assert callback_count == 2


@pytest.mark.parametrize(
    ("reason", "expected_key"),
    [
        ("end_episode", "end"),
        ("timeout", "end"),
        ("reset_to_initial", "end"),
        ("gamepad_disconnected", "input_lost"),
        ("control_loop_error", "control_error"),
        ("discarded", None),
        ("operator_quit", None),
        ("rerecord", None),
    ],
)
def test_episode_end_speech_distinguishes_normal_and_abnormal_reasons(reason, expected_key):
    speech = aligned._episode_end_speech(12, reason)

    if expected_key is None:
        assert speech is None
    else:
        assert speech is not None
        assert speech[0] == expected_key
        assert "12" in speech[1]
        assert "12" in speech[2]


def _install_control_loop_stubs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    stop_event: threading.Event,
    apply_events,
    reset_pending=None,
    cancel_reset=None,
    sync_hold=None,
) -> None:
    record_module = types.ModuleType("lerobot.scripts.lerobot_record")
    record_module._apply_teleop_events_to_record_events = apply_events
    record_module._cancel_reset_to_initial_pose = cancel_reset or (lambda robot, teleop: None)
    record_module._read_teleop_events = lambda teleop: teleop.get_teleop_events()
    record_module._reset_to_initial_pose_pending = reset_pending or (lambda robot: False)
    record_module._sync_teleop_hold_pose_to_robot = sync_hold or (lambda teleop: None)

    teleop_utils_module = types.ModuleType("lerobot.teleoperators.utils")
    teleop_utils_module.TeleopEvents = TeleopEvents
    robot_utils_module = types.ModuleType("lerobot.utils.robot_utils")
    robot_utils_module.precise_sleep = lambda duration: stop_event.set()

    monkeypatch.setitem(sys.modules, "lerobot", types.ModuleType("lerobot"))
    monkeypatch.setitem(sys.modules, "lerobot.scripts", types.ModuleType("lerobot.scripts"))
    monkeypatch.setitem(sys.modules, "lerobot.scripts.lerobot_record", record_module)
    monkeypatch.setitem(sys.modules, "lerobot.teleoperators", types.ModuleType("lerobot.teleoperators"))
    monkeypatch.setitem(sys.modules, "lerobot.teleoperators.utils", teleop_utils_module)
    monkeypatch.setitem(sys.modules, "lerobot.utils", types.ModuleType("lerobot.utils"))
    monkeypatch.setitem(sys.modules, "lerobot.utils.robot_utils", robot_utils_module)


def _run_one_control_cycle(
    *,
    teleop,
    events,
    stop_event,
    capture,
    robot,
    episode_gated_teleop=False,
    auto_reset_after_episode_end=False,
) -> None:
    fallback_observation = {
        "tcp.x": 0.0,
        "tcp.y": 0.0,
        "tcp.z": 0.0,
        "tcp.rx": 0.0,
        "tcp.ry": 0.0,
        "tcp.rz": 0.0,
        "gripper.pos": 1.0,
    }
    aligned._control_loop_aligned(
        robot=robot,
        teleop=teleop,
        action_buffer=types.SimpleNamespace(
            update=lambda action_values, *_args: types.SimpleNamespace(
                action_values=dict(action_values),
                timestamp_s=0.0,
            )
        ),
        observation_buffer=types.SimpleNamespace(
            latest=lambda: dict(fallback_observation),
            update=lambda observation: None,
        ),
        capture=capture,
        events=events,
        event_lock=threading.Lock(),
        stop_event=stop_event,
        control_hz=60.0,
        teleop_action_processor=lambda value: value[0],
        robot_action_processor=lambda value: value[0],
        episode_gated_teleop=episode_gated_teleop,
        auto_reset_after_episode_end=auto_reset_after_episode_end,
    )


def test_capture_current_tcp_as_initial_pose_uses_connected_robot_pose():
    robot = types.SimpleNamespace(
        rtde_receive=types.SimpleNamespace(getActualTCPPose=lambda: [0.1, -0.2, 0.3, 0.4, -0.5, 0.6]),
        config=types.SimpleNamespace(initial_pose=None),
    )

    pose = aligned._capture_current_tcp_as_initial_pose(robot)

    assert pose == pytest.approx((0.1, -0.2, 0.3, 0.4, -0.5, 0.6))
    assert robot.config.initial_pose == pytest.approx(list(pose))


@pytest.mark.parametrize(
    ("position_error_m", "rotation_error_rad", "expected"),
    [
        (0.019, 0.099, True),
        (0.021, 0.099, False),
        (0.019, 0.101, False),
    ],
)
def test_episode_start_pose_check_uses_twice_reset_tolerance(
    position_error_m: float,
    rotation_error_rad: float,
    expected: bool,
):
    robot = types.SimpleNamespace(
        config=types.SimpleNamespace(
            initial_pose=[0.0] * 6,
            reset_tcp_tolerance_pos=0.01,
            reset_tcp_tolerance_rot=0.05,
        ),
        rtde_receive=types.SimpleNamespace(getActualTCPPose=lambda: [0.0] * 6),
        _tcp_pose_error=lambda current, target: (position_error_m, rotation_error_rad),
    )

    assert aligned._robot_at_verified_initial_tcp_pose(robot) is expected
    assert robot.config.reset_tcp_tolerance_pos == pytest.approx(0.01)
    assert robot.config.reset_tcp_tolerance_rot == pytest.approx(0.05)


def test_episode_gated_teleop_holds_robot_while_waiting(monkeypatch: pytest.MonkeyPatch):
    stop_event = threading.Event()
    _install_control_loop_stubs(
        monkeypatch,
        stop_event=stop_event,
        apply_events=lambda teleop_events, events, allow_episode_controls=True: None,
    )

    teleop = types.SimpleNamespace(
        is_input_ready=lambda: True,
        get_connection_generation=lambda: 0,
        read_control_sample=lambda: ({}, {"linear_x.vel": 1.0}),
    )
    robot = types.SimpleNamespace(send_action=lambda action: (_ for _ in ()).throw(AssertionError(action)))

    _run_one_control_cycle(
        teleop=teleop,
        events={"is_recording": False, "stop_recording": False},
        stop_event=stop_event,
        capture=types.SimpleNamespace(),
        robot=robot,
        episode_gated_teleop=True,
    )


def test_episode_gated_start_rebases_without_sending_stale_sample(monkeypatch: pytest.MonkeyPatch):
    stop_event = threading.Event()
    sync_calls = []
    _install_control_loop_stubs(
        monkeypatch,
        stop_event=stop_event,
        apply_events=lambda teleop_events, events, allow_episode_controls=True: None,
        sync_hold=lambda teleop: sync_calls.append(teleop),
    )

    teleop = types.SimpleNamespace(
        is_input_ready=lambda: True,
        get_connection_generation=lambda: 0,
        read_control_sample=lambda: ({TeleopEvents.START_EPISODE: True}, {"linear_x.vel": 1.0}),
    )
    robot = types.SimpleNamespace(
        send_action=lambda action: (_ for _ in ()).throw(AssertionError(action)),
        config=types.SimpleNamespace(
            initial_pose=[0.1, -0.2, 0.3, 0.4, -0.5, 0.6],
            reset_tcp_tolerance_pos=0.01,
            reset_tcp_tolerance_rot=0.05,
        ),
        rtde_receive=types.SimpleNamespace(getActualTCPPose=lambda: [0.1, -0.2, 0.3, 0.4, -0.5, 0.6]),
        _tcp_pose_error=lambda current, target: (0.0, 0.0),
    )
    events = {"is_recording": False, "stop_recording": False}

    _run_one_control_cycle(
        teleop=teleop,
        events=events,
        stop_event=stop_event,
        capture=types.SimpleNamespace(),
        robot=robot,
        episode_gated_teleop=True,
    )

    assert sync_calls == [teleop]
    assert events["start_episode"] is True


def test_episode_gated_start_returns_home_then_starts_automatically(monkeypatch: pytest.MonkeyPatch):
    sync_calls = []

    class FakeRobot:
        def __init__(self):
            self.current_pose = [0.2, -0.2, 0.3, 0.4, -0.5, 0.6]
            self.pending = False
            self.reset_requests = 0
            self.config = types.SimpleNamespace(
                initial_pose=[0.1, -0.2, 0.3, 0.4, -0.5, 0.6],
                reset_tcp_tolerance_pos=0.01,
                reset_tcp_tolerance_rot=0.05,
                use_gripper=True,
            )
            self.rtde_receive = types.SimpleNamespace(getActualTCPPose=lambda: self.current_pose)
            self.gripper = types.SimpleNamespace(get_gripper_width_normalized=lambda: 1.0)

        @staticmethod
        def _tcp_pose_error(current, target):
            return (abs(current[0] - target[0]), 0.0)

        def request_reset_to_initial_pose(self):
            self.reset_requests += 1
            self.pending = True
            return True

        def send_action(self, action):
            assert action == {}
            return {}

    robot = FakeRobot()
    events = {"is_recording": False, "stop_recording": False}

    first_stop = threading.Event()
    _install_control_loop_stubs(
        monkeypatch,
        stop_event=first_stop,
        apply_events=lambda teleop_events, events, allow_episode_controls=True: None,
        reset_pending=lambda robot: robot.pending,
        sync_hold=lambda teleop: sync_calls.append(teleop),
    )
    first_teleop = types.SimpleNamespace(
        is_input_ready=lambda: True,
        get_connection_generation=lambda: 0,
        read_control_sample=lambda: ({TeleopEvents.START_EPISODE: True}, {"linear_x.vel": 1.0}),
        execute_control_sample=lambda robot, act: (_ for _ in ()).throw(AssertionError(act)),
    )
    _run_one_control_cycle(
        teleop=first_teleop,
        events=events,
        stop_event=first_stop,
        capture=aligned.EpisodeCaptureBuffer(),
        robot=robot,
        episode_gated_teleop=True,
    )

    assert robot.reset_requests == 1
    assert events["start_after_reset"] is True
    assert events.get("start_episode", False) is False
    assert sync_calls == []

    robot.current_pose = list(robot.config.initial_pose)
    robot.pending = False
    second_stop = threading.Event()
    _install_control_loop_stubs(
        monkeypatch,
        stop_event=second_stop,
        apply_events=lambda teleop_events, events, allow_episode_controls=True: None,
        reset_pending=lambda robot: robot.pending,
        sync_hold=lambda teleop: sync_calls.append(teleop),
    )
    second_teleop = types.SimpleNamespace(
        is_input_ready=lambda: True,
        get_connection_generation=lambda: 0,
        read_control_sample=lambda: ({}, {"linear_x.vel": 1.0}),
        execute_control_sample=lambda robot, act: (_ for _ in ()).throw(AssertionError(act)),
    )
    _run_one_control_cycle(
        teleop=second_teleop,
        events=events,
        stop_event=second_stop,
        capture=aligned.EpisodeCaptureBuffer(),
        robot=robot,
        episode_gated_teleop=True,
    )

    assert events["start_after_reset"] is False
    assert events["start_episode"] is True
    assert sync_calls == [second_teleop]


def test_episode_gated_end_stops_motion_and_requests_boundary_reset(monkeypatch: pytest.MonkeyPatch):
    stop_event = threading.Event()

    def apply_events(teleop_events, events, *, allow_episode_controls=True):
        if teleop_events.get(TeleopEvents.END_EPISODE):
            events["end_current_episode"] = True
            events["exit_early"] = True
            events["episode_end_reason"] = "end_episode"

    _install_control_loop_stubs(monkeypatch, stop_event=stop_event, apply_events=apply_events)
    teleop = types.SimpleNamespace(
        is_input_ready=lambda: True,
        get_connection_generation=lambda: 0,
        read_control_sample=lambda: ({TeleopEvents.END_EPISODE: True}, {"linear_x.vel": 1.0}),
    )
    robot = types.SimpleNamespace(send_action=lambda action: (_ for _ in ()).throw(AssertionError(action)))
    events = {"is_recording": True, "stop_recording": False}

    _run_one_control_cycle(
        teleop=teleop,
        events=events,
        stop_event=stop_event,
        capture=types.SimpleNamespace(),
        robot=robot,
        episode_gated_teleop=True,
        auto_reset_after_episode_end=True,
    )

    assert events["episode_end_reason"] == "end_episode"
    assert events["auto_reset_after_episode_end"] is True


def test_episode_gated_discard_stops_motion_and_requests_boundary_reset(monkeypatch: pytest.MonkeyPatch):
    stop_event = threading.Event()

    def apply_events(teleop_events, events, *, allow_episode_controls=True):
        if teleop_events.get("discard"):
            events["discard_current_episode"] = True
            events["exit_early"] = True
            events["episode_end_reason"] = "discarded"

    _install_control_loop_stubs(monkeypatch, stop_event=stop_event, apply_events=apply_events)

    class FakeTeleop:
        def is_input_ready(self):
            return True

        def get_connection_generation(self):
            return 0

        def read_control_sample(self):
            return {"discard": True}, {"linear_x.vel": 1.0}

    class FakeRobot:
        def __init__(self):
            self.send_calls = 0

        def send_action(self, action):
            self.send_calls += 1

    robot = FakeRobot()
    capture = types.SimpleNamespace(add_action=lambda *args: (_ for _ in ()).throw(AssertionError()))
    events = {"is_recording": True, "stop_recording": False}

    _run_one_control_cycle(
        teleop=FakeTeleop(),
        events=events,
        stop_event=stop_event,
        capture=capture,
        robot=robot,
        episode_gated_teleop=True,
        auto_reset_after_episode_end=True,
    )

    assert robot.send_calls == 0
    assert events["discard_current_episode"] is True
    assert events["auto_reset_after_episode_end"] is True
    assert events.get("stop_recording", False) is False


def test_control_loop_sends_nothing_when_poll_detects_disconnect(monkeypatch: pytest.MonkeyPatch):
    stop_event = threading.Event()
    _install_control_loop_stubs(
        monkeypatch,
        stop_event=stop_event,
        apply_events=lambda teleop_events, events, allow_episode_controls=True: None,
    )

    class FakeTeleop:
        def __init__(self):
            self.ready = True
            self.generation = 0

        def is_input_ready(self):
            return self.ready

        def get_connection_generation(self):
            return self.generation

        def read_control_sample(self):
            self.ready = False
            self.generation += 1
            return {}, {"linear_x.vel": 1.0}

    class FakeRobot:
        def __init__(self):
            self.send_calls = 0

        def send_action(self, action):
            self.send_calls += 1

    robot = FakeRobot()
    events = {"is_recording": True, "stop_recording": False}

    _run_one_control_cycle(
        teleop=FakeTeleop(),
        events=events,
        stop_event=stop_event,
        capture=types.SimpleNamespace(),
        robot=robot,
    )

    assert robot.send_calls == 0
    assert events["discard_current_episode"] is True
    assert events["exit_early"] is True
    assert events["episode_end_reason"] == "gamepad_disconnected"


def test_control_loop_discards_episode_while_input_sample_stays_stale(monkeypatch: pytest.MonkeyPatch):
    stop_event = threading.Event()
    _install_control_loop_stubs(
        monkeypatch,
        stop_event=stop_event,
        apply_events=lambda teleop_events, events, allow_episode_controls=True: None,
    )

    class FakeTeleop:
        def is_input_ready(self):
            return False

        def get_connection_generation(self):
            return 1

        def read_control_sample(self):
            return {}, {"linear_x.vel": 1.0}

    class FakeRobot:
        def __init__(self):
            self.send_calls = 0

        def send_action(self, action):
            self.send_calls += 1

    robot = FakeRobot()
    events = {"is_recording": True, "stop_recording": False}

    _run_one_control_cycle(
        teleop=FakeTeleop(),
        events=events,
        stop_event=stop_event,
        capture=types.SimpleNamespace(),
        robot=robot,
    )

    assert robot.send_calls == 0
    assert events["discard_current_episode"] is True
    assert events["exit_early"] is True
    assert events["episode_end_reason"] == "gamepad_disconnected"


def test_control_loop_advances_known_pose_reset_while_gamepad_stays_disarmed(
    monkeypatch: pytest.MonkeyPatch,
):
    stop_event = threading.Event()

    class FakeRobot:
        def __init__(self):
            self.reset_pending = True
            self.sent_actions = []

        def send_action(self, action):
            self.sent_actions.append(action)
            self.reset_pending = False
            return action

    robot = FakeRobot()
    _install_control_loop_stubs(
        monkeypatch,
        stop_event=stop_event,
        apply_events=lambda teleop_events, events, allow_episode_controls=True: None,
        reset_pending=lambda current_robot: current_robot.reset_pending,
    )

    class FakeTeleop:
        def is_input_ready(self):
            return False

        def get_connection_generation(self):
            return 1

        def read_control_sample(self):
            return {}, {"linear_x.vel": 1.0, "gripper.pos": -1.0}

    events = {"is_recording": False, "stop_recording": False}
    _run_one_control_cycle(
        teleop=FakeTeleop(),
        events=events,
        stop_event=stop_event,
        capture=types.SimpleNamespace(),
        robot=robot,
    )

    assert robot.sent_actions == [{}]
    assert robot.reset_pending is False


def test_start_cancels_reset_without_announcing_reset_completion(monkeypatch: pytest.MonkeyPatch):
    stop_event = threading.Event()

    class FakeRobot:
        reset_pending = True

    robot = FakeRobot()

    def cancel_reset(current_robot, teleop):
        current_robot.reset_pending = False

    _install_control_loop_stubs(
        monkeypatch,
        stop_event=stop_event,
        apply_events=lambda teleop_events, events, allow_episode_controls=True: None,
        reset_pending=lambda current_robot: current_robot.reset_pending,
        cancel_reset=cancel_reset,
    )
    monkeypatch.setattr(
        aligned.gripper_semantics,
        "teleop_action_to_official_dataset_action",
        lambda action: action,
    )
    monkeypatch.setattr(
        aligned.gripper_semantics,
        "hardware_observation_to_official_dataset_observation",
        lambda observation: observation,
    )

    action = {
        "tcp.x": 0.1,
        "tcp.y": 0.2,
        "tcp.z": 0.3,
        "tcp.rx": 0.4,
        "tcp.ry": 0.5,
        "tcp.rz": 0.6,
        "gripper.pos": 0.0,
    }

    class FakeTeleop:
        def is_input_ready(self):
            return True

        def get_connection_generation(self):
            return 0

        def read_control_sample(self):
            return {TeleopEvents.START_EPISODE: True}, action

        def execute_control_sample(self, current_robot, current_action):
            return current_action, current_action

    class FakeActionBuffer:
        def update(self, action_values, robot_action_to_send, sent_action):
            return types.SimpleNamespace(action_values=action_values, timestamp_s=0.0)

    class FakeObservationBuffer:
        def latest(self):
            return action

        def update(self, observation):
            return None

    events = {"is_recording": False, "stop_recording": False}
    aligned._control_loop_aligned(
        robot=robot,
        teleop=FakeTeleop(),
        action_buffer=FakeActionBuffer(),
        observation_buffer=FakeObservationBuffer(),
        capture=types.SimpleNamespace(add_action=lambda *args: None),
        events=events,
        event_lock=threading.Lock(),
        stop_event=stop_event,
        control_hz=60.0,
        teleop_action_processor=lambda value: value[0],
        robot_action_processor=lambda value: value[0],
    )

    assert events["start_episode"] is True
    assert events["reset_cancelled_voice_pending"] is True
    assert "reset_completed_voice_pending" not in events


def test_align_episode_uses_third_camera_as_master_and_nearest_neighbors():
    result = aligned.align_episode_samples(
        master_camera_samples=[sample(1.00, "third-0"), sample(1.10, "third-1")],
        follower_camera_samples=[sample(0.99, "wrist-0"), sample(1.12, "wrist-1")],
        action_samples=[sample(1.01, "action-0"), sample(1.09, "action-1")],
        target_fps=30,
        max_camera_lag_s=0.025,
        max_action_lag_s=0.030,
    )

    assert [frame.master.value for frame in result.frames] == ["third-0", "third-1"]
    assert [frame.follower.value for frame in result.frames] == ["wrist-0", "wrist-1"]
    assert [frame.action.value for frame in result.frames] == ["action-0", "action-1"]
    assert result.report.accepted == 2
    assert result.report.dropped_camera_lag == 0
    assert result.report.dropped_action_lag == 0


def test_align_episode_includes_additional_cameras_and_enforces_their_lag():
    result = aligned.align_episode_samples(
        master_camera_samples=[sample(1.00, "third-0"), sample(1.10, "third-1")],
        follower_camera_samples=[sample(1.00, "wrist-0"), sample(1.10, "wrist-1")],
        additional_camera_samples={
            "side_left": [sample(1.01, "left-0"), sample(1.11, "left-1")],
            "side_right": [sample(1.00, "right-0"), sample(1.20, "right-too-late")],
        },
        action_samples=[sample(1.00, "action-0"), sample(1.10, "action-1")],
        target_fps=30,
        max_camera_lag_s=0.025,
        max_action_lag_s=0.030,
    )

    assert len(result.frames) == 1
    assert {name: entry.value for name, entry in result.frames[0].additional_cameras.items()} == {
        "side_left": "left-0",
        "side_right": "right-0",
    }
    assert result.report.dropped_camera_lag == 1
    assert result.report.is_strictly_aligned is False


def test_align_episode_drops_frames_when_wrist_lag_exceeds_threshold():
    result = aligned.align_episode_samples(
        master_camera_samples=[sample(1.00, "third-0"), sample(1.10, "third-1")],
        follower_camera_samples=[sample(1.00, "wrist-0"), sample(1.20, "wrist-too-late")],
        action_samples=[sample(1.00, "action-0"), sample(1.10, "action-1")],
        target_fps=30,
        max_camera_lag_s=0.025,
        max_action_lag_s=0.030,
    )

    assert [frame.master.value for frame in result.frames] == ["third-0"]
    assert result.report.accepted == 1
    assert result.report.dropped_camera_lag == 1
    assert result.report.dropped_action_lag == 0
    assert result.report.is_strictly_aligned is False


def test_align_episode_drops_frames_when_action_lag_exceeds_threshold():
    result = aligned.align_episode_samples(
        master_camera_samples=[sample(1.00, "third-0"), sample(1.10, "third-1")],
        follower_camera_samples=[sample(1.00, "wrist-0"), sample(1.10, "wrist-1")],
        action_samples=[sample(1.00, "action-0"), sample(1.20, "action-too-late")],
        target_fps=30,
        max_camera_lag_s=0.025,
        max_action_lag_s=0.030,
    )

    assert [frame.master.value for frame in result.frames] == ["third-0"]
    assert result.report.accepted == 1
    assert result.report.dropped_camera_lag == 0
    assert result.report.dropped_action_lag == 1
    assert result.report.is_strictly_aligned is False


def test_alignment_accepts_a_tiny_configured_action_drop_rate():
    report = aligned.AlignmentReport(
        master_total=1531,
        master_considered=766,
        accepted=765,
        dropped_camera_lag=0,
        dropped_action_lag=1,
        max_dropped_action_lag=2,
        max_dropped_action_fraction=0.005,
    )

    assert report.is_strictly_aligned is True


def test_alignment_rejects_action_drops_above_configured_fraction():
    report = aligned.AlignmentReport(
        master_total=30,
        master_considered=15,
        accepted=14,
        dropped_camera_lag=0,
        dropped_action_lag=1,
        max_dropped_action_lag=2,
        max_dropped_action_fraction=0.005,
    )

    assert report.is_strictly_aligned is False


def test_alignment_rejects_camera_lag_drops_by_default():
    report = aligned.AlignmentReport(
        master_total=1531,
        master_considered=766,
        accepted=765,
        dropped_camera_lag=1,
        dropped_action_lag=0,
        max_dropped_action_lag=2,
        max_dropped_action_fraction=0.005,
    )

    assert report.is_strictly_aligned is False


def test_alignment_accepts_a_tiny_configured_camera_drop_rate():
    report = aligned.AlignmentReport(
        master_total=1390,
        master_considered=696,
        accepted=695,
        dropped_camera_lag=1,
        dropped_action_lag=0,
        max_dropped_camera_lag=2,
        max_dropped_camera_fraction=0.005,
        max_dropped_action_lag=2,
        max_dropped_action_fraction=0.005,
    )

    assert report.is_strictly_aligned is True


def test_align_episode_downsamples_master_camera_to_dataset_fps():
    result = aligned.align_episode_samples(
        master_camera_samples=[
            sample(1.000, "third-0"),
            sample(1.033, "third-1"),
            sample(1.067, "third-2"),
            sample(1.100, "third-3"),
        ],
        follower_camera_samples=[
            sample(1.000, "wrist-0"),
            sample(1.033, "wrist-1"),
            sample(1.067, "wrist-2"),
            sample(1.100, "wrist-3"),
        ],
        action_samples=[
            sample(1.000, "action-0"),
            sample(1.033, "action-1"),
            sample(1.067, "action-2"),
            sample(1.100, "action-3"),
        ],
        target_fps=15,
        max_camera_lag_s=0.025,
        max_action_lag_s=0.030,
    )

    assert [frame.master.value for frame in result.frames] == ["third-0", "third-2"]
    assert result.report.master_considered == 2
    assert result.report.accepted == 2
    assert result.report.is_strictly_aligned is True


def test_capture_camera_prune_is_monotonic_and_rejects_late_old_frames():
    capture = aligned.EpisodeCaptureBuffer()
    capture.begin(["third", "wrist"])
    capture.add_camera_frame("third", 1.0, "third-old")
    capture.add_camera_frame("third", 2.0, "third-new")
    capture.add_camera_frame("wrist", 1.2, "wrist-old")
    capture.add_camera_frame("wrist", 2.2, "wrist-new")
    capture.add_action(1.5, {"a": 1}, {"s": 1})

    capture.prune_camera_frames_before(1.5)
    capture.prune_camera_frames_before(1.4)  # The floor must never move backwards.
    capture.add_camera_frame("third", 1.45, "late-old")
    capture.add_camera_frame("third", 2.4, "third-latest")

    cameras, actions = capture.snapshot()

    assert [entry.value for entry in cameras["third"]] == ["third-new", "third-latest"]
    assert [entry.value for entry in cameras["wrist"]] == ["wrist-new"]
    assert len(actions) == 1
    assert actions[0].timestamp_s == pytest.approx(1.5)


def test_write_aligned_episode_writes_nothing_when_any_frame_exceeds_threshold():
    capture = aligned.EpisodeCaptureBuffer()
    capture.begin(["third", "wrist"])
    capture.add_camera_frame("third", 1.00, "third-0")
    capture.add_camera_frame("third", 1.10, "third-1")
    capture.add_camera_frame("wrist", 1.00, "wrist-0")
    capture.add_camera_frame("wrist", 1.20, "wrist-too-late")
    capture.add_action(1.00, {"a": 0}, {"s": 0})
    capture.add_action(1.10, {"a": 1}, {"s": 1})
    capture.end()

    class FakeDataset:
        fps = 30
        features: ClassVar[dict] = {}

        def __init__(self):
            self.frames = []

        def add_frame(self, frame):
            self.frames.append(frame)

    dataset = FakeDataset()
    report = aligned.write_aligned_episode(
        capture=capture,
        dataset=dataset,
        robot_observation_processor=lambda obs: obs,
        single_task="task",
        master_camera="third",
        follower_camera="wrist",
        max_camera_lag_s=0.025,
        max_action_lag_s=0.030,
    )

    assert report.is_strictly_aligned is False
    assert report.dropped_camera_lag == 1
    assert dataset.frames == []


def test_write_aligned_frames_writes_precomputed_alignment_to_dataset(monkeypatch: pytest.MonkeyPatch):
    utils_module = types.ModuleType("lerobot.datasets.utils")

    def fake_build_dataset_frame(ds_features, values, prefix):
        if prefix == "observation":
            return {
                "observation.state": [values["s"]],
                "observation.images.third": values["third"],
                "observation.images.wrist": values["wrist"],
                "observation.images.side_left": values["side_left"],
                "observation.images.side_right": values["side_right"],
            }
        return {"action": [values["a"]]}

    utils_module.build_dataset_frame = fake_build_dataset_frame
    constants_module = types.ModuleType("lerobot.utils.constants")
    constants_module.ACTION = "action"
    constants_module.OBS_STR = "observation"
    monkeypatch.setitem(sys.modules, "lerobot.datasets.utils", utils_module)
    monkeypatch.setitem(sys.modules, "lerobot.utils.constants", constants_module)

    action_state = aligned.ActionStateSample(action={"a": 7.0}, observation={"s": 3.0})
    alignment = aligned.AlignmentResult(
        frames=[
            aligned.AlignedFrame(
                master=aligned.TimestampedSample(timestamp_s=1.0, value="third-image"),
                follower=aligned.TimestampedSample(timestamp_s=1.0, value="wrist-image"),
                action=aligned.TimestampedSample(timestamp_s=1.0, value=action_state),
                additional_cameras={
                    "side_left": aligned.TimestampedSample(timestamp_s=1.0, value="left-image"),
                    "side_right": aligned.TimestampedSample(timestamp_s=1.0, value="right-image"),
                },
            )
        ],
        report=aligned.AlignmentReport(
            master_total=1,
            master_considered=1,
            accepted=1,
            dropped_camera_lag=0,
            dropped_action_lag=0,
        ),
    )

    class FakeDataset:
        features: ClassVar[dict] = {
            "observation.state": {"dtype": "float32", "shape": [1], "names": ["s"]},
            "observation.images.third": {"dtype": "video", "shape": [1, 1, 3]},
            "observation.images.wrist": {"dtype": "video", "shape": [1, 1, 3]},
            "observation.images.side_left": {"dtype": "video", "shape": [1, 1, 3]},
            "observation.images.side_right": {"dtype": "video", "shape": [1, 1, 3]},
            "action": {"dtype": "float32", "shape": [1], "names": ["a"]},
        }

        def __init__(self):
            self.frames = []

        def add_frame(self, frame):
            self.frames.append(frame)

    dataset = FakeDataset()

    report = aligned.write_aligned_frames(
        alignment=alignment,
        dataset=dataset,
        robot_observation_processor=lambda obs: obs,
        single_task="task",
        master_camera="third",
        follower_camera="wrist",
    )

    assert report.is_strictly_aligned is True
    assert len(dataset.frames) == 1
    frame = dataset.frames[0]
    assert frame["observation.state"] == [3.0]
    assert frame["observation.images.third"] == "third-image"
    assert frame["observation.images.wrist"] == "wrist-image"
    assert frame["observation.images.side_left"] == "left-image"
    assert frame["observation.images.side_right"] == "right-image"
    assert frame["action"] == [7.0]
    assert frame["task"] == "task"


def test_clear_episode_buffer_if_present_skips_missing_buffer():
    class FakeDataset:
        episode_buffer = None

        def __init__(self):
            self.clear_calls = 0

        def clear_episode_buffer(self):
            self.clear_calls += 1
            raise TypeError("'NoneType' object is not subscriptable")

    dataset = FakeDataset()

    cleared = aligned._clear_episode_buffer_if_present(dataset)

    assert cleared is False
    assert dataset.clear_calls == 0


def test_clear_episode_buffer_if_present_clears_existing_buffer():
    class FakeDataset:
        def __init__(self):
            self.episode_buffer = {"size": 1}
            self.clear_calls = 0

        def clear_episode_buffer(self):
            self.clear_calls += 1
            self.episode_buffer = {"size": 0}

    dataset = FakeDataset()

    cleared = aligned._clear_episode_buffer_if_present(dataset)

    assert cleared is True
    assert dataset.clear_calls == 1


def test_capture_episode_with_nonpositive_time_limit_waits_for_manual_end():
    capture = aligned.EpisodeCaptureBuffer()
    events = {}
    event_lock = threading.Lock()
    stop_event = threading.Event()

    def end_episode():
        time.sleep(0.05)
        with event_lock:
            events["exit_early"] = True
            events["episode_end_reason"] = "manual"

    thread = threading.Thread(target=end_episode)
    thread.start()
    reason = aligned._capture_episode(
        capture=capture,
        camera_names=["third", "wrist"],
        events=events,
        event_lock=event_lock,
        stop_event=stop_event,
        control_time_s=0,
    )
    thread.join(timeout=1.0)

    assert reason == "manual"


def test_force_reset_to_initial_tcp_pose_waits_until_reset_finishes(monkeypatch: pytest.MonkeyPatch):
    record_module = types.ModuleType("lerobot.scripts.lerobot_record")
    pending_values = [True, True, False]
    events = []

    def fake_reset_pending(robot):
        events.append("pending")
        assert robot is fake_robot
        return pending_values.pop(0)

    record_module._reset_to_initial_pose_pending = fake_reset_pending
    monkeypatch.setitem(sys.modules, "lerobot", types.ModuleType("lerobot"))
    monkeypatch.setitem(sys.modules, "lerobot.scripts", types.ModuleType("lerobot.scripts"))
    monkeypatch.setitem(sys.modules, "lerobot.scripts.lerobot_record", record_module)

    class FakeRobot:
        def request_reset_to_initial_pose(self):
            events.append("request")

    fake_robot = FakeRobot()

    aligned._force_reset_to_initial_tcp_pose(
        fake_robot,
        timeout_s=1.0,
        poll_interval_s=0.1,
        sleep_fn=lambda duration: events.append(("sleep", duration)),
        monotonic_fn=lambda: 0.0,
    )

    assert events == ["request", "pending", ("sleep", 0.1), "pending", ("sleep", 0.1), "pending"]
    assert pending_values == []


def test_wait_for_control_loop_reset_drains_save_while_robot_returns(monkeypatch: pytest.MonkeyPatch):
    events = {"reset_to_initial": True}
    event_lock = threading.Lock()
    stop_event = threading.Event()
    callbacks = []
    poses = iter((False, True))

    monkeypatch.setattr(aligned, "_robot_at_verified_initial_tcp_pose", lambda _robot: next(poses))

    def drain_background_events():
        callbacks.append("drain")
        with event_lock:
            events["reset_to_initial"] = False

    assert aligned._wait_for_control_loop_reset(
        object(),
        events,
        event_lock,
        stop_event,
        idle_callback=drain_background_events,
        sleep_fn=lambda _seconds: None,
    )
    assert callbacks == ["drain", "drain"]


def test_startup_return_requires_blocking_move_success():
    calls = []
    robot = types.SimpleNamespace(move_to_initial_pose=lambda *, timeout: calls.append(timeout) or True)

    aligned._move_to_initial_tcp_pose_before_control(robot, timeout_s=12.0)

    assert calls == [12.0]

    failed_robot = types.SimpleNamespace(move_to_initial_pose=lambda *, timeout: False)
    with pytest.raises(RuntimeError, match="failed to reach"):
        aligned._move_to_initial_tcp_pose_before_control(failed_robot, timeout_s=12.0)


def test_reset_before_episode_defaults_on_but_can_be_disabled():
    assert aligned._reset_before_episode_enabled({}) is True
    assert aligned._reset_before_episode_enabled({"reset_before_episode": False}) is False


def test_resolve_episode_task_uses_absolute_episode_index():
    tasks = ["apple", "persimmon", "banana"]

    assert (
        aligned._resolve_episode_task(
            2,
            single_task="fallback",
            episode_task_provider=lambda episode_index: tasks[episode_index],
        )
        == "banana"
    )
    assert (
        aligned._resolve_episode_task(
            9,
            single_task="fallback",
            episode_task_provider=None,
        )
        == "fallback"
    )


def test_resolve_episode_task_rejects_empty_task():
    with pytest.raises(ValueError, match="episode 4 resolved to an empty task"):
        aligned._resolve_episode_task(
            4,
            single_task="fallback",
            episode_task_provider=lambda _episode_index: "  ",
        )


def test_resolve_episode_start_speech_uses_provider_message():
    message = aligned._resolve_episode_start_speech(
        30,
        lambda episode_index: f"苹果录制开始 {episode_index}",
    )

    assert message == "苹果录制开始 30"


def test_resolve_episode_start_speech_defaults_to_episode_number():
    assert aligned._resolve_episode_start_speech(30, None) == "开始录制第30条"


def test_resolve_episode_start_speech_rejects_empty_message():
    with pytest.raises(ValueError, match="empty message"):
        aligned._resolve_episode_start_speech(30, lambda _episode_index: "  ")


def test_saved_episode_speech_announces_collected_and_remaining_counts():
    english, chinese = aligned._saved_episode_speech(7, 50)

    assert english == "Save successful. 7 episodes collected, 43 remaining."
    assert chinese == "保存成功, 已采集7条, 剩余43条"


def test_saved_episode_speech_never_announces_negative_remaining_count():
    _english, chinese = aligned._saved_episode_speech(51, 50)

    assert chinese == "保存成功, 已采集51条, 剩余0条"


def test_failed_save_speech_announces_unchanged_counts_and_retry():
    english, chinese = aligned._failed_save_speech(7, 50)

    assert english == "Save failed. 7 episodes collected, 43 remaining. Please record again."
    assert chinese == "保存失败, 已采集7条, 剩余43条, 请重新录制"


def test_async_episode_saver_reports_completed_background_jobs():
    started = threading.Event()
    release = threading.Event()

    def save_fn(job):
        started.set()
        assert release.wait(timeout=1.0)
        return aligned.EpisodeSaveResult(
            episode_index=job.episode_index,
            saved_episode_count=job.episode_index + 1,
            accepted_frames=job.alignment.report.accepted,
        )

    saver = aligned.AsyncEpisodeSaver(max_queue_size=1, save_fn=save_fn)
    saver.start()
    try:
        saver.submit(aligned.EpisodeSaveJob(episode_index=0, alignment=strict_alignment_result(accepted=3)))

        assert started.wait(timeout=1.0)
        assert saver.drain_results() == []

        release.set()
        saver.join_pending()

        assert saver.drain_results() == [
            aligned.EpisodeSaveResult(episode_index=0, saved_episode_count=1, accepted_frames=3)
        ]
    finally:
        saver.close()


def test_async_episode_saver_preserves_each_episode_task():
    saved_tasks = []

    def save_fn(job):
        saved_tasks.append((job.episode_index, job.task))
        return aligned.EpisodeSaveResult(
            episode_index=job.episode_index,
            saved_episode_count=job.episode_index + 1,
            accepted_frames=job.alignment.report.accepted,
        )

    saver = aligned.AsyncEpisodeSaver(max_queue_size=2, save_fn=save_fn)
    saver.start()
    try:
        saver.submit(
            aligned.EpisodeSaveJob(
                episode_index=5,
                alignment=strict_alignment_result(),
                task="Pick up the apple.",
            )
        )
        saver.submit(
            aligned.EpisodeSaveJob(
                episode_index=6,
                alignment=strict_alignment_result(),
                task="Pick up the persimmon.",
            )
        )
        saver.join_pending()

        assert saved_tasks == [
            (5, "Pick up the apple."),
            (6, "Pick up the persimmon."),
        ]
    finally:
        saver.close()


def test_async_episode_saver_limits_queued_episode_snapshots():
    first_started = threading.Event()
    release = threading.Event()

    def save_fn(job):
        first_started.set()
        assert release.wait(timeout=1.0)
        return aligned.EpisodeSaveResult(
            episode_index=job.episode_index,
            saved_episode_count=job.episode_index + 1,
            accepted_frames=job.alignment.report.accepted,
        )

    saver = aligned.AsyncEpisodeSaver(max_queue_size=1, save_fn=save_fn)
    saver.start()
    try:
        saver.submit(aligned.EpisodeSaveJob(episode_index=0, alignment=strict_alignment_result()))
        assert first_started.wait(timeout=1.0)

        saver.submit(aligned.EpisodeSaveJob(episode_index=1, alignment=strict_alignment_result()), timeout_s=0.1)
        with pytest.raises(queue.Full):
            saver.submit(
                aligned.EpisodeSaveJob(episode_index=2, alignment=strict_alignment_result()),
                timeout_s=0.01,
            )

        release.set()
        saver.join_pending()
        assert [result.episode_index for result in saver.drain_results()] == [0, 1]
    finally:
        saver.close()


def test_async_episode_saver_surfaces_background_failure():
    def save_fn(job):
        raise RuntimeError(f"failed to save episode {job.episode_index}")

    saver = aligned.AsyncEpisodeSaver(max_queue_size=1, save_fn=save_fn)
    saver.start()
    try:
        saver.submit(aligned.EpisodeSaveJob(episode_index=4, alignment=strict_alignment_result()))

        with pytest.raises(RuntimeError, match="failed to save episode 4"):
            saver.join_pending()
    finally:
        saver.close()
