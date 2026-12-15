"""Offline tests for the safe GELLO input adapter."""

# ruff: noqa: SLF001

import os
import stat
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import ur10_gello_input as gello


def test_control_lock_is_shared_and_exclusive(tmp_path, monkeypatch):
    lock_path = tmp_path / "ur10-gello.lock"
    monkeypatch.setattr(gello, "COLLECTOR_LOCK_PATH", lock_path)
    monkeypatch.setattr(gello, "LEGACY_TELEOP_PID", tmp_path / "legacy.pid")
    first = object.__new__(gello.SafeUr10GelloTeleop)
    second = object.__new__(gello.SafeUr10GelloTeleop)
    first._lock_stream = None
    second._lock_stream = None

    first._acquire_control_lock()
    try:
        assert stat.S_IMODE(lock_path.stat().st_mode) == 0o666
        with pytest.raises(RuntimeError, match="another GELLO collection process"):
            second._acquire_control_lock()
    finally:
        if second._lock_stream is not None:
            second._lock_stream.close()
        first._lock_stream.close()


def test_controls_for_keys_maps_episode_and_dagger_actions():
    events, takeover, quit_requested = gello.controls_for_keys(["S", "i", "h"])

    assert events == {
        "start_episode": True,
        "end_episode": False,
        "discard_episode": False,
        "reset_to_initial": True,
    }
    assert takeover is True
    assert quit_requested is False


def test_gamepad_buttons_emit_only_rising_edge_function_keys():
    previous = [False] * gello.MIN_GAMEPAD_BUTTONS
    current = previous.copy()
    current[1] = True  # B/start
    current[3] = True  # Y/end
    current[5] = True  # RB/takeover

    assert set(gello.keys_for_gamepad_buttons(current, previous)) == {"s", "e", "i"}
    assert gello.keys_for_gamepad_buttons(current, current) == []


def test_control_reader_factory_selects_keyboard_or_gamepad():
    assert isinstance(gello.make_control_reader("keyboard"), gello.TerminalKeyReader)
    assert isinstance(gello.make_control_reader("gamepad"), gello.GamepadButtonReader)
    keypad = gello.make_control_reader("keypad", "/dev/input/event7")
    assert isinstance(keypad, gello.EvdevKeypadReader)
    assert keypad.device_path == "/dev/input/event7"


def test_keypad_nonblocking_uses_evdev_api_when_available():
    calls = []
    device = SimpleNamespace(set_nonblocking=lambda enabled: calls.append(enabled))

    gello.EvdevKeypadReader._set_nonblocking(device)

    assert calls == [True]


def test_keypad_nonblocking_supports_legacy_evdev(monkeypatch):
    calls = []

    def fake_fcntl(fd, operation, value=None):
        calls.append((fd, operation, value))
        return 4

    monkeypatch.setattr(gello.fcntl, "fcntl", fake_fcntl)

    gello.EvdevKeypadReader._set_nonblocking(SimpleNamespace(fd=17))

    assert calls == [
        (17, gello.fcntl.F_GETFL, None),
        (17, gello.fcntl.F_SETFL, 4 | gello.os.O_NONBLOCK),
    ]


def test_keypad_emits_only_key_down_edges_and_ignores_autorepeat():
    class FakeDevice:
        def __init__(self):
            self.events = []

        def read(self):
            events = list(self.events)
            self.events.clear()
            return events

    reader = gello.EvdevKeypadReader("/dev/input/event7")
    reader._evdev = SimpleNamespace(ecodes=SimpleNamespace(EV_KEY=1, KEY={31: "KEY_S"}))
    reader._device = FakeDevice()
    reader._device.events = [
        SimpleNamespace(type=1, code=31, value=1),
        SimpleNamespace(type=1, code=31, value=2),
    ]

    assert reader.poll() == ["s"]

    reader._device.events = [SimpleNamespace(type=1, code=31, value=1)]
    assert reader.poll() == []

    reader._device.events = [
        SimpleNamespace(type=1, code=31, value=0),
        SimpleNamespace(type=1, code=31, value=1),
    ]
    assert reader.poll() == ["s"]


def test_keypad_can_deliver_pause_without_console_output(monkeypatch):
    reader = gello.EvdevKeypadReader('/dev/input/event7', log_keypresses=False)
    reader._evdev = SimpleNamespace(ecodes=SimpleNamespace(EV_KEY=1, KEY={18: 'KEY_E'}))
    reader._device = SimpleNamespace(read=lambda: [SimpleNamespace(type=1, code=18, value=1)])

    def blocked_print(*args, **kwargs):
        raise AssertionError('keypress logging must not block pause delivery')

    monkeypatch.setattr('builtins.print', blocked_print)
    assert reader.poll() == ['e']


def test_keypad_auto_discovery_rejects_ambiguous_keyboards():
    required_codes = {1, 2, 3, 4, 5, 6}

    class FakeDevice:
        def __init__(self, path):
            self.name = "USB Keyboard"
            self.path = path

        def capabilities(self):
            return {99: required_codes}

        def close(self):
            return None

    reader = gello.EvdevKeypadReader()
    reader._evdev = SimpleNamespace(
        ecodes=SimpleNamespace(
            EV_KEY=99,
            KEY_S=1,
            KEY_E=2,
            KEY_D=3,
            KEY_H=4,
            KEY_Q=5,
            KEY_I=6,
        ),
        list_devices=lambda: ["/dev/input/event2", "/dev/input/event22"],
        InputDevice=FakeDevice,
    )

    with pytest.raises(RuntimeError, match="multiple keyboard devices"):
        reader._find_device_path()


def test_gamepad_rumble_runs_on_polling_thread():
    calls = []

    class FakeJoystick:
        def get_init(self):
            return True

        def get_numbuttons(self):
            return gello.MIN_GAMEPAD_BUTTONS

        def get_button(self, index):
            del index
            return False

        def rumble(self, low_frequency, high_frequency, duration_ms):
            calls.append((low_frequency, high_frequency, duration_ms))

    reader = gello.GamepadButtonReader()
    reader._pygame = SimpleNamespace(event=SimpleNamespace(pump=lambda: None))
    reader._joystick = FakeJoystick()
    reader._previous_buttons = (False,) * gello.MIN_GAMEPAD_BUTTONS

    reader.rumble(duration_ms=450, strength=0.8)
    assert calls == []

    reader.poll()

    assert calls == [(0.8, 0.8, 450)]


def test_gamepad_disconnect_waits_and_reconnects_without_stale_button_edge(monkeypatch):
    class FakeJoystick:
        def __init__(self, *, attached=True, buttons=None):
            self.attached = attached
            self.buttons = list(buttons or [False] * gello.MIN_GAMEPAD_BUTTONS)

        def init(self):
            return None

        def quit(self):
            return None

        def stop_rumble(self):
            return None

        def get_init(self):
            return True

        def get_attached(self):
            return self.attached

        def get_numbuttons(self):
            return len(self.buttons)

        def get_button(self, index):
            return self.buttons[index]

        def get_name(self):
            return "Fake Xbox Controller"

    disconnected = FakeJoystick(attached=False)
    held_buttons = [False] * gello.MIN_GAMEPAD_BUTTONS
    held_buttons[1] = True
    reconnected = FakeJoystick(buttons=held_buttons)
    joystick_api = SimpleNamespace(get_count=lambda: 1, Joystick=lambda index: reconnected)
    reader = gello.GamepadButtonReader()
    reader._pygame = SimpleNamespace(event=SimpleNamespace(pump=lambda: None), joystick=joystick_api)
    reader._joystick = disconnected
    reader._connection_generation = 1
    reader._previous_buttons = (False,) * gello.MIN_GAMEPAD_BUTTONS
    monkeypatch.setattr(gello.time, "monotonic", lambda: 10.0)

    assert reader.poll() == []
    assert reader.get_disconnect_count() == 1
    assert reader.get_connection_generation() == 2
    assert reader.is_input_ready() is True
    assert reader.poll() == []

    reconnected.buttons[1] = False
    assert reader.poll() == []
    reconnected.buttons[1] = True
    assert reader.poll() == ["s"]


def test_gamepad_disconnect_keeps_waiting_when_no_controller_is_available(monkeypatch):
    class FakeJoystick:
        def get_init(self):
            return False

        def quit(self):
            return None

        def stop_rumble(self):
            return None

    joystick_api = SimpleNamespace(get_count=lambda: 0)
    reader = gello.GamepadButtonReader()
    reader._pygame = SimpleNamespace(event=SimpleNamespace(pump=lambda: None), joystick=joystick_api)
    reader._joystick = FakeJoystick()
    reader._connection_generation = 1
    monkeypatch.setattr(gello.time, "monotonic", lambda: 10.0)

    assert reader.poll() == []
    assert reader.poll() == []
    assert reader.is_input_ready() is False
    assert reader.get_disconnect_count() == 1
    assert reader.get_connection_generation() == 1


def test_gamepad_uses_sdl_hotplug_events_when_get_attached_is_unavailable(monkeypatch):
    class FakeJoystick:
        def __init__(self, instance_id):
            self.instance_id = instance_id
            self.buttons = [False] * gello.MIN_GAMEPAD_BUTTONS

        def init(self):
            return None

        def quit(self):
            return None

        def stop_rumble(self):
            return None

        def get_init(self):
            return True

        def get_instance_id(self):
            return self.instance_id

        def get_numbuttons(self):
            return len(self.buttons)

        def get_button(self, index):
            return self.buttons[index]

        def get_name(self):
            return "Fake Xbox Controller"

    removed_type = 1542
    added_type = 1541
    queued_events = [
        SimpleNamespace(type=removed_type, instance_id=7),
        SimpleNamespace(type=added_type, device_index=0),
    ]
    old_joystick = FakeJoystick(instance_id=7)
    new_joystick = FakeJoystick(instance_id=8)
    joystick_api = SimpleNamespace(get_count=lambda: 1, Joystick=lambda index: new_joystick)

    def get_hotplug_events(event_types):
        del event_types
        events = list(queued_events)
        queued_events.clear()
        return events

    event_api = SimpleNamespace(
        pump=lambda: None,
        get=get_hotplug_events,
    )
    reader = gello.GamepadButtonReader()
    reader._pygame = SimpleNamespace(
        event=event_api,
        joystick=joystick_api,
        JOYDEVICEADDED=added_type,
        JOYDEVICEREMOVED=removed_type,
    )
    reader._joystick = old_joystick
    reader._joystick_instance_id = 7
    reader._connection_generation = 1
    reader._previous_buttons = (False,) * gello.MIN_GAMEPAD_BUTTONS
    monkeypatch.setattr(gello.time, "monotonic", lambda: 10.0)

    assert reader.poll() == []
    assert reader._joystick is new_joystick
    assert reader._joystick_instance_id == 8
    assert reader.get_disconnect_count() == 1
    assert reader.get_connection_generation() == 2


def test_safe_gello_teleop_forwards_rumble_to_function_controller():
    calls = []
    reader = SimpleNamespace(
        rumble=lambda **kwargs: calls.append(kwargs),
    )
    teleop = gello.SafeUr10GelloTeleop(SimpleNamespace(), key_reader=reader)

    teleop.rumble(duration_ms=300, strength=0.7)

    assert calls == [{"duration_ms": 300, "strength": 0.7}]


def test_safe_gello_teleop_forwards_function_controller_connection_state():
    reader = SimpleNamespace(
        is_input_ready=lambda: False,
        get_disconnect_count=lambda: 3,
        get_connection_generation=lambda: 4,
    )
    teleop = gello.SafeUr10GelloTeleop(SimpleNamespace(), key_reader=reader)
    teleop._connected = True

    assert teleop.is_input_ready() is False
    assert teleop.get_disconnect_count() == 3
    assert teleop.get_connection_generation() == 4


def test_limit_joint_command_clips_each_joint_without_mutating_inputs():
    previous = np.zeros(6)
    target = np.array([1.0, -1.0, 0.02, -0.02, 0.0, 0.5])

    command = gello.limit_joint_command(target, previous, max_step_rad=0.01)

    np.testing.assert_allclose(command, [0.01, -0.01, 0.01, -0.01, 0.0, 0.01])
    np.testing.assert_allclose(previous, np.zeros(6))


def test_relative_joint_target_maps_all_six_startup_axes_exactly_to_ur10():
    leader_origin = np.array([0.139, -1.649, -1.422, -2.365, 1.052, 2.736])
    follower_origin = np.array([-1.628, -1.633, -1.571, -1.625, 1.715, -0.007])

    target = gello.relative_joint_target(leader_origin, leader_origin, follower_origin)

    np.testing.assert_allclose(target, follower_origin)


def test_relative_joint_target_preserves_six_axis_gello_motion():
    leader_origin = np.array([0.139, -1.649, -1.422, -2.365, 1.052, 2.736])
    follower_origin = np.array([-1.628, -1.633, -1.571, -1.625, 1.715, -0.007])
    delta = np.array([0.01, -0.02, 0.03, -0.04, 0.05, -0.06])

    target = gello.relative_joint_target(leader_origin + delta, leader_origin, follower_origin)

    np.testing.assert_allclose(target, follower_origin + delta)


def test_teleop_workspace_is_centered_once_on_startup_tcp():
    teleop = gello.SafeUr10GelloTeleop(
        SimpleNamespace(),
        workspace_half_extent_xyz=(0.6, 0.6, 0.3),
    )

    teleop._set_startup_centered_workspace(np.array([-0.165, -0.762, 0.435, 0.0, 0.0, 0.0]))

    np.testing.assert_allclose(teleop.workspace_lower_xyz, [-0.765, -1.362, 0.135])
    np.testing.assert_allclose(teleop.workspace_upper_xyz, [0.435, -0.162, 0.735])
    teleop._check_workspace(np.array([-0.165, -0.762, 0.435, 0.0, 0.0, 0.0]))
    with pytest.raises(RuntimeError, match="TCP workspace"):
        teleop._check_workspace(np.array([0.436, -0.762, 0.435, 0.0, 0.0, 0.0]))


def test_teleop_workspace_extends_only_upper_height():
    teleop = gello.SafeUr10GelloTeleop(
        SimpleNamespace(),
        workspace_half_extent_xyz=(0.6, 0.6, 0.3),
        workspace_upper_extension_xyz=(0.0, 0.0, 0.1),
    )

    teleop._set_startup_centered_workspace(np.array([-0.165, -0.762, 0.435, 0.0, 0.0, 0.0]))

    np.testing.assert_allclose(teleop.workspace_lower_xyz, [-0.765, -1.362, 0.135])
    np.testing.assert_allclose(teleop.workspace_upper_xyz, [0.435, -0.162, 0.835])


def test_teleop_workspace_uses_fixed_absolute_lower_height_only():
    teleop = gello.SafeUr10GelloTeleop(
        SimpleNamespace(),
        workspace_half_extent_xyz=(0.6, 0.6, 0.3),
        workspace_upper_extension_xyz=(0.0, 0.0, 0.1),
        workspace_absolute_lower_z=0.2763979794493602,
    )

    teleop._set_startup_centered_workspace(np.array([-0.165, -0.762, 0.435, 0.0, 0.0, 0.0]))

    np.testing.assert_allclose(teleop.workspace_lower_xyz, [-0.765, -1.362, 0.2763979794493602])
    np.testing.assert_allclose(teleop.workspace_upper_xyz, [0.435, -0.162, 0.835])


def test_runtime_workspace_limit_holds_then_resumes_without_stopping(capsys):
    servo_commands = []
    robot = SimpleNamespace(
        rtde_control=SimpleNamespace(
            servoJ=lambda joints, *_args: servo_commands.append(np.asarray(joints, dtype=float)) or True
        )
    )
    teleop = gello.SafeUr10GelloTeleop(
        robot,
        workspace_lower_xyz=(-1.0, -1.0, -1.0),
        workspace_upper_xyz=(1.0, 1.0, 1.0),
    )
    teleop._check_robot_safety = lambda: None
    teleop._actual_joints = lambda: np.zeros(6)
    teleop._last_command = np.zeros(6)
    teleop._last_action_tcp = np.array([0.9, 0.0, 0.0, 0.0, 0.0, 0.0])
    teleop._forward_kinematics = lambda joints: np.array(
        [1.1 if joints[0] > 0.0 else 0.8, 0.0, 0.0, 0.0, 0.0, 0.0]
    )
    teleop._send_gripper = lambda value: None
    teleop._strict_state_observation = lambda: {"gripper.pos": 1.0}

    outside = SimpleNamespace(joint_target_rad=(2.0, 0.0, 0.0, 0.0, 0.0, 0.0), gripper_open_fraction=1.0)
    held_action, _ = teleop.execute_control_sample(robot, outside)

    np.testing.assert_allclose(servo_commands[-1], np.zeros(6))
    np.testing.assert_allclose(teleop._last_command, np.zeros(6))
    assert held_action["tcp.x"] == pytest.approx(0.9)
    assert teleop._workspace_soft_limited is True

    inside = SimpleNamespace(joint_target_rad=(-0.01, 0.0, 0.0, 0.0, 0.0, 0.0), gripper_open_fraction=1.0)
    resumed_action, _ = teleop.execute_control_sample(robot, inside)

    assert servo_commands[-1][0] == pytest.approx(-teleop.max_command_step_rad)
    assert teleop._last_command[0] == pytest.approx(-teleop.max_command_step_rad)
    assert resumed_action["tcp.x"] == pytest.approx(0.8)
    assert teleop._workspace_soft_limited is False
    output = capsys.readouterr().out
    assert "holding UR10" in output
    assert "following resumed" in output
    assert "GELLO control actual=" not in output


def test_relative_gello_mapping_rebases_after_robot_return_home():
    teleop = gello.SafeUr10GelloTeleop(SimpleNamespace(), joint_mapping_mode="relative_startup_offset")
    first_leader = np.array([0.1, -1.0, -1.2, -1.3, 0.7, 2.8])
    returned_robot = np.array([-1.5, -1.6, -1.5, -1.2, 1.6, 0.0])
    teleop._check_robot_safety = lambda: None
    teleop._actual_joints = lambda: returned_robot.copy()
    teleop._read_gello_leader = lambda reference: (first_leader.copy(), 1.0)
    teleop._actual_gripper_open = lambda: 1.0

    teleop.begin_takeover()

    np.testing.assert_allclose(teleop._leader_origin, first_leader)
    np.testing.assert_allclose(teleop._follower_origin, returned_robot)
    np.testing.assert_allclose(teleop._last_command, returned_robot)


def test_forward_kinematics_uses_active_tcp_offset():
    calls = []

    class FakeControl:
        def getForwardKinematics(self, joints, tcp_offset):  # noqa: N802 - mirrors the UR SDK API.
            calls.append((joints, tcp_offset))
            return [0.5, -0.2, 0.6, -2.1, 2.3, 0.0]

    teleop = gello.SafeUr10GelloTeleop(SimpleNamespace(rtde_control=FakeControl()))
    teleop._tcp_offset = np.array([0.0, 0.0, 0.21, 0.0, 0.0, 0.0])

    pose = teleop._forward_kinematics(np.arange(6, dtype=float))

    np.testing.assert_allclose(pose, [0.5, -0.2, 0.6, -2.1, 2.3, 0.0])
    assert calls == [([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [0.0, 0.0, 0.21, 0.0, 0.0, 0.0])]


def test_forward_kinematics_retries_transient_rtde_failure(monkeypatch):
    calls = 0

    class FakeControl:
        def getForwardKinematics(self, joints, tcp_offset):  # noqa: N802 - mirrors the UR SDK API.
            nonlocal calls
            del joints, tcp_offset
            calls += 1
            if calls == 1:
                raise RuntimeError("getForwardKinematics() function did not succeed!")
            return [0.5, -0.2, 0.6, -2.1, 2.3, 0.0]

    sleeps = []
    monkeypatch.setattr(gello.time, "sleep", sleeps.append)
    teleop = gello.SafeUr10GelloTeleop(SimpleNamespace(rtde_control=FakeControl()))
    teleop._tcp_offset = np.array([0.0, 0.0, 0.21, 0.0, 0.0, 0.0])

    pose = teleop._forward_kinematics(np.zeros(6))

    np.testing.assert_allclose(pose, [0.5, -0.2, 0.6, -2.1, 2.3, 0.0])
    assert calls == 2
    assert sleeps == [gello.FK_RETRY_DELAY_S]


def test_forward_kinematics_stops_after_bounded_retries(monkeypatch):
    class FakeControl:
        def getForwardKinematics(self, joints, tcp_offset):  # noqa: N802 - mirrors the UR SDK API.
            del joints, tcp_offset
            raise RuntimeError("RTDE unavailable")

    monkeypatch.setattr(gello.time, "sleep", lambda duration: None)
    teleop = gello.SafeUr10GelloTeleop(SimpleNamespace(rtde_control=FakeControl()))
    teleop._tcp_offset = np.zeros(6)

    with pytest.raises(RuntimeError, match="failed after 3 attempts"):
        teleop._forward_kinematics(np.zeros(6))


def test_active_gripper_worker_keeps_modbus_io_out_of_control_loop():
    class FakeGripper:
        connected = True

        def get_gripper_width_normalized(self):
            raise AssertionError("control loop must not read Modbus synchronously")

        def set_position(self, position):
            raise AssertionError(f"control loop must not write Modbus synchronously: {position}")

    teleop = gello.SafeUr10GelloTeleop(SimpleNamespace(gripper=FakeGripper()))
    teleop._gripper_thread = object()
    teleop._gripper_actual_open = 0.42

    assert teleop._actual_gripper_open() == 0.42
    teleop._send_gripper(0.73)
    assert teleop._gripper_target_open == 0.73


@pytest.mark.parametrize(
    ("raw_open", "expected_open"),
    [(0.0, 0.0), (0.499, 0.0), (0.5, 1.0), (0.73, 1.0), (1.0, 1.0)],
)
def test_binary_gripper_quantizes_hardware_commands(raw_open, expected_open):
    sent = []
    gripper = SimpleNamespace(connected=True, set_position=sent.append)
    teleop = gello.SafeUr10GelloTeleop(SimpleNamespace(gripper=gripper), binary_gripper=True)

    teleop._send_gripper_sync(raw_open)

    assert sent == [expected_open]


@pytest.mark.parametrize(
    ("raw_open", "signed_override", "expected_hardware", "expected_signed"),
    [
        (0.49, None, 0.0, -1.0),
        (0.5, None, 1.0, 1.0),
        (0.8, -0.01, 0.0, -1.0),
        (0.2, 0.01, 1.0, 1.0),
    ],
)
def test_binary_gripper_quantizes_returned_action(
    raw_open,
    signed_override,
    expected_hardware,
    expected_signed,
):
    sent = []
    robot = SimpleNamespace(rtde_control=SimpleNamespace(servoJ=lambda *args: True))
    teleop = gello.SafeUr10GelloTeleop(robot, binary_gripper=True)
    teleop._check_robot_safety = lambda: None
    teleop._actual_joints = lambda: np.zeros(6)
    teleop._forward_kinematics = lambda joints: np.zeros(6)
    teleop._check_workspace = lambda pose: None
    teleop._send_gripper = sent.append
    teleop._strict_state_observation = lambda: {"gripper.pos": expected_hardware}
    sample = SimpleNamespace(joint_target_rad=(0.0,) * 6, gripper_open_fraction=raw_open)

    action, observation = teleop.execute_control_sample(
        robot,
        sample,
        gripper_signed_command=signed_override,
    )

    assert sent == [expected_hardware]
    assert action["gripper.pos"] == expected_signed
    assert observation["gripper.pos"] == expected_hardware


def test_binary_gripper_quantizes_observation():
    robot = SimpleNamespace(rtde_receive=SimpleNamespace(getActualTCPPose=lambda: np.zeros(6)))
    teleop = gello.SafeUr10GelloTeleop(robot, binary_gripper=True)
    teleop._actual_joints = lambda: np.zeros(6)
    teleop._actual_gripper_open = lambda: 0.51

    observation = teleop._strict_state_observation()

    assert observation["gripper.pos"] == 1.0


def test_active_gello_worker_keeps_serial_io_out_of_control_loop():
    desired = np.array([0.2, -1.0, 1.2, -1.3, 0.7, 0.1])
    raw = np.empty(7)
    raw[:6] = desired / gello.JOINT_SIGNS + gello.JOINT_OFFSETS
    raw[6] = gello.GELLO_GRIPPER_OPEN_RAD
    ticks = tuple(np.rint(raw * 2048.0 / np.pi).astype(int))
    teleop = gello.SafeUr10GelloTeleop(SimpleNamespace())
    teleop._gello_thread = object()
    teleop._gello_ticks = ticks
    teleop._gello_updated_at_s = gello.time.monotonic()

    mapped, gripper_open = teleop._read_gello(desired)

    np.testing.assert_allclose(mapped, desired, atol=0.002)
    assert gripper_open == 1.0


def test_gello_port_waits_for_serial_bytes_and_times_out_on_a_silent_port():
    master, slave = os.openpty()
    port = gello.GelloPortHandler(os.ttyname(slave))
    try:
        assert port.setBaudRate(gello.BAUDRATE)
        port.setPacketTimeoutMillis(30)
        assert port.readPort(4) == b""
        assert port.isPacketTimeout()

        port.setPacketTimeoutMillis(250)
        os.write(master, b"abcd")
        assert port.readPort(4) == b"abcd"
    finally:
        if port.is_open:
            port.closePort()
        os.close(slave)
        os.close(master)


def test_gello_port_rejects_a_readiness_notification_after_the_deadline(monkeypatch):
    port = gello.GelloPortHandler("unused")
    times = iter((1.0, 1.01, 1.07))
    monkeypatch.setattr(gello.time, "monotonic", lambda: next(times))

    def late_readiness(fds, _writes, _errors, timeout):
        assert fds == [17]
        assert timeout == pytest.approx(0.04)
        return fds, [], []

    monkeypatch.setattr(gello.select, "select", late_readiness)
    port.ser = SimpleNamespace(fileno=lambda: 17)
    port.setPacketTimeoutMillis(50)
    assert port.readPort(4) == b""


def test_gello_enables_ftdi_low_latency_and_restores_it_on_close(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gello, "USB_SERIAL_SYSFS", tmp_path)
    device = tmp_path / "ttyUSB0"
    device.mkdir()
    timer = device / "latency_timer"
    timer.write_text("16\n")
    trace = []

    def set_mode(enabled):
        trace.append(enabled)
        timer.write_text("1\n" if enabled else "16\n")

    port = gello.GelloPortHandler("/dev/ttyUSB0")
    port.ser = SimpleNamespace(set_low_latency_mode=set_mode, close=lambda: trace.append("close"))
    port.enable_ftdi_low_latency()
    assert timer.read_text() == "1\n"
    assert "16ms -> 1ms" in capsys.readouterr().out

    port.closePort()
    assert timer.read_text() == "16\n"
    assert trace == [True, False, "close"]


@pytest.mark.parametrize("probe_fails", [False, True])
def test_gello_initializes_motors_before_trying_low_latency(probe_fails, monkeypatch):
    checks = []
    port = Mock()
    port.enable_ftdi_low_latency.side_effect = lambda: checks.append("enable") or True
    port.restore_ftdi_latency.side_effect = lambda: checks.append("restore")
    packet = Mock()
    packet.ping.side_effect = lambda _, motor: (checks.append(motor) or 1200, gello.COMM_SUCCESS, 0)
    packet.read1ByteTxRx.return_value = (0, gello.COMM_SUCCESS, 0)
    monkeypatch.setattr(gello, "GelloPortHandler", lambda _: port)
    monkeypatch.setattr(gello, "PacketHandler", lambda _: packet)
    monkeypatch.setattr(gello, "GroupSyncRead", lambda *_: Mock())
    driver = gello.SafeUr10GelloTeleop(SimpleNamespace())

    def read():
        checks.append("read")
        if probe_fails and "restore" not in checks:
            raise RuntimeError("no status packet")

    monkeypatch.setattr(driver, "_read_gello_ticks_sync", read)
    driver._connect_dynamixel()
    expected_probe = ["read", "restore", "read"] if probe_fails else ["read"] * 3
    assert checks == [*gello.ALL_DYNAMIXEL_IDS, "enable", *expected_probe]


def test_stale_gello_sample_holds_last_command_and_recovers():
    hold_joints = np.array([0.1, -1.2, -1.4, -1.0, 1.5, -0.1])
    fresh_joints = hold_joints + 0.02
    raw = np.empty(7)
    raw[:6] = fresh_joints / gello.JOINT_SIGNS + gello.JOINT_OFFSETS
    raw[6] = gello.GELLO_GRIPPER_OPEN_RAD

    teleop = gello.SafeUr10GelloTeleop(SimpleNamespace())
    teleop._connected = True
    teleop._gello_thread = object()
    teleop._gello_ticks = tuple(np.rint(raw * 2048.0 / np.pi).astype(int))
    teleop._gello_updated_at_s = gello.time.monotonic() - gello.GELLO_STALE_AFTER_S - 0.01
    teleop._last_command = hold_joints.copy()
    teleop._last_gripper_open = 0.35

    assert teleop.is_input_ready() is False
    mapped, gripper_open = teleop._read_gello(fresh_joints)
    np.testing.assert_allclose(mapped, hold_joints)
    assert gripper_open == 0.35

    teleop._gello_updated_at_s = gello.time.monotonic()
    assert teleop.is_input_ready() is True
    mapped, gripper_open = teleop._read_gello(fresh_joints)
    np.testing.assert_allclose(mapped, fresh_joints, atol=0.002)
    assert gripper_open == 1.0


def test_gello_sample_hard_timeout_remains_fatal():
    teleop = gello.SafeUr10GelloTeleop(SimpleNamespace())
    teleop._connected = True
    teleop._gello_thread = object()
    teleop._gello_ticks = tuple(range(7))
    teleop._gello_updated_at_s = gello.time.monotonic() - gello.GELLO_HARD_TIMEOUT_S - 0.01

    with pytest.raises(RuntimeError, match="GELLO background sample timed out"):
        teleop._read_gello(np.zeros(6))


def test_gello_worker_recovers_from_single_corrupt_packet(capsys):
    teleop = gello.SafeUr10GelloTeleop(SimpleNamespace())
    expected_ticks = tuple(range(7))
    teleop._gello_ticks = expected_ticks
    teleop._gello_updated_at_s = gello.time.monotonic()
    calls = 0

    def flaky_read():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("COMM_RX_CORRUPT")
        teleop._gello_stop_event.set()
        return expected_ticks

    teleop._read_gello_ticks_sync = flaky_read
    teleop._gello_stop_event.clear()

    teleop._gello_worker_loop()

    assert calls == 2
    assert teleop._gello_ticks == expected_ticks
    assert teleop._gello_error is None
    log = capsys.readouterr().out
    assert "COMM_RX_CORRUPT" in log
    assert "last_valid_ticks_by_id_1_to_7=(0, 1, 2, 3, 4, 5, 6)" in log
    assert "GELLO read recovered" in log
    assert "valid_sample_gap_ms=" in log


def test_gello_worker_logs_long_gap_even_when_sdk_read_succeeds(monkeypatch, capsys):
    teleop = gello.SafeUr10GelloTeleop(SimpleNamespace())
    teleop._gello_updated_at_s = 10.0
    clock = iter((10.160, 10.165, 10.165))
    monkeypatch.setattr(gello.time, "monotonic", lambda: next(clock))

    def read():
        teleop._gello_stop_event.set()
        return tuple(range(7))

    teleop._read_gello_ticks_sync = read
    teleop._gello_worker_loop()
    assert teleop._gello_updated_at_s == 10.165
    log = capsys.readouterr().out
    assert "slow sample without SDK read error" in log
    assert "read_ms=5.0" in log
    assert "valid_sample_gap_ms=165.0" in log


def test_map_gello_ticks_recovers_calibrated_joint_pose_and_open_gripper():
    desired = np.array([0.2, -1.0, 1.2, -1.3, 0.7, 0.1])
    raw = np.empty(7)
    raw[:6] = desired / gello.JOINT_SIGNS + gello.JOINT_OFFSETS
    raw[6] = gello.GELLO_GRIPPER_OPEN_RAD
    ticks = np.rint(raw * 2048.0 / np.pi).astype(int)

    mapped, gripper_open = gello.map_gello_ticks(ticks, desired)

    np.testing.assert_allclose(mapped, desired, atol=0.002)
    assert gripper_open == 1.0
