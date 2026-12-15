"""Safe GELLO input and terminal controls for UR10 data collection.

This module intentionally owns no dataset logic.  It validates the passive
GELLO, executes rate-limited joint targets with ``servoJ``, and returns the
absolute TCP target needed by the existing UR10 LeRobot recorders.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass
import fcntl
import math
import os
from pathlib import Path
from queue import Empty
from queue import SimpleQueue
import select
import sys
import termios
import threading
import time
import tty
from typing import Any

from dynamixel_sdk import COMM_SUCCESS
from dynamixel_sdk import GroupSyncRead
from dynamixel_sdk import PacketHandler
from dynamixel_sdk import PortHandler
import numpy as np

ROBOT_MODE_RUNNING = 7
SAFETY_MODE_NORMAL = 1
GELLO_PORT = "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTBA07I7-if00-port0"
USB_SERIAL_SYSFS = Path("/sys/bus/usb-serial/devices")
BAUDRATE = 57600
JOINT_IDS = (1, 2, 3, 4, 5, 6)
GRIPPER_ID = 7
ALL_DYNAMIXEL_IDS = (*JOINT_IDS, GRIPPER_ID)
JOINT_OFFSETS = np.array([0.034328, 6.28319, 0.0, 7.85398, 6.28319, -1.640534])
JOINT_SIGNS = np.array([1.0, 1.0, -1.0, 1.0, 1.0, 1.0])
GELLO_GRIPPER_OPEN_RAD = math.radians(203.61836)
GELLO_GRIPPER_CLOSED_RAD = math.radians(161.81836)
GELLO_READ_HZ = 25.0
GELLO_STALE_AFTER_S = 0.15
GELLO_HARD_TIMEOUT_S = 2.0
FK_MAX_ATTEMPTS = 3
FK_RETRY_DELAY_S = 0.01

ADDR_TORQUE_ENABLE = 64
ADDR_HARDWARE_ERROR = 70
ADDR_PRESENT_POSITION = 132
LEN_PRESENT_POSITION = 4
LEGACY_TELEOP_PID = Path("/tmp/ur10_gello_safe_teleop.pid")
# Versioned after the original lock was deployed with owner-only write access.
# All users running this shared robot stack must coordinate through one lock.
COLLECTOR_LOCK_PATH = Path("/tmp/ur10_gello_collection_v2.lock")
TCP_KEYS = ("tcp.x", "tcp.y", "tcp.z", "tcp.rx", "tcp.ry", "tcp.rz")
GAMEPAD_BUTTON_TO_KEY = {
    1: "s",  # B: start
    2: "d",  # X: discard
    3: "e",  # Y: end/save
    5: "i",  # RB: DAgger takeover
    6: "q",  # Back: quit
    8: "h",  # Home: return to initial pose
}
MIN_GAMEPAD_BUTTONS = max(GAMEPAD_BUTTON_TO_KEY) + 1
GAMEPAD_RECONNECT_INTERVAL_S = 0.5
KEYPAD_RECONNECT_INTERVAL_S = 0.5
KEYPAD_KEY_TO_FUNCTION = {
    "KEY_S": "s",
    "KEY_E": "e",
    "KEY_D": "d",
    "KEY_H": "h",
    "KEY_Q": "q",
    "KEY_I": "i",
}


def wrap_to_pi(values: np.ndarray) -> np.ndarray:
    return (values + math.pi) % (2.0 * math.pi) - math.pi


def map_gello_ticks(ticks: Iterable[int], reference: np.ndarray) -> tuple[np.ndarray, float]:
    """Map raw extended-position ticks to UR joints and hardware gripper width."""
    raw = np.asarray(tuple(ticks), dtype=np.float64) * math.pi / 2048.0
    if raw.shape != (7,):
        raise ValueError(f"expected 7 GELLO positions, got shape {raw.shape}")
    reference = np.asarray(reference, dtype=np.float64)
    if reference.shape != (6,) or not np.all(np.isfinite(reference)):
        raise ValueError(f"invalid UR joint reference: {reference!r}")

    mapped = (raw[:6] - JOINT_OFFSETS) * JOINT_SIGNS
    joints = reference + wrap_to_pi(mapped - reference)
    gripper_angle = GELLO_GRIPPER_OPEN_RAD + float(wrap_to_pi(np.array([raw[6] - GELLO_GRIPPER_OPEN_RAD]))[0])
    closed_fraction = float(
        np.clip(
            (gripper_angle - GELLO_GRIPPER_OPEN_RAD) / (GELLO_GRIPPER_CLOSED_RAD - GELLO_GRIPPER_OPEN_RAD),
            0.0,
            1.0,
        )
    )
    return joints, 1.0 - closed_fraction


def limit_joint_command(
    target: np.ndarray,
    previous: np.ndarray,
    *,
    max_step_rad: float,
) -> np.ndarray:
    target = np.asarray(target, dtype=np.float64)
    previous = np.asarray(previous, dtype=np.float64)
    if target.shape != (6,) or previous.shape != (6,):
        raise ValueError("joint targets must have shape (6,)")
    if not np.all(np.isfinite(target)) or not np.all(np.isfinite(previous)):
        raise ValueError("joint targets must be finite")
    if not math.isfinite(max_step_rad) or max_step_rad <= 0.0:
        raise ValueError("max_step_rad must be positive and finite")
    return previous + np.clip(target - previous, -max_step_rad, max_step_rad)


def relative_joint_target(
    leader: np.ndarray,
    leader_origin: np.ndarray,
    follower_origin: np.ndarray,
) -> np.ndarray:
    """Map GELLO motion relative to its startup pose onto the UR10 startup pose."""
    leader = np.asarray(leader, dtype=np.float64)
    leader_origin = np.asarray(leader_origin, dtype=np.float64)
    follower_origin = np.asarray(follower_origin, dtype=np.float64)
    if leader.shape != (6,) or leader_origin.shape != (6,) or follower_origin.shape != (6,):
        raise ValueError("relative joint mapping inputs must have shape (6,)")
    if not all(np.all(np.isfinite(values)) for values in (leader, leader_origin, follower_origin)):
        raise ValueError("relative joint mapping inputs must be finite")
    return follower_origin + (leader - leader_origin)


def controls_for_keys(keys: Iterable[str]) -> tuple[dict[str, bool], bool, bool]:
    """Return recorder events, one-shot takeover, and quit from terminal keys."""
    keys = {key.lower() for key in keys}
    events = {
        "start_episode": "s" in keys,
        "end_episode": "e" in keys,
        "discard_episode": "d" in keys,
        "reset_to_initial": "h" in keys,
    }
    return events, "i" in keys, "q" in keys


def keys_for_gamepad_buttons(current: Iterable[bool], previous: Iterable[bool]) -> list[str]:
    """Map Xbox-style button rising edges to the recorder's symbolic keys."""
    current = tuple(bool(value) for value in current)
    previous = tuple(bool(value) for value in previous)
    if len(current) < MIN_GAMEPAD_BUTTONS:
        raise ValueError(f"gamepad needs at least {MIN_GAMEPAD_BUTTONS} buttons, got {len(current)}")
    return [
        key
        for button, key in GAMEPAD_BUTTON_TO_KEY.items()
        if current[button] and (button >= len(previous) or not previous[button])
    ]


class TerminalKeyReader:
    """Non-blocking single-key input that works in an interactive SSH TTY."""

    description = "keyboard s=start e=end/save d=discard h=return-home q=quit i=delete-latest(collection)/takeover(DAgger)"

    def __init__(self, key_source: Callable[[], Iterable[str]] | None = None):
        self._key_source = key_source
        self._fd: int | None = None
        self._saved_attributes: list[Any] | None = None

    def connect(self) -> None:
        if self._key_source is not None:
            return
        if not sys.stdin.isatty():
            raise RuntimeError(
                "keyboard controls require an interactive SSH terminal; "
                "do not launch a collection session with setsid or redirected stdin"
            )
        self._fd = sys.stdin.fileno()
        self._saved_attributes = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)

    def poll(self) -> list[str]:
        if self._key_source is not None:
            return [str(key) for key in self._key_source()]
        if self._fd is None:
            raise RuntimeError("terminal key reader is not connected")
        keys: list[str] = []
        while select.select([self._fd], [], [], 0.0)[0]:
            data = os.read(self._fd, 1)
            if not data:
                break
            keys.append(data.decode("utf-8", errors="ignore"))
        return keys

    def disconnect(self) -> None:
        if self._fd is not None and self._saved_attributes is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved_attributes)
        self._fd = None
        self._saved_attributes = None


class GamepadButtonReader:
    """Read Xbox-style function buttons without using the gamepad axes."""

    description = "gamepad B=start Y=end/save X=discard Home=return-home Back=quit RB=DAgger-takeover"

    def __init__(self, joystick_index: int = 0):
        self.joystick_index = int(joystick_index)
        self._pygame: Any | None = None
        self._joystick: Any | None = None
        self._joystick_instance_id: int | None = None
        self._previous_buttons: tuple[bool, ...] = ()
        self._rumble_requests: SimpleQueue[tuple[int, float]] = SimpleQueue()
        self._disconnect_count = 0
        self._connection_generation = 0
        self._next_reconnect_at_s = 0.0

    def connect(self) -> None:
        try:
            import pygame
        except (ImportError, OSError) as exc:
            raise RuntimeError("gamepad controls require a working pygame installation") from exc
        pygame.init()
        pygame.joystick.init()
        self._pygame = pygame
        try:
            joystick = self._open_joystick()
        except BaseException:
            pygame.joystick.quit()
            pygame.quit()
            self._pygame = None
            raise
        self._joystick = joystick
        self._joystick_instance_id = self._get_instance_id(joystick)
        self._rumble_requests = SimpleQueue()
        self._disconnect_count = 0
        self._connection_generation = 1
        self._next_reconnect_at_s = 0.0
        pygame.event.pump()
        self._set_button_baseline()
        print(
            f"gamepad function controls ready index={self.joystick_index} "
            f"name={joystick.get_name()!r} buttons={joystick.get_numbuttons()}",
            flush=True,
        )

    def poll(self) -> list[str]:
        if self._pygame is None:
            raise RuntimeError("gamepad button reader is not connected")
        try:
            self._pygame.event.pump()
        except Exception:
            self._mark_joystick_disconnected()
            return []
        self._process_hotplug_events()
        if self._joystick is None or not self._joystick_is_attached():
            self._mark_joystick_disconnected()
            self._try_reconnect()
            return []
        self._drain_rumble_requests()
        try:
            current = tuple(bool(self._joystick.get_button(i)) for i in range(self._joystick.get_numbuttons()))
        except Exception:
            self._mark_joystick_disconnected()
            return []
        keys = keys_for_gamepad_buttons(current, self._previous_buttons)
        self._previous_buttons = current
        return keys

    def is_input_ready(self) -> bool:
        return self._pygame is not None and self._joystick is not None and self._joystick_is_attached()

    def get_disconnect_count(self) -> int:
        return self._disconnect_count

    def get_connection_generation(self) -> int:
        return self._connection_generation

    def rumble(self, duration_ms: int = 200, strength: float = 0.6) -> None:
        if self._pygame is None or self._joystick is None:
            return
        duration_ms = max(int(duration_ms), 0)
        strength = float(np.clip(strength, 0.0, 1.0))
        self._rumble_requests.put((duration_ms, strength))

    def _drain_rumble_requests(self) -> None:
        if self._joystick is None:
            return
        while True:
            try:
                duration_ms, strength = self._rumble_requests.get_nowait()
            except Empty:
                return
            with suppress(Exception):
                self._joystick.rumble(strength, strength, duration_ms)

    def _open_joystick(self) -> Any:
        if self._pygame is None:
            raise RuntimeError("pygame is not initialized")
        count = int(self._pygame.joystick.get_count())
        if not 0 <= self.joystick_index < count:
            raise RuntimeError(
                f"requested gamepad index {self.joystick_index}, but pygame detected {count} controller(s)"
            )
        joystick = self._pygame.joystick.Joystick(self.joystick_index)
        joystick.init()
        button_count = int(joystick.get_numbuttons())
        if button_count < MIN_GAMEPAD_BUTTONS:
            joystick.quit()
            raise RuntimeError(
                f"Xbox-style function controls need at least {MIN_GAMEPAD_BUTTONS} buttons; detected {button_count}"
            )
        return joystick

    def _joystick_is_attached(self) -> bool:
        if self._joystick is None:
            return False
        try:
            if not bool(self._joystick.get_init()):
                return False
            get_attached = getattr(self._joystick, "get_attached", None)
            return True if not callable(get_attached) else bool(get_attached())
        except Exception:
            return False

    @staticmethod
    def _get_instance_id(joystick: Any) -> int | None:
        get_instance_id = getattr(joystick, "get_instance_id", None)
        if not callable(get_instance_id):
            return None
        try:
            return int(get_instance_id())
        except Exception:
            return None

    def _process_hotplug_events(self) -> None:
        if self._pygame is None:
            return
        event_get = getattr(self._pygame.event, "get", None)
        added_type = getattr(self._pygame, "JOYDEVICEADDED", None)
        removed_type = getattr(self._pygame, "JOYDEVICEREMOVED", None)
        event_types = [event_type for event_type in (added_type, removed_type) if event_type is not None]
        if not callable(event_get) or not event_types:
            return
        try:
            events = event_get(event_types)
        except Exception:
            return
        for event in events:
            if event.type == removed_type and self._joystick is not None:
                removed_instance_id = getattr(event, "instance_id", None)
                if self._joystick_instance_id is None or removed_instance_id == self._joystick_instance_id:
                    self._mark_joystick_disconnected()
            elif event.type == added_type and self._joystick is None:
                self._next_reconnect_at_s = 0.0

    def _set_button_baseline(self) -> None:
        if self._joystick is None:
            self._previous_buttons = ()
            return
        self._previous_buttons = tuple(
            bool(self._joystick.get_button(i)) for i in range(self._joystick.get_numbuttons())
        )

    def _mark_joystick_disconnected(self) -> None:
        if self._joystick is None:
            return
        with suppress(Exception):
            self._joystick.stop_rumble()
        with suppress(Exception):
            self._joystick.quit()
        self._joystick = None
        self._joystick_instance_id = None
        self._previous_buttons = ()
        self._rumble_requests = SimpleQueue()
        self._disconnect_count += 1
        self._next_reconnect_at_s = 0.0
        print("gamepad disconnected; waiting for reconnection", flush=True)

    def _try_reconnect(self) -> None:
        now = time.monotonic()
        if now < self._next_reconnect_at_s:
            return
        self._next_reconnect_at_s = now + GAMEPAD_RECONNECT_INTERVAL_S
        try:
            joystick = self._open_joystick()
        except Exception:
            return
        self._joystick = joystick
        self._joystick_instance_id = self._get_instance_id(joystick)
        try:
            self._set_button_baseline()
        except Exception:
            self._mark_joystick_disconnected()
            return
        self._connection_generation += 1
        print(
            f"gamepad reconnected index={self.joystick_index} "
            f"name={joystick.get_name()!r} buttons={joystick.get_numbuttons()}",
            flush=True,
        )

    def disconnect(self) -> None:
        if self._joystick is not None:
            with suppress(Exception):
                self._joystick.stop_rumble()
            with suppress(Exception):
                self._joystick.quit()
        if self._pygame is not None:
            with suppress(Exception):
                self._pygame.joystick.quit()
            with suppress(Exception):
                self._pygame.quit()
        self._pygame = None
        self._joystick = None
        self._joystick_instance_id = None
        self._previous_buttons = ()
        self._rumble_requests = SimpleQueue()
        self._disconnect_count = 0
        self._connection_generation = 0
        self._next_reconnect_at_s = 0.0


class EvdevKeypadReader:
    """Read a programmable USB keypad directly from Linux ``/dev/input``."""

    description = "USB keypad s=start e=end/save d=discard h=return-home q=quit i=delete-latest(collection)/takeover(DAgger)"

    def __init__(self, device_path: str | None = None, *, log_keypresses: bool = True):
        self.device_path = None if device_path is None else str(device_path)
        self.log_keypresses = log_keypresses
        self._evdev: Any | None = None
        self._device: Any | None = None
        self._pressed: set[int] = set()
        self._disconnect_count = 0
        self._connection_generation = 0
        self._next_reconnect_at_s = 0.0

    def connect(self) -> None:
        try:
            import evdev
        except ImportError as exc:
            raise RuntimeError("keypad controls require the evdev package") from exc
        self._evdev = evdev
        self._open_device()
        self._connection_generation = 1
        self._disconnect_count = 0
        print(
            f"USB keypad ready path={self._device.path!r} name={self._device.name!r}; mapping={KEYPAD_KEY_TO_FUNCTION}",
            flush=True,
        )

    def _open_device(self) -> None:
        if self._evdev is None:
            raise RuntimeError("evdev is not initialized")
        path = self.device_path or self._find_device_path()
        try:
            device = self._evdev.InputDevice(path)
            self._set_nonblocking(device)
        except (AttributeError, OSError, PermissionError) as exc:
            raise RuntimeError(
                f"cannot open keypad input device {path!r}; check --keypad-device "
                "and read permission for /dev/input/event*"
            ) from exc
        self._device = device
        self._pressed.clear()
        self._next_reconnect_at_s = 0.0

    @staticmethod
    def _set_nonblocking(device: Any) -> None:
        setter = getattr(device, "set_nonblocking", None)
        if callable(setter):
            setter(True)  # noqa: FBT003 - python-evdev requires a positional boolean.
            return
        flags = fcntl.fcntl(device.fd, fcntl.F_GETFL)
        fcntl.fcntl(device.fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)

    def _find_device_path(self) -> str:
        if self._evdev is None:
            raise RuntimeError("evdev is not initialized")
        ecodes = self._evdev.ecodes
        required = {getattr(ecodes, f"KEY_{key.upper()}") for key in "sedhqi"}
        candidates: list[tuple[int, str]] = []
        for path in self._evdev.list_devices():
            try:
                device = self._evdev.InputDevice(path)
                keys = set(device.capabilities().get(ecodes.EV_KEY, ()))
                name = str(device.name).lower()
                device.close()
            except OSError:
                continue
            if required.issubset(keys):
                score = 2 if any(token in name for token in ("keypad", "macro", "programmable")) else 0
                score += 1 if "keyboard" in name else 0
                candidates.append((score, path))
        if not candidates:
            raise RuntimeError(
                "no USB keypad found; configure buttons as s/e/d/h/q/i and pass --keypad-device /dev/input/eventX"
            )
        candidates.sort(reverse=True)
        best_score = candidates[0][0]
        best_paths = [path for score, path in candidates if score == best_score]
        if len(best_paths) != 1:
            raise RuntimeError(
                "multiple keyboard devices match keypad controls; pass --keypad-device explicitly: "
                + ", ".join(sorted(best_paths))
            )
        return best_paths[0]

    def _mark_disconnected(self) -> None:
        if self._device is not None:
            with suppress(Exception):
                self._device.close()
        self._device = None
        self._pressed.clear()
        self._disconnect_count += 1
        self._next_reconnect_at_s = 0.0
        print("USB keypad disconnected; waiting for reconnection", flush=True)

    def _try_reconnect(self) -> None:
        if self._evdev is None:
            return
        now = time.monotonic()
        if now < self._next_reconnect_at_s:
            return
        self._next_reconnect_at_s = now + KEYPAD_RECONNECT_INTERVAL_S
        try:
            self._open_device()
        except (RuntimeError, OSError):
            return
        self._connection_generation += 1
        print(f"USB keypad reconnected path={self._device.path!r}", flush=True)

    def poll(self) -> list[str]:
        if self._evdev is None:
            raise RuntimeError("keypad is not connected")
        if self._device is None:
            self._try_reconnect()
            return []
        keys: list[str] = []
        try:
            events = self._device.read()
            for event in events:
                if event.type != self._evdev.ecodes.EV_KEY:
                    continue
                key_name = self._evdev.ecodes.KEY.get(event.code, "")
                # 1=down, 0=up, 2=autorepeat. Only emit a rising edge.
                if event.value == 1:
                    if event.code not in self._pressed:
                        self._pressed.add(event.code)
                        function_key = KEYPAD_KEY_TO_FUNCTION.get(key_name)
                        if self.log_keypresses:
                            print(
                                f"USB keypad pressed raw={key_name!r} mapped={function_key!r}",
                                flush=True,
                            )
                        if function_key is not None:
                            keys.append(function_key)
                elif event.value == 0:
                    self._pressed.discard(event.code)
        except BlockingIOError:
            pass
        except OSError:
            self._mark_disconnected()
        return keys

    def is_input_ready(self) -> bool:
        return self._device is not None

    def get_disconnect_count(self) -> int:
        return self._disconnect_count

    def get_connection_generation(self) -> int:
        return self._connection_generation

    def rumble(self, duration_ms: int = 200, strength: float = 0.6) -> None:
        del duration_ms, strength

    def disconnect(self) -> None:
        if self._device is not None:
            with suppress(Exception):
                self._device.close()
        self._evdev = None
        self._device = None
        self._pressed.clear()
        self._disconnect_count = 0
        self._connection_generation = 0


def make_control_reader(
    mode: str, device_path: str | None = None
) -> TerminalKeyReader | GamepadButtonReader | EvdevKeypadReader:
    if mode == "keyboard":
        return TerminalKeyReader()
    if mode == "gamepad":
        return GamepadButtonReader()
    if mode == "keypad":
        return EvdevKeypadReader(device_path=device_path)
    raise ValueError(f"unsupported function control mode: {mode!r}")


@dataclass(frozen=True)
class GelloControlSample:
    events: dict[Any, bool]
    action: dict[str, float]
    joint_target_rad: tuple[float, ...]
    gripper_open_fraction: float
    rb_pressed: bool
    rb_rising: bool
    rb_falling: bool
    a_pressed: bool
    a_rising: bool
    a_falling: bool
    connection_generation: int
    expert_neutral: bool
    expert_intent: bool
    quit_requested: bool

    @property
    def takeover_pressed(self) -> bool:
        return self.rb_pressed

    @property
    def takeover_rising(self) -> bool:
        return self.rb_rising


class StaleGelloSampleError(RuntimeError):
    """Raised when a fresh GELLO sample is required for calibration."""


class GelloPortHandler(PortHandler):
    """Wait for serial input without busy-polling the SDK's nonblocking port."""

    def __init__(self, port_name):
        super().__init__(port_name)
        self._restore_ftdi_latency = False

    def enable_ftdi_low_latency(self) -> bool:
        device = Path(self.port_name).resolve().name
        timer = USB_SERIAL_SYSFS / device / "latency_timer"
        try:
            original_ms = timer.read_text().strip()
        except OSError:
            return False
        if original_ms == "1":
            print(f"GELLO FTDI latency timer: {device} 1ms", flush=True)
            return False

        try:
            self.ser.set_low_latency_mode(True)
        except (AttributeError, NotImplementedError, OSError, ValueError) as exc:
            print(f"GELLO could not enable FTDI low latency on {device}: {exc}", flush=True)
            return False
        self._restore_ftdi_latency = True
        try:
            current_ms = timer.read_text().strip()
        except OSError as exc:
            print(f"GELLO could not read FTDI latency timer on {device}: {exc}", flush=True)
        else:
            print(f"GELLO FTDI latency timer: {device} {original_ms}ms -> {current_ms}ms", flush=True)
        return True

    def restore_ftdi_latency(self) -> None:
        if self._restore_ftdi_latency:
            self.ser.set_low_latency_mode(False)
            self._restore_ftdi_latency = False

    def closePort(self):  # noqa: N802 - Dynamixel SDK port interface
        try:
            self.restore_ftdi_latency()
        except (OSError, ValueError) as exc:
            print(f"GELLO could not restore the FTDI latency setting: {exc}", flush=True)
        finally:
            super().closePort()

    def getCurrentTime(self):  # noqa: N802 - Dynamixel SDK port interface
        return time.monotonic() * 1000.0

    def readPort(self, length):  # noqa: N802 - Dynamixel SDK port interface
        if length <= 0:
            return b""
        remaining_ms = self.packet_timeout - self.getTimeSinceStart()
        if remaining_ms <= 0:
            return b""
        readable, _, _ = select.select([self.ser.fileno()], [], [], remaining_ms / 1000.0)
        # A delayed wakeup can occur after bytes have queued in the driver.
        # Leave them for the SDK to discard before starting its next request.
        if not readable or self.getTimeSinceStart() >= self.packet_timeout:
            return b""
        return super().readPort(length)


class SafeUr10GelloTeleop:
    """Passive GELLO reader plus fail-closed UR10 command executor."""

    def __init__(
        self,
        robot: Any,
        *,
        control_hz: float = 60.0,
        port: str = GELLO_PORT,
        baudrate: int = BAUDRATE,
        ramp_seconds: float = 4.0,
        max_initial_delta_rad: float = 0.50,
        max_leader_error_rad: float = 1.20,
        max_tracking_error_rad: float = 0.25,
        max_command_speed_rad_s: float = 0.40,
        match_tolerance_rad: float = 0.05,
        workspace_lower_xyz: tuple[float, float, float] | None = None,
        workspace_upper_xyz: tuple[float, float, float] | None = None,
        workspace_half_extent_xyz: tuple[float, float, float] | None = None,
        workspace_upper_extension_xyz: tuple[float, float, float] | None = None,
        workspace_absolute_lower_z: float | None = None,
        key_reader: TerminalKeyReader | GamepadButtonReader | None = None,
        quit_raises: bool = False,
        binary_gripper: bool = False,
        joint_mapping_mode: str = "absolute_calibrated",
    ):
        if control_hz <= 0.0 or not math.isfinite(control_hz):
            raise ValueError("control_hz must be positive and finite")
        self.robot = robot
        self.control_hz = float(control_hz)
        self.port_name = str(port)
        self.baudrate = int(baudrate)
        self.ramp_seconds = float(ramp_seconds)
        self.max_initial_delta_rad = float(max_initial_delta_rad)
        self.max_leader_error_rad = float(max_leader_error_rad)
        self.max_tracking_error_rad = float(max_tracking_error_rad)
        self.max_command_step_rad = float(max_command_speed_rad_s) / self.control_hz
        self.match_tolerance_rad = float(match_tolerance_rad)
        self.workspace_lower_xyz = None if workspace_lower_xyz is None else np.asarray(workspace_lower_xyz)
        self.workspace_upper_xyz = None if workspace_upper_xyz is None else np.asarray(workspace_upper_xyz)
        if (self.workspace_lower_xyz is None) != (self.workspace_upper_xyz is None):
            raise ValueError("both workspace bounds must be supplied together")
        self.workspace_half_extent_xyz = (
            None if workspace_half_extent_xyz is None else np.asarray(workspace_half_extent_xyz, dtype=np.float64)
        )
        self.workspace_upper_extension_xyz = (
            np.zeros(3, dtype=np.float64)
            if workspace_upper_extension_xyz is None
            else np.asarray(workspace_upper_extension_xyz, dtype=np.float64)
        )
        if (
            self.workspace_upper_extension_xyz.shape != (3,)
            or not np.all(np.isfinite(self.workspace_upper_extension_xyz))
            or np.any(self.workspace_upper_extension_xyz < 0.0)
        ):
            raise ValueError("workspace upper extension must contain three non-negative finite values")
        if self.workspace_half_extent_xyz is None and np.any(self.workspace_upper_extension_xyz > 0.0):
            raise ValueError("workspace upper extension requires startup-centered workspace half extents")
        self.workspace_absolute_lower_z = (
            None if workspace_absolute_lower_z is None else float(workspace_absolute_lower_z)
        )
        if self.workspace_absolute_lower_z is not None:
            if not math.isfinite(self.workspace_absolute_lower_z):
                raise ValueError("workspace absolute lower Z must be finite")
            if self.workspace_half_extent_xyz is None:
                raise ValueError("workspace absolute lower Z requires startup-centered workspace half extents")
        if self.workspace_half_extent_xyz is not None:
            if self.workspace_lower_xyz is not None:
                raise ValueError("fixed and startup-centered workspace bounds are mutually exclusive")
            if (
                self.workspace_half_extent_xyz.shape != (3,)
                or not np.all(np.isfinite(self.workspace_half_extent_xyz))
                or np.any(self.workspace_half_extent_xyz <= 0.0)
            ):
                raise ValueError("workspace half extents must contain three positive finite values")
        self.key_reader = key_reader or TerminalKeyReader()
        self.quit_raises = bool(quit_raises)
        self.binary_gripper = bool(binary_gripper)
        if joint_mapping_mode not in {"absolute_calibrated", "relative_startup_offset"}:
            raise ValueError(f"unsupported joint_mapping_mode: {joint_mapping_mode!r}")
        self.joint_mapping_mode = joint_mapping_mode

        self._port: PortHandler | None = None
        self._packet: PacketHandler | None = None
        self._sync_read: GroupSyncRead | None = None
        self._connected = False
        self._last_command = np.zeros(6, dtype=np.float64)
        self._last_gripper_open = 1.0
        self._last_gripper_send_s = 0.0
        self._last_action_tcp = np.zeros(6, dtype=np.float64)
        self._workspace_soft_limited = False
        self._previous_a_pressed = False
        self._last_sample: GelloControlSample | None = None
        self._lock_stream: Any | None = None
        self._tcp_offset: np.ndarray | None = None
        self._gripper_lock = threading.Lock()
        self._gripper_stop_event = threading.Event()
        self._gripper_thread: threading.Thread | None = None
        self._gripper_target_open = 1.0
        self._gripper_actual_open = 1.0
        self._gripper_error: BaseException | None = None
        self._gello_lock = threading.Lock()
        self._gello_stop_event = threading.Event()
        self._gello_thread: threading.Thread | None = None
        self._gello_ticks: tuple[int, ...] | None = None
        self._gello_updated_at_s = 0.0
        self._gello_error: BaseException | None = None
        self._leader_origin: np.ndarray | None = None
        self._leader_reference: np.ndarray | None = None
        self._follower_origin: np.ndarray | None = None

    def connect(self) -> None:
        if self._connected:
            raise RuntimeError("GELLO input is already connected")
        self._acquire_control_lock()
        try:
            self.key_reader.connect()
            self._connect_dynamixel()
            self._check_robot_safety()
            self._tcp_offset = self._read_tcp_offset()
            actual = self._actual_joints()
            if self.workspace_half_extent_xyz is not None:
                self._set_startup_centered_workspace(self._forward_kinematics(actual))
            leader, gripper_open = self._read_gello_leader(actual)
            if self.joint_mapping_mode == "relative_startup_offset":
                self._set_relative_origins(leader, actual)
                target = actual.copy()
                print(f"GELLO startup_offset_rad={(actual - leader).tolist()}", flush=True)
            else:
                target = leader
            initial_delta = target - actual
            max_delta = float(np.max(np.abs(initial_delta)))
            print(f"UR10 joints={actual.tolist()}", flush=True)
            print(f"GELLO leader_joints={leader.tolist()}", flush=True)
            print(f"GELLO mapped_joints={target.tolist()}", flush=True)
            print(f"max_initial_delta_rad={max_delta:.6f}", flush=True)
            if max_delta > self.max_initial_delta_rad:
                raise RuntimeError(f"initial delta {max_delta:.3f} exceeds {self.max_initial_delta_rad:.3f} rad")
            self._last_command = actual.copy()
            gripper_open = self._normalize_gripper_open(gripper_open)
            self._last_gripper_open = self._normalize_gripper_open(self._actual_gripper_open())
            self._check_workspace(self._forward_kinematics(target))
            self._run_initial_ramp(target, gripper_open)
            self._last_action_tcp = self._forward_kinematics(self._last_command)
            self._read_gello(self._last_command)
            self._connected = True
            self._start_gello_worker()
            self._start_gripper_worker(gripper_open)
            print("initial ramp complete; GELLO collection input active", flush=True)
            print(f"function controls: {self.key_reader.description}", flush=True)
        except BaseException:
            self.disconnect()
            raise

    def disconnect(self) -> None:
        self._stop_gello_worker()
        self._stop_gripper_worker()
        try:
            control = getattr(self.robot, "rtde_control", None)
            if control is not None:
                control.servoStop(1.0)
        except Exception:
            pass
        if self._port is not None:
            with suppress(Exception):
                self._port.closePort()
        self._port = None
        self._packet = None
        self._sync_read = None
        self._tcp_offset = None
        self._leader_origin = None
        self._leader_reference = None
        self._follower_origin = None
        self._connected = False
        self.key_reader.disconnect()
        if self._lock_stream is not None:
            try:
                fcntl.flock(self._lock_stream.fileno(), fcntl.LOCK_UN)
            finally:
                self._lock_stream.close()
        self._lock_stream = None

    def is_connected(self) -> bool:
        return self._connected

    def is_input_ready(self) -> bool:
        if not self._connected:
            return False
        key_reader_ready = getattr(self.key_reader, "is_input_ready", None)
        if callable(key_reader_ready) and not bool(key_reader_ready()):
            return False
        with self._gello_lock:
            ticks = self._gello_ticks
            updated_at_s = self._gello_updated_at_s
            error = self._gello_error
        return error is None and ticks is not None and time.monotonic() - updated_at_s <= GELLO_STALE_AFTER_S

    def get_disconnect_count(self) -> int:
        disconnect_count = getattr(self.key_reader, "get_disconnect_count", None)
        return 0 if not callable(disconnect_count) else int(disconnect_count())

    def gello_sample_status(self) -> str:
        """Describe the last serial sample when following has to stop."""
        with self._gello_lock:
            ticks = self._gello_ticks
            updated_at_s = self._gello_updated_at_s
            error = self._gello_error
        if error is not None:
            return f"GELLO 读取线程异常: {error}"
        if ticks is None:
            return "GELLO 尚未收到有效样本"
        age_ms = (time.monotonic() - updated_at_s) * 1000
        return f"最新 GELLO 样本距今 {age_ms:.0f} ms, 新鲜度上限 {GELLO_STALE_AFTER_S * 1000:g} ms"

    def get_connection_generation(self) -> int:
        if not self._connected:
            return 0
        connection_generation = getattr(self.key_reader, "get_connection_generation", None)
        return 1 if not callable(connection_generation) else int(connection_generation())

    def rumble(self, duration_ms: int = 200, strength: float = 0.6) -> None:
        rumble = getattr(self.key_reader, "rumble", None)
        if callable(rumble):
            rumble(duration_ms=duration_ms, strength=strength)

    def begin_takeover(self) -> None:
        """Synchronize the rate limiter with the pose held at policy revocation."""
        self._check_robot_safety()
        actual = self._actual_joints()
        if self.joint_mapping_mode == "relative_startup_offset":
            reference = actual if self._leader_reference is None else self._leader_reference
            leader, _ = self._read_gello_leader(reference)
            self._set_relative_origins(leader, actual)
        self._last_command = actual
        self._last_gripper_open = self._normalize_gripper_open(self._actual_gripper_open())

    def sync_hold_pose_to_robot(self) -> None:
        self.begin_takeover()

    def read_control_sample(self) -> tuple[dict[Any, bool], GelloControlSample]:
        sample = self.poll()
        return sample.events, sample

    def get_action(self) -> GelloControlSample:
        return self.poll()

    def poll(self) -> GelloControlSample:
        if not self._connected:
            raise RuntimeError("call connect() before polling GELLO")
        self._check_robot_safety()
        keys = self.key_reader.poll()
        event_values, takeover, quit_requested = controls_for_keys(keys)
        if quit_requested and self.quit_raises:
            raise KeyboardInterrupt
        events = self._teleop_events(event_values)

        actual = self._actual_joints()
        target, gripper_open = self._read_gello(self._last_command)
        actual_gripper_open = self._actual_gripper_open()
        a_pressed = (1.0 - gripper_open) >= 0.5
        a_rising = a_pressed and not self._previous_a_pressed
        a_falling = self._previous_a_pressed and not a_pressed
        self._previous_a_pressed = a_pressed
        joint_match = float(np.max(np.abs(target - actual))) <= self.match_tolerance_rad
        gripper_match = abs(gripper_open - actual_gripper_open) <= 0.15
        joint_intent = float(np.max(np.abs(target - self._last_command))) > 0.005
        gripper_intent = abs(gripper_open - self._last_gripper_open) > 0.03
        action = {key: float(value) for key, value in zip(TCP_KEYS, self._last_action_tcp, strict=True)}
        action["gripper.pos"] = -1.0 if a_pressed else 1.0
        sample = GelloControlSample(
            events=events,
            action=action,
            joint_target_rad=tuple(float(value) for value in target),
            gripper_open_fraction=float(gripper_open),
            rb_pressed=takeover,
            rb_rising=takeover,
            rb_falling=False,
            a_pressed=a_pressed,
            a_rising=a_rising,
            a_falling=a_falling,
            connection_generation=self.get_connection_generation(),
            expert_neutral=joint_match and gripper_match,
            expert_intent=joint_intent or gripper_intent,
            quit_requested=quit_requested,
        )
        self._last_sample = sample
        return sample

    def execute_control_sample(
        self,
        robot: Any,
        sample: GelloControlSample,
        *,
        gripper_signed_command: float | None = None,
    ) -> tuple[dict[str, float], dict[str, float]]:
        if robot is not self.robot:
            raise ValueError("GELLO sample was passed to a different robot instance")
        self._check_robot_safety()
        actual = self._actual_joints()
        target = np.asarray(sample.joint_target_rad, dtype=np.float64)
        leader_error = float(np.max(np.abs(target - actual)))
        tracking_error = float(np.max(np.abs(self._last_command - actual)))
        if tracking_error > self.max_tracking_error_rad:
            raise RuntimeError(f"UR tracking error {tracking_error:.3f} exceeds {self.max_tracking_error_rad:.3f} rad")

        command = limit_joint_command(
            target,
            self._last_command,
            max_step_rad=self.max_command_step_rad,
        )
        tcp_target = self._forward_kinematics(command)
        workspace_allowed = self._workspace_contains(tcp_target)
        if workspace_allowed:
            if leader_error > self.max_leader_error_rad:
                raise RuntimeError(f"GELLO leader error {leader_error:.3f} exceeds {self.max_leader_error_rad:.3f} rad")
            accepted = self.robot.rtde_control.servoJ(
                command.tolist(),
                0.1,
                0.1,
                0.008,
                0.2,
                100,
            )
        else:
            # Keep the servo stream alive while holding the last valid pose.
            # Leaving _last_command unchanged lets following resume naturally
            # when GELLO moves back inside the configured XYZ workspace.
            accepted = self.robot.rtde_control.servoJ(
                self._last_command.tolist(),
                0.1,
                0.1,
                0.008,
                0.2,
                100,
            )
        if accepted is False:
            raise RuntimeError("UR10 servoJ rejected GELLO command")
        if workspace_allowed:
            if self._workspace_soft_limited:
                print("GELLO TCP returned inside workspace; UR10 following resumed", flush=True)
            self._workspace_soft_limited = False
            self._last_command = command
            self._last_action_tcp = tcp_target
        else:
            if not self._workspace_soft_limited:
                xyz = np.asarray(tcp_target[:3], dtype=np.float64)
                print(
                    "GELLO TCP reached soft workspace limit; holding UR10 "
                    f"xyz={xyz.tolist()} lower={self.workspace_lower_xyz.tolist()} "
                    f"upper={self.workspace_upper_xyz.tolist()}",
                    flush=True,
                )
            self._workspace_soft_limited = True
            tcp_target = self._last_action_tcp.copy()

        if gripper_signed_command is None:
            gripper_open = self._normalize_gripper_open(sample.gripper_open_fraction)
        else:
            gripper_signed = float(np.clip(gripper_signed_command, -1.0, 1.0))
            gripper_open = self._normalize_gripper_open((gripper_signed + 1.0) / 2.0)
        gripper_signed = 2.0 * gripper_open - 1.0
        self._send_gripper(gripper_open)
        self._last_gripper_open = gripper_open

        action = {key: float(value) for key, value in zip(TCP_KEYS, tcp_target, strict=True)}
        action["gripper.pos"] = gripper_signed
        return action, self._strict_state_observation()

    def _acquire_control_lock(self) -> None:
        if LEGACY_TELEOP_PID.is_file():
            try:
                pid = int(LEGACY_TELEOP_PID.read_text(encoding="ascii").strip())
                os.kill(pid, 0)
            except (OSError, ValueError):
                pass
            else:
                raise RuntimeError(f"legacy GELLO teleop is still running with PID {pid}")
        flags = os.O_RDWR | os.O_CREAT | os.O_CLOEXEC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(COLLECTOR_LOCK_PATH, flags, 0o666)
        try:
            # os.open applies the caller's umask. Restore the intended shared
            # mode while this process owns a newly created lock file.
            if os.fstat(descriptor).st_uid == os.geteuid():
                os.fchmod(descriptor, 0o666)
            self._lock_stream = os.fdopen(descriptor, "r+", encoding="ascii")
        except BaseException:
            os.close(descriptor)
            raise
        try:
            fcntl.flock(self._lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another GELLO collection process owns the UR10 control lock") from exc
        self._lock_stream.seek(0)
        self._lock_stream.truncate()
        self._lock_stream.write(str(os.getpid()))
        self._lock_stream.flush()

    def _connect_dynamixel(self) -> None:
        self._port = GelloPortHandler(self.port_name)
        self._packet = PacketHandler(2.0)
        if not self._port.openPort():
            raise RuntimeError(f"failed to open GELLO port: {self.port_name}")
        if not self._port.setBaudRate(self.baudrate):
            raise RuntimeError(f"failed to set GELLO baudrate: {self.baudrate}")
        self._sync_read = GroupSyncRead(
            self._port,
            self._packet,
            ADDR_PRESENT_POSITION,
            LEN_PRESENT_POSITION,
        )
        for motor_id in ALL_DYNAMIXEL_IDS:
            model, comm, error = self._packet.ping(self._port, motor_id)
            if comm != COMM_SUCCESS or error != 0:
                raise RuntimeError(
                    f"GELLO ID {motor_id} ping failed: {self._packet.getTxRxResult(comm)}, device error={error}"
                )
            torque, comm, error = self._packet.read1ByteTxRx(
                self._port,
                motor_id,
                ADDR_TORQUE_ENABLE,
            )
            if comm != COMM_SUCCESS or error != 0 or torque != 0:
                raise RuntimeError(f"GELLO ID {motor_id} torque is not disabled")
            hw_error, comm, error = self._packet.read1ByteTxRx(
                self._port,
                motor_id,
                ADDR_HARDWARE_ERROR,
            )
            if comm != COMM_SUCCESS or error != 0 or hw_error != 0:
                raise RuntimeError(f"GELLO ID {motor_id} hardware error: {hw_error}")
            if not self._sync_read.addParam(motor_id):
                raise RuntimeError(f"failed to add GELLO ID {motor_id} to sync read")
            print(f"GELLO ID {motor_id} ready model={model}", flush=True)

        if self._port.enable_ftdi_low_latency():
            try:
                for _ in range(3):
                    self._read_gello_ticks_sync()
            except (OSError, RuntimeError) as exc:
                self._port.restore_ftdi_latency()
                print(f"GELLO low-latency probe failed; restored original FTDI setting: {exc}", flush=True)
                self._read_gello_ticks_sync()

    def _read_gello_leader(self, reference: np.ndarray) -> tuple[np.ndarray, float]:
        if self._gello_thread is None:
            ticks = self._read_gello_ticks_sync()
            with self._gello_lock:
                self._gello_ticks = ticks
                self._gello_updated_at_s = time.monotonic()
        else:
            self._raise_gello_worker_error()
            with self._gello_lock:
                ticks = self._gello_ticks
                updated_at_s = self._gello_updated_at_s
            if ticks is None:
                raise RuntimeError("GELLO background sample is unavailable")
            sample_age_s = time.monotonic() - updated_at_s
            if sample_age_s > GELLO_HARD_TIMEOUT_S:
                raise RuntimeError(f"GELLO background sample timed out after {sample_age_s:.3f}s")
            if sample_age_s > GELLO_STALE_AFTER_S:
                raise StaleGelloSampleError(f"GELLO sample is stale by {sample_age_s:.3f}s during calibration")
        return map_gello_ticks(ticks, reference)

    def _set_relative_origins(self, leader: np.ndarray, follower: np.ndarray) -> None:
        self._leader_origin = np.asarray(leader, dtype=np.float64).copy()
        self._leader_reference = self._leader_origin.copy()
        self._follower_origin = np.asarray(follower, dtype=np.float64).copy()

    def _read_gello(self, reference: np.ndarray) -> tuple[np.ndarray, float]:
        try:
            leader_reference = reference if self._leader_reference is None else self._leader_reference
            leader, gripper_open = self._read_gello_leader(leader_reference)
        except StaleGelloSampleError:
            return self._last_command.copy(), float(self._last_gripper_open)
        if self.joint_mapping_mode == "absolute_calibrated":
            return leader, gripper_open
        if self._leader_origin is None or self._follower_origin is None:
            raise RuntimeError("relative GELLO mapping has not been calibrated")
        self._leader_reference = leader.copy()
        return relative_joint_target(leader, self._leader_origin, self._follower_origin), gripper_open

    def _read_gello_ticks_sync(self) -> tuple[int, ...]:
        if self._sync_read is None:
            raise RuntimeError("GELLO sync reader is unavailable")
        comm = self._sync_read.txRxPacket()
        if comm != COMM_SUCCESS:
            detail = self._packet.getTxRxResult(comm) if self._packet is not None else "SDK description unavailable"
            raise RuntimeError(f"GELLO sync read failed: {comm} ({detail})")
        ticks: list[int] = []
        for motor_id in ALL_DYNAMIXEL_IDS:
            if not self._sync_read.isAvailable(motor_id, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION):
                raise RuntimeError(f"GELLO ID {motor_id} position unavailable")
            value = self._sync_read.getData(motor_id, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION)
            if value > 0x7FFFFFFF:
                value -= 0x100000000
            ticks.append(value)
        return tuple(ticks)

    def _start_gello_worker(self) -> None:
        if self._gello_thread is not None:
            raise RuntimeError("GELLO background reader is already running")
        with self._gello_lock:
            if self._gello_ticks is None:
                raise RuntimeError("GELLO background reader requires an initial sample")
            self._gello_error = None
        self._gello_stop_event.clear()
        self._gello_thread = threading.Thread(
            target=self._gello_worker_loop,
            name="gello-dynamixel-reader",
            daemon=True,
        )
        self._gello_thread.start()

    def _stop_gello_worker(self) -> None:
        thread = self._gello_thread
        if thread is None:
            return
        self._gello_stop_event.set()
        thread.join(timeout=1.0)
        self._gello_thread = None

    def _gello_worker_loop(self) -> None:
        consecutive_errors = 0
        with self._gello_lock:
            last_valid_s = self._gello_updated_at_s
            last_ticks = self._gello_ticks
        previous_start_s = None
        try:
            while not self._gello_stop_event.is_set():
                cycle_start_s = time.monotonic()
                start_gap_ms = (cycle_start_s - previous_start_s) * 1000 if previous_start_s is not None else 0.0
                previous_start_s = cycle_start_s
                try:
                    ticks = self._read_gello_ticks_sync()
                except Exception as exc:
                    consecutive_errors += 1
                    now = time.monotonic()
                    if consecutive_errors == 1 or consecutive_errors % int(GELLO_READ_HZ) == 0:
                        print(
                            f"GELLO read error count={consecutive_errors} mono_s={now:.3f} "
                            f"read_ms={(now - cycle_start_s) * 1000:.1f} start_gap_ms={start_gap_ms:.1f} "
                            f"sample_age_ms={(now - last_valid_s) * 1000:.1f} port={self.port_name} "
                            f"last_valid_ticks_by_id_1_to_7={last_ticks}: {exc}",
                            flush=True,
                        )
                    elapsed_s = time.monotonic() - cycle_start_s
                    self._gello_stop_event.wait(max(1.0 / GELLO_READ_HZ - elapsed_s, 0.0))
                    continue
                now = time.monotonic()
                gap_s = now - last_valid_s
                with self._gello_lock:
                    self._gello_ticks = ticks
                    self._gello_updated_at_s = now
                if consecutive_errors or gap_s > GELLO_STALE_AFTER_S:
                    event = "recovered" if consecutive_errors else "slow sample without SDK read error"
                    print(
                        f"GELLO read {event} mono_s={now:.3f} errors={consecutive_errors} "
                        f"read_ms={(now - cycle_start_s) * 1000:.1f} start_gap_ms={start_gap_ms:.1f} "
                        f"valid_sample_gap_ms={gap_s * 1000:.1f}",
                        flush=True,
                    )
                last_valid_s = now
                last_ticks = ticks
                consecutive_errors = 0
                elapsed_s = time.monotonic() - cycle_start_s
                self._gello_stop_event.wait(max(1.0 / GELLO_READ_HZ - elapsed_s, 0.0))
        except BaseException as exc:
            with self._gello_lock:
                self._gello_error = exc

    def _raise_gello_worker_error(self) -> None:
        with self._gello_lock:
            error = self._gello_error
        if error is not None:
            raise RuntimeError(f"GELLO background read failed: {error}") from error

    def _run_initial_ramp(self, target: np.ndarray, gripper_open: float) -> None:
        start = self._last_command.copy()
        start_gripper = self._normalize_gripper_open(self._last_gripper_open)
        gripper_open = self._normalize_gripper_open(gripper_open)
        ramp_started = time.monotonic()
        while True:
            self._check_robot_safety()
            alpha = min(1.0, (time.monotonic() - ramp_started) / max(self.ramp_seconds, 1.0e-6))
            command = start + alpha * (target - start)
            accepted = self.robot.rtde_control.servoJ(command.tolist(), 0.1, 0.1, 0.008, 0.2, 100)
            if accepted is False:
                raise RuntimeError("UR10 servoJ rejected initial GELLO ramp")
            self._last_command = command
            self._send_gripper(start_gripper + alpha * (gripper_open - start_gripper))
            if alpha >= 1.0:
                break
            time.sleep(1.0 / self.control_hz)
        self._last_gripper_open = gripper_open

    def _check_robot_safety(self) -> None:
        receiver = getattr(self.robot, "rtde_receive", None)
        control = getattr(self.robot, "rtde_control", None)
        if receiver is None or control is None:
            raise RuntimeError("UR10 RTDE control and receive interfaces must both be connected")
        safety_mode = int(receiver.getSafetyMode())
        robot_mode = int(receiver.getRobotMode())
        if safety_mode != SAFETY_MODE_NORMAL:
            raise RuntimeError(f"UR10 safety mode is not NORMAL: {safety_mode}")
        if robot_mode != ROBOT_MODE_RUNNING:
            raise RuntimeError(f"UR10 robot mode is not RUNNING: {robot_mode}")
        if receiver.isProtectiveStopped():
            raise RuntimeError("UR10 protective stop")
        if receiver.isEmergencyStopped():
            raise RuntimeError("UR10 emergency stop")

    def _actual_joints(self) -> np.ndarray:
        joints = np.asarray(self.robot.rtde_receive.getActualQ(), dtype=np.float64)
        if joints.shape != (6,) or not np.all(np.isfinite(joints)):
            raise RuntimeError(f"invalid UR10 joint observation: {joints!r}")
        return joints

    def _actual_gripper_open(self) -> float:
        if self._gripper_thread is not None:
            self._raise_gripper_worker_error()
            with self._gripper_lock:
                return self._gripper_actual_open
        return self._read_gripper_open_sync()

    def _normalize_gripper_open(self, gripper_open: float) -> float:
        value = float(np.clip(gripper_open, 0.0, 1.0))
        if self.binary_gripper:
            return float(value >= 0.5)
        return value

    def _read_gripper_open_sync(self) -> float:
        gripper = getattr(self.robot, "gripper", None)
        if gripper is None or not bool(getattr(gripper, "connected", False)):
            raise RuntimeError("RG2-FT gripper is not connected")
        value = float(gripper.get_gripper_width_normalized())
        if not math.isfinite(value):
            raise RuntimeError("RG2-FT returned a non-finite width")
        return float(np.clip(value, 0.0, 1.0))

    def _send_gripper(self, gripper_open: float) -> None:
        gripper_open = self._normalize_gripper_open(gripper_open)
        if self._gripper_thread is not None:
            self._raise_gripper_worker_error()
            with self._gripper_lock:
                self._gripper_target_open = gripper_open
            return
        self._send_gripper_sync(gripper_open)

    def _send_gripper_sync(self, gripper_open: float) -> None:
        now = time.monotonic()
        if now - self._last_gripper_send_s < 0.1:
            return
        gripper = getattr(self.robot, "gripper", None)
        if gripper is None or not bool(getattr(gripper, "connected", False)):
            raise RuntimeError("RG2-FT gripper disconnected")
        gripper.set_position(self._normalize_gripper_open(gripper_open))
        if not bool(getattr(gripper, "connected", False)):
            raise RuntimeError("RG2-FT gripper disconnected while sending")
        self._last_gripper_send_s = now

    def _start_gripper_worker(self, gripper_open: float) -> None:
        if self._gripper_thread is not None:
            raise RuntimeError("RG2-FT background worker is already running")
        actual_open = self._read_gripper_open_sync()
        with self._gripper_lock:
            self._gripper_target_open = self._normalize_gripper_open(gripper_open)
            self._gripper_actual_open = actual_open
            self._gripper_error = None
        self._gripper_stop_event.clear()
        self._gripper_thread = threading.Thread(
            target=self._gripper_worker_loop,
            name="gello-gripper-io",
            daemon=True,
        )
        self._gripper_thread.start()

    def _stop_gripper_worker(self) -> None:
        thread = self._gripper_thread
        if thread is None:
            return
        self._gripper_stop_event.set()
        thread.join(timeout=2.0)
        self._gripper_thread = None

    def _gripper_worker_loop(self) -> None:
        try:
            while not self._gripper_stop_event.is_set():
                with self._gripper_lock:
                    target_open = self._gripper_target_open
                self._send_gripper_sync(target_open)
                actual_open = self._read_gripper_open_sync()
                with self._gripper_lock:
                    self._gripper_actual_open = actual_open
                self._gripper_stop_event.wait(0.02)
        except BaseException as exc:
            with self._gripper_lock:
                self._gripper_error = exc

    def _raise_gripper_worker_error(self) -> None:
        with self._gripper_lock:
            error = self._gripper_error
        if error is not None:
            raise RuntimeError(f"RG2-FT background I/O failed: {error}") from error

    def _forward_kinematics(self, joints: np.ndarray) -> np.ndarray:
        if self._tcp_offset is None:
            raise RuntimeError("UR10 TCP offset is unavailable")
        joint_values = np.asarray(joints, dtype=np.float64).tolist()
        tcp_offset = self._tcp_offset.tolist()
        last_error: Exception | None = None
        for attempt in range(1, FK_MAX_ATTEMPTS + 1):
            try:
                pose = np.asarray(
                    self.robot.rtde_control.getForwardKinematics(joint_values, tcp_offset),
                    dtype=np.float64,
                )
                if pose.shape != (6,) or not np.all(np.isfinite(pose)):
                    raise RuntimeError(f"UR10 forward kinematics returned invalid pose: {pose!r}")
            except Exception as exc:
                last_error = exc
                if attempt == FK_MAX_ATTEMPTS:
                    break
                print(
                    f"UR10 FK transient error {attempt}/{FK_MAX_ATTEMPTS}: {exc}; retrying",
                    flush=True,
                )
                time.sleep(FK_RETRY_DELAY_S)
                continue
            if attempt > 1:
                print(f"UR10 FK recovered on attempt {attempt}", flush=True)
            return pose
        raise RuntimeError(f"UR10 forward kinematics failed after {FK_MAX_ATTEMPTS} attempts") from last_error

    def _read_tcp_offset(self) -> np.ndarray:
        offset = np.asarray(self.robot.rtde_control.getTCPOffset(), dtype=np.float64)
        if offset.shape != (6,) or not np.all(np.isfinite(offset)):
            raise RuntimeError(f"UR10 returned invalid TCP offset: {offset!r}")
        return offset

    def _check_workspace(self, tcp_pose: np.ndarray) -> None:
        if self._workspace_contains(tcp_pose):
            return
        xyz = np.asarray(tcp_pose[:3], dtype=np.float64)
        raise RuntimeError(
            "GELLO target leaves configured TCP workspace: "
            f"xyz={xyz.tolist()} lower={self.workspace_lower_xyz.tolist()} "
            f"upper={self.workspace_upper_xyz.tolist()}"
        )

    def _workspace_contains(self, tcp_pose: np.ndarray) -> bool:
        if self.workspace_lower_xyz is None:
            return True
        xyz = np.asarray(tcp_pose[:3], dtype=np.float64)
        if xyz.shape != (3,) or not np.all(np.isfinite(xyz)):
            raise RuntimeError(f"invalid GELLO target TCP position: {xyz!r}")
        return bool(np.all(xyz >= self.workspace_lower_xyz) and np.all(xyz <= self.workspace_upper_xyz))

    def _set_startup_centered_workspace(self, tcp_pose: np.ndarray) -> None:
        if self.workspace_half_extent_xyz is None:
            return
        center = np.asarray(tcp_pose[:3], dtype=np.float64)
        if center.shape != (3,) or not np.all(np.isfinite(center)):
            raise RuntimeError(f"invalid startup TCP workspace center: {center!r}")
        self.workspace_lower_xyz = center - self.workspace_half_extent_xyz
        if self.workspace_absolute_lower_z is not None:
            self.workspace_lower_xyz[2] = self.workspace_absolute_lower_z
        self.workspace_upper_xyz = center + self.workspace_half_extent_xyz + self.workspace_upper_extension_xyz
        print(
            f"startup_workspace_center={center.tolist()} "
            f"workspace_lower={self.workspace_lower_xyz.tolist()} "
            f"workspace_upper={self.workspace_upper_xyz.tolist()}",
            flush=True,
        )

    def _strict_state_observation(self) -> dict[str, float]:
        joints_deg = np.rad2deg(self._actual_joints())
        tcp_pose = np.asarray(self.robot.rtde_receive.getActualTCPPose(), dtype=np.float64)
        if tcp_pose.shape != (6,) or not np.all(np.isfinite(tcp_pose)):
            raise RuntimeError(f"invalid UR10 TCP observation: {tcp_pose!r}")
        names = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
        observation = {f"{name}.pos": float(value) for name, value in zip(names, joints_deg, strict=True)}
        observation["gripper.pos"] = self._normalize_gripper_open(self._actual_gripper_open())
        observation.update({key: float(value) for key, value in zip(TCP_KEYS, tcp_pose, strict=True)})
        return observation

    @staticmethod
    def _teleop_events(values: dict[str, bool]) -> dict[Any, bool]:
        from lerobot.teleoperators.utils import TeleopEvents

        return {
            TeleopEvents.START_EPISODE: values["start_episode"],
            TeleopEvents.END_EPISODE: values["end_episode"],
            TeleopEvents.DISCARD_EPISODE: values["discard_episode"],
            TeleopEvents.RESET_TO_INITIAL: values["reset_to_initial"],
        }
