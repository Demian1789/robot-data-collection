"""Safety-oriented Feetech U-Arm teleoperation for a RealMan RM65."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
import math
from pathlib import Path
import signal
import time
import tomllib
from typing import Any

import numpy as np
import scservo_sdk as scs


ADDR_ID = 5
ADDR_TORQUE_ENABLE = 40
ADDR_LOCK = 55
ADDR_PRESENT_POSITION = 56
ADDR_STATUS = 65
LEN_PRESENT_POSITION = 2
TICKS_PER_REVOLUTION = 4096.0
HALF_REVOLUTION_TICKS = 2048
MAX_SAMPLE_DELTA_TICKS = 512

RM65_JOINT_MIN_DEG = np.array([-178.0, -130.0, -135.0, -178.0, -128.0, -360.0])
RM65_JOINT_MAX_DEG = np.array([178.0, 130.0, 135.0, 178.0, 128.0, 360.0])
DEFAULT_JOINT_SIGNS = np.ones(6, dtype=np.float64)


@dataclass(frozen=True)
class TeleopConfig:
    robot_ip: str
    robot_port: int
    robot_log_level: int
    uarm_port: str
    uarm_baudrate: int
    joint_ids: tuple[int, ...]
    gripper_id: int | None
    gripper_min_ticks: int
    gripper_max_ticks: int
    gripper_reversed: bool
    expected_model: int
    joint_signs: np.ndarray
    control_hz: float
    max_step_deg: float
    max_relative_deg: float | None
    limit_margin_deg: float
    tracking_error_deg: float
    state_check_hz: float


def _csv_numbers(value: str, *, cast: type = float) -> tuple[Any, ...]:
    try:
        result = tuple(cast(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid comma-separated values: {value!r}") from exc
    if not result:
        raise argparse.ArgumentTypeError("at least one value is required")
    return result


def load_config(path: Path) -> TeleopConfig:
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    robot = raw["robot"]
    uarm = raw["uarm"]
    control = raw["control"]
    config = TeleopConfig(
        robot_ip=str(robot["ip"]),
        robot_port=int(robot.get("port", 8080)),
        robot_log_level=int(robot.get("log_level", 3)),
        uarm_port=str(uarm["port"]),
        uarm_baudrate=int(uarm.get("baudrate", 1_000_000)),
        joint_ids=tuple(int(value) for value in uarm["joint_ids"]),
        gripper_id=None if uarm.get("gripper_id") is None else int(uarm["gripper_id"]),
        gripper_min_ticks=int(uarm.get("gripper_min_ticks", 0)),
        gripper_max_ticks=int(uarm.get("gripper_max_ticks", 4095)),
        gripper_reversed=bool(uarm.get("gripper_reversed", False)),
        expected_model=int(uarm.get("expected_model", 777)),
        joint_signs=np.asarray(uarm["joint_signs"], dtype=np.float64),
        control_hz=float(control.get("hz", 50.0)),
        max_step_deg=float(control.get("max_step_deg", 0.35)),
        max_relative_deg=(None if control.get("max_relative_deg") is None else float(control["max_relative_deg"])),
        limit_margin_deg=float(control.get("limit_margin_deg", 3.0)),
        tracking_error_deg=float(control.get("tracking_error_deg", 8.0)),
        state_check_hz=float(control.get("state_check_hz", 5.0)),
    )
    validate_config(config)
    return config


def validate_config(config: TeleopConfig) -> None:
    if len(config.joint_ids) != 6 or len(set(config.joint_ids)) != 6:
        raise ValueError("uarm.joint_ids must contain six unique IDs")
    if config.gripper_id is not None and config.gripper_id in config.joint_ids:
        raise ValueError("uarm.gripper_id must differ from arm IDs")
    if config.gripper_id is not None and config.gripper_min_ticks >= config.gripper_max_ticks:
        raise ValueError("uarm gripper tick range must be increasing")
    if config.joint_signs.shape != (6,) or not np.all(np.isin(config.joint_signs, (-1.0, 1.0))):
        raise ValueError("uarm.joint_signs must contain six values, each +1 or -1")
    if config.expected_model <= 0 or config.uarm_baudrate <= 0:
        raise ValueError("U-Arm model and baudrate must be positive")
    for name, value in (
        ("control.hz", config.control_hz),
        ("control.max_step_deg", config.max_step_deg),
        ("control.limit_margin_deg", config.limit_margin_deg),
        ("control.tracking_error_deg", config.tracking_error_deg),
        ("control.state_check_hz", config.state_check_hz),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if config.max_relative_deg is not None and (not math.isfinite(config.max_relative_deg) or config.max_relative_deg <= 0):
        raise ValueError("control.max_relative_deg must be positive and finite when set")


def decode_position_ticks(value: int) -> int:
    """Decode the STS3215 bit-15 sign-magnitude position format."""
    value = int(value)
    return -(value & 0x7FFF) if value & 0x8000 else value


def unwrap_tick_sample(
    raw_ticks: Sequence[int],
    previous_raw_ticks: Sequence[int],
    previous_unwrapped_ticks: Sequence[int],
) -> np.ndarray:
    raw = np.asarray(raw_ticks, dtype=np.int64)
    previous_raw = np.asarray(previous_raw_ticks, dtype=np.int64)
    previous_unwrapped = np.asarray(previous_unwrapped_ticks, dtype=np.int64)
    if raw.shape != previous_raw.shape or raw.shape != previous_unwrapped.shape:
        raise ValueError("tick vectors must have the same shape")
    delta = raw - previous_raw
    delta = np.where(delta > HALF_REVOLUTION_TICKS, delta - 4096, delta)
    delta = np.where(delta < -HALF_REVOLUTION_TICKS, delta + 4096, delta)
    if np.any(np.abs(delta) > MAX_SAMPLE_DELTA_TICKS):
        raise RuntimeError(f"implausible U-Arm encoder jump: {delta.tolist()} ticks")
    return previous_unwrapped + delta


def tick_delta_to_degrees(ticks: Sequence[int]) -> np.ndarray:
    return np.asarray(ticks, dtype=np.float64) * 360.0 / TICKS_PER_REVOLUTION


def map_gripper_ticks_to_hand_position(
    ticks: int,
    min_ticks: int,
    max_ticks: int,
    reversed_direction: bool = False,
) -> int:
    if min_ticks >= max_ticks:
        raise ValueError("gripper tick range must be increasing")
    normalized = (int(ticks) - min_ticks) / float(max_ticks - min_ticks)
    normalized = float(np.clip(normalized, 0.0, 1.0))
    if reversed_direction:
        normalized = 1.0 - normalized
    return int(round(normalized * 1000.0))


def relative_target_degrees(
    unwrapped_ticks: Sequence[int],
    zero_ticks: Sequence[int],
    robot_zero_deg: Sequence[float],
    joint_signs: Sequence[float],
) -> np.ndarray:
    current = np.asarray(unwrapped_ticks, dtype=np.float64)
    zero = np.asarray(zero_ticks, dtype=np.float64)
    robot_zero = np.asarray(robot_zero_deg, dtype=np.float64)
    signs = np.asarray(joint_signs, dtype=np.float64)
    if current.shape != (6,) or zero.shape != (6,) or robot_zero.shape != (6,) or signs.shape != (6,):
        raise ValueError("arm joint vectors must have shape (6,)")
    return robot_zero + tick_delta_to_degrees(current - zero) * signs


def rate_limit_degrees(target: Sequence[float], previous: Sequence[float], max_step_deg: float) -> np.ndarray:
    target_array = np.asarray(target, dtype=np.float64)
    previous_array = np.asarray(previous, dtype=np.float64)
    if target_array.shape != (6,) or previous_array.shape != (6,):
        raise ValueError("joint targets must have shape (6,)")
    return previous_array + np.clip(target_array - previous_array, -max_step_deg, max_step_deg)


def enforce_rm65_limits(target: Sequence[float], margin_deg: float) -> np.ndarray:
    target_array = np.asarray(target, dtype=np.float64)
    if target_array.shape != (6,) or not np.all(np.isfinite(target_array)):
        raise ValueError("invalid RM65 joint target")
    lower = RM65_JOINT_MIN_DEG + margin_deg
    upper = RM65_JOINT_MAX_DEG - margin_deg
    if np.any(target_array < lower) or np.any(target_array > upper):
        violations = [
            f"J{i + 1}={target_array[i]:.3f} not in [{lower[i]:.3f}, {upper[i]:.3f}]"
            for i in range(6)
            if target_array[i] < lower[i] or target_array[i] > upper[i]
        ]
        raise RuntimeError("RM65 joint limit violation: " + "; ".join(violations))
    return target_array


def enforce_relative_limit(target: Sequence[float], start: Sequence[float], max_relative_deg: float) -> np.ndarray:
    target_array = np.asarray(target, dtype=np.float64)
    start_array = np.asarray(start, dtype=np.float64)
    if target_array.shape != (6,) or start_array.shape != (6,):
        raise ValueError("joint targets must have shape (6,)")
    delta = target_array - start_array
    if np.any(np.abs(delta) > max_relative_deg):
        violations = [
            f"J{i + 1}={delta[i]:.3f} deg"
            for i in range(6)
            if abs(delta[i]) > max_relative_deg
        ]
        raise RuntimeError(
            f"relative motion limit exceeded ({max_relative_deg:.3f} deg): " + "; ".join(violations)
        )
    return target_array


def confirmation_matches(config: TeleopConfig, confirmation: str | None) -> bool:
    if confirmation is None:
        return False
    try:
        supplied = _csv_numbers(confirmation, cast=int)
    except argparse.ArgumentTypeError:
        return False
    return supplied == tuple(int(value) for value in config.joint_signs)


class UArmReader:
    def __init__(self, config: TeleopConfig):
        self.config = config
        self._port = scs.PortHandler(config.uarm_port)
        self._packet = scs.PacketHandler(0)
        self._reader: Any | None = None
        self._ids = (*config.joint_ids, *((config.gripper_id,) if config.gripper_id is not None else ()))
        self._previous_raw: np.ndarray | None = None
        self._unwrapped: np.ndarray | None = None

    def connect(self) -> None:
        if not self._port.openPort():
            raise RuntimeError(f"failed to open U-Arm port {self.config.uarm_port}")
        if not self._port.setBaudRate(self.config.uarm_baudrate):
            self.close()
            raise RuntimeError(f"failed to set U-Arm baudrate {self.config.uarm_baudrate}")
        reader = scs.GroupSyncRead(self._port, self._packet, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION)
        try:
            for motor_id in self._ids:
                model, comm, error = self._packet.ping(self._port, motor_id)
                if comm != scs.COMM_SUCCESS or error != 0 or model != self.config.expected_model:
                    raise RuntimeError(
                        f"U-Arm ID {motor_id} validation failed: model={model} comm={comm} error={error}"
                    )
                self._check_motor_health(motor_id)
                if not reader.addParam(motor_id):
                    raise RuntimeError(f"failed to add U-Arm ID {motor_id} to sync read")
                print(f"U-Arm ID {motor_id} ready model={model} torque=0 status=0", flush=True)
        except BaseException:
            self.close()
            raise
        self._reader = reader

    def _read_byte(self, motor_id: int, address: int, name: str) -> int:
        value, comm, error = self._packet.read1ByteTxRx(self._port, motor_id, address)
        if comm != scs.COMM_SUCCESS or error != 0:
            raise RuntimeError(f"U-Arm ID {motor_id} {name} read failed: comm={comm} error={error}")
        return int(value)

    def _check_motor_health(self, motor_id: int) -> None:
        torque = self._read_byte(motor_id, ADDR_TORQUE_ENABLE, "torque")
        status = self._read_byte(motor_id, ADDR_STATUS, "status")
        if torque != 0:
            raise RuntimeError(f"U-Arm ID {motor_id} torque must be disabled, got {torque}")
        if status != 0:
            raise RuntimeError(f"U-Arm ID {motor_id} reports status alarm {status}")

    def check_health(self) -> None:
        for motor_id in self._ids:
            self._check_motor_health(motor_id)

    def reset_tracking(self) -> None:
        """Start a new relative episode after an unsampled idle interval.

        Call only while this reader has no concurrent input thread and the
        follower is stopped. The next read establishes a new unwrap baseline;
        subsequent reads retain the normal per-sample jump guard.
        """
        self._previous_raw = None
        self._unwrapped = None

    def read(self) -> tuple[np.ndarray, int | None]:
        if self._reader is None:
            raise RuntimeError("U-Arm reader is not connected")
        comm = self._reader.txRxPacket()
        if comm != scs.COMM_SUCCESS:
            raise RuntimeError(f"U-Arm sync read failed: {comm}")
        raw_values = []
        for motor_id in self._ids:
            available = self._reader.isAvailable(motor_id, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION)
            ok = available[0] if isinstance(available, tuple) else available
            if not ok:
                raise RuntimeError(f"U-Arm ID {motor_id} position unavailable: {available}")
            encoded = self._reader.getData(motor_id, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION)
            raw_values.append(decode_position_ticks(encoded))
        raw = np.asarray(raw_values, dtype=np.int64)
        if self._previous_raw is None:
            self._previous_raw = raw.copy()
            self._unwrapped = raw.copy()
        else:
            assert self._unwrapped is not None
            self._unwrapped = unwrap_tick_sample(raw, self._previous_raw, self._unwrapped)
            self._previous_raw = raw.copy()
        gripper = int(self._unwrapped[-1]) if self.config.gripper_id is not None else None
        return self._unwrapped[:6].copy(), gripper

    def close(self) -> None:
        self._reader = None
        self._previous_raw = None
        self._unwrapped = None
        self._port.closePort()


class RM65Client:
    def __init__(self, config: TeleopConfig):
        self.config = config
        self._robot: Any | None = None

    def connect(self) -> None:
        from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e

        robot = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
        handle = robot.rm_create_robot_arm(self.config.robot_ip, self.config.robot_port, self.config.robot_log_level)
        if handle.id == -1:
            raise RuntimeError(f"failed to connect RM65 at {self.config.robot_ip}:{self.config.robot_port}")
        code, info = robot.rm_get_robot_info()
        if code != 0 or str(info.get("arm_model", "")) != "RM_65" or int(info.get("arm_dof", -1)) != 6:
            robot.rm_delete_robot_arm()
            raise RuntimeError(f"expected RM_65 with 6 DOF, got code={code} info={info!r}")
        self._robot = robot
        print(f"RM65 connected id={handle.id} through {self.config.robot_ip}:{self.config.robot_port}", flush=True)

    def get_joints_deg(self) -> np.ndarray:
        if self._robot is None:
            raise RuntimeError("RM65 client is not connected")
        code, joints = self._robot.rm_get_joint_degree()
        if code != 0:
            raise RuntimeError(f"rm_get_joint_degree failed: {code}")
        result = np.asarray(joints[:6], dtype=np.float64)
        if result.shape != (6,) or not np.all(np.isfinite(result)):
            raise RuntimeError(f"invalid RM65 joint state: {joints!r}")
        return result

    def command_joints_deg(self, joints: Sequence[float]) -> None:
        if self._robot is None:
            raise RuntimeError("RM65 client is not connected")
        result = self._robot.rm_movej_follow([float(value) for value in joints])
        if result != 0:
            raise RuntimeError(f"rm_movej_follow failed: {result}")

    def command_gripper_position(self, position: int) -> None:
        if self._robot is None:
            raise RuntimeError("RM65 client is not connected")
        if not 0 <= int(position) <= 1000:
            raise ValueError("RM65 gripper position must be in [0, 1000]")
        result = self._robot.rm_set_hand_follow_pos([int(position), 0, 0, 0, 0, 0], False)
        if result != 0:
            raise RuntimeError(f"rm_set_hand_follow_pos failed: {result}")

    def stop(self) -> None:
        if self._robot is not None:
            result = self._robot.rm_set_arm_stop()
            if result != 0:
                print(f"warning: rm_set_arm_stop returned {result}", flush=True)

    def close(self) -> None:
        if self._robot is not None:
            result = self._robot.rm_delete_robot_arm()
            if result != 0:
                print(f"warning: rm_delete_robot_arm returned {result}", flush=True)
            self._robot = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/rm65_uarm.toml"))
    parser.add_argument("--robot-ip")
    parser.add_argument("--robot-port", type=int)
    parser.add_argument("--uarm-port")
    parser.add_argument("--joint-signs", help="override six comma-separated signs")
    parser.add_argument("--duration", type=float, help="optional run duration in seconds")
    parser.add_argument("--execute", action="store_true", help="enable RM65 commands")
    parser.add_argument("--confirm-signs", help="must exactly match configured signs with --execute")
    return parser


def apply_overrides(config: TeleopConfig, args: argparse.Namespace) -> TeleopConfig:
    values = dict(config.__dict__)
    if args.robot_ip:
        values["robot_ip"] = args.robot_ip
    if args.robot_port:
        values["robot_port"] = args.robot_port
    if args.uarm_port:
        values["uarm_port"] = args.uarm_port
    if args.joint_signs:
        values["joint_signs"] = np.asarray(_csv_numbers(args.joint_signs, cast=float), dtype=np.float64)
    result = TeleopConfig(**values)
    validate_config(result)
    return result


def run(config: TeleopConfig, *, execute: bool, confirmation: str | None, duration: float | None) -> None:
    if execute and not confirmation_matches(config, confirmation):
        signs = ",".join(str(int(value)) for value in config.joint_signs)
        raise RuntimeError(f"--execute requires exact --confirm-signs after read-only verification: {signs}")
    if duration is not None and (not math.isfinite(duration) or duration <= 0):
        raise ValueError("--duration must be positive and finite")

    stopping = False

    def request_stop(_signum: int, _frame: Any) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    uarm = UArmReader(config)
    robot = RM65Client(config)
    command_started = False
    robot_stopped = False
    try:
        robot.connect()
        uarm.connect()
        robot_zero = robot.get_joints_deg()
        uarm_zero, gripper_zero = uarm.read()
        enforce_rm65_limits(robot_zero, config.limit_margin_deg)
        previous_command = robot_zero.copy()
        print(f"RM65 start joints deg={robot_zero.round(4).tolist()}", flush=True)
        gripper_position = None
        if config.gripper_id is not None:
            assert gripper_zero is not None
            gripper_position = map_gripper_ticks_to_hand_position(
                gripper_zero,
                config.gripper_min_ticks,
                config.gripper_max_ticks,
                config.gripper_reversed,
            )
        print(
            f"U-Arm start unwrapped ticks={uarm_zero.tolist()} "
            f"gripper_ticks={gripper_zero} gripper_position={gripper_position}",
            flush=True,
        )
        print(f"joint signs={config.joint_signs.astype(int).tolist()}", flush=True)
        print("mode=EXECUTE" if execute else "mode=READ_ONLY (RM65 commands disabled)", flush=True)

        period = 1.0 / config.control_hz
        state_period = 1.0 / config.state_check_hz
        started_at = time.monotonic()
        last_state_check = started_at
        last_log = started_at - 1.0
        while not stopping:
            loop_started = time.monotonic()
            if duration is not None and loop_started - started_at >= duration:
                break
            ticks, gripper_ticks = uarm.read()
            delta_deg = tick_delta_to_degrees(ticks - uarm_zero)
            requested = relative_target_degrees(ticks, uarm_zero, robot_zero, config.joint_signs)
            enforce_rm65_limits(requested, config.limit_margin_deg)
            if config.max_relative_deg is not None:
                enforce_relative_limit(requested, robot_zero, config.max_relative_deg)
            command = rate_limit_degrees(requested, previous_command, config.max_step_deg)
            enforce_rm65_limits(command, config.limit_margin_deg)
            if config.gripper_id is not None:
                assert gripper_ticks is not None
                gripper_position = map_gripper_ticks_to_hand_position(
                    gripper_ticks,
                    config.gripper_min_ticks,
                    config.gripper_max_ticks,
                    config.gripper_reversed,
                )
            if execute:
                robot.command_joints_deg(command)
                if config.gripper_id is not None:
                    robot.command_gripper_position(gripper_position)
                command_started = True
            previous_command = command

            if loop_started - last_state_check >= state_period:
                uarm.check_health()
                actual = robot.get_joints_deg()
                reference = previous_command if execute else robot_zero
                tracking_error = float(np.max(np.abs(actual - reference)))
                if execute and tracking_error > config.tracking_error_deg:
                    raise RuntimeError(
                        f"RM65 tracking error {tracking_error:.3f} deg exceeds {config.tracking_error_deg:.3f} deg"
                    )
                last_state_check = loop_started
            else:
                tracking_error = math.nan

            if loop_started - last_log >= 1.0:
                gripper_delta = None if gripper_ticks is None or gripper_zero is None else gripper_ticks - gripper_zero
                print(
                    f"delta_deg={delta_deg.round(2).tolist()} requested_deg={requested.round(2).tolist()} "
                    f"command_deg={command.round(2).tolist()} gripper_delta_ticks={gripper_delta} "
                    f"gripper_position={gripper_position} "
                    f"tracking_error_deg={tracking_error:.3f}",
                    flush=True,
                )
                last_log = loop_started
            time.sleep(max(0.0, period - (time.monotonic() - loop_started)))
    except BaseException:
        if command_started:
            try:
                robot.stop()
                robot_stopped = True
            except Exception as stop_error:
                print(f"warning: RM65 emergency stop failed: {stop_error}", flush=True)
        raise
    finally:
        if command_started and not robot_stopped:
            with suppress(Exception):
                robot.stop()
        with suppress(Exception):
            uarm.close()
        with suppress(Exception):
            robot.close()


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = apply_overrides(load_config(args.config), args)
    run(config, execute=args.execute, confirmation=args.confirm_signs, duration=args.duration)


if __name__ == "__main__":
    main()
