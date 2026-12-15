"""Dual RM65 followers with coordinated startup and passive Feetech leaders."""

from __future__ import annotations

from collections import deque
from contextlib import ExitStack, suppress
from dataclasses import dataclass
import json
import math
from pathlib import Path
import queue
import threading
import time
from typing import Any

import numpy as np

from scripts.collection_resource_lock import claim as claim


SIDES = ("left", "right")
COLLECTOR_STAGES = ("startup", "arm_outputs", "events_and_session", "camera_check",
                    "keypad", "capture_and_monitor", "cycle_wait", "save_or_delete")
NAMES = [f"{side}.{name}" for side in SIDES for name in
         (*[f"joint_{i}" for i in range(1, 7)], "gripper")]


def positive(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return result


def execution_blockers(raw: dict) -> list[str]:
    result = []
    for side in SIDES:
        arm = raw[side]
        if not arm["robot_ip"]:
            result.append(f"{side}: robot endpoint is not configured")
        if not arm["signs_verified"]:
            result.append(f"{side}: joint directions are not verified")
        if not arm["gripper_calibrated"]:
            result.append(f"{side}: gripper endpoints are not calibrated")
    return result


def joint_limit_margins(control):
    margins = np.full(6, float(control["limit_margin_deg"]))
    margins[2] = positive(control.get("j3_limit_margin_deg", control["limit_margin_deg"]), "j3_limit_margin_deg")
    if margins[2] >= 135:
        raise ValueError("J3 limit margin must be below 135 degrees")
    return margins


def validate_settings(raw: dict, *, execute: bool = False) -> None:
    control = raw["control"]
    for key in ("hz", "state_hz", "gripper_hz", "max_step_deg", "limit_margin_deg",
                "tracking_error_deg", "gripper_speed_per_s", "startup_timeout_s",
                "stale_after_s", "max_pair_skew_s", "max_state_age_s", "max_gripper_age_s"):
        positive(control[key], f"control.{key}")
    if control["state_hz"] > control["hz"] or control["gripper_hz"] > control["hz"]:
        raise ValueError("state/gripper rate cannot exceed control rate")
    if control.get("joint_command_mode", "follow") not in ("follow", "canfd_low", "canfd_high"):
        raise ValueError("joint_command_mode must be follow, canfd_low or canfd_high")
    smoothing = control.get("trajectory_smoothing", False)
    if not isinstance(smoothing, bool):
        raise ValueError("trajectory_smoothing must be a boolean")
    if smoothing and control.get("joint_command_mode", "follow") not in ("follow", "canfd_low"):
        raise ValueError("trajectory_smoothing is for follow/canfd_low mode; high-follow already uses Ruckig")
    if smoothing or control.get("joint_command_mode") == "canfd_high":
        for key in ("max_velocity_deg_s", "max_acceleration_deg_s2", "max_jerk_deg_s3"):
            values = np.asarray(control.get(key, []), dtype=float)
            if values.shape != (6,) or not np.all(np.isfinite(values)) or np.any(values <= 0):
                raise ValueError(f"{key} requires six positive finite limits")
        if np.max(control["max_velocity_deg_s"]) / control["hz"] > control["max_step_deg"]:
            raise ValueError("trajectory velocity exceeds configured per-cycle step")
    if control.get("joint_command_mode") == "canfd_high":
        if control["hz"] < 100:
            raise ValueError("high-follow requires at least 100 Hz")
        gap = positive(control["max_send_gap_s"], "max_send_gap_s")
        if not 1 / control["hz"] < gap <= .010:
            raise ValueError("high-follow needs a send deadline <=10 ms with scheduling headroom")
        for key in ("max_velocity_deg_s", "max_acceleration_deg_s2", "max_jerk_deg_s3"):
            values = np.asarray(control[key], dtype=float)
            if values.shape != (6,) or not np.all(np.isfinite(values)) or np.any(values <= 0):
                raise ValueError(f"{key} requires six positive finite limits")
        if np.max(control["max_velocity_deg_s"]) / control["hz"] > control["max_step_deg"]:
            raise ValueError("high-follow velocity exceeds configured per-cycle step")
        for key in ("leader_hz", "leader_stale_s", "publish_hz"):
            positive(control[key], key)
        if not raw["recording"]["fps"] <= control["publish_hz"] <= control["hz"]:
            raise ValueError("publish_hz must cover recording FPS without exceeding control rate")
    if control["limit_margin_deg"] >= 128:
        raise ValueError("joint limit margin is too large")
    joint_limit_margins(control)
    positive(control.get("initial_pose_tolerance_deg", 3.), "control.initial_pose_tolerance_deg")
    if control.get("gripper_mapping", "relative") not in ("relative", "absolute", "binary"):
        raise ValueError("control.gripper_mapping must be relative, absolute or binary")
    threshold = float(control.get("gripper_open_threshold", .3))
    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("gripper_open_threshold must be finite and between 0 and 1")
    if not isinstance(control.get("open_grippers_on_start", False), bool):
        raise ValueError("control.open_grippers_on_start must be a boolean")
    if control.get("open_grippers_on_start", False):
        if not control.get("auto_home", False):
            raise ValueError("opening grippers on start requires coordinated auto_home")
        positive(control.get("gripper_start_timeout_s", 20.), "control.gripper_start_timeout_s")
        positive(control.get("trigger_release_timeout_s", 60.), "control.trigger_release_timeout_s")
    if not isinstance(control.get("auto_home", False), bool):
        raise ValueError("control.auto_home must be a boolean")
    auto_reset = control.get("auto_reset_after_episode_end", False)
    if not isinstance(auto_reset, bool):
        raise ValueError("control.auto_reset_after_episode_end must be a boolean")
    if auto_reset and (not control.get("auto_home", False) or
                       control.get("joint_command_mode") == "canfd_high"):
        raise ValueError("auto_reset_after_episode_end requires auto_home and follow/canfd_low mode")
    if control.get("auto_home", False):
        speed = control.get("home_speed_percent", 5)
        if not isinstance(speed, int) or isinstance(speed, bool) or not 1 <= speed <= 20:
            raise ValueError("control.home_speed_percent must be an integer in 1..20")
        positive(control.get("home_timeout_s", 180.), "control.home_timeout_s")
        tolerance = positive(control.get("home_tolerance_deg", .3), "control.home_tolerance_deg")
        if tolerance > control.get("initial_pose_tolerance_deg", 3.):
            raise ValueError("home tolerance cannot exceed initial pose tolerance")
    ports, endpoints = [], []
    for side in SIDES:
        arm = raw[side]
        ports.append(str(Path(arm["leader_port"]).resolve()))
        if arm["robot_ip"]:
            endpoints.append((arm["robot_ip"].lower(), int(arm["robot_port"])))
        if not 1 <= int(arm["robot_port"]) <= 65535:
            raise ValueError(f"{side}: invalid TCP port")
        signs = np.asarray(arm["joint_signs"], dtype=float)
        if signs.shape != (6,) or not np.all(np.isin(signs, [-1, 1])):
            raise ValueError(f"{side}: six joint signs (+1/-1) required")
        if "initial_joints_deg" in arm:
            pose = np.asarray(arm["initial_joints_deg"], dtype=float)
            if pose.shape != (6,) or not np.all(np.isfinite(pose)):
                raise ValueError(f"{side}: initial_joints_deg must contain six finite angles in degrees")
        elif control.get("auto_home", False):
            raise ValueError(f"{side}: auto_home requires initial_joints_deg")
        for prefix in ("leader", "robot"):
            a, b = arm[f"{prefix}_gripper_open"], arm[f"{prefix}_gripper_closed"]
            if not isinstance(a, int) or not isinstance(b, int) or a == b:
                raise ValueError(f"{side}: distinct integer {prefix} gripper endpoints required")
        if not all(0 <= arm[k] <= 1000 for k in ("robot_gripper_open", "robot_gripper_closed")):
            raise ValueError(f"{side}: RM_ARM+ gripper endpoints must be in 0..1000")
    if len(set(ports)) != 2 or len(set(endpoints)) != len(endpoints):
        raise ValueError("left/right must use different leader ports and robot endpoints")
    if execute and (blockers := execution_blockers(raw)):
        raise ValueError("execution configuration incomplete: " + "; ".join(blockers))


def closed_fraction(value: float, opened: float, closed: float) -> float:
    if opened == closed or not all(math.isfinite(v) for v in (value, opened, closed)):
        raise ValueError("invalid gripper calibration/sample")
    return float(np.clip((value - opened) / (closed - opened), 0, 1))


def trigger_fraction(value: float, arm: dict) -> float:
    opened, closed = arm["leader_gripper_open"], arm["leader_gripper_closed"]
    if value is None or not math.isfinite(value):
        raise RuntimeError("missing or invalid trigger sample")
    if 0 < abs(closed - opened) < 2048:
        midpoint = (opened + closed) / 2
        value += 4096 * round((midpoint - value) / 4096)
    return closed_fraction(value, opened, closed)


def check_initial_pose(actual: np.ndarray, arm: dict, control: dict) -> None:
    if "initial_joints_deg" not in arm:
        return
    reference = np.asarray(arm["initial_joints_deg"], dtype=float)
    error = float(np.max(np.abs(actual - reference)))
    tolerance = control.get("initial_pose_tolerance_deg", 3.)
    if not math.isfinite(error) or error > tolerance:
        raise RuntimeError(
            f"follower is {error:.3f} deg from saved initial pose (tolerance {tolerance:.3f}); "
            "position the follower before starting; no automatic alignment move is issued")


def clip_rm65_target(target: np.ndarray, margin_deg: float) -> np.ndarray:
    from uarm_rm65.teleop import RM65_JOINT_MIN_DEG, RM65_JOINT_MAX_DEG

    target = np.asarray(target, dtype=float)
    if target.shape != (6,) or not np.all(np.isfinite(target)):
        raise ValueError("invalid RM65 joint target")
    return np.clip(target, RM65_JOINT_MIN_DEG + margin_deg,
                   RM65_JOINT_MAX_DEG - margin_deg)


def hold_rm65_target(candidate, previous, margins, held=None):
    """Replace only out-of-range joints with their last legal sent targets."""
    from uarm_rm65.teleop import enforce_rm65_limits
    previous = enforce_rm65_limits(previous, margins)
    candidate = np.asarray(candidate, dtype=float)
    bounded = clip_rm65_target(candidate, margins)  # Also rejects NaN and invalid shape.
    mask = candidate != bounded
    if held is not None:
        held = np.asarray(held, dtype=bool)
        if held.shape != (6,):
            raise ValueError("joint hold mask must contain six entries")
        mask |= held
    result = candidate.copy()
    result[mask] = previous[mask]
    return result, mask


def drain_arm_outputs(outputs, latest, received):
    """Nonblocking refresh; preserve every received sample for alignment."""
    for side in SIDES:
        while True:
            try:
                item = outputs[side].get_nowait()
            except queue.Empty:
                break
            latest[side] = item
            received[side].append(item)


def gripper_io_due(now, feedback_deadline, command_deadline, *, background=False):
    """An overdue feedback query takes priority over a gripper command."""
    read = not background and now >= feedback_deadline
    return read, now >= command_deadline and not read


def pack_pair(samples: dict[str, dict], now: float, control: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ordered = [samples[side] for side in SIDES]
    commands = [item["command_time"] for item in ordered]
    if max(commands) - min(commands) > control["max_pair_skew_s"]:
        raise RuntimeError("dual-arm command timestamps exceed allowed skew")
    times = []
    for side, item in zip(SIDES, ordered, strict=True):
        for key, limit in (("command_time", control["stale_after_s"]),
                           ("state_time", control["max_state_age_s"]),
                           ("gripper_time", control["max_gripper_age_s"])):
            age = now - item[key]
            if not math.isfinite(age) or age < 0 or age > limit:
                ages = {name: round(1000 * (now - item[name]), 3)
                        for name in ("command_time", "state_time", "gripper_time")}
                raise RuntimeError(f"{side}: stale/invalid {key}, age={age:.4f}s; "
                                   f"limit={limit:.4f}s; ages_ms={ages}")
            times.append(item[key])
    action = np.concatenate([item["action"] for item in ordered]).astype(np.float32)
    state = np.concatenate([item["state"] for item in ordered]).astype(np.float32)
    if action.shape != (14,) or state.shape != (14,) or not np.all(np.isfinite([action, state])):
        raise RuntimeError("invalid dual-arm state/action")
    return action, state, np.asarray(times, dtype=np.float64)


def make_teleop_config(arm: dict, control: dict):
    from uarm_rm65.teleop import TeleopConfig

    return TeleopConfig(
        robot_ip=arm["robot_ip"], robot_port=arm["robot_port"], robot_log_level=3,
        uarm_port=arm["leader_port"], uarm_baudrate=1_000_000,
        joint_ids=(1, 2, 3, 4, 5, 6), gripper_id=7,
        gripper_min_ticks=min(arm["leader_gripper_open"], arm["leader_gripper_closed"]),
        gripper_max_ticks=max(arm["leader_gripper_open"], arm["leader_gripper_closed"]),
        gripper_reversed=False, expected_model=777,
        joint_signs=np.asarray(arm["joint_signs"], dtype=float), control_hz=control["hz"],
        max_step_deg=control["max_step_deg"], max_relative_deg=None,
        limit_margin_deg=control["limit_margin_deg"],
        tracking_error_deg=control["tracking_error_deg"], state_check_hz=control["state_hz"],
    )


def checked(result: tuple, name: str):
    code, data = result
    if code:
        raise RuntimeError(f"{name} failed: {code}")
    return data


class ArmHardware:
    def __init__(self, arm: dict, control: dict):
        from uarm_rm65.teleop import RM65Client, UArmReader

        self.arm, self.control = arm, control
        config = make_teleop_config(arm, control)
        self.leader = UArmReader(config)
        self.robot = RM65Client(config)
        self.stack = ExitStack()
        self.started = False
        self.gripper_started = False

    def connect(self, *, connect_leader: bool = True) -> None:
        # Register cleanup before connect, including partial connection failures.
        if connect_leader:
            claim(self.stack, str(Path(self.arm["leader_port"]).resolve()))
        claim(self.stack, f'{self.arm["robot_ip"]}:{self.arm["robot_port"]}')
        self.stack.callback(self.robot.close)
        if connect_leader:
            self.stack.callback(self.leader.close)
        self.robot.connect()
        print(f"RM65 joint command mode: {self.control.get('joint_command_mode', 'follow')}",
              flush=True)
        if connect_leader:
            self.leader.connect()
        code, info = self.robot._robot.rm_get_rm_plus_base_info()
        if code:
            diagnostics = {}
            for name in ("rm_get_tool_voltage", "rm_get_rm_plus_mode"):
                try:
                    diagnostics[name] = getattr(self.robot._robot, name)()
                except Exception as exc:
                    diagnostics[name] = str(exc)
            raise RuntimeError(f"RM_ARM+ base info failed: {code}; read-only diagnostics={diagnostics}")
        if info.get("type") != 1 or info.get("dof") != 1:
            raise RuntimeError(f"expected a 1-DOF RM_ARM+ two-finger gripper: {info}")
        low, high = info["pos_low"][0], info["pos_up"][0]
        if not all(low <= self.arm[key] <= high for key in ("robot_gripper_open", "robot_gripper_closed")):
            raise RuntimeError(f"configured gripper endpoints outside device range {low}..{high}")
        self.base_info = info

    def read_joints(self) -> tuple[np.ndarray, float]:
        return self.read_joint_feedback(self.robot)

    @staticmethod
    def read_joint_feedback(client) -> tuple[np.ndarray, float]:
        state = checked(client._robot.rm_get_current_arm_state(), "RM65 current state")
        errors = state.get("err")
        if not isinstance(errors, dict) or not isinstance(errors.get("err"), list):
            raise RuntimeError(f"invalid RM65 error status: {errors}")
        try:
            codes = [int(code) for code in errors["err"]]
            count = int(errors["err_len"])
        except (ValueError, TypeError, KeyError) as exc:
            raise RuntimeError(f"invalid RM65 error status: {errors}") from exc
        # The controller returns err_len=1, err=["0"] in a normal state.
        # err_len counts entries; only nonzero error codes indicate a fault.
        if count != len(codes):
            raise RuntimeError(f"incomplete RM65 error status: {errors}")
        if any(codes):
            raise RuntimeError(f"RM65 reports arm errors: {errors}")
        joints = np.asarray(state["joint"], dtype=float)
        if joints.shape != (6,) or not np.all(np.isfinite(joints)):
            raise RuntimeError(f"invalid joints: {joints}")
        return joints, time.perf_counter()

    def read_gripper(self) -> tuple[float, float]:
        state = checked(self.robot._robot.rm_get_rm_plus_state_info(), "RM_ARM+ state")
        if state["dof_err"][0]:
            raise RuntimeError(f"RM_ARM+ gripper error: {state}")
        position = float(state["pos"][0])
        low, high = self.base_info["pos_low"][0], self.base_info["pos_up"][0]
        if not math.isfinite(position) or not low <= position <= high:
            raise RuntimeError(f"invalid actual gripper position: {position}")
        return position, time.perf_counter()

    def prepare_home(self) -> None:
        robot = self.robot._robot
        if checked(robot.rm_get_arm_run_mode(), "Run mode") != 1:
            raise RuntimeError("automatic homing requires real robot mode")
        enabled = checked(robot.rm_get_joint_en_state(), "Joint enable")
        if len(enabled) < 6 or not all(enabled[:6]):
            raise RuntimeError("automatic homing requires all six joints enabled")
        lower = checked(robot.rm_get_joint_min_pos(), "Joint minimum limits")
        upper = checked(robot.rm_get_joint_max_pos(), "Joint maximum limits")
        if len(lower) < 6 or len(upper) < 6:
            raise RuntimeError("incomplete joint limits")
        margins = joint_limit_margins(self.control)
        if any(not lower[i] + margins[i] <= value <= upper[i] - margins[i]
               for i, value in enumerate(self.arm["initial_joints_deg"])):
            raise RuntimeError("home target exceeds controller joint limits")
        if self.planning_type() != 0:
            raise RuntimeError("automatic homing refused: another trajectory is active")

    def planning_type(self) -> int:
        result = self.robot._robot.rm_get_arm_current_trajectory()
        if result["return_code"] != 0:
            raise RuntimeError(f"trajectory query failed: {result}")
        return int(result["trajectory_type"])

    def home(self, stop) -> None:
        self.prepare_home()
        if stop.is_set():
            raise RuntimeError("homing cancelled")
        robot = self.robot._robot
        if checked(robot.rm_get_collision_stage(), "Collision protection") == 0:
            if robot.rm_set_collision_state(3) != 0:
                raise RuntimeError("could not enable collision protection")
        if checked(robot.rm_get_collision_stage(), "Collision verification") <= 0:
            raise RuntimeError("collision protection remains disabled")
        if not checked(robot.rm_get_self_collision_enable(), "Self-collision protection"):
            if robot.rm_set_self_collision_enable(True) != 0:
                raise RuntimeError("could not enable self-collision protection")
        if not checked(robot.rm_get_self_collision_enable(), "Self-collision verification"):
            raise RuntimeError("self-collision protection remains disabled")
        target = np.asarray(self.arm["initial_joints_deg"], dtype=float)
        tolerance = self.control.get("home_tolerance_deg", .3)
        actual, _ = self.read_joints()
        if np.max(np.abs(actual - target)) <= tolerance:
            return
        if stop.is_set():
            raise RuntimeError("homing cancelled before motion")
        self.started = True
        code = robot.rm_movej(target.tolist(), self.control.get("home_speed_percent", 5), 0, 0, 0)
        if code != 0:
            raise RuntimeError(f"automatic home command failed: {code}")
        deadline = time.perf_counter() + self.control.get("home_timeout_s", 180.)
        stable = 0
        while time.perf_counter() < deadline:
            if stop.is_set():
                raise RuntimeError("homing interrupted by coordinated stop")
            actual, _ = self.read_joints()
            error = float(np.max(np.abs(actual - target)))
            planning = self.planning_type()
            stable = stable + 1 if error <= tolerance and planning == 0 else 0
            if stable >= 3:
                return
            stop.wait(.1)
        raise TimeoutError("automatic home timed out")

    def send(self, joints: np.ndarray, gripper: float | None) -> float:
        # Mark before first write: a write may succeed and then fail to ACK.
        self.started = True
        started = time.perf_counter()
        if self.control.get("joint_command_mode", "follow") == "canfd_low":
            result = self.robot._robot.rm_movej_canfd(
                [float(value) for value in joints], follow=False)
            if result != 0:
                raise RuntimeError(f"rm_movej_canfd(follow=False) failed: {result}")
        else:
            self.robot.command_joints_deg(joints)
        command_time = time.perf_counter()
        self.last_send_timings = {
            "joint_send_ms": 1000 * (command_time - started), "gripper_send_ms": None}
        if gripper is not None:
            self.gripper_started = True
            started = time.perf_counter()
            self.robot.command_gripper_position(int(round(gripper)))
            self.last_send_timings["gripper_send_ms"] = 1000 * (time.perf_counter() - started)
        return command_time

    def open_gripper(self, stop) -> None:
        target = float(self.arm["robot_gripper_open"])
        command, _ = self.read_gripper()
        step = self.control["gripper_speed_per_s"] / self.control["gripper_hz"]
        deadline = time.perf_counter() + self.control.get("gripper_start_timeout_s", 20.)
        stable = 0
        while time.perf_counter() < deadline:
            if stop.is_set():
                raise RuntimeError("startup gripper opening cancelled")
            actual, _ = self.read_gripper()
            stable = stable + 1 if abs(actual - target) <= 5 else 0
            if stable >= 3:
                return
            command = float(command + np.clip(target - command, -step, step))
            self.started = self.gripper_started = True
            self.robot.command_gripper_position(int(round(command)))
            stop.wait(1 / self.control["gripper_hz"])
        raise TimeoutError("startup gripper did not reach its open endpoint")

    def wait_trigger_release(self, stop) -> None:
        deadline = time.perf_counter() + self.control.get("trigger_release_timeout_s", 60.)
        stable = 0
        while time.perf_counter() < deadline:
            if stop.is_set():
                raise RuntimeError("waiting for trigger release cancelled")
            _, trigger = self.leader.read()
            stable = stable + 1 if trigger_fraction(trigger, self.arm) <= .05 else 0
            self.leader.check_health()
            self.read_joints()
            self.read_gripper()
            if stable >= 3:
                return
            stop.wait(.05)
        raise TimeoutError("release the leader trigger before starting control")

    def stop(self) -> None:
        if self.started:
            if getattr(self, "gripper_started", False):
                try:
                    actual, _ = self.read_gripper()
                    self.robot.command_gripper_position(int(round(actual)))
                except Exception as exc:
                    print(f"WARNING: gripper hold on stop failed: {exc}", flush=True)
            self.robot.stop()

    def close(self) -> None:
        try:
            self.stop()
        finally:
            self.stack.close()


class JointFeedbackPoller:
    """Read-only SDK handle owned by a background thread during follow."""

    def __init__(self, arm, control, stop, follow_gate):
        from uarm_rm65.teleop import RM65Client

        self.client = RM65Client(make_teleop_config(arm, control))
        self.period = 1 / control["state_hz"]
        self.stop = stop
        self.follow_gate = follow_gate
        self.cancel = threading.Event()
        self.latest = None
        self.error = None
        self.thread = threading.Thread(target=self.poll, name="rm65-joint-feedback", daemon=True)
        try:
            self.client.connect()
            self.thread.start()
        except BaseException:
            self.client.close()
            raise

    def poll(self):
        deadline = time.perf_counter()
        try:
            while not self.stop.is_set() and not self.cancel.is_set():
                if not self.follow_gate.wait(.02):
                    deadline = time.perf_counter()
                    continue
                if self.stop.is_set() or self.cancel.is_set():
                    break
                started = time.perf_counter()
                joints, stamp = ArmHardware.read_joint_feedback(self.client)
                self.latest = joints, stamp, 1000 * (stamp - started)
                deadline += self.period
                if deadline < stamp:
                    deadline += (math.floor((stamp - deadline) / self.period) + 1) * self.period
                self.cancel.wait(max(0., deadline - time.perf_counter()))
        except Exception as exc:
            self.error = exc
        finally:
            try:
                self.client.close()
            except Exception as exc:
                if self.error is None:
                    self.error = exc

    def snapshot(self):
        if self.error is not None:
            raise RuntimeError(f"background joint feedback failed: {self.error}") from self.error
        return self.latest

    def close(self):
        self.cancel.set()
        self.thread.join(2.)
        if self.thread.is_alive():
            raise TimeoutError("background joint feedback did not stop")


def offer_latest(output: Any, value: dict) -> None:
    try:
        output.put_nowait(value)
    except queue.Full:
        with suppress(queue.Empty):
            output.get_nowait()
        with suppress(queue.Full):
            output.put_nowait(value)


class TrackingError(RuntimeError):
    def __init__(self, diagnostics: dict):
        self.diagnostics = diagnostics
        super().__init__(
            f"RM65 tracking error exceeds configured bound: "
            f"J{diagnostics['worst_joint']}={diagnostics['max_error_deg']:.3f} deg, "
            f"limit={diagnostics['limit_deg']:.3f} deg, stage={diagnostics['stage']}")


def check_tracking(actual, previous, control, history, **context) -> None:
    now = time.perf_counter()
    errors = np.asarray(actual) - np.asarray(previous)
    snapshot = {
        **context, "time_s": now, "actual_deg": actual.tolist(),
        "compared_command_deg": previous.tolist(),
        "signed_error_deg": errors.tolist(),
        "worst_joint": int(np.argmax(np.abs(errors))) + 1,
        "max_error_deg": float(np.max(np.abs(errors))),
        "limit_deg": float(control["tracking_error_deg"]),
    }
    history.append(snapshot)
    while history and now - history[0]["time_s"] > 3.:
        history.popleft()
    if snapshot["max_error_deg"] > snapshot["limit_deg"]:
        raise TrackingError({**snapshot, "history": list(history)})


def heartbeat_snapshot(heartbeat, now, collector_stage=None):
    code = collector_stage.value if collector_stage is not None else -1
    return {"age_ms": 1000 * (now - heartbeat.value),
            "collector_stage": COLLECTOR_STAGES[code] if 0 <= code < len(COLLECTOR_STAGES) else "unknown"}


def report_follow_timing(samples, side, epoch, hz, reason):
    if not samples:
        return
    period_ms = 1000 / hz
    metrics = {}
    for name in sorted({name for sample in samples for name in sample}):
        values = [sample[name] for sample in samples if name in sample]
        metrics[name] = {
            "count": len(values),
            "p50": round(float(np.median(values)), 3),
            "p95": round(float(np.percentile(values, 95)), 3),
            "max": round(max(values), 3),
        }
    print("RM65_FOLLOW_TIMING " + json.dumps({
        "side": side, "epoch": epoch, "reason": reason, "period_ms": period_ms,
        "completed_samples": len(samples), "sample_window_max": samples.maxlen,
        "send_gaps_over_1_5_periods": sum(
            sample.get("send_gap_ms", 0) > 1.5 * period_ms for sample in samples),
        "cycles_over_period": sum(sample["cycle_ms"] > period_ms for sample in samples),
        "metrics": metrics,
    }), flush=True)
    samples.clear()


def arm_worker(side: str, arm: dict, control: dict, output: Any, events: Any,
               stop: Any, run: Any, heartbeat: Any, execute: bool,
               hardware_factory=ArmHardware, home_gate=None, release_gate=None,
               follow_gate=None, anchor_epoch=None, home_commands=None, collector_stage=None,
               report_timing=False, trace_dir=None, background_joint_feedback=False) -> None:
    """Fault on either worker trips the common stop flag; never enqueue SDK calls."""
    from uarm_rm65.teleop import enforce_rm65_limits, rate_limit_degrees, relative_target_degrees

    high_follow = control.get("joint_command_mode") == "canfd_high"
    smoothing = control.get("trajectory_smoothing", False)
    if high_follow and hardware_factory is ArmHardware:
        from scripts.rm65_high_follow import HighFollowHardware
        hardware_factory = HighFollowHardware
    hardware = None
    joint_feedback = None
    send_intervals = deque(maxlen=2000)
    trace_rows = deque(maxlen=3000) if trace_dir is not None and execute else None
    timing_samples = deque(maxlen=3000) if execute and (report_timing or trace_rows is not None) else None
    trace_count = trace_segment = 0
    trace_cycle = fault = None
    anchored_epoch = 0

    def flush_follow_diagnostics(reason):
        nonlocal trace_count, trace_segment
        if trace_rows is not None and (trace_rows or fault is not None):
            trace_segment += 1
            path = trace_dir / f"{side}-{trace_segment:03d}.json"
            temporary = path.with_suffix(".tmp")
            try:
                with temporary.open("x") as file:
                    json.dump({
                        "format_version": 1, "side": side, "epoch": anchored_epoch,
                        "reason": reason, "control": control,
                        "joint_feedback_mode": "background" if background_joint_feedback else "synchronous",
                        "omitted_earlier_cycles": trace_count - len(trace_rows),
                        "fault": fault, "interrupted_cycle": trace_cycle if fault else None,
                        "cycles": list(trace_rows),
                    }, file, separators=(",", ":"), allow_nan=False)
                    file.write("\n")
                temporary.replace(path)
                print(f"RM65_TRACE {path}", flush=True)
            except (OSError, ValueError) as exc:
                print(f"RM65_TRACE_ERROR {path}: {exc}", flush=True)
            trace_rows.clear()
            trace_count = 0
        if timing_samples:
            report_follow_timing(timing_samples, side, anchored_epoch, control["hz"], reason)

    try:
        if "initial_joints_deg" in arm:
            enforce_rm65_limits(arm["initial_joints_deg"], joint_limit_margins(control))
        hardware = hardware_factory(arm, control)
        hardware.connect()
        if background_joint_feedback:
            if not execute or follow_gate is None or control.get("joint_command_mode", "follow") != "follow":
                raise ValueError("background joint feedback diagnostic requires gated rm_movej_follow")
            joint_feedback = JointFeedbackPoller(arm, control, stop, follow_gate)
        actual, state_time = hardware.read_joints()
        grip_actual, grip_time = hardware.read_gripper()
        auto_home = control.get("auto_home", False)
        if auto_home:
            hardware.prepare_home()
        if execute and auto_home:
            if home_gate is None:
                raise RuntimeError("automatic home requires the dual-arm readiness gate")
            events.put({"side": side, "phase": "home_ready",
                        "current_joints_deg": actual.tolist(),
                        "target_joints_deg": arm["initial_joints_deg"]})
            while not home_gate.wait(.02):
                if stop.is_set():
                    return
            if stop.is_set():
                return
            hardware.home(stop)
            if control.get("open_grippers_on_start", False):
                hardware.open_gripper(stop)
            actual, state_time = hardware.read_joints()
            grip_actual, grip_time = hardware.read_gripper()
        if execute or not auto_home:
            check_initial_pose(actual, arm, control)
        zero, trigger = hardware.leader.read()
        if trigger is None:
            raise RuntimeError("ID7 trigger is required")
        initial_trigger = trigger_fraction(trigger, arm)
        leader_zero, robot_zero = zero.copy(), actual.copy()
        previous, grip_command, grip_start = actual.copy(), grip_actual, grip_actual
        enforce_rm65_limits(actual, joint_limit_margins(control))
        events.put({"side": side, "ready": True, "robot_zero_deg": actual.tolist(),
                    "configured_initial_joints_deg": arm.get("initial_joints_deg"),
                    "home_required": bool(auto_home and np.max(np.abs(
                        actual - np.asarray(arm["initial_joints_deg"]))) > control.get("home_tolerance_deg", .3)),
                    "leader_zero_ticks": zero.tolist(), "trigger_ticks": trigger,
                    "gripper_actual": grip_actual, "base_info": hardware.base_info,
                    "gripper_open_verified": bool(execute and control.get("open_grippers_on_start", False))})
        if execute and control.get("open_grippers_on_start", False) and follow_gate is None:
            if release_gate is None:
                raise RuntimeError("opening grippers requires the dual-arm trigger release gate")
            while not release_gate.wait(.02):
                if stop.is_set():
                    return
            if stop.is_set():
                return
            events.put({"side": side, "phase": "waiting_trigger_release"})
            hardware.wait_trigger_release(stop)
            events.put({"side": side, "phase": "trigger_released"})
        while not run.wait(0.02):
            if stop.is_set():
                return
        if execute and auto_home and anchor_epoch is None:
            actual, state_time = hardware.read_joints()
            grip_actual, grip_time = hardware.read_gripper()
            zero, trigger = hardware.leader.read()
            initial_trigger = trigger_fraction(trigger, arm)
            leader_zero, robot_zero = zero.copy(), actual.copy()
            previous, grip_command, grip_start = actual.copy(), grip_actual, grip_actual
            events.put({"side": side, "phase": "control_anchored",
                        "robot_zero_deg": actual.tolist(), "leader_zero_ticks": zero.tolist(),
                        "trigger_ticks": trigger, "gripper_actual": grip_actual})
        planner = None
        if high_follow or smoothing:
            from scripts.rm65_high_follow import JointTrajectory
            planner = JointTrajectory(actual, control)
        if high_follow:
            hardware.start_streaming(stop, events, side)
        if smoothing:
            print("RM65_TRAJECTORY " + json.dumps({"side": side, "generator": "ruckig", "hz": control["hz"],
                  "max_velocity_deg_s": control["max_velocity_deg_s"],
                  "max_acceleration_deg_s2": control["max_acceleration_deg_s2"],
                  "max_jerk_deg_s3": control["max_jerk_deg_s3"]}), flush=True)
        next_tick = time.perf_counter()
        last_high_send = None
        next_publish = 0.
        next_state = time.perf_counter()
        next_grip = 0.0
        next_health = time.perf_counter()
        next_grip_feedback = time.perf_counter() + .5 / control["gripper_hz"]
        was_following = False
        clipped_joints = ()
        tracking_history = deque(maxlen=max(2, int(control["hz"] * 3 * 2) + 2))
        previous_command_time = None
        state_read_duration = None
        send_duration = None
        gripper_read_duration = None

        def heartbeat_expired(now):
            # Camera reconnect/encoding may briefly hold the collector's GIL.
            # Paused arms send no commands; retain the 200ms watchdog whenever
            # following is enabled, but allow bounded maintenance while idle.
            paused = follow_gate is not None and not follow_gate.is_set()
            timeout = control["startup_timeout_s"] if paused else control["stale_after_s"]
            return now - heartbeat.value > timeout

        def inspect_tracking(stage):
            now = time.perf_counter()
            check_tracking(
                actual, previous, control, tracking_history,
                side=side, stage=stage, epoch=anchored_epoch,
                feedback_time_s=state_time,
                feedback_age_ms=1000 * (now - state_time),
                compared_command_time_s=previous_command_time,
                compared_command_age_ms=None if previous_command_time is None else
                1000 * (now - previous_command_time),
                cycle_elapsed_ms=1000 * (now - started),
                feedback_query_ms=state_read_duration,
                joint_and_gripper_send_ms=send_duration,
                **getattr(hardware, "last_send_timings", {}),
                gripper_query_ms=gripper_read_duration,
                gripper_command=send_gripper,
                requested_deg=requested.tolist(), clipped_target_deg=target_joints.tolist(),
                next_command_deg=command.tolist(),
                current_command_time_s=command_time,
                clipped_joints=list(clipped_joints))

        while not stop.is_set():
            started = time.perf_counter()
            trace_cycle = None
            if execute and heartbeat_expired(started):
                raise RuntimeError("collector heartbeat expired")
            if execute and home_commands is not None:
                try:
                    home_request = home_commands.get_nowait()
                except queue.Empty:
                    home_request = None
                if home_request is not None:
                    if high_follow:
                        raise RuntimeError("runtime home is only supported in follow/canfd_low mode")
                    if follow_gate is None or follow_gate.is_set():
                        raise RuntimeError("runtime home requires following to be paused")
                    if was_following:
                        hardware.stop()
                    flush_follow_diagnostics("home")
                    was_following = False
                    hardware.home(stop)
                    hardware.open_gripper(stop)
                    actual, state_time = hardware.read_joints()
                    grip_actual, grip_time = hardware.read_gripper()
                    previous = actual.copy()
                    if planner is not None:
                        planner.reset(actual)
                    next_tick = time.perf_counter()
                    grip_command = grip_actual
                    previous_command_time = None
                    tracking_history.clear()
                    next_state = next_health = next_grip = time.perf_counter()
                    next_grip_feedback = time.perf_counter()
                    events.put({"side": side, "phase": "runtime_home_done",
                                "request": home_request, "joints_deg": actual.tolist()})
                    continue
            if anchor_epoch is not None and anchor_epoch.value != anchored_epoch:
                if execute and was_following:
                    hardware.stop()
                    was_following = False
                if timing_samples:
                    diagnostics_started = time.perf_counter()
                    flush_follow_diagnostics("reanchor")
                    started += time.perf_counter() - diagnostics_started
                requested_epoch = anchor_epoch.value
                if high_follow:
                    hardware.refresh_for_anchor(stop)
                    last_high_send = None
                    send_intervals.clear()
                    next_tick = time.perf_counter()
                    started = next_tick
                actual, state_time = hardware.read_joints()
                grip_actual, grip_time = hardware.read_gripper()
                zero, trigger = hardware.leader.read()
                initial_trigger = trigger_fraction(trigger, arm)
                leader_zero, robot_zero = zero.copy(), actual.copy()
                previous, grip_command, grip_start = actual.copy(), grip_actual, grip_actual
                if planner is not None:
                    planner.reset(actual)
                if smoothing:
                    next_tick = time.perf_counter()
                previous_command_time = None
                tracking_history.clear()
                state_read_duration = send_duration = gripper_read_duration = None
                anchored_epoch = requested_epoch
                next_state = started
                next_grip = 0.
                next_grip_feedback = time.perf_counter() + .5 / control["gripper_hz"]
                events.put({"side": side, "phase": "control_anchored", "epoch": anchored_epoch,
                            "robot_zero_deg": actual.tolist(), "leader_zero_ticks": zero.tolist(),
                            "trigger_ticks": trigger, "gripper_actual": grip_actual})
            following = follow_gate is None or (
                follow_gate.is_set() and anchor_epoch is not None
                and anchored_epoch == anchor_epoch.value and anchored_epoch > 0)
            if not following and was_following:
                if execute:
                    hardware.stop()
                was_following = False
                last_high_send = None
                if timing_samples:
                    # The arm has stopped. Keep trace serialization out of the
                    # hardware deadline while still counting the stop call.
                    diagnostics_started = time.perf_counter()
                    flush_follow_diagnostics("pause")
                    started += time.perf_counter() - diagnostics_started
                if high_follow and send_intervals:
                    print("RM65_HIGH_FOLLOW_TIMING " + json.dumps({
                        "side": side, "count": len(send_intervals),
                        "p95_ms": float(np.percentile(send_intervals, 95)),
                        "max_ms": max(send_intervals),
                    }), flush=True)
            timing = {} if timing_samples is not None and following else None
            leader_read_started = time.perf_counter() if timing is not None else None
            if trace_rows is not None and following:
                trace_cycle = {"start_s": started, "leader_read_start_s": leader_read_started,
                               "stage": "leader_read", "timing": timing}
            ticks, trigger = hardware.leader.read()
            if timing is not None:
                leader_read_finished = time.perf_counter()
                timing["leader_read_ms"] = 1000 * (leader_read_finished - leader_read_started)
            if trace_cycle is not None:
                trace_cycle.update(stage="trajectory", leader_ticks=ticks.tolist(), trigger_ticks=int(trigger),
                                   leader_zero_ticks=leader_zero.tolist(), robot_zero_deg=robot_zero.tolist())
            if high_follow:
                # These are nonblocking snapshots, not SDK queries. Do not
                # downsample a second time after the background I/O schedule.
                actual, state_time = hardware.read_joints()
                grip_actual, grip_time = hardware.read_gripper()
            if joint_feedback is not None:
                snapshot = joint_feedback.snapshot()
                if following and snapshot is not None and snapshot[1] > state_time:
                    actual, state_time, query_ms = snapshot
                    if timing is not None:
                        timing["background_joint_query_ms"] = query_ms
            command = actual.copy()
            if following:
                requested = relative_target_degrees(ticks, leader_zero, robot_zero, arm["joint_signs"])
                margins = joint_limit_margins(control)
                target, requested_hold = hold_rm65_target(requested, previous, margins)
                target_joints = target.copy()
                command = planner.step(target) if planner is not None else rate_limit_degrees(
                    target, previous, control["max_step_deg"])
                command, held = hold_rm65_target(command, previous, margins, requested_hold)
                if planner is not None and np.any(held):
                    planner.hold_joints(held, command)
                clipped = tuple(int(i + 1) for i in np.flatnonzero(held))
                if clipped != clipped_joints:
                    events.put({"side": side, "phase": "joint_limit_hold", "joints": clipped,
                                "requested_deg": requested.tolist(), "target_deg": command.tolist()})
                    clipped_joints = clipped
                if smoothing and np.any(np.abs(command - previous) > control["max_step_deg"] + 1e-7):
                    raise RuntimeError("smoothed target exceeded configured per-cycle step")
                enforce_rm65_limits(command, joint_limit_margins(control))
                if trace_cycle is not None:
                    timing["trajectory_ms"] = 1000 * (time.perf_counter() - leader_read_finished)
                    trace_cycle.update(stage="pre_send_checks", requested_deg=requested.tolist(),
                                       target_deg=target_joints.tolist(), command_deg=command.tolist(),
                                       held_joints=list(clipped_joints))
            else:
                clipped_joints = ()
                if planner is not None:
                    planner.reset(actual)
            send_gripper = None
            # Spread TCP requests over different cycles instead of stacking
            # joint feedback, gripper feedback and a gripper command together.
            read_gripper, update_gripper = gripper_io_due(
                started, next_grip_feedback, next_grip, background=high_follow)
            if update_gripper:
                fraction = trigger_fraction(trigger, arm)
                mapping = control.get("gripper_mapping", "relative")
                if mapping == "binary":
                    # Compare in closure space using the configured opening boundary.
                    requested_grip = (
                        arm["robot_gripper_closed"]
                        if fraction > 1 - control.get("gripper_open_threshold", .3)
                        else arm["robot_gripper_open"])
                elif mapping == "absolute":
                    requested_grip = arm["robot_gripper_open"] + fraction * (
                        arm["robot_gripper_closed"] - arm["robot_gripper_open"])
                else:
                    requested_grip = grip_start + (fraction - initial_trigger) * (
                        arm["robot_gripper_closed"] - arm["robot_gripper_open"])
                target = np.clip(
                    requested_grip,
                    min(arm["robot_gripper_closed"], arm["robot_gripper_open"]),
                    max(arm["robot_gripper_closed"], arm["robot_gripper_open"]))
                step = control["gripper_speed_per_s"] / control["gripper_hz"]
                grip_command = float(target if mapping == "binary" else
                                     grip_command + np.clip(target - grip_command, -step, step))
                if following:
                    send_gripper = grip_command
                else:
                    grip_command = grip_actual
                next_grip = started + 1 / control["gripper_hz"]
            if execute and heartbeat_expired(time.perf_counter()):
                raise RuntimeError("collector heartbeat expired during hardware read")
            if time.perf_counter() - started > control["stale_after_s"]:
                raise RuntimeError("hardware cycle exceeded stale timeout")
            if stop.is_set():
                break
            if follow_gate is not None and not follow_gate.is_set():
                following = False
            command_time = None
            state_refreshed_before_send = False
            if execute and following:
                now = time.perf_counter()
                if now - state_time > control["max_state_age_s"] or now - grip_time > control["max_gripper_age_s"]:
                    raise RuntimeError(
                        f"feedback expired before command: joint_age_ms={1000 * (now - state_time):.3f}, "
                        f"gripper_age_ms={1000 * (now - grip_time):.3f}")
                try:
                    inspect_tracking("before_send_cached_feedback")
                except TrackingError as cached_error:
                    if high_follow:
                        # Blocking a high-follow stream for an SDK query would
                        # violate its send deadline. Stop on an unconfirmed excess.
                        raise
                    if trace_cycle is not None:
                        trace_cycle["stage"] = "tracking_recheck"
                    read_started = time.perf_counter()
                    actual, state_time = hardware.read_joints()
                    state_read_duration = 1000 * (time.perf_counter() - read_started)
                    if timing is not None:
                        timing["tracking_recheck_ms"] = state_read_duration
                    state_refreshed_before_send = True
                    inspect_tracking("before_send_fresh_recheck")
                    print("RM65_TRACKING_RECHECK " + json.dumps({
                        "side": side, "epoch": anchored_epoch,
                        "cached_max_error_deg": cached_error.diagnostics["max_error_deg"],
                        "fresh_max_error_deg": float(np.max(np.abs(actual - previous))),
                        "query_ms": state_read_duration, "result": "within_bound",
                    }), flush=True)
                    now = time.perf_counter()
                    if heartbeat_expired(now):
                        raise RuntimeError("collector heartbeat expired during tracking recheck")
                    if now - started > control["stale_after_s"]:
                        raise RuntimeError("hardware cycle exceeded stale timeout during tracking recheck")
                    if now - state_time > control["max_state_age_s"] or now - grip_time > control["max_gripper_age_s"]:
                        raise RuntimeError("feedback expired before command after tracking recheck")
                    if stop.is_set():
                        break
                    if follow_gate is not None and not follow_gate.is_set():
                        following = False
            command_time = time.perf_counter()
            if high_follow and following and last_high_send is not None:
                if command_time - last_high_send >= control["max_send_gap_s"]:
                    raise RuntimeError(
                        f"high-follow send deadline exceeded before write: "
                        f"{1000 * (command_time - last_high_send):.3f} ms")
            if execute and following:
                send_started = time.perf_counter()
                if trace_cycle is not None:
                    trace_cycle.update(stage="send", send_start_s=send_started, gripper_command=send_gripper)
                sent_at = hardware.send(command, send_gripper)
                command_time = float(sent_at) if sent_at is not None else time.perf_counter()
                send_duration = 1000 * (time.perf_counter() - send_started)
                if trace_cycle is not None:
                    trace_cycle.update(stage="post_send_checks", command_time_s=command_time)
                if timing is not None:
                    timing["send_ms"] = send_duration
                    timing.update({name: value for name, value in
                                   getattr(hardware, "last_send_timings", {}).items() if value is not None})
                    if previous_command_time is not None:
                        timing["send_gap_ms"] = 1000 * (command_time - previous_command_time)
                was_following = True
            if high_follow and following:
                if last_high_send is not None:
                    interval = command_time - last_high_send
                    send_intervals.append(1000 * interval)
                    if interval > control["max_send_gap_s"]:
                        raise RuntimeError(
                            f"high-follow send deadline exceeded during write: {1000 * interval:.3f} ms")
                last_high_send = command_time
            if time.perf_counter() - started > control["stale_after_s"]:
                raise RuntimeError("hardware cycle exceeded stale timeout")
            # Keep synchronous telemetry behind the time-critical joint write.
            if read_gripper:
                if trace_cycle is not None:
                    trace_cycle["stage"] = "gripper_query"
                read_started = time.perf_counter()
                grip_actual, grip_time = hardware.read_gripper()
                gripper_read_duration = 1000 * (time.perf_counter() - read_started)
                if timing is not None:
                    timing["gripper_query_ms"] = gripper_read_duration
                next_grip_feedback = started + 1 / control["gripper_hz"]
            if started >= next_health and (
                (not read_gripper and send_gripper is None)
                or started - next_health > control["stale_after_s"]
            ):
                if trace_cycle is not None:
                    trace_cycle["stage"] = "leader_health"
                health_started = time.perf_counter() if timing is not None else None
                hardware.leader.check_health()
                if timing is not None:
                    timing["leader_health_ms"] = 1000 * (time.perf_counter() - health_started)
                next_health = started + 1
            if started >= next_state:
                if not state_refreshed_before_send and (joint_feedback is None or not following):
                    if trace_cycle is not None:
                        trace_cycle["stage"] = "joint_query"
                    read_started = time.perf_counter()
                    actual, state_time = hardware.read_joints()
                    state_read_duration = 1000 * (time.perf_counter() - read_started)
                    if timing is not None:
                        timing["joint_query_ms"] = state_read_duration
                    if execute and following:
                        inspect_tracking("after_read_background_snapshot" if high_follow else
                                         "after_read_fresh_feedback")
                # Advance the fixed schedule, skipping missed slots without catch-up queries.
                state_period = 1 / control["state_hz"]
                next_state += (math.floor((started - next_state) / state_period) + 1) * state_period
            if time.perf_counter() - started > control["stale_after_s"]:
                raise RuntimeError("hardware cycle exceeded stale timeout")
            if not following:
                command = actual.copy()
                grip_command = grip_actual
            previous = command
            previous_command_time = command_time if execute and following else None
            action_grip = hardware.latest_gripper_command[0] if high_follow else grip_command
            action = [*np.deg2rad(command), closed_fraction(
                action_grip, arm["robot_gripper_open"], arm["robot_gripper_closed"])]
            state = [*np.deg2rad(actual), closed_fraction(
                grip_actual, arm["robot_gripper_open"], arm["robot_gripper_closed"])]
            if not high_follow or started >= next_publish:
                offer_latest(output, {"action": action, "state": state,
                                      "command_time": command_time, "state_time": state_time,
                                      "gripper_time": grip_time, "following": following,
                                      "epoch": anchored_epoch})
                publish_period = 1 / control.get("publish_hz", control["hz"])
                if next_publish == 0:
                    next_publish = started + publish_period
                else:
                    next_publish += (
                        math.floor((started - next_publish) / publish_period) + 1) * publish_period
            if timing is not None and following:
                timing["target_to_command_deg"] = float(np.max(np.abs(target_joints - command)))
                timing["command_to_feedback_deg"] = float(np.max(np.abs(command - actual)))
                timing["joint_feedback_age_ms"] = 1000 * (time.perf_counter() - state_time)
                if trace_cycle is not None:
                    trace_cycle.update(stage="completed", joint_feedback_deg=actual.tolist(),
                                       joint_feedback_time_s=state_time, gripper_feedback=grip_actual,
                                       gripper_feedback_time_s=grip_time)
                    trace_rows.append(trace_cycle)
                    trace_count += 1
                finished = time.perf_counter()
                timing["cycle_ms"] = 1000 * (finished - started)
                if trace_cycle is not None:
                    trace_cycle["finish_s"] = finished
                    trace_cycle = None
                timing_samples.append(timing)
            if high_follow or smoothing:
                next_tick += 1 / control["hz"]
                now = time.perf_counter()
                if next_tick < now:
                    next_tick += (math.floor((now - next_tick) * control["hz"]) + 1) / control["hz"]
                stop.wait(max(0., next_tick - time.perf_counter()))
            else:
                stop.wait(max(0, 1 / control["hz"] - (time.perf_counter() - started)))
    except BaseException as exc:
        stop.set()
        failure = {"side": side, "error": f"{type(exc).__name__}: {exc}"}
        fault = failure["error"]
        if trace_cycle is not None:
            trace_cycle["interrupted_s"] = time.perf_counter()
        if "collector heartbeat expired" in str(exc):
            failure["heartbeat_diagnostics"] = {
                **heartbeat_snapshot(heartbeat, time.perf_counter(), collector_stage),
                "active_timeout_ms": 1000 * control["stale_after_s"],
                "following": follow_gate is None or follow_gate.is_set(),
            }
            print("RM65_HEARTBEAT_DIAGNOSTIC " + json.dumps(failure), flush=True)
        if isinstance(exc, TrackingError):
            failure["tracking_diagnostics"] = exc.diagnostics
            print("RM65_TRACKING_DIAGNOSTIC " + json.dumps(failure), flush=True)
        if high_follow:
            failure["send_timing"] = {
                "count": len(send_intervals),
                "max_ms": max(send_intervals) if send_intervals else None,
                "p95_ms": float(np.percentile(send_intervals, 95)) if send_intervals else None}
            print("RM65_HIGH_FOLLOW_FAULT " + json.dumps(failure), flush=True)
        events.put(failure)
    finally:
        if hardware is not None:
            try:
                hardware.close()
            except BaseException as exc:
                stop.set()
                events.put({"side": side, "error": f"cleanup failed: {exc}"})
                fault = fault or f"cleanup failed: {exc}"
        if joint_feedback is not None:
            try:
                joint_feedback.close()
            except Exception as exc:
                stop.set()
                events.put({"side": side, "error": f"joint feedback cleanup failed: {exc}"})
                fault = fault or f"joint feedback cleanup failed: {exc}"
        flush_follow_diagnostics("fault" if fault else "stop")
