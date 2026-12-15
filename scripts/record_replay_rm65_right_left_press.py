#!/usr/bin/env python3
"""Right-arm teleop with an automatic left-arm press after five seconds."""
# Standalone path bootstrap, Chinese operator messages and vendor SDK adapter.
# ruff: noqa: E402, RUF001, SLF001

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import record_replay_rm65_dual as base
from scripts.rm65_dual_backend import check_initial_pose
from scripts.rm65_dual_backend import checked
from scripts.rm65_dual_backend import joint_limit_margins
from scripts.rm65_record_replay_backend import DualArmBackend
from scripts.rm65_smooth_follow import SmoothFollowHardware

DELAY_S = 5.0
DEPTH_M = 0.005
DEFAULT_ROOT = ROOT / "captures/rm65-right-record-left-press"
DEFAULT_TARGET = DEFAULT_ROOT / "left-target.json"
DEFAULT_TRAJECTORY = DEFAULT_ROOT / "latest.json"


def pose_error(actual, expected):
    actual = base.finite_vector(actual, 6, "TCP pose")
    expected = base.finite_vector(expected, 6, "target TCP pose")
    rotation = Rotation.from_euler("xyz", expected[3:]).inv() * Rotation.from_euler("xyz", actual[3:])
    return float(np.linalg.norm(actual[:3] - expected[:3])), float(rotation.magnitude())


def press_pose(pose, axis="base-z", distance=DEPTH_M):
    result = base.finite_vector(pose, 6, "left target pose").copy()
    direction = np.array([0.0, 0.0, -1.0])
    if axis == "tool-z":
        direction = Rotation.from_euler("xyz", result[3:]).apply(direction)
    elif axis != "base-z":
        raise ValueError("press axis must be base-z or tool-z (negative Z)")
    result[:3] += distance * direction
    return result.tolist()


def arm_snapshot(robot):
    state = checked(robot.rm_get_current_arm_state(), "left arm state")
    errors = state.get("err", {})
    codes = errors.get("err")
    if not isinstance(codes, list) or errors.get("err_len") != len(codes) or any(int(code) for code in codes):
        raise RuntimeError(f"invalid/faulted left arm status: {errors}")
    return {
        "joints_deg": base.finite_vector(state["joint"], 6, "left joints").tolist(),
        "pose": base.finite_vector(state["pose"], 6, "left TCP pose").tolist(),
    }


def current_frames(robot):
    return {
        "tool_frame": checked(robot.rm_get_current_tool_frame(), "tool frame"),
        "work_frame": checked(robot.rm_get_current_work_frame(), "work frame"),
    }


def validate_target(target, raw):
    from uarm_rm65.teleop import enforce_rm65_limits

    if target.get("schema_version") != 1 or target.get("kind") != "rm65_left_press_target":
        raise ValueError("unsupported left target file")
    if target.get("hardware") != base.hardware_contract(raw)["arms"]["left"]:
        raise ValueError("left target endpoint/home/calibration differs from config")
    enforce_rm65_limits(
        base.finite_vector(target["joints_deg"], 6, "left target joints"), joint_limit_margins(raw["control"])
    )
    base.finite_vector(target["pose"], 6, "left target TCP")
    for key in ("tool_frame", "work_frame"):
        if not target[key].get("name"):
            raise ValueError(f"{key} name missing")
        base.finite_vector(target[key]["pose"], 6, key)
    # A base frame avoids silently interpreting a work-frame Z as physical down.
    if np.max(np.abs(target["work_frame"]["pose"])) > 1e-6:
        raise ValueError("this program requires the controller's Base work frame; capture the target in Base")
    fraction = float(target["gripper_closed"])
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("invalid left target gripper fraction")
    return target


class LeftPressHardware(SmoothFollowHardware):
    """Automatic left arm: no serial connection or input from the left leader."""

    connect_leader = False

    def prepare_press(self, target, axis):
        from Robotic_Arm.rm_robot_interface import rm_frame_t
        from Robotic_Arm.rm_robot_interface import rm_inverse_kinematics_params_t
        from uarm_rm65.teleop import enforce_rm65_limits

        robot = self.sender._robot
        frames = current_frames(robot)
        if any(frames[key] != target[key] for key in frames):
            raise RuntimeError("left work/tool frame changed since target capture")
        # These configure the local algorithm library, not controller frames.
        for key, method in (("tool_frame", robot.rm_algo_set_toolframe), ("work_frame", robot.rm_algo_set_workframe)):
            frame = target[key]
            method(rm_frame_t(frame_name=frame["name"], pose=tuple(frame["pose"])))
        error = pose_error(robot.rm_algo_forward_kinematics(target["joints_deg"]), target["pose"])
        if error[0] > 0.001 or error[1] > 0.02:
            raise RuntimeError(f"captured TCP differs from current kinematics/tool: {error}")
        previous = np.array(target["joints_deg"])
        # Verify the whole 5 mm straight press, with continuity and soft limits.
        for distance in np.linspace(0.0, DEPTH_M, 11):
            pose = press_pose(target["pose"], axis, float(distance))
            params = rm_inverse_kinematics_params_t(q_in=previous.tolist(), q_pose=pose, flag=1)
            joints = np.asarray(checked(robot.rm_algo_inverse_kinematics(params), "left press IK"))
            enforce_rm65_limits(joints, joint_limit_margins(self.control))
            if np.max(np.abs(joints - previous)) > 2.0:
                raise RuntimeError("left press IK is discontinuous or near a singularity")
            error = pose_error(robot.rm_algo_forward_kinematics(joints.tolist()), pose)
            if error[0] > 0.0005 or error[1] > 0.01:
                raise RuntimeError(f"left press IK verification failed: {error}")
            previous = joints

    def native_move(self, method, target, speed):
        self.check_background()
        self.started = self.motion_enabled = True
        code = getattr(self.sender._robot, method)(list(target), speed, 0, 0, 0)
        if code:
            raise RuntimeError(f"{method} failed: {code}")
        return time.perf_counter()

    def native_state(self):
        planning = self.sender._robot.rm_get_arm_current_trajectory()
        if planning["return_code"]:
            raise RuntimeError(f"left trajectory status failed: {planning}")
        return int(planning["trajectory_type"]), arm_snapshot(self.sender._robot)


class DelayedLeftPress:
    def __init__(self, stream, request):
        self.stream = stream
        self.plan = request["left_press"]
        self.target = self.plan["target"]
        self.destination = press_pose(self.target["pose"], self.plan["axis"])
        self.delay_s = self.plan["delay_s"]
        check_initial_pose(stream.actual, stream.arm, stream.control)
        stream.hardware.prepare_press(self.target, self.plan["axis"])
        self.hold_joints = stream.actual.copy()
        self.phase = "waiting"
        self.deadline = math.inf
        self.next_status = 0.0
        self.stable = 0
        self.set_context(0.0)

    def set_context(self, elapsed):
        self.stream.automatic_context = {
            "phase": self.phase,
            "phase_started_s": elapsed,
            "delay_s": self.delay_s,
            "press_distance_m": DEPTH_M,
            "axis": self.plan["axis"],
            "target_joints_deg": self.target["joints_deg"],
            "target_pose": self.target["pose"],
            "pressed_pose": self.destination,
        }
        self.stream.emit("automatic_phase", **self.stream.automatic_context)

    def feedback(self):
        from uarm_rm65.teleop import enforce_rm65_limits

        stream = self.stream
        stream.token.is_set()
        stream.refresh_background()
        now = time.perf_counter()
        if now - stream.state_time > stream.control["max_state_age_s"]:
            stream.fail("left automatic joint feedback expired")
        if now - stream.grip_time > stream.control["max_gripper_age_s"]:
            stream.fail("left automatic gripper feedback expired")
        enforce_rm65_limits(stream.actual, joint_limit_margins(stream.control))

    def __call__(self, elapsed):
        stream, hardware = self.stream, self.stream.hardware
        self.feedback()
        grip = stream.arm["robot_gripper_open"] + self.target["gripper_closed"] * (
            stream.arm["robot_gripper_closed"] - stream.arm["robot_gripper_open"]
        )
        if self.phase == "waiting":
            if elapsed < self.delay_s:
                stream.send(self.hold_joints, stream.arm["robot_gripper_open"])
                return False
            # No left-arm manual input is read. Switch exclusively to the
            # controller's native planner; do not send follow targets over it.
            stream.token.is_set()
            hardware.native_move("rm_movej", self.target["joints_deg"], self.plan["move_speed"])
            hardware.gripper_started = True
            hardware.grip_pending = (hardware.grip_generation, round(grip))
            self.phase = "approach"
            self.deadline = time.perf_counter() + stream.control.get("home_timeout_s", 180.0)
            self.set_context(elapsed)
        if self.phase in {"approach", "press"}:
            now = time.perf_counter()
            if now > self.deadline:
                stream.fail(f"left {self.phase} timed out")
            if now >= self.next_status:
                planning, state = hardware.native_state()
                if self.phase == "approach":
                    position_error, rotation_error = pose_error(state["pose"], self.target["pose"])
                    arrived = (
                        np.max(np.abs(np.array(state["joints_deg"]) - self.target["joints_deg"])) <= 0.3
                        and position_error <= 0.0005
                        and rotation_error <= 0.01
                    )
                else:
                    position_error, rotation_error = pose_error(state["pose"], self.destination)
                    arrived = position_error <= 0.0005 and rotation_error <= 0.01
                stream.automatic_context = {
                    **stream.automatic_context,
                    "last_tcp_pose": state["pose"],
                    "position_error_m": position_error,
                    "rotation_error_rad": rotation_error,
                }
                self.stable = self.stable + 1 if planning == 0 and arrived else 0
                self.next_status = time.perf_counter() + 0.1
                if self.stable >= 3:
                    self.stable = 0
                    if self.phase == "approach":
                        stream.token.is_set()
                        hardware.native_move("rm_movel", self.destination, self.plan["press_speed"])
                        self.phase = "press"
                        self.deadline = time.perf_counter() + self.plan["press_timeout_s"]
                    else:
                        self.feedback()
                        self.hold_joints = stream.actual.copy()
                        stream.previous = self.hold_joints.copy()
                        stream.command_history.clear()
                        stream.command_history.append((stream.state_time, self.hold_joints.copy()))
                        self.phase = "hold"
                    self.set_context(elapsed)
            stream.refresh_background()
            stream.sample()
        else:
            stream.send(self.hold_joints, grip)
        return False


def left_press_factory(stream, request):
    return DelayedLeftPress(stream, request)


class SpecialSession(base.RecordReplaySession):
    recording_message = "仅右臂遥操、录制中；左臂第 5 秒自动动作；E 保存，D 丢弃，S 重录。"

    def __init__(self, *args, press_plan, **kwargs):
        super().__init__(*args, **kwargs)
        self.press_plan = press_plan

    def follow(self):
        self.phase = "anchoring"
        self.capture = None
        self.backend.begin("follow", {"left": {"left_press": self.press_plan}})
        self.say("仅右臂遥操；左臂保持初始位置，录制开始 5 秒后自动到目标并下压 5 mm。")

    def save(self):
        if self.unsaved is None:
            try:
                self.unsaved = self.capture.finish()
            except (ValueError, OSError):
                return super().save()
            events = self.unsaved["arms"]["left"].get("automatic_events", [])
            self.unsaved["special_task"] = {
                **self.press_plan,
                "kind": "right_teleop_left_delayed_press",
                "left_press_completed": any(e["phase"] == "hold" for e in events),
            }
            if not self.unsaved["special_task"]["left_press_completed"]:
                self.say("左臂按压尚未完成，本条保存已实际执行的片段。")
        return super().save()


def capture_target(raw, path, hardware_factory=LeftPressHardware):
    hardware = hardware_factory(raw["left"], raw["control"])
    with ExitStack() as cleanup:
        cleanup.callback(hardware.close)
        hardware.connect()
        first = arm_snapshot(hardware.robot._robot)
        if hardware.planning_type() != 0:
            raise RuntimeError("left target capture requires an idle arm")
        time.sleep(0.1)
        state = arm_snapshot(hardware.robot._robot)
        if np.max(np.abs(np.array(first["joints_deg"]) - state["joints_deg"])) > 0.05:
            raise RuntimeError("left arm is moving; target was not saved")
        grip, _ = hardware.read_gripper()
        target = {
            "schema_version": 1,
            "kind": "rm65_left_press_target",
            "created_at": datetime.now().astimezone().isoformat(),
            "hardware": base.hardware_contract(raw)["arms"]["left"],
            **state,
            **current_frames(hardware.robot._robot),
            "gripper_closed": (grip - raw["left"]["robot_gripper_open"])
            / (raw["left"]["robot_gripper_closed"] - raw["left"]["robot_gripper_open"]),
        }
        validate_target(target, raw)
        base.atomic_save(path, target)
    print(f"左臂当前目标已保存（只读，无运动）：{path}")
    print(f"TCP [m,rad]：{target['pose']}")
    print(f"采点夹爪闭合比例：{target['gripper_closed']:.3f}（0=张开，1=闭合）")
    return target


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=base.DEFAULT_CONFIG)
    parser.add_argument("--trajectory", type=Path, default=DEFAULT_TRAJECTORY)
    parser.add_argument("--left-target", type=Path, default=DEFAULT_TARGET)
    parser.add_argument(
        "--press-axis",
        choices=("base-z", "tool-z"),
        default="base-z",
        help="negative Z in Base (default) or captured tool coordinates",
    )
    parser.add_argument("--move-speed", type=int, default=5, help="left approach controller speed percent, 1..15")
    parser.add_argument("--press-speed", type=int, default=1, help="left press controller speed percent, 1..5")
    parser.add_argument("--press-timeout-s", type=float, default=45.0)
    parser.add_argument("--replay-speed", type=float, default=1.0)
    parser.add_argument("--controls", choices=("keypad", "keyboard"), default="keypad")
    parser.add_argument("--keypad-device")
    parser.add_argument("--joint-status", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--capture-left-target", action="store_true", help="read/save current left pose; no homing or motion"
    )
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--check-config", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.move_speed <= 15 or not 1 <= args.press_speed <= 5:
        parser.error("move/press speed percent must be within 1..15 / 1..5")
    if not math.isfinite(args.replay_speed) or not 0 < args.replay_speed <= 1:
        parser.error("--replay-speed must be in (0,1]")
    if not math.isfinite(args.press_timeout_s) or args.press_timeout_s <= 0:
        parser.error("--press-timeout-s must be positive and finite")
    return args


def main(argv=None):
    args = parse_args(argv)
    raw = base.load_settings(args.config, no_cameras=True)
    base.validate_settings(raw, execute=True)
    base.configure_imports(raw)
    if raw["control"].get("joint_command_mode") != "follow" or not raw["control"].get("auto_home"):
        raise ValueError("special mode requires follow and automatic home")
    if args.capture_left_target:
        capture_target(raw, args.left_target)
        return 0
    target = validate_target(json.loads(args.left_target.read_text()), raw) if args.left_target.exists() else None
    saved = base.validate_trajectory(json.loads(args.trajectory.read_text()), raw) if args.trajectory.exists() else None
    if args.keypad_device:
        raw["recording"]["keypad_device"] = args.keypad_device
    print("特殊遥操：前 5 秒仅右臂动作；左臂自动到保存位姿，再沿选定 Z− 下移 5 mm 并保持。")
    print(f"左臂目标：{args.left_target}；方向：{args.press_axis}；轨迹：{args.trajectory}")
    if target:
        print(f"原目标 TCP：{target['pose']}；下压终点：{press_pose(target['pose'], args.press_axis)}")
    elif args.execute:
        raise ValueError("left target missing: first run --capture-left-target at the desired left pose")
    else:
        print("左臂目标尚未采集；请先执行 --capture-left-target。")
    if not args.execute:
        print("离线检查完成。目标可达性和按压路径在开始新录制时、自动按压前检查；启动仍按原逻辑归位。")
        return 0
    from scripts.ur10_gello_input import make_control_reader

    plan = {
        "target": target,
        "axis": args.press_axis,
        "delay_s": DELAY_S,
        "depth_m": DEPTH_M,
        "move_speed": args.move_speed,
        "press_speed": args.press_speed,
        "press_timeout_s": args.press_timeout_s,
    }
    keys = make_control_reader(args.controls, raw["recording"]["keypad_device"])
    if hasattr(keys, "log_keypresses"):
        keys.log_keypresses = False
    backend = DualArmBackend(
        raw, hardware_factories={"left": LeftPressHardware}, follow_factories={"left": left_press_factory}
    )
    session = SpecialSession(
        raw, args.trajectory, backend, saved, speed=args.replay_speed, joint_status=args.joint_status, press_plan=plan
    )
    try:
        return base.run_control_session(raw, args, keys, backend, session)
    except Exception as exc:
        base.save_failure_report(args, backend, session, exc)
        raise


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
