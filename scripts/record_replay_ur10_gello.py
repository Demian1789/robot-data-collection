#!/usr/bin/env python3
"""Record and replay one UR10/GELLO trajectory, without cameras or a dataset."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import suppress
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import signal
import sys
import tempfile
import time

import numpy as np
from scipy.spatial.transform import Rotation

DEFAULT_HOME = (
    -0.10549222944716659,
    -0.8441038403223722,
    0.4428036080419342,
    -0.17834359813635614,
    3.0916529051101613,
    -0.34312966955496493,
)
DEFAULT_KEYPAD = "/dev/input/by-id/usb-STMicroelectronics_Keyboard_V71026_48F85F783838-event-kbd"
MAX_SPEED = 0.40
HOME_SPEED = 0.16
HOME_ACCELERATION = 0.32
ALIGN_SPEED = 0.08
ALIGN_ACCELERATION = 0.08
HOME_POSITION_TOLERANCE_M = 0.01
HOME_ROTATION_TOLERANCE_RAD = 0.05
HOME_SETTLE_TIMEOUT_S = 5.0
HOME_MAX_DIP_M = 0.05
REPLAY_POSITION_TOLERANCE_M = 0.002
REPLAY_ROTATION_TOLERANCE_RAD = 0.01
REPLAY_JOINT_TOLERANCE_RAD = 0.01
REPLAY_SETTLE_TIMEOUT_S = 3.0
REPLAY_START_DELAY_S = 10.0
REPLAY_Z_MARGIN_M = 0.001
REPLAY_PERIOD_S = 0.008
REPLAY_SPEED_LIMIT_RAD_S = 0.60
REPLAY_MAX_GAP_S = 0.05
REPLAY_RECOVERY_MAX_GAP_S = 0.5
REPLAY_MAX_LAG_S = 0.30
REPLAY_PATH_POSITION_LIMIT_M = 0.02
REPLAY_PATH_ROTATION_LIMIT_RAD = 0.10
REPLAY_PATH_JOINT_LIMIT_RAD = 0.10


class ReplayTrackingError(RuntimeError):
    """A replay path deviation that stops motion but preserves the controls."""


class HomePlanningError(RuntimeError):
    """A rejected home path; keep the stopped session available for controls."""


class ControlInputUnavailableError(RuntimeError):
    """Stop active motion while allowing keypad reconnection or GELLO recovery."""


@dataclass(frozen=True)
class FollowTarget:
    joint_target_rad: tuple[float, ...]
    gripper_open_fraction: float


@dataclass(frozen=True)
class PathError:
    current_position_m: float
    current_rotation_rad: float
    path_position_m: float
    path_rotation_rad: float
    path_joint_rad: float
    lag_s: float

    @property
    def safe(self):
        return (
            self.path_position_m <= REPLAY_PATH_POSITION_LIMIT_M
            and self.path_rotation_rad <= REPLAY_PATH_ROTATION_LIMIT_RAD
            and self.path_joint_rad <= REPLAY_PATH_JOINT_LIMIT_RAD
        )


class ReplayPathGuard:
    """Separate bounded phase lag from deviation off the recently sent path."""

    def __init__(self):
        self.history = deque()

    def observe(self, now, frame, actual_joints, actual_pose):
        self.history.append((now, frame))
        while self.history[0][0] < now - REPLAY_MAX_LAG_S:
            self.history.popleft()
        poses = np.array([f.tcp_pose for _, f in self.history])
        joints = np.array([f.joints_rad for _, f in self.history])
        position = np.linalg.norm(poses[:, :3] - np.asarray(actual_pose)[:3], axis=1)
        rotation = (
            Rotation.from_rotvec(np.asarray(actual_pose)[3:]).inv() * Rotation.from_rotvec(poses[:, 3:])
        ).magnitude()
        joint = np.max(np.abs(joints - actual_joints), axis=1)
        cost = (position / REPLAY_PATH_POSITION_LIMIT_M) ** 2 + (rotation / REPLAY_PATH_ROTATION_LIMIT_RAD) ** 2
        cost += (joint / REPLAY_PATH_JOINT_LIMIT_RAD) ** 2
        feasible = (
            (position <= REPLAY_PATH_POSITION_LIMIT_M)
            & (rotation <= REPLAY_PATH_ROTATION_LIMIT_RAD)
            & (joint <= REPLAY_PATH_JOINT_LIMIT_RAD)
        )
        index = int(np.argmin(np.where(feasible, cost, np.inf))) if np.any(feasible) else int(np.argmin(cost))
        return PathError(
            float(position[-1]),
            float(rotation[-1]),
            float(position[index]),
            float(rotation[index]),
            float(joint[index]),
            now - self.history[index][0],
        )


@dataclass(frozen=True)
class Frame:
    t: float
    joints_rad: tuple[float, ...]
    gripper_open: float  # Hardware convention: 0=closed, 1=open.
    tcp_pose: tuple[float, ...] | None = None
    command_joints_rad: tuple[float, ...] | None = None
    tcp_offset: tuple[float, ...] | None = None


def validate_frames(frames):
    if len(frames) < 2:
        raise ValueError("trajectory requires at least two frames")
    previous = None
    for frame in frames:
        q = np.asarray(frame.joints_rad, dtype=float)
        if q.shape != (6,) or not np.all(np.isfinite(q)):
            raise ValueError("trajectory joints must contain six finite radians")
        if not math.isfinite(frame.t) or frame.t < 0:
            raise ValueError("trajectory timestamps must be finite and nonnegative")
        if frame.gripper_open not in (0.0, 1.0):
            raise ValueError("trajectory gripper must be binary: 0=closed, 1=open")
        for values in (frame.tcp_pose, frame.command_joints_rad, frame.tcp_offset):
            if values is not None:
                array = np.asarray(values, dtype=float)
                if array.shape != (6,) or not np.all(np.isfinite(array)):
                    raise ValueError("trajectory feedback must contain six finite values")
        if previous is None:
            if frame.t != 0.0:
                raise ValueError("trajectory must start at t=0")
        else:
            dt = frame.t - previous.t
            if dt <= 0:
                raise ValueError("trajectory timestamps must increase strictly")
            speed = np.max(np.abs(q - np.asarray(previous.joints_rad))) / dt
            # Measured joints can briefly move faster than command increments
            # while catching up. The replay timeline applies one global cap.
            limit = MAX_SPEED if frame.tcp_pose is None else 2.0
            if speed > limit + 1e-6:
                raise ValueError("trajectory exceeds the GELLO joint speed limit")
        previous = frame


def load_trajectory(path, home):
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    version = payload.get("schema_version")
    if version not in (1, 2, 3) or payload.get("gripper_convention") != "0=closed,1=open":
        raise ValueError("unsupported trajectory format")
    saved_home = np.asarray(payload["home_tcp_pose"], dtype=float)
    if saved_home.shape != (6,) or not np.allclose(saved_home, home, rtol=0, atol=1e-9):
        raise ValueError("saved trajectory uses a different default TCP pose")
    frames = [
        Frame(
            float(f["t"]),
            tuple(f["joints_rad"]),
            float(f["gripper_open"]),
            tuple(f["tcp_pose"]) if version >= 2 else None,
            tuple(f["command_joints_rad"]) if version >= 2 else None,
            tuple(payload["tcp_offset"]) if version == 3 else None,
        )
        for f in payload["frames"]
    ]
    if version >= 2 and payload.get("trajectory_source") != "measured_joint_and_tcp_feedback":
        raise ValueError("unsupported trajectory feedback source")
    validate_frames(frames)
    return frames


def trajectory_payload(frames, home, control_hz):
    validate_frames(frames)
    if any(f.tcp_pose is None or f.command_joints_rad is None for f in frames):
        raise ValueError("new recordings require measured joint/TCP feedback and command diagnostics")
    return {
        "schema_version": 3 if frames[0].tcp_offset is not None else 2,
        "tcp_offset": frames[0].tcp_offset,
        "home_tcp_pose": list(home),
        "control_hz": control_hz,
        "gripper_convention": "0=closed,1=open",
        "trajectory_source": "measured_joint_and_tcp_feedback",
        "frames": [asdict(frame) for frame in frames],
    }


def save_trajectory(path, frames, home, control_hz):
    payload = trajectory_payload(frames, home, control_hz)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def transition_targets(start, end, period, *, speed=HOME_SPEED, acceleration=HOME_ACCELERATION):
    """Smooth, slow positioning for home and the first replay waypoint."""
    q0, q1 = np.asarray(start.joints_rad), np.asarray(end.joints_rad)
    delta = float(np.max(np.abs(q1 - q0)))
    duration = max(period, 1.5 * delta / speed, math.sqrt(6 * delta / acceleration))
    steps = max(1, math.ceil(duration / period))
    for step in range(1, steps + 1):
        alpha = step / steps
        smooth = alpha * alpha * (3 - 2 * alpha)
        yield Frame(0, tuple(q0 + smooth * (q1 - q0)), end.gripper_open)


class ReplayTimeline:
    """Continuous recorded time; no per-frame settling or duration rounding."""

    def __init__(self, frames):
        validate_frames(frames)
        self.frames = frames
        self.times = np.array([f.t for f in frames])
        self.joints = np.array([f.joints_rad for f in frames])
        peak_speed = float(np.max(np.abs(np.diff(self.joints, axis=0)) / np.diff(self.times)[:, None]))
        self.time_scale = max(1.0, peak_speed / REPLAY_SPEED_LIMIT_RAD_S)
        self.duration = self.times[-1] * self.time_scale

    def sample(self, elapsed):
        if elapsed <= 0:
            return self.frames[0]
        if elapsed >= self.duration:
            return self.frames[-1]
        timestamp = float(np.clip(elapsed / self.time_scale, 0, self.times[-1]))
        index = min(int(np.searchsorted(self.times, timestamp, side="right")) - 1, len(self.frames) - 2)
        left, right = self.frames[index : index + 2]
        alpha = (timestamp - left.t) / (right.t - left.t)
        q = self.joints[index] + alpha * (self.joints[index + 1] - self.joints[index])
        pose = None
        if left.tcp_pose is not None and right.tcp_pose is not None:
            p0, p1 = np.array(left.tcp_pose), np.array(right.tcp_pose)
            r0, r1 = Rotation.from_rotvec(p0[3:]), Rotation.from_rotvec(p1[3:])
            rotation = Rotation.from_rotvec((r1 * r0.inv()).as_rotvec() * alpha) * r0
            pose = tuple(np.r_[p0[:3] + alpha * (p1[:3] - p0[:3]), rotation.as_rotvec()])
        gripper = right.gripper_open if timestamp == right.t else left.gripper_open
        return Frame(timestamp, tuple(q), gripper, pose)


class RecordReplaySession:
    """Single-threaded motion owner; automatic motion never follows live GELLO."""

    def __init__(self, backend, path, home, control_hz, *, monotonic=time.monotonic):
        self.backend = backend
        self.path = path
        self.home = tuple(home)
        self.control_hz = control_hz
        self.period = 1 / control_hz
        self.monotonic = monotonic
        self.saved = load_trajectory(path, home)
        self.pending = []
        self.phase = "idle"
        self.motion = None
        self.after_home = "idle"
        self.started = 0.0
        self.replay_target = None
        self.replay_floor_z = None
        self.home_target = None
        self.home_settle_started = None
        self.replay_timeline = None
        self.replay_started = None
        self.replay_last_update = None
        self.replay_settle_started = None
        self.replay_elapsed = 0.0
        self.replay_last_scaling = 1.0
        self.replay_wait_deadline = None
        self.replay_countdown = None
        self.replay_start_delay_s = REPLAY_START_DELAY_S
        self.last_input_error = None
        self.replay_gap_count = 0
        self.last_gap_notice_s = -math.inf

    def stop_replay(self, reason):
        self.backend.stop()
        self.phase = "replay_failed"
        print(f"复播已停止: {reason}。轨迹已保留; H 重试, D 归位, Q 退出。", flush=True)

    def input_unavailable(self, error):
        message = str(error)
        if self.phase != "input_failed":
            self.backend.stop()
            if self.phase == "recording" and self.pending:
                timestamp = max(self.monotonic() - self.started, self.pending[-1].t + self.period)
                self.pending.append(replace(self.backend.measured(), t=timestamp))
        if self.phase != "input_failed" or message != self.last_input_error:
            print(
                f"输入暂不可用, 自动运动已停止: {message}。已保存轨迹和未保存记录均保留。"
                "等待输入恢复后按 E 保存片段、S 重录、D 归位、H 复播; Ctrl+C 退出。",
                flush=True,
            )
        self.phase = "input_failed"
        self.last_input_error = message
        self.motion = None
        self.replay_wait_deadline = None
        self.replay_countdown = None

    @property
    def step_period(self):
        return REPLAY_PERIOD_S if self.phase == "replaying" else self.period

    def save_allowed(self):
        from scripts.collection_save_guard import can_save_episode

        if not self.pending:
            return False
        recording = self.phase == "recording" and not getattr(self, "current_sealed", False)
        duration = self.monotonic() - self.started if recording else self.pending[-1].t
        return can_save_episode(duration)

    def begin_after_home(self, after):
        self.phase = after
        if after == "recording":
            self.backend.rebase(for_teleop=True)
            self.started = self.monotonic()
            self.pending = [replace(self.backend.measured(), t=0)]
            print("遥操记录中: E 保存, D 丢弃, S 重新录制。", flush=True)
        elif after == "replaying":
            self.backend.rebase()
            self.phase = "aligning"
            self.motion = iter(
                transition_targets(
                    self.backend.current(),
                    self.saved[0],
                    self.period,
                    speed=ALIGN_SPEED,
                    acceleration=ALIGN_ACCELERATION,
                )
            )
            self.replay_settle_started = None
            print("对齐复播起点中...", flush=True)
        else:
            print("已归位: S 开始, H 复播, Q 退出。", flush=True)

    def return_home(self, after="idle"):
        self.replay_wait_deadline = None
        self.replay_countdown = None
        if self.backend.home_stationary(self.home):
            if self.phase not in {"idle", "home_failed"}:
                self.backend.stop()
            self.begin_after_home(after)
            return
        self.backend.stop()
        self.replay_target = None
        try:
            start, target = self.backend.prepare_home(self.home)
        except HomePlanningError as exc:
            self.motion = None
            self.home_target = None
            self.home_settle_started = None
            self.after_home = "idle"
            self.phase = "home_failed"
            print(f"归位路径被拒绝, 未发送归位运动: {exc}。D 重试归位, H 重试并复播, Q 退出。", flush=True)
            return
        self.home_target = target
        self.home_settle_started = None
        self.motion = iter(transition_targets(start, target, self.period))
        self.after_home = after
        self.phase = "homing"
        print(f"归位中, 完成后: {after}", flush=True)

    def tick(self, keys):
        keys = set(keys)
        if "q" in keys:
            return False
        # Drop has priority over other commands in the same input batch.
        if "d" in keys:
            self.pending = []
            self.return_home()
            return True
        if "s" in keys and self.phase != "homing":
            if not self.backend.teleop_ready():
                if self.phase == "recording":
                    raise ControlInputUnavailableError("GELLO 样本超时, 当前记录暂停")
                print("GELLO 尚未恢复, 暂不能开始遥操; 已保存轨迹保留, H 可复播, Q 退出。", flush=True)
                return True
            self.path.unlink(missing_ok=True)
            self.saved = None
            self.pending = []
            self.return_home("recording")
            return True
        if (
            "e" in keys
            and (self.phase == "recording" or (self.phase in {"idle", "home_failed", "input_failed"} and self.pending))
            and self.save_allowed()
        ):
            self.backend.stop()
            elapsed = self.monotonic() - self.started if self.phase == "recording" else 0
            if elapsed > self.pending[-1].t:
                self.pending.append(replace(self.backend.measured(), t=elapsed))
            if len(self.pending) >= 2:
                try:
                    save_trajectory(self.path, self.pending, self.home, self.control_hz)
                except OSError as exc:
                    print(f"保存失败: {exc}; 记录保留在内存, 归位后可按 E 重试。", flush=True)
                else:
                    self.saved = list(self.pending)
                    self.pending = []
                    print(f"已保存 {len(self.saved)} 帧: {self.path}", flush=True)
            self.return_home()
            return True
        if "h" in keys and self.phase in {"idle", "home_failed", "replay_failed", "input_failed"}:
            if self.saved is None:
                print("暂无已保存轨迹, 请先 S 开始、E 保存。", flush=True)
            elif any(frame.tcp_pose is None for frame in self.saved):
                print("旧轨迹只记录了目标指令, 缺少实际反馈。请 S 重新录制后再复播。", flush=True)
            else:
                self.replay_floor_z = min(frame.tcp_pose[2] for frame in self.saved) - REPLAY_Z_MARGIN_M
                self.backend.validate_replay(self.saved, self.replay_floor_z)
                self.return_home("replaying")
            return True

        if self.phase == "recording":
            frame = self.backend.follow()
            elapsed = self.monotonic() - self.started
            # At least one control period per command preserves the executor's
            # speed contract even on a simulator or after a clock resolution tie.
            timestamp = max(elapsed, self.pending[-1].t + self.period)
            self.pending.append(replace(frame, t=timestamp))
        elif self.phase == "replaying":
            now = self.monotonic()
            scaling = self.backend.replay_speed_scaling()
            if self.replay_started is None:
                self.replay_started = now
                self.replay_elapsed = 0.0
                print(f"UR 有效速度缩放: {scaling:.0%}; 复播时钟随控制器缩放推进。", flush=True)
            else:
                dt = now - self.replay_last_update
                allowed_gap = max(REPLAY_MAX_GAP_S, 3 * REPLAY_PERIOD_S / max(self.replay_last_scaling, 0.02))
                allowed_gap = min(allowed_gap, REPLAY_RECOVERY_MAX_GAP_S)
                if dt > REPLAY_RECOVERY_MAX_GAP_S:
                    self.backend.note_replay_gap(dt, allowed_gap, self.replay_elapsed, recoverable=False)
                    self.stop_replay(f"控制流中断 {1000 * dt:.0f}ms, 超过可恢复范围")
                    return True
                if dt > allowed_gap:
                    # A late tick is not elapsed motion time. Re-send exactly
                    # the previously issued target and resume from it on the
                    # next healthy tick. command() still checks actual motion.
                    self.replay_gap_count += 1
                    self.backend.note_replay_gap(dt, allowed_gap, self.replay_elapsed, recoverable=True)
                    if now - self.last_gap_notice_s >= 1:
                        print(
                            f"复播控制间隔 {1000 * dt:.0f}ms, 轨迹时钟暂停本次间隔, "
                            f"保持上一目标后继续; 累计 {self.replay_gap_count} 次。",
                            flush=True,
                        )
                        self.last_gap_notice_s = now
                else:
                    self.replay_elapsed += dt * self.replay_last_scaling
            self.replay_last_update = now
            self.replay_last_scaling = scaling
            elapsed = self.replay_elapsed
            if elapsed + 1e-9 >= self.replay_timeline.duration:
                elapsed = self.replay_timeline.duration
            self.replay_target = self.replay_timeline.sample(elapsed)
            try:
                self.backend.command(self.replay_target, floor_z=self.replay_floor_z, servo_period=REPLAY_PERIOD_S)
            except ReplayTrackingError as exc:
                self.stop_replay(exc)
                return True
            if elapsed >= self.replay_timeline.duration:
                if self.replay_settle_started is None:
                    self.replay_settle_started = now
                if self.backend.replay_reached(self.replay_target):
                    print(
                        f"复播完成: 动作及末端到位共 {self.monotonic() - self.replay_started:.2f}s, "
                        f"记录 {self.saved[-1].t:.2f}s。正在返回默认位姿。",
                        flush=True,
                    )
                    self.return_home()
                elif now - self.replay_settle_started > REPLAY_SETTLE_TIMEOUT_S:
                    raise RuntimeError("replay final pose did not settle within tolerance; stopping")
        elif self.phase == "replay_waiting":
            # Hold the aligned starting pose while continuing to poll controls;
            # this wall-clock delay is separate from the recorded motion clock.
            self.backend.command(self.saved[0], floor_z=self.replay_floor_z)
            remaining = self.replay_wait_deadline - self.monotonic()
            if remaining <= 0:
                self.phase = "replaying"
                self.replay_wait_deadline = None
                self.replay_countdown = None
                print(f"连续复播中: 125Hz, 动作段 {self.replay_timeline.duration:.2f}s; D 中止, Q 退出。", flush=True)
            else:
                countdown = math.ceil(remaining)
                if countdown != self.replay_countdown:
                    self.replay_countdown = countdown
                    print(f"复播倒计时: {countdown}s; D 取消并归位, Q 退出。", flush=True)
        elif self.phase == "aligning":
            target = next(self.motion, None)
            if target is not None:
                self.backend.command(target, floor_z=self.replay_floor_z)
            else:
                self.backend.command(self.saved[0], floor_z=self.replay_floor_z)
                if self.replay_settle_started is None:
                    self.replay_settle_started = self.monotonic()
                if self.backend.replay_reached(self.saved[0]):
                    self.replay_timeline = ReplayTimeline(self.saved)
                    self.replay_started = self.replay_last_update = None
                    self.replay_elapsed = 0.0
                    self.replay_gap_count = 0
                    self.last_gap_notice_s = -math.inf
                    self.replay_settle_started = None
                    self.phase = "replay_waiting"
                    self.replay_wait_deadline = self.monotonic() + self.replay_start_delay_s
                    self.replay_countdown = math.ceil(self.replay_start_delay_s)
                    print(
                        f"起点已到位, 等待 {self.replay_start_delay_s:g}s 后执行记录动作; D 取消并归位, Q 退出。",
                        flush=True,
                    )
                elif self.monotonic() - self.replay_settle_started > REPLAY_SETTLE_TIMEOUT_S:
                    raise RuntimeError("replay start pose did not settle within tolerance; stopping")
        elif self.phase == "homing":
            target = next(self.motion, None)
            if target is not None:
                self.backend.command(target)
            else:
                # The final target has been sent, but the measured robot pose
                # can still lag it. Keep the servo stream alive while settling.
                if self.home_settle_started is None:
                    self.home_settle_started = self.monotonic()
                    print("归位轨迹发送完成, 等待实际位姿到位...", flush=True)
                self.backend.command(self.home_target)
                if not self.backend.home_reached(self.home):
                    if self.monotonic() - self.home_settle_started >= HOME_SETTLE_TIMEOUT_S:
                        self.backend.stop()
                        self.phase = "home_failed"
                        print(
                            "归位等待超时, 已停止自动运动, 已保存轨迹仍保留。"
                            "D 重试归位, H 重试归位并复播, S 重新录制, Q 退出。",
                            flush=True,
                        )
                    return True
                self.backend.stop()
                self.begin_after_home(self.after_home)
        return True


def make_backend(args):
    """Load hardware dependencies only for an explicit --execute invocation."""
    lerobot_src = args.lerobot_root / "src"
    if not (lerobot_src / "lerobot").is_dir():
        raise FileNotFoundError(f"LeRobot checkout not found: {lerobot_src}")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(lerobot_src))
    from lerobot.robots import make_robot_from_config
    from lerobot.robots.ur10_follower.config_ur10_follower import UR10FollowerRobotConfig

    from scripts.ur10_gello_input import SafeUr10GelloTeleop
    from scripts.ur10_gello_input import make_control_reader

    class Backend(SafeUr10GelloTeleop):
        home_floor_z = None
        home_max_dip_m = HOME_MAX_DIP_M
        last_auto_command_s = None
        path_guard = None
        replay_diagnostics = None
        replay_events = None
        diagnostic_path = None
        last_diagnostic_s = -math.inf
        last_tracking_print_s = -math.inf
        leader_was_ready = None

        # The inherited startup ramp follows GELLO and moves the gripper. This
        # program instead owns all startup/home motion through the session.
        def _run_initial_ramp(self, target, gripper_open):
            pass

        def _start_gripper_worker(self, gripper_open):
            super()._start_gripper_worker(self._actual_gripper_open())

        def open(self):
            # Acquire the same exclusive lock used by collection before RTDE
            # connect can replace another process's robot control script.
            self._acquire_control_lock()
            try:
                self.robot.connect()
                super().connect()
            except BaseException:
                self.close()
                raise

        def _acquire_control_lock(self):
            if self._lock_stream is None:
                super()._acquire_control_lock()

        def close(self):
            with suppress(Exception):
                self.disconnect()
            self.flush_replay_diagnostics()
            with suppress(Exception):
                self.robot.disconnect()

        def read_keys(self):
            # Keypad and automatic motion do not require live leader joints.
            # In particular, never call poll(), which also reads GELLO and can
            # raise a hard serial timeout even when merely waiting at home.
            self._check_robot_safety()
            self._raise_gripper_worker_error()
            keys = self.key_reader.poll()
            ready = getattr(self.key_reader, "is_input_ready", None)
            if callable(ready) and not ready():
                raise ControlInputUnavailableError("小键盘断连, 等待自动重连")
            leader_ready = self.teleop_ready()
            if not leader_ready and self.leader_was_ready is not False:
                print("GELLO 样本暂不可用, 等待串口恢复; 按键、归位和已保存轨迹复播仍可用。", flush=True)
            elif leader_ready and self.leader_was_ready is False:
                print("GELLO 输入已恢复; 如有未处理片段, 先 E 保存或 D 丢弃, 再按 S 开始。", flush=True)
            self.leader_was_ready = leader_ready
            return [key.lower() for key in keys]

        def teleop_ready(self):
            return self.is_input_ready()

        def stop(self):
            if self.robot.rtde_control.servoStop(1.0) is False:
                raise RuntimeError("UR10 rejected servoStop")
            self.flush_replay_diagnostics()

        def rebase(self, *, for_teleop=False):
            self.path_guard = ReplayPathGuard()
            self._check_robot_safety()
            actual = self._actual_joints()
            if for_teleop:
                if not self.teleop_ready():
                    raise ControlInputUnavailableError("GELLO 数据未就绪, 无法标定遥操起点")
                reference = actual if self._leader_reference is None else self._leader_reference
                try:
                    leader, _ = self._read_gello_leader(reference)
                except RuntimeError as exc:
                    raise ControlInputUnavailableError(f"GELLO 起点读取失败: {exc}") from exc
                self._set_relative_origins(leader, actual)
            self._last_command = actual
            self._last_gripper_open = self._normalize_gripper_open(self._actual_gripper_open())
            self._last_action_tcp = np.asarray(self.robot.rtde_receive.getActualTCPPose(), dtype=float)

        def replay_speed_scaling(self):
            receiver = self.robot.rtde_receive
            value = float(receiver.getSpeedScaling()) * float(receiver.getTargetSpeedFraction())
            if not math.isfinite(value) or value < 0 or value > 1.001:
                raise RuntimeError(f"invalid UR speed scaling: {value}")
            return min(value, 1.0)

        def flush_replay_diagnostics(self):
            if not (self.replay_diagnostics or self.replay_events) or self.diagnostic_path is None:
                return
            try:
                self.diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
                self.diagnostic_path.write_text(
                    json.dumps(
                        {"samples": self.replay_diagnostics or [], "events": self.replay_events or []},
                        ensure_ascii=False,
                        allow_nan=False,
                    ),
                    encoding="utf-8",
                )
                print(f"复播诊断已保存: {self.diagnostic_path}", flush=True)
            except OSError as exc:
                print(f"复播诊断写入失败: {exc}", flush=True)
            self.replay_diagnostics = []
            self.replay_events = []

        def note_replay_gap(self, gap_s, allowed_s, elapsed_s, *, recoverable):
            if self.replay_events is None:
                self.replay_events = []
            self.replay_events.append(
                {
                    "event": "control_gap",
                    "gap_s": gap_s,
                    "allowed_s": allowed_s,
                    "motion_elapsed_s": elapsed_s,
                    "recoverable": recoverable,
                    "monotonic_s": time.monotonic(),
                }
            )

        def track_replay(self, now, frame, actual, actual_pose):
            if self.path_guard is None:
                self.path_guard = ReplayPathGuard()
            error = self.path_guard.observe(now, frame, actual, actual_pose)
            if now - self.last_diagnostic_s >= 0.04 or not error.safe:
                if self.replay_diagnostics is None:
                    self.replay_diagnostics = []
                self.replay_diagnostics.append(
                    {
                        "recorded_t": frame.t,
                        "monotonic_s": now,
                        "actual_joints": actual.tolist(),
                        "actual_tcp": actual_pose.tolist(),
                        "target_joints": list(frame.joints_rad),
                        "target_tcp": list(frame.tcp_pose),
                        "speed_scaling": self.replay_speed_scaling(),
                        **asdict(error),
                    }
                )
                self.last_diagnostic_s = now
            if now - self.last_tracking_print_s >= 1.0 or not error.safe:
                print(
                    f"复播跟踪 t={frame.t:.2f}s 当刻误差={1000 * error.current_position_m:.1f}mm "
                    f"路径误差={1000 * error.path_position_m:.1f}mm "
                    f"姿态误差={error.path_rotation_rad:.4f}rad 滞后={1000 * error.lag_s:.0f}ms",
                    flush=True,
                )
                self.last_tracking_print_s = now
            if not error.safe:
                raise ReplayTrackingError(
                    f"off recorded path: position={1000 * error.path_position_m:.1f}mm "
                    f"rotation={error.path_rotation_rad:.4f}rad joint={error.path_joint_rad:.4f}rad "
                    f"lag={1000 * error.lag_s:.0f}ms current_error={1000 * error.current_position_m:.1f}mm"
                )

        def home_stationary(self, home):
            velocity = np.asarray(self.robot.rtde_receive.getActualQd(), dtype=float)
            if velocity.shape != (6,) or not np.all(np.isfinite(velocity)):
                raise RuntimeError("invalid actual joint velocity")
            return self.home_reached(home) and float(np.max(np.abs(velocity))) <= 0.01

        def current(self):
            return Frame(0, tuple(self._last_command), self._last_gripper_open)

        def measured(self):
            # All getters must belong to one received RTDE packet. Otherwise
            # q(t) and TCP(t+8ms) can disagree by millimetres during movement.
            receiver = self.robot.rtde_receive
            for _ in range(4):
                before = receiver.getTimestamp()
                joints = self._actual_joints()
                tcp = np.asarray(receiver.getActualTCPPose(), dtype=float)
                if before == receiver.getTimestamp():
                    break
            else:
                raise RuntimeError("could not capture coherent RTDE joint/TCP feedback")
            if tcp.shape != (6,) or not np.all(np.isfinite(tcp)):
                raise RuntimeError("invalid measured TCP feedback")
            offset = None if self._tcp_offset is None else tuple(self._tcp_offset)
            return Frame(0, tuple(joints), self._last_gripper_open, tuple(tcp), tuple(self._last_command), offset)

        def follow(self):
            start = time.perf_counter()
            if not self.teleop_ready():
                raise ControlInputUnavailableError(f"GELLO 遥操样本超时, 已停止跟随 ({self.gello_sample_status()})")
            try:
                target, gripper_open = self._read_gello(self._last_command)
            except RuntimeError as exc:
                raise ControlInputUnavailableError(f"GELLO 遥操读取失败: {exc}") from exc
            got_target = time.perf_counter()
            sample = FollowTarget(tuple(target), gripper_open)
            self.execute_control_sample(self.robot, sample)
            sent = time.perf_counter()
            frame = self.measured()
            done = time.perf_counter()
            if done - start >= 0.080:
                print(
                    f"UR10 slow follow mono_s={done:.3f} "
                    f"gello_target_ms={(got_target - start) * 1000:.1f} "
                    f"control_command_ms={(sent - got_target) * 1000:.1f} "
                    f"rtde_feedback_ms={(done - sent) * 1000:.1f}",
                    flush=True,
                )
            return frame

        def target_pose(self, frame):
            return self._forward_kinematics(np.asarray(frame.joints_rad))

        def validate_replay(self, frames, floor_z):
            if frames[0].tcp_offset is not None:
                actual_offset = np.asarray(self.robot.rtde_control.getTCPOffset(), dtype=float)
                if actual_offset.shape != (6,) or not np.allclose(
                    actual_offset, frames[0].tcp_offset, rtol=0, atol=1e-6
                ):
                    raise RuntimeError("recorded tool offset differs from current tool offset")
            # Old v2 packets were not synchronized. Validate the stationary
            # endpoints only; moving packets cannot prove a calibration error.
            for frame in (frames[0], frames[-1]):
                pose = self.target_pose(frame)
                position, rotation = self.robot._tcp_pose_error(pose, frame.tcp_pose)  # noqa: SLF001
                if position > 0.003 or rotation > 0.02:
                    raise RuntimeError(
                        "stationary recording endpoints disagree with current tool offset/calibration: "
                        f"position={position:.4f}m rotation={rotation:.4f}rad"
                    )
                self._check_workspace(pose)
                if pose[2] < floor_z:
                    raise RuntimeError("replay target is below the recorded TCP envelope")

        def command(self, frame, *, floor_z=None, servo_period=None):
            self._check_robot_safety()
            target = np.asarray(frame.joints_rad, dtype=float)
            actual = self._actual_joints()
            streaming = servo_period is not None
            issued_at = time.monotonic()
            if float(np.max(np.abs(self._last_command - actual))) > self.max_tracking_error_rad:
                raise RuntimeError("UR10 automatic motion tracking error; stopping")
            max_step = self.max_command_step_rad
            if streaming:
                dt = servo_period if self.last_auto_command_s is None else issued_at - self.last_auto_command_s
                max_step = REPLAY_SPEED_LIMIT_RAD_S * max(servo_period, min(dt, REPLAY_MAX_GAP_S))
            if float(np.max(np.abs(target - self._last_command))) > max_step + 1e-6:
                raise RuntimeError("automatic trajectory exceeds the joint speed limit")
            # The 125Hz path uses recorded/interpolated TCP feedback; a remote
            # FK RPC on every tick would block the continuous servo stream.
            pose = np.asarray(frame.tcp_pose) if streaming and frame.tcp_pose is not None else self.target_pose(frame)
            actual_pose = np.asarray(self.robot.rtde_receive.getActualTCPPose(), dtype=float)
            self._check_workspace(pose)
            self._check_workspace(actual_pose)
            guard_z = self.home_floor_z if floor_z is None else floor_z
            if guard_z is not None and (pose[2] < guard_z or actual_pose[2] < guard_z):
                raise RuntimeError("automatic TCP is below recorded minimum Z or home height envelope; stopping")
            if floor_z is not None:
                if streaming and frame.tcp_pose is not None:
                    self.track_replay(issued_at, frame, actual, actual_pose)
                else:
                    position, rotation = self.robot._tcp_pose_error(actual_pose, pose)  # noqa: SLF001
                    if position > REPLAY_PATH_POSITION_LIMIT_M or rotation > REPLAY_PATH_ROTATION_LIMIT_RAD:
                        raise ReplayTrackingError(
                            f"replay alignment deviated: position={1000 * position:.1f}mm rotation={rotation:.4f}rad"
                        )
            accepted = self.robot.rtde_control.servoJ(
                target.tolist(),
                0.1,
                0.1,
                servo_period if streaming else 1 / self.control_hz,
                0.1 if streaming else 0.2,
                300 if streaming else 100,
            )
            if accepted is False:
                raise RuntimeError("UR10 rejected automatic servoJ command")
            self._last_command = target
            self.last_auto_command_s = issued_at
            self._last_action_tcp = pose
            self._send_gripper(frame.gripper_open)
            self._last_gripper_open = frame.gripper_open

        def replay_reached(self, frame):
            actual = self._actual_joints()
            actual_pose = np.asarray(self.robot.rtde_receive.getActualTCPPose(), dtype=float)
            if actual_pose.shape != (6,) or not np.all(np.isfinite(actual_pose)):
                raise RuntimeError("invalid TCP feedback during replay")
            position, rotation = self.robot._tcp_pose_error(actual_pose, self.target_pose(frame))  # noqa: SLF001
            return (
                float(np.max(np.abs(actual - np.asarray(frame.joints_rad)))) <= REPLAY_JOINT_TOLERANCE_RAD
                and position <= REPLAY_POSITION_TOLERANCE_M
                and rotation <= REPLAY_ROTATION_TOLERANCE_RAD
            )

        def prepare_home(self, home):
            self.rebase()
            joints = self.robot.rtde_control.getInverseKinematics(list(home), list(self._last_command))
            q = np.asarray(joints, dtype=float)
            if q.shape != (6,) or not np.all(np.isfinite(q)):
                raise HomePlanningError("no valid IK solution for the default TCP pose")
            start_z = float(self.robot.rtde_receive.getActualTCPPose()[2])
            endpoint_floor_z = min(start_z, float(home[2]))
            floor_z = endpoint_floor_z - self.home_max_dip_m
            minimum_z = math.inf
            # Endpoint height is a geometric heuristic, not measured table
            # clearance. Permit a configurable dip while retaining workspace
            # checks and the same floor during actual execution.
            for alpha in np.linspace(0, 1, 101):
                pose = self._forward_kinematics(self._last_command + alpha * (q - self._last_command))
                try:
                    self._check_workspace(pose)
                except RuntimeError as exc:
                    raise HomePlanningError(f"home path outside configured workspace: {exc}") from exc
                minimum_z = min(minimum_z, float(pose[2]))
            dip_m = max(0.0, endpoint_floor_z - minimum_z)
            summary = (
                f"start_z={start_z:.4f}m home_z={home[2]:.4f}m minimum_z={minimum_z:.4f}m "
                f"dip={1000 * dip_m:.1f}mm allowed={1000 * self.home_max_dip_m:.1f}mm"
            )
            print(f"归位路径预检: {summary}", flush=True)
            if minimum_z < floor_z - 1e-9:
                raise HomePlanningError(f"home joint path dips below allowed height: {summary}")
            self.home_floor_z = floor_z
            return self.current(), Frame(0, tuple(q), 1.0)

        def home_error(self, home):
            actual = np.asarray(self.robot.rtde_receive.getActualTCPPose())
            if actual.shape != (6,) or not np.all(np.isfinite(actual)):
                raise RuntimeError("invalid measured TCP pose after home")
            # Reuse the driver's rotation-vector aware TCP error calculation.
            return self.robot._tcp_pose_error(actual, home)  # noqa: SLF001

        def home_reached(self, home):
            position_error, rotation_error = self.home_error(home)
            return position_error <= HOME_POSITION_TOLERANCE_M and rotation_error <= HOME_ROTATION_TOLERANCE_RAD

    config = UR10FollowerRobotConfig(
        host=args.robot_host,
        gripper_ip=args.gripper_ip,
        cameras={},
        initial_pose=None,
        control_freq=args.control_hz,
        gripper_max_width=100.0,
        gripper_max_force=20.0,
    )
    robot = make_robot_from_config(config)
    robot._action_log_enabled = False  # noqa: SLF001
    center = np.asarray(args.home_tcp_pose[:3])
    backend = Backend(
        robot,
        control_hz=args.control_hz,
        key_reader=make_control_reader(args.controls, None if args.keypad_device == "auto" else args.keypad_device),
        binary_gripper=True,
        joint_mapping_mode="relative_startup_offset",
        workspace_lower_xyz=tuple(center - (0.60, 0.60, 0.30)),
        workspace_upper_xyz=tuple(np.add(center, (0.60, 0.60, 0.40))),
    )
    backend.diagnostic_path = args.trajectory.with_suffix(".replay.json")
    backend.home_max_dip_m = args.home_max_dip_m
    return backend


def run_session(session, *, sleep=time.sleep, monotonic=time.monotonic):
    backend = session.backend
    try:
        backend.open()
        session.return_home()
        while True:
            started = monotonic()
            period = session.step_period
            try:
                if not session.tick(backend.read_keys()):
                    break
            except ControlInputUnavailableError as exc:
                session.input_unavailable(exc)
            sleep(max(0, period - (monotonic() - started)))
    finally:
        backend.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-host", default="192.168.1.50")
    parser.add_argument("--gripper-ip", default="192.168.1.1")
    parser.add_argument("--lerobot-root", type=Path, default=Path("/home/syr/code/lerobot"))
    parser.add_argument("--controls", choices=("keypad", "keyboard"), default="keypad")
    parser.add_argument("--keypad-device", default=DEFAULT_KEYPAD)
    parser.add_argument("--control-hz", type=float, default=25.0)
    parser.add_argument("--trajectory", type=Path, default=Path("captures/ur10-record-replay/latest.json"))
    parser.add_argument("--home-tcp-pose", type=float, nargs=6, default=DEFAULT_HOME, metavar="POSE")
    parser.add_argument(
        "--home-max-dip-m",
        type=float,
        default=HOME_MAX_DIP_M,
        help="Allowed home TCP dip below the lower endpoint height, in metres (default: 0.05).",
    )
    parser.add_argument("--execute", action="store_true", help="Connect hardware; startup immediately returns home.")
    args = parser.parse_args(argv)
    if not math.isfinite(args.control_hz) or args.control_hz < 25:
        parser.error("--control-hz must be finite and at least 25 Hz")
    if not all(math.isfinite(value) for value in args.home_tcp_pose):
        parser.error("--home-tcp-pose must contain finite values")
    if not math.isfinite(args.home_max_dip_m) or args.home_max_dip_m < 0:
        parser.error("--home-max-dip-m must be finite and nonnegative")
    return args


def main(argv=None):
    args = parse_args(argv)
    saved = load_trajectory(args.trajectory, args.home_tcp_pose)
    print(f"轨迹文件: {args.trajectory}; 已保存帧数: {len(saved) if saved else 0}", flush=True)
    if saved and any(frame.tcp_pose is None for frame in saved):
        print("检测到旧版目标指令轨迹: 文件已保留, 请先 S 重新录制、E 保存, 再按 H 复播。", flush=True)
    print(f"默认 TCP 位姿: {list(args.home_tcp_pose)}", flush=True)
    print(f"归位允许下探: {1000 * args.home_max_dip_m:g}mm (工作区限制仍生效)", flush=True)
    print("S 开始/覆盖, E 保存, D 丢弃/中止, H 复播, Q 退出。", flush=True)
    if not args.execute:
        print("预检查完成。添加 --execute 连接硬件, 启动后立即归位。", flush=True)
        return 0

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        backend = make_backend(args)
        session = RecordReplaySession(backend, args.trajectory, args.home_tcp_pose, args.control_hz)
        run_session(session)
    except KeyboardInterrupt:
        print("已停止。未保存的记录已取消。", flush=True)
    finally:
        signal.signal(signal.SIGTERM, previous)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
