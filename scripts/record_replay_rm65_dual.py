#!/usr/bin/env python3
"""Record/replay one dual-RM65 demonstration; offline unless --execute is given."""
# Standalone entry point bootstraps the repository path; messages use Chinese punctuation.
# ruff: noqa: E402, RUF001

from __future__ import annotations

import argparse
from contextlib import ExitStack
from contextlib import suppress
from datetime import datetime
import json
import math
from pathlib import Path
import signal
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.collect_rm65_dual_uarm import configure_imports
from scripts.collect_rm65_dual_uarm import load_settings
from scripts.collection_episode_store import atomic_save as atomic_save
from scripts.rm65_dual_backend import SIDES
from scripts.rm65_dual_backend import claim
from scripts.rm65_dual_backend import joint_limit_margins
from scripts.rm65_dual_backend import validate_settings
from scripts.rm65_record_replay_backend import DualArmBackend

DEFAULT_CONFIG = ROOT / "config/data_collection/rm65-dual-T05-I01-basket-four-cameras.toml"
DEFAULT_TRAJECTORY = ROOT / "captures/rm65-record-replay/latest.json"
START_DELAY_S = 3.0


def hardware_contract(raw):
    return {
        "arm_order": list(SIDES),
        "joint_unit": "deg",
        "gripper": "0=open,1=closed",
        "arms": {
            side: {
                key: raw[side][key]
                for key in (
                    "robot_ip",
                    "robot_port",
                    "joint_signs",
                    "initial_joints_deg",
                    "robot_gripper_open",
                    "robot_gripper_closed",
                    "leader_gripper_open",
                    "leader_gripper_closed",
                )
            }
            for side in SIDES
        },
    }


def finite_vector(values, size, name):
    result = np.asarray(values, dtype=float)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name}: expected {size} finite values")
    return result


def finite_time(value, name):
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


def validate_trajectory(data, raw):
    from uarm_rm65.teleop import enforce_rm65_limits

    if data.get("schema_version") != 1 or data.get("robot_type") != "rm65_dual":
        raise ValueError("not a supported dual-RM65 trajectory")
    if data.get("trajectory_source") != "measured_joint_feedback":
        raise ValueError("replay requires measured joint feedback")
    if data.get("hardware") != hardware_contract(raw):
        raise ValueError("trajectory arm endpoints/home/calibration do not match --config")
    duration = finite_time(data["duration_s"], "duration_s")
    if duration <= 0:
        raise ValueError("trajectory duration must be positive")
    for side in SIDES:
        arm = data["arms"][side]
        samples, events = arm["samples"], arm["gripper_events"]
        if len(samples) < 2 or not events:
            raise ValueError(f"{side}: at least two joint samples and one gripper event required")
        stamps = np.array([finite_time(f["t"], "sample time") for f in samples])
        if np.any(np.diff(stamps) <= 0) or stamps[-1] > duration + 1e-6:
            raise ValueError(f"{side}: joint times must increase within trajectory duration")
        age = raw["control"]["max_state_age_s"]
        if stamps[0] > age or duration - stamps[-1] > age or np.any(np.diff(stamps) > age):
            raise ValueError(f"{side}: measured feedback has gaps exceeding {age} seconds")
        for frame in samples:
            joints = finite_vector(frame["joints_deg"], 6, "measured joints")
            try:
                enforce_rm65_limits(joints, joint_limit_margins(raw["control"]))
            except RuntimeError as exc:
                raise ValueError(f"{side}: {exc}") from exc
            finite_vector(frame["command_joints_deg"], 6, "command joints")
            finite_time(frame["command_t"], "command_t")
            finite_time(frame["gripper_feedback_t"], "gripper_feedback_t")
            grip = float(frame["gripper_actual_closed"])
            if not math.isfinite(grip) or not 0 <= grip <= 1:
                raise ValueError("actual gripper fraction outside [0,1]")
        times = np.array([finite_time(e["t"], "gripper time") for e in events])
        if times[0] != 0 or np.any(np.diff(times) <= 0) or times[-1] > duration + 1e-6:
            raise ValueError(f"{side}: gripper event times must start at zero and increase within duration")
        for event in events:
            fraction = float(event["closed"])
            if not math.isfinite(fraction) or not 0 <= fraction <= 1:
                raise ValueError("gripper fraction outside [0,1]")
    return data


def replay_timing(data, raw, speed):
    """Preserve recorded time except where a local segment exceeds collection limits.

    Use the union of both arms' sample/event times so each interval has linear
    joint motion. Stretch only that interval, using the same time mapping for
    both arms and their grippers. One short feedback interval must not slow an
    entire demonstration.
    """
    step_velocity = raw["control"]["max_step_deg"] * raw["control"]["hz"]
    cap = np.minimum(raw["control"].get("max_velocity_deg_s", [step_velocity] * 6), step_velocity)
    stamps = np.unique(
        [0.0, data["duration_s"]]
        + [frame["t"] for side in SIDES for frame in data["arms"][side]["samples"]]
        + [event["t"] for side in SIDES for event in data["arms"][side]["gripper_events"]]
    )
    required = np.zeros(len(stamps) - 1)
    for side in SIDES:
        frames = data["arms"][side]["samples"]
        times = np.array([f["t"] for f in frames])
        joints = np.array([f["joints_deg"] for f in frames])
        interpolated = np.column_stack([np.interp(stamps, times, joints[:, j]) for j in range(6)])
        required = np.maximum(required, np.max(np.abs(np.diff(interpolated, axis=0)) / cap, axis=1))
    intervals = np.diff(stamps)
    durations = np.maximum(intervals, required) / speed
    playback = np.r_[0.0, np.cumsum(durations)]
    if not np.all(np.isfinite(playback)):
        raise ValueError("nonfinite replay timing")
    return {
        "record_times": stamps.tolist(),
        "play_times": playback.tolist(),
        "duration_s": float(playback[-1]),
        "limited_segments": int(np.count_nonzero(required > intervals + 1e-12)),
    }


class Capture:
    def __init__(self, raw, start):
        self.raw, self.start = raw, start
        self.samples = {side: [] for side in SIDES}
        self.events = {side: [] for side in SIDES}
        self.commands = {side: [] for side in SIDES}
        self.automatic_events = {side: [] for side in SIDES}
        self.last_state = dict.fromkeys(SIDES, -math.inf)

    def add(self, message):
        side = message["side"]
        t = message["state_time"] - self.start
        command_t = message["command_time"] - self.start
        grip_command_t = message["gripper_command_time"] - self.start
        fraction = message["gripper_closed"]
        automatic = message.get("automatic")
        events = self.automatic_events[side]
        if automatic and (not events or automatic["phase"] != events[-1]["phase"]):
            events.append(dict(automatic))
        commands = self.commands[side]
        if command_t >= 0 and (not commands or command_t > commands[-1]["t"]):
            command = {"t": command_t, "joints_deg": message["command_joints_deg"]}
            if message.get("follow") is not None:
                command["follow"] = message["follow"]
            commands.append(command)
        if t >= 0 or grip_command_t >= 0:
            events = self.events[side]
            if not events:
                events.append({"t": 0.0, "closed": fraction})
            elif fraction != events[-1]["closed"]:
                if grip_command_t <= events[-1]["t"]:
                    raise ValueError("non-monotonic gripper command times")
                events.append({"t": grip_command_t, "closed": fraction})
        if t >= 0 and message["state_time"] > self.last_state[side]:
            self.samples[side].append(
                {
                    "t": t,
                    "joints_deg": message["joints_deg"],
                    "command_t": max(0.0, command_t),
                    "command_joints_deg": message["command_joints_deg"],
                    "gripper_feedback_t": max(0.0, message["gripper_time"] - self.start),
                    "gripper_actual_closed": message["gripper_actual_closed"],
                }
            )
            self.last_state[side] = message["state_time"]

    def finish(self):
        if any(len(self.samples[side]) < 2 or not self.events[side] for side in SIDES):
            raise ValueError("recording too short: both arms need at least two measured feedback samples")
        duration = max(max(self.samples[s][-1]["t"], self.events[s][-1]["t"]) for s in SIDES)
        data = {
            "schema_version": 1,
            "robot_type": "rm65_dual",
            "created_at": datetime.now().astimezone().isoformat(),
            "trajectory_source": "measured_joint_feedback",
            "hardware": hardware_contract(self.raw),
            "control": self.raw["control"],
            "duration_s": duration,
            "timestamp_reference": "shared host perf_counter; independent actual feedback times per arm",
            "arms": {
                s: {
                    "samples": self.samples[s],
                    "gripper_events": self.events[s],
                    "commands": self.commands[s],
                    "command_timing": command_timing(self.commands[s], self.raw["control"]["hz"]),
                    **({"automatic_events": self.automatic_events[s]} if self.automatic_events[s] else {}),
                }
                for s in SIDES
            },
        }
        return validate_trajectory(data, self.raw)


def command_timing(commands, hz):
    intervals_ms = np.diff([frame["t"] for frame in commands]) * 1000
    if not len(intervals_ms):
        return {"count": len(commands)}
    return {
        "count": len(commands),
        "nominal_ms": 1000 / hz,
        "mean_ms": float(np.mean(intervals_ms)),
        "p95_ms": float(np.quantile(intervals_ms, 0.95)),
        "max_ms": float(np.max(intervals_ms)),
        "overruns": int(np.count_nonzero(intervals_ms > 1500 / hz)),
    }


class RecordReplaySession:
    recording_message = "双臂遥操、录制中；E 保存，D 丢弃，S 重录。"

    def __init__(self, raw, path, backend, saved=None, *, speed=1.0, joint_status=False, monotonic=time.perf_counter):
        self.raw, self.path, self.backend, self.saved = raw, path, backend, saved
        self.speed, self.monotonic = speed, monotonic
        self.phase = "connecting"
        self.capture = self.unsaved = None
        self.after_home = "idle"
        self.stop_action = None
        self.quit = False
        self.started = 0.0
        self.last_countdown = None
        self.joint_status = joint_status
        self.last_joint_status = dict.fromkeys(SIDES, -math.inf)

    def say(self, text):
        print(f"[{self.phase}] {text}", flush=True)

    def show_joint_status(self, message):
        context, side = message.get("follow"), message["side"]
        now = self.monotonic()
        if not self.joint_status or not context or now - self.last_joint_status[side] < 1.0:
            return
        self.last_joint_status[side] = now
        parts = []
        for j in (3, 4):
            i = j - 1
            held = "限位保持" if j in context["held_joints"] else "未限位"
            parts.append(
                f"J{j} 主臂Δ={context['leader_delta_deg'][i]:+.2f}° "
                f"请求={context['requested_deg'][i]:.2f}° "
                f"指令={message['command_joints_deg'][i]:.2f}° "
                f"实际={message['joints_deg'][i]:.2f}° {held}"
            )
        self.say(f"{side}：" + "；".join(parts))

    def show_joint_limit(self, message):
        if not message["joints"]:
            self.say(f"{message['side']} 关节限位保持已解除。")
        for item in message["details"]:
            self.say(
                f"{message['side']} J{item['joint']} 限位保持："
                f"请求 {item['requested_deg']:.2f}°，指令保持 {item['command_deg']:.2f}°，"
                f"软件范围 [{item['lower_deg']:.2f}, {item['upper_deg']:.2f}]°，"
                f"来源 {item['reason']}。"
            )

    def home(self, after="idle"):
        self.after_home, self.phase = after, "homing"
        self.backend.begin("home")
        self.say("两臂归位并打开夹爪；完成后等待下一步。")

    def follow(self):
        self.phase = "anchoring"
        self.capture = None
        self.backend.begin("follow")
        self.say("重新标定双臂相对起点，等待两臂就绪。")

    def align(self):
        validate_trajectory(self.saved, self.raw)
        self.phase = "aligning"
        self.backend.begin(
            "align",
            {
                side: {
                    "joints_deg": self.saved["arms"][side]["samples"][0]["joints_deg"],
                    "gripper_closed": self.saved["arms"][side]["gripper_events"][0]["closed"],
                }
                for side in SIDES
            },
        )
        self.say("两臂对齐已保存轨迹起点。")

    def replay(self):
        self.phase = "replaying"
        timing = replay_timing(self.saved, self.raw, self.speed)
        self.backend.begin(
            "replay",
            {side: {"frames": self.saved["arms"][side], "timing": timing} for side in SIDES},
        )
        self.say(
            f"双臂同步复播；记录 {self.saved['duration_s']:.2f} 秒，计划动作 {timing['duration_s']:.2f} 秒，"
            f"局部限速 {timing['limited_segments']} 段，速度设置 {self.speed:g}。"
        )

    def save(self):
        try:
            if self.unsaved is None:
                self.unsaved = self.capture.finish()
            atomic_save(self.path, self.unsaved)
        except (OSError, ValueError) as exc:
            self.phase = "save_failed"
            self.say(f"保存失败：{exc}。记录保留在内存；E 重试，D 丢弃并归位，Q 退出。")
            return
        self.saved = self.unsaved
        self.capture = self.unsaved = None
        self.say(f"已保存 {self.path}，时长 {self.saved['duration_s']:.2f} 秒。")
        for side in SIDES:
            timing = self.saved["arms"][side].get("command_timing", {})
            if timing.get("count", 0) > 1:
                self.say(
                    f"{side} 指令间隔：平均 {timing['mean_ms']:.1f} ms，"
                    f"P95 {timing['p95_ms']:.1f} ms，最大 {timing['max_ms']:.1f} ms。"
                )
        self.home()

    def completed(self):
        if self.stop_action is not None:
            action, self.stop_action = self.stop_action, None
            if action == "save":
                self.save()
            else:
                self.capture = self.unsaved = None
                self.home("follow" if action == "restart" else "idle")
        elif self.phase == "homing":
            after = self.after_home
            self.after_home = "idle"
            if after == "follow":
                self.follow()
            elif after == "align":
                self.align()
            else:
                self.phase = "idle"
                self.say("S 录制；H 复播最近保存轨迹；Q 退出。")
        elif self.phase == "aligning":
            self.phase = "replay_waiting"
            self.replay_at = self.monotonic() + START_DELAY_S
            self.last_countdown = None
            self.say(f"起点到位，等待 {START_DELAY_S:g} 秒后复播；D 取消，Q 退出。")
        elif self.phase == "replaying":
            self.say("两臂复播终点已到位。")
            self.home()

    def key(self, key):
        if key == "q":
            self.quit = True
            self.backend.cancel()
            return
        if key not in {"s", "e", "d", "h"}:
            return
        if self.phase in {"connecting", "homing", "stopping", "anchoring"}:
            if key == "d" and self.phase == "anchoring":
                self.stop_action, self.phase = "discard", "stopping"
                self.backend.cancel()
            elif key == "d" and self.phase == "homing":
                self.after_home = "idle"
                self.say("已取消归位后的后续动作，继续归位。")
            else:
                self.say("等待两臂完成当前操作；Q 可退出。")
            return
        if self.phase == "save_failed":
            if key == "e":
                self.save()
            elif key == "d":
                self.capture = self.unsaved = None
                self.home()
            else:
                self.say("未保存记录仍在内存；请先 E 重试或 D 丢弃。")
            return
        if self.phase == "recording":
            if key == "h":
                self.say("请先 E 保存或 D 丢弃当前录制。")
                return
            if key == "e":
                from scripts.collection_save_guard import can_save_episode

                if not can_save_episode(max(0.0, self.monotonic() - self.started), notify=self.say):
                    return
            self.stop_action = {"e": "save", "d": "discard", "s": "restart"}[key]
            self.phase = "stopping"
            self.backend.cancel()
            return
        if self.phase in {"aligning", "replaying", "replay_waiting"}:
            if key in {"e", "h"}:
                return
            if self.backend.busy:
                self.stop_action = "restart" if key == "s" else "discard"
                self.phase = "stopping"
                self.backend.cancel()
            else:
                self.home("follow" if key == "s" else "idle")
            return
        if key == "s":
            self.home("follow")
        elif key == "d":
            self.home()
        elif key == "h":
            if self.saved is None:
                self.say("还没有成功保存的轨迹，请先 S 录制、E 保存。")
            else:
                self.home("align")

    def record_started(self, start_time):
        self.started = start_time
        self.capture = Capture(self.raw, self.started)
        self.phase = "recording"
        self.say(self.recording_message)

    def tick(self, keys):
        # Deliver cancellation before draining or processing telemetry.
        for key in keys:
            self.key(key.lower())
            if self.quit:
                return
        for message in self.backend.poll():
            if message["kind"] == "connected":
                self.home()
            elif message["kind"] == "started" and self.phase == "anchoring":
                self.record_started(message["start_time"])
            elif message["kind"] == "sample" and self.capture is not None:
                self.capture.add(message)
                self.show_joint_status(message)
            elif message["kind"] == "joint_limit_hold":
                self.show_joint_limit(message)
            elif message["kind"] == "automatic_phase":
                phase = {
                    "waiting": "等待第 5 秒",
                    "approach": "到保存的左臂目标",
                    "press": "下压 5 mm",
                    "hold": "按压到位，保持",
                }.get(message["phase"], message["phase"])
                self.say(f"{message['side']} 自动动作：{phase}。")
            elif message["kind"] == "completed":
                self.completed()
        if self.phase == "replay_waiting":
            remaining = max(0, math.ceil(self.replay_at - self.monotonic()))
            if remaining != self.last_countdown:
                self.last_countdown = remaining
                self.say(f"复播倒计时 {remaining} 秒。")
            if self.monotonic() >= self.replay_at:
                self.replay()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--trajectory", type=Path, default=DEFAULT_TRAJECTORY)
    parser.add_argument("--controls", choices=("keypad", "keyboard"), default="keypad")
    parser.add_argument("--keypad-device", help="override config keypad device, or auto")
    parser.add_argument(
        "--joint-status",
        action="store_true",
        help="show both arms' J3/J4 input, target, command and feedback once a second",
    )
    parser.add_argument("--replay-speed", type=float, default=1.0, help="0 < speed <= 1; both arms slow down together")
    parser.add_argument("--execute", action="store_true", help="connect hardware; home immediately, then wait for S/H")
    parser.add_argument(
        "--check-config", action="store_true", help="offline check (also the default without --execute)"
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.replay_speed) or not 0 < args.replay_speed <= 1:
        parser.error("--replay-speed must be in (0,1]")
    if args.execute and args.check_config:
        parser.error("--execute and --check-config are mutually exclusive")
    return args


def run_control_session(raw, args, keys, backend, session):
    with ExitStack() as cleanup:
        claim(cleanup, str(args.trajectory.resolve()))
        cleanup.callback(keys.disconnect)
        keys.connect()
        for signum in (signal.SIGINT, signal.SIGTERM):
            old = signal.signal(signum, lambda _sig, _frame: setattr(session, "quit", True))
            cleanup.callback(signal.signal, signum, old)
        cleanup.callback(backend.close)
        # Neither arm moves until both pass the readiness barrier.
        backend.open()
        deadline = time.perf_counter() + raw["control"]["startup_timeout_s"]
        while not session.quit:
            session.tick(keys.poll())
            if session.phase == "connecting" and time.perf_counter() >= deadline:
                raise TimeoutError("dual-arm hardware connection timed out")
            time.sleep(0.01)
    return 0


def save_failure_report(args, backend, session, error):
    report = backend.failure_report(str(error))
    report.update(
        created_at=datetime.now().astimezone().isoformat(),
        phase=session.phase,
        trajectory=str(args.trajectory.resolve()),
        control=backend.raw["control"],
    )
    path = args.trajectory.with_suffix(".replay.json")
    try:
        atomic_save(path, report)
    except (OSError, ValueError) as exc:
        print(f"故障诊断写入失败：{exc}", file=sys.stderr)
    else:
        print(f"故障诊断已保存：{path}", file=sys.stderr)


def main(argv=None):
    args = parse_args(argv)
    raw = load_settings(args.config, no_cameras=True)
    validate_settings(raw, execute=True)
    if raw["control"].get("joint_command_mode", "follow") != "follow" or not raw["control"].get("auto_home"):
        raise ValueError("record/replay requires follow mode and configured automatic home")
    configure_imports(raw)
    from uarm_rm65.teleop import enforce_rm65_limits

    for side in SIDES:
        enforce_rm65_limits(raw[side]["initial_joints_deg"], joint_limit_margins(raw["control"]))
    if args.keypad_device:
        raw["recording"]["keypad_device"] = args.keypad_device
    saved = validate_trajectory(json.loads(args.trajectory.read_text()), raw) if args.trajectory.exists() else None
    print(
        f"M65/RM65 双臂：{raw['control']['hz']:g} Hz 遥操，{raw['control']['state_hz']:g} Hz 关节反馈；无相机、无 LeRobot 写入。"
    )
    print(f"关节发送与输入/反馈通信分离；Ruckig 平滑：{raw['control'].get('trajectory_smoothing', False)}。")
    for side in SIDES:
        print(f"{side}: {raw[side]['robot_ip']}:{raw[side]['robot_port']}; home(deg)={raw[side]['initial_joints_deg']}")
    print(f"轨迹文件：{args.trajectory}" + (f"，已保存 {saved['duration_s']:.2f} 秒" if saved else "，尚无记录"))
    if saved is not None:
        timing = replay_timing(saved, raw, args.replay_speed)
        print(f"复播计划动作 {timing['duration_s']:.2f} 秒；局部限速 {timing['limited_segments']} 段。")
    if not args.execute:
        print("离线预检查通过；添加 --execute 后启动双臂归位。")
        return 0
    from scripts.ur10_gello_input import make_control_reader

    keys = make_control_reader(args.controls, raw["recording"]["keypad_device"])
    if hasattr(keys, "log_keypresses"):
        keys.log_keypresses = False
    backend = DualArmBackend(raw)
    session = RecordReplaySession(
        raw, args.trajectory, backend, saved, speed=args.replay_speed, joint_status=args.joint_status
    )
    try:
        return run_control_session(raw, args, keys, backend, session)
    except Exception as exc:
        # run_control_session has stopped/joined both workers before disk I/O.
        save_failure_report(args, backend, session, exc)
        raise


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
