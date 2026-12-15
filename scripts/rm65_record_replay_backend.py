"""Isolated RM65 workers for the single-trajectory record/replay tool.

Uses the collection hardware, limits, relative mapping and Ruckig generator.
No changes to the production collector's worker or dataset writer are needed.
"""

from __future__ import annotations

from collections import deque
from contextlib import suppress
import json
import math
import multiprocessing as mp
import queue
import time
import traceback

import numpy as np

from scripts.rm65_dual_backend import SIDES
from scripts.rm65_dual_backend import closed_fraction
from scripts.rm65_dual_backend import hold_rm65_target
from scripts.rm65_dual_backend import joint_limit_margins
from scripts.rm65_dual_backend import trigger_fraction
from scripts.rm65_smooth_follow import SmoothFollowHardware


class CancelledError(RuntimeError):
    pass


class MotionError(RuntimeError):
    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


class WorkerFailureError(RuntimeError):
    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


REPLAY_PATH_LIMIT_DEG = 5.0
REPLAY_MAX_LAG_S = 0.20


def store_fault(slot, message):
    """Latch the first fault before the stop flag, independently of Queue flush."""
    if slot is None:
        return
    encoded = json.dumps(message, ensure_ascii=True, default=repr).encode("ascii")
    if len(encoded) >= len(slot):
        encoded = json.dumps(
            {
                "side": message["side"],
                "error": str(message["error"])[:1024],
                "fault_time": message["fault_time"],
                "stage": message.get("stage"),
                "diagnostics_truncated": True,
            }
        ).encode("ascii")
    with slot.get_lock():
        if not slot.value:
            slot.value = encoded


def read_fault(slot):
    with slot.get_lock():
        value = slot.value
    return json.loads(value) if value else None


class MotionToken:
    """Interrupt native moves as well as streaming loops on lost parent control."""

    def __init__(self, stop, cancel, heartbeat, timeout):
        self.stop, self.cancel, self.heartbeat, self.timeout = stop, cancel, heartbeat, timeout

    def is_set(self):
        if self.stop.is_set() or self.cancel.is_set():
            raise CancelledError("motion cancelled")
        if time.perf_counter() - self.heartbeat.value > self.timeout:
            raise RuntimeError("record/replay parent heartbeat expired")
        return False

    def wait(self, seconds):
        deadline = time.perf_counter() + max(0.0, seconds)
        while True:
            self.is_set()
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return False
            self.stop.wait(min(0.01, remaining))


def move_to(hardware, target, token):
    """Reuse native home planning and arrival checks for replay start alignment."""
    original = hardware.arm
    hardware.arm = {**original, "initial_joints_deg": list(target)}
    try:
        hardware.home(token)
    finally:
        hardware.arm = original


class ArmStream:
    def __init__(self, hardware, control, token, emit):
        self.hardware, self.control, self.token, self.emit = hardware, control, token, emit
        self.arm = hardware.arm
        self.actual, self.state_time = hardware.read_joints()
        self.grip, self.grip_time = hardware.read_gripper()
        self.previous = self.actual.copy()
        self.grip_command = self.grip
        self.command_time = self.state_time
        self.grip_command_time = self.grip_time
        self.command_history = deque([(self.command_time, self.previous.copy())])
        self.replay_context = None
        self.follow_context = None
        self.automatic_context = None
        self.tracking = None
        self.next_state = self.next_grip_read = self.next_grip_send = self.next_health = 0.0

    def comparison_target(self):
        if not getattr(self.hardware, "streaming", False):
            return self.previous
        # A 15 Hz snapshot cannot be compared with a target sent after it was
        # sampled. Keep the same tracking tolerance, using its command time.
        for stamp, command in reversed(self.command_history):
            if stamp <= self.state_time:
                return command
        return self.command_history[0][1]

    def refresh_background(self):
        if getattr(self.hardware, "streaming", False):
            self.actual, self.state_time = self.hardware.read_joints()
            self.grip, self.grip_time = self.hardware.read_gripper()
            self.grip_command, self.grip_command_time = self.hardware.latest_gripper_command

    def diagnostics(self):
        now = time.perf_counter()
        return {
            "actual_joints_deg": self.actual.tolist(),
            "last_command_deg": self.previous.tolist(),
            "state_age_ms": 1000 * (now - self.state_time),
            "gripper_age_ms": 1000 * (now - self.grip_time),
            "tracking": self.tracking,
            "replay": self.replay_context,
            "follow": self.follow_context,
            "automatic": self.automatic_context,
            "send_timings": getattr(self.hardware, "last_send_timings", {}),
        }

    def fail(self, message, **details):
        raise MotionError(message, {**self.diagnostics(), **details})

    def replay_tracking(self):
        reference = self.comparison_target()
        current_error = float(np.max(np.abs(self.actual - reference)))
        candidates = [
            (stamp, q)
            for stamp, q in self.command_history
            if self.state_time - REPLAY_MAX_LAG_S <= stamp <= self.state_time
        ]
        if candidates:
            errors = [float(np.max(np.abs(self.actual - q))) for _, q in candidates]
            best = int(np.argmin(errors))
            path_error = errors[best]
            lag = self.state_time - candidates[best][0]
        else:
            path_error, lag = None, None
        hard_limit = float(self.control["tracking_error_deg"])
        self.tracking = {
            "current_error_deg": current_error,
            "path_error_deg": path_error,
            "matched_lag_s": lag,
            "max_lag_s": REPLAY_MAX_LAG_S,
            "path_limit_deg": REPLAY_PATH_LIMIT_DEG,
            "hard_limit_deg": hard_limit,
        }
        if current_error > hard_limit or path_error is None or path_error > REPLAY_PATH_LIMIT_DEG:
            self.fail(
                f"replay tracking error: current={current_error:.3f} deg (limit {hard_limit:g}), "
                f"recent_path={path_error} deg (limit {REPLAY_PATH_LIMIT_DEG:g}), lag={lag}"
            )

    def check(self, *, replay=False):
        self.token.is_set()
        now = time.perf_counter()
        if now - self.state_time > self.control["max_state_age_s"]:
            self.fail("joint feedback expired before write")
        if now - self.grip_time > self.control["max_gripper_age_s"]:
            self.fail("gripper feedback expired before write")
        if replay and getattr(self.hardware, "streaming", False):
            self.replay_tracking()
            return
        limit = min(5.0, self.control["tracking_error_deg"]) if replay else self.control["tracking_error_deg"]
        if np.max(np.abs(self.actual - self.comparison_target())) > limit:
            self.actual, self.state_time = self.hardware.read_joints()
            if np.max(np.abs(self.actual - self.comparison_target())) > limit:
                self.fail(f"joint tracking error exceeds {limit} deg")
            self.token.is_set()
            if time.perf_counter() - self.grip_time > self.control["max_gripper_age_s"]:
                self.fail("gripper feedback expired during tracking recheck")

    def send(self, command, grip_target, *, replay=False):
        from uarm_rm65.teleop import enforce_rm65_limits

        started = time.perf_counter()
        self.refresh_background()
        command = enforce_rm65_limits(command, joint_limit_margins(self.control))
        if np.max(np.abs(command - self.previous)) > self.control["max_step_deg"] + 1e-7:
            self.fail(
                "joint command exceeds per-cycle step limit",
                next_command_deg=command.tolist(),
                step_deg=float(np.max(np.abs(command - self.previous))),
            )
        self.check(replay=replay)
        now = time.perf_counter()
        send_grip = None
        # Spread gripper telemetry and writes over different control ticks.
        read_grip = not getattr(self.hardware, "streaming", False) and now >= self.next_grip_read
        if not read_grip and now >= self.next_grip_send:
            send_grip = float(grip_target)
            self.next_grip_send = now + 1 / self.control["gripper_hz"]
        self.command_time = self.hardware.send(command, send_grip)
        self.previous = command.copy()
        self.command_history.append((self.command_time, command.copy()))
        while len(self.command_history) > 1 and self.command_history[1][0] < self.command_time - 1.0:
            self.command_history.popleft()
        if getattr(self.hardware, "streaming", False):
            self.grip_command, self.grip_command_time = self.hardware.latest_gripper_command
        elif send_grip is not None:
            self.grip_command = send_grip
            self.grip_command_time = time.perf_counter()
        if read_grip:
            self.grip, self.grip_time = self.hardware.read_gripper()
            self.next_grip_read = now + 1 / self.control["gripper_hz"]
        if not getattr(self.hardware, "streaming", False) and now >= self.next_state:
            self.actual, self.state_time = self.hardware.read_joints()
            period = 1 / self.control["state_hz"]
            self.next_state += (math.floor((now - self.next_state) / period) + 1) * period
        self.refresh_background()
        self.check(replay=replay)
        if time.perf_counter() - started > self.control["stale_after_s"]:
            self.fail("hardware I/O exceeded stale timeout")
        self.sample()

    def sample(self):
        self.emit(
            "sample",
            state_time=self.state_time,
            gripper_time=self.grip_time,
            gripper_command_time=self.grip_command_time,
            command_time=self.command_time,
            control_time=time.perf_counter() if self.automatic_context is not None else self.command_time,
            joints_deg=self.actual.tolist(),
            command_joints_deg=self.previous.tolist(),
            follow=self.follow_context,
            automatic=self.automatic_context,
            tracking=self.tracking,
            replay=self.replay_context,
            gripper_closed=closed_fraction(
                self.grip_command, self.arm["robot_gripper_open"], self.arm["robot_gripper_closed"]
            ),
            gripper_actual_closed=closed_fraction(
                self.grip, self.arm["robot_gripper_open"], self.arm["robot_gripper_closed"]
            ),
        )

    def follow(self):
        from uarm_rm65.teleop import RM65_JOINT_MAX_DEG
        from uarm_rm65.teleop import RM65_JOINT_MIN_DEG
        from uarm_rm65.teleop import rate_limit_degrees
        from uarm_rm65.teleop import relative_target_degrees
        from uarm_rm65.teleop import tick_delta_to_degrees

        from scripts.rm65_high_follow import JointTrajectory

        zero, trigger = self.hardware.leader.read()
        self.hardware.leader.check_health()
        initial_fraction = trigger_fraction(trigger, self.arm)
        start_grip = self.grip
        robot_zero = self.actual.copy()
        margins = joint_limit_margins(self.control)
        lower, upper = RM65_JOINT_MIN_DEG + margins, RM65_JOINT_MAX_DEG - margins
        reported_hold, last_hold_report = (), -math.inf
        planner = JointTrajectory(self.actual, self.control) if self.control.get("trajectory_smoothing") else None

        def tick(_elapsed):
            nonlocal reported_hold, last_hold_report
            now = time.perf_counter()
            ticks, trigger = self.hardware.leader.read()
            if now >= self.next_health:
                self.hardware.leader.check_health()
                self.next_health = now + 1.0
            requested = relative_target_degrees(ticks, zero, robot_zero, self.arm["joint_signs"])
            target, requested_hold = hold_rm65_target(requested, self.previous, margins)
            command = (
                planner.step(target)
                if planner
                else rate_limit_degrees(target, self.previous, self.control["max_step_deg"])
            )
            command, held = hold_rm65_target(command, self.previous, margins, requested_hold)
            if planner is not None and np.any(held):
                planner.hold_joints(held, command)
            held_joints = tuple(int(j) + 1 for j in np.flatnonzero(held))
            self.follow_context = {
                "leader_delta_deg": tick_delta_to_degrees(ticks - zero).tolist(),
                "requested_deg": requested.tolist(),
                "limited_target_deg": target.tolist(),
                "held_joints": list(held_joints),
                "lower_deg": lower.tolist(),
                "upper_deg": upper.tolist(),
            }
            if held_joints != reported_hold and now - last_hold_report >= 0.5:
                self.emit(
                    "joint_limit_hold",
                    joints=list(held_joints),
                    details=[
                        {
                            "joint": j,
                            "requested_deg": float(requested[j - 1]),
                            "command_deg": float(command[j - 1]),
                            "lower_deg": float(lower[j - 1]),
                            "upper_deg": float(upper[j - 1]),
                            "reason": "requested_target" if requested_hold[j - 1] else "planner_output",
                        }
                        for j in held_joints
                    ],
                )
                reported_hold, last_hold_report = held_joints, now
            fraction = trigger_fraction(trigger, self.arm)
            mapping = self.control.get("gripper_mapping", "relative")
            if mapping == "relative":
                target_grip = start_grip + (fraction - initial_fraction) * (
                    self.arm["robot_gripper_closed"] - self.arm["robot_gripper_open"]
                )
            else:
                if mapping == "binary":
                    fraction = float(fraction > 1 - self.control.get("gripper_open_threshold", 0.3))
                target_grip = self.arm["robot_gripper_open"] + fraction * (
                    self.arm["robot_gripper_closed"] - self.arm["robot_gripper_open"]
                )
            low, high = sorted((self.arm["robot_gripper_open"], self.arm["robot_gripper_closed"]))
            target_grip = float(np.clip(target_grip, low, high))
            if mapping != "binary":
                step = self.control["gripper_speed_per_s"] / self.control["gripper_hz"]
                target_grip = float(self.grip_command + np.clip(target_grip - self.grip_command, -step, step))
            self.send(command, target_grip)
            return False

        return tick

    def replay(self, frames, timing):
        stamps = np.array([f["t"] for f in frames["samples"]])
        joints = np.array([f["joints_deg"] for f in frames["samples"]])
        events = frames["gripper_events"]
        event_times = np.array([f["t"] for f in events])
        record_times = np.asarray(timing["record_times"])
        play_times = np.asarray(timing["play_times"])
        duration = timing["duration_s"]
        stable, last_state = 0, None

        def tick(elapsed):
            nonlocal stable, last_state
            # Use the shared nominal send grid. Sub-cycle scheduling jitter must
            # not turn a legal 1.5-degree step into a larger command at 75 deg/s.
            play_t = min(math.floor(elapsed * self.control["hz"] + 0.5) / self.control["hz"], duration)
            t = float(np.interp(play_t, play_times, record_times))
            self.replay_context = {"play_t": play_t, "record_t": t, "duration_s": duration}
            command = np.array([np.interp(t, stamps, joints[:, j]) for j in range(6)])
            index = max(0, int(np.searchsorted(event_times, t, side="right")) - 1)
            fraction = events[index]["closed"]
            grip = self.arm["robot_gripper_open"] + fraction * (
                self.arm["robot_gripper_closed"] - self.arm["robot_gripper_open"]
            )
            self.send(command, grip, replay=True)
            if elapsed >= duration:
                if self.state_time != last_state:
                    last_state = self.state_time
                    arrived = np.max(np.abs(self.actual - command)) <= self.control.get("home_tolerance_deg", 0.3)
                    stable = stable + 1 if arrived else 0
                if stable >= 3:
                    return True
                if elapsed > duration + 5.0:
                    self.fail("replay endpoint did not settle within 5 seconds")
            return False

        return tick


def record_replay_worker(
    side,
    arm,
    control,
    requests,
    output,
    stop,
    cancel,
    go,
    start_time,
    heartbeat,
    hardware_factory=SmoothFollowHardware,
    fault_slot=None,
    follow_factory=None,
):
    hardware = None
    request_id = 0
    operation, stage, stream = "startup", "connect", None

    def emit(kind, **values):
        # Never silently drop measured samples from a recording.
        output.put_nowait({"side": side, "id": request_id, "kind": kind, **values})

    def report_fault(error, details=None):
        message = {
            "side": side,
            "id": request_id,
            "kind": "error",
            "error": str(error),
            "operation": operation,
            "stage": stage,
            "fault_time": time.perf_counter(),
            "diagnostics": details or (stream.diagnostics() if stream is not None else None),
            "traceback": traceback.format_exc(limit=8),
        }
        store_fault(fault_slot, message)
        stop.set()
        with suppress(queue.Full):
            output.put_nowait(message)

    class BackgroundEvents:
        def put(self, message):
            report_fault(message["error"])

    token = MotionToken(stop, cancel, heartbeat, control["stale_after_s"])
    try:
        hardware = hardware_factory(arm, control)
        hardware.connect()
        stage = "prepare_home"
        hardware.prepare_home()
        emit("connected")
        while not stop.is_set():
            if time.perf_counter() - heartbeat.value > control["startup_timeout_s"]:
                raise RuntimeError("idle parent heartbeat expired")
            try:
                request = requests.get(timeout=0.03)
            except queue.Empty:
                continue
            request_id = request["id"]
            cancelled = False
            stream = None
            stopped_snapshot = None
            operation = request["operation"]
            stage = f"prepare_{operation}"
            try:
                token.is_set()
                tick = None
                if operation in ("home", "align"):
                    hardware.prepare_home()
                elif operation in ("follow", "replay"):
                    if hasattr(hardware, "start_streaming"):
                        hardware.start_streaming(
                            stop, BackgroundEvents(), side, follow=operation == "follow" and follow_factory is None
                        )
                    stream = ArmStream(hardware, control, token, emit)
                    tick = (
                        (stream.follow() if follow_factory is None else follow_factory(stream, request))
                        if operation == "follow"
                        else stream.replay(request["frames"], request["timing"])
                    )
                else:
                    raise ValueError(f"unknown operation: {operation}")
                emit("ready")
                stage = f"wait_{operation}"
                while not go.is_set():
                    token.wait(0.01)
                token.wait(max(0.0, start_time.value - time.perf_counter()))
                stage = operation
                if operation == "home":
                    hardware.home(token)
                    hardware.open_gripper(token)
                elif operation == "align":
                    move_to(hardware, request["joints_deg"], token)
                    actual, _ = hardware.read_joints()
                    fraction = request["gripper_closed"]
                    target_grip = arm["robot_gripper_open"] + fraction * (
                        arm["robot_gripper_closed"] - arm["robot_gripper_open"]
                    )
                    token.is_set()
                    hardware.send(actual, target_grip)
                    grip_deadline = time.perf_counter() + control.get("gripper_start_timeout_s", 20.0)
                    stable = 0
                    while True:
                        token.is_set()
                        grip, _ = hardware.read_gripper()
                        hardware.read_joints()  # Check arm error status during gripper alignment.
                        stable = stable + 1 if abs(grip - target_grip) <= 5 else 0
                        if stable >= 3:
                            break
                        if time.perf_counter() >= grip_deadline:
                            raise TimeoutError("replay start gripper did not reach its target")
                        token.wait(1 / control["gripper_hz"])
                else:
                    # The readiness barrier can outlive a cached feedback sample.
                    stream.actual, stream.state_time = hardware.read_joints()
                    stream.grip, stream.grip_time = hardware.read_gripper()
                    stream.previous = stream.actual.copy()
                    stream.command_history.clear()
                    stream.command_history.append((stream.state_time, stream.previous.copy()))
                    if operation == "follow" and follow_factory is None:
                        stream.grip_command = stream.grip
                        stream.grip_command_time = start_time.value
                        tick = stream.follow()
                    next_tick = time.perf_counter()
                    previous_tick = next_tick
                    while True:
                        token.is_set()
                        now = time.perf_counter()
                        if now - previous_tick > control["stale_after_s"]:
                            raise RuntimeError("control cycle exceeded stale timeout")
                        previous_tick = now
                        if tick(max(0.0, now - start_time.value)):
                            break
                        next_tick += 1 / control["hz"]
                        now = time.perf_counter()
                        if next_tick < now:
                            next_tick += (int((now - next_tick) * control["hz"]) + 1) / control["hz"]
                        token.wait(max(0.0, next_tick - time.perf_counter()))
            except CancelledError:
                cancelled = True
            except BaseException as exc:
                # Stop the other arm before potentially slow cleanup/readback.
                report_fault(f"{type(exc).__name__}: {exc}", getattr(exc, "diagnostics", None))
                raise
            finally:
                if getattr(hardware, "streaming", False):
                    stopped_snapshot = hardware.end_streaming()
                else:
                    hardware.stop()
            if stream is not None and operation == "follow":
                if stopped_snapshot is not None:
                    stream.actual, stream.state_time = stopped_snapshot["joints"]
                    stream.grip, stream.grip_time = stopped_snapshot["gripper"]
                    stream.grip_command, stream.grip_command_time = stopped_snapshot["gripper_command"]
                else:
                    stream.actual, stream.state_time = hardware.read_joints()
                    stream.grip, stream.grip_time = hardware.read_gripper()
                stream.sample()
            emit("done", cancelled=cancelled)
    except BaseException as exc:
        report_fault(f"{type(exc).__name__}: {exc}", getattr(exc, "diagnostics", None))
    finally:
        if hardware is not None:
            try:
                hardware.close()
            except BaseException as exc:
                report_fault(f"cleanup failed: {exc}", {"traceback": traceback.format_exc()})


class DualArmBackend:
    """Coordinate both workers with readiness barriers and a common time origin."""

    def __init__(self, raw, hardware_factory=SmoothFollowHardware, *, hardware_factories=None, follow_factories=None):
        self.raw = raw
        ctx = mp.get_context("spawn")
        self.stop, self.cancelled, self.go = ctx.Event(), ctx.Event(), ctx.Event()
        self.start_time = ctx.Value("d", 0.0)
        self.heartbeat = ctx.Value("d", time.perf_counter())
        self.output = ctx.Queue(1024)
        self.requests = {side: ctx.Queue() for side in SIDES}
        self.faults = {side: ctx.Array("c", 65536) for side in SIDES}
        self.processes = {
            side: ctx.Process(
                target=record_replay_worker,
                args=(
                    side,
                    raw[side],
                    raw["control"],
                    self.requests[side],
                    self.output,
                    self.stop,
                    self.cancelled,
                    self.go,
                    self.start_time,
                    self.heartbeat,
                ),
                kwargs={
                    "hardware_factory": (hardware_factories or {}).get(side, hardware_factory),
                    "fault_slot": self.faults[side],
                    "follow_factory": (follow_factories or {}).get(side),
                },
            )
            for side in SIDES
        }
        self.connected, self.ready, self.done = set(), set(), set()
        self.current_id = 0
        self.busy = False
        self.operation = None
        self.stream_samples = {}
        self.stream_started = None
        self.recent_samples = deque(maxlen=max(20, int(raw["control"]["hz"] * 4)))
        self.last_failure = None

    def failure_report(self, error=None):
        faults = [message for slot in self.faults.values() if (message := read_fault(slot)) is not None]
        faults.sort(key=lambda message: message["fault_time"])
        return {
            "operation": self.operation,
            "error": error,
            "faults": faults,
            "latest_samples": self.stream_samples,
            "recent_samples": list(self.recent_samples),
            "process_exitcodes": {side: process.exitcode for side, process in self.processes.items()},
        }

    def worker_failure(self, fallback):
        self.stop.set()
        self.last_failure = self.failure_report(fallback)
        faults = self.last_failure["faults"]
        message = f"{faults[0]['side']} [{faults[0]['stage']}]: {faults[0]['error']}" if faults else fallback
        raise WorkerFailureError(message, self.last_failure)

    def open(self):
        for process in self.processes.values():
            process.start()

    def begin(self, operation, payload=None):
        if self.busy:
            raise RuntimeError("previous dual-arm operation has not stopped")
        self.current_id += 1
        self.busy, self.operation = True, operation
        self.ready.clear()
        self.done.clear()
        self.stream_samples.clear()
        self.recent_samples.clear()
        self.stream_started = None
        self.go.clear()
        self.cancelled.clear()
        self.deadline = time.perf_counter() + self.raw["control"]["startup_timeout_s"]
        self.heartbeat.value = time.perf_counter()
        for side in SIDES:
            self.requests[side].put({"id": self.current_id, "operation": operation, **(payload or {}).get(side, {})})
        self.payload = payload

    def cancel(self):
        self.cancelled.set()
        self.cancel_deadline = time.perf_counter() + 5.0

    def poll(self):
        self.heartbeat.value = time.perf_counter()
        if any(read_fault(slot) is not None for slot in self.faults.values()):
            self.worker_failure("RM65 worker fault")
        result = []
        while True:
            try:
                message = self.output.get_nowait()
            except queue.Empty:
                break
            kind, side = message["kind"], message["side"]
            if kind == "error":
                self.worker_failure(f"{side}: {message['error']}")
            if kind == "connected":
                self.connected.add(side)
                if self.connected == set(SIDES):
                    result.append({"kind": "connected"})
                continue
            if message["id"] != self.current_id:
                continue
            if kind == "ready":
                self.ready.add(side)
                if self.ready == set(SIDES):
                    self.start_time.value = time.perf_counter() + 0.10
                    self.stream_started = self.start_time.value
                    if self.operation in ("home", "align"):
                        self.deadline = (
                            self.start_time.value
                            + self.raw["control"].get("home_timeout_s", 180.0)
                            + self.raw["control"].get("gripper_start_timeout_s", 20.0)
                            + 5.0
                        )
                    elif self.operation == "replay":
                        plan = self.payload[SIDES[0]]
                        self.deadline = self.start_time.value + plan["timing"]["duration_s"] + 6.0
                    else:
                        self.deadline = math.inf
                    self.go.set()
                    result.append({"kind": "started", "start_time": self.start_time.value})
            elif kind == "done":
                self.done.add(side)
                if self.done == set(SIDES):
                    self.busy = False
                    result.append({"kind": "completed"})
            else:
                if kind == "sample":
                    self.stream_samples[side] = message
                    self.recent_samples.append(message)
                result.append(message)
        if self.stop.is_set():
            self.worker_failure("an RM65 worker stopped without a Python fault; both arms are stopping")
        if any(p.pid is not None and not p.is_alive() for p in self.processes.values()):
            self.worker_failure("an RM65 worker exited unexpectedly")
        now = time.perf_counter()
        if self.busy and now > self.deadline:
            raise TimeoutError("dual-arm operation timed out")
        if self.busy and self.cancelled.is_set() and now > self.cancel_deadline:
            raise TimeoutError("both arms did not acknowledge stopping within 5 seconds")
        if (
            self.busy
            and self.operation in ("follow", "replay")
            and self.stream_started is not None
            and not self.cancelled.is_set()
            and now > self.stream_started + self.raw["control"]["stale_after_s"]
        ):
            times = [
                self.stream_samples.get(side, {}).get(
                    "control_time", self.stream_samples.get(side, {}).get("command_time", -float("inf"))
                )
                for side in SIDES
                if side not in self.done
            ]
            if times and now - min(times) > self.raw["control"]["stale_after_s"]:
                raise RuntimeError("an arm's command stream is stale; stopping both arms")
            if len(times) == 2 and max(times) - min(times) > self.raw["control"]["max_pair_skew_s"]:
                raise RuntimeError("dual-arm command skew exceeds configured limit")
        return result

    def close(self):
        self.cancelled.set()
        self.stop.set()
        # Consume telemetry while joining, so multiprocessing queue flush cannot block shutdown.
        deadline = time.perf_counter() + 5.0
        while (
            any(p.pid is not None and p.is_alive() for p in self.processes.values()) and time.perf_counter() < deadline
        ):
            with suppress(queue.Empty):
                self.output.get(timeout=0.02)
            for process in self.processes.values():
                if process.pid is not None:
                    process.join(0.01)
        for side, process in self.processes.items():
            if process.pid is None:
                continue
            if process.is_alive():
                print(f"ERROR: {side} SDK worker unresponsive; controller stop unconfirmed", flush=True)
                process.terminate()
            process.join(1.0)
        for mailbox in [*self.requests.values(), self.output]:
            mailbox.close()
            mailbox.cancel_join_thread()
