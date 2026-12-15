"""Bounded Ruckig targets and isolated I/O for the optional high-follow backend."""

from __future__ import annotations

from contextlib import suppress
import threading
import time

import numpy as np

from scripts.rm65_dual_backend import ArmHardware, checked, make_teleop_config


class JointTrajectory:
    def __init__(self, position, control):
        from ruckig import InputParameter, OutputParameter, Ruckig

        self.period = 1 / control["hz"]
        self.generator = Ruckig(6, self.period)
        self.input = InputParameter(6)
        self.output = OutputParameter(6)
        self.input.max_velocity = list(control["max_velocity_deg_s"])
        self.input.max_acceleration = list(control["max_acceleration_deg_s2"])
        self.input.max_jerk = list(control["max_jerk_deg_s3"])
        self.reset(position)

    def reset(self, position):
        self.generator.reset()
        self.input.current_position = np.asarray(position, dtype=float).tolist()
        self.input.current_velocity = [0.] * 6
        self.input.current_acceleration = [0.] * 6
        self.input.target_position = list(self.input.current_position)
        self.input.target_velocity = [0.] * 6
        self.input.target_acceleration = [0.] * 6

    def step(self, target):
        from ruckig import Result

        target = np.asarray(target, dtype=float)
        if target.shape != (6,) or not np.all(np.isfinite(target)):
            raise ValueError('invalid Ruckig target')
        current = np.asarray(self.input.current_position, dtype=float)
        velocity = np.asarray(self.input.current_velocity, dtype=float)
        acceleration = np.asarray(self.input.current_acceleration, dtype=float)
        # Near a finished trajectory Ruckig may retain ~1e-14 deg position
        # errors and ~1e-11 derivatives. Replanning that zero-duration move
        # can fail time synchronization. Normalize only numerically settled
        # axes; preserve all other axes' position, velocity and acceleration.
        settled = ((np.abs(current-target) <= 1e-9)
                   & (np.abs(velocity) <= 1e-8)
                   & (np.abs(acceleration) <= 1e-7))
        changed = settled & ((current != target) | (velocity != 0.) | (acceleration != 0.))
        if changed.any():
            current[changed] = target[changed]
            velocity[changed] = acceleration[changed] = 0.
            self.input.current_position = current.tolist()
            self.input.current_velocity = velocity.tolist()
            self.input.current_acceleration = acceleration.tolist()
            self.generator.reset()
        self.input.target_position = target.tolist()
        result = self.generator.update(self.input, self.output)
        if result not in (Result.Working, Result.Finished):
            raise RuntimeError(f"Ruckig trajectory failed: {result}")
        position = np.asarray(self.output.new_position, dtype=float)
        if position.shape != (6,) or not np.all(np.isfinite(position)):
            raise RuntimeError("invalid Ruckig trajectory output")
        self.output.pass_to_input(self.input)
        return position

    def hold_joints(self, mask, position):
        """Resynchronize held axes without resetting the other axes' motion."""
        mask = np.asarray(mask, dtype=bool)
        position = np.asarray(position, dtype=float)
        if mask.shape != (6,) or position.shape != (6,) or not np.all(np.isfinite(position)):
            raise ValueError("invalid per-joint trajectory hold")
        current = np.asarray(self.input.current_position, dtype=float)
        velocity = np.asarray(self.input.current_velocity, dtype=float)
        acceleration = np.asarray(self.input.current_acceleration, dtype=float)
        current[mask] = position[mask]
        velocity[mask] = 0.
        acceleration[mask] = 0.
        self.input.current_position = current.tolist()
        self.input.current_velocity = velocity.tolist()
        self.input.current_acceleration = acceleration.tolist()
        self.generator.reset()


class CachedLeader:
    def __init__(self, owner):
        self.owner = owner

    def read(self):
        self.owner.check_background()
        ticks, trigger, stamp = self.owner.latest_leader
        if time.perf_counter() - stamp > self.owner.control["leader_stale_s"]:
            raise RuntimeError("high-follow leader feedback expired")
        return ticks.copy(), trigger

    def check_health(self):
        self.owner.check_background()

    def close(self):
        pass


class HighFollowHardware(ArmHardware):
    """Only the sender thread uses the command handle after startup.

    The feedback SDK handle belongs to the telemetry thread, and the serial
    bus belongs to the input thread. Cached snapshots are immutable tuples,
    replaced atomically under CPython's GIL, with explicit freshness checks.
    """

    def connect(self):
        from uarm_rm65.teleop import RM65Client

        self.streaming = False
        self.sender = None
        self.background_error = None
        self.background_stop = threading.Event()
        self.threads = []
        self.grip_pending = None
        self.grip_generation = 0
        self.grip_hold_requested = False
        self.motion_enabled = False
        super().connect()
        speed = checked(self.robot._robot.rm_get_joint_max_speed(), "Joint speed limits")
        acceleration = checked(self.robot._robot.rm_get_joint_max_acc(), "Joint acceleration limits")
        for name, actual in (("max_velocity_deg_s", speed),
                             ("max_acceleration_deg_s2", acceleration)):
            if len(actual) < 6 or any(
                configured > limit for configured, limit in zip(self.control[name], actual[:6])
            ):
                raise RuntimeError(f"high-follow {name} exceeds controller settings")
        self.sender = RM65Client(make_teleop_config(self.arm, self.control))
        self.stack.callback(self.sender.close)
        self.sender.connect()

    def start_streaming(self, stop, events, side):
        self.global_stop, self.events, self.side = stop, events, side
        self.serial_leader = self.leader
        ticks, trigger = self.serial_leader.read()
        self.latest_leader = (ticks.copy(), trigger, time.perf_counter())
        self.latest_joints = super().read_joints()
        self.latest_gripper = super().read_gripper()
        self.latest_gripper_command = self.latest_gripper
        self.leader = CachedLeader(self)
        self.streaming = True
        for name, target in (("leader", self.input_loop), ("feedback", self.telemetry_loop)):
            thread = threading.Thread(target=target, name=f"rm65-{side}-{name}", daemon=True)
            self.threads.append(thread)
            thread.start()

    def check_background(self):
        if self.background_error is not None:
            raise RuntimeError(f"high-follow background I/O failed: {self.background_error}")

    def fail_background(self, exc):
        self.background_error = f"{type(exc).__name__}: {exc}"
        self.global_stop.set()
        self.background_stop.set()
        self.events.put({"side": self.side, "error": self.background_error})

    def input_loop(self):
        try:
            deadline = time.perf_counter()
            next_health = deadline
            period = 1 / self.control["leader_hz"]
            while not self.background_stop.is_set() and not self.global_stop.is_set():
                ticks, trigger = self.serial_leader.read()
                self.latest_leader = (ticks.copy(), trigger, time.perf_counter())
                if time.perf_counter() >= next_health:
                    self.serial_leader.check_health()
                    next_health = time.perf_counter() + 1
                deadline += period
                if deadline < time.perf_counter():
                    deadline = time.perf_counter() + period
                self.background_stop.wait(max(0., deadline - time.perf_counter()))
        except BaseException as exc:
            self.fail_background(exc)

    def telemetry_loop(self):
        try:
            next_joint = next_grip = time.perf_counter()
            last_grip = None
            while not self.background_stop.is_set() and not self.global_stop.is_set():
                now = time.perf_counter()
                if now >= next_joint:
                    self.latest_joints = ArmHardware.read_joints(self)
                    next_joint += 1 / self.control["state_hz"]
                    if next_joint < time.perf_counter():
                        next_joint = time.perf_counter()
                if now >= next_grip or self.grip_hold_requested:
                    self.latest_gripper = ArmHardware.read_gripper(self)
                    if self.grip_hold_requested:
                        self.robot.command_gripper_position(int(round(self.latest_gripper[0])))
                        self.latest_gripper_command = (self.latest_gripper[0], time.perf_counter())
                        self.grip_hold_requested = False
                        last_grip = None
                    pending = self.grip_pending
                    if (pending is not None and pending[0] == self.grip_generation
                            and self.motion_enabled):
                        target = pending[1]
                        if target != last_grip:
                            self.robot.command_gripper_position(target)
                            self.latest_gripper_command = (float(target), time.perf_counter())
                            last_grip = target
                    next_grip += 1 / self.control["gripper_hz"]
                    if next_grip < time.perf_counter():
                        next_grip = time.perf_counter()
                self.background_stop.wait(max(0., min(next_joint, next_grip) - time.perf_counter()))
        except BaseException as exc:
            self.fail_background(exc)
        finally:
            if self.global_stop.is_set() and self.motion_enabled:
                with suppress(Exception):
                    self.robot.stop()

    def read_joints(self):
        if not getattr(self, "streaming", False):
            return super().read_joints()
        self.check_background()
        joints, stamp = self.latest_joints
        return joints.copy(), stamp

    def read_gripper(self):
        if not getattr(self, "streaming", False):
            return super().read_gripper()
        self.check_background()
        return self.latest_gripper

    def refresh_for_anchor(self, stop):
        requested = time.perf_counter()
        deadline = requested + self.control["startup_timeout_s"]
        while not stop.is_set():
            self.check_background()
            if min(self.latest_joints[1], self.latest_gripper[1],
                   self.latest_leader[2]) >= requested:
                return
            if time.perf_counter() > deadline:
                raise TimeoutError("fresh high-follow anchor feedback timed out")
            stop.wait(.002)
        raise RuntimeError("high-follow reanchoring cancelled")

    def send(self, joints, gripper):
        self.check_background()
        self.started = self.motion_enabled = True
        started = time.perf_counter()
        result = self.sender._robot.rm_movej_canfd(
            np.asarray(joints, dtype=float).tolist(),
            follow=True, trajectory_mode=0, radio=0)
        stamp = time.perf_counter()
        self.last_send_timings = {
            "joint_send_ms": 1000 * (stamp - started), "gripper_send_ms": None}
        if result != 0:
            raise RuntimeError(f"rm_movej_canfd(follow=True) failed: {result}")
        if gripper is not None:
            self.gripper_started = True
            self.grip_pending = (self.grip_generation, int(round(gripper)))
        return stamp

    def stop(self):
        if not getattr(self, "streaming", False):
            return super().stop()
        self.motion_enabled = False
        self.grip_generation += 1
        self.grip_pending = None
        try:
            if self.started:
                self.sender.stop()
        finally:
            if self.gripper_started:
                self.grip_hold_requested = True

    def close(self):
        stop_error = None
        if getattr(self, "streaming", False):
            try:
                self.stop()
            except Exception as exc:
                stop_error = exc
            finally:
                self.background_stop.set()
                for thread in self.threads:
                    thread.join(3)
                if any(thread.is_alive() for thread in self.threads):
                    raise RuntimeError("background I/O did not stop; SDK handles left open")
                # No other thread may touch either SDK handle after this point.
                self.leader = self.serial_leader
                self.streaming = False
        try:
            super().close()
        finally:
            if stop_error is not None:
                raise RuntimeError(f"high-follow command-channel stop failed: {stop_error}")
