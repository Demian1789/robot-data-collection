"""Keep ordinary RM65 follow commands independent of serial/telemetry I/O.

Reuse the existing high-follow backend's separate SDK handles and I/O caches,
while retaining rm_movej_follow, 50 Hz and the collection motion limits.
"""

from __future__ import annotations

import threading
import time

from scripts.rm65_dual_backend import ArmHardware
from scripts.rm65_dual_backend import make_teleop_config
from scripts.rm65_high_follow import CachedLeader
from scripts.rm65_high_follow import HighFollowHardware


class SmoothFollowHardware(HighFollowHardware):
    def __init__(self, arm, control):
        control = {
            **control,
            "leader_hz": control.get("leader_hz", control["hz"]),
            "leader_stale_s": control.get("leader_stale_s", control["stale_after_s"]),
        }
        super().__init__(arm, control)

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
        ArmHardware.connect(self, connect_leader=getattr(self, "connect_leader", True))
        self.sender = RM65Client(make_teleop_config(self.arm, self.control))
        self.stack.callback(self.sender.close)
        self.sender.connect()

    def check_background(self):
        if self.background_error is not None:
            raise RuntimeError(f"follow background I/O failed: {self.background_error}")

    def fail_background(self, exc):
        self.background_error = f"{type(exc).__name__}: {exc}"
        try:
            # Publish the cause before the common stop becomes observable.
            self.events.put({"side": self.side, "error": self.background_error})
        finally:
            self.global_stop.set()
            self.background_stop.set()

    def start_streaming(self, stop, events, side, *, follow):
        if self.streaming:
            raise RuntimeError("background follow I/O is already active")
        self.global_stop, self.events, self.side = stop, events, side
        self.serial_leader = self.leader
        self.background_stop.clear()
        self.threads = []
        self.motion_enabled = False
        self.grip_generation += 1
        self.grip_pending = None
        self.grip_hold_requested = False
        self.check_background()
        # These initial queries occur before either arm passes the motion gate.
        self.latest_joints = ArmHardware.read_joints(self)
        self.latest_gripper = ArmHardware.read_gripper(self)
        self.latest_gripper_command = self.latest_gripper
        if follow:
            # The operator may reposition the passive leader while idle. This
            # is a new relative anchor, not one continuous encoder sample.
            if hasattr(self.serial_leader, "reset_tracking"):
                self.serial_leader.reset_tracking()
            ticks, trigger = self.serial_leader.read()
            self.latest_leader = (ticks.copy(), trigger, time.perf_counter())
            self.leader = CachedLeader(self)
        self.streaming = True
        targets = [("feedback", self.telemetry_loop)]
        if follow:
            targets.append(("leader", self.input_loop))
        for name, target in targets:
            thread = threading.Thread(target=target, name=f"rm65-{side}-{name}", daemon=True)
            self.threads.append(thread)
            thread.start()

    def send(self, joints, gripper):
        if not self.streaming:
            return ArmHardware.send(self, joints, gripper)
        self.check_background()
        # Only this thread touches the command handle; telemetry/gripper work
        # belongs to the other SDK handle, serial reads to the input thread.
        self.started = self.motion_enabled = True
        started = time.perf_counter()
        self.sender.command_joints_deg(joints)
        stamp = time.perf_counter()
        self.last_send_timings = {"joint_send_ms": 1000 * (stamp - started), "gripper_send_ms": None}
        if gripper is not None:
            self.gripper_started = True
            self.grip_pending = (self.grip_generation, round(gripper))
        return stamp

    def end_streaming(self):
        """Stop motion, obtain stopped feedback, then relinquish I/O ownership."""
        if not self.streaming:
            return None
        snapshot = None
        try:
            self.stop()
            stopped_at = time.perf_counter()
            deadline = stopped_at + self.control["max_state_age_s"] + self.control["max_gripper_age_s"] + 0.5
            while not self.global_stop.is_set():
                self.check_background()
                if min(self.latest_joints[1], self.latest_gripper[1]) >= stopped_at and not self.grip_hold_requested:
                    snapshot = {
                        "joints": self.latest_joints,
                        "gripper": self.latest_gripper,
                        "gripper_command": self.latest_gripper_command,
                    }
                    break
                if time.perf_counter() >= deadline:
                    raise TimeoutError("stopped follow feedback did not arrive")
                self.global_stop.wait(0.002)
        finally:
            self.background_stop.set()
            for thread in self.threads:
                thread.join(3.0)
            if any(thread.is_alive() for thread in self.threads):
                raise RuntimeError("follow background I/O did not stop; SDK handles left open")
            self.leader = self.serial_leader
            self.streaming = False
        return snapshot
