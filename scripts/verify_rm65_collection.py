#!/usr/bin/env python3
"""Exercise live cameras and read-only arm feedback; never send motion commands.

S/E/I/D use the actual collector and dataset writer. H acknowledgements are
simulated because this diagnostic deliberately forces arm_worker execute=False.
Diagnostic recordings are stored separately and are not task demonstrations.
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import queue
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import collect_rm65_dual_uarm as collector
from scripts import rm65_dual_backend as backend


class SyntheticArm:
    """Stationary test data for validating real cameras without robot access."""
    def __init__(self, arm, control):
        self.arm = arm
        self.leader = SimpleNamespace(read=lambda: (np.full(6, 2048.), arm["leader_gripper_open"]),
                                      check_health=lambda: None)
        self.base_info = {"diagnostic": "synthetic feedback"}

    def connect(self):
        pass

    def prepare_home(self):
        pass

    def read_joints(self):
        return np.asarray(self.arm["initial_joints_deg"]), time.perf_counter()

    def read_gripper(self):
        return self.arm["robot_gripper_open"], time.perf_counter()

    def send(self, *args):
        raise AssertionError("diagnostic must never send a motor command")

    def close(self):
        pass


def readonly_arm_worker(side, arm, control, output, events, stop, run, heartbeat,
                        _execute, **kwargs):
    """The real worker can only read; acknowledge H without invoking SDK motion."""
    commands = kwargs.pop("home_commands")

    def acknowledge_home():
        while not stop.is_set():
            try:
                request = commands.get(timeout=.1)
            except queue.Empty:
                continue
            print(f"DIAGNOSTIC: {side} H acknowledgement simulated; no motion command sent", flush=True)
            events.put({"side": side, "phase": "runtime_home_done", "request": request,
                        "joints_deg": arm["initial_joints_deg"]})

    thread = threading.Thread(target=acknowledge_home, daemon=True)
    thread.start()
    factory = SyntheticArm if control.get("diagnostic_simulate_arms") else backend.ArmHardware
    backend.arm_worker(side, arm, control, output, events, stop, run, heartbeat,
                       False, hardware_factory=factory, **kwargs)


class DiagnosticKeys:
    def __init__(self, monitor, first_seconds):
        self.monitor = monitor
        self.first_seconds = first_seconds
        self.stage = 0
        self.stage_at = time.perf_counter()
        self.recording_at = None
        self.sent = []

    def connect(self):
        pass

    def disconnect(self):
        pass

    def poll(self):
        now = time.perf_counter()
        status = self.monitor.snapshot()
        if status.phase in ("camera_error", "camera_recovery"):
            raise RuntimeError(f"diagnostic stopped after camera fault: {status.last_message}")
        if "not saved" in status.last_message or "success count unchanged" in status.last_message:
            raise RuntimeError(f"diagnostic save rejected: {status.last_message}")
        if now - self.stage_at > 180:
            raise TimeoutError(f"diagnostic stage {self.stage} timed out: {status}")
        saved = status.saved_episodes_this_run
        key = None
        if self.stage in (0, 2, 5, 8):
            expected = {0: 0, 2: 1, 5: 1, 8: 1}[self.stage]
            if status.phase == "idle" and saved == expected:
                if self.stage != 8 or "both arms home" in status.last_message:
                    key = "s"
        elif self.stage in (1, 3, 6, 9):
            if status.phase == "recording":
                if self.recording_at is None:
                    self.recording_at = now
                duration = self.first_seconds if self.stage == 1 else (2 if self.stage == 6 else 3)
                if now - self.recording_at >= duration:
                    key = "d" if self.stage == 6 else "e"
        elif self.stage == 4 and status.phase == "idle" and saved == 2:
            key = "i"
        elif self.stage == 7 and status.phase == "idle" and saved == 1:
            key = "h"
        elif self.stage == 10 and status.phase == "idle" and saved == 2:
            key = "q"
        if key:
            self.sent.append(key)
            print(f"DIAGNOSTIC KEY: {key.upper()} stage={self.stage}", flush=True)
            self.stage += 1
            self.stage_at = now
            self.recording_at = None
            return [key]
        return []


def validate_videos(root):
    """LeRobot may append a new video file after reopening a deleted dataset."""
    import av
    info = json.loads((root / "meta/info.json").read_text())
    expected = {key for key, value in info["features"].items() if value["dtype"] == "video"}
    totals = {key: 0 for key in expected}
    decoded = {}
    for path in sorted((root / "videos").rglob("*.mp4")):
        with av.open(str(path)) as video:
            count = sum(1 for _ in video.decode(video=0))
        decoded[str(path.relative_to(root))] = count
        totals[path.relative_to(root / "videos").parts[0]] += count
    if info["total_episodes"] != 2 or not decoded or any(
            count != info["total_frames"] for count in totals.values()):
        raise RuntimeError(f"video integrity failed: totals={totals}, total_frames={info['total_frames']}")
    return {"video_frames": decoded, "view_total_frames": totals, "total_frames": info["total_frames"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-seconds", type=float, default=39.2)
    parser.add_argument("--simulate-arms", action="store_true", help="use synthetic arm feedback with real cameras")
    parser.add_argument("--exclude-camera", choices=("close_d435i",),
                        help="diagnostic only: test remaining cameras while the close camera is unavailable")
    args = parser.parse_args()
    if not 3 <= args.first_seconds <= 45:
        parser.error("first-seconds must be between 3 and 45")
    raw = collector.load_settings(ROOT / "config/data_collection/rm65-dual-T05-I01-four-cameras.toml")
    if args.exclude_camera:
        raw["cameras"].pop(args.exclude_camera)
    raw["recording"]["task"] = "DIAGNOSTIC ONLY; read-only feedback; simulated home acknowledgements."
    raw["recording"]["repo_id"] = "local/rm65-readonly-diagnostic"
    raw["control"]["auto_reset_after_episode_end"] = False
    raw["control"]["open_grippers_on_start"] = False
    raw["control"]["diagnostic_simulate_arms"] = args.simulate_arms
    collector.configure_imports(raw)
    from scripts.ur10_recording_monitor import RecordingMonitor
    monitor = RecordingMonitor(host="127.0.0.1", port=8881, terminal=True)
    keys = DiagnosticKeys(monitor, args.first_seconds)
    root = ROOT / "captures/camera-diagnostics" / datetime.now().strftime("process-workflow-%Y%m%d-%H%M%S-%f")
    print(f"DIAGNOSTIC OUTPUT: {root}; robot motion disabled; H is simulated; synthetic arms={args.simulate_arms}", flush=True)
    call_args = SimpleNamespace(root=root, resume=False, controls="keyboard", monitor_port=8881, episodes=50)
    with patch.object(collector, "arm_worker", readonly_arm_worker), \
         patch.object(collector, "check_robot_endpoints", (lambda raw: None) if args.simulate_arms else collector.check_robot_endpoints), \
         patch("scripts.ur10_gello_input.make_control_reader", return_value=keys), \
         patch("scripts.ur10_recording_monitor.RecordingMonitor", return_value=monitor):
        result = collector.collect(raw, call_args)
    if keys.sent != list("seseisdhseq") or result["saved_episodes"] != 2:
        raise RuntimeError(f"unexpected workflow result: keys={keys.sent}, result={result}")
    result.update(keys=keys.sent, camera_fps=30, robot_motion_commands=0, home="simulated acknowledgements only",
                  arm_feedback="synthetic" if args.simulate_arms else "live read-only",
                  cameras=raw["cameras"], excluded_camera=args.exclude_camera,
                  deletion_backups=[str(p) for p in root.parent.glob(root.name + ".before-delete-*")])
    if not result["deletion_backups"]:
        raise RuntimeError("delete did not retain the original dataset backup")
    (root / "workflow_result.json").write_text(json.dumps(result, indent=2) + "\n")
    result.update(validate_videos(root))
    (root / "diagnostic_result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
