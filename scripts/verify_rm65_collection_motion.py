#!/usr/bin/env python3
"""Supervised real-motion RM65 collection workflow; requires onsite clearance.

Homes and opens both grippers, then exercises S/E/I/D/H with four live cameras.
The physical keypad's Q exits immediately; E/D also interrupt this automatic test.
Output is diagnostic data and must not be counted as task demonstrations.
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import collect_rm65_dual_uarm as collector
from scripts.verify_rm65_collection import DiagnosticKeys, validate_videos


class SupervisedKeys(DiagnosticKeys):
    def __init__(self, monitor, first_seconds, physical):
        super().__init__(monitor, first_seconds)
        self.physical = physical
        self.interrupted = False

    def connect(self):
        self.physical.connect()

    def disconnect(self):
        self.physical.disconnect()

    def is_input_ready(self):
        return self.physical.is_input_ready()

    def poll(self):
        pressed = [key.lower() for key in self.physical.poll()]
        if any(key in ("q", "d", "e") for key in pressed):
            self.interrupted = True
            print("ON-SITE INTERRUPTION: stopping automatic test and physical following", flush=True)
            return ["d", "q"]
        return super().poll()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-seconds", type=float, default=39.2)
    args = parser.parse_args()
    if not 3 <= args.first_seconds <= 45:
        parser.error("first-seconds must be between 3 and 45")
    raw = collector.load_settings(ROOT / "config/data_collection/rm65-dual-T05-I01-four-cameras.toml")
    raw["recording"]["task"] = "DIAGNOSTIC ONLY: supervised real dual-arm collection workflow verification."
    raw["recording"]["repo_id"] = "local/rm65-supervised-motion-diagnostic"
    collector.configure_imports(raw)
    from scripts.ur10_gello_input import make_control_reader
    from scripts.ur10_recording_monitor import RecordingMonitor
    physical = make_control_reader("keypad", raw["recording"]["keypad_device"])
    monitor = RecordingMonitor(host="127.0.0.1", port=8881, terminal=True)
    keys = SupervisedKeys(monitor, args.first_seconds, physical)
    root = ROOT / "captures/camera-diagnostics" / datetime.now().strftime("supervised-motion-%Y%m%d-%H%M%S-%f")
    print(f"SUPERVISED REAL MOTION: {root}; real homes, gripper opening and following enabled", flush=True)
    print("Keep both leaders steady. Automatic S/E/I/D/H test; physical keypad Q/E/D interrupts.", flush=True)
    call_args = SimpleNamespace(root=root, resume=False, controls="keypad", monitor_port=8881, episodes=50)
    with patch("scripts.ur10_gello_input.make_control_reader", return_value=keys), \
         patch("scripts.ur10_recording_monitor.RecordingMonitor", return_value=monitor):
        result = collector.collect(raw, call_args)
    result.update(keys=keys.sent, interrupted=keys.interrupted, robot_motion_enabled=True,
                  arm_feedback="live", home="real coordinated home", cameras=raw["cameras"],
                  camera_fps=raw["recording"]["camera_fps"],
                  deletion_backups=[str(p) for p in root.parent.glob(root.name + ".before-delete-*")])
    (root / "workflow_result.json").write_text(json.dumps(result, indent=2) + "\n")
    if keys.interrupted:
        print(json.dumps(result, indent=2), flush=True)
        return 2
    if keys.sent != list("seseisdhseq") or result["saved_episodes"] != 2 or not result["deletion_backups"]:
        raise RuntimeError(f"unexpected real-motion workflow result: {result}")
    result.update(validate_videos(root))
    (root / "diagnostic_result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
