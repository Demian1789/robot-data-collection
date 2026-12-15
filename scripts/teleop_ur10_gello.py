#!/usr/bin/env python3
"""Standalone UR10/GELLO teleoperation: S to follow, Q to exit; no cameras or dataset."""

from __future__ import annotations

import argparse
from contextlib import suppress
import math
from pathlib import Path
import signal
import sys
import time


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-host", default="192.168.1.50")
    parser.add_argument("--gripper-ip", default="192.168.1.1")
    parser.add_argument("--lerobot-root", type=Path, default=Path("/home/syr/code/lerobot"))
    parser.add_argument("--controls", choices=("keypad", "keyboard"), default="keypad")
    parser.add_argument(
        "--keypad-device",
        default="/dev/input/by-id/usb-STMicroelectronics_Keyboard_V71026_48F85F783838-event-kbd",
        help="USB keypad event device; use auto to discover it.",
    )
    parser.add_argument("--control-hz", type=float, default=25.0)
    args = parser.parse_args(argv)
    if not math.isfinite(args.control_hz) or args.control_hz <= 0:
        parser.error("--control-hz must be positive and finite")
    return args


def run_teleop(robot, teleop, reader, *, control_hz):
    """Wait without robot commands, then follow until quit or input failure."""
    robot_attempted = False
    teleop_attempted = False
    try:
        reader.connect()
        print("Ready: press S to connect and follow GELLO; Q to exit. No cameras or recording.", flush=True)
        while True:
            keys = {key.lower() for key in reader.poll()}
            if "q" in keys:
                return
            if "s" in keys:
                break
            time.sleep(0.02)
        # The teleoperator opens the same reader itself during connect().
        reader.disconnect()
        robot_attempted = True
        robot.connect()
        teleop_attempted = True
        teleop.connect()
        print("GELLO following active. Press Q or Ctrl+C to stop and exit.", flush=True)
        period = 1.0 / control_hz
        while True:
            started = time.monotonic()
            sample = teleop.poll()
            if sample.quit_requested:
                return
            if not teleop.is_input_ready():
                raise RuntimeError("GELLO/keypad input unavailable; stopping teleoperation")
            teleop.execute_control_sample(robot, sample)
            time.sleep(max(0.0, period - (time.monotonic() - started)))
    finally:
        # Stop servoing and release GELLO's exclusive control lock before RTDE.
        if teleop_attempted:
            with suppress(Exception):
                teleop.disconnect()
        with suppress(Exception):
            reader.disconnect()
        if robot_attempted:
            with suppress(Exception):
                robot.disconnect()
        print("Teleoperation stopped.", flush=True)


def main(argv=None):
    args = parse_args(argv)
    project_root = Path(__file__).resolve().parents[1]
    lerobot_src = args.lerobot_root / "src"
    if not (lerobot_src / "lerobot").is_dir():
        raise FileNotFoundError(f"LeRobot checkout not found: {lerobot_src}")
    sys.path.insert(0, str(project_root))
    sys.path.insert(0, str(lerobot_src))

    from lerobot.robots import make_robot_from_config
    from lerobot.robots.ur10_follower.config_ur10_follower import UR10FollowerRobotConfig

    from scripts.ur10_gello_input import SafeUr10GelloTeleop
    from scripts.ur10_gello_input import make_control_reader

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
    # The robot driver exposes logging control through this private flag only.
    robot._action_log_enabled = False  # noqa: SLF001
    device = None if args.keypad_device == "auto" else args.keypad_device
    reader = make_control_reader(args.controls, device)
    teleop = SafeUr10GelloTeleop(
        robot,
        control_hz=args.control_hz,
        key_reader=reader,
        binary_gripper=True,
        joint_mapping_mode="relative_startup_offset",
        workspace_half_extent_xyz=(0.60, 0.60, 0.30),
        workspace_upper_extension_xyz=(0.0, 0.0, 0.10),
    )

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        run_teleop(robot, teleop, reader, control_hz=args.control_hz)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, previous)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
