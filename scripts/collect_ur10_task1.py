#!/usr/bin/env python3
"""Collect UR10 task-one object-picking instructions with four cameras."""
# ruff: noqa: E402, RUF001

import argparse
from functools import partial
import math
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import record_replay_ur10_gello as base
from scripts.collect_ur10_three_camera import run_collection
from scripts.ur10_async_camera_session import AsyncCameraSession
from scripts.ur10_task3_episode import DEFAULT_CAMERAS
from scripts.ur10_task3_episode import Task3Store

DEFAULT_ROOT = ROOT / "captures/ur10-T01-four-cameras"
OBJECTS = {
    "I01": ("banana", "香蕉", "banana"),
    "I02": ("apple", "苹果", "apple"),
    "I03": ("cylinder", "圆柱", "cylinder"),
    "I04": ("block", "方块", "block"),
    "I05": ("cloth", "布", "cloth"),
    "I06": ("tape", "胶带", "roll of tape"),
}
INSTRUCTIONS = {
    code: {
        "slug": f"{name}-to-basket",
        "title": f"只将{title}放入篮子",
        "task": f"Pick up only the {noun} and place it in the basket. Leave all other objects untouched.",
        "capacity": 25,
        "target_objects": [name],
    }
    for code, (name, title, noun) in OBJECTS.items()
}
INSTRUCTIONS["I07"] = {
    "slug": "all-objects-to-basket",
    "title": "将全部六样物体放入篮子",
    "task": "Pick up all objects on the table and place them into the basket.",
    "capacity": 50,
    "target_objects": [name for name, _, _ in OBJECTS.values()],
}


def collection_contract(args):
    instruction = INSTRUCTIONS[args.instruction]
    return {
        "schema_version": 1,
        "format": "ur10_task1_four_camera_episodes",
        "capacity": instruction["capacity"],
        "task_id": "T01",
        "instruction_id": f"T01-{args.instruction}",
        "task": instruction["task"],
        "scene_objects": list(INSTRUCTIONS["I07"]["target_objects"]),
        "target_objects": list(instruction["target_objects"]),
        "robot_host": args.robot_host,
        "gripper_ip": args.gripper_ip,
        "home_tcp_pose": list(args.home_tcp_pose),
        "home_max_dip_m": args.home_max_dip_m,
        "control_hz": args.control_hz,
        "joint_mapping_mode": "relative_startup_offset",
        "gripper_convention": "0=closed,1=open",
        "cameras": {name: getattr(args, name + "_camera_serial") for name in DEFAULT_CAMERAS},
        "camera_fps": args.camera_fps,
        "camera_shape": [480, 640, 3],
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instruction", choices=tuple(INSTRUCTIONS), required=True)
    parser.add_argument("--root", type=Path, help="directory for the selected instruction")
    parser.add_argument("--robot-host", default="192.168.1.50")
    parser.add_argument("--gripper-ip", default="192.168.1.1")
    parser.add_argument("--lerobot-root", type=Path, default=Path("/home/syr/code/lerobot"))
    parser.add_argument("--control-hz", type=float, default=25.0)
    parser.add_argument("--home-tcp-pose", type=float, nargs=6, default=base.DEFAULT_HOME)
    parser.add_argument("--home-max-dip-m", type=float, default=base.HOME_MAX_DIP_M)
    parser.add_argument("--controls", choices=("keypad", "keyboard"), default="keypad")
    parser.add_argument("--keypad-device", default=base.DEFAULT_KEYPAD)
    parser.add_argument("--camera-fps", type=int, choices=(15, 30), default=30)
    for name, serial in DEFAULT_CAMERAS.items():
        parser.add_argument(f"--{name.replace('_', '-')}-camera-serial", default=serial)
    parser.add_argument("--max-capture-mb", type=int, default=16384)
    parser.add_argument("--max-pending-saves", type=int, default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="connect cameras and UR10, home, then wait for S")
    mode.add_argument("--check-config", action="store_true", help="read-only offline check; no hardware access")
    args = parser.parse_args(argv)
    if args.root is None:
        slug = INSTRUCTIONS[args.instruction]["slug"]
        args.root = DEFAULT_ROOT / f"T01-{args.instruction}-{slug}"
    args.root = args.root.resolve()
    args.trajectory = args.root.parent / f"{args.root.name}-motion.json"
    if not math.isfinite(args.control_hz) or args.control_hz < 25:
        parser.error("control-hz must be finite and at least 25")
    if not all(math.isfinite(value) for value in args.home_tcp_pose):
        parser.error("home-tcp-pose must contain six finite values")
    if not math.isfinite(args.home_max_dip_m) or args.home_max_dip_m < 0 or args.max_capture_mb <= 0:
        parser.error("home-max-dip-m must be nonnegative and max-capture-mb positive")
    if not 1 <= args.max_pending_saves <= 8:
        parser.error("max-pending-saves must be between 1 and 8")
    serials = collection_contract(args)["cameras"].values()
    if any(not serial.strip() for serial in serials) or len(set(serials)) != len(DEFAULT_CAMERAS):
        parser.error("four distinct nonempty camera serials are required")
    return args


def main(argv=None):
    args = parse_args(argv)
    store = Task3Store(args.root, collection_contract(args))
    count = store.count
    print(f"任务一 {store.contract['instruction_id']}：{INSTRUCTIONS[args.instruction]['title']}", flush=True)
    print(store.contract["task"], flush=True)
    print("每条重新摆齐香蕉、苹果、圆柱、方块、布和胶带，清空篮子。", flush=True)
    if args.instruction == "I07":
        print("把六样物体逐个放入篮子，全部放完后按 E 保存为同一条。", flush=True)
    else:
        print("只把指令指定的物体放入篮子，其他物体留在原处。", flush=True)
    print(f"目录：{store.root}；已保存 {count}/{store.capacity}；剩余未保存 {store.capacity - count} 条。", flush=True)
    for name, serial in store.contract["cameras"].items():
        print(f"  {name}: {serial}，640×480@{args.camera_fps}", flush=True)
    print("S 开始；录满 3 秒后 E 保存并归位；D 丢弃；H 复播；Q 等待落盘后退出。", flush=True)
    if not args.execute:
        print("离线检查通过，使用 --execute 开始采集。", flush=True)
        return 0
    if count >= store.capacity:
        print(f"该指令已保存满 {store.capacity} 条。", flush=True)
        return 0

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        session_factory = partial(AsyncCameraSession, max_pending_saves=args.max_pending_saves)
        return run_collection(args, store, session_factory=session_factory)
    except KeyboardInterrupt:
        print("已停止；未提交的记录不保存。", flush=True)
        return 0
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
