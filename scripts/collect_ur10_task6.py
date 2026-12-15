#!/usr/bin/env python3
"""Collect 50 four-camera demonstrations per UR10 task-6 spatial instruction."""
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
from scripts.ur10_task6_episode import DEFAULT_CAMERAS
from scripts.ur10_task6_episode import INSTRUCTIONS
from scripts.ur10_task6_episode import Task6Store
from scripts.ur10_task6_episode import collection_contract

DEFAULT_ROOT = ROOT / "captures/ur10-T06-four-cameras"
RECOLLECTION_ROOT = ROOT / "captures/ur10-T06-four-cameras-recollection"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--instruction", choices=tuple(INSTRUCTIONS), default="I01")
    output = p.add_mutually_exclusive_group()
    output.add_argument("--root", type=Path, help="use an explicit dataset directory for this instruction")
    output.add_argument("--recollect", action="store_true", help="use the separate four-direction recollection batch")
    p.add_argument("--robot-host", default="192.168.1.50")
    p.add_argument("--gripper-ip", default="192.168.1.1")
    p.add_argument("--lerobot-root", type=Path, default=Path("/home/syr/code/lerobot"))
    p.add_argument("--control-hz", type=float, default=25.0)
    p.add_argument("--home-tcp-pose", type=float, nargs=6, default=base.DEFAULT_HOME)
    p.add_argument("--home-max-dip-m", type=float, default=base.HOME_MAX_DIP_M)
    p.add_argument("--controls", choices=("keypad", "keyboard"), default="keypad")
    p.add_argument("--keypad-device", default=base.DEFAULT_KEYPAD)
    p.add_argument("--camera-fps", type=int, choices=(15, 30), default=30)
    for name, serial in DEFAULT_CAMERAS.items():
        p.add_argument(f"--{name.replace('_', '-')}-camera-serial", default=serial)
    p.add_argument("--max-capture-mb", type=int, default=16384, help="total bounded RGB capture budget for four views")
    p.add_argument(
        "--max-pending-saves",
        type=int,
        default=2,
        help="maximum unfinished episodes, including writer and next recording",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="connect cameras and UR10, home, then wait for S")
    mode.add_argument("--check-config", action="store_true", help="read-only offline check; no hardware access")
    args = p.parse_args(argv)
    if args.root is None:
        batch_root = RECOLLECTION_ROOT if args.recollect or args.instruction in {"I03", "I04"} else DEFAULT_ROOT
        args.root = batch_root / f"T06-{args.instruction}-{INSTRUCTIONS[args.instruction]['name']}"
    args.root = args.root.resolve()
    if not math.isfinite(args.control_hz) or args.control_hz < 25:
        p.error("control-hz must be finite and at least 25")
    if not all(math.isfinite(v) for v in args.home_tcp_pose):
        p.error("home-tcp-pose must contain six finite values")
    if not math.isfinite(args.home_max_dip_m) or args.home_max_dip_m < 0 or args.max_capture_mb <= 0:
        p.error("home-max-dip-m must be nonnegative and max-capture-mb positive")
    if not 1 <= args.max_pending_saves <= 8:
        p.error("max-pending-saves must be between 1 and 8")
    serials = list(collection_contract(args)["cameras"].values())
    if any(not s.strip() for s in serials) or len(set(serials)) != 4:
        p.error("four distinct nonempty camera serials are required")
    args.trajectory = args.root.parent / f"{args.root.name}-motion.json"
    return args


def main(argv=None):
    args = parse_args(argv)
    store = Task6Store(args.root, collection_contract(args))
    count = store.count
    print(f"任务六 {store.contract['instruction_id']}：{INSTRUCTIONS[args.instruction]['title']}", flush=True)
    print(store.contract["task"], flush=True)
    print("每条复位方块并保持工具箱固定；按当前指令放到正确侧，松爪并保留最终画面后 E 保存整条。", flush=True)
    print(f"目录：{store.root}；已保存 {count}/{store.capacity}；剩余未保存 {store.capacity - count} 条。", flush=True)
    for name, serial in store.contract["cameras"].items():
        print(f"  {name}: {serial}，640×480@{args.camera_fps}", flush=True)
    print(f"后台保存队列：{args.max_pending_saves} 条；E 提交后立即归位，可边采集边保存。", flush=True)
    print("S 开始；E 异步保存并归位；D 丢弃当前条；H 复播最近已落盘条；Q 等待落盘后退出。", flush=True)
    print("保存防抖：录制不足3秒时 E 不生效且继续录制，满3秒后需再次按 E。", flush=True)
    if not args.execute:
        print("离线检查通过，未连接相机或机械臂。使用 --execute 启动。", flush=True)
        return 0
    if count >= store.capacity:
        print(f"该指令已保存满 {store.capacity} 条，未连接硬件。", flush=True)
        return 0

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        return run_collection(
            args, store, session_factory=partial(AsyncCameraSession, max_pending_saves=args.max_pending_saves)
        )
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
