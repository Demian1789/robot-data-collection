#!/usr/bin/env python3
"""Collect up to 20 ego-video and dual-RM65 trajectory episodes; offline by default."""
# ruff: noqa: E402, RUF001

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import record_replay_rm65_dual as base
from scripts import record_replay_rm65_right_left_press as press
from scripts.rm65_camera_process import ProcessCameras
from scripts.rm65_ego_episode import CAPACITY
from scripts.rm65_ego_episode import EpisodeStore
from scripts.rm65_ego_episode import collection_contract
from scripts.ur10_aligned_recorder import EpisodeCaptureBuffer

DEFAULT_ROOT = ROOT / "captures/rm65-ego-20episodes"


class EgoSession(base.RecordReplaySession):
    recording_message = "ego 视频及双臂轨迹录制中；E 保存，D 丢弃，Q 退出且不保存当前记录。"

    def __init__(self, raw, store, backend, cameras, *, press_plan=None, **kwargs):
        super().__init__(raw, store.root / "latest.json", backend, saved=store.latest(), **kwargs)
        self.store, self.cameras, self.press_plan = store, cameras, press_plan
        self.buffer = cameras.capture
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ego-save")
        self.save_future = self.frames = None
        self.quit_after_save = False
        self.recording_id = None
        self.saved_count = store.count

    def follow(self):
        if self.saved_count >= CAPACITY:
            self.phase = "idle"
            self.say("20/20 条已保存，停止接受新记录。")
            return
        if self.press_plan is None:
            super().follow()
        else:
            self.phase, self.capture = "anchoring", None
            self.backend.begin("follow", {"left": {"left_press": self.press_plan}})
            self.say("仅右臂遥操；左臂从初始位置等待 5 秒，再到保存目标下压 5 mm。")

    def record_started(self, start_time):
        self.cameras.begin()
        self.recording_id = uuid.uuid4().hex
        super().record_started(start_time)

    def clear_capture(self):
        self.cameras.end()
        # Release all raw frames, including discarded episodes, without writing files.
        self.buffer.begin([])
        self.buffer.end()
        self.capture = self.unsaved = self.frames = None

    def completed(self):
        if self.stop_action in {"discard", "restart"}:
            self.clear_capture()
            self.say("当前记录已丢弃，不写入视频或轨迹，不占记录名额。")
        super().completed()
        if self.phase == "idle":
            self.say(f"已保存 {self.saved_count}/{CAPACITY}；S 开始，E 保存，D 丢弃，H 复播最近一条。")
            if self.saved_count >= CAPACITY:
                self.say("已存满 20 条，归位完成，退出采集。")
                self.quit = True

    def save(self):
        # Called only after both workers have stopped and final feedback was drained.
        # A failure in the last camera drain must invalidate this save as well.
        if self.cameras.recording:
            try:
                self.cameras.check()
            finally:
                self.cameras.end(strict=True)
        try:
            if self.unsaved is None:
                if self.capture is None:
                    raise ValueError("尚未取得双臂采样，请 D 丢弃后重新开始")
                self.unsaved = self.capture.finish()
                self.unsaved["recording_id"] = self.recording_id
                if self.press_plan:
                    events = self.unsaved["arms"]["left"].get("automatic_events", [])
                    self.unsaved["special_task"] = {
                        **self.press_plan,
                        "kind": "right_teleop_left_delayed_press",
                        "left_press_completed": any(e["phase"] == "hold" for e in events),
                    }
                    if not self.unsaved["special_task"]["left_press_completed"]:
                        self.say("左臂按压尚未完成，保存当前实际执行的片段。")
            if self.frames is None:
                self.frames = self.buffer.snapshot()[0].get("ego", [])
            self.save_future = self.executor.submit(self.store.save, self.unsaved, self.frames, self.started)
            self.phase = "saving"
            self.say("双臂已停止，正在保存 ego 视频和双臂轨迹；完成后自动归位。")
        except (OSError, ValueError) as exc:
            self.save_failed(exc)

    def save_failed(self, error):
        self.phase = "save_failed"
        if self.quit_after_save:
            self.say(f"已提交的保存失败：{error}；退出，不增加记录数。")
            self.quit = True
            return
        self.say(f"保存失败：{error}。不增加记录数；E 重试，D 丢弃，Q 退出。")

    def poll_save(self):
        if self.save_future is None or not self.save_future.done():
            return
        future, self.save_future = self.save_future, None
        try:
            path = future.result()
        except Exception as exc:
            self.save_failed(exc)
            return
        self.saved = self.unsaved
        self.saved_count = self.store.count
        duration = self.saved["duration_s"]
        self.clear_capture()
        self.say(f"已保存 {self.saved_count}/{CAPACITY}：{path}，时长 {duration:.2f} 秒。")
        if self.quit_after_save:
            self.quit = True
        if not self.quit:
            self.home()

    def key(self, key):
        if key == "q":
            if self.phase == "saving" or (self.phase == "stopping" and self.stop_action == "save"):
                self.quit_after_save = True
                self.say("退出前完成已按 E 提交的保存。")
                return
            super().key(key)
            return
        if self.phase == "saving":
            self.say("正在完成已提交的保存，请稍候。")
            return
        if key == "s" and self.saved_count >= CAPACITY:
            self.say("已保存 20/20 条，不能开始第 21 条。")
            return
        if key == "s" and self.phase == "recording":
            self.say("正在录制；请 E 保存或 D 丢弃后再开始。")
            return
        if key == "d" and self.phase == "save_failed":
            self.clear_capture()
            self.say("未保存记录已丢弃，不占记录名额。")
        super().key(key)

    def tick(self, keys):
        super().tick(keys)
        if not self.quit:
            self.cameras.check()
            self.poll_save()

    def close(self):
        # Shutdown happens after the backend has stopped both arms.
        self.quit = True
        self.executor.shutdown(wait=True)
        self.poll_save()
        self.clear_capture()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=base.DEFAULT_CONFIG)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--mode", choices=("dual", "left-press"), default="dual")
    parser.add_argument("--left-target", type=Path, default=press.DEFAULT_TARGET)
    parser.add_argument("--controls", choices=("keypad", "keyboard"), default="keypad")
    parser.add_argument("--keypad-device")
    parser.add_argument("--joint-status", action="store_true")
    parser.add_argument("--max-capture-mb", type=int, default=4096, help="raw ego buffer budget per episode")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="open ego camera, then connect/home both arms")
    mode.add_argument("--check-config", action="store_true", help="offline check; opens no hardware")
    mode.add_argument("--capture-left-target", action="store_true", help="save current left target; read-only")
    args = parser.parse_args(argv)
    if args.max_capture_mb <= 0:
        parser.error("--max-capture-mb must be positive")
    return args


def load_configuration(args):
    raw = base.load_settings(args.config)
    base.validate_settings(raw, execute=True)
    base.configure_imports(raw)
    if "ego" not in raw["cameras"]:
        raise ValueError("--config must define cameras.ego")
    raw["cameras"] = {"ego": raw["cameras"]["ego"]}
    if raw["control"].get("joint_command_mode") != "follow" or not raw["control"].get("auto_home"):
        raise ValueError("ego collection requires follow mode and automatic home")
    from uarm_rm65.teleop import enforce_rm65_limits

    for side in base.SIDES:
        enforce_rm65_limits(raw[side]["initial_joints_deg"], base.joint_limit_margins(raw["control"]))
    if args.keypad_device:
        raw["recording"]["keypad_device"] = args.keypad_device
    plan = None
    if args.mode == "left-press" and not args.capture_left_target:
        if not args.left_target.exists():
            raise ValueError(
                f"左臂按压目标不存在：{args.left_target}；先在目标位置执行 --capture-left-target，"
                "或使用 --mode dual 做双臂手动遥操"
            )
        plan = {
            "target": press.validate_target(json.loads(args.left_target.read_text()), raw),
            "axis": "base-z",
            "delay_s": press.DELAY_S,
            "depth_m": press.DEPTH_M,
            "move_speed": 5,
            "press_speed": 1,
            "press_timeout_s": 45.0,
        }
    return raw, plan


def run_session(raw, args, store, keys, backend, cameras, session):
    with ExitStack() as cleanup:
        base.claim(cleanup, str(store.root))
        base.claim(cleanup, f"realsense:{raw['cameras']['ego']}")
        if store.count >= CAPACITY:
            print("已保存 20/20 条，未连接硬件。")
            return 0
        store.initialize()
        cleanup.callback(cameras.close)
        cleanup.callback(session.close)
        # Camera readiness is established before opening either robot connection.
        cameras.connect()
        cleanup.callback(keys.disconnect)
        keys.connect()
        for signum in (signal.SIGINT, signal.SIGTERM):
            old = signal.signal(signum, lambda _sig, _frame: setattr(session, "quit", True))
            cleanup.callback(signal.signal, signum, old)
        cleanup.callback(backend.close)
        backend.open()
        deadline = time.perf_counter() + raw["control"]["startup_timeout_s"]
        while not session.quit:
            session.tick(keys.poll())
            if session.phase == "connecting" and time.perf_counter() >= deadline:
                raise TimeoutError("dual-arm hardware connection timed out")
            time.sleep(0.01)
    return 0


def main(argv=None):
    args = parse_args(argv)
    raw, plan = load_configuration(args)
    if args.capture_left_target:
        press.capture_target(raw, args.left_target)
        return 0
    store = EpisodeStore(args.root, collection_contract(raw, plan))
    count = store.count
    print(f"ego 相机：{raw['cameras']['ego']}，640×480@{raw['recording'].get('camera_fps', 30)}；模式：{args.mode}")
    print(f"记录目录：{store.root}；已保存 {count}/{CAPACITY} 条，剩余 {CAPACITY - count} 条。")
    print("S/开始：遥操并记录；E/保存：保存本条并归位；D/丢弃：不保存并归位；H/回原点：复播最近一条；Q：退出。")
    if not args.execute:
        print("离线检查通过；添加 --execute 后连接 ego 相机并按原逻辑归位。")
        return 0
    if count >= CAPACITY:
        print("已保存 20/20 条，未连接硬件。")
        return 0
    from scripts.ur10_gello_input import make_control_reader

    keys = make_control_reader(args.controls, raw["recording"]["keypad_device"])
    if hasattr(keys, "log_keypresses"):
        keys.log_keypresses = False
    buffer = EpisodeCaptureBuffer()
    cameras = ProcessCameras(
        raw["cameras"], buffer, args.max_capture_mb * 1024**2, fps=raw["recording"].get("camera_fps", 30)
    )
    backend_options = (
        {
            "hardware_factories": {"left": press.LeftPressHardware},
            "follow_factories": {"left": press.left_press_factory},
        }
        if plan
        else {}
    )
    backend = base.DualArmBackend(raw, **backend_options)
    session = EgoSession(raw, store, backend, cameras, press_plan=plan, joint_status=args.joint_status)
    try:
        return run_session(raw, args, store, keys, backend, cameras, session)
    except Exception as exc:
        # Keep failure reports outside the episode directory: a failed/discarded episode is not data.
        diagnostic = store.root.parent / f"{store.root.name}-fault.json"
        report_args = SimpleNamespace(trajectory=diagnostic)
        base.save_failure_report(report_args, backend, session, exc)
        raise


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
