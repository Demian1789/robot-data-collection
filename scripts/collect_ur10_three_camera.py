#!/usr/bin/env python3
"""Record UR10/GELLO trajectories and three external cameras into 20 episode slots."""
# ruff: noqa: E402, RUF001

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from contextlib import contextmanager
from dataclasses import replace
import gc
import math
from pathlib import Path
import signal
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import record_replay_ur10_gello as base
from scripts.camera_capture_pump import CameraCapturePump
from scripts.collection_resource_lock import claim
from scripts.rm65_camera_process import ProcessCameras
from scripts.ur10_aligned_recorder import EpisodeCaptureBuffer
from scripts.ur10_three_camera_episode import DEFAULT_CAMERAS
from scripts.ur10_three_camera_episode import ThreeCameraStore
from scripts.ur10_three_camera_episode import collection_contract

DEFAULT_ROOT = ROOT / "captures/ur10-three-camera-20episodes"


class UR10ProcessCameras(ProcessCameras):
    # At 30 FPS, eight slots overflow if control or servoStop delays the pump for
    # 270 ms. Keep the worker's original frames across those brief pauses.
    ring_slots = 32


@contextmanager
def defer_cyclic_gc():
    """Keep cyclic GC pauses out of the robot loop and GELLO reader thread."""
    enabled = gc.isenabled()
    if enabled:
        gc.collect()
        gc.disable()
    try:
        yield enabled
    finally:
        if enabled:
            gc.enable()


class ThreeCameraSession(base.RecordReplaySession):
    def __init__(self, backend, store, cameras, *, monotonic=time.perf_counter):
        episodes = store.episodes()
        latest = episodes[-1] / "trajectory.json" if episodes else store.root / "latest.json"
        contract = store.contract
        super().__init__(backend, latest, contract["home_tcp_pose"], contract["control_hz"], monotonic=monotonic)
        self.store, self.cameras = store, cameras
        self.capacity = store.capacity
        self.collection_label = getattr(store, "display_name", "单臂轨迹 + 三路第三视角")
        self.saved_count = len(episodes)
        self.replay_start_delay_s = 3.0
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ur10-video-save")
        self.save_future = self.unsaved = self.video_frames = None
        self.recording_id = None
        self.running, self.exiting, self.closing = True, False, False

    def clear_capture(self):
        self.cameras.end()
        self.cameras.capture.begin([])
        self.cameras.capture.end()
        self.pending = []
        self.unsaved = self.video_frames = None

    def begin_after_home(self, after):
        if after == "recording":
            if self.saved_count >= self.capacity:
                self.phase = "idle"
                return
            self.backend.rebase(for_teleop=True)
            self.cameras.begin()
            initial = self.backend.measured()
            self.started = self.monotonic()
            self.pending = [replace(initial, t=0.0)]
            self.recording_id = uuid.uuid4().hex
            self.phase = "recording"
            print(
                f"录制中：{self.collection_label}；已保存 {self.saved_count}/{self.capacity}。E 保存，D 丢弃。",
                flush=True,
            )
            if self.store.contract.get("task"):
                print(self.store.contract["task"], flush=True)
        else:
            super().begin_after_home(after)
            if self.phase == "idle" and self.saved_count >= self.capacity:
                print(f"{self.capacity}/{self.capacity} 条已保存，归位完成，退出。", flush=True)
                self.running = False

    def append_feedback(self, frame):
        stamp = self.monotonic() - self.started
        if stamp > self.pending[-1].t:
            self.pending.append(replace(frame, t=stamp))

    def input_unavailable(self, error):
        if self.save_future is not None:
            # Encoding an already submitted save does not require live GELLO/keypad input.
            return
        if self.phase != "input_failed":
            self.backend.stop()
            if self.phase == "recording":
                self.append_feedback(self.backend.measured())
            self.cameras.end(strict=True)
        if self.phase != "input_failed" or str(error) != self.last_input_error:
            print(f"遥操输入暂不可用，已停止：{error}。E 保存片段，D 丢弃，输入恢复后 S 开始。", flush=True)
        self.phase, self.last_input_error = "input_failed", str(error)
        self.motion = None
        self.replay_wait_deadline = self.replay_countdown = None

    def save_failed(self, error):
        self.phase = "save_failed"
        print(f"保存失败：{error}；不增加条数。E 重试，D 丢弃，Q 退出。", flush=True)
        if self.exiting:
            self.running = False

    def save(self):
        if not self.save_allowed():
            return False
        if self.phase == "recording":
            self.backend.stop()
            self.append_feedback(self.backend.measured())
            self.cameras.end(strict=True)
        try:
            if self.unsaved is None:
                payload = base.trajectory_payload(self.pending, self.home, self.control_hz)
                if any(b.t - a.t > 0.15 for a, b in zip(self.pending, self.pending[1:], strict=False)):
                    raise ValueError("单臂反馈采样间隔超过 0.15 秒，本条不保存")
                payload.update(recording_id=self.recording_id, robot_type="ur10_gello", duration_s=self.pending[-1].t)
                self.unsaved = payload
            if self.video_frames is None:
                self.video_frames = self.cameras.capture.snapshot()[0]
            self.save_future = self.executor.submit(self.store.save, self.unsaved, self.video_frames, self.started)
            self.phase = "saving"
            print(
                f"单臂已停止，正在保存 {len(self.store.contract['cameras'])} 路视频、时间戳和轨迹；完成后归位。",
                flush=True,
            )
        except (OSError, ValueError) as exc:
            self.save_failed(exc)
        return True

    def poll_save(self):
        if self.save_future is None or not self.save_future.done():
            return
        future, self.save_future = self.save_future, None
        try:
            path = future.result()
        except Exception as exc:
            self.save_failed(exc)
            return
        self.path, self.saved = path / "trajectory.json", list(self.pending)
        self.saved_count = self.store.count
        self.clear_capture()
        print(f"已保存 {self.saved_count}/{self.capacity}：{path}", flush=True)
        if self.exiting:
            self.running = False
        if not self.closing and self.running:
            self.return_home()

    def tick(self, keys):
        keys = {key.lower() for key in keys}
        if "q" in keys:
            if self.save_future is not None:
                self.exiting = True
                print("完成已提交的保存后退出。", flush=True)
            else:
                self.backend.stop()
                self.running = False
        if not self.running:
            return False
        self.cameras.check()
        self.poll_save()
        if self.save_future is not None or not self.running:
            return self.running
        # Discard has priority over save/start in the same input batch.
        if "d" in keys:
            self.backend.stop()
            self.clear_capture()
            print("当前记录已丢弃，不保存、不占名额。", flush=True)
            self.return_home()
            return self.running
        if "e" in keys:
            if self.phase in {"recording", "save_failed", "input_failed"} and self.pending:
                if self.save() is not False:
                    return self.running
                keys.discard("e")
            else:
                return self.running
        if "s" in keys:
            if self.saved_count >= self.capacity:
                print(f"{self.capacity}/{self.capacity} 条已保存，不能继续新录制。", flush=True)
            elif self.phase in {"recording", "save_failed"} or self.pending:
                print("请先 E 保存或 D 丢弃当前记录。", flush=True)
            elif self.phase != "homing" and self.backend.teleop_ready():
                self.return_home("recording")
            return self.running
        if "h" in keys and self.pending:
            print("请先 E 保存或 D 丢弃当前记录，再复播。", flush=True)
            return True
        if self.phase == "recording":
            self.append_feedback(self.backend.follow())
            return True
        return super().tick(keys & {"h"}) and self.running

    def close(self):
        self.closing = True
        self.executor.shutdown(wait=True)
        self.poll_save()
        self.clear_capture()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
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
    parser.add_argument(
        "--max-capture-mb", type=int, default=8192, help="total raw buffer budget for all three cameras"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--check-config", action="store_true")
    args = parser.parse_args(argv)
    if not math.isfinite(args.control_hz) or args.control_hz < 25:
        parser.error("--control-hz must be finite and at least 25 Hz")
    if not all(math.isfinite(v) for v in args.home_tcp_pose):
        parser.error("--home-tcp-pose must contain six finite values")
    if not math.isfinite(args.home_max_dip_m) or args.home_max_dip_m < 0 or args.max_capture_mb <= 0:
        parser.error("home dip must be nonnegative and camera memory budget positive")
    serials = list(collection_contract(args)["cameras"].values())
    if any(not serial.strip() for serial in serials) or len(set(serials)) != 3:
        parser.error("three distinct nonempty camera serials required")
    args.trajectory = args.root.resolve().parent / f"{args.root.name}-motion.json"
    return args


def run_collection(args, store, *, backend_factory=None, camera_factory=None, session_factory=None):
    with ExitStack() as cleanup:
        claim(cleanup, str(store.root))
        for serial in store.contract["cameras"].values():
            claim(cleanup, f"realsense:{serial}")
        if store.count >= store.capacity:
            return 0
        store.initialize()
        buffer = EpisodeCaptureBuffer()
        source = (camera_factory or UR10ProcessCameras)(
            store.contract["cameras"], buffer, args.max_capture_mb * 1024**2, fps=args.camera_fps
        )
        cameras = CameraCapturePump(source)
        cleanup.callback(cameras.close)
        cameras.connect()
        backend = (backend_factory or base.make_backend)(args)
        session = (session_factory or ThreeCameraSession)(backend, store, cameras)
        cleanup.callback(session.close)
        cleanup.callback(backend.close)
        collect_while_idle = cleanup.enter_context(defer_cyclic_gc())
        backend.open()
        # Stop immediately on a camera/control fault, before joining input workers.
        cleanup.callback(backend.stop)
        session.return_home()
        previous_work_end = previous_start = None
        while session.running:
            started = time.perf_counter()
            period = session.step_period
            phase = session.phase
            try:
                # Camera errors stay fatal even when control input is also unavailable.
                cameras.check()
                keys = backend.read_keys()
            except base.ControlInputUnavailableError as exc:
                session.input_unavailable(exc)
                keys = []
            keys_done = time.perf_counter()
            try:
                if not session.tick(keys):
                    break
            except base.ControlInputUnavailableError as exc:
                session.input_unavailable(exc)
            if phase == "recording" and previous_start is not None:
                cycle_s = started - previous_start
                wait_s = started - previous_work_end
                keys_s = keys_done - started
                if cycle_s > 0.150 or keys_s >= 0.080:
                    print(
                        f"UR10 slow collection loop mono_s={started:.3f} "
                        f"cycle_start_gap_ms={cycle_s * 1000:.1f} between_cycles_ms={wait_s * 1000:.1f} "
                        f"camera_check_and_input_ms={keys_s * 1000:.1f}",
                        flush=True,
                    )
            if collect_while_idle and phase != "idle" and session.phase == "idle":
                # The robot is stationary and no camera frames are being recorded.
                # Reference counting still releases frames throughout the session.
                gc.collect()
            previous_start, previous_work_end = started, time.perf_counter()
            time.sleep(max(0, period - (previous_work_end - started)))
    return 0


def main(argv=None):
    args = parse_args(argv)
    store = ThreeCameraStore(args.root, collection_contract(args))
    count = store.count
    print(f"UR10 单臂 + 三路第三视角；记录目录：{store.root}；已保存 {count}/20。")
    for name, serial in store.contract["cameras"].items():
        print(f"  {name}: {serial}，640×480@{args.camera_fps}")
    print("S/开始录制；E/保存并归位；D/丢弃并归位；H/复播最近一条；Q/退出。")
    if not args.execute:
        print("离线检查通过；未连接相机或机械臂。添加 --execute 启动。")
        return 0
    if count >= store.capacity:
        print("已存满 20 条，未连接硬件。")
        return 0

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        return run_collection(args, store)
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
