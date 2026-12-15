"""Bounded background video saves while the UR10 records the next episode."""
# ruff: noqa: RUF001

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from dataclasses import replace
import threading
import time
import uuid

from scripts import record_replay_ur10_gello as base


@dataclass
class SaveJob:
    payload: dict
    video_frames: dict
    started: float
    replay_frames: list
    future: object = None
    error: Exception | None = None


class AsyncCameraSession(base.RecordReplaySession):
    def __init__(self, backend, store, cameras, *, max_pending_saves=2, monotonic=time.perf_counter):
        if not 1 <= max_pending_saves <= 8:
            raise ValueError("max_pending_saves must be between 1 and 8")
        episodes = store.episodes()
        latest = episodes[-1] / "trajectory.json" if episodes else store.root / "latest.json"
        contract = store.contract
        super().__init__(backend, latest, contract["home_tcp_pose"], contract["control_hz"], monotonic=monotonic)
        self.store, self.cameras = store, cameras
        self.latest_replay_frames = self.saved
        self.capacity, self.saved_count = store.capacity, len(episodes)
        self.collection_label = store.display_name
        self.max_pending_saves = max_pending_saves
        self.save_jobs = deque()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ur10-task3-save")
        self.writer_failed = threading.Event()
        self.save_error = None
        self.retry_requested = False
        self.unsaved = self.video_frames = self.recording_id = None
        self.current_sealed = False
        self.capture_error = None
        self.running, self.exiting, self.closing = True, False, False
        self.closed = False
        self.replay_start_delay_s = 3.0

    @property
    def reserved_count(self):
        return self.saved_count + len(self.save_jobs)

    @property
    def progress_text(self):
        return (
            f"已保存 {self.saved_count}/{self.capacity}；剩余未保存 {max(0, self.capacity - self.saved_count)} 条；"
            f"后台待保存 {len(self.save_jobs)} 条"
        )

    def clear_capture(self):
        self.cameras.end()
        self.cameras.capture.begin([])
        self.cameras.capture.end()
        self.pending = []
        self.unsaved = self.video_frames = self.recording_id = None
        self.current_sealed = False
        self.capture_error = None

    def append_feedback(self, frame, *, source="follow", read_started_s=None):
        now = self.monotonic()
        stamp = now - self.started
        if stamp > self.pending[-1].t:
            previous = self.pending[-1].t
            self.pending.append(replace(frame, t=stamp))
            if stamp - previous > 0.15:
                read_time = (
                    f" endpoint_read_ms={(now - read_started_s) * 1000:.1f}" if read_started_s is not None else ""
                )
                print(
                    f"UR10 feedback gap mono_s={now:.3f} source={source} "
                    f"gap_ms={(stamp - previous) * 1000:.1f} t={previous:.3f}..{stamp:.3f} "
                    f"pending_saves={len(self.save_jobs)}{read_time}",
                    flush=True,
                )

    def cancel_motion(self):
        self.motion = None
        self.replay_wait_deadline = self.replay_countdown = None

    def freeze_current(self):
        if self.closing:
            self.cancel_motion()
            return
        recording = self.phase == "recording" and self.pending and not self.current_sealed
        try:
            if recording:
                # The real final sample ends the recording before servoStop's
                # blocking deceleration wait. Never adjust its timestamp later.
                read_started = self.monotonic()
                self.append_feedback(self.backend.measured(), source="final", read_started_s=read_started)
        finally:
            # A failed endpoint read must still stop the robot.
            self.backend.stop()
            if recording:
                self.cameras.end(strict=True)
                self.current_sealed = True
            self.cancel_motion()

    def finish_if_complete(self):
        if self.save_jobs:
            return
        if self.exiting:
            self.running = False
        elif self.saved_count >= self.capacity and self.phase == "idle" and not self.pending:
            print(f"{self.progress_text}。全部落盘，归位完成，退出。", flush=True)
            self.running = False

    def start_allowed(self):
        if self.reserved_count >= self.capacity:
            print(f"已保存或提交 {self.reserved_count}/{self.capacity} 条，等待后台落盘。", flush=True)
            return False
        if len(self.save_jobs) >= self.max_pending_saves:
            print(f"后台保存队列已满（{len(self.save_jobs)}/{self.max_pending_saves}），稍后按 S。", flush=True)
            return False
        return True

    def begin_after_home(self, after):
        if after == "capture_failed":
            self.phase = after
            action = "D 明确丢弃后可 S 重采" if self.capture_error else "E 重试，或 D 丢弃后 S 重采"
            print(f"已归位；当前片段未提交且仍保留在内存。{action}。", flush=True)
            return
        if after != "recording":
            super().begin_after_home(after)
            if self.phase == "idle":
                print(f"采集进度：{self.progress_text}。", flush=True)
            self.finish_if_complete()
            return
        if not self.start_allowed():
            self.phase = "idle"
            return
        self.backend.rebase(for_teleop=True)
        self.cameras.begin()
        initial = self.backend.measured()
        self.started = self.monotonic()
        self.pending = [replace(initial, t=0.0)]
        self.recording_id = uuid.uuid4().hex
        self.current_sealed = False
        self.phase = "recording"
        print(
            f"录制中：{self.collection_label}；{self.progress_text}。",
            flush=True,
        )

    def input_unavailable(self, error):
        if self.exiting:
            return
        stop_requested_s = self.monotonic()
        self.freeze_current()
        if self.phase != "input_failed" or str(error) != self.last_input_error:
            if self.pending:
                print(
                    f"遥操输入不可用，已停止并保留当前片段：{error}。"
                    f" 指令 {self.store.contract['instruction_id']}，录制 {self.pending[-1].t:.2f} 秒，"
                    f" mono_s={stop_requested_s:.3f}。E 保存片段，D 丢弃。",
                    flush=True,
                )
            else:
                print(f"遥操输入不可用：{error}", flush=True)
        self.phase = "save_failed" if self.save_error else "input_failed"
        self.last_input_error = str(error)

    def write_job(self, job):
        if self.writer_failed.is_set():
            raise RuntimeError("earlier save failed; this queued episode has not been written")
        try:
            return self.store.save(job.payload, job.video_frames, job.started)
        except BaseException:
            self.writer_failed.set()
            raise

    def save(self):
        if not self.save_allowed():
            return False
        if self.capture_error:
            print(f"当前片段校验已失败：{self.capture_error}。重复 E 无法修复；D 明确丢弃后可 S 重采。", flush=True)
            return True
        if self.phase == "recording" and not self.current_sealed:
            self.freeze_current()
        if len(self.save_jobs) >= self.max_pending_saves:
            self.phase = "input_failed"
            print("后台队列已满，当前片段已保留；空出位置后再按 E。", flush=True)
            return True
        try:
            if self.unsaved is None:
                payload = base.trajectory_payload(self.pending, self.home, self.control_hz)
                left, right = max(
                    zip(self.pending, self.pending[1:], strict=False), key=lambda pair: pair[1].t - pair[0].t
                )
                if right.t - left.t > 0.15:
                    raise ValueError(
                        "单臂反馈采样间隔超过 0.15 秒；"
                        f"最大间隔 {(right.t - left.t) * 1000:.1f}ms，位于 t={left.t:.3f}～{right.t:.3f}s"
                    )
                payload.update(recording_id=self.recording_id, robot_type="ur10_gello", duration_s=self.pending[-1].t)
                self.unsaved = payload
            if self.video_frames is None:
                self.video_frames = self.cameras.capture.snapshot()[0]
            job = SaveJob(self.unsaved, self.video_frames, self.started, list(self.pending))
            job.future = self.executor.submit(self.write_job, job)
            self.save_jobs.append(job)
            self.clear_capture()
            print(f"已提交后台保存；{self.progress_text}。立即归位，归位后可按 S 继续。", flush=True)
        except (OSError, ValueError) as exc:
            self.capture_error = str(exc) if isinstance(exc, ValueError) else None
            self.phase = "capture_failed"
            action = "D 明确丢弃后可 S 重采" if self.capture_error else "E 可重试，D 可丢弃"
            print(f"当前片段未提交：{exc}。片段仍保留，正在归位；{action}。", flush=True)
            self.return_home("capture_failed")
            return True
        self.return_home()
        return True

    def retry_saves(self):
        self.retry_requested = True
        print("已请求重试后台失败条目，原始缓存保留。", flush=True)

    def recover_phase(self):
        if self.phase != "save_failed" or self.save_jobs:
            return
        self.save_error = None
        self.writer_failed.clear()
        if self.pending:
            self.phase = "input_failed"
            print("后台已恢复；刚才暂停的片段仍保留，E 保存或 D 丢弃。", flush=True)
        elif self.exiting:
            self.finish_if_complete()
        elif not self.closing:
            self.return_home()

    def poll_save(self):
        if self.retry_requested and all(j.future.done() for j in self.save_jobs):
            self.writer_failed.clear()
            self.save_error = None
            self.retry_requested = False
            for job in self.save_jobs:
                job.error = None
                job.future = self.executor.submit(self.write_job, job)
        while self.save_jobs and self.save_jobs[0].future.done():
            job = self.save_jobs[0]
            try:
                path = job.future.result()
            except Exception as exc:
                if job.error is None:
                    job.error = exc
                    self.save_error = str(exc)
                    self.freeze_current()
                    self.phase = "save_failed"
                    print(
                        f"后台保存失败，已暂停且保留缓存：{exc}。E 重试；D 先丢弃当前片段，再按 D 可明确丢弃失败条。",
                        flush=True,
                    )
                return
            self.save_jobs.popleft()
            self.saved_count += 1
            self.path = path / "trajectory.json"
            self.latest_replay_frames = job.replay_frames
            print(f"保存成功：{self.progress_text}；目录：{path}。", flush=True)
        self.recover_phase()
        self.finish_if_complete()

    def discard(self):
        self.backend.stop()
        self.cancel_motion()
        if self.pending:
            self.clear_capture()
            print("当前未提交片段已丢弃；已按 E 提交的条目不撤销。", flush=True)
            if self.save_error or self.phase == "save_failed":
                self.phase = "save_failed"
                return
        elif self.phase == "save_failed" and self.save_jobs:
            job = self.save_jobs[0]
            if job.error is None:
                print("后台正在重试，等待结果后再处理。", flush=True)
                return
            self.save_jobs.popleft()
            print(f"已明确丢弃失败条 {job.payload['recording_id']}，不增加落盘条数。", flush=True)
            self.save_error = None
            if self.save_jobs:
                self.retry_requested = True
                return
            self.writer_failed.clear()
        if self.exiting:
            self.phase = "draining"
            self.finish_if_complete()
        else:
            self.return_home()

    def request_exit(self):
        self.backend.stop()
        self.cancel_motion()
        self.clear_capture()
        self.exiting = True
        if self.save_error or self.phase == "save_failed":
            self.phase = "save_failed"
            print("后台有失败条，缓存仍保留。请 E 重试或 D 明确丢弃；处理完后退出。", flush=True)
        else:
            self.phase = "draining"
            print(f"等待 {len(self.save_jobs)} 条已提交数据落盘后退出。", flush=True)
        self.finish_if_complete()

    def tick(self, keys):
        keys = {k.lower() for k in keys}
        self.poll_save()
        if not self.running:
            return False
        if "q" in keys:
            if "e" in keys and "d" not in keys and self.pending and self.phase != "save_failed":
                self.save()
            self.request_exit()
            return self.running
        if not self.exiting:
            self.cameras.check()
        if "d" in keys:
            self.discard()
            return self.running
        if self.phase == "save_failed":
            if "e" in keys:
                if self.save_error:
                    self.retry_saves()
                else:
                    print("后台重试处理中，缓存仍保留。", flush=True)
            return self.running
        if self.exiting:
            return self.running
        if "e" in keys:
            if self.pending and self.phase in {"recording", "input_failed", "capture_failed"}:
                if self.save() is not False:
                    return self.running
                # An ignored E must still run this cycle's normal feedback/control.
                keys.discard("e")
            else:
                return self.running
        if "s" in keys:
            if self.pending or self.phase == "recording":
                print("请先 E 保存或 D 丢弃当前片段。", flush=True)
            elif self.phase != "homing" and self.start_allowed() and self.backend.teleop_ready():
                self.return_home("recording")
            return self.running
        if "h" in keys and self.pending:
            print("请先处理当前片段，再复播已落盘轨迹。", flush=True)
            return True
        if "h" in keys and self.phase in {"idle", "home_failed", "replay_failed", "input_failed"}:
            # Keep a replay fixed even if another episode commits during alignment.
            self.saved = self.latest_replay_frames
        if self.phase == "recording":
            self.append_feedback(self.backend.follow())
            return True
        return super().tick(keys & {"h"}) and self.running

    def close(self):
        if self.closed:
            return
        self.closing = True
        try:
            if self.retry_requested:
                for job in self.save_jobs:
                    with suppress(Exception):
                        job.future.result()
                self.poll_save()
            self.executor.shutdown(wait=True)
            self.poll_save()
            if self.save_jobs:
                ids = [j.payload["recording_id"] for j in self.save_jobs]
                raise RuntimeError(f"submitted episodes did not finish saving: {ids}")
        finally:
            self.clear_capture()
            self.closed = True
