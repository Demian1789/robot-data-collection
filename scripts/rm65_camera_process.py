"""One persistent process per camera, bounded shared-memory RGB frame rings."""

from contextlib import suppress
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import queue
import threading
import time

import numpy as np

from scripts.rm65_camera_errors import CameraStreamError, CaptureBudgetExceeded


SHAPE = (480, 640, 3)
SLOTS = 8


def check_usb_video_bindings(root=Path("/sys/bus/usb/devices")):
    """Reject failed kernel UVC probes without asking the SDK to reopen devices."""
    for device in root.iterdir():
        if ":" in device.name:
            continue
        try:
            if (device / "idVendor").read_text().strip() != "8086" or (
                    device / "idProduct").read_text().strip() not in ("0b07", "0b3a"):
                continue
            for interface in device.glob(device.name + ":*"):
                if ((interface / "bInterfaceClass").read_text().strip() == "0e" and
                        (interface / "bInterfaceSubClass").read_text().strip() == "01" and
                        not (interface / "driver").exists()):
                    raise CameraStreamError(f"USB {device.name}: UVC interface {interface.name} "
                                            "has no driver after kernel initialization failure; "
                                            "restore camera power/cable connection before retrying")
        except FileNotFoundError:
            # A device disappearing while sysfs is read will fail serial validation.
            continue


def camera_worker(name, serial, fps, memory_name, stamps, head, lock, stop, events):
    import pyrealsense2 as rs

    memory = SharedMemory(name=memory_name)
    slots = len(stamps)
    frames = np.ndarray((slots, *SHAPE), dtype=np.uint8, buffer=memory.buf)
    pipeline = rs.pipeline()
    started = False
    try:
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.color, SHAPE[1], SHAPE[0], rs.format.rgb8, fps)
        print(f"CAMERA OPEN: {name} serial={serial} 640x480@{fps}", flush=True)
        pipeline.start(config)
        started = True
        print(f"CAMERA STREAMING: {name} serial={serial}", flush=True)
        while not stop.is_set():
            try:
                frame = pipeline.wait_for_frames(1000).get_color_frame()
            except RuntimeError as exc:
                if "Frame didn't arrive within" in str(exc):
                    continue
                raise
            if not frame:
                continue
            stamp = time.perf_counter()
            image = np.asanyarray(frame.get_data())
            with lock:
                number = head.value + 1
                slot = (number - 1) % slots
                frames[slot] = image
                stamps[slot] = stamp
                head.value = number
    except BaseException as exc:
        if not stop.is_set():
            events.put({"name": name, "serial": serial, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        if started:
            with suppress(Exception):
                pipeline.stop()
        memory.close()


class ProcessCameras:
    independent_io = True
    ring_slots = SLOTS

    def __init__(self, serials, capture, max_bytes, *, fps=30):
        self.serials, self.capture, self.max_bytes, self.fps = serials, capture, max_bytes, fps
        self.context = mp.get_context("spawn")
        self.stop = self.context.Event()
        self.events = self.context.Queue()
        self.channels = {}
        self.latest = {}
        self.error = None
        self.recording = False
        self.active_bytes = 0
        self.close_lock = threading.Lock()
        self.closed = False

    def _read(self, name, copy_frames):
        channel = self.channels[name]
        if not channel["lock"].acquire(timeout=.02):
            raise CameraStreamError(f"{name} (serial={self.serials[name]}): frame buffer lock timeout")
        try:
            head = channel["head"].value
            slots = self.ring_slots
            if head:
                self.latest[name] = channel["stamps"][(head - 1) % slots]
            if not copy_frames:
                channel["cursor"] = head
                return []
            if head - channel["cursor"] > slots:
                raise CameraStreamError(f"{name}: camera frame ring overrun; episode discarded")
            result = [(channel["stamps"][(number - 1) % slots],
                       channel["frames"][(number - 1) % slots].copy())
                      for number in range(channel["cursor"] + 1, head + 1)]
            channel["cursor"] = head
            return result
        finally:
            channel["lock"].release()

    def connect(self):
        # Resolving an absent serial in pipeline.start can repeatedly re-enumerate
        # devices inside the SDK. Reject a stale configuration before any stream.
        check_usb_video_bindings()
        import pyrealsense2 as rs
        connected = {device.get_info(rs.camera_info.serial_number)
                     for device in rs.context().query_devices()}
        missing = [f"{name} ({serial})" for name, serial in self.serials.items()
                   if serial not in connected]
        if missing:
            raise CameraStreamError(f"configured cameras not connected: {', '.join(missing)}; "
                                    f"connected serials: {', '.join(sorted(connected))}")
        for name, serial in self.serials.items():
            memory = SharedMemory(create=True, size=self.ring_slots * int(np.prod(SHAPE)))
            channel = {"memory": memory,
                       "frames": np.ndarray((self.ring_slots, *SHAPE), dtype=np.uint8, buffer=memory.buf),
                       "stamps": self.context.RawArray("d", self.ring_slots),
                       "head": self.context.RawValue("Q", 0),
                       "lock": self.context.Lock(), "cursor": 0}
            self.channels[name] = channel
            process = self.context.Process(target=camera_worker, args=(
                name, serial, self.fps, memory.name, channel["stamps"], channel["head"],
                channel["lock"], self.stop, self.events))
            channel["process"] = process
            process.start()
            # Start sequentially: finish one device's initialization before the next.
            deadline = time.perf_counter() + 12.
            while not channel["head"].value:
                self._check_errors()
                if not process.is_alive():
                    raise CameraStreamError(f"{name} (serial={serial}): worker exited before first frame")
                if self.stop.wait(.02) or time.perf_counter() >= deadline:
                    raise CameraStreamError(f"{name} (serial={serial}): no startup frame within 12s")
        self.check()

    def _check_errors(self):
        while True:
            try:
                item = self.events.get_nowait()
            except queue.Empty:
                break
            self.error = f"{item['name']} (serial={item['serial']}): {item['error']}"
        if self.error:
            raise CameraStreamError(self.error)

    def _drain(self):
        for name in self.channels:
            for stamp, image in self._read(name, self.recording):
                self.active_bytes += image.nbytes
                if self.active_bytes > self.max_bytes:
                    raise CaptureBudgetExceeded("episode camera memory budget exceeded; episode discarded")
                self.capture.add_camera_frame(name, stamp, image)

    def check(self):
        self._check_errors()
        self._drain()
        now = time.perf_counter()
        for name, channel in self.channels.items():
            if not channel["process"].is_alive():
                raise CameraStreamError(f"{name} (serial={self.serials[name]}): worker exited")
            if now - self.latest.get(name, 0) >= .5:
                raise CameraStreamError(f"{name} (serial={self.serials[name]}): no fresh frame for "
                                        f"{now - self.latest.get(name, now):.2f}s")

    def begin(self):
        self.check()
        self.active_bytes = 0
        self.capture.begin(list(self.serials))
        self.recording = True

    def end(self, *, strict=False):
        try:
            if self.recording:
                self._drain()
        except (CameraStreamError, CaptureBudgetExceeded):
            if strict:
                raise
        finally:
            self.recording = False
            self.capture.end()

    def close(self):
        self.stop.set()
        with self.close_lock:
            if self.closed:
                return
            for channel in self.channels.values():
                process = channel.get("process")
                if process is not None and process.pid is not None:
                    process.join(3)
                    if process.is_alive():
                        process.terminate()
                        process.join(2)
                channel["frames"] = None
                channel["memory"].close()
                with suppress(FileNotFoundError):
                    channel["memory"].unlink()
            self.events.close()
            self.closed = True
