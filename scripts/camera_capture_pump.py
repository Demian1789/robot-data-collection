"""Drain camera rings outside the robot servo loop and surface failures promptly."""

import threading
import time

from scripts.rm65_camera_errors import CameraStreamError


class CameraCapturePump:
    def __init__(self, cameras):
        self.cameras = cameras
        self.capture = cameras.capture
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.thread = None
        self.error = None
        self.last_check = 0.0

    @property
    def recording(self):
        return self.cameras.recording

    def connect(self):
        self.cameras.connect()
        self.last_check = time.perf_counter()
        self.thread = threading.Thread(target=self.run, name="three-camera-capture", daemon=True)
        self.thread.start()

    def run(self):
        try:
            while not self.stop.is_set():
                with self.lock:
                    self.cameras.check()
                    self.last_check = time.perf_counter()
                self.stop.wait(0.005)
        except Exception as exc:
            self.error = exc

    def check(self):
        # Never copy images or wait for a camera lock in the servo loop.
        if self.error is not None:
            raise self.error
        if self.thread is None or not self.thread.is_alive() or time.perf_counter() - self.last_check > 0.5:
            raise CameraStreamError("camera capture pump stopped or stalled")

    def begin(self):
        with self.lock:
            self.check()
            self.cameras.begin()

    def end(self, *, strict=False):
        with self.lock:
            try:
                if strict:
                    self.check()
            finally:
                self.cameras.end(strict=strict)

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(2.0)
            if self.thread.is_alive():
                raise CameraStreamError("camera capture pump did not stop")
        self.cameras.close()
