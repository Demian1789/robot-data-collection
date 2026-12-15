import threading
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.preview_ur10_task3_cameras import CameraSession
from scripts.preview_ur10_task3_cameras import PreviewCameras
from scripts.preview_ur10_task3_cameras import PreviewState
from scripts.rm65_camera_process import SLOTS


def test_preview_keeps_latest_frame_after_consumer_falls_behind():
    cameras = PreviewCameras({"third": "123"})
    ring = np.zeros((SLOTS, 2, 2, 3), dtype=np.uint8)
    ring[(100 - 1) % SLOTS].fill(73)
    cameras.channels["third"] = {
        "head": SimpleNamespace(value=100),
        "stamps": [12.0] * SLOTS,
        "frames": ring,
        "lock": threading.Lock(),
        "cursor": 0,
    }
    cameras._drain()  # noqa: SLF001
    assert cameras.images["third"][0:2] == (100, 12.0)
    assert np.all(cameras.images["third"][2] == 73)
    ring.fill(0)
    assert np.all(cameras.images["third"][2] == 73)
    assert cameras.active_bytes == 0
    cameras.events.close()


def test_partial_camera_start_failure_releases_started_devices():
    class PartialCameras:
        closed = False

        def connect(self):
            raise RuntimeError("fourth camera unavailable")

        def close(self):
            self.closed = True

    cameras = PartialCameras()
    with pytest.raises(RuntimeError, match="fourth camera"), CameraSession(cameras):
        pytest.fail("failed connection cannot enter preview")
    assert cameras.closed


def test_status_marks_a_frozen_view_as_not_ready():
    state = PreviewState({"third": "1", "side_left": "2", "side_right": "3", "wrist": "4"})
    for name in state.serials:
        state.frames[name] = (10, 100.0, b"jpeg")
    assert state.status(now=100.1)["ready"]
    state.frames["wrist"] = (10, 99.0, b"old jpeg")
    status = state.status(now=100.1)
    assert not status["ready"]
    assert next(v for v in status["views"] if v["name"] == "wrist")["fresh"] is False


def test_camera_fault_invalidates_all_live_indicators():
    state = PreviewState({"third": "1", "side_left": "2", "side_right": "3", "wrist": "4"})
    for name in state.serials:
        state.frames[name] = (10, 100.0, b"jpeg")
    state.error = "camera worker exited"
    status = state.status(now=100.01)
    assert not status["ready"]
    assert all(not v["fresh"] for v in status["views"])
