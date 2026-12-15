from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

SCRIPT = Path(__file__).with_name("capture_dual_realsense.py")
SPEC = importlib.util.spec_from_file_location("capture_dual_realsense", SCRIPT)
assert SPEC is not None
assert SPEC.loader is not None
capture = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = capture
SPEC.loader.exec_module(capture)


class FakeFrame:
    def __init__(self, value: int) -> None:
        self.value = value

    def get_data(self) -> np.ndarray:
        return np.full((2, 3, 3), [self.value, 0, 255 - self.value], dtype=np.uint8)


class FakePipeline:
    def __init__(self, owner: FakeRS) -> None:
        self.owner = owner
        self.serial = ""
        self.stopped = False

    def start(self, config: SimpleNamespace) -> None:
        self.serial = config.serial

    def wait_for_frames(self, timeout_ms: int) -> SimpleNamespace:
        assert timeout_ms > 0
        value = 10 if self.serial == "third-serial" else 20
        return SimpleNamespace(get_color_frame=lambda: FakeFrame(value))

    def stop(self) -> None:
        self.stopped = True


class FakeRS:
    camera_info = SimpleNamespace(serial_number="serial_number")
    stream = SimpleNamespace(color="color")
    format = SimpleNamespace(bgr8="bgr8")

    def __init__(self) -> None:
        self.pipelines: list[FakePipeline] = []

    def context(self) -> SimpleNamespace:
        devices = [
            SimpleNamespace(get_info=lambda _: "third-serial"),
            SimpleNamespace(get_info=lambda _: "wrist-serial"),
        ]
        return SimpleNamespace(query_devices=lambda: devices)

    def pipeline(self) -> FakePipeline:
        pipeline = FakePipeline(self)
        self.pipelines.append(pipeline)
        return pipeline

    def config(self) -> SimpleNamespace:
        config = SimpleNamespace(serial="")
        config.enable_device = lambda serial: setattr(config, "serial", serial)
        config.enable_stream = lambda *_: None
        return config


def settings() -> capture.CameraSettings:
    return capture.CameraSettings(
        wrist_serial="wrist-serial",
        third_serial="third-serial",
        width=320,
        height=240,
        fps=30,
    )


def test_capture_and_save_two_rgb_images(tmp_path: Path) -> None:
    rs = FakeRS()
    frames = capture.capture_frames(rs, settings(), warmup_frames=2, timeout_ms=100)

    assert set(frames) == {"third", "wrist"}
    assert all(pipeline.stopped for pipeline in rs.pipelines)

    paths = capture.save_frames(frames, tmp_path, overwrite=False)

    assert paths == [tmp_path / "third.png", tmp_path / "wrist.png"]
    assert np.asarray(Image.open(paths[0]))[0, 0].tolist() == [245, 0, 10]
    assert np.asarray(Image.open(paths[1]))[0, 0].tolist() == [235, 0, 20]
    with pytest.raises(FileExistsError):
        capture.save_frames(frames, tmp_path, overwrite=False)


def test_missing_camera_is_reported_before_streams_start() -> None:
    rs = FakeRS()
    rs.context = lambda: SimpleNamespace(query_devices=lambda: [SimpleNamespace(get_info=lambda _: "third-serial")])

    with pytest.raises(RuntimeError, match="wrist=wrist-serial"):
        capture.capture_frames(rs, settings(), warmup_frames=0, timeout_ms=100)
    assert rs.pipelines == []
