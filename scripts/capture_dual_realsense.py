#!/usr/bin/env python3
"""Capture one RGB image from the UR10 wrist and third-person RealSense cameras."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sys
import tomllib
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "config/common/ur10-gamepad-collection.toml"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "captures/dual_realsense"


@dataclass(frozen=True)
class CameraSettings:
    wrist_serial: str
    third_serial: str
    width: int
    height: int
    fps: int


def load_camera_settings(path: Path) -> CameraSettings:
    with path.open("rb") as config_file:
        document = tomllib.load(config_file)
    try:
        camera = document["camera"]
        return CameraSettings(
            wrist_serial=str(camera["wrist_serial"]),
            third_serial=str(camera["third_serial"]),
            width=int(camera["width"]),
            height=int(camera["height"]),
            fps=int(camera["fps"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid [camera] settings in {path}: {exc}") from exc


def available_serials(rs: Any) -> set[str]:
    return {device.get_info(rs.camera_info.serial_number) for device in rs.context().query_devices()}


def capture_named_frames(
    rs: Any,
    settings: CameraSettings,
    requested: dict[str, str],
    *,
    warmup_frames: int,
    timeout_ms: int,
) -> dict[str, Any]:
    connected = available_serials(rs)
    missing = [f"{name}={serial}" for name, serial in requested.items() if serial not in connected]
    if missing:
        shown = ", ".join(sorted(connected)) or "none"
        raise RuntimeError(f"RealSense camera(s) not found: {', '.join(missing)}; connected serials: {shown}")

    pipelines: dict[str, Any] = {}
    started: list[Any] = []
    try:
        for name, serial in requested.items():
            pipeline = rs.pipeline()
            config = rs.config()
            config.enable_device(serial)
            config.enable_stream(
                rs.stream.color,
                settings.width,
                settings.height,
                rs.format.bgr8,
                settings.fps,
            )
            pipeline.start(config)
            pipelines[name] = pipeline
            started.append(pipeline)

        # Both streams are running while each queue is drained, so the final
        # reads below return recent frames from both cameras.
        for pipeline in pipelines.values():
            for _ in range(warmup_frames):
                pipeline.wait_for_frames(timeout_ms)

        frames: dict[str, Any] = {}
        for name, pipeline in pipelines.items():
            color_frame = pipeline.wait_for_frames(timeout_ms).get_color_frame()
            if not color_frame:
                raise RuntimeError(f"{name} camera returned no RGB frame")
            frames[name] = color_frame
        return frames
    finally:
        for pipeline in reversed(started):
            pipeline.stop()


def capture_frames(
    rs: Any,
    settings: CameraSettings,
    *,
    warmup_frames: int,
    timeout_ms: int,
) -> dict[str, Any]:
    return capture_named_frames(
        rs,
        settings,
        {"third": settings.third_serial, "wrist": settings.wrist_serial},
        warmup_frames=warmup_frames,
        timeout_ms=timeout_ms,
    )


def save_frames(frames: dict[str, Any], output_dir: Path, *, overwrite: bool) -> list[Path]:
    import numpy as np
    from PIL import Image

    names = list(frames)
    paths = [output_dir / f"{name}.png" for name in names]
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"refusing to overwrite {', '.join(str(path) for path in existing)}; pass --overwrite to replace them"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    temporary_paths: list[Path] = []
    try:
        for name, path in zip(names, paths, strict=True):
            bgr = np.asanyarray(frames[name].get_data())
            if bgr.ndim != 3 or bgr.shape[2] != 3:
                raise RuntimeError(f"unexpected {name} frame shape: {bgr.shape}")
            temporary = path.with_suffix(".png.tmp")
            Image.fromarray(bgr[:, :, ::-1]).save(temporary, format="PNG")
            temporary_paths.append(temporary)
        for temporary, path in zip(temporary_paths, paths, strict=True):
            temporary.replace(path)
        return paths
    finally:
        for temporary in temporary_paths:
            temporary.unlink(missing_ok=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture one image each from the UR10 wrist and third-person RealSense cameras."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="TOML file containing [camera] settings")
    parser.add_argument("--output-dir", type=Path, help="exact directory for third.png and wrist.png")
    parser.add_argument("--wrist-serial", help="override the wrist camera serial number")
    parser.add_argument("--third-serial", help="override the third-person camera serial number")
    parser.add_argument("--width", type=int, help="override RGB width")
    parser.add_argument("--height", type=int, help="override RGB height")
    parser.add_argument("--fps", type=int, help="override camera frame rate")
    parser.add_argument(
        "--all-connected",
        action="store_true",
        help="capture every connected RealSense; unknown devices are named by serial number",
    )
    parser.add_argument("--warmup-frames", type=int, default=30, help="frames to discard per camera (default: 30)")
    parser.add_argument("--timeout-ms", type=int, default=5000, help="per-frame timeout in milliseconds")
    parser.add_argument("--overwrite", action="store_true", help="replace third.png/wrist.png if they exist")
    args = parser.parse_args(argv)
    for name in ("width", "height", "fps", "timeout_ms"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.warmup_frames < 0:
        parser.error("--warmup-frames must be non-negative")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    settings = load_camera_settings(args.config)
    settings = CameraSettings(
        wrist_serial=args.wrist_serial or settings.wrist_serial,
        third_serial=args.third_serial or settings.third_serial,
        width=args.width or settings.width,
        height=args.height or settings.height,
        fps=args.fps or settings.fps,
    )
    output_dir = args.output_dir
    if output_dir is None:
        stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        output_dir = DEFAULT_OUTPUT_ROOT / stamp

    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        raise RuntimeError(
            "pyrealsense2 is not installed in this Python environment; run with the project's pi05 Python"
        ) from exc

    if args.all_connected:
        connected = available_serials(rs)
        if not connected:
            raise RuntimeError("no connected RealSense cameras found")
        roles_by_serial = {
            settings.third_serial: "third",
            settings.wrist_serial: "wrist",
        }
        requested = {roles_by_serial.get(serial, f"camera_{serial}"): serial for serial in sorted(connected)}
        frames = capture_named_frames(
            rs,
            settings,
            requested,
            warmup_frames=args.warmup_frames,
            timeout_ms=args.timeout_ms,
        )
    else:
        frames = capture_frames(rs, settings, warmup_frames=args.warmup_frames, timeout_ms=args.timeout_ms)
    paths = save_frames(frames, output_dir.resolve(), overwrite=args.overwrite)
    for name, path in zip(frames, paths, strict=True):
        print(f"Saved {name}: {path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
