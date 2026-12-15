"""Transactional camera and trajectory storage for collection episodes."""

from contextlib import suppress
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

CAPACITY = 20
EPISODE_NAME = re.compile(r"episode_(\d{4})")


def atomic_save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            with suppress(FileNotFoundError):
                temporary.unlink()


def camera_samples(samples, start, duration, max_gap=0.15, *, camera_name="ego"):
    """Keep native frames in the shared recording interval; never invent frames."""
    frames = [sample for sample in samples if 0 <= sample.timestamp_s - start <= duration]
    times = [sample.timestamp_s - start for sample in frames]
    if len(frames) < 2:
        raise ValueError(f"{camera_name}: at least two video frames required")
    gaps = np.diff([0.0, *times, duration])
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0) or np.max(gaps) > max_gap:
        raise ValueError(f"{camera_name}: non-monotonic timestamps or camera gap > {max_gap}s; not saved")
    return frames, times


def encode_video(path, frames, times, fps):
    """H.264 with host receipt timestamps as PTS, including actual frame gaps."""
    import av

    clock = Fraction(1, 1_000_000)
    shape = frames[0].value.shape
    with av.open(str(path), "w") as video:
        stream = video.add_stream(
            "libx264", rate=fps, options={"crf": "23", "preset": "veryfast", "threads": "2", "bf": "0"}
        )
        stream.width, stream.height = shape[1], shape[0]
        stream.pix_fmt = "yuv420p"
        stream.time_base = stream.codec_context.time_base = clock
        for sample, stamp in zip(frames, times, strict=True):
            image = sample.value
            if image.shape != shape or image.dtype != np.uint8 or image.ndim != 3 or shape[2] != 3:
                raise ValueError("ego frames must be identically sized uint8 RGB images")
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = round(stamp / clock), clock
            for packet in stream.encode(frame):
                video.mux(packet)
        for packet in stream.encode():
            video.mux(packet)
    # Verify the committed video really contains every input frame at its native time.
    with av.open(str(path)) as video:
        actual = [float(frame.pts * frame.time_base) for frame in video.decode(video=0)]
    if len(actual) != len(times) or not np.allclose(actual, times, rtol=0, atol=0.002):
        raise ValueError("ego encoded frame count/timestamps do not match capture")


def sync_directory(path):
    handle = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


class EpisodeStore:
    def __init__(self, root, contract):
        self.root, self.contract = Path(root).resolve(), contract
        self.capacity = contract.get("capacity", CAPACITY)
        if isinstance(self.capacity, bool) or not isinstance(self.capacity, int) or not 1 <= self.capacity <= 9999:
            raise ValueError("collection capacity must be an integer between 1 and 9999")

    def episodes(self):
        if not self.root.exists():
            return []
        manifest = self.root / "collection.json"
        entries = list(self.root.iterdir())
        if not manifest.exists():
            if entries:
                raise ValueError(f"output folder is not a camera/trajectory collection: {self.root}")
            return []
        if json.loads(manifest.read_text()) != self.contract:
            raise ValueError("existing collection hardware/camera/mode differs; use another --root")
        result = []
        for path in entries:
            match = EPISODE_NAME.fullmatch(path.name)
            if match is None:
                if path == manifest or path.name.startswith(".pending-"):
                    continue
                raise ValueError(f"unrecognised file in episode folder: {path}")
            if not 1 <= int(match[1]) <= self.capacity or not path.is_dir():
                raise ValueError(f"invalid episode slot: {path}")
            if any(not (path / name).is_file() or not (path / name).stat().st_size for name in self.files):
                raise ValueError(f"incomplete committed episode: {path}")
            result.append(path)
        return sorted(result)

    @property
    def count(self):
        return len(self.episodes())

    def initialize(self):
        self.episodes()
        self.root.mkdir(parents=True, exist_ok=True)
        if not (self.root / "collection.json").exists():
            atomic_save(self.root / "collection.json", self.contract)
            sync_directory(self.root)

    def latest(self):
        episodes = self.episodes()
        return json.loads((episodes[-1] / "trajectory.json").read_text()) if episodes else None

    def save(self, trajectory, samples, start, *, encoder=encode_video):
        episodes = self.episodes()
        recording_id = trajectory["recording_id"]
        if not isinstance(recording_id, str) or not recording_id:
            raise ValueError("recording_id must be a nonempty string")
        # A retry after a successful rename but failed directory fsync must not
        # create a duplicate episode or consume another slot.
        for path in episodes:
            if json.loads((path / "episode.json").read_text()).get("recording_id") == recording_id:
                sync_directory(self.root)
                return path
        if len(episodes) >= self.capacity:
            raise ValueError(f"all {self.capacity} episode slots are already saved")
        occupied = {path.name for path in episodes}
        index = next(i for i in range(1, self.capacity + 1) if f"episode_{i:04d}" not in occupied)
        destination = self.root / f"episode_{index:04d}"
        pending = Path(tempfile.mkdtemp(prefix=".pending-", dir=self.root))
        try:
            self.write_files(pending, trajectory, samples, start, index, encoder)
            for name in self.files:
                with (pending / name).open("rb") as stream:
                    os.fsync(stream.fileno())
            sync_directory(pending)
            if destination.exists():
                raise FileExistsError(destination)
            os.rename(pending, destination)
            sync_directory(self.root)
        finally:
            if pending.exists():
                shutil.rmtree(pending)
        return destination
