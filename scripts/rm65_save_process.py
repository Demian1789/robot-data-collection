"""Run LeRobot statistics, Arrow Map and encoding outside the control interpreter."""

from __future__ import annotations

import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, suppress


def preserve_episode_stats_order(dataset):
    """Match the original PNG writer's feature/column order in episode metadata."""
    original = dataset.meta.save_episode

    def save_episode(episode_index, episode_length, episode_tasks, episode_stats, episode_metadata):
        ordered = {key: episode_stats[key] for key in dataset.features if key in episode_stats}
        ordered.update({key: value for key, value in episode_stats.items() if key not in ordered})
        return original(episode_index, episode_length, episode_tasks, ordered, episode_metadata)

    dataset.meta.save_episode = save_episode


class DirectVideoEncoder:
    """LeRobot streaming interface, with synchronous, lossless frame delivery.

    Runs only in the save child. No queue can silently drop a frame, and all
    streams must have the expected frame count before metadata is committed.
    """
    def __init__(self, fps, expected_frames):
        from lerobot.datasets.compute_stats import sample_indices
        self.fps = fps
        self.expected_frames = expected_frames
        self.sample_indices = set(sample_indices(expected_frames))
        self.views = {}
        self.temporary = None
        self.active = False

    def start_episode(self, video_keys, temp_dir):
        if self.active:
            raise RuntimeError('direct encoder already active')
        self.temporary = tempfile.TemporaryDirectory(prefix='rm65-direct-video-', dir=temp_dir)
        # LeRobot removes each temporary video's parent after moving it.
        self.views = {key: dict(path=Path(self.temporary.name)/key/'video.mp4',
                               container=None, stream=None, count=0, images=[])
                      for key in video_keys}
        self.active = True

    def feed_frame(self, video_key, image):
        import av
        import numpy as np
        from fractions import Fraction
        from lerobot.datasets.compute_stats import auto_downsample_height_width
        if not self.active:
            raise RuntimeError('direct encoder is not active')
        view = self.views[video_key]
        if view['count'] >= self.expected_frames:
            raise RuntimeError('too many frames sent to direct encoder')
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError('direct encoder requires HWC uint8 RGB')
        if view['container'] is None:
            view['path'].parent.mkdir(parents=True, exist_ok=True)
            view['container'] = av.open(str(view['path']), 'w')
            # Match existing H.264 quality/keyframe settings and thread budget.
            stream = view['container'].add_stream('h264', rate=self.fps,
                                                 options={'g': '2', 'crf': '30', 'threads': '2'})
            stream.width, stream.height = image.shape[1], image.shape[0]
            stream.pix_fmt = 'yuv420p'
            stream.time_base = Fraction(1, self.fps)
            view['stream'] = stream
        frame = av.VideoFrame.from_ndarray(image, format='rgb24')
        frame.pts = view['count']
        frame.time_base = Fraction(1, self.fps)
        for packet in view['stream'].encode(frame):
            view['container'].mux(packet)
        if view['count'] in self.sample_indices:
            # Use the same sampling/downsampling as PNG-based episode stats.
            view['images'].append(auto_downsample_height_width(image.transpose(2, 0, 1)).copy())
        view['count'] += 1

    def finish_episode(self):
        import av
        import numpy as np
        from lerobot.datasets.compute_stats import get_feature_stats
        if not self.active:
            raise RuntimeError('direct encoder is not active')
        result = {}
        for key, view in self.views.items():
            if view['count'] != self.expected_frames:
                raise RuntimeError(f'{key}: direct encoder frame count mismatch')
            for packet in view['stream'].encode():
                view['container'].mux(packet)
            view['container'].close()
            view['container'] = None
            with av.open(str(view['path'])) as video:
                stream = video.streams.video[0]
                duration = float(stream.duration * stream.time_base) if stream.duration else 0.
                if (stream.frames != self.expected_frames
                        or abs(duration-self.expected_frames/self.fps) > 1e-5):
                    raise RuntimeError(f'{key}: encoded video frame count/duration mismatch')
            stats = get_feature_stats(np.stack(view['images']), axis=(0, 2, 3), keepdims=True)
            view['images'].clear()
            result[key] = (view['path'], stats)
        self.active = False
        return result

    def close(self):
        for view in self.views.values():
            if view['container'] is not None:
                view['container'].close()
                view['container'] = None
            view['images'].clear()
        if self.temporary is not None:
            self.temporary.cleanup()
            self.temporary = None
        self.active = False

    cancel_episode = close


def commit_episode(dataset, raw, prepared=None):
    """Only the serialized save thread may call this; no large images are pickled."""
    had_image_writer = dataset.image_writer is not None
    dataset.stop_image_writer()  # Wait until all buffered PNG files exist.
    # The parent never writes frame/episode Parquet in process-commit mode.
    # Its metadata buffers must be closed before a child takes ownership.
    dataset.finalize()
    with tempfile.TemporaryDirectory(prefix="rm65-save-process-") as tmp:
        folder = Path(tmp)
        payload = {"raw": raw, "root": str(dataset.root),
                   "episode_buffer": dataset.episode_buffer}
        if prepared is not None:
            payload.pop("episode_buffer")
            payload["prepared"] = prepared
        if dataset.meta.total_episodes == 0:
            # Empty LeRobot datasets cannot be reopened through the read API.
            # With writers stopped the just-created object is pickleable.
            payload["empty_dataset"] = dataset
        with (folder / "input.pkl").open("wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        env = dict(os.environ)
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        env["PYTHONPATH"] = str(Path(raw["paths"]["lerobot_root"]) / "src") + os.pathsep + env.get("PYTHONPATH", "")
        subprocess.run([sys.executable, str(Path(__file__).resolve()), str(folder)],
                       env=env, check=True)
        response = json.loads((folder / "result.json").read_text())
        # LeRobot normalizes feature shapes to tuples on load; JSON loses that.
        for feature in response["info"]["features"].values():
            feature["shape"] = tuple(feature["shape"])
        expected = dataset.meta.total_episodes + 1
        if response["info"]["total_episodes"] != expected:
            raise RuntimeError("save process returned an unexpected episode count")
        dataset.meta.info = response["info"]
        dataset._rm65_process_commits = True
        dataset._rm65_last_save_pid = response["pid"]
        dataset.clear_episode_buffer(delete_images=False)
        if had_image_writer and prepared is None:
            dataset.start_image_writer(num_processes=0, num_threads=max(1, len(raw["cameras"])))
        print(f"SAVE PROCESS COMMITTED: pid={response['pid']}; total={expected}", flush=True)
        if response.get('timings_s'):
            print('SAVE TIMING: ' + json.dumps(response['timings_s']), flush=True)


def save_aligned_episode(result, dataset, raw):
    """Hand off RGB through shared memory; only small metadata is pickled."""
    import numpy as np
    from multiprocessing.shared_memory import SharedMemory
    count = len(result.frames)
    if count == 0:
        raise ValueError("cannot save an empty aligned episode")
    names = list(raw["cameras"])

    def views(frame):
        return ({names[0]: frame.master, names[-1]: frame.follower, **frame.additional_cameras}
                if names else {})

    with ExitStack() as owned:
        prepared = {"views": {}, "rows": []}
        total_bytes = sum(count * views(result.frames[0])[name].value.nbytes for name in names)
        if names and Path('/dev/shm').is_dir():
            stat = os.statvfs('/dev/shm')
            if total_bytes + 64 * 1024**2 > stat.f_bavail * stat.f_frsize:
                raise RuntimeError("insufficient shared memory for detached save; no data was committed")
        for name in names:
            first = views(result.frames[0])[name].value
            if first.dtype != np.uint8:
                raise ValueError("save handoff requires uint8 RGB frames")
            prepared["views"][name] = []
            # Unmapping/unlinking a multi-GB mapping can hold the parent GIL.
            # Bound each allocation and yield between copies and releases.
            chunk_frames = max(1, 16 * 1024**2 // first.nbytes)
            for start in range(0, count, chunk_frames):
                shape = (min(chunk_frames, count-start), *first.shape)
                memory = SharedMemory(create=True, size=int(np.prod(shape)))
                def release(memory=memory):
                    memory.close()
                    with suppress(FileNotFoundError):
                        memory.unlink()
                    time.sleep(0)
                owned.callback(release)
                pixels = np.ndarray(shape, dtype=np.uint8, buffer=memory.buf)
                try:
                    for offset in range(shape[0]):
                        source = views(result.frames[start+offset])[name].value
                        if source.shape != first.shape or source.dtype != np.uint8:
                            raise ValueError("inconsistent RGB shape in save handoff")
                        np.copyto(pixels[offset], source)
                    prepared["views"][name].append({"name": memory.name, "shape": shape, "start": start})
                finally:
                    del pixels
                    memory.close()
                time.sleep(0)
        for frame in result.frames:
            sample = frame.action.value
            row = {"action": sample.action["values"],
                   "observation.state": sample.observation["values"],
                   "observation.sample_time": sample.observation["sample_time"]}
            if names:
                camera_frames = views(frame)
                row["observation.camera_time"] = np.array([camera_frames[name].timestamp_s for name in names])
            prepared["rows"].append(row)
        commit_episode(dataset, raw, prepared=prepared)


def lower_worker_priority():
    # Only the save child is affected; acquisition/control retain their priority.
    with suppress(OSError):
        os.nice(10)
    import shutil
    ionice = shutil.which('ionice')
    if ionice:
        subprocess.run([ionice, '-c', '3', '-p', str(os.getpid())],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def worker(folder):
    # Input is a private local temporary file produced by this collector.
    import pickle
    worker_started = time.perf_counter()
    lower_worker_priority()
    with (folder / "input.pkl").open("rb") as f:
        # PYTHONPATH resolves the optional empty dataset without hardware imports.
        payload = pickle.load(f)
    raw = payload["raw"]
    if "empty_dataset" in payload:
        dataset = payload["empty_dataset"]
    else:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        dataset = LeRobotDataset(raw["recording"]["repo_id"], root=Path(payload["root"]),
                                 vcodec="h264", encoder_threads=2)
    timings = {'load_dataset': time.perf_counter()-worker_started}
    with ExitStack() as mapped:
        try:
            if "prepared" in payload:
                import numpy as np
                from multiprocessing import resource_tracker
                from multiprocessing.shared_memory import SharedMemory
                arrays = {}
                for name, descriptors in payload["prepared"]["views"].items():
                    arrays[name] = []
                    for descriptor in descriptors:
                        memory = SharedMemory(name=descriptor["name"])
                        # This subprocess has its own tracker. The parent owns unlink.
                        resource_tracker.unregister(memory._name, 'shared_memory')
                        mapped.callback(memory.close)
                        pixels = np.ndarray(tuple(descriptor["shape"]), dtype=np.uint8, buffer=memory.buf)
                        arrays[name].extend(pixels)
                if arrays:
                    if os.environ.get('RM65_SAVE_PNG_BASELINE') == '1':
                        # Offline benchmark reference; normal saves use RGB directly.
                        dataset.start_image_writer(num_processes=0, num_threads=len(arrays))
                    else:
                        preserve_episode_stats_order(dataset)
                        dataset._streaming_encoder = DirectVideoEncoder(
                            dataset.fps, len(payload['prepared']['rows']))
                feed_started = time.perf_counter()
                for index, row in enumerate(payload["prepared"]["rows"]):
                    dataset.add_frame({**row, "task": raw["recording"]["task"],
                                       **{f"observation.images.{name}": frames[index]
                                          for name, frames in arrays.items()}})
                timings['feed_and_encode'] = time.perf_counter()-feed_started
                commit_started = time.perf_counter()
                dataset.save_episode(parallel_encoding=False)
                timings['stats_and_commit'] = time.perf_counter()-commit_started
            else:
                dataset.save_episode(episode_data=payload["episode_buffer"], parallel_encoding=False)
            dataset.finalize()
            timings['worker_total'] = time.perf_counter()-worker_started
            timings = {key: round(value, 3) for key, value in timings.items()}
            (folder / "result.json").write_text(json.dumps({"pid": os.getpid(), "info": dataset.meta.info,
                                                           'timings_s': timings}))
        finally:
            dataset.stop_image_writer()
            dataset.finalize()


if __name__ == "__main__":
    worker(Path(sys.argv[1]))
