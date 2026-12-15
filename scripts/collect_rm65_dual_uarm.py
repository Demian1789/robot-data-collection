#!/usr/bin/env python3
"""Collect dual-RM65/U-Arm demonstrations into LeRobot v3; no motion by default."""

from __future__ import annotations

import argparse
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext, suppress
from dataclasses import asdict
from datetime import datetime
import json
import math
import multiprocessing as mp
from pathlib import Path
import queue
import signal
import socket
import sys
import threading
import time
import tomllib
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from scripts.rm65_dual_backend import (
    SIDES, NAMES, arm_worker, claim, execution_blockers, make_teleop_config,
    pack_pair, positive, validate_settings, drain_arm_outputs,
)
from scripts.rm65_camera_errors import CameraStreamError, CaptureBudgetExceeded
from scripts.collection_save_guard import MIN_EPISODE_SAVE_S

MANIFEST = "rm65_dual_uarm_manifest.json"


class TeleopSession:
    """Temporary control-session metadata, with no training-data writer."""
    @classmethod
    def create(cls, _repo_id, _fps, _features, *, root, **kwargs):
        obj = cls()
        obj.meta = SimpleNamespace(total_episodes=0)
        obj.root = root
        (root / "meta").mkdir(parents=True)
        return obj

    def finalize(self):
        pass

    def stop_image_writer(self):
        pass
DEFAULT_CONFIG = REPO_ROOT / "config/data_collection/rm65-dual-uarm.toml"


class AlignmentRejected(ValueError):
    """Invalid capture rejected before writing any dataset frames."""


def load_settings(path: Path, *, no_cameras: bool = False) -> dict:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    validate_settings(raw)
    recording = raw["recording"]
    for key in ("fps", "max_capture_mb", "max_camera_lag_s", "max_action_lag_s"):
        positive(recording[key], f"recording.{key}")
    recording["episode_time_s"] = float(recording.get(
        "episode_time_s", recording.get("max_episode_s", 0.)))
    recording.pop("max_episode_s", None)
    if not math.isfinite(recording["episode_time_s"]):
        raise ValueError("recording.episode_time_s must be finite; use 0 for unlimited")
    if not isinstance(recording["fps"], int) or recording["fps"] > raw["control"]["hz"]:
        raise ValueError("recording.fps must be an integer <= control.hz")
    if not recording["task"].strip():
        raise ValueError("recording.task must not be empty")
    for key in ("max_dropped_action_frames", "max_consecutive_dropped_frames"):
        value = recording.get(key, 0)
        if not isinstance(value, int) or value < 0:
            raise ValueError(f"recording.{key} must be a nonnegative integer")
    fraction = recording.get("max_dropped_action_fraction", 0.)
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("recording.max_dropped_action_fraction must be in [0,1]")
    camera_fps = recording.get("camera_fps", 30)
    if not isinstance(camera_fps, int) or camera_fps < recording["fps"]:
        raise ValueError("recording.camera_fps must be an integer >= recording.fps")
    if recording.get("camera_backend", "thread") not in ("thread", "process"):
        raise ValueError("recording.camera_backend must be thread or process")
    attempts = recording.get("camera_reconnect_attempts", 3)
    if not isinstance(attempts, int) or not 1 <= attempts <= 3:
        raise ValueError("recording.camera_reconnect_attempts must be an integer in [1,3]")
    if no_cameras:
        raw["cameras"] = {}
        return raw
    cameras = raw["cameras"]
    if not cameras or any(not name.isidentifier() or not serial for name, serial in cameras.items()):
        raise ValueError("each camera requires a name and a nonempty serial")
    if len(set(cameras.values())) != len(cameras):
        raise ValueError("camera serials must be unique")
    return raw


def contract(raw: dict) -> dict:
    return {
        "schema_version": 1, "robot_type": "rm65_dual_follower",
        "joint_mapping_mode": "relative_episode_offset",
        "follow_activation": "S reanchors; E/D/timeout pause; H returns home while idle; I deletes latest with backup",
        "recording_reference": "/home/syr/code/openpi_pi05/scripts/collect_ur10_gello_tasks.py (2026-10-29)",
        "joint_target_limits": "hold last legal command per joint on target or trajectory limit violations",
        "order": NAMES, "joint_unit": "rad", "gripper": "0=open,1=closed",
        "action": "last successfully sent rate-limited command; gripper mapping: " +
                  raw["control"].get("gripper_mapping", "relative"),
        "state": "actual joint and RM_ARM+ gripper feedback",
        "timestamps": "host perf_counter seconds, shared between spawned processes; camera host receipt time",
        "sampling_clock": "camera" if raw["cameras"] else "fixed_fps_dual_command_clock",
        "settings": raw,
    }


def validate_output(root: Path, raw: dict, resume: bool) -> None:
    if not resume:
        if root.exists():
            raise ValueError(f"output already exists: {root}; use --resume or another --root")
        return
    previous = json.loads((root / "meta" / MANIFEST).read_text())
    current = json.loads(json.dumps(contract(raw)))
    if previous.get("joint_target_limits") == "clip to mechanical limits with configured margin before rate limiting":
        # Old episodes keep their original manifest; new sessions record the
        # changed command-limit policy without relabeling historical actions.
        previous["joint_target_limits"] = current["joint_target_limits"]
    if (previous["settings"]["control"].get("joint_command_mode", "follow") == "follow"
            and current["settings"]["control"].get("joint_command_mode", "follow") == "follow"):
        # Trajectory shaping is recorded per session; action units, arm order,
        # calibration and dataset features must still match the original data.
        for candidate in (previous, current):
            for key in ("trajectory_smoothing", "max_step_deg", "max_velocity_deg_s", "max_acceleration_deg_s2", "max_jerk_deg_s3", "tracking_error_deg", "j3_limit_margin_deg"):
                candidate["settings"]["control"].pop(key, None)
    if (previous["settings"]["control"].get("gripper_mapping") == "binary"
            and current["settings"]["control"].get("gripper_mapping") == "binary"):
        # The trigger threshold changes operator input, not the recorded
        # action/state schema or gripper calibration. Session settings retain
        # the actual threshold; preserve the original manifest on disk.
        previous["settings"]["control"].pop("gripper_open_threshold", None)
        current["settings"]["control"].pop("gripper_open_threshold", None)
    if previous != current:
        raise ValueError("resume contract differs from saved hardware/recording configuration")
    info = json.loads((root / "meta/info.json").read_text())
    if info.get("codebase_version") != "v3.0" or info.get("robot_type") != "rm65_dual_follower":
        raise ValueError("resume requires a dual RM65 LeRobot v3 dataset")
    if info["fps"] != raw["recording"]["fps"] or info.get("total_episodes", -1) < 0:
        raise ValueError("resume requires matching FPS and a nonnegative episode count")
    expected = json.loads(json.dumps(dataset_features(raw)))
    if any(any(info["features"].get(key, {}).get(field) != value[field]
               for field in ("dtype", "shape", "names")) for key, value in expected.items()):
        raise ValueError("resume dataset feature contract mismatch")


def dataset_features(raw: dict) -> dict:
    features = {
        "observation.state": {"dtype": "float32", "shape": (14,), "names": NAMES},
        "action": {"dtype": "float32", "shape": (14,), "names": NAMES},
        "observation.sample_time": {
            "dtype": "float64", "shape": (6,),
            "names": [f"{side}.{kind}" for side in SIDES for kind in ("command", "joint_state", "gripper_state")]},
    }
    if raw["cameras"]:
        features["observation.camera_time"] = {
            "dtype": "float64", "shape": (len(raw["cameras"]),), "names": list(raw["cameras"])}
    for name in raw["cameras"]:
        features[f"observation.images.{name}"] = {
            "dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"]}
    return features


def lerobot_class(raw: dict):
    src = Path(raw["paths"]["lerobot_root"]) / "src"
    if not (src / "lerobot").is_dir():
        raise FileNotFoundError(f"LeRobot source missing: {src}")
    sys.path.insert(0, str(src))
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    return LeRobotDataset


def configure_imports(raw: dict) -> None:
    src = REPO_ROOT / Path(raw["paths"]["uarm_root"]) / "src"
    if not (src / "uarm_rm65/teleop.py").is_file():
        raise FileNotFoundError(f"RM65 teleoperation backend missing: {src}")
    sys.path.insert(0, str(src))


def leaders_preflight(raw: dict) -> dict:
    """Read both passive buses without creating an RM65 SDK connection."""
    from uarm_rm65.teleop import UArmReader

    report = {"arms": {}, "errors": []}
    for side in SIDES:
        reader = UArmReader(make_teleop_config(raw[side], raw["control"]))
        try:
            with ExitStack() as cleanup:
                claim(cleanup, str(Path(raw[side]["leader_port"]).resolve()))
                cleanup.callback(reader.close)
                reader.connect()
                samples = []
                for _ in range(20):
                    ticks, trigger = reader.read()
                    samples.append([*ticks.tolist(), trigger])
                    time.sleep(.02)
                reader.check_health()
                voltages = {
                    str(motor_id): reader._read_byte(motor_id, 62, "voltage") / 10.
                    for motor_id in range(1, 8)}
                report["arms"][side] = {
                    "leader_port": raw[side]["leader_port"], "ids": list(range(1, 8)),
                    "model": 777, "torque": 0, "status": 0,
                    "samples": len(samples), "latest_ticks": samples[-1],
                    "min_ticks": np.min(samples, axis=0).tolist(),
                    "max_ticks": np.max(samples, axis=0).tolist(),
                    "voltage_v": voltages,
                }
        except Exception as exc:
            report["errors"].append(f"{side}: {type(exc).__name__}: {exc}")
    report["ready"] = not report["errors"]
    return report


def hardware_preflight(raw: dict) -> dict:
    """Probe each arm in a separate process, with execute=False throughout."""
    found = []
    report = {"leader_devices": sorted(str(p) for p in Path("/dev/serial/by-id").glob("*")),
              "camera_serials": found, "arms": {}, "errors": []}
    if raw["cameras"]:
        if raw["recording"].get("camera_backend") == "process":
            from scripts.rm65_camera_process import check_usb_video_bindings
            try:
                check_usb_video_bindings()
            except CameraStreamError as exc:
                report["errors"].append(str(exc))
                report.update(hardware_connected=False, execution_blockers=execution_blockers(raw), ready=False)
                return report
        try:
            import pyrealsense2 as rs
            found = [d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()]
        except RuntimeError as exc:
            report["errors"].append(f"camera enumeration failed: {exc}")
            report.update(hardware_connected=False, execution_blockers=execution_blockers(raw), ready=False)
            return report
        report["camera_serials"] = found
    for name, serial in raw["cameras"].items():
        if serial not in found:
            report["errors"].append(f"camera {name} ({serial}) not connected")
    if raw["cameras"] and not report["errors"]:
        from scripts.ur10_aligned_recorder import EpisodeCaptureBuffer
        cameras = make_cameras(raw, EpisodeCaptureBuffer())
        try:
            cameras.connect()
            deadline = time.perf_counter() + 3.
            while time.perf_counter() < deadline:
                time.sleep(.1)
                cameras.check()
            report["camera_streams_verified"] = True
        except Exception as exc:
            report["errors"].append(f"camera streaming check failed: {exc}")
        finally:
            cameras.close()
    if report["errors"]:
        report.update(hardware_connected=False, execution_blockers=execution_blockers(raw), ready=False)
        return report
    context = mp.get_context("spawn")
    for side in SIDES:
        arm = raw[side]
        missing = []
        if not Path(arm["leader_port"]).exists():
            missing.append(f'leader not connected: {arm["leader_port"]}')
        if not arm["robot_ip"]:
            missing.append("robot endpoint not configured")
        if missing:
            report["arms"][side] = {"errors": missing}
            report["errors"].extend(f"{side}: {message}" for message in missing)
            continue
        stop, run = context.Event(), context.Event()
        output, events = context.Queue(2), context.Queue()
        heartbeat = context.Value("d", time.perf_counter())
        process = context.Process(target=arm_worker, args=(
            side, arm, raw["control"], output, events, stop, run, heartbeat, False))
        process.start()
        try:
            result = events.get(timeout=raw["control"]["startup_timeout_s"])
            report["arms"][side] = result
            if result.get("error"):
                report["errors"].append(f'{side}: {result["error"]}')
        except queue.Empty:
            report["errors"].append(f"{side}: read-only connection timed out")
        finally:
            stop.set()
            process.join(3)
            if process.is_alive():
                process.terminate()
                process.join(3)
            output.close()
            events.close()
    report["hardware_connected"] = not report["errors"]
    report["execution_blockers"] = execution_blockers(raw)
    report["ready"] = report["hardware_connected"] and not report["execution_blockers"]
    return report


class Cameras:
    def __init__(self, serials: dict, capture, max_bytes: int, *, fps: int = 30):
        self.serials, self.capture, self.max_bytes = serials, capture, max_bytes
        self.fps = fps
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.latest = {}
        self.error = None
        self.failure = None
        self.active_bytes = 0
        self.recording = False
        self.threads = []
        self.pipelines = []
        self.close_lock = threading.Lock()
        self.closed = False

    def connect(self):
        if not self.serials:
            return
        import pyrealsense2 as rs
        for name, serial in self.serials.items():
            pipeline = rs.pipeline()
            config = rs.config()
            config.enable_device(serial)
            config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, self.fps)
            self.pipelines.append(pipeline)
            try:
                pipeline.start(config)
            except Exception as exc:
                raise CameraStreamError(f"{name} (serial={serial}): {exc}") from exc
            thread = threading.Thread(target=self._poll, args=(name, pipeline), daemon=True)
            self.threads.append(thread)
            thread.start()
        # Require fresh frames from every stream before connecting the arm workers.
        deadline = time.perf_counter() + 5.
        while True:
            if self.error:
                raise CameraStreamError(self.error)
            stale = self._stale_streams()
            if not stale:
                return
            if time.perf_counter() >= deadline:
                raise CameraStreamError("camera startup timed out: " + "; ".join(stale))
            time.sleep(.01)

    def _stale_streams(self):
        now = time.perf_counter()
        with self.lock:
            return [f"{name} (serial={serial}, " +
                    ("no frames" if name not in self.latest else
                     f"last frame {now - self.latest[name]:.2f}s ago") + ")"
                    for name, serial in self.serials.items()
                    if name not in self.latest or now - self.latest[name] >= .5]

    def _poll(self, name, pipeline):
        try:
            first_frame = True
            while not self.stop.is_set():
                try:
                    frame = pipeline.wait_for_frames(5000 if first_frame else 1000).get_color_frame()
                except RuntimeError as exc:
                    if "Frame didn't arrive within" in str(exc):
                        # A single SDK wait timeout must not permanently kill
                        # the polling thread. check() still pauses following
                        # after 0.5s without frames; connect() has a 5s deadline.
                        continue
                    raise
                first_frame = False
                stamp = time.perf_counter()
                if not frame:
                    raise RuntimeError(f"{name}: missing color frame")
                image = np.asanyarray(frame.get_data()).copy()
                with self.lock:
                    self.latest[name] = stamp
                    if self.recording:
                        self.active_bytes += image.nbytes
                        if self.active_bytes > self.max_bytes:
                            raise CaptureBudgetExceeded("episode camera memory budget exceeded; episode discarded")
                    self.capture.add_camera_frame(name, stamp, image)
        except BaseException as exc:
            if not self.stop.is_set():
                self.failure = exc
                self.error = f"{name} (serial={self.serials[name]}): {exc}"

    def begin(self):
        with self.lock:
            self.active_bytes = 0
            self.capture.begin(list(self.serials))
            self.recording = True

    def end(self):
        with self.lock:
            self.capture.end()
            self.recording = False

    def check(self):
        if self.error:
            if isinstance(self.failure, CaptureBudgetExceeded):
                raise self.failure
            raise CameraStreamError(self.error)
        stale = self._stale_streams()
        if stale:
            raise CameraStreamError("camera missing or stale (>=0.5s): " + "; ".join(stale))

    def close(self):
        self.stop.set()
        with self.close_lock:
            if self.closed:
                return
            for pipeline in self.pipelines:
                with suppress(Exception):
                    pipeline.stop()
            for thread in self.threads:
                thread.join(2)
            self.closed = True


def make_cameras(raw, capture):
    cls = Cameras
    if raw["cameras"] and raw["recording"].get("camera_backend", "thread") == "process":
        from scripts.rm65_camera_process import ProcessCameras
        cls = ProcessCameras
    return cls(raw["cameras"], capture, int(raw["recording"]["max_capture_mb"] * 1024**2),
               fps=raw["recording"].get("camera_fps", 30))


def close_failed_cameras(cameras, reason):
    cameras.close()
    raise CameraStreamError(reason)


def recover_cameras(previous, raw, capture, stop):
    """Reopen streams in a background thread while physical following stays paused."""
    previous.close()
    last_error = None
    attempts = raw["recording"].get("camera_reconnect_attempts", 3)
    for attempt in range(1, attempts + 1):
        if stop.is_set():
            raise CameraStreamError("camera recovery cancelled")
        candidate = make_cameras(raw, capture)
        try:
            print(f"Camera reconnect attempt {attempt}/{attempts}", flush=True)
            candidate.connect()
            deadline = time.perf_counter() + 3.
            while time.perf_counter() < deadline:
                if stop.wait(.05):
                    raise CameraStreamError("camera recovery cancelled")
                candidate.check()
            return candidate
        except Exception as exc:
            last_error = exc
            candidate.close()
            if stop.wait(.5):
                break
    raise CameraStreamError(f"camera recovery failed: {last_error}") from last_error


def dual_command_streams(actions):
    if not actions:
        raise AlignmentRejected("empty episode; no joint samples to save")
    stamps = np.asarray([sample.timestamp_s for sample in actions])
    if not np.all(np.isfinite(stamps)) or np.any(np.diff(stamps) <= 0):
        raise AlignmentRejected("invalid or non-monotonic action timestamps")
    streams = []
    for side_index in range(2):
        stream, command_stamps = [], []
        for sample in actions:
            times = np.asarray(sample.value.observation["sample_time"], dtype=float)
            if times.shape != (6,) or not np.all(np.isfinite(times)):
                raise AlignmentRejected("invalid dual-arm feedback timestamps")
            stamp = float(times[side_index * 3])
            if stamp > sample.timestamp_s:
                raise AlignmentRejected("command timestamp is newer than its capture")
            if command_stamps and stamp < command_stamps[-1]:
                raise AlignmentRejected("non-monotonic command timestamps")
            if not command_stamps or stamp != command_stamps[-1]:
                command_stamps.append(stamp)
                stream.append(sample)
        streams.append((command_stamps, stream))
    return streams


def dual_sample_at(streams, stamp):
    from scripts.ur10_aligned_recorder import ActionStateSample, TimestampedSample
    action, state, times = [], [], []
    for side_index, (command_stamps, stream) in enumerate(streams):
        insertion = bisect_left(command_stamps, stamp)
        candidates = [i for i in (insertion - 1, insertion) if 0 <= i < len(stream)]
        nearest = min(candidates, key=lambda i: abs(command_stamps[i] - stamp))
        sample = stream[nearest]
        section = slice(side_index * 7, (side_index + 1) * 7)
        action.extend(sample.value.action["values"][section])
        state.extend(sample.value.observation["values"][section])
        times.extend(sample.value.observation["sample_time"][side_index * 3:side_index * 3 + 3])
    return TimestampedSample(float(stamp), ActionStateSample(
        action={"values": np.asarray(action, dtype=np.float32)},
        observation={"values": np.asarray(state, dtype=np.float32),
                     "sample_time": np.asarray(times, dtype=np.float64)}))


def arm_command_streams(histories):
    from scripts.ur10_aligned_recorder import ActionStateSample, TimestampedSample
    streams = []
    for side_index, side in enumerate(SIDES):
        stamps, samples = [], []
        for item in histories[side]:
            stamp = float(item["command_time"])
            if not math.isfinite(stamp) or (stamps and stamp < stamps[-1]):
                raise AlignmentRejected(f"invalid {side} command history")
            if stamps and stamp == stamps[-1]:
                continue
            action, state = np.zeros(14, dtype=np.float32), np.zeros(14, dtype=np.float32)
            action[side_index * 7:side_index * 7 + 7] = item["action"]
            state[side_index * 7:side_index * 7 + 7] = item["state"]
            times = np.array([stamp, item["state_time"], item["gripper_time"]] * 2)
            if not np.all(np.isfinite(times)) or not np.all(np.isfinite(action)) or not np.all(np.isfinite(state)):
                raise AlignmentRejected(f"invalid {side} command/state history")
            stamps.append(stamp)
            samples.append(TimestampedSample(stamp, ActionStateSample(
                {"values": action}, {"values": state, "sample_time": times})))
        if not stamps:
            raise AlignmentRejected(f"missing {side} command history")
        streams.append((stamps, samples))
    return streams


def align_capture(capture, raw: dict):
    from scripts.ur10_aligned_recorder import (
        ActionStateSample, AlignedFrame, AlignmentReport, AlignmentResult, TimestampedSample, align_episode_samples,
    )
    cameras, actions = capture.snapshot()
    names = list(raw["cameras"])
    recording, control = raw["recording"], raw["control"]
    if names:
        histories = getattr(capture, "arm_samples", None)
        streams = arm_command_streams(histories) if histories is not None else dual_command_streams(actions)
        if any(not cameras.get(name) for name in names):
            raise AlignmentRejected("episode alignment failed: missing camera frames")
        # Keep only the shared timeline, excluding partial startup/stop edges.
        first = max([stream[0][0] - recording["max_action_lag_s"] for stream in streams] +
                    [cameras[name][0].timestamp_s - recording["max_camera_lag_s"] for name in names])
        last = min([stream[0][-1] + recording["max_action_lag_s"] for stream in streams] +
                   [cameras[name][-1].timestamp_s + recording["max_camera_lag_s"] for name in names])
        master = [sample for sample in cameras[names[0]] if first <= sample.timestamp_s <= last]
        # A 15Hz command and 30Hz camera can have different phases. For each
        # output tick choose a nearby REAL camera frame whose two physical
        # command/feedback clocks satisfy the unchanged limits. Never interpolate
        # commands or loosen timestamp checks to make an episode pass.
        period = 1. / recording["fps"]
        master_stamps = [sample.timestamp_s for sample in master]
        camera_stamps = {name: [sample.timestamp_s for sample in cameras[name]] for name in names}
        limits = np.array([recording["max_action_lag_s"], control["max_state_age_s"],
                           control["max_gripper_age_s"]] * 2)
        count = int(np.floor((master_stamps[-1] - master_stamps[0]) / period + 1e-7)) + 1 if master else 0
        frames, dropped_camera, dropped_action = [], 0, 0
        consecutive = longest_gap = 0
        previous = -math.inf
        for index in range(count):
            tick = master_stamps[0] + index * period
            lo = bisect_left(master_stamps, tick - period / 2)
            hi = bisect_left(master_stamps, tick + period / 2 + 1e-9)
            candidates = sorted(master[lo:hi], key=lambda sample: abs(sample.timestamp_s - tick))
            camera_match = False
            chosen = None
            for clock in candidates:
                if clock.timestamp_s <= previous:
                    continue
                views = {names[0]: clock}
                for name in names[1:]:
                    stamps = camera_stamps[name]
                    insertion = bisect_left(stamps, clock.timestamp_s)
                    nearby = [i for i in (insertion - 1, insertion) if 0 <= i < len(stamps)]
                    nearest = min(nearby, key=lambda i: abs(stamps[i] - clock.timestamp_s))
                    if abs(stamps[nearest] - clock.timestamp_s) > recording["max_camera_lag_s"]:
                        break
                    views[name] = cameras[name][nearest]
                if len(views) != len(names):
                    continue
                camera_match = True
                action = dual_sample_at(streams, clock.timestamp_s)
                if np.any(np.abs(action.value.observation["sample_time"] - clock.timestamp_s) > limits):
                    continue
                chosen = AlignedFrame(clock, views[names[-1]], action,
                                      {name: views[name] for name in names[1:-1]})
                break
            if chosen is None:
                consecutive += 1
                longest_gap = max(longest_gap, consecutive)
                if camera_match:
                    dropped_action += 1
                else:
                    dropped_camera += 1
            else:
                consecutive = 0
                frames.append(chosen)
                previous = chosen.master.timestamp_s
        result = AlignmentResult(frames, AlignmentReport(
            master_total=len(master), master_considered=count, accepted=len(frames),
            dropped_camera_lag=dropped_camera, dropped_action_lag=dropped_action,
            max_dropped_action_lag=recording.get("max_dropped_action_frames", 0),
            max_dropped_action_fraction=recording.get("max_dropped_action_fraction", 0.)))
        if longest_gap > recording.get("max_consecutive_dropped_frames", 0):
            raise AlignmentRejected(f"episode alignment failed: {longest_gap} consecutive invalid ticks; "
                                    f"not saved: {asdict(result.report)}")
    else:
        if not actions:
            raise AlignmentRejected("empty episode; no joint samples to save")
        stamps = np.asarray([sample.timestamp_s for sample in actions])
        if not np.all(np.isfinite(stamps)) or np.any(np.diff(stamps) <= 0):
            raise AlignmentRejected("invalid or non-monotonic action timestamps")
        streams = []
        for side_index in range(2):
            stream, command_stamps = [], []
            for sample in actions:
                times = np.asarray(sample.value.observation["sample_time"], dtype=float)
                if times.shape != (6,) or not np.all(np.isfinite(times)):
                    raise AlignmentRejected("invalid dual-arm feedback timestamps")
                stamp = float(times[side_index * 3])
                if stamp > sample.timestamp_s:
                    raise AlignmentRejected("command timestamp is newer than its capture")
                if command_stamps and stamp < command_stamps[-1]:
                    raise AlignmentRejected("non-monotonic command timestamps")
                if not command_stamps or stamp != command_stamps[-1]:
                    command_stamps.append(stamp)
                    stream.append(sample)
            streams.append((command_stamps, stream))
        # Align the two command streams independently of parent receive latency.
        first = max(stream[0][0] for stream in streams)
        last = min(stream[0][-1] for stream in streams)
        if last < first:
            raise AlignmentRejected("dual-arm command streams do not overlap")
        count = int(np.floor((last - first) * recording["fps"] + 1e-7)) + 1
        frames, dropped = [], 0
        for index in range(count):
            stamp = first + index / recording["fps"]
            selected, lags = [], []
            for command_stamps, stream in streams:
                insertion = bisect_left(command_stamps, stamp)
                candidates = [i for i in (insertion - 1, insertion) if 0 <= i < len(stream)]
                nearest = min(candidates, key=lambda i: abs(command_stamps[i] - stamp))
                selected.append(stream[nearest])
                lags.append(abs(command_stamps[nearest] - stamp))
            if max(lags) > recording["max_action_lag_s"]:
                dropped += 1
                continue
            clock = TimestampedSample(float(stamp), None)
            action, state, times = [], [], []
            for side_index, sample in enumerate(selected):
                section = slice(side_index * 7, (side_index + 1) * 7)
                action.extend(sample.value.action["values"][section])
                state.extend(sample.value.observation["values"][section])
                times.extend(sample.value.observation["sample_time"][side_index * 3:side_index * 3 + 3])
            value = ActionStateSample(
                action={"values": np.asarray(action, dtype=np.float32)},
                observation={"values": np.asarray(state, dtype=np.float32),
                             "sample_time": np.asarray(times, dtype=np.float64)})
            frames.append(AlignedFrame(clock, clock, TimestampedSample(float(stamp), value), {}))
        result = AlignmentResult(frames, AlignmentReport(
            master_total=len(actions), master_considered=count, accepted=len(frames),
            dropped_camera_lag=0, dropped_action_lag=dropped))
    if not result.report.is_strictly_aligned:
        raise AlignmentRejected(f"episode alignment failed, not saved: {asdict(result.report)}")
    limits = np.array([recording["max_action_lag_s"], control["max_state_age_s"],
                       control["max_gripper_age_s"]] * 2)
    for frame in result.frames:
        times = frame.action.value.observation["sample_time"]
        if np.any(np.abs(times - frame.master.timestamp_s) > limits):
            raise AlignmentRejected(f"state/action feedback too far from sampling clock; "
                                    f"offsets_ms={(1000 * (times - frame.master.timestamp_s)).tolist()}; episode not saved")
    return result


def save_capture(capture, dataset, raw: dict, validated=None):
    result = align_capture(capture, raw)
    if validated is not None:
        validated.set()
    return save_aligned_capture(result, dataset, raw)


def save_aligned_capture(result, dataset, raw):
    print(f"SAVING: {len(result.frames)} aligned samples, {len(raw['cameras'])} camera views; writing episode", flush=True)
    try:
        if type(dataset).__module__.startswith("lerobot."):
            from scripts.rm65_save_process import save_aligned_episode
            save_aligned_episode(result, dataset, raw)
            return asdict(result.report)
        for frame in result.frames:
            sample = frame.action.value
            names = list(raw["cameras"])
            camera_frames = ({names[0]: frame.master, names[-1]: frame.follower,
                              **frame.additional_cameras} if names else {})
            dataset.add_frame({
                "action": sample.action["values"],
                "observation.state": sample.observation["values"],
                "observation.sample_time": sample.observation["sample_time"],
                **({"observation.camera_time": np.array(
                    [camera_frames[name].timestamp_s for name in raw["cameras"]], dtype=np.float64)}
                   if raw["cameras"] else {}),
                **{f"observation.images.{name}": camera_frames[name].value for name in raw["cameras"]},
                "task": raw["recording"]["task"],
            })
        print("SAVING: encoding videos and committing episode", flush=True)
        dataset.save_episode()
    except BaseException:
        # Disk/encoder failures are fatal. Do not silently retry a partial write.
        dataset.clear_episode_buffer()
        raise
    return asdict(result.report)


def release_detached_capture(capture, names):
    """Release independent RGB allocations gradually, yielding the parent GIL."""
    cameras, actions = capture.snapshot()
    # Snapshot retains references while the original lists are reset.
    capture.begin(names)
    capture.end()
    arm_samples = getattr(capture, 'arm_samples', {})
    capture.arm_samples = {side: [] for side in SIDES}
    for samples in [*cameras.values(), actions, *arm_samples.values()]:
        while samples:
            del samples[-8:]
            time.sleep(0)


class AsyncEpisodeSaves:
    """Validate detached episodes independently; serialize all dataset writes."""

    def __init__(self, writer, max_pending=2):
        self.writer = writer
        self.validator = ThreadPoolExecutor(max_workers=1)
        self.max_pending = max_pending
        self.jobs = []
        self.failed = threading.Event()

    def can_start(self):
        return (not self.failed.is_set() and len(self.jobs) < self.max_pending
                and all(job.validation_done.is_set() and job.home_requested for job in self.jobs))

    def submit(self, capture, dataset, raw):
        if len(self.jobs) >= self.max_pending:
            raise RuntimeError("asynchronous save queue is full")
        job = SimpleNamespace(validation_done=threading.Event(), accepted=False,
                              home_requested=False, alignment=None, future=None)

        def validate():
            try:
                result = align_capture(capture, raw)
                job.accepted = True
                return result
            finally:
                job.validation_done.set()

        def write():
            result = None
            try:
                if self.failed.is_set():
                    raise RuntimeError("previous background save failed; queued episode was not written")
                try:
                    result = job.alignment.result()
                except AlignmentRejected as exc:
                    backup = preserve_unaligned_capture(capture, dataset, raw, exc)
                    raise AlignmentRejected(f"{exc}; full unaligned backup: {backup}; success count unchanged") from exc
                return save_aligned_capture(result, dataset, raw)
            except AlignmentRejected:
                raise
            except BaseException:
                self.failed.set()
                raise
            finally:
                # Only this detached buffer is released. The live camera buffer
                # may already contain the next episode and must never be reset.
                result = None
                job.alignment = None
                release_detached_capture(capture, list(raw["cameras"]))

        job.alignment = self.validator.submit(validate)
        job.future = self.writer.submit(write)
        self.jobs.append(job)
        return job

    def close(self):
        self.validator.shutdown(wait=True)


def preserve_unaligned_capture(capture, dataset, raw, reason):
    """Archive complete source timelines for review; never count as a task success."""
    import av
    root = Path(dataset.root) / "rejected-captures" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    root.mkdir(parents=True)
    camera_samples, actions = capture.snapshot()
    manifest = {"status": "writing", "training_success": False, "reason": str(reason),
                "task": raw["recording"]["task"], "cameras": raw["cameras"],
                "camera_fps": raw["recording"].get("camera_fps", 30)}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    arrays = {"parent_receipt_time": np.array([s.timestamp_s for s in actions])}
    for key, source in (("action", "action"), ("state", "observation")):
        arrays[key] = np.asarray([getattr(s.value, source)["values"] for s in actions])
    arrays["sample_time"] = np.asarray([s.value.observation["sample_time"] for s in actions])
    for side, samples in getattr(capture, "arm_samples", {}).items():
        arrays[f"{side}_times"] = np.asarray([[s["command_time"], s["state_time"], s["gripper_time"]] for s in samples])
        for kind in ("action", "state"):
            arrays[f"{side}_{kind}"] = np.asarray([s[kind] for s in samples])
    for name, samples in camera_samples.items():
        arrays[f"camera_{name}_time"] = np.array([s.timestamp_s for s in samples])
    np.savez_compressed(root / "timestamps-and-actions.npz", **arrays)
    manifest["video_frames"] = {}
    for name, samples in camera_samples.items():
        if not samples:
            continue
        with av.open(str(root / f"{name}.mp4"), mode="w") as output:
            stream = output.add_stream("libx264", rate=manifest["camera_fps"])
            stream.width, stream.height = samples[0].value.shape[1], samples[0].value.shape[0]
            stream.pix_fmt = "yuv420p"
            stream.options = {"preset": "ultrafast", "crf": "18", "threads": "2"}
            for sample in samples:
                frame = av.VideoFrame.from_ndarray(sample.value, format="rgb24")
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
        manifest["video_frames"][name] = len(samples)
    manifest["status"] = "complete"
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return root


def save_with_camera_pause(cameras, capture, dataset, raw, validated=None):
    """Independent camera workers stay connected while this process encodes."""
    if not getattr(cameras, "independent_io", False):
        cameras.close()
    try:
        report = (save_capture(capture, dataset, raw) if validated is None else
                  save_capture(capture, dataset, raw, validated=validated))
    except AlignmentRejected as exc:
        backup = preserve_unaligned_capture(capture, dataset, raw, exc)
        capture.begin(list(raw["cameras"]))
        capture.end()
        capture.arm_samples = {side: [] for side in SIDES}
        raise AlignmentRejected(f"{exc}; full unaligned backup: {backup}; success count unchanged") from exc
    # Release large image arrays while following is paused, before the next S.
    capture.begin(list(raw["cameras"]))
    capture.end()
    capture.arm_samples = {side: [] for side in SIDES}
    return report


def delete_with_camera_pause(cameras, dataset, raw, root):
    if not getattr(cameras, "independent_io", False):
        cameras.close()
    return delete_last_capture(dataset, raw, root)


def delete_last_capture(dataset, raw: dict, root: Path):
    from scripts.ur10_delete_latest_episode import delete_latest_episode
    dataset.finalize()
    if getattr(dataset, "_rm65_process_commits", False):
        dataset.stop_image_writer()
        dataset = lerobot_class(raw)(raw["recording"]["repo_id"], root=root,
                                    vcodec="h264", encoder_threads=2)
    count, backup = delete_latest_episode(dataset)
    cls = lerobot_class(raw)
    if count == 1:
        # The shared deletion helper leaves an empty directory for a new dataset.
        import shutil
        shutil.rmtree(root)
        updated = cls.create(
            raw["recording"]["repo_id"], raw["recording"]["fps"], dataset_features(raw),
            root=root, robot_type="rm65_dual_follower", vcodec="h264", encoder_threads=2,
            image_writer_threads=len(raw["cameras"]))
        (root / "meta" / MANIFEST).write_text(json.dumps(contract(raw), indent=2) + "\n")
    else:
        updated = cls(raw["recording"]["repo_id"], root=root, vcodec="h264", encoder_threads=2)
        if raw["cameras"]:
            updated.start_image_writer(num_processes=0, num_threads=len(raw["cameras"]))
    return updated, count, backup


def check_robot_endpoints(raw):
    """Fail before opening cameras if a follower's command socket is unreachable."""
    for side in SIDES:
        arm = raw[side]
        try:
            with socket.create_connection((arm["robot_ip"], arm["robot_port"]), timeout=1.5):
                pass
        except OSError as exc:
            raise RuntimeError(f"{side}: cannot reach RM65 {arm['robot_ip']}:{arm['robot_port']}; "
                               "check controller power, Ethernet cable and IP") from exc


def collect(raw: dict, args) -> dict:
    from scripts.ur10_aligned_recorder import EpisodeCaptureBuffer
    from scripts.ur10_gello_input import make_control_reader
    from scripts.ur10_recording_monitor import RecordingMonitor

    validate_settings(raw, execute=True)
    teleop_only = getattr(args, "teleop_only", False)
    trace_dir = getattr(args, "trace_dir", None)
    background_joint_feedback = getattr(args, "background_joint_feedback", False)
    if teleop_only and (raw["cameras"] or args.resume or getattr(args, "total_episodes", None)):
        raise ValueError("teleop-only requires no cameras, no resume, and no dataset target")
    if background_joint_feedback:
        if raw["control"].get("joint_command_mode", "follow") != "follow":
            raise ValueError("background joint feedback requires rm_movej_follow")
        print("RM65 periodic joint feedback runs on a separate SDK connection", flush=True)
    for side in SIDES:
        if not Path(raw[side]["leader_port"]).exists():
            raise RuntimeError(f'{side}: missing leader {raw[side]["leader_port"]}')
    if trace_dir is not None:
        trace_dir = trace_dir.resolve()
        trace_dir.mkdir()
        print(f"RM65 diagnostic trace directory: {trace_dir}", flush=True)
    context = mp.get_context("spawn")
    stop, run = context.Event(), context.Event()
    follow_gate = context.Event()
    anchor_epoch = context.Value("i", 0)
    home_gates = {side: context.Event() for side in SIDES}
    release_gate = context.Event()
    heartbeat = context.Value("d", time.perf_counter())
    collector_stage = context.Value("i", 0)
    events = context.Queue()
    outputs = {side: context.Queue(8) for side in SIDES}
    home_commands = {side: context.Queue() for side in SIDES}
    processes = {}
    dataset = None
    capture = EpisodeCaptureBuffer()
    cameras = make_cameras(raw, capture)
    keys = make_control_reader(args.controls, raw["recording"]["keypad_device"])
    # poll() must deliver E/D/Q before any potentially blocking console output.
    # The collector logs the action after clearing the follow gate instead.
    if hasattr(keys, 'log_keypresses'):
        keys.log_keypresses = False
    monitor = RecordingMonitor(host="0.0.0.0", port=args.monitor_port, terminal=True)
    executor = ThreadPoolExecutor(max_workers=1)
    async_saves = AsyncEpisodeSaves(executor) if getattr(cameras, "independent_io", False) else None
    camera_executor = ThreadPoolExecutor(max_workers=1)
    camera_future = None
    cameras_suspended = False
    camera_failed = False
    home_after_camera_recovery = False
    future = None
    future_kind = "save"
    save_validated = threading.Event()
    save_home_requested = False
    home_pending = []
    home_active = None
    home_request = 0
    home_deadline = 0.
    recording = False
    budget_warning_sent = False
    pending_start = False
    anchored = set()
    saved = 0
    ready = {}
    old_handlers = {}
    locks = ExitStack()
    shutdown_requested = False

    def queue_current_episode():
        nonlocal capture
        # cameras.end() has stopped appending before this ownership transfer.
        detached = capture
        capture = EpisodeCaptureBuffer()
        capture.arm_samples = {side: [] for side in SIDES}
        cameras.capture = capture
        async_saves.submit(detached, dataset, raw)
        monitor.update(pending_saves=len(async_saves.jobs))
        print(f"QUEUED: {len(async_saves.jobs)}/{async_saves.max_pending} episodes pending; validating independently of video encoding", flush=True)

    def finish_async_saves(wait=False, preserve_error=False):
        nonlocal saved
        if async_saves is None:
            return
        while async_saves.jobs and (wait or async_saves.jobs[0].future.done()):
            job = async_saves.jobs.pop(0)
            monitor.update(pending_saves=len(async_saves.jobs))
            try:
                report = job.future.result()
            except AlignmentRejected as exc:
                print(str(exc), flush=True)
            except BaseException as exc:
                if not preserve_error:
                    raise
                print(f"BACKGROUND SAVE FAILED during shutdown: {type(exc).__name__}: {exc}", flush=True)
            else:
                saved += 1
                phase = ("camera_error" if camera_failed else "camera_recovery" if camera_future is not None
                         else "recording" if recording else "homing" if home_active is not None else "idle")
                message = ("episode saved; cameras unavailable; S=retry, Q=quit" if camera_failed
                           else "episode saved; camera recovery in progress" if camera_future is not None
                           else "episode saved in background")
                monitor.update(phase=phase, saved_episodes_this_run=saved,
                               saved_episodes_total=initial_total + saved if total_target is not None else initial_total,
                               last_alignment=report, last_message=message)
                numerator = initial_total + saved if total_target is not None else saved
                denominator = total_target if total_target is not None else args.episodes
                print(f"SAVED: {numerator}/{denominator}; background pending={len(async_saves.jobs)}; dataset={args.root}", flush=True)
                session.setdefault("saved_episode_alignment", []).append({
                    "episode_index": initial_total + saved - 1, "report": report})
                session_path.write_text(json.dumps(session, indent=2) + "\n")

    def request_home():
        nonlocal home_pending, home_active, home_request, home_deadline
        nonlocal home_after_camera_recovery
        if camera_future is not None:
            home_after_camera_recovery = True
            return
        if home_active is not None:
            return
        if not raw["control"].get("auto_home", False) or raw["control"].get("joint_command_mode") == "canfd_high":
            print("Return home requires auto_home and follow/canfd_low mode", flush=True)
            return
        follow_gate.clear()
        home_request += 1
        home_pending = list(SIDES)
        home_active = "pausing"
        home_deadline = time.perf_counter() + raw["control"].get("home_timeout_s", 180.) + 25
        monitor.update(phase="homing", last_message="waiting for both arms to pause before homing")
        print(f"Pausing both arms, then returning both arms concurrently at {raw['control'].get('home_speed_percent', 5)}%", flush=True)

    def request_stop(_signum, _frame):
        # Multiprocessing locks are not reentrant inside a signal handler.
        nonlocal shutdown_requested
        shutdown_requested = True

    try:
        with nullcontext():
            claim(locks, str(args.root))
            # Recheck under the output lock before creating/opening a dataset.
            validate_output(args.root, raw, args.resume)
            total_target = getattr(args, "total_episodes", None)
            existing = (json.loads((args.root / "meta/info.json").read_text())["total_episodes"]
                        if args.resume else 0)
            if total_target is not None:
                args.episodes = max(0, total_target - existing)
            monitor.update(dataset_root=str(args.root), current_task=raw["recording"]["task"],
                           teleop_only=teleop_only,
                           saved_episodes_total=existing, saved_episodes_this_run=0,
                           current_episode=existing, target_total_episodes=total_target,
                           target_new_episodes=args.episodes,
                           last_message="loading existing dataset; preparing hardware")
            print(f"Dataset: {args.root}; existing saved episodes: {existing}" +
                  (f"/{total_target}; remaining: {args.episodes}" if total_target is not None else ""), flush=True)
            if total_target is not None and existing >= total_target:
                print(f"Target reached: {existing}/{total_target} total episodes; dataset={args.root}", flush=True)
                return {"saved_episodes": 0, "total_episodes": existing, "root": str(args.root)}
            for sig in (signal.SIGINT, signal.SIGTERM):
                old_handlers[sig] = signal.signal(sig, request_stop)
            check_robot_endpoints(raw)
            keys.connect()
            cameras.connect()
            monitor.start()
            for side in SIDES:
                process = context.Process(target=arm_worker, args=(
                    side, raw[side], raw["control"], outputs[side], events, stop, run, heartbeat, True),
                    kwargs={"home_gate": home_gates[side], "release_gate": release_gate,
                            "follow_gate": follow_gate, "anchor_epoch": anchor_epoch,
                            "home_commands": home_commands[side], "collector_stage": collector_stage,
                            "report_timing": getattr(args, "timing", False), "trace_dir": trace_dir,
                            "background_joint_feedback": background_joint_feedback})
                process.start()
                processes[side] = process
            deadline = time.perf_counter() + raw["control"]["startup_timeout_s"]
            home_ready = set()
            homing_side = None
            while len(ready) < 2:
                if shutdown_requested:
                    stop.set()
                if any(key.lower() == "q" for key in keys.poll()):
                    stop.set()
                if stop.is_set():
                    raise RuntimeError("startup interrupted or an arm failed")
                if time.perf_counter() >= deadline:
                    raise TimeoutError("dual-arm startup timed out")
                try:
                    message = events.get(timeout=.05)
                    if message.get("error"):
                        raise RuntimeError(str(message))
                    if message.get("phase") == "home_ready":
                        home_ready.add(message["side"])
                    elif message.get("phase") == "waiting_trigger_release":
                        monitor.update(phase="homing", last_message=f"release {message['side']} trigger")
                        print(f"startup gripper open: release {message['side']} trigger to continue", flush=True)
                    elif message.get("ready"):
                        ready[message["side"]] = message
                    if raw["control"].get("auto_home", False) and len(home_ready) == 2 and homing_side is None:
                        homing_side = "both"
                        deadline = time.perf_counter() + raw["control"].get("home_timeout_s", 180.) + \
                            raw["control"].get("gripper_start_timeout_s", 20.) + 5
                        monitor.update(phase="homing", last_message="homing both arms concurrently")
                        print(f"automatic home: both arms, {raw['control'].get('home_speed_percent', 5)}% speed", flush=True)
                        for side in SIDES:
                            home_gates[side].set()
                except queue.Empty:
                    pass
            if raw["control"].get("open_grippers_on_start", False):
                print("startup feedback: " + json.dumps({
                    side: {"joints_deg": ready[side]["robot_zero_deg"],
                           "gripper_actual": ready[side]["gripper_actual"]}
                    for side in SIDES}), flush=True)
                print("both grippers open; following remains paused until S", flush=True)
            cameras.check()
            cls = TeleopSession if teleop_only else lerobot_class(raw)
            recording_cfg = raw["recording"]
            episode_limit = recording_cfg["episode_time_s"] if recording_cfg["episode_time_s"] > 0 else None
            if args.resume and existing > 0:
                dataset = cls(recording_cfg["repo_id"], root=args.root, vcodec="h264", encoder_threads=2)
                if raw["cameras"]:
                    dataset.start_image_writer(num_processes=0, num_threads=len(raw["cameras"]))
            else:
                if args.resume:
                    # Empty datasets have no Parquet files to reopen. Retain all
                    # previous session metadata before recreating the writer.
                    empty_backup = args.root.with_name(
                        args.root.name + ".empty-backup-" + datetime.now().strftime("%Y%m%dT%H%M%S%f"))
                    args.root.rename(empty_backup)
                    print(f"Empty dataset metadata backed up: {empty_backup}", flush=True)
                dataset = cls.create(
                    recording_cfg["repo_id"], recording_cfg["fps"], dataset_features(raw),
                    root=args.root, robot_type="rm65_dual_follower", vcodec="h264",
                    encoder_threads=2, image_writer_threads=len(raw["cameras"]))
                (args.root / "meta" / MANIFEST).write_text(json.dumps(contract(raw), indent=2) + "\n")
            initial_total = dataset.meta.total_episodes
            if total_target is not None:
                args.episodes = total_target - initial_total
            monitor.update(phase="idle", saved_episodes_total=initial_total,
                           target_total_episodes=total_target,
                           current_episode=initial_total, episode_limit_s=episode_limit,
                           last_message="following paused; S starts teleoperation (no recording)" if teleop_only else
                                        "following paused; S reanchors both arms and starts recording")
            session = {"created_at": datetime.now().astimezone().isoformat(), "arms": ready,
                       "joint_limit_policy": "hold_last_legal_per_joint",
                       "joint_feedback_mode": "background" if background_joint_feedback else "synchronous",
                       "settings": raw,
                       "episode_anchors": []}
            stamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")
            session_path = args.root / "meta" / f"rm65_session_{stamp}.json"
            session_path.write_text(json.dumps(session, indent=2) + "\n")
            heartbeat.value = time.perf_counter()
            run.set()
            print("dual RM65 ready; following PAUSED; S=follow, E/D=pause in place, H=home after pause, Q=quit; no cameras or dataset recording" if teleop_only else
                  "dual RM65 ready; following PAUSED; S=reanchor and follow/record, E=stop/save, D=stop/discard, Q=quit, H=return home (idle), I=delete latest (idle)",
                  flush=True)
            latest = {}
            started_at = 0.
            sample_deadline = time.perf_counter() + raw["control"]["stale_after_s"]
            while not stop.is_set():
                if shutdown_requested:
                    follow_gate.clear()
                    stop.set()
                    break
                loop_start = time.perf_counter()
                heartbeat.value = loop_start
                collector_stage.value = 1  # arm_outputs
                if home_active is not None and loop_start > home_deadline:
                    raise TimeoutError("dual-arm return home timed out")
                received = {side: [] for side in SIDES}
                for side, process in processes.items():
                    if not process.is_alive():
                        raise RuntimeError(f"{side}: worker exited ({process.exitcode})")
                drain_arm_outputs(outputs, latest, received)
                if home_active == "pausing" and len(latest) == 2 and all(
                        not item.get("following") for item in latest.values()):
                    home_active = "both"
                    for side in SIDES:
                        home_commands[side].put(home_request)
                    monitor.update(phase="homing", last_message="returning both arms concurrently")
                collector_stage.value = 2  # events_and_session
                while True:
                    try:
                        message = events.get_nowait()
                        if message.get("error"):
                            raise RuntimeError(str(message))
                        if message.get("phase") == "runtime_home_done":
                            if (home_active == "both" and message.get("request") == home_request
                                    and message["side"] in home_pending):
                                home_pending.remove(message["side"])
                                if not home_pending:
                                    home_active = None
                                    if future is not None:
                                        monitor.update(phase="saving", last_message="both arms home; waiting for save to finish")
                                        print("Both arms home; saving still in progress; wait for SAVED before S", flush=True)
                                    else:
                                        monitor.update(phase="idle", last_message="both arms home; S to reanchor and start")
                                        print("Both arms home; following paused; S can start the next episode while background encoding continues", flush=True)
                        if message.get("phase") == "target_clamped":
                            print("joint target clamp: " + json.dumps(message), flush=True)
                        if message.get("phase") == "joint_limit_hold":
                            print("joint limit hold (last legal command): " + json.dumps(message), flush=True)
                        if message.get("phase") == "control_anchored":
                            session["arms"][message["side"]].update(message)
                            if pending_start and message.get("epoch") == anchor_epoch.value:
                                anchored.add(message["side"])
                                session["episode_anchors"].append(message)
                            session_path.write_text(json.dumps(session, indent=2) + "\n")
                    except queue.Empty:
                        break
                if camera_future is not None:
                    if camera_future.done():
                        try:
                            cameras = camera_future.result()
                        except CameraStreamError as exc:
                            camera_failed = cameras_suspended = True
                            follow_gate.clear()
                            monitor.update(phase="camera_error", last_message=f"saved data retained; cameras unavailable; S=retry, Q=quit: {exc}")
                            print(f"CAMERAS UNAVAILABLE: {exc}; saved data retained; following PAUSED. Fix connection and press S to retry; Q=quit.", flush=True)
                        else:
                            camera_failed = cameras_suspended = False
                            latest.clear()
                            monitor.update(phase="idle", last_message="cameras recovered; following paused; reset scene and press S")
                            print("Camera streams ready; following PAUSED. H=return home, S=start a new episode.", flush=True)
                        finally:
                            camera_future = None
                        if home_after_camera_recovery and not camera_failed:
                            home_after_camera_recovery = False
                            request_home()
                elif not cameras_suspended:
                    try:
                        collector_stage.value = 3  # camera_check
                        cameras.check()
                    except CameraStreamError as exc:
                        # Stop physical following before touching buffers or reopening devices.
                        follow_gate.clear()
                        if home_active is not None:
                            raise
                        lost_episode = recording or pending_start
                        cameras.end()
                        if lost_episode:
                            capture.begin(list(raw["cameras"]))
                            capture.end()
                        recording = pending_start = False
                        anchored.clear()
                        latest.clear()
                        fault = {"at": datetime.now().astimezone().isoformat(),
                                 "reason": str(exc), "episode_discarded": lost_episode,
                                 "saved_episodes": initial_total + saved}
                        session.setdefault("camera_faults", []).append(fault)
                        session_path.write_text(json.dumps(session, indent=2) + "\n")
                        cameras_suspended = True
                        if raw["recording"].get("camera_auto_reconnect", True):
                            monitor.update(phase="camera_recovery", last_message=f"following paused; current episode discarded: {exc}")
                            print(f"CAMERA FAULT: {exc}; following PAUSED; active episode discarded; reconnecting", flush=True)
                            camera_future = camera_executor.submit(recover_cameras, cameras, raw, capture, stop)
                        else:
                            monitor.update(phase="camera_error", last_message=f"following paused; stopping cameras once; S=manual retry: {exc}")
                            print(f"CAMERA FAULT: {exc}; following PAUSED; active episode discarded; automatic reconnect disabled", flush=True)
                            camera_future = camera_executor.submit(close_failed_cameras, cameras, str(exc))
                if hasattr(keys, "is_input_ready") and not keys.is_input_ready():
                    raise RuntimeError("keypad disconnected; active episode discarded")
                pair = None
                # Camera/event handling can take time. Validate the newest
                # available telemetry rather than the snapshot from loop start.
                drain_arm_outputs(outputs, latest, received)
                active_pair = len(latest) == 2 and all(
                    item.get("following") and item.get("epoch") == anchor_epoch.value
                    for item in latest.values())
                if pending_start and len(anchored) == 2 and not follow_gate.is_set():
                    follow_gate.set()
                if (recording or pending_start) and active_pair:
                    pair = pack_pair(latest, time.perf_counter(), raw["control"])
                if pending_start and pair is not None:
                    cameras.begin()
                    capture.arm_samples = {side: [] for side in SIDES}
                    recording = True
                    budget_warning_sent = False
                    pending_start = False
                    started_at = time.perf_counter()
                    monitor.update(phase="following" if teleop_only else "recording", current_episode=initial_total + saved + (len(async_saves.jobs) if async_saves else 0),
                                   last_message="both arms following; no dataset recording" if teleop_only else "both arms reanchored; following and recording")
                    print(f"both arms following{' (no recording)' if teleop_only else ' and recording'}, epoch={anchor_epoch.value}", flush=True)
                elif pending_start and loop_start > sample_deadline:
                    raise RuntimeError("dual-arm reanchor/first command timed out")
                if recording and not teleop_only:
                    used = getattr(cameras, "active_bytes", 0)
                    budget = int(raw["recording"]["max_capture_mb"] * 1024**2)
                    if not budget_warning_sent and used >= budget * .8:
                        budget_warning_sent = True
                        print(f"BUFFER WARNING: camera buffer {used / 1024**3:.1f}/{budget / 1024**3:.1f} GiB; finish the action and press E before the buffer fills", flush=True)
                        monitor.update(last_message="camera buffer above 80%; finish action and press E to save")
                    for side in SIDES:
                        capture.arm_samples[side].extend(item for item in received[side]
                            if item.get("following") and item.get("epoch") == anchor_epoch.value)
                collector_stage.value = 7  # save_or_delete
                if async_saves is not None:
                    for job in async_saves.jobs:
                        if job.validation_done.is_set() and not job.home_requested:
                            job.home_requested = True
                            print("VALIDATED: episode accepted; video saves asynchronously" if job.accepted
                                  else "VALIDATION FINISHED: episode rejected; returning home", flush=True)
                            if raw["control"].get("auto_reset_after_episode_end", False):
                                request_home()
                    finish_async_saves()
                if (future is not None and future_kind == "save" and save_validated.is_set()
                        and not save_home_requested and not cameras_suspended
                        and raw["control"].get("auto_reset_after_episode_end", False)):
                    save_home_requested = True
                    print("VALIDATED: episode passed alignment; returning home while saving continues", flush=True)
                    request_home()
                if future is not None and future.done() and future_kind == "delete":
                    dataset, removed, backup = future.result()
                    saved = max(0, saved - 1)
                    initial_total = dataset.meta.total_episodes - saved
                    if total_target is not None:
                        args.episodes = total_target - initial_total
                    future = None
                    future_kind = "save"
                    monitor.update(phase="idle", saved_episodes_total=(initial_total + saved if total_target is not None else initial_total),
                                   saved_episodes_this_run=saved, current_episode=dataset.meta.total_episodes,
                                   last_message=f"deleted episode {removed - 1}; backup={backup}")
                    print(f"Deleted latest episode; backup: {backup}", flush=True)
                    if cameras_suspended and not camera_failed and camera_future is None:
                        monitor.update(phase="camera_recovery", last_message="deletion complete; reopening camera streams")
                        camera_future = camera_executor.submit(recover_cameras, cameras, raw, capture, stop)
                if future is not None and future.done():
                    try:
                        report = future.result()
                    except AlignmentRejected as exc:
                        # Alignment rejection has not written any frames.
                        monitor.update(phase="idle", last_message=str(exc))
                        print(str(exc), flush=True)
                    else:
                        saved += 1
                        monitor.update(phase="homing" if home_active is not None else "idle", saved_episodes_this_run=saved,
                                       saved_episodes_total=(initial_total + saved if total_target is not None else initial_total), last_alignment=report,
                                       last_message="episode saved")
                        if total_target is not None:
                            print(f"SAVED: {initial_total + saved}/{total_target} total episodes; dataset={args.root}", flush=True)
                        else:
                            print(f"SAVED: {saved}/{args.episodes} new episodes; dataset={args.root}", flush=True)
                        skipped = report.get("dropped_action_lag", 0)
                        if skipped:
                            print(f"ALIGNMENT: omitted {skipped}/{report['master_considered']} invalid action ticks; all retained frames satisfy timestamp limits", flush=True)
                        session.setdefault("saved_episode_alignment", []).append({
                            "episode_index": initial_total + saved - 1, "report": report})
                        session_path.write_text(json.dumps(session, indent=2) + "\n")
                    future = None
                    if cameras_suspended and not camera_failed and camera_future is None:
                        monitor.update(phase="camera_recovery", last_message="save finished; reopening camera streams")
                        camera_future = camera_executor.submit(recover_cameras, cameras, raw, capture, stop)
                    if raw["control"].get("auto_reset_after_episode_end", False) and not save_home_requested:
                        request_home()
                    if saved >= args.episodes and home_active is None and camera_future is None:
                        break
                collector_stage.value = 4  # keypad
                for key in keys.poll():
                    key = key.lower()
                    if key == "q":
                        follow_gate.clear()
                        stop.set()
                        monitor.update(phase="stopping", last_message="Q received; exiting; start keys are ignored")
                        print("Q received: exiting. S cannot cancel exit; restart the program to collect again.", flush=True)
                        break
                    elif key == "s" and camera_failed and home_active is None and future is None and camera_future is None:
                        camera_failed = False
                        monitor.update(phase="camera_recovery", last_message="retrying camera connection; following paused")
                        camera_future = camera_executor.submit(recover_cameras, cameras, raw, capture, stop)
                    elif key == "s" and camera_future is not None:
                        print("Wait for camera recovery before S; following remains paused", flush=True)
                    elif (key == "s" and async_saves is not None and not recording and not pending_start
                          and home_active is None and not async_saves.can_start()):
                        print("Wait for episode validation or a free background-save slot before S", flush=True)
                    elif (key == "s" and saved + (len(async_saves.jobs) if async_saves else 0) < args.episodes
                          and not recording and not pending_start and future is None and home_active is None
                          and (async_saves is None or async_saves.can_start())):
                        follow_gate.clear()
                        latest.clear()
                        anchored.clear()
                        anchor_epoch.value += 1
                        pending_start = True
                        sample_deadline = time.perf_counter() + raw["control"]["startup_timeout_s"]
                        monitor.update(phase="anchoring", last_message="capturing both current relative zeros")
                        print(f"S: reanchoring both arms, epoch={anchor_epoch.value}", flush=True)
                    elif key in ("d", "e") and pending_start:
                        follow_gate.clear()
                        pending_start = False
                        monitor.update(phase="idle", last_message="start cancelled; following paused")
                    elif teleop_only and key in ("d", "e") and recording:
                        follow_gate.clear()
                        cameras.end()
                        recording = False
                        monitor.update(phase="idle", last_message="following paused in place; H=home, S=reanchor")
                        print("Following PAUSED in place; H=return home, S=reanchor and resume", flush=True)
                    elif key == "d" and recording:
                        follow_gate.clear()
                        print("D: following paused; episode discarded", flush=True)
                        cameras.end()
                        capture.begin(list(raw["cameras"]))
                        capture.end()
                        recording = False
                        monitor.update(phase="idle", last_message="episode discarded; following paused")
                        if raw["control"].get("auto_reset_after_episode_end", False):
                            request_home()
                    elif (key == "e" and recording
                          and time.perf_counter() - started_at < MIN_EPISODE_SAVE_S):
                        # Keep following/recording. Do not log synchronously
                        # before a pause, and never queue this premature E.
                        elapsed = time.perf_counter() - started_at
                        monitor.update(phase="recording", last_message=(
                            f"E ignored: {elapsed:.1f}s < {MIN_EPISODE_SAVE_S:g}s; "
                            "still recording; press E again after minimum duration"))
                    elif key == "e" and recording:
                        follow_gate.clear()
                        print("E: following paused; saving episode", flush=True)
                        cameras.end()
                        recording = False
                        cameras_suspended = bool(raw["cameras"]) and not getattr(cameras, "independent_io", False)
                        if async_saves is not None:
                            queue_current_episode()
                        else:
                            save_validated.clear()
                            save_home_requested = False
                            future = executor.submit(save_with_camera_pause, cameras, capture, dataset, raw, save_validated)
                        monitor.update(phase="saving", last_message="following paused; validating timestamps and saving")
                    elif key == "h":
                        if recording or pending_start or future is not None or camera_future is not None:
                            print("Press E to pause before H" if teleop_only else "Finish/save or discard the episode before returning home", flush=True)
                        elif home_active is None:
                            request_home()
                    elif key == "i":
                        if recording or pending_start or future is not None or home_active is not None or camera_future is not None or (async_saves is not None and async_saves.jobs):
                            print("Delete latest requires idle arms and an empty background-save queue", flush=True)
                        elif dataset.meta.total_episodes > 0:
                            future_kind = "delete"
                            cameras_suspended = camera_failed or (bool(raw["cameras"]) and not getattr(cameras, "independent_io", False))
                            future = executor.submit(delete_with_camera_pause, cameras, dataset, raw, args.root)
                            monitor.update(phase="deleting", last_message="deleting latest episode with backup")
                        else:
                            print("No saved episode to delete", flush=True)
                collector_stage.value = 5  # capture_and_monitor
                if recording and pair is not None:
                    action, state, times = pair
                    if not teleop_only:
                        capture.add_action(time.perf_counter(), {"values": action},
                                           {"values": state, "sample_time": times})
                    elapsed = time.perf_counter() - started_at
                    counts, count = capture.counts()
                    monitor.update_capture_counts(camera_counts=counts, action_count=count)
                    monitor.update(episode_elapsed_s=elapsed)
                    if episode_limit is not None and elapsed >= episode_limit:
                        follow_gate.clear()
                        print("episode time limit: following paused; saving episode", flush=True)
                        cameras.end()
                        recording = False
                        cameras_suspended = bool(raw["cameras"]) and not getattr(cameras, "independent_io", False)
                        if async_saves is not None:
                            queue_current_episode()
                        else:
                            save_validated.clear()
                            save_home_requested = False
                            future = executor.submit(save_with_camera_pause, cameras, capture, dataset, raw, save_validated)
                        monitor.update(phase="saving", last_message="episode time limit reached; following paused")
                if saved >= args.episodes and home_active is None and future is None and camera_future is None:
                    break
                collector_stage.value = 6  # cycle_wait
                stop.wait(max(0, 1 / raw["control"]["hz"] - (time.perf_counter() - loop_start)))
            if stop.is_set():
                # Preserve the fault reason even when the worker sets stop before
                # its queue feeder delivers the error message.
                for process in processes.values():
                    process.join(.1)
                while True:
                    try:
                        message = events.get_nowait()
                    except queue.Empty:
                        break
                    if message.get("error"):
                        raise RuntimeError(str(message))
            if future is not None and future_kind == "delete":
                dataset, _, _ = future.result()
                saved = max(0, saved - 1)
                future = None
            if future is not None:
                # Pending saves are included in the reported result on Q/SIGINT.
                try:
                    future.result()
                except AlignmentRejected as exc:
                    print(str(exc), flush=True)
                else:
                    saved += 1
                future = None
            finish_async_saves(wait=True)
            return {"saved_episodes": saved, "root": str(args.root)}
    finally:
        follow_gate.clear()
        stop.set()
        # A buffer/transport fault must never prevent stopping workers and the UI.
        with suppress(Exception):
            monitor.update(phase="stopping", last_message="following paused; closing recording session")
            monitor.stop()
        with suppress(Exception):
            cameras.end()
        # Stop physical control before waiting for video encoding.
        for process in processes.values():
            process.join(5)
            if process.is_alive():
                print(f"ERROR: unresponsive arm process {process.pid}; controller stop unconfirmed", flush=True)
                process.terminate()
                process.join(3)
        with suppress(Exception):
            cameras.close()
        camera_executor.shutdown(wait=True)
        if camera_future is not None:
            with suppress(Exception):
                camera_future.result().close()
        with suppress(Exception):
            keys.disconnect()
        with ExitStack() as cleanup:
            cleanup.callback(locks.close)
            for sig, handler in old_handlers.items():
                cleanup.callback(signal.signal, sig, handler)
            for output in outputs.values():
                cleanup.callback(output.close)
            cleanup.callback(events.close)
            for command_queue in home_commands.values():
                cleanup.callback(command_queue.close)
            cleanup.callback(monitor.stop)
            if dataset is not None:
                cleanup.callback(dataset.stop_image_writer)
                cleanup.callback(dataset.finalize)
            executor.shutdown(wait=True)
            if async_saves is not None:
                async_saves.close()
                finish_async_saves(wait=True, preserve_error=sys.exc_info()[0] is not None)
            if future is not None:
                try:
                    future.result()
                except AlignmentRejected as exc:
                    print(str(exc), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--episodes", type=int, default=1, help="new episodes to save")
    parser.add_argument("--total-episodes", type=int, help="cumulative target including previously saved episodes")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--teleop-only", action="store_true", help="control without cameras or training-data recording")
    parser.add_argument("--timing", action="store_true", help="print per-arm timing summaries after pausing or stopping")
    parser.add_argument("--trace-dir", type=Path, help="save per-cycle diagnostic traces in live teleop-only mode")
    parser.add_argument("--background-joint-feedback", action="store_true",
                        help="run periodic joint feedback on a separate SDK connection")
    parser.add_argument("--controls", choices=("keypad", "keyboard"), default="keypad")
    parser.add_argument("--monitor-port", type=int, default=8880)
    parser.add_argument("--no-cameras", action="store_true",
                        help="record joint/action feedback without camera devices or image features")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--check-hardware", action="store_true", help="read-only arm/leader/camera probe")
    mode.add_argument("--check-leaders", action="store_true", help="read only both leader buses; no follower/camera needed")
    args = parser.parse_args(argv)
    if args.trace_dir is not None and not (args.teleop_only and args.execute):
        parser.error("--trace-dir requires --teleop-only --execute")
    if args.background_joint_feedback and not args.execute:
        parser.error("--background-joint-feedback requires --execute")
    return args


def main(argv=None):
    args = parse_args(argv)
    raw = load_settings(args.config, no_cameras=args.no_cameras or args.teleop_only)
    if args.no_cameras:
        raw["recording"]["root"] += "-no-cameras"
        raw["recording"]["repo_id"] += "-no-cameras"
    if args.episodes < 1:
        raise ValueError("--episodes must be positive")
    if args.total_episodes is not None and args.total_episodes < 1:
        raise ValueError("--total-episodes must be positive")
    args.root = (args.root or Path(raw["recording"]["root"])).resolve()
    validate_output(args.root, raw, args.resume)
    if not args.execute and not args.check_hardware and not args.check_leaders:
        print(json.dumps({"mode": "offline_preflight", "root": str(args.root),
                          "execution_blockers": execution_blockers(raw), **contract(raw)}, indent=2))
        return 0
    configure_imports(raw)
    if args.check_leaders:
        report = leaders_preflight(raw)
        print(json.dumps(report, indent=2))
        return 0 if report["ready"] else 2
    if args.check_hardware:
        report = hardware_preflight(raw)
        print(json.dumps(report, indent=2))
        return 0 if report["ready"] else 2
    print(json.dumps(collect(raw, args), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
