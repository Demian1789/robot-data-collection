from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from dataclasses import field
import logging
import math
import queue
import threading
import time
from typing import Any

try:
    from scripts import ur10_gripper_semantics as gripper_semantics
    from scripts.collection_save_guard import can_save_episode
    from scripts.ur10_recording_monitor import build_monitor_from_config
except ModuleNotFoundError:
    from collection_save_guard import can_save_episode
    import ur10_gripper_semantics as gripper_semantics
    from ur10_recording_monitor import build_monitor_from_config


@dataclass(frozen=True)
class TimestampedSample:
    timestamp_s: float
    value: Any


@dataclass(frozen=True)
class AlignedFrame:
    master: TimestampedSample
    follower: TimestampedSample
    action: TimestampedSample
    additional_cameras: dict[str, TimestampedSample] = field(default_factory=dict)


@dataclass(frozen=True)
class AlignmentReport:
    master_total: int
    master_considered: int
    accepted: int
    dropped_camera_lag: int
    dropped_action_lag: int
    max_dropped_camera_lag: int = 0
    max_dropped_camera_fraction: float = 0.0
    max_dropped_action_lag: int = 0
    max_dropped_action_fraction: float = 0.0

    @property
    def is_strictly_aligned(self) -> bool:
        accounted_for = self.accepted + self.dropped_camera_lag + self.dropped_action_lag
        dropped_camera_fraction = (
            self.dropped_camera_lag / self.master_considered if self.master_considered > 0 else math.inf
        )
        dropped_action_fraction = (
            self.dropped_action_lag / self.master_considered if self.master_considered > 0 else math.inf
        )
        return (
            self.master_considered > 0
            and self.accepted > 0
            and accounted_for == self.master_considered
            and self.dropped_camera_lag <= self.max_dropped_camera_lag
            and dropped_camera_fraction <= self.max_dropped_camera_fraction
            and self.dropped_action_lag <= self.max_dropped_action_lag
            and dropped_action_fraction <= self.max_dropped_action_fraction
        )


@dataclass(frozen=True)
class AlignmentResult:
    frames: list[AlignedFrame]
    report: AlignmentReport


@dataclass(frozen=True)
class ActionStateSample:
    action: dict[str, Any]
    observation: dict[str, Any]


INITIAL_TCP_RESET_TIMEOUT_S = 60.0
INITIAL_TCP_RESET_POLL_INTERVAL_S = 0.1
START_INITIAL_POSE_TOLERANCE_SCALE = 2.0
SPEECH_PRIORITY_CRITICAL = 0
SPEECH_PRIORITY_NORMAL = 10
SPEECH_PRIORITY_SENTINEL = 1_000


@dataclass(order=True, frozen=True)
class _SpeechRequest:
    priority: int
    sequence: int
    generation: int = field(compare=False)
    text: str | None = field(compare=False)
    language: str | None = field(compare=False, default=None)


class StatusSpeechQueue:
    """Serialize status speech and isolate recorder control from TTS failures."""

    def __init__(self, *, enabled: bool, say_fn: Callable[..., None]) -> None:
        self._enabled = bool(enabled)
        self._say_fn = say_fn
        self._requests: queue.PriorityQueue[_SpeechRequest] = queue.PriorityQueue()
        self._sequence = 0
        self._generation = 0
        self._lock = threading.Lock()
        self._closed = False
        self._thread: threading.Thread | None = None
        if self._enabled:
            self._thread = threading.Thread(
                target=self._run,
                name="status-speech",
                daemon=True,
            )
            self._thread.start()

    def speak(
        self,
        text: str,
        *,
        language: str | None = None,
        priority: int = SPEECH_PRIORITY_NORMAL,
        replace_pending: bool = False,
    ) -> None:
        if not self._enabled:
            return
        with self._lock:
            if self._closed:
                logging.warning("Ignoring status speech after speech queue closed: %s", text)
                return
            if replace_pending:
                self._generation += 1
            sequence = self._sequence
            self._sequence += 1
            generation = self._generation
        self._requests.put(_SpeechRequest(priority, sequence, generation, text, language))

    def close(self, *, timeout_s: float = 10.0) -> None:
        thread = self._thread
        if thread is None:
            return
        with self._lock:
            if self._closed:
                return
            self._closed = True
            sequence = self._sequence
            self._sequence += 1
            generation = self._generation
        self._requests.put(_SpeechRequest(SPEECH_PRIORITY_SENTINEL, sequence, generation, None))
        thread.join(timeout=max(float(timeout_s), 0.0))
        if thread.is_alive():
            logging.warning("Status speech worker did not stop within %.1fs.", timeout_s)

    def wait_pending(self) -> None:
        self._requests.join()

    def _run(self) -> None:
        while True:
            request = self._requests.get()
            try:
                if request.text is None:
                    return
                with self._lock:
                    current_generation = self._generation
                if request.generation != current_generation:
                    continue
                try:
                    self._say_fn(request.text, blocking=True, language=request.language)
                except Exception:
                    logging.warning("Status speech failed: %s", request.text, exc_info=True)
            finally:
                self._requests.task_done()


@dataclass(frozen=True)
class EpisodeSaveJob:
    episode_index: int
    alignment: AlignmentResult
    task: str | None = None


@dataclass(frozen=True)
class EpisodeSaveResult:
    episode_index: int
    saved_episode_count: int
    accepted_frames: int


class AsyncEpisodeSaver:
    def __init__(
        self,
        *,
        max_queue_size: int,
        save_fn: Callable[[EpisodeSaveJob], EpisodeSaveResult],
        name: str = "aligned-episode-saver",
    ) -> None:
        if max_queue_size < 1:
            raise ValueError(f"max_queue_size must be >= 1, got {max_queue_size}")
        self._queue: queue.Queue[EpisodeSaveJob | None] = queue.Queue(maxsize=max_queue_size)
        self._results: queue.Queue[EpisodeSaveResult] = queue.Queue()
        self._save_fn = save_fn
        self._name = name
        self._thread: threading.Thread | None = None
        self._failure_lock = threading.Lock()
        self._failure: BaseException | None = None
        self._closed = False

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name=self._name, daemon=True)
        self._thread.start()

    def submit(self, job: EpisodeSaveJob, timeout_s: float | None = None) -> None:
        self.raise_if_failed()
        if self._closed:
            raise RuntimeError("async episode saver is closed")
        if timeout_s is None:
            self._queue.put(job)
        else:
            self._queue.put(job, timeout=timeout_s)
        self.raise_if_failed()

    def drain_results(self) -> list[EpisodeSaveResult]:
        results: list[EpisodeSaveResult] = []
        while True:
            try:
                results.append(self._results.get_nowait())
            except queue.Empty:
                break
        return results

    def join_pending(self) -> None:
        self._queue.join()
        self.raise_if_failed()

    def close(self) -> None:
        self._closed = True
        if self._thread is None:
            return
        if self._thread.is_alive():
            self._queue.put(None)
            self._thread.join(timeout=10.0)
            if self._thread.is_alive():
                logging.warning("Async episode saver did not stop within timeout.")

    def raise_if_failed(self) -> None:
        with self._failure_lock:
            failure = self._failure
        if failure is not None:
            raise RuntimeError(f"Async episode save failed: {failure}") from failure

    def _set_failure(self, exc: BaseException) -> None:
        with self._failure_lock:
            if self._failure is None:
                self._failure = exc

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                with self._failure_lock:
                    failed = self._failure is not None
                if failed:
                    continue
                try:
                    result = self._save_fn(job)
                except BaseException as exc:
                    logging.exception("Async episode save failed for episode %s.", job.episode_index)
                    self._set_failure(exc)
                else:
                    self._results.put(result)
            finally:
                self._queue.task_done()


class EpisodeCaptureBuffer:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = False
        self._cameras: dict[str, list[TimestampedSample]] = {}
        self._actions: list[TimestampedSample] = []
        self._camera_timestamp_floor_s: float | None = None

    def begin(self, camera_names: Sequence[str]) -> None:
        with self._lock:
            self._active = True
            self._cameras = {name: [] for name in camera_names}
            self._actions = []
            self._camera_timestamp_floor_s = None

    def end(self) -> None:
        with self._lock:
            self._active = False

    def add_camera_frame(self, camera_name: str, timestamp_s: float, image: Any) -> None:
        with self._lock:
            if not self._active or camera_name not in self._cameras:
                return
            if self._camera_timestamp_floor_s is not None and timestamp_s < self._camera_timestamp_floor_s:
                return
            self._cameras[camera_name].append(TimestampedSample(timestamp_s=timestamp_s, value=image))

    def prune_camera_frames_before(self, timestamp_s: float) -> None:
        """Keep a bounded camera pre-roll while preserving action samples.

        The monotonic floor also rejects an older frame that a camera polling
        thread may have copied immediately before this method acquired the
        lock and tries to append immediately afterwards.
        """
        floor_s = float(timestamp_s)
        if not math.isfinite(floor_s):
            raise ValueError(f"camera timestamp floor must be finite, got {timestamp_s!r}")
        with self._lock:
            if self._camera_timestamp_floor_s is not None:
                floor_s = max(floor_s, self._camera_timestamp_floor_s)
            self._camera_timestamp_floor_s = floor_s
            self._cameras = {
                name: [sample for sample in samples if sample.timestamp_s >= floor_s]
                for name, samples in self._cameras.items()
            }

    def add_action(self, timestamp_s: float, action: dict[str, Any], observation: dict[str, Any]) -> None:
        with self._lock:
            if not self._active:
                return
            self._actions.append(
                TimestampedSample(
                    timestamp_s=timestamp_s,
                    value=ActionStateSample(action=dict(action), observation=dict(observation)),
                )
            )

    def snapshot(self) -> tuple[dict[str, list[TimestampedSample]], list[TimestampedSample]]:
        with self._lock:
            cameras = {name: list(samples) for name, samples in self._cameras.items()}
            actions = list(self._actions)
        return cameras, actions

    def counts(self) -> tuple[dict[str, int], int]:
        with self._lock:
            cameras = {name: len(samples) for name, samples in self._cameras.items()}
            actions = len(self._actions)
        return cameras, actions


def _nearest_sample(samples: Sequence[TimestampedSample], timestamp_s: float) -> TimestampedSample | None:
    if not samples:
        return None

    timestamps = [sample.timestamp_s for sample in samples]
    index = bisect_left(timestamps, timestamp_s)
    candidates = []
    if index < len(samples):
        candidates.append(samples[index])
    if index > 0:
        candidates.append(samples[index - 1])
    return min(candidates, key=lambda sample: abs(sample.timestamp_s - timestamp_s))


def _select_master_samples(
    samples: Sequence[TimestampedSample],
    *,
    target_fps: int,
) -> list[TimestampedSample]:
    ordered = sorted(samples, key=lambda sample: sample.timestamp_s)
    if not ordered or target_fps <= 0:
        return list(ordered)

    period_s = 1.0 / target_fps
    selected: list[TimestampedSample] = []
    target_s = ordered[0].timestamp_s
    end_s = ordered[-1].timestamp_s
    used_ids: set[int] = set()

    while target_s <= end_s + period_s * 0.25:
        nearest = _nearest_sample(ordered, target_s)
        if nearest is not None and id(nearest) not in used_ids:
            selected.append(nearest)
            used_ids.add(id(nearest))
        target_s += period_s

    return selected


def align_episode_samples(
    *,
    master_camera_samples: Sequence[TimestampedSample],
    follower_camera_samples: Sequence[TimestampedSample],
    additional_camera_samples: Mapping[str, Sequence[TimestampedSample]] | None = None,
    action_samples: Sequence[TimestampedSample],
    target_fps: int,
    max_camera_lag_s: float,
    max_action_lag_s: float,
    max_dropped_camera_lag: int = 0,
    max_dropped_camera_fraction: float = 0.0,
    max_dropped_action_lag: int = 0,
    max_dropped_action_fraction: float = 0.0,
) -> AlignmentResult:
    if max_dropped_camera_lag < 0:
        raise ValueError("max_dropped_camera_lag must be >= 0")
    if not 0.0 <= max_dropped_camera_fraction <= 1.0:
        raise ValueError("max_dropped_camera_fraction must be between 0 and 1")
    if max_dropped_action_lag < 0:
        raise ValueError("max_dropped_action_lag must be >= 0")
    if not 0.0 <= max_dropped_action_fraction <= 1.0:
        raise ValueError("max_dropped_action_fraction must be between 0 and 1")

    master_selected = _select_master_samples(master_camera_samples, target_fps=target_fps)
    follower_ordered = sorted(follower_camera_samples, key=lambda sample: sample.timestamp_s)
    additional_ordered = {
        name: sorted(samples, key=lambda sample: sample.timestamp_s)
        for name, samples in (additional_camera_samples or {}).items()
    }
    action_ordered = sorted(action_samples, key=lambda sample: sample.timestamp_s)

    frames: list[AlignedFrame] = []
    dropped_camera_lag = 0
    dropped_action_lag = 0

    for master in master_selected:
        follower = _nearest_sample(follower_ordered, master.timestamp_s)
        if follower is None or abs(follower.timestamp_s - master.timestamp_s) > max_camera_lag_s:
            dropped_camera_lag += 1
            continue

        additional_cameras: dict[str, TimestampedSample] = {}
        additional_camera_lag = False
        for name, samples in additional_ordered.items():
            camera_sample = _nearest_sample(samples, master.timestamp_s)
            if camera_sample is None or abs(camera_sample.timestamp_s - master.timestamp_s) > max_camera_lag_s:
                additional_camera_lag = True
                break
            additional_cameras[name] = camera_sample
        if additional_camera_lag:
            dropped_camera_lag += 1
            continue

        action = _nearest_sample(action_ordered, master.timestamp_s)
        if action is None or abs(action.timestamp_s - master.timestamp_s) > max_action_lag_s:
            dropped_action_lag += 1
            continue

        frames.append(
            AlignedFrame(
                master=master,
                follower=follower,
                action=action,
                additional_cameras=additional_cameras,
            )
        )

    return AlignmentResult(
        frames=frames,
        report=AlignmentReport(
            master_total=len(master_camera_samples),
            master_considered=len(master_selected),
            accepted=len(frames),
            dropped_camera_lag=dropped_camera_lag,
            dropped_action_lag=dropped_action_lag,
            max_dropped_camera_lag=max_dropped_camera_lag,
            max_dropped_camera_fraction=max_dropped_camera_fraction,
            max_dropped_action_lag=max_dropped_action_lag,
            max_dropped_action_fraction=max_dropped_action_fraction,
        ),
    )


def _copy_image(image: Any) -> Any:
    copy_fn = getattr(image, "copy", None)
    if callable(copy_fn):
        return copy_fn()
    return image


def _clear_episode_buffer_if_present(dataset: Any) -> bool:
    if getattr(dataset, "episode_buffer", None) is None:
        return False
    dataset.clear_episode_buffer()
    return True


def _camera_poll_loop(
    *,
    camera_name: str,
    camera: Any,
    capture: EpisodeCaptureBuffer,
    stop_event: threading.Event,
    poll_interval_s: float,
) -> None:
    last_timestamp_s: float | None = None
    while not stop_event.is_set():
        try:
            frame_lock = getattr(camera, "frame_lock", None)
            if frame_lock is None:
                time.sleep(poll_interval_s)
                continue
            with frame_lock:
                frame = getattr(camera, "latest_color_frame", None)
                timestamp_s = getattr(camera, "latest_timestamp", None)
            if frame is not None and timestamp_s is not None and timestamp_s != last_timestamp_s:
                capture.add_camera_frame(camera_name, float(timestamp_s), _copy_image(frame))
                last_timestamp_s = float(timestamp_s)
        except Exception as exc:
            logging.warning("Failed to capture timestamped camera frame for %s: %s", camera_name, exc)
        time.sleep(poll_interval_s)


def _read_state_observation(robot: Any, fallback: dict[str, Any]) -> dict[str, Any]:
    obs: dict[str, Any] = {}

    rtde_receive = getattr(robot, "rtde_receive", None)
    if rtde_receive is not None:
        try:
            joints_rad = rtde_receive.getActualQ()
            joint_names = list(getattr(robot, "_joint_names", []))[:6]
            if not joint_names:
                joint_names = [
                    "shoulder_pan",
                    "shoulder_lift",
                    "elbow",
                    "wrist_1",
                    "wrist_2",
                    "wrist_3",
                ]
            for name, value in zip(joint_names, joints_rad, strict=False):
                obs[f"{name}.pos"] = float(math.degrees(float(value)))
        except Exception as exc:
            logging.debug("Failed to read UR10 joint state for aligned sample: %s", exc)

        try:
            tcp_pose = rtde_receive.getActualTCPPose()
            if tcp_pose is not None and len(tcp_pose) >= 6:
                obs.update(
                    {
                        "tcp.x": float(tcp_pose[0]),
                        "tcp.y": float(tcp_pose[1]),
                        "tcp.z": float(tcp_pose[2]),
                        "tcp.rx": float(tcp_pose[3]),
                        "tcp.ry": float(tcp_pose[4]),
                        "tcp.rz": float(tcp_pose[5]),
                    }
                )
        except Exception as exc:
            logging.debug("Failed to read UR10 TCP state for aligned sample: %s", exc)

    config = getattr(robot, "config", None)
    if getattr(config, "use_gripper", False) and getattr(robot, "gripper", None) is not None:
        try:
            obs["gripper.pos"] = float(robot.gripper.get_gripper_width_normalized())
        except Exception as exc:
            logging.debug("Failed to read gripper state for aligned sample: %s", exc)

    for key, value in fallback.items():
        obs.setdefault(key, value)
    return obs


def _defer_reset_until_episode_boundary(
    teleop_events: dict[str, Any],
    events: dict[str, Any],
    *,
    is_recording: bool,
) -> bool:
    reset_requested = any(
        bool(value) and (key == "reset_to_initial" or getattr(key, "value", None) == "reset_to_initial")
        for key, value in teleop_events.items()
    )
    if not is_recording or not reset_requested:
        return False

    events["reset_to_initial"] = False
    if not events.get("exit_early", False):
        events.update(
            {
                "deferred_reset_to_initial": True,
                "end_current_episode": True,
                "exit_early": True,
                "episode_end_reason": "reset_to_initial",
            }
        )
    return True


def _should_auto_reset_after_episode(
    *,
    outcome: str,
    auto_reset_requested: bool,
    dataset_auto_reset: bool,
) -> bool:
    """Return after a discard or after validation has admitted a save job."""
    if outcome == "discarded":
        return bool(auto_reset_requested)
    if outcome == "validation_passed":
        return bool(auto_reset_requested or dataset_auto_reset)
    if outcome in {"validation_failed", "save_failed"}:
        return False
    raise ValueError(f"unsupported episode outcome for automatic reset: {outcome!r}")


def _teleop_input_state(teleop: Any) -> tuple[bool, int]:
    """Read the controller safety state without touching pygame from this thread."""
    ready_method = getattr(teleop, "is_input_ready", None)
    generation_method = getattr(teleop, "get_connection_generation", None)
    try:
        ready = True if ready_method is None else bool(ready_method() if callable(ready_method) else ready_method)
        generation = (
            0
            if generation_method is None
            else int(generation_method() if callable(generation_method) else generation_method)
        )
    except Exception as exc:
        logging.error("Failed to read teleop input safety state: %s", exc)
        return False, -1
    return ready, generation


def _robot_at_verified_initial_tcp_pose(robot: Any) -> bool:
    """Return True only when measured TCP is within the robot reset tolerances."""
    config = getattr(robot, "config", None)
    target = getattr(config, "initial_pose", None)
    receive = getattr(robot, "rtde_receive", None)
    pose_error = getattr(robot, "_tcp_pose_error", None)
    if target is None or len(target) != 6 or receive is None or not callable(pose_error):
        return False
    try:
        current = receive.getActualTCPPose()
        pos_error_m, rot_error_rad = pose_error(current, target)
        pos_tolerance_m = START_INITIAL_POSE_TOLERANCE_SCALE * float(getattr(config, "reset_tcp_tolerance_pos"))
        rot_tolerance_rad = START_INITIAL_POSE_TOLERANCE_SCALE * float(getattr(config, "reset_tcp_tolerance_rot"))
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        logging.warning("Unable to verify UR10 initial TCP pose: %s", exc)
        return False
    return bool(pos_error_m < pos_tolerance_m and rot_error_rad < rot_tolerance_rad)


def _function_control_messages(teleop: Any) -> tuple[str, str, str]:
    """Return monitor text for the actual function-control device in use."""
    reader = getattr(teleop, "key_reader", None)
    description = str(getattr(reader, "description", "")).lower()
    if "keypad" in description:
        return (
            "USB keypad",
            "press keypad S to start",
            "keypad disconnected or disarmed; reconnect before starting",
        )
    if "terminal" in description or "keyboard" in description:
        return (
            "keyboard",
            "press keyboard S to start",
            "keyboard controls are unavailable; restore input before starting",
        )
    return (
        "gamepad",
        "press gamepad B/Circle to start",
        "gamepad disconnected or disarmed; re-arm before starting",
    )


def _mark_input_unavailable(events: dict[str, Any], *, is_recording: bool, generation: int) -> None:
    """Persist input loss in recorder state and reject an in-flight episode."""
    events["teleop_ready"] = False
    events["teleop_generation"] = generation
    events["start_episode"] = False
    if is_recording:
        events.update(
            {
                "discard_current_episode": True,
                "exit_early": True,
                "episode_end_reason": "gamepad_disconnected",
            }
        )


def _control_loop_aligned(
    *,
    robot: Any,
    teleop: Any,
    action_buffer: Any,
    observation_buffer: Any,
    capture: EpisodeCaptureBuffer,
    events: dict[str, Any],
    event_lock: threading.Lock,
    stop_event: threading.Event,
    control_hz: float,
    teleop_action_processor: Any,
    robot_action_processor: Any,
    episode_gated_teleop: bool = False,
    auto_reset_after_episode_end: bool = False,
) -> None:
    from lerobot.scripts.lerobot_record import _apply_teleop_events_to_record_events
    from lerobot.scripts.lerobot_record import _cancel_reset_to_initial_pose
    from lerobot.scripts.lerobot_record import _read_teleop_events
    from lerobot.scripts.lerobot_record import _reset_to_initial_pose_pending
    from lerobot.scripts.lerobot_record import _sync_teleop_hold_pose_to_robot
    from lerobot.teleoperators.utils import TeleopEvents
    from lerobot.utils.robot_utils import precise_sleep

    def get_event(key: str, default: Any = None) -> Any:
        with event_lock:
            return events.get(key, default)

    logging.info("Aligned control loop started at %.1f Hz.", control_hz)
    if not episode_gated_teleop:
        _sync_teleop_hold_pose_to_robot(teleop)
    reset_pending = _reset_to_initial_pose_pending(robot)
    last_slow_warning_t = 0.0
    period_s = 1.0 / control_hz

    try:
        while not stop_event.is_set() and not get_event("stop_recording", default=False):
            loop_start_t = time.perf_counter()
            reset_cancelled_this_cycle = False
            ready_at_cycle_start, generation_at_cycle_start = _teleop_input_state(teleop)
            read_control_sample = getattr(teleop, "read_control_sample", None)
            if callable(read_control_sample):
                teleop_events, act = read_control_sample()
            else:
                teleop_events = _read_teleop_events(teleop)
                act = None
            if bool(getattr(act, "quit_requested", False)):
                with event_lock:
                    events.update(
                        {
                            "stop_recording": True,
                            "discard_current_episode": True,
                            "exit_early": True,
                            "episode_end_reason": "operator_quit",
                        }
                    )
                stop_event.set()
                continue
            ready_after_poll, generation_after_poll = _teleop_input_state(teleop)
            input_unstable = (
                not ready_at_cycle_start or not ready_after_poll or generation_after_poll != generation_at_cycle_start
            )
            stable_unarmed = (
                not ready_at_cycle_start and not ready_after_poll and generation_after_poll == generation_at_cycle_start
            )
            with event_lock:
                allow_episode_controls = bool(events.get("is_recording", False))
                if bool(getattr(act, "rb_rising", False)):
                    if allow_episode_controls:
                        events["delete_latest_rejected"] = True
                    elif not events.get("delete_latest_busy", False):
                        events["delete_latest_requested"] = True
                        events["delete_latest_busy"] = True
                        events["start_episode"] = False
                        events["start_after_reset"] = False
                if events.get("delete_latest_busy", False):
                    # Keep reset/safety control running, but reject starts until
                    # the writer, dataset swap, counter update and speech finish.
                    teleop_events = {}
                    events["start_episode"] = False
                    events["start_after_reset"] = False
                if allow_episode_controls:
                    if teleop_events.get(TeleopEvents.END_EPISODE) and not can_save_episode(
                        max(0.0, loop_start_t - events.get("episode_started_at", loop_start_t)),
                        notify=logging.info,
                    ):
                        teleop_events = {**teleop_events, TeleopEvents.END_EPISODE: False}
                    _apply_teleop_events_to_record_events(teleop_events, events, allow_episode_controls=True)
                    if episode_gated_teleop and (
                        teleop_events.get(TeleopEvents.END_EPISODE) or events.get("discard_current_episode", False)
                    ):
                        events["auto_reset_after_episode_end"] = auto_reset_after_episode_end
                    _defer_reset_until_episode_boundary(
                        teleop_events,
                        events,
                        is_recording=True,
                    )
                else:
                    if teleop_events.get(TeleopEvents.RESET_TO_INITIAL):
                        events["reset_to_initial"] = True
                    if teleop_events.get(TeleopEvents.START_EPISODE):
                        if episode_gated_teleop:
                            events["start_after_reset"] = True
                            if _reset_to_initial_pose_pending(robot):
                                logging.info("Episode start armed; waiting for automatic return to finish.")
                            elif _robot_at_verified_initial_tcp_pose(robot):
                                _sync_teleop_hold_pose_to_robot(teleop)
                                events["start_after_reset"] = False
                                events["start_episode"] = True
                            else:
                                logging.info(
                                    "UR10 is not at the verified initial pose; returning before episode start."
                                )
                                events["reset_to_initial"] = True
                        elif _reset_to_initial_pose_pending(robot):
                            _cancel_reset_to_initial_pose(robot, teleop)
                            reset_cancelled_this_cycle = True
                            events["reset_cancelled_voice_pending"] = True
                            events["start_episode"] = True
                        else:
                            events["start_episode"] = True

                    if (
                        episode_gated_teleop
                        and events.get("start_after_reset", False)
                        and not events.get("start_episode", False)
                        and not _reset_to_initial_pose_pending(robot)
                    ):
                        if _robot_at_verified_initial_tcp_pose(robot):
                            _sync_teleop_hold_pose_to_robot(teleop)
                            events["start_after_reset"] = False
                            events["start_episode"] = True
                        else:
                            events["reset_to_initial"] = True

                events["teleop_ready"] = ready_after_poll
                events["teleop_generation"] = generation_after_poll
                if input_unstable:
                    _mark_input_unavailable(
                        events,
                        is_recording=allow_episode_controls,
                        generation=generation_after_poll,
                    )

                should_reset = bool(events.get("reset_to_initial", False))
                if should_reset:
                    events["reset_to_initial"] = False
                terminal_or_stopping = bool(events.get("exit_early", False) or events.get("stop_recording", False))
                reset_motion_active = bool(should_reset or _reset_to_initial_pose_pending(robot))
                gated_idle = bool(episode_gated_teleop and not allow_episode_controls and not reset_motion_active)
                suppress_action = bool(input_unstable or terminal_or_stopping or gated_idle)
                allow_unarmed_reset_tick = bool(
                    stable_unarmed and not allow_episode_controls and not terminal_or_stopping
                )

            if should_reset and hasattr(robot, "request_reset_to_initial_pose"):
                logging.info("Requesting reset to initial pose...")
                robot.request_reset_to_initial_pose()
                reset_pending = _reset_to_initial_pose_pending(robot)
                with event_lock:
                    events["reset_started_voice_pending"] = True

            if suppress_action:
                if allow_unarmed_reset_tick and _reset_to_initial_pose_pending(robot):
                    # UR10 reset advances inside send_action(). An empty action
                    # cannot contain stale gamepad motion or a gripper command,
                    # but still advances the known-pose reset while disarmed.
                    robot.send_action({})
                precise_sleep(max(period_s - (time.perf_counter() - loop_start_t), 0.0))
                continue

            obs_for_processors = _read_control_observation_for_aligned(robot, observation_buffer.latest())
            if act is None:
                act = teleop.get_action()
                ready_after_action, generation_after_action = _teleop_input_state(teleop)
                if not ready_after_action or generation_after_action != generation_after_poll:
                    with event_lock:
                        _mark_input_unavailable(
                            events,
                            is_recording=bool(events.get("is_recording", False)),
                            generation=generation_after_action,
                        )
                    precise_sleep(max(period_s - (time.perf_counter() - loop_start_t), 0.0))
                    continue
            execute_control_sample = getattr(teleop, "execute_control_sample", None)
            if callable(execute_control_sample):
                if _reset_to_initial_pose_pending(robot):
                    sent_action = robot.send_action({})
                    state_observation = _read_state_observation(robot, fallback=obs_for_processors)
                    action_values = {
                        key: float(sent_action.get(key, state_observation[key]))
                        for key in ("tcp.x", "tcp.y", "tcp.z", "tcp.rx", "tcp.ry", "tcp.rz")
                    }
                    action_values["gripper.pos"] = 2.0 * float(state_observation["gripper.pos"]) - 1.0
                    robot_action_to_send = dict(sent_action)
                else:
                    action_values, state_observation = execute_control_sample(robot, act)
                    robot_action_to_send = dict(action_values)
                    sent_action = dict(action_values)
            else:
                action_values = teleop_action_processor((act, obs_for_processors))
                robot_action_to_send = robot_action_processor((action_values, obs_for_processors))
                sent_action = robot.send_action(robot_action_to_send)
                state_observation = _read_state_observation(robot, fallback=obs_for_processors)
            snapshot = action_buffer.update(action_values, robot_action_to_send, sent_action)

            observation_buffer.update(state_observation)
            dataset_action = gripper_semantics.teleop_action_to_official_dataset_action(snapshot.action_values)
            dataset_observation = gripper_semantics.hardware_observation_to_official_dataset_observation(
                state_observation
            )
            capture.add_action(snapshot.timestamp_s, dataset_action, dataset_observation)

            runtime_step_logger = getattr(teleop, "log_runtime_step", None)
            if callable(runtime_step_logger):
                try:
                    runtime_step_logger(robot_action_to_send, sent_action)
                except Exception as exc:
                    logging.warning("Failed to emit teleop runtime log step: %s", exc)

            reset_pending_now = _reset_to_initial_pose_pending(robot)
            if reset_pending and not reset_pending_now:
                _sync_teleop_hold_pose_to_robot(teleop)
                if not reset_cancelled_this_cycle:
                    with event_lock:
                        events["reset_completed_voice_pending"] = True
            reset_pending = reset_pending_now

            dt_s = time.perf_counter() - loop_start_t
            sleep_time_s = period_s - dt_s
            if sleep_time_s < 0:
                now = time.perf_counter()
                if now - last_slow_warning_t >= 1.0:
                    logging.warning(
                        "Aligned control loop is running slower (%.1f Hz) than target %.1f Hz.",
                        1.0 / dt_s if dt_s > 0 else 0.0,
                        control_hz,
                    )
                    last_slow_warning_t = now
            precise_sleep(max(sleep_time_s, 0.0))
    except Exception as exc:
        print(f"Aligned control loop error: {type(exc).__name__}: {exc}", flush=True)
        logging.exception("Aligned control loop crashed; stopping recording.")
        with event_lock:
            events.update(
                {
                    "stop_recording": True,
                    "discard_current_episode": True,
                    "exit_early": True,
                    "episode_end_reason": "control_loop_error",
                }
            )
        stop_event.set()
    finally:
        logging.info("Aligned control loop stopped.")


def _read_control_observation_for_aligned(robot: Any, fallback: dict[str, Any]) -> dict[str, Any]:
    tcp_keys = ("tcp.x", "tcp.y", "tcp.z", "tcp.rx", "tcp.ry", "tcp.rz")
    obs = {key: fallback[key] for key in tcp_keys if key in fallback}
    config = getattr(robot, "config", None)
    if getattr(config, "control_mode", None) != "tcp":
        return obs

    rtde_receive = getattr(robot, "rtde_receive", None)
    if rtde_receive is None:
        return obs
    try:
        tcp_pose = rtde_receive.getActualTCPPose()
    except Exception as exc:
        logging.debug("Failed to read control TCP pose: %s", exc)
        return obs
    if tcp_pose is None or len(tcp_pose) < 6:
        return obs
    obs.update(
        {
            "tcp.x": float(tcp_pose[0]),
            "tcp.y": float(tcp_pose[1]),
            "tcp.z": float(tcp_pose[2]),
            "tcp.rx": float(tcp_pose[3]),
            "tcp.ry": float(tcp_pose[4]),
            "tcp.rz": float(tcp_pose[5]),
        }
    )
    return obs


def _episode_end_speech(
    episode_index: int,
    reason: str | None,
) -> tuple[str, str, str, int] | None:
    if reason in {"end_episode", "manual", "timeout"}:
        return (
            "end",
            f"Episode {episode_index} ended; validating",
            f"第{episode_index}条录制结束, 正在校验",
            SPEECH_PRIORITY_NORMAL,
        )
    if reason == "reset_to_initial":
        return (
            "end",
            f"Episode {episode_index} ended for return home; validating",
            f"第{episode_index}条录制结束, 正在回位并校验",
            SPEECH_PRIORITY_NORMAL,
        )
    if reason == "gamepad_disconnected":
        return (
            "input_lost",
            f"Function controls disconnected; episode {episode_index} will not be saved",
            f"控制键盘已断开, 第{episode_index}条未保存",
            SPEECH_PRIORITY_CRITICAL,
        )
    if reason == "control_loop_error":
        return (
            "control_error",
            f"Robot control failed; episode {episode_index} will not be saved",
            f"机器人控制异常, 第{episode_index}条未保存",
            SPEECH_PRIORITY_CRITICAL,
        )
    return None


def _wait_for_episode_start(
    events: dict[str, Any],
    event_lock: threading.Lock,
    stop_event: threading.Event,
    *,
    idle_callback: Callable[[], None] | None = None,
) -> bool:
    logging.info("Waiting for episode start (Space or gamepad B/Circle).")
    with event_lock:
        events["is_recording"] = False

    while not stop_event.is_set():
        with event_lock:
            started = (
                bool(events.get("start_episode", False))
                and bool(events.get("teleop_ready", True))
                and not events.get("delete_latest_busy", False)
                and not events.get("stop_recording", False)
            )
            stopped = bool(events.get("stop_recording", False))
            if started:
                events["start_episode"] = False
                return True
            if stopped:
                return False
        if idle_callback is not None:
            idle_callback()
        time.sleep(0.05)
    return False


def _capture_episode(
    *,
    capture: EpisodeCaptureBuffer,
    camera_names: Sequence[str],
    events: dict[str, Any],
    event_lock: threading.Lock,
    stop_event: threading.Event,
    control_time_s: int | float,
    monitor: Any | None = None,
    current_episode: int | None = None,
    idle_callback: Callable[[], None] | None = None,
) -> str:
    unlimited = float(control_time_s) <= 0.0
    capture.begin(camera_names)
    start_episode_t = time.perf_counter()
    with event_lock:
        events["current_frame_count"] = 0
        events["episode_started_at"] = start_episode_t
        events["is_recording"] = True

    timestamp = 0.0
    last_monitor_t = 0.0
    last_idle_callback_t = 0.0
    try:
        while (unlimited or timestamp < control_time_s) and not stop_event.is_set():
            with event_lock:
                exit_early = bool(events.get("exit_early", False))
                manual_save = (
                    exit_early
                    and not any(
                        events.get(key) for key in ("discard_current_episode", "rerecord_episode", "stop_recording")
                    )
                    and events.get("episode_end_reason") in {None, "manual", "end_episode"}
                )
                if manual_save and not can_save_episode(time.perf_counter() - start_episode_t, notify=logging.info):
                    events["exit_early"] = False
                    events["end_current_episode"] = False
                    events["episode_end_reason"] = None
                    events["auto_reset_after_episode_end"] = False
                    exit_early = False
                if exit_early:
                    if events.get("episode_end_reason") is None:
                        if events.get("discard_current_episode"):
                            events["episode_end_reason"] = "discarded"
                        elif events.get("rerecord_episode"):
                            events["episode_end_reason"] = "rerecord"
                        elif events.get("stop_recording"):
                            events["episode_end_reason"] = "stop_recording"
                        else:
                            events["episode_end_reason"] = "manual"
                    events["exit_early"] = False
                    break
                if events.get("stop_recording"):
                    events["episode_end_reason"] = events.get("episode_end_reason") or "stop_recording"
                    break

            time.sleep(0.01)
            timestamp = time.perf_counter() - start_episode_t
            if idle_callback is not None and timestamp - last_idle_callback_t >= 0.05:
                idle_callback()
                last_idle_callback_t = timestamp
            if monitor is not None and timestamp - last_monitor_t >= 1.0:
                camera_counts, action_count = capture.counts()
                monitor.update(
                    phase="recording",
                    current_episode=current_episode,
                    episode_elapsed_s=timestamp,
                    episode_limit_s=None if unlimited else float(control_time_s),
                    camera_counts=camera_counts,
                    action_count=action_count,
                )
                last_monitor_t = timestamp
    finally:
        capture.end()
        with event_lock:
            if not unlimited and events.get("episode_end_reason") is None and timestamp >= control_time_s:
                events["episode_end_reason"] = "timeout"
            events["is_recording"] = False
            events.pop("episode_started_at", None)

    with event_lock:
        return str(events.get("episode_end_reason") or "manual")


def write_aligned_episode(
    *,
    capture: EpisodeCaptureBuffer,
    dataset: Any,
    robot_observation_processor: Any,
    single_task: str,
    master_camera: str,
    follower_camera: str,
    max_camera_lag_s: float,
    max_action_lag_s: float,
) -> AlignmentReport:
    camera_samples, action_samples = capture.snapshot()
    alignment = align_episode_samples(
        master_camera_samples=camera_samples.get(master_camera, []),
        follower_camera_samples=camera_samples.get(follower_camera, []),
        additional_camera_samples={
            name: samples for name, samples in camera_samples.items() if name not in {master_camera, follower_camera}
        },
        action_samples=action_samples,
        target_fps=dataset.fps,
        max_camera_lag_s=max_camera_lag_s,
        max_action_lag_s=max_action_lag_s,
    )
    return write_aligned_frames(
        alignment=alignment,
        dataset=dataset,
        robot_observation_processor=robot_observation_processor,
        single_task=single_task,
        master_camera=master_camera,
        follower_camera=follower_camera,
    )


def write_aligned_frames(
    *,
    alignment: AlignmentResult,
    dataset: Any,
    robot_observation_processor: Any,
    single_task: str,
    master_camera: str,
    follower_camera: str,
) -> AlignmentReport:
    if not alignment.report.is_strictly_aligned:
        return alignment.report

    from lerobot.datasets.utils import build_dataset_frame
    from lerobot.utils.constants import ACTION
    from lerobot.utils.constants import OBS_STR

    for frame in alignment.frames:
        action_state = frame.action.value
        if not isinstance(action_state, ActionStateSample):
            raise TypeError(f"expected ActionStateSample, got {type(action_state)}")

        obs = dict(action_state.observation)
        obs[master_camera] = frame.master.value
        obs[follower_camera] = frame.follower.value
        obs.update({name: sample.value for name, sample in frame.additional_cameras.items()})
        obs_processed = robot_observation_processor(obs)
        observation_frame = build_dataset_frame(dataset.features, obs_processed, prefix=OBS_STR)
        action_frame = build_dataset_frame(dataset.features, action_state.action, prefix=ACTION)
        dataset.add_frame({**observation_frame, **action_frame, "task": single_task})

    return alignment.report


def _episode_limit_or_none(episode_time_s: float | int) -> float | None:
    episode_time_s = float(episode_time_s)
    return None if episode_time_s <= 0.0 else episode_time_s


def _reset_before_episode_enabled(alignment_config: dict[str, Any]) -> bool:
    return bool(alignment_config.get("reset_before_episode", True))


def _capture_current_tcp_as_initial_pose(robot: Any) -> tuple[float, ...]:
    """Use the connected robot's current TCP pose as this session's return pose."""
    receiver = getattr(robot, "rtde_receive", None)
    config = getattr(robot, "config", None)
    if receiver is None or not hasattr(receiver, "getActualTCPPose"):
        raise RuntimeError("robot does not expose its current TCP pose")
    if config is None or not hasattr(config, "initial_pose"):
        raise RuntimeError("robot config does not support an initial TCP pose")
    pose = tuple(float(value) for value in receiver.getActualTCPPose())
    if len(pose) != 6 or not all(math.isfinite(value) for value in pose):
        raise RuntimeError(f"invalid current UR10 TCP pose: {pose!r}")
    config.initial_pose = list(pose)
    logging.info("Captured session return TCP pose: %s", config.initial_pose)
    return pose


def _resolve_episode_task(
    episode_index: int,
    *,
    single_task: str,
    episode_task_provider: Callable[[int], str] | None,
) -> str:
    task = single_task if episode_task_provider is None else episode_task_provider(episode_index)
    if not isinstance(task, str) or not task.strip():
        raise ValueError(f"episode {episode_index} resolved to an empty task")
    return task.strip()


def _resolve_episode_start_speech(
    episode_index: int,
    episode_start_speech_provider: Callable[[int], str] | None,
) -> str:
    if episode_start_speech_provider is None:
        return f"开始录制第{episode_index}条"
    text = str(episode_start_speech_provider(episode_index)).strip()
    if not text:
        raise ValueError(f"episode start speech provider returned an empty message for episode {episode_index}")
    return text


def _saved_episode_speech(saved_episodes: int, target_total_episodes: int) -> tuple[str, str]:
    remaining = max(int(target_total_episodes) - int(saved_episodes), 0)
    return (
        f"Save successful. {saved_episodes} episodes collected, {remaining} remaining.",
        f"保存成功, 已采集{saved_episodes}条, 剩余{remaining}条",
    )


def _failed_save_speech(saved_episodes: int, target_total_episodes: int) -> tuple[str, str]:
    remaining = max(int(target_total_episodes) - int(saved_episodes), 0)
    return (
        f"Save failed. {saved_episodes} episodes collected, {remaining} remaining. Please record again.",
        f"保存失败, 已采集{saved_episodes}条, 剩余{remaining}条, 请重新录制",
    )


def _force_reset_to_initial_tcp_pose(
    robot: Any,
    *,
    timeout_s: float = INITIAL_TCP_RESET_TIMEOUT_S,
    poll_interval_s: float = INITIAL_TCP_RESET_POLL_INTERVAL_S,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> None:
    from lerobot.scripts.lerobot_record import _reset_to_initial_pose_pending

    request_reset = getattr(robot, "request_reset_to_initial_pose", None)
    if not callable(request_reset):
        raise RuntimeError("robot does not support forced reset to initial TCP pose")

    request_reset()
    deadline_s = monotonic_fn() + timeout_s
    while _reset_to_initial_pose_pending(robot):
        remaining_s = deadline_s - monotonic_fn()
        if remaining_s <= 0.0:
            raise RuntimeError(f"failed to reset robot to initial TCP pose within {timeout_s:.1f}s")
        sleep_fn(min(poll_interval_s, remaining_s))


def _wait_for_control_loop_reset(
    robot: Any,
    events: dict[str, Any],
    event_lock: threading.Lock,
    stop_event: threading.Event,
    *,
    idle_callback: Callable[[], None] | None = None,
    timeout_s: float = INITIAL_TCP_RESET_TIMEOUT_S,
    poll_interval_s: float = INITIAL_TCP_RESET_POLL_INTERVAL_S,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> bool:
    """Wait for an event-driven reset while background saving continues."""
    deadline_s = monotonic_fn() + timeout_s
    while not stop_event.is_set():
        if idle_callback is not None:
            idle_callback()
        with event_lock:
            reset_request_pending = bool(events.get("reset_to_initial", False))
        if not reset_request_pending and _robot_at_verified_initial_tcp_pose(robot):
            return True
        remaining_s = deadline_s - monotonic_fn()
        if remaining_s <= 0.0:
            raise RuntimeError(f"failed to reset robot to initial TCP pose within {timeout_s:.1f}s")
        sleep_fn(min(poll_interval_s, remaining_s))
    return False


def _move_to_initial_tcp_pose_before_control(robot: Any, *, timeout_s: float = INITIAL_TCP_RESET_TIMEOUT_S) -> None:
    """Perform the configured blocking return before GELLO control starts."""
    move_to_initial = getattr(robot, "move_to_initial_pose", None)
    if not callable(move_to_initial):
        raise RuntimeError("robot does not support blocking startup return to initial TCP pose")
    if move_to_initial(timeout=timeout_s) is not True:
        raise RuntimeError(f"failed to reach the configured initial TCP pose within {timeout_s:.1f}s")


def record_aligned_gamepad_v3(
    cfg: Any,
    alignment_config: dict[str, Any],
    monitor_config: dict[str, Any] | None = None,
    teleop_factory: Callable[[Any], Any] | None = None,
    episode_task_provider: Callable[[int], str] | None = None,
    episode_start_speech_provider: Callable[[int], str] | None = None,
) -> Any:
    from dataclasses import asdict
    from pprint import pformat

    from lerobot.datasets.integrity_check import run_dataset_integrity_check
    from lerobot.datasets.pipeline_features import aggregate_pipeline_dataset_features
    from lerobot.datasets.pipeline_features import create_initial_features
    from lerobot.datasets.utils import combine_feature_dicts
    from lerobot.processor import make_default_processors
    from lerobot.robots import make_robot_from_config
    from lerobot.scripts.lerobot_record import EpisodeStatusWindow
    from lerobot.scripts.lerobot_record import _rumble_teleop
    from lerobot.scripts.lerobot_record import _run_post_record_integrity_check
    from lerobot.scripts.lerobot_record import _should_resume_recording
    from lerobot.scripts.lerobot_record_decoupled_gamepad import LatestActionBuffer
    from lerobot.scripts.lerobot_record_decoupled_gamepad import LatestObservationBuffer
    from lerobot.scripts.lerobot_record_decoupled_gamepad import _checkpoint_dataset_after_episode
    from lerobot.scripts.lerobot_record_decoupled_gamepad import _finalize_dataset_after_episode
    from lerobot.scripts.lerobot_record_decoupled_gamepad import _open_dataset_for_recording
    from lerobot.teleoperators import Teleoperator
    from lerobot.teleoperators import make_teleoperator_from_config
    from lerobot.utils.control_utils import init_keyboard_listener
    from lerobot.utils.control_utils import is_headless
    from lerobot.utils.utils import init_logging
    from lerobot.utils.utils import say
    from lerobot.utils.visualization_utils import init_rerun

    init_logging()
    logging.info(pformat(asdict(cfg)))
    logging.info("Aligned recording config: %s", pformat(alignment_config))
    logging.info("Recording monitor config: %s", pformat(monitor_config or {}))

    voice_language = getattr(cfg, "voice_language", None)
    voice_messages = {
        "start": "开始录制",
        "end": "本条录制结束, 正在校验",
        "saved": "保存成功",
        "discarded": "已丢弃当前录制",
        "alignment_failed": "本条校验失败, 未保存, 请重新录制",
        "save_failed": "数据保存失败, 请停止并检查",
        "input_lost": "控制键盘已断开, 本条未保存",
        "control_error": "机器人控制异常, 本条未保存",
        "reset_started": "正在回到初始位置",
        "reset_completed": "已回到初始位置",
        "reset_cancelled": "回位已取消",
        "rerecord": "重新录制",
        "stopping": "正在安全停止并等待保存",
        "stopped": "采集已安全停止, 数据保存完成",
        "cleanup_failed": "采集已停止, 但清理异常, 请检查",
    }
    speech = StatusSpeechQueue(enabled=bool(cfg.play_sounds), say_fn=say)

    def speak_status(
        key: str,
        english: str,
        *,
        chinese: str | None = None,
        priority: int = SPEECH_PRIORITY_NORMAL,
    ) -> None:
        logging.info(english)
        text = chinese or voice_messages.get(key, english) if voice_language == "cmn" else english
        speech.speak(
            text,
            language="cmn" if voice_language == "cmn" else None,
            priority=priority,
            replace_pending=priority <= SPEECH_PRIORITY_CRITICAL,
        )

    if cfg.policy is not None:
        raise ValueError("Aligned UR10 gamepad recorder only supports teleoperation.")
    if cfg.teleop is None:
        raise ValueError("Aligned UR10 gamepad recorder requires a teleoperator config.")

    if cfg.display_data:
        init_rerun(session_name="recording", ip=cfg.display_ip, port=cfg.display_port)

    robot = make_robot_from_config(cfg.robot)
    teleop = teleop_factory(robot) if teleop_factory is not None else make_teleoperator_from_config(cfg.teleop)
    if teleop_factory is None and not isinstance(teleop, Teleoperator):
        raise ValueError("Aligned UR10 gamepad recorder supports exactly one gamepad-style Teleoperator.")

    teleop_action_processor, robot_action_processor, robot_observation_processor = make_default_processors()
    dataset_features = combine_feature_dicts(
        aggregate_pipeline_dataset_features(
            pipeline=teleop_action_processor,
            initial_features=create_initial_features(action=robot.action_features),
            use_videos=cfg.dataset.video,
        ),
        aggregate_pipeline_dataset_features(
            pipeline=robot_observation_processor,
            initial_features=create_initial_features(observation=robot.observation_features),
            use_videos=cfg.dataset.video,
        ),
    )

    dataset = None
    listener = None
    status_window = None
    control_stop_event = threading.Event()
    camera_stop_event = threading.Event()
    control_thread = None
    camera_threads: list[threading.Thread] = []
    saver: AsyncEpisodeSaver | None = None
    drain_save_results_fn: Callable[[], None] | None = None
    save_failure_announced = False
    capture = EpisodeCaptureBuffer()
    effective_resume, dataset_root = _should_resume_recording(cfg)
    logging.info("Dataset path %s -> auto resume=%s", dataset_root, effective_resume)
    monitor_options = dict(monitor_config or {})
    target_total_episodes = int(monitor_options.get("target_total_episodes", cfg.dataset.num_episodes))
    monitor = build_monitor_from_config(monitor_options)
    monitor.update(
        phase="starting",
        dataset_root=str(dataset_root),
        target_new_episodes=int(cfg.dataset.num_episodes),
        target_total_episodes=target_total_episodes,
        episode_limit_s=_episode_limit_or_none(cfg.dataset.episode_time_s),
    )
    monitor.start()

    master_camera = str(alignment_config.get("master_camera", "third"))
    follower_camera = str(alignment_config.get("follower_camera", "wrist"))
    max_camera_lag_s = float(alignment_config.get("max_camera_lag_s", 0.025))
    max_action_lag_s = float(alignment_config.get("max_action_lag_s", 0.030))
    max_dropped_camera_lag = int(alignment_config.get("max_dropped_camera_lag", 0))
    max_dropped_camera_fraction = float(alignment_config.get("max_dropped_camera_fraction", 0.0))
    max_dropped_action_lag = int(alignment_config.get("max_dropped_action_lag", 0))
    max_dropped_action_fraction = float(alignment_config.get("max_dropped_action_fraction", 0.0))
    camera_poll_interval_s = float(alignment_config.get("camera_poll_interval_s", 0.002))
    async_save_queue_size = int(alignment_config.get("async_save_queue_size", 1))
    reset_before_episode = _reset_before_episode_enabled(alignment_config)
    episode_gated_teleop = bool(alignment_config.get("episode_gated_teleop", False))
    capture_startup_pose_as_initial = bool(alignment_config.get("capture_startup_pose_as_initial", False))
    reset_on_startup = bool(alignment_config.get("reset_on_startup", False))
    auto_reset_after_episode_end = bool(alignment_config.get("auto_reset_after_episode_end", False))
    if async_save_queue_size < 1:
        raise ValueError(f"async_save_queue_size must be >= 1, got {async_save_queue_size}")
    if max_dropped_camera_lag < 0:
        raise ValueError("max_dropped_camera_lag must be >= 0")
    if not 0.0 <= max_dropped_camera_fraction <= 1.0:
        raise ValueError("max_dropped_camera_fraction must be between 0 and 1")
    if max_dropped_action_lag < 0:
        raise ValueError("max_dropped_action_lag must be >= 0")
    if not 0.0 <= max_dropped_action_fraction <= 1.0:
        raise ValueError("max_dropped_action_fraction must be between 0 and 1")

    try:
        dataset = _open_dataset_for_recording(
            cfg=cfg,
            robot=robot,
            dataset_features=dataset_features,
            resume=effective_resume,
        )
        control_label, start_prompt, unavailable_prompt = _function_control_messages(teleop)
        monitor.update(
            phase="connecting",
            saved_episodes_total=int(getattr(dataset, "num_episodes", 0)),
            last_message=f"connecting robot and {control_label}",
        )

        robot.connect()
        if capture_startup_pose_as_initial:
            _capture_current_tcp_as_initial_pose(robot)
        if reset_on_startup:
            monitor.update(phase="resetting", last_message="returning UR10 to fixed startup TCP pose")
            logging.info("Returning UR10 to the configured fixed TCP pose before enabling GELLO.")
            _move_to_initial_tcp_pose_before_control(robot)
            logging.info("UR10 startup return completed; enabling GELLO input.")
        teleop.connect()

        missing_cameras = {master_camera, follower_camera}.difference(getattr(robot, "cameras", {}).keys())
        if missing_cameras:
            raise ValueError(f"missing configured cameras for alignment: {sorted(missing_cameras)}")

        for camera_name, camera in robot.cameras.items():
            thread = threading.Thread(
                target=_camera_poll_loop,
                name=f"aligned-camera-{camera_name}",
                daemon=True,
                kwargs={
                    "camera_name": camera_name,
                    "camera": camera,
                    "capture": capture,
                    "stop_event": camera_stop_event,
                    "poll_interval_s": camera_poll_interval_s,
                },
            )
            thread.start()
            camera_threads.append(thread)

        listener, events = init_keyboard_listener()
        event_lock = threading.Lock()
        initial_input_ready, initial_input_generation = _teleop_input_state(teleop)
        events["teleop_ready"] = initial_input_ready
        events["teleop_generation"] = initial_input_generation
        action_buffer = LatestActionBuffer()
        observation_buffer = LatestObservationBuffer()
        episode_lengths: list[int] = []
        if effective_resume and dataset is not None and dataset.meta.episodes is not None:
            try:
                episode_lengths = list(dataset.meta.episodes["length"])
            except Exception as exc:
                logging.warning("Failed to load episode lengths from metadata for resume: %s", exc)

        if not is_headless():
            try:
                status_window = EpisodeStatusWindow()
                status_window.update_history(episode_lengths)
                if effective_resume and dataset is not None:
                    status_window.update_current(dataset.num_episodes, 0)
            except Exception as exc:
                logging.warning("Failed to create status window: %s", exc)
                status_window = None

        control_hz = float(getattr(cfg.robot, "control_freq", 0.0) or cfg.dataset.fps)
        control_thread = threading.Thread(
            target=_control_loop_aligned,
            name="aligned-gamepad-control",
            daemon=True,
            kwargs={
                "robot": robot,
                "teleop": teleop,
                "action_buffer": action_buffer,
                "observation_buffer": observation_buffer,
                "capture": capture,
                "events": events,
                "event_lock": event_lock,
                "stop_event": control_stop_event,
                "control_hz": control_hz,
                "teleop_action_processor": teleop_action_processor,
                "robot_action_processor": robot_action_processor,
                "episode_gated_teleop": episode_gated_teleop,
                "auto_reset_after_episode_end": auto_reset_after_episode_end,
            },
        )
        control_thread.start()

        initial_episode_count = int(dataset.num_episodes)
        latest_saved_episode_count = initial_episode_count
        saved_episodes_this_run = 0
        submitted_episodes = 0
        deletion_window = False

        def save_aligned_job(job: EpisodeSaveJob) -> EpisodeSaveResult:
            nonlocal dataset
            if int(dataset.num_episodes) != int(job.episode_index):
                raise RuntimeError(
                    "Async saver episode index mismatch: "
                    f"dataset has {dataset.num_episodes}, job has {job.episode_index}."
                )

            report = write_aligned_frames(
                alignment=job.alignment,
                dataset=dataset,
                robot_observation_processor=robot_observation_processor,
                single_task=job.task or cfg.dataset.single_task,
                master_camera=master_camera,
                follower_camera=follower_camera,
            )
            if not report.is_strictly_aligned:
                raise RuntimeError(f"Refusing to save non-strictly aligned episode {job.episode_index}.")

            dataset.save_episode()
            saved_episode_count = int(dataset.num_episodes)
            if cfg.dataset.post_record_integrity_check:
                _checkpoint_dataset_after_episode(
                    dataset,
                    expected_episodes=saved_episode_count,
                    integrity_check_fn=run_dataset_integrity_check,
                )
            else:
                _finalize_dataset_after_episode(dataset)

            dataset = _open_dataset_for_recording(
                cfg=cfg,
                robot=robot,
                dataset_features=dataset_features,
                resume=True,
            )
            return EpisodeSaveResult(
                episode_index=job.episode_index,
                saved_episode_count=saved_episode_count,
                accepted_frames=report.accepted,
            )

        saver = AsyncEpisodeSaver(max_queue_size=async_save_queue_size, save_fn=save_aligned_job)
        saver.start()

        def drain_save_results() -> None:
            nonlocal latest_saved_episode_count, save_failure_announced, saved_episodes_this_run
            for result in saver.drain_results():
                latest_saved_episode_count = int(result.saved_episode_count)
                saved_episodes_this_run += 1
                episode_lengths.append(result.accepted_frames)
                if status_window is not None:
                    status_window.update_history(episode_lengths)
                with event_lock:
                    is_recording = bool(events.get("is_recording", False))
                monitor_fields = {
                    "saved_episodes_total": latest_saved_episode_count,
                    "saved_episodes_this_run": saved_episodes_this_run,
                    "last_message": (
                        f"recording; saved episode {result.episode_index}"
                        if is_recording
                        else f"saved episode {result.episode_index}"
                    ),
                }
                if not is_recording:
                    monitor_fields["phase"] = "saved"
                monitor.update(**monitor_fields)
                saved_english, saved_chinese = _saved_episode_speech(
                    latest_saved_episode_count,
                    target_total_episodes,
                )
                speak_status("saved", saved_english, chinese=saved_chinese)
            try:
                saver.raise_if_failed()
            except Exception:
                if not save_failure_announced:
                    save_failure_announced = True
                    monitor.update(phase="save_failed", last_message="background episode save failed")
                    failed_english, failed_chinese = _failed_save_speech(
                        latest_saved_episode_count,
                        target_total_episodes,
                    )
                    speak_status(
                        "save_failed",
                        failed_english,
                        chinese=failed_chinese,
                        priority=SPEECH_PRIORITY_CRITICAL,
                    )
                raise

        def drain_control_notifications() -> None:
            with event_lock:
                reset_started = bool(events.pop("reset_started_voice_pending", False))
                reset_completed = bool(events.pop("reset_completed_voice_pending", False))
                reset_cancelled = bool(events.pop("reset_cancelled_voice_pending", False))
            if reset_started:
                speak_status("reset_started", "Returning to initial pose")
            if reset_cancelled:
                speak_status("reset_cancelled", "Return to initial pose cancelled")
            elif reset_completed:
                speak_status("reset_completed", "Initial pose reached")

        def drain_background_events() -> None:
            nonlocal dataset, latest_saved_episode_count, initial_episode_count
            nonlocal submitted_episodes, saved_episodes_this_run
            drain_save_results()
            drain_control_notifications()
            with event_lock:
                rejected = events.pop("delete_latest_rejected", False)
                requested = events.pop("delete_latest_requested", False) if deletion_window else False
            if rejected:
                speak_status(
                    "delete_rejected",
                    "End or discard the current recording before deleting",
                    chinese="请先结束或丢弃当前录制，再删除最近一条",  # noqa: RUF001
                )
            if not requested:
                return
            try:
                monitor.update(phase="deleting", last_message="waiting for saves before deleting latest episode")
                saver.join_pending()
                drain_save_results()
                if int(dataset.num_episodes) == 0:
                    speak_status("delete_empty", "No saved episodes to delete", chinese="没有已保存的数据可以删除")
                    speech.wait_pending()
                    return
                try:
                    from scripts.ur10_delete_latest_episode import delete_latest_episode
                except ModuleNotFoundError:
                    from ur10_delete_latest_episode import delete_latest_episode
                _finalize_dataset_after_episode(dataset)
                deleted_number, backup = delete_latest_episode(dataset)
                # A fresh HF cache prevents a previous parquet fingerprint from
                # restoring stale episode counts after the replacement.
                import os
                import tempfile

                import datasets.config

                fresh_cache = tempfile.mkdtemp(prefix="ur10-after-delete-")
                os.environ["HF_DATASETS_CACHE"] = fresh_cache
                datasets.config.HF_DATASETS_CACHE = type(datasets.config.HF_DATASETS_CACHE)(fresh_cache)
                dataset = _open_dataset_for_recording(
                    cfg=cfg,
                    robot=robot,
                    dataset_features=dataset_features,
                    resume=deleted_number > 1,
                )
                latest_saved_episode_count = int(dataset.num_episodes)
                if latest_saved_episode_count != deleted_number - 1:
                    raise RuntimeError("episode count mismatch after deleting latest episode")
                if submitted_episodes:
                    submitted_episodes -= 1
                    saved_episodes_this_run -= 1
                else:
                    initial_episode_count -= 1
                    cfg.dataset.num_episodes += 1
                if episode_lengths:
                    episode_lengths.pop()
                if status_window is not None:
                    status_window.update_history(episode_lengths)
                    status_window.update_current(latest_saved_episode_count, 0)
                monitor.update(
                    phase="deleting",
                    current_episode=latest_saved_episode_count,
                    saved_episodes_total=latest_saved_episode_count,
                    saved_episodes_this_run=saved_episodes_this_run,
                    last_message=f"deleted episode {deleted_number}; backup={backup}",
                )
                logging.info("Deleted human episode %s; backup=%s", deleted_number, backup)
                speech.speak(
                    f"已删除第{deleted_number}条，可以继续采集",  # noqa: RUF001
                    language="cmn",
                    priority=SPEECH_PRIORITY_CRITICAL,
                    replace_pending=True,
                )
                speech.wait_pending()
            except BaseException:
                with event_lock:
                    events["stop_recording"] = True
                monitor.update(phase="delete_failed", last_message="deletion failed; collection stopped")
                speak_status(
                    "delete_failed", "Delete failed; collection stopped", chinese="删除失败，已停止采集，请检查数据"  # noqa: RUF001
                )
                raise
            finally:
                with event_lock:
                    events["delete_latest_busy"] = False
                    events["start_episode"] = False
                    events["start_after_reset"] = False
                if not events.get("stop_recording", False):
                    monitor.update(phase="waiting", last_message=start_prompt)

        drain_save_results_fn = drain_save_results

        # Wait for the control thread's ramp before announcing actual readiness.
        failed = False
        while not control_stop_event.is_set():
            with event_lock:
                ready = bool(events.get("teleop_ready", False))
                failed = bool(events.get("stop_recording", False))
            if ready or failed:
                break
            time.sleep(0.05)
        if not control_stop_event.is_set() and not failed:
            speech.speak("初始化完成，可以按开始键开始采集", language="cmn")  # noqa: RUF001

        while submitted_episodes < cfg.dataset.num_episodes:
            drain_background_events()
            current_episode_index = initial_episode_count + submitted_episodes
            current_episode_task = _resolve_episode_task(
                current_episode_index,
                single_task=cfg.dataset.single_task,
                episode_task_provider=episode_task_provider,
            )
            with event_lock:
                if events.get("stop_recording", False):
                    break
                events.update(
                    {
                        "episode_end_reason": None,
                        "end_current_episode": False,
                        "discard_current_episode": False,
                        "rerecord_episode": False,
                        "exit_early": False,
                    }
                )

            if reset_before_episode:
                monitor.update(
                    phase="resetting",
                    current_episode=current_episode_index,
                    saved_episodes_total=latest_saved_episode_count,
                    saved_episodes_this_run=saved_episodes_this_run,
                    episode_elapsed_s=0.0,
                    camera_counts={},
                    action_count=0,
                    last_message="resetting robot to initial TCP pose",
                )
                _force_reset_to_initial_tcp_pose(robot)

            monitor.update(
                phase="waiting",
                current_episode=current_episode_index,
                current_task=current_episode_task,
                saved_episodes_total=latest_saved_episode_count,
                saved_episodes_this_run=saved_episodes_this_run,
                episode_elapsed_s=0.0,
                camera_counts={},
                action_count=0,
                last_message=start_prompt,
            )
            deletion_window = True
            try:
                started = _wait_for_episode_start(
                    events,
                    event_lock,
                    control_stop_event,
                    idle_callback=drain_background_events,
                )
            finally:
                deletion_window = False
            if not started:
                break

            # Deletion can occur in the waiting callback. Resolve the reused
            # index and its task again after waiting, never from stale counters.
            current_episode_index = initial_episode_count + submitted_episodes
            current_episode_task = _resolve_episode_task(
                current_episode_index,
                single_task=cfg.dataset.single_task,
                episode_task_provider=episode_task_provider,
            )

            episode_input_ready, episode_input_generation = _teleop_input_state(teleop)
            if not episode_input_ready:
                logging.warning("Ignoring episode start because function controls are not armed.")
                monitor.update(
                    phase="waiting",
                    last_message=unavailable_prompt,
                )
                continue

            if current_episode_index == 0 and getattr(cfg.robot, "initial_pose", None) is None:
                capture_initial_pose = getattr(robot, "capture_initial_pose_from_current", None)
                if callable(capture_initial_pose):
                    try:
                        capture_initial_pose()
                    except Exception as exc:
                        logging.warning("Failed to capture current TCP pose as initial pose: %s", exc)

            speak_status(
                "start",
                f"Recording episode {current_episode_index}",
                chinese=_resolve_episode_start_speech(
                    current_episode_index,
                    episode_start_speech_provider,
                ),
            )
            logging.info("Episode %s started.", current_episode_index)
            logging.info("Episode %s task: %s", current_episode_index, current_episode_task)
            _rumble_teleop(teleop)
            monitor.update(
                phase="recording",
                current_episode=current_episode_index,
                current_task=current_episode_task,
                saved_episodes_total=latest_saved_episode_count,
                saved_episodes_this_run=saved_episodes_this_run,
                episode_elapsed_s=0.0,
                episode_limit_s=_episode_limit_or_none(cfg.dataset.episode_time_s),
                camera_counts={},
                action_count=0,
                last_message="recording",
            )

            episode_end_reason = _capture_episode(
                capture=capture,
                camera_names=list(robot.cameras.keys()),
                events=events,
                event_lock=event_lock,
                stop_event=control_stop_event,
                control_time_s=cfg.dataset.episode_time_s,
                monitor=monitor,
                current_episode=current_episode_index,
                idle_callback=drain_background_events,
            )
            episode_end_input_ready, episode_end_input_generation = _teleop_input_state(teleop)
            input_changed_during_episode = (
                not episode_end_input_ready or episode_end_input_generation != episode_input_generation
            )
            if input_changed_during_episode:
                with event_lock:
                    events.update(
                        {
                            "discard_current_episode": True,
                            "episode_end_reason": "gamepad_disconnected",
                        }
                    )
                episode_end_reason = "gamepad_disconnected"
            with event_lock:
                auto_reset_requested = bool(events.pop("auto_reset_after_episode_end", False))
                if events.pop("deferred_reset_to_initial", False):
                    events["reset_to_initial"] = True
            if episode_end_reason and episode_end_reason != "rerecord":
                logging.info("Episode %s ended (%s).", current_episode_index, episode_end_reason)
                _rumble_teleop(teleop)
                end_speech = _episode_end_speech(current_episode_index, episode_end_reason)
                if end_speech is not None:
                    key, english, chinese, priority = end_speech
                    speak_status(key, english, chinese=chinese, priority=priority)
            camera_counts, action_count = capture.counts()
            monitor.update(
                phase="aligning",
                current_episode=current_episode_index,
                camera_counts=camera_counts,
                action_count=action_count,
                last_message=f"episode ended: {episode_end_reason}",
            )

            with event_lock:
                discard_current = bool(events.get("discard_current_episode", False))
                rerecord_current = bool(events.get("rerecord_episode", False))

            if discard_current:
                if _should_auto_reset_after_episode(
                    outcome="discarded",
                    auto_reset_requested=auto_reset_requested,
                    dataset_auto_reset=bool(cfg.dataset.auto_reset_to_initial_pose),
                ):
                    with event_lock:
                        events["reset_to_initial"] = True
                logging.info("Discarded current episode before alignment.")
                monitor.update(phase="discarded", last_message="discarded current episode")
                if episode_end_reason not in {
                    "control_loop_error",
                    "gamepad_disconnected",
                    "operator_quit",
                }:
                    speak_status(
                        "discarded",
                        f"Discarded episode {current_episode_index}",
                        chinese=f"已丢弃第{current_episode_index}条录制",
                    )
                continue
            if rerecord_current:
                logging.info("Episode %s deleted before alignment. Re-recording.", current_episode_index)
                speak_status(
                    "rerecord",
                    f"Re-record episode {current_episode_index}",
                    chinese=f"请重新录制第{current_episode_index}条",
                )
                monitor.update(phase="rerecord", last_message="re-record current episode")
                continue

            camera_samples, action_samples = capture.snapshot()
            alignment = align_episode_samples(
                master_camera_samples=camera_samples.get(master_camera, []),
                follower_camera_samples=camera_samples.get(follower_camera, []),
                additional_camera_samples={
                    name: samples
                    for name, samples in camera_samples.items()
                    if name not in {master_camera, follower_camera}
                },
                action_samples=action_samples,
                target_fps=cfg.dataset.fps,
                max_camera_lag_s=max_camera_lag_s,
                max_action_lag_s=max_action_lag_s,
                max_dropped_camera_lag=max_dropped_camera_lag,
                max_dropped_camera_fraction=max_dropped_camera_fraction,
                max_dropped_action_lag=max_dropped_action_lag,
                max_dropped_action_fraction=max_dropped_action_fraction,
            )
            report = alignment.report
            logging.info(
                "Episode alignment: master_total=%s considered=%s accepted=%s "
                "dropped_camera_lag=%s dropped_action_lag=%s "
                "allowed_camera_drops=%s allowed_camera_drop_fraction=%.4f "
                "allowed_action_drops=%s allowed_action_drop_fraction=%.4f",
                report.master_total,
                report.master_considered,
                report.accepted,
                report.dropped_camera_lag,
                report.dropped_action_lag,
                report.max_dropped_camera_lag,
                report.max_dropped_camera_fraction,
                report.max_dropped_action_lag,
                report.max_dropped_action_fraction,
            )
            monitor.update(
                phase="queueing_save" if report.is_strictly_aligned else "alignment_failed",
                last_alignment={
                    "master_total": report.master_total,
                    "master_considered": report.master_considered,
                    "accepted": report.accepted,
                    "dropped_camera_lag": report.dropped_camera_lag,
                    "dropped_action_lag": report.dropped_action_lag,
                    "max_dropped_camera_lag": report.max_dropped_camera_lag,
                    "max_dropped_camera_fraction": report.max_dropped_camera_fraction,
                    "max_dropped_action_lag": report.max_dropped_action_lag,
                    "max_dropped_action_fraction": report.max_dropped_action_fraction,
                },
                last_message="alignment complete",
            )
            if not report.is_strictly_aligned:
                logging.error(
                    "Episode alignment failed configured thresholds; episode was not saved. "
                    "accepted=%s considered=%s dropped_camera_lag=%s dropped_action_lag=%s "
                    "allowed_camera_drops=%s allowed_camera_drop_fraction=%.4f "
                    "allowed_action_drops=%s allowed_action_drop_fraction=%.4f",
                    report.accepted,
                    report.master_considered,
                    report.dropped_camera_lag,
                    report.dropped_action_lag,
                    report.max_dropped_camera_lag,
                    report.max_dropped_camera_fraction,
                    report.max_dropped_action_lag,
                    report.max_dropped_action_fraction,
                )
                failed_english, failed_chinese = _failed_save_speech(
                    latest_saved_episode_count,
                    target_total_episodes,
                )
                speak_status(
                    "alignment_failed",
                    failed_english,
                    chinese=failed_chinese,
                    priority=SPEECH_PRIORITY_CRITICAL,
                )
                continue

            job = EpisodeSaveJob(
                episode_index=current_episode_index,
                alignment=alignment,
                task=current_episode_task,
            )
            while True:
                try:
                    saver.submit(job, timeout_s=0.25)
                    break
                except queue.Full:
                    drain_background_events()
                    pending = submitted_episodes - saved_episodes_this_run
                    monitor.update(
                        phase="save_queue_full",
                        saved_episodes_total=latest_saved_episode_count,
                        saved_episodes_this_run=saved_episodes_this_run,
                        last_message=f"waiting for async save queue ({pending} pending)",
                    )

            reset_after_validation = _should_auto_reset_after_episode(
                outcome="validation_passed",
                auto_reset_requested=auto_reset_requested,
                dataset_auto_reset=bool(cfg.dataset.auto_reset_to_initial_pose),
            )
            if reset_after_validation:
                with event_lock:
                    events["reset_to_initial"] = True

            submitted_episodes += 1
            monitor.update(
                phase="returning_home" if reset_after_validation else "queued_save",
                current_episode=current_episode_index,
                saved_episodes_total=latest_saved_episode_count,
                saved_episodes_this_run=saved_episodes_this_run,
                last_message=(
                    f"episode {current_episode_index} passed validation; returning home while saving"
                    if reset_after_validation
                    else f"queued episode {current_episode_index} for background save"
                ),
            )
            if reset_after_validation and not _wait_for_control_loop_reset(
                robot,
                events,
                event_lock,
                control_stop_event,
                idle_callback=drain_background_events,
            ):
                break

            with event_lock:
                if events.get("end_current_episode", False):
                    events["end_current_episode"] = False
                should_continue = (
                    not events.get("stop_recording", False) and submitted_episodes < cfg.dataset.num_episodes
                )

            if should_continue:
                if status_window is not None:
                    status_window.update_current(initial_episode_count + submitted_episodes, 0)
    finally:
        save_error: Exception | None = None
        cleanup_error: Exception | None = None

        control_stop_event.set()
        monitor.update(phase="stopping", last_message="stopping recorder and waiting for saves")
        speak_status("stopping", "Safely stopping recorder and waiting for saves")
        if control_thread is not None:
            control_thread.join(timeout=3.0)
            if control_thread.is_alive():
                logging.warning("Aligned control thread did not stop within timeout.")

        camera_stop_event.set()
        for thread in camera_threads:
            thread.join(timeout=3.0)
            if thread.is_alive():
                logging.warning("Camera capture thread %s did not stop within timeout.", thread.name)

        if saver is not None:
            monitor.update(phase="saving", last_message="waiting for background episode saves")
            try:
                saver.join_pending()
                if drain_save_results_fn is not None:
                    drain_save_results_fn()
            except Exception as exc:
                save_error = exc
                logging.exception("Background episode saver failed.")
                if not save_failure_announced:
                    save_failure_announced = True
                    speak_status(
                        "save_failed",
                        "Background episode save failed during shutdown",
                        priority=SPEECH_PRIORITY_CRITICAL,
                    )
            finally:
                saver.close()

        if dataset:
            try:
                if dataset.episode_buffer is not None and dataset.episode_buffer.get("size", 0) > 0:
                    logging.info("Clearing unsaved current episode buffer before exit.")
                    dataset.clear_episode_buffer()
            except Exception as exc:
                logging.warning("Failed to clear unsaved episode buffer before exit: %s", exc)
            if save_error is None:
                try:
                    dataset.finalize()
                    _run_post_record_integrity_check(dataset, cfg.dataset.post_record_integrity_check)
                except Exception as exc:
                    save_error = exc
                    logging.exception("Dataset finalization or integrity check failed.")
                    if not save_failure_announced:
                        save_failure_announced = True
                        speak_status(
                            "save_failed",
                            "Dataset finalization or integrity check failed",
                            priority=SPEECH_PRIORITY_CRITICAL,
                        )

        if getattr(robot, "is_connected", False):
            try:
                robot.disconnect()
            except Exception as exc:
                cleanup_error = exc
                logging.exception("Robot disconnect failed during recorder cleanup.")
        if teleop and getattr(teleop, "is_connected", False):
            try:
                teleop.disconnect()
            except Exception as exc:
                cleanup_error = cleanup_error or exc
                logging.exception("Teleoperator disconnect failed during recorder cleanup.")
        final_message = (
            "recorder stopped with save failure"
            if save_error is not None
            else "recorder stopped with cleanup failure"
            if cleanup_error is not None
            else "recorder safely stopped; all data saved"
        )
        monitor.update(
            phase="failed" if save_error is not None or cleanup_error is not None else "stopped",
            last_message=final_message,
        )
        monitor.stop()
        if not is_headless() and listener:
            listener.stop()
        if status_window is not None:
            status_window.close()
        if save_error is None and cfg.dataset.push_to_hub and dataset is not None:
            dataset.push_to_hub(tags=cfg.dataset.tags, private=cfg.dataset.private)

        if save_error is not None:
            if not save_failure_announced:
                speak_status(
                    "save_failed",
                    "Recorder stopped but data saving failed",
                    priority=SPEECH_PRIORITY_CRITICAL,
                )
        elif cleanup_error is not None:
            speak_status(
                "cleanup_failed",
                "Recorder stopped with a cleanup failure",
                priority=SPEECH_PRIORITY_CRITICAL,
            )
        else:
            speak_status("stopped", "Recorder safely stopped; all data saved")
        speech.close()
        if save_error is not None:
            raise save_error
        if cleanup_error is not None:
            raise cleanup_error

    return dataset
