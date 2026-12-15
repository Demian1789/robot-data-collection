"""Atomic four-camera, instruction-labelled episodes for UR10 task three."""
# ruff: noqa: RUF001

from datetime import datetime

import numpy as np

from scripts.collection_episode_store import EpisodeStore
from scripts.collection_episode_store import atomic_save
from scripts.collection_episode_store import camera_samples
from scripts.ur10_three_camera_episode import DEFAULT_CAMERAS as EXTERNAL_CAMERAS

DEFAULT_CAMERAS = {**EXTERNAL_CAMERAS, "wrist": "013222073886"}
QUOTA = 50
INSTRUCTIONS = {
    "I01": {"name": "sponge-to-bowl", "title": "海绵放入碗中", "task": "Place the sponge in the bowl."},
    "I02": {"name": "block-to-bowl", "title": "方块放入碗中", "task": "Place the block in the bowl."},
    "I03": {
        "name": "shopping-cart-to-bowl",
        "title": "玩具购物车放入碗中",
        "task": "Place the toy shopping cart in the bowl.",
    },
}


def collection_contract(args):
    instruction = INSTRUCTIONS[args.instruction]
    return {
        "schema_version": 1,
        "format": "ur10_task3_four_camera_episodes",
        "capacity": QUOTA,
        "task_id": "T03",
        "instruction_id": f"T03-{args.instruction}",
        "task": instruction["task"],
        "robot_host": args.robot_host,
        "gripper_ip": args.gripper_ip,
        "home_tcp_pose": list(args.home_tcp_pose),
        "home_max_dip_m": args.home_max_dip_m,
        "control_hz": args.control_hz,
        "joint_mapping_mode": "relative_startup_offset",
        "gripper_convention": "0=closed,1=open",
        "cameras": {name: getattr(args, name + "_camera_serial") for name in DEFAULT_CAMERAS},
        "camera_fps": args.camera_fps,
        "camera_shape": [480, 640, 3],
    }


class Task3Store(EpisodeStore):
    files = (
        "trajectory.json",
        "episode.json",
        "instruction.txt",
        *(name for camera in DEFAULT_CAMERAS for name in (f"{camera}.mp4", f"{camera}_timestamps.json")),
    )

    @property
    def display_name(self):
        return f"{self.contract['instruction_id']} {self.contract['task']}（四路相机）"

    def write_files(self, pending, trajectory, samples, start, index, encoder):
        views = {}
        if set(samples) != set(self.contract["cameras"]):
            missing = sorted(set(self.contract["cameras"]) - set(samples))
            extra = sorted(set(samples) - set(self.contract["cameras"]))
            raise ValueError(f"exactly four configured camera views are required; missing={missing}, extra={extra}")
        for name in self.contract["cameras"]:
            frames, times = camera_samples(samples[name], start, trajectory["duration_s"], camera_name=name)
            for frame in frames:
                if list(frame.value.shape) != self.contract["camera_shape"] or frame.value.dtype != np.uint8:
                    raise ValueError(f"{name}: camera frame shape/dtype differs from collection contract")
            views[name] = (frames, times)
        label = {key: self.contract[key] for key in ("task_id", "instruction_id", "task")}
        for key, value in label.items():
            if key in trajectory and trajectory[key] != value:
                raise ValueError(f"trajectory {key} differs from the selected instruction")
        trajectory = {**trajectory, **label}
        for name, (frames, times) in views.items():
            encoder(pending / f"{name}.mp4", frames, times, self.contract["camera_fps"])
            atomic_save(
                pending / f"{name}_timestamps.json",
                {
                    "timestamp_reference": "seconds from shared recording start; host receipt time, not exposure time",
                    "video_pts": "same t seconds as trajectory; variable frame rate, no resampling",
                    "frames": [{"frame_index": i, "t": t} for i, t in enumerate(times)],
                },
            )
        atomic_save(pending / "trajectory.json", trajectory)
        (pending / "instruction.txt").write_text(self.contract["task"] + "\n", encoding="utf-8")
        atomic_save(
            pending / "episode.json",
            {
                "schema_version": 1,
                "episode_index": index,
                "recording_id": trajectory["recording_id"],
                "created_at": datetime.now().astimezone().isoformat(),
                **label,
                "duration_s": trajectory["duration_s"],
                "camera_serials": self.contract["cameras"],
                "camera_frames": {name: len(frames) for name, (frames, _) in views.items()},
                "joint_samples": len(trajectory["frames"]),
                "joint_unit": "radian",
                "tcp_unit": "metres, rotation vector radians",
                "gripper_unit": "0=closed,1=open; last commanded binary state",
                "clock": "shared host perf_counter; independent camera receipt and robot feedback timestamps",
                "review_status": "operator_saved_pending_quality_review",
                "files": list(self.files),
            },
        )
