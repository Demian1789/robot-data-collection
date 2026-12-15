"""Three-camera UR10 episodes using atomic twenty-slot storage."""

from datetime import datetime

from scripts.collection_episode_store import CAPACITY
from scripts.collection_episode_store import EpisodeStore
from scripts.collection_episode_store import atomic_save
from scripts.collection_episode_store import camera_samples

DEFAULT_CAMERAS = {
    "third": "243322071744",
    "side_left": "152122078389",
    "side_right": "261222076549",
}


def collection_contract(args):
    return {
        "schema_version": 1,
        "format": "ur10_three_camera_episodes",
        "capacity": CAPACITY,
        "robot_host": args.robot_host,
        "gripper_ip": args.gripper_ip,
        "home_tcp_pose": list(args.home_tcp_pose),
        "home_max_dip_m": args.home_max_dip_m,
        "control_hz": args.control_hz,
        "joint_mapping_mode": "relative_startup_offset",
        "gripper_convention": "0=closed,1=open",
        "cameras": {
            "third": args.third_camera_serial,
            "side_left": args.side_left_camera_serial,
            "side_right": args.side_right_camera_serial,
        },
        "camera_fps": args.camera_fps,
        "camera_shape": [480, 640, 3],
    }


class ThreeCameraStore(EpisodeStore):
    files = (
        "trajectory.json",
        "episode.json",
        *(name for camera in DEFAULT_CAMERAS for name in (f"{camera}.mp4", f"{camera}_timestamps.json")),
    )

    def write_files(self, pending, trajectory, samples, start, index, encoder):
        # Validate all views before spending time encoding any of them.
        views = {}
        for name in self.contract["cameras"]:
            views[name] = camera_samples(samples.get(name, []), start, trajectory["duration_s"], camera_name=name)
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
        atomic_save(
            pending / "episode.json",
            {
                "schema_version": 1,
                "episode_index": index,
                "recording_id": trajectory["recording_id"],
                "created_at": datetime.now().astimezone().isoformat(),
                "duration_s": trajectory["duration_s"],
                "camera_serials": self.contract["cameras"],
                "camera_frames": {name: len(frames) for name, (frames, _) in views.items()},
                "joint_samples": len(trajectory["frames"]),
                "joint_unit": "radian",
                "tcp_unit": "metres, rotation vector radians",
                "gripper_unit": "0=closed,1=open; last commanded binary state",
                "clock": "shared host perf_counter; camera receipt and robot feedback read times",
                "files": list(self.files),
            },
        )
