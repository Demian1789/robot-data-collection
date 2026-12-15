"""Transactional ego-video/dual-feedback episodes, with twenty persistent slots."""

from datetime import datetime

from scripts.collection_episode_store import CAPACITY as CAPACITY
from scripts.collection_episode_store import EpisodeStore as CollectionEpisodeStore
from scripts.collection_episode_store import atomic_save
from scripts.collection_episode_store import camera_samples
from scripts.record_replay_rm65_dual import hardware_contract

FILES = ("trajectory.json", "ego.mp4", "ego_timestamps.json", "episode.json")


def collection_contract(raw, press_plan=None):
    return {
        "schema_version": 1,
        "format": "rm65_ego_dual_episodes",
        "capacity": CAPACITY,
        "hardware": hardware_contract(raw),
        "control": raw["control"],
        "cameras": raw["cameras"],
        "camera_fps": raw["recording"].get("camera_fps", 30),
        "mode": "left-press" if press_plan else "dual",
        "left_press": press_plan,
    }


class EpisodeStore(CollectionEpisodeStore):
    files = FILES

    def write_files(self, pending, trajectory, samples, start, index, encoder):
        frames, times = camera_samples(samples, start, trajectory["duration_s"])
        encoder(pending / "ego.mp4", frames, times, self.contract["camera_fps"])
        atomic_save(pending / "trajectory.json", trajectory)
        atomic_save(
            pending / "ego_timestamps.json",
            {
                "timestamp_reference": "seconds from shared recording start; host receipt time, not exposure time",
                "video_pts": "same t seconds as trajectory; variable frame rate, no resampling",
                "frames": [{"frame_index": i, "t": t} for i, t in enumerate(times)],
            },
        )
        atomic_save(
            pending / "episode.json",
            {
                "schema_version": 1,
                "episode_index": index,
                "recording_id": trajectory["recording_id"],
                "created_at": datetime.now().astimezone().isoformat(),
                "duration_s": trajectory["duration_s"],
                "ego_frames": len(frames),
                "ego_serial": self.contract["cameras"]["ego"],
                "joint_unit": "degree",
                "gripper_unit": "0=open,1=closed",
                "joint_samples": {s: len(arm["samples"]) for s, arm in trajectory["arms"].items()},
                "clock": "shared host perf_counter; independent camera/arm feedback timestamps",
                "files": list(self.files),
            },
        )
