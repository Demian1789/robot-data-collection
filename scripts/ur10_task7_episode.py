"""Task-seven marker-pose instructions with four-camera atomic commits."""
# ruff: noqa: RUF001

from scripts.ur10_task3_episode import DEFAULT_CAMERAS
from scripts.ur10_task3_episode import Task3Store

QUOTA = 100
INSTRUCTIONS = {
    "I01": {
        "name": "upright-marker-to-toolbox",
        "title": "立着的马克笔放入工具箱",
        "task": "Place the upright marker in the toolbox.",
        "marker_pose": "upright",
    },
    "I02": {
        "name": "lying-marker-to-toolbox",
        "title": "躺着的马克笔放入工具箱",
        "task": "Place the marker that is lying down in the toolbox.",
        "marker_pose": "lying",
    },
}


def collection_contract(args):
    instruction = INSTRUCTIONS[args.instruction]
    return {
        "schema_version": 1,
        "format": "ur10_task7_four_camera_episodes",
        "capacity": QUOTA,
        "task_id": "T07",
        "instruction_id": f"T07-{args.instruction}",
        "task": instruction["task"],
        "marker_pose": instruction["marker_pose"],
        "scene_marker_count": 2,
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


class Task7Store(Task3Store):
    """Reuse four-view validation and commits with a separate 100-episode pose quota."""
