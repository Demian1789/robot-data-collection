"""Task-six spatial placement instructions with four-camera atomic commits."""
# ruff: noqa: RUF001

from scripts.ur10_task3_episode import DEFAULT_CAMERAS
from scripts.ur10_task3_episode import Task3Store

QUOTA = 50
INSTRUCTIONS = {
    "I01": {
        "name": "block-left-of-toolbox",
        "title": "方块放到工具箱左侧",
        "task": "Place the block to the left of the toolbox.",
        "placement_side": "left",
    },
    "I02": {
        "name": "block-right-of-toolbox",
        "title": "方块放到工具箱右侧",
        "task": "Place the block to the right of the toolbox.",
        "placement_side": "right",
    },
    "I03": {
        "name": "block-in-front-of-toolbox",
        "title": "方块放到工具箱前方",
        "task": "Place the block in front of the toolbox.",
        "placement_side": "front",
    },
    "I04": {
        "name": "block-behind-toolbox",
        "title": "方块放到工具箱后方",
        "task": "Place the block behind the toolbox.",
        "placement_side": "behind",
    },
}


def collection_contract(args):
    instruction = INSTRUCTIONS[args.instruction]
    return {
        "schema_version": 1,
        "format": "ur10_task6_four_camera_episodes",
        "capacity": QUOTA,
        "task_id": "T06",
        "instruction_id": f"T06-{args.instruction}",
        "task": instruction["task"],
        "placement_side": instruction["placement_side"],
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


class Task6Store(Task3Store):
    """Reuse the same four-view validation and atomic commits as tasks 3, 4 and 8."""
