"""Task-four sequential instructions using the existing four-camera atomic store."""
# ruff: noqa: RUF001

from scripts.ur10_task3_episode import DEFAULT_CAMERAS
from scripts.ur10_task3_episode import Task3Store

QUOTA = 100
INSTRUCTIONS = {
    "I01": {
        "name": "apple-basket-then-banana-plate",
        "title": "先苹果入篮，再香蕉放盘",
        "task": "First place the apple in the basket, then place the banana on the plate.",
        "steps": [{"object": "apple", "target": "basket"}, {"object": "banana", "target": "plate"}],
    },
    "I02": {
        "name": "banana-plate-then-apple-basket",
        "title": "先香蕉放盘，再苹果入篮",
        "task": "First place the banana on the plate, then place the apple in the basket.",
        "steps": [{"object": "banana", "target": "plate"}, {"object": "apple", "target": "basket"}],
    },
}


def collection_contract(args):
    instruction = INSTRUCTIONS[args.instruction]
    return {
        "schema_version": 1,
        "format": "ur10_task4_four_camera_episodes",
        "capacity": QUOTA,
        "task_id": "T04",
        "instruction_id": f"T04-{args.instruction}",
        "task": instruction["task"],
        "sequence_steps": [dict(step) for step in instruction["steps"]],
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


class Task4Store(Task3Store):
    """Reuse four-view validation and commits; identity/quota come from the T04 contract."""
