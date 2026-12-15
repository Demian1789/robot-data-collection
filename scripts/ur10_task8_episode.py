"""Task-eight quantity instructions using the existing four-camera atomic store."""
# ruff: noqa: RUF001

from scripts.ur10_task3_episode import DEFAULT_CAMERAS
from scripts.ur10_task3_episode import Task3Store

QUOTA = 50
SCENE_BALL_COUNT = 6
INSTRUCTIONS = {
    "I01": {"name": "one-ball-to-box", "title": "放1个球到透明盒", "word": "one", "ball_count": 1},
    "I02": {"name": "two-balls-to-box", "title": "放2个球到透明盒", "word": "two", "ball_count": 2},
    "I03": {"name": "three-balls-to-box", "title": "放3个球到透明盒", "word": "three", "ball_count": 3},
    "I04": {"name": "four-balls-to-box", "title": "放4个球到透明盒", "word": "four", "ball_count": 4},
    "I05": {"name": "five-balls-to-box", "title": "放5个球到透明盒", "word": "five", "ball_count": 5},
}
for _instruction in INSTRUCTIONS.values():
    _noun = "ball" if _instruction["ball_count"] == 1 else "balls"
    _instruction["task"] = f"Place {_instruction['word']} {_noun} in the transparent box."


def collection_contract(args):
    instruction = INSTRUCTIONS[args.instruction]
    return {
        "schema_version": 1,
        "format": "ur10_task8_four_camera_episodes",
        "capacity": QUOTA,
        "task_id": "T08",
        "instruction_id": f"T08-{args.instruction}",
        "task": instruction["task"],
        "expected_ball_count": instruction["ball_count"],
        "scene_ball_count": SCENE_BALL_COUNT,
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


class Task8Store(Task3Store):
    """Reuse four-view validation and commits; identity/quota come from the T08 contract."""
