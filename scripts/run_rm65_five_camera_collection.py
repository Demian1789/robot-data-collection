"""Run one formal five-camera RM65 instruction with a cumulative quota of 50."""

import argparse
import json
from pathlib import Path
import tempfile

from scripts import collect_rm65_dual_uarm as collector

ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / "config/data_collection/rm65-dual-five-camera-test.toml"
QUOTA = 50
INSTRUCTIONS = {
    "T05-I01": "First use the left arm to place the plate in the basket, then use the right arm to place the cup in the basket.",
    "T05-I02": "First use the right arm to place the cup in the basket, then use the left arm to place the plate in the basket.",
    "T05-I03": "First use the left arm to place the cup in the basket, then use the right arm to place the plate in the basket.",
    "T05-I04": "First use the right arm to place the plate in the basket, then use the left arm to place the cup in the basket.",
    "T09-I01": "Use the left arm to hold the basket and the right arm to place the block in the basket.",
    "T09-I02": "Use the left arm to hold the basket and the right arm to place the cylinder in the basket.",
    "T09-I03": "Use the right arm to hold the basket and the left arm to place the cylinder in the basket.",
    "T09-I04": "Use the right arm to hold the basket and the left arm to place the block in the basket.",
    "T10-I01": "Use the left arm to hold the bowl steady and the right arm to squeeze the empty bottle.",
    "T10-I02": "Use the left arm to hold the cup steady and the right arm to squeeze the empty bottle.",
    "T10-I03": "Use the right arm to hold the cup steady and the left arm to squeeze the empty bottle.",
    "T10-I04": "Use the right arm to hold the bowl steady and the left arm to squeeze the empty bottle.",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instruction", choices=tuple(INSTRUCTIONS))
    parser.add_argument("--output-parent", type=Path, default=ROOT / "captures",
                        help="existing directory where the task-specific dataset will be saved")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-config", action="store_true", help="print progress and check configuration offline")
    mode.add_argument("--check-hardware", action="store_true", help="probe hardware without moving the arms")
    mode.add_argument("--execute", action="store_true", help="start collection, including automatic homing")
    args = parser.parse_args(argv)
    instruction = args.instruction
    output_parent = args.output_parent.resolve()
    if not output_parent.is_dir():
        parser.error(f"output parent directory does not exist: {output_parent}")
    root = output_parent / f"rm65-dual-{instruction}-five-cameras"
    info = root / "meta/info.json"
    resume = info.is_file()
    overrides = {
        "root": str(root),
        "repo_id": f"local/rm65-dual-{instruction.lower()}-five-cameras",
        "task": INSTRUCTIONS[instruction],
    }
    # Reuse the tested hardware and recording settings. Only replace dataset identity
    # fields. The temporary file is not part of the save or resume contract.
    lines = BASE_CONFIG.read_text(encoding="utf-8").splitlines()
    section = ""
    replaced = set()
    for i, line in enumerate(lines):
        if line.startswith("["):
            section = line
        if section != "[recording]":
            continue
        key = line.partition("=")[0].strip()
        if key in overrides:
            lines[i] = f"{key} = {json.dumps(overrides[key], ensure_ascii=False)}"
            replaced.add(key)
    if replaced != overrides.keys():
        raise ValueError("missing recording identity fields in five-camera settings")
    with tempfile.TemporaryDirectory(prefix="rm65-five-camera-") as temp:
        config = Path(temp) / "collection.toml"
        config.write_text("\n".join(lines) + "\n", encoding="utf-8")
        settings = collector.load_settings(config)
        if len(settings["cameras"]) != 5 or settings["recording"].get("camera_backend") != "process":
            raise ValueError("formal collection requires five cameras using the process backend")
        collector.validate_output(root, settings, resume)
        saved = json.loads(info.read_text(encoding="utf-8"))["total_episodes"] if resume else 0
        print(f"{instruction} {INSTRUCTIONS[instruction]}", flush=True)
        print(f"已保存 {saved}/{QUOTA}，剩余 {max(0, QUOTA - saved)} 条。目录 {root}", flush=True)  # noqa: RUF001
        if args.execute and saved >= QUOTA:
            return 0
        command = ["--config", str(config), "--controls", "keypad", "--total-episodes", str(QUOTA)]
        if resume:
            command.append("--resume")
        if args.execute:
            command.extend(("--execute", "--background-joint-feedback"))
        elif args.check_hardware:
            command.append("--check-hardware")
        return collector.main(command)


if __name__ == "__main__":
    raise SystemExit(main())
