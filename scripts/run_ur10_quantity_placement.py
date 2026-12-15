#!/usr/bin/env python3
"""Operate the five T08 quantity-placement collection batches."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANAGER = PROJECT_ROOT / "scripts" / "manage_ur10_gello_collection.py"
BATCH_CONFIGS = {
    "T08-I01": PROJECT_ROOT / "config/data_collection/ur10-gello-quantity-placement-one-ball-keypad.toml",
    "T08-I02": PROJECT_ROOT / "config/data_collection/ur10-gello-quantity-placement-two-balls-keypad.toml",
    "T08-I03": PROJECT_ROOT / "config/data_collection/ur10-gello-quantity-placement-three-balls-keypad.toml",
    "T08-I04": PROJECT_ROOT / "config/data_collection/ur10-gello-quantity-placement-four-balls-keypad.toml",
    "T08-I05": PROJECT_ROOT / "config/data_collection/ur10-gello-quantity-placement-five-balls-keypad.toml",
}
COMMANDS = ("preflight", "start", "status", "dataset", "integrity", "stop")


def _normalize_task(value: str) -> str:
    value = value.upper()
    if value == "ALL":
        return value
    if value.startswith("I"):
        value = f"T08-{value}"
    if value not in BATCH_CONFIGS:
        raise argparse.ArgumentTypeError("task must be I01, I02, I03, I04, I05, or all")
    return value


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--task", type=_normalize_task, default="ALL")
    parser.add_argument(
        "--background",
        action="store_true",
        help="For start only: launch under the manager instead of keeping logs in this terminal.",
    )
    args = parser.parse_args(argv)
    if args.command == "start" and args.task == "ALL":
        parser.error("start requires one explicit batch: --task I01 through --task I05")
    if args.background and args.command != "start":
        parser.error("--background is valid only with start")
    return args


def manager_command(command: str, task_id: str, *, background: bool = False) -> list[str]:
    managed_command = "restart" if command == "start" else command
    result = [
        sys.executable,
        str(MANAGER),
        "--config",
        str(BATCH_CONFIGS[task_id]),
        managed_command,
    ]
    if command in {"start", "stop"}:
        result.append("--execute")
    if command == "start" and not background:
        result.append("--foreground")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    task_ids = tuple(BATCH_CONFIGS) if args.task == "ALL" else (args.task,)
    for task_id in task_ids:
        print(f"\n===== {task_id} =====", flush=True)
        completed = subprocess.run(
            manager_command(args.command, task_id, background=args.background),
            cwd=PROJECT_ROOT,
            check=False,
        )
        if completed.returncode != 0:
            return completed.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
