#!/usr/bin/env python3
"""Operate the 100-episode wet-then-dry two-plate wiping collection."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANAGER = PROJECT_ROOT / "scripts" / "manage_ur10_gello_collection.py"
CONFIG = PROJECT_ROOT / "config/data_collection/ur10-gello-wet-dry-sponge-two-plates-keypad.toml"
COMMANDS = ("preflight", "start", "status", "dataset", "integrity", "stop")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument(
        "--background",
        action="store_true",
        help="For start only: launch under the manager instead of keeping logs in this terminal.",
    )
    args = parser.parse_args(argv)
    if args.background and args.command != "start":
        parser.error("--background is valid only with start")
    return args


def manager_command(command: str, *, background: bool = False) -> list[str]:
    managed_command = "restart" if command == "start" else command
    result = [sys.executable, str(MANAGER), "--config", str(CONFIG), managed_command]
    if command in {"start", "stop"}:
        result.append("--execute")
    if command == "start" and not background:
        result.append("--foreground")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    completed = subprocess.run(
        manager_command(args.command, background=args.background),
        cwd=PROJECT_ROOT,
        check=False,
    )
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
