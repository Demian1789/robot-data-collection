#!/usr/bin/env python3
"""Validate GELLO and slowly align UR10 joints to its current pose."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
import time

from dynamixel_sdk import COMM_SUCCESS
from dynamixel_sdk import GroupSyncRead
from dynamixel_sdk import PacketHandler
from dynamixel_sdk import PortHandler
import numpy as np
import rtde_control
import rtde_receive

from scripts.collect_ur10_gello_balanced_keypad import _effective_workspace_bounds as _balanced_workspace_bounds
from scripts.collect_ur10_gello_four_balls import COLOR_GRASP_PROFILES
from scripts.collect_ur10_gello_four_balls import MEMORY_COLOR_BUTTON_PROFILE
from scripts.collect_ur10_gello_four_balls import QUANTITY_PLACEMENT_PROFILES
from scripts.collect_ur10_gello_four_balls import SEQUENTIAL_PLACEMENT_PROFILE
from scripts.collect_ur10_gello_four_balls import WET_DRY_SPONGE_TWO_PLATES_PROFILE
from scripts.collect_ur10_gello_four_balls import YELLOW_CYLINDER_ONE_ROUND_PROFILE
from scripts.collect_ur10_gello_four_balls import _startup_centered_workspace_absolute_lower_z_m
from scripts.collect_ur10_gello_four_balls import _startup_centered_workspace_half_extent_xyz_m
from scripts.collect_ur10_gello_four_balls import _startup_centered_workspace_upper_extension_xyz_m
from scripts.collect_ur10_gello_four_balls import _workspace_bounds_for_profile as _single_task_bounds_for_profile
from scripts.ur10_tcp_safety_bounds import load_dataset_tcp_safety_bounds
from scripts.ur10_gello_input import ADDR_HARDWARE_ERROR
from scripts.ur10_gello_input import ADDR_PRESENT_POSITION
from scripts.ur10_gello_input import ADDR_TORQUE_ENABLE
from scripts.ur10_gello_input import ALL_DYNAMIXEL_IDS
from scripts.ur10_gello_input import BAUDRATE
from scripts.ur10_gello_input import GELLO_PORT
from scripts.ur10_gello_input import LEN_PRESENT_POSITION
from scripts.ur10_gello_input import ROBOT_MODE_RUNNING
from scripts.ur10_gello_input import SAFETY_MODE_NORMAL
from scripts.ur10_gello_input import map_gello_ticks


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-host", default="192.168.1.50")
    parser.add_argument("--speed", type=float, default=0.08)
    parser.add_argument("--acceleration", type=float, default=0.08)
    parser.add_argument("--max-delta", type=float, default=0.50)
    parser.add_argument("--safety-stats-path", type=Path, required=True)
    parser.add_argument("--safety-stat", choices=("minmax", "q01q99"), default="minmax")
    parser.add_argument(
        "--joint-mapping-mode",
        choices=("absolute_calibrated", "relative_startup_offset"),
        default="absolute_calibrated",
    )
    parser.add_argument(
        "--collection-profile",
        choices=(
            "balanced-keypad",
            "four-balls-keypad",
            "four-balls-then-apple-keypad",
            "all-objects-to-basket-keypad",
            YELLOW_CYLINDER_ONE_ROUND_PROFILE,
            SEQUENTIAL_PLACEMENT_PROFILE,
            *QUANTITY_PLACEMENT_PROFILES,
            *COLOR_GRASP_PROFILES,
            MEMORY_COLOR_BUTTON_PROFILE,
            WET_DRY_SPONGE_TWO_PLATES_PROFILE,
        ),
        default="balanced-keypad",
    )
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args(argv)


def check_robot(receive: rtde_receive.RTDEReceiveInterface) -> np.ndarray:
    robot_mode = int(receive.getRobotMode())
    safety_mode = int(receive.getSafetyMode())
    protective = bool(receive.isProtectiveStopped())
    emergency = bool(receive.isEmergencyStopped())
    print(
        f"UR10 robot_mode={robot_mode} safety_mode={safety_mode} "
        f"protective_stopped={protective} emergency_stopped={emergency}",
        flush=True,
    )
    if robot_mode != ROBOT_MODE_RUNNING or safety_mode != SAFETY_MODE_NORMAL:
        raise RuntimeError("UR10 must be RUNNING / NORMAL")
    if protective or emergency:
        raise RuntimeError("UR10 is protectively or emergency stopped")
    joints = np.asarray(receive.getActualQ(), dtype=np.float64)
    if joints.shape != (6,) or not np.all(np.isfinite(joints)):
        raise RuntimeError(f"invalid UR10 joints: {joints!r}")
    return joints


def read_gello(reference: np.ndarray) -> tuple[np.ndarray, float]:
    port = PortHandler(GELLO_PORT)
    packet = PacketHandler(2.0)
    if not port.openPort():
        raise RuntimeError(f"failed to open GELLO port: {GELLO_PORT}")
    try:
        if not port.setBaudRate(BAUDRATE):
            raise RuntimeError(f"failed to set GELLO baudrate: {BAUDRATE}")
        reader = GroupSyncRead(port, packet, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION)
        for motor_id in ALL_DYNAMIXEL_IDS:
            model, comm, error = packet.ping(port, motor_id)
            if comm != COMM_SUCCESS or error != 0:
                raise RuntimeError(f"GELLO ID {motor_id} ping failed: comm={comm} error={error}")
            torque, comm, error = packet.read1ByteTxRx(port, motor_id, ADDR_TORQUE_ENABLE)
            if comm != COMM_SUCCESS or error != 0 or torque != 0:
                raise RuntimeError(
                    f"GELLO ID {motor_id} torque check failed: torque={torque} comm={comm} error={error}"
                )
            hw_error, comm, error = packet.read1ByteTxRx(port, motor_id, ADDR_HARDWARE_ERROR)
            if comm != COMM_SUCCESS or error != 0 or hw_error != 0:
                raise RuntimeError(f"GELLO ID {motor_id} hardware error: value={hw_error} comm={comm} error={error}")
            if not reader.addParam(motor_id):
                raise RuntimeError(f"failed to add GELLO ID {motor_id} to sync read")
            print(f"GELLO ID {motor_id} ready model={model} torque=0", flush=True)

        ticks = None
        for _ in range(10):
            comm = reader.txRxPacket()
            if comm != COMM_SUCCESS:
                raise RuntimeError(f"GELLO sync read failed: {comm}")
            values = []
            for motor_id in ALL_DYNAMIXEL_IDS:
                if not reader.isAvailable(motor_id, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION):
                    raise RuntimeError(f"GELLO ID {motor_id} position unavailable")
                value = reader.getData(motor_id, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION)
                values.append(value - 0x100000000 if value > 0x7FFFFFFF else value)
            ticks = tuple(values)
            time.sleep(0.04)
        assert ticks is not None
        return map_gello_ticks(ticks, reference)
    finally:
        port.closePort()


def workspace_bounds_for_profile(profile: str, bounds: object) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if profile == "balanced-keypad":
        return _balanced_workspace_bounds(bounds)
    lower, upper = _single_task_bounds_for_profile(profile, bounds)
    assert lower is not None
    assert upper is not None
    return lower, upper


def main() -> None:
    args = parse_args()
    if args.speed <= 0 or args.acceleration <= 0 or args.max_delta <= 0:
        raise ValueError("speed, acceleration, and max-delta must be positive")

    receive = rtde_receive.RTDEReceiveInterface(args.robot_host)
    control = None
    try:
        current = check_robot(receive)
        target, gripper_open = read_gello(current)
        startup_offset = current - target
        max_delta = float(np.max(np.abs(startup_offset)))
        print(f"UR10 joints={current.tolist()}", flush=True)
        print(f"GELLO joints={target.tolist()}", flush=True)
        print(f"max_joint_delta_rad={max_delta:.6f}", flush=True)
        print(f"GELLO gripper_open_fraction={gripper_open:.6f}", flush=True)
        if args.joint_mapping_mode == "relative_startup_offset":
            print(f"GELLO startup_offset_rad={startup_offset.tolist()}", flush=True)
            target = current.copy()
            target_tcp = np.asarray(receive.getActualTCPPose(), dtype=np.float64)
            if target_tcp.shape != (6,) or not np.all(np.isfinite(target_tcp)):
                raise RuntimeError(f"invalid UR10 TCP pose: {target_tcp!r}")
        elif max_delta > args.max_delta:
            raise RuntimeError(f"joint delta {max_delta:.6f} exceeds {args.max_delta:.6f} rad")
        else:
            control = rtde_control.RTDEControlInterface(args.robot_host)
            tcp_offset = np.asarray(control.getTCPOffset(), dtype=np.float64)
            target_tcp = np.asarray(control.getForwardKinematics(target.tolist(), tcp_offset.tolist()), dtype=np.float64)
        bounds = load_dataset_tcp_safety_bounds(args.safety_stats_path, stat=args.safety_stat)
        startup_half_extent = _startup_centered_workspace_half_extent_xyz_m(args.collection_profile)
        if startup_half_extent is not None:
            half_extent_xyz = np.asarray(startup_half_extent, dtype=np.float64)
            upper_extension_xyz = np.asarray(
                _startup_centered_workspace_upper_extension_xyz_m(args.collection_profile),
                dtype=np.float64,
            )
            lower_values = target_tcp[:3] - half_extent_xyz
            absolute_lower_z = _startup_centered_workspace_absolute_lower_z_m(args.collection_profile)
            if absolute_lower_z is not None:
                lower_values[2] = absolute_lower_z
            lower = tuple(lower_values)
            upper = tuple(target_tcp[:3] + half_extent_xyz + upper_extension_xyz)
        else:
            lower, upper = workspace_bounds_for_profile(args.collection_profile, bounds)
        lower_xyz = np.asarray(lower, dtype=np.float64)
        upper_xyz = np.asarray(upper, dtype=np.float64)
        print(f"target_tcp={target_tcp.tolist()}", flush=True)
        print(f"workspace_lower={lower_xyz.tolist()} workspace_upper={upper_xyz.tolist()}", flush=True)
        if np.any(target_tcp[:3] < lower_xyz) or np.any(target_tcp[:3] > upper_xyz):
            raise RuntimeError("GELLO target TCP is outside the configured collection workspace")

        if args.joint_mapping_mode == "relative_startup_offset":
            print("RELATIVE_CALIBRATION_PRECHECK_OK; UR10 remains at its current pose", flush=True)
            return

        if not args.execute:
            print("PRECHECK_OK; pass --execute to move UR10", flush=True)
            return
        print(
            f"moving UR10 with speed={args.speed:.3f} rad/s acceleration={args.acceleration:.3f} rad/s^2",
            flush=True,
        )
        if control.moveJ(target.tolist(), args.speed, args.acceleration) is False:
            raise RuntimeError("UR10 moveJ rejected alignment command")
        final_joints = check_robot(receive)
        final_error = float(np.max(np.abs(target - final_joints)))
        print(f"final_max_error_rad={final_error:.6f}", flush=True)
        if final_error > 0.03:
            raise RuntimeError(f"UR10 alignment error remains too large: {final_error:.6f} rad")
        print("ALIGNMENT_COMPLETE", flush=True)
    finally:
        if control is not None:
            with suppress(Exception):
                control.disconnect()
        with suppress(Exception):
            receive.disconnect()


if __name__ == "__main__":
    main()
