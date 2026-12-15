"""Offline safety tests for GELLO-to-UR10 startup alignment."""

# ruff: noqa: SLF001

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import align_ur10_to_gello as align


def test_parser_accepts_yellow_cylinder_one_round_profile(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "align_ur10_to_gello.py",
            "--safety-stats-path",
            "/tmp/stats.json",
            "--collection-profile",
            "yellow-cylinder-one-round-keypad",
        ],
    )

    args = align.parse_args()

    assert args.collection_profile == "yellow-cylinder-one-round-keypad"


def test_parser_accepts_sequential_placement_profile(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "align_ur10_to_gello.py",
            "--safety-stats-path",
            "/tmp/stats.json",
            "--collection-profile",
            "sequential-placement-keypad",
        ],
    )

    args = align.parse_args()

    assert args.collection_profile == "sequential-placement-keypad"


@pytest.mark.parametrize(
    "profile",
    [
        "quantity-placement-one-ball-keypad",
        "quantity-placement-two-balls-keypad",
        "quantity-placement-three-balls-keypad",
        "quantity-placement-four-balls-keypad",
        "quantity-placement-five-balls-keypad",
    ],
)
def test_parser_accepts_quantity_placement_profiles(profile):
    args = align.parse_args(
        [
            "--safety-stats-path",
            "/tmp/stats.json",
            "--collection-profile",
            profile,
        ]
    )

    assert args.collection_profile == profile
    assert align._startup_centered_workspace_half_extent_xyz_m(profile) == (0.60, 0.60, 0.30)


@pytest.mark.parametrize("profile", align.COLOR_GRASP_PROFILES)
def test_parser_accepts_color_grasp_profiles(profile):
    args = align.parse_args(
        [
            "--safety-stats-path",
            "/tmp/stats.json",
            "--collection-profile",
            profile,
        ]
    )

    assert args.collection_profile == profile
    assert align._startup_centered_workspace_half_extent_xyz_m(profile) == (0.60, 0.60, 0.30)


def test_relative_startup_offset_validates_current_pose_without_movej(monkeypatch, capsys):
    current = np.array([-1.62, -1.63, -1.57, -1.62, 1.71, 0.0])
    leader = np.array([0.14, -1.65, -1.42, -2.36, 1.05, 2.74])

    class FakeReceive:
        def getActualTCPPose(self):  # noqa: N802
            return [0.0, -0.3, 0.4, 0.0, 0.0, 0.0]

        def disconnect(self):
            return None

    monkeypatch.setattr(
        align,
        "parse_args",
        lambda: SimpleNamespace(
            robot_host="192.168.1.50",
            speed=0.08,
            acceleration=0.08,
            max_delta=0.5,
            safety_stats_path=Path("/tmp/stats.json"),
            safety_stat="minmax",
            joint_mapping_mode="relative_startup_offset",
            collection_profile="all-objects-to-basket-keypad",
            execute=True,
        ),
    )
    monkeypatch.setattr(align.rtde_receive, "RTDEReceiveInterface", lambda host: FakeReceive())
    monkeypatch.setattr(
        align.rtde_control,
        "RTDEControlInterface",
        lambda host: (_ for _ in ()).throw(AssertionError("relative mode must not create an RTDE control connection")),
    )
    monkeypatch.setattr(align, "check_robot", lambda receive: current.copy())
    monkeypatch.setattr(align, "read_gello", lambda reference: (leader.copy(), 1.0))
    monkeypatch.setattr(
        align,
        "load_dataset_tcp_safety_bounds",
        lambda path, *, stat: SimpleNamespace(
            action_lower_xyz=(0.4, -0.7, 0.2),
            action_upper_xyz=(1.1, 0.3, 0.8),
        ),
    )
    align.main()

    output = capsys.readouterr().out
    assert "workspace_lower=[-0.6, -0.8999999999999999, 0.10000000000000003]" in output
    assert "workspace_upper=[0.6, 0.3, 0.7999999999999999]" in output
    assert "RELATIVE_CALIBRATION_PRECHECK_OK; UR10 remains at its current pose" in output


def test_all_objects_precheck_uses_startup_centered_workspace_half_extents():
    assert align._startup_centered_workspace_half_extent_xyz_m("all-objects-to-basket-keypad") == (
        0.60,
        0.60,
        0.30,
    )
    assert align._startup_centered_workspace_upper_extension_xyz_m("all-objects-to-basket-keypad") == (
        0.0,
        0.0,
        0.10,
    )
    assert align._startup_centered_workspace_absolute_lower_z_m("all-objects-to-basket-keypad") is None


def test_sequential_placement_precheck_uses_startup_centered_workspace_half_extents():
    assert align._startup_centered_workspace_half_extent_xyz_m("sequential-placement-keypad") == (
        0.60,
        0.60,
        0.30,
    )
    assert align._startup_centered_workspace_upper_extension_xyz_m("sequential-placement-keypad") == (
        0.0,
        0.0,
        0.10,
    )
