"""Run with unittest; all motor/SDK writes are replaced by fakes."""

from __future__ import annotations

from collections import deque
from contextlib import ExitStack
import importlib.util
import json
import os
from pathlib import Path
import queue
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "config/data_collection/rm65-dual-uarm.toml").is_file())
sys.path.insert(0, str(ROOT))
# Only the existing backend's pure joint mapping functions are needed locally.
sys.path.insert(0, str(ROOT / "third_party/uarm_rm65/src"))
if importlib.util.find_spec("scservo_sdk") is None:
    sys.modules["scservo_sdk"] = SimpleNamespace()

from scripts import collect_rm65_dual_uarm as collector
from scripts import rm65_dual_backend as backend


def settings():
    raw = collector.load_settings(ROOT / "config/data_collection/rm65-dual-uarm.toml")
    # Generic fake followers start at zero; saved physical home is tested below.
    for side in backend.SIDES:
        raw[side].pop("initial_joints_deg", None)
    return raw


class InitialPoseTests(unittest.TestCase):
    def test_target_clipping_preserves_margin_on_all_six_joints(self):
        from uarm_rm65.teleop import RM65_JOINT_MIN_DEG, RM65_JOINT_MAX_DEG

        lower, upper = RM65_JOINT_MIN_DEG + 3., RM65_JOINT_MAX_DEG - 3.
        np.testing.assert_array_equal(backend.clip_rm65_target(upper + 100., 3.), upper)
        np.testing.assert_array_equal(backend.clip_rm65_target(lower - 100., 3.), lower)
        inside = (lower + upper) / 2
        np.testing.assert_array_equal(backend.clip_rm65_target(inside, 3.), inside)
        for bad in (np.full(6, np.nan), np.zeros(5), np.full(6, np.inf)):
            with self.assertRaisesRegex(ValueError, "invalid"):
                backend.clip_rm65_target(bad, 3.)

    def test_same_physical_initial_pose_saved_for_both_followers(self):
        raw = collector.load_settings(ROOT / "config/data_collection/rm65-dual-uarm.toml")
        self.assertEqual(raw["left"]["initial_joints_deg"], raw["right"]["initial_joints_deg"])
        self.assertEqual(len(raw["left"]["initial_joints_deg"]), 6)

    def test_matching_pose_accepted_without_command(self):
        raw = collector.load_settings(ROOT / "config/data_collection/rm65-dual-uarm.toml")
        actual = np.asarray(raw["left"]["initial_joints_deg"]) + .01
        backend.check_initial_pose(actual, raw["left"], raw["control"])

    def test_wrong_pose_rejected(self):
        raw = collector.load_settings(ROOT / "config/data_collection/rm65-dual-uarm.toml")
        with self.assertRaisesRegex(RuntimeError, "no automatic alignment"):
            backend.check_initial_pose(np.zeros(6), raw["right"], raw["control"])

    def test_invalid_reference_rejected_by_config_validation(self):
        raw = settings()
        raw["left"]["initial_joints_deg"] = [float("nan")] * 6
        with self.assertRaisesRegex(ValueError, "six finite"):
            backend.validate_settings(raw)


class SettingsTests(unittest.TestCase):
    def test_out_of_limit_targets_hold_only_affected_joint_at_previous_legal_command(self):
        margins = np.array([3., 3., 1., 3., 3., 3.])
        previous = np.array([1., 2., 133.9, 4., 5., 6.])
        candidate = np.array([2., 3., 134.000000001, 5., 6., 7.])
        command, held = backend.hold_rm65_target(candidate, previous, margins)
        np.testing.assert_equal(held, [False, False, True, False, False, False])
        self.assertEqual(command[2], previous[2])
        np.testing.assert_equal(command[[0, 1, 3, 4, 5]], candidate[[0, 1, 3, 4, 5]])
        previous[2] = -133.9
        candidate[2] = -134.000000001
        self.assertEqual(backend.hold_rm65_target(candidate, previous, margins)[0][2], -133.9)
        candidate[2] = -133.
        resumed, held = backend.hold_rm65_target(candidate, previous, margins)
        self.assertFalse(held.any())
        self.assertEqual(resumed[2], -133.)

    def test_invalid_numbers_or_invalid_previous_command_still_fail(self):
        with self.assertRaises(ValueError):
            backend.hold_rm65_target(np.full(6, float('nan')), np.zeros(6), 3.)
        with self.assertRaises(RuntimeError):
            backend.hold_rm65_target(np.zeros(6), np.full(6, 1000.), 3.)

    def test_j3_margin_only_changes_third_joint_and_enforces_new_boundary(self):
        from uarm_rm65.teleop import enforce_rm65_limits
        control = dict(limit_margin_deg=3., j3_limit_margin_deg=1.)
        margins = backend.joint_limit_margins(control)
        np.testing.assert_equal(margins, [3., 3., 1., 3., 3., 3.])
        old_upper = backend.clip_rm65_target(np.full(6, 1000.), 3.)
        new_upper = backend.clip_rm65_target(np.full(6, 1000.), margins)
        np.testing.assert_equal(new_upper[[0, 1, 3, 4, 5]], old_upper[[0, 1, 3, 4, 5]])
        self.assertEqual(new_upper[2], 134.)
        for angle in [-134., 134.]:
            enforce_rm65_limits(np.array([0., 0., angle, 0., 0., 0.]), margins)
        for angle in [-134.001, 134.001]:
            with self.assertRaisesRegex(RuntimeError, 'J3='):
                enforce_rm65_limits(np.array([0., 0., angle, 0., 0., 0.]), margins)

    def test_session_uses_unlimited_recording_and_corrected_left_directions(self):
        raw = collector.load_settings(
            ROOT / "config/data_collection/rm65-dual-uarm-session.toml", no_cameras=True)
        self.assertEqual(raw["recording"]["episode_time_s"], 0.)
        self.assertNotIn("max_episode_s", raw["recording"])
        self.assertEqual(raw["left"]["joint_signs"], [-1, -1, -1, -1, 1, -1])
        self.assertEqual(raw["right"]["joint_signs"], [-1, -1, -1, -1, 1, -1])

    def test_auto_home_requires_saved_pose_and_low_speed(self):
        raw = settings()
        raw["control"]["auto_home"] = True
        with self.assertRaisesRegex(ValueError, "requires initial"):
            backend.validate_settings(raw)
        for side in backend.SIDES:
            raw[side]["initial_joints_deg"] = [0.] * 6
        raw["control"]["home_speed_percent"] = 50
        with self.assertRaisesRegex(ValueError, "1..20"):
            backend.validate_settings(raw)

    def test_default_configuration_loads_for_readonly(self):
        backend.validate_settings(settings())

    def test_joint_command_mode_validation(self):
        raw = settings()
        for mode in ("follow", "canfd_low"):
            raw["control"]["joint_command_mode"] = mode
            backend.validate_settings(raw)
        raw["control"]["joint_command_mode"] = "unknown"
        with self.assertRaisesRegex(ValueError, "joint_command_mode"):
            backend.validate_settings(raw)

    def test_execute_requires_right_endpoint_and_calibrations(self):
        raw = settings()
        with self.assertRaises(ValueError):
            backend.validate_settings(raw, execute=True)
        for side in backend.SIDES:
            raw[side]["signs_verified"] = raw[side]["gripper_calibrated"] = True
        raw["right"]["robot_ip"] = "192.0.2.2"
        backend.validate_settings(raw, execute=True)

    def test_reject_duplicate_leader(self):
        raw = settings()
        raw["right"]["leader_port"] = raw["left"]["leader_port"]
        with self.assertRaisesRegex(ValueError, "different"):
            backend.validate_settings(raw)

    def test_reject_duplicate_robot(self):
        raw = settings()
        raw["right"]["robot_ip"] = raw["left"]["robot_ip"]
        raw["right"]["robot_port"] = raw["left"]["robot_port"]
        with self.assertRaisesRegex(ValueError, "different"):
            backend.validate_settings(raw)

    def test_reject_nan_control(self):
        raw = settings()
        raw["control"]["max_step_deg"] = float("nan")
        with self.assertRaises(ValueError):
            backend.validate_settings(raw)

    def test_reversed_trigger_calibration(self):
        self.assertAlmostEqual(backend.closed_fraction(1800, 2000, 1600), .5)
        self.assertEqual(backend.closed_fraction(2100, 2000, 1600), 0)
        self.assertEqual(backend.closed_fraction(1000, 2000, 1600), 1)

    def test_binary_gripper_threshold_validation(self):
        raw = settings()
        raw["control"]["gripper_mapping"] = "binary"
        raw["control"]["gripper_open_threshold"] = .3
        backend.validate_settings(raw)
        for threshold in (0, 1, -.1, float("nan"), float("inf")):
            raw["control"]["gripper_open_threshold"] = threshold
            with self.assertRaisesRegex(ValueError, "gripper_open_threshold"):
                backend.validate_settings(raw)

    def test_trigger_calibration_crosses_encoder_turn_boundary(self):
        arm = {"leader_gripper_open": 3561, "leader_gripper_closed": 4231}
        self.assertEqual(backend.trigger_fraction(135, arm), 1.)
        self.assertEqual(backend.trigger_fraction(-535, arm), 0.)
        self.assertAlmostEqual(backend.trigger_fraction(3896, arm), .5)

    def test_fixed_14d_order(self):
        features = collector.dataset_features(settings())
        self.assertEqual(features["action"]["shape"], (14,))
        self.assertEqual(features["action"]["names"][6], "left.gripper")
        self.assertEqual(features["action"]["names"][7], "right.joint_1")
        self.assertEqual(features["action"]["names"][13], "right.gripper")


@unittest.skipUnless(importlib.util.find_spec("ruckig"), "Ruckig is required for optional trajectory smoothing")
class SmoothTrajectoryTests(unittest.TestCase):
    def test_logged_near_stationary_state_no_longer_fails_ruckig_sync(self):
        from scripts.rm65_high_follow import JointTrajectory
        current = [1.192921876907334, -76.85585784912101, 126.2684960335703,
                   12.55295276641846, 77.58261108398439, -113.1260452270508]
        target = [1.192921876907349, -76.85585784912109, 126.2684960335703,
                  12.55295276641846, 77.58261108398438, -113.1260452270508]
        control = self.control()
        control['max_velocity_deg_s'] = [75.]*6
        planner = JointTrajectory(current, control)
        planner.input.current_velocity = [-1.067135489702426e-17, 7.541739405126403e-12,
                                         0., 0., 1.925352662621685e-17, 3.516090593527605e-17]
        planner.input.current_acceleration = [9.436895709313831e-16, -6.606176045922344e-11,
                                             0., 0., 3.608224830031759e-16, 2.692290834716005e-15]
        for _ in range(100):
            np.testing.assert_allclose(planner.step(target), target, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(planner.input.current_velocity, np.zeros(6))
        next_target = np.array(target)+1.
        for _ in range(100):
            result = planner.step(next_target)
        np.testing.assert_allclose(result, next_target, rtol=0, atol=1e-9)

    def test_settling_one_axis_does_not_zero_another_moving_axis(self):
        from scripts.rm65_high_follow import JointTrajectory
        planner = JointTrajectory(np.zeros(6), self.control())
        planner.input.current_position = [0., 1e-14, 0., 0., 0., 0.]
        planner.input.current_velocity = [10., 1e-12, 0., 0., 0., 0.]
        planner.input.current_acceleration = [20., -1e-11, 0., 0., 0., 0.]
        target = np.array([30., 0., 0., 0., 0., 0.])
        result = planner.step(target)
        self.assertGreater(result[0], 0.)
        self.assertGreater(planner.input.current_velocity[0], 9.)
        self.assertEqual(result[1], 0.)

    def test_holding_one_axis_resets_only_that_axis_and_releases_when_target_returns(self):
        from scripts.rm65_high_follow import JointTrajectory
        planner = JointTrajectory(np.array([0., 0., 130., 0., 0., 0.]), self.control())
        for _ in range(20):
            position = planner.step(np.array([50., 0., 134., 0., 0., 0.]))
        velocity = np.array(planner.input.current_velocity)
        acceleration = np.array(planner.input.current_acceleration)
        self.assertGreater(abs(velocity[0]), 0)
        mask = np.array([False, False, True, False, False, False])
        position[2] = min(position[2], 133.9)
        planner.hold_joints(mask, position)
        self.assertEqual(planner.input.current_velocity[2], 0)
        self.assertEqual(planner.input.current_acceleration[2], 0)
        np.testing.assert_equal(np.array(planner.input.current_velocity)[~mask], velocity[~mask])
        np.testing.assert_equal(np.array(planner.input.current_acceleration)[~mask], acceleration[~mask])
        previous = position.copy()
        for _ in range(100):
            target = np.array([50., 0., 130., 0., 0., 0.])
            candidate = planner.step(target)
            command, held = backend.hold_rm65_target(candidate, previous, np.array([3., 3., 1., 3., 3., 3.]))
            if held.any():
                planner.hold_joints(held, command)
            previous = command
        self.assertLess(previous[2], position[2])
        self.assertLessEqual(previous[2], 134.)

    def control(self):
        return dict(hz=50., max_velocity_deg_s=[50.]*6,
                    max_acceleration_deg_s2=[200.]*6, max_jerk_deg_s3=[2000.]*6)

    def test_step_stop_and_reversal_respect_velocity_acceleration_jerk_and_step(self):
        from scripts.rm65_high_follow import JointTrajectory
        planner = JointTrajectory(np.zeros(6), self.control())
        previous = np.zeros(6)
        previous_acceleration = np.zeros(6)
        for target in [20.]*100 + [-20.]*100 + [0.]*200:
            position = planner.step(np.full(6, target))
            velocity = np.array(planner.output.new_velocity)
            acceleration = np.array(planner.output.new_acceleration)
            self.assertLessEqual(float(np.max(abs(position-previous))), 1. + 1e-7)
            self.assertLessEqual(float(np.max(abs(velocity))), 50. + 1e-7)
            self.assertLessEqual(float(np.max(abs(acceleration))), 200. + 1e-7)
            self.assertLessEqual(float(np.max(abs(acceleration-previous_acceleration))) / .02, 2000. + 1e-5)
            previous, previous_acceleration = position, acceleration
        np.testing.assert_allclose(previous, 0, atol=1e-6)

    def test_reset_discards_velocity_before_reanchoring(self):
        from scripts.rm65_high_follow import JointTrajectory
        planner = JointTrajectory(np.zeros(6), self.control())
        for _ in range(20):
            planner.step(np.full(6, 30.))
        planner.reset(np.full(6, -10.))
        np.testing.assert_allclose(planner.input.current_velocity, 0)
        np.testing.assert_allclose(planner.input.current_acceleration, 0)
        np.testing.assert_allclose(planner.step(np.full(6, -10.)), -10., atol=1e-8)

    def test_smoothing_limits_are_validated_without_high_follow_mode(self):
        raw = settings()
        raw['control'].update(self.control(), trajectory_smoothing=True, max_step_deg=1., joint_command_mode='follow')
        backend.validate_settings(raw)
        raw['control']['max_velocity_deg_s'] = [51.]*6
        with self.assertRaisesRegex(ValueError, 'per-cycle'):
            backend.validate_settings(raw)
        raw['control']['max_velocity_deg_s'] = [50.]*6
        raw['control']['max_jerk_deg_s3'] = [float('nan')]*6
        with self.assertRaisesRegex(ValueError, 'max_jerk'):
            backend.validate_settings(raw)


class TrackingDiagnosticTests(unittest.TestCase):
    def test_heartbeat_snapshot_reports_main_loop_stage_and_age(self):
        result = backend.heartbeat_snapshot(SimpleNamespace(value=100.), 100.25,
                                            SimpleNamespace(value=3))
        self.assertEqual(result, {"age_ms": 250., "collector_stage": "camera_check"})
        self.assertEqual(backend.heartbeat_snapshot(SimpleNamespace(value=100.), 100.)["collector_stage"], "unknown")

    def test_exact_bound_accepted_and_over_bound_identifies_joint(self):
        history = deque(maxlen=302)
        control = {"tracking_error_deg": 8.}
        backend.check_tracking(np.array([0., 8., 0., 0., 0., 0.]), np.zeros(6),
                               control, history, stage="cached", feedback_age_ms=40.)
        with self.assertRaises(backend.TrackingError) as caught:
            backend.check_tracking(np.array([0., 0., -8.5, 0., 0., 0.]), np.zeros(6),
                                   control, history, stage="fresh", feedback_age_ms=0.)
        data = caught.exception.diagnostics
        self.assertEqual(data["worst_joint"], 3)
        self.assertEqual(data["signed_error_deg"][2], -8.5)
        self.assertEqual(data["max_error_deg"], 8.5)
        self.assertEqual(data["stage"], "fresh")
        self.assertEqual(len(data["history"]), 2)
        json.dumps(data, allow_nan=False)

    def test_history_keeps_only_last_three_seconds(self):
        history = deque()
        with patch.object(backend.time, "perf_counter", side_effect=[100., 102., 104.]):
            for _ in range(3):
                backend.check_tracking(np.zeros(6), np.zeros(6),
                                       {"tracking_error_deg": 8.}, history)
        self.assertEqual([item["time_s"] for item in history], [102., 104.])


class TimestampTests(unittest.TestCase):
    def setUp(self):
        self.control = settings()["control"]
        self.samples = {
            side: {"action": [i] * 7, "state": [i + 10] * 7,
                   "command_time": 100., "state_time": 99.99, "gripper_time": 99.95}
            for i, side in enumerate(backend.SIDES)}

    def test_pack_preserves_command_vs_actual_and_order(self):
        action, state, times = backend.pack_pair(self.samples, 100.01, self.control)
        np.testing.assert_array_equal(action, [0] * 7 + [1] * 7)
        np.testing.assert_array_equal(state, [10] * 7 + [11] * 7)
        self.assertEqual(times.shape, (6,))
        self.assertEqual(times.dtype, np.float64)

    def test_stale_joint_feedback_rejected_even_with_fresh_command(self):
        self.samples["right"]["state_time"] = 99.5
        with self.assertRaisesRegex(RuntimeError, "right.*state_time"):
            backend.pack_pair(self.samples, 100.01, self.control)

    def test_skewed_pair_rejected(self):
        self.samples["right"]["command_time"] = 99.94
        with self.assertRaisesRegex(RuntimeError, "skew"):
            backend.pack_pair(self.samples, 100.01, self.control)

    def test_nonfinite_action_rejected(self):
        self.samples["left"]["action"][1] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "invalid"):
            backend.pack_pair(self.samples, 100.01, self.control)

    def test_future_timestamp_rejected(self):
        self.samples["left"]["gripper_time"] = 101.
        with self.assertRaisesRegex(RuntimeError, "invalid"):
            backend.pack_pair(self.samples, 100.01, self.control)

    def test_refresh_after_other_work_uses_new_feedback_without_losing_samples(self):
        outputs = {side: queue.Queue() for side in backend.SIDES}
        received = {side: [] for side in backend.SIDES}
        latest = {}
        for side in backend.SIDES:
            outputs[side].put({**self.samples[side], 'gripper_time': 99.7})
        backend.drain_arm_outputs(outputs, latest, received)
        with self.assertRaisesRegex(RuntimeError, 'gripper_time'):
            backend.pack_pair(latest, 100.01, self.control)
        for side in backend.SIDES:
            outputs[side].put(self.samples[side])
        backend.drain_arm_outputs(outputs, latest, received)
        backend.pack_pair(latest, 100.01, self.control)
        self.assertEqual([len(received[side]) for side in backend.SIDES], [2, 2])

    def test_simultaneous_gripper_deadlines_prioritize_feedback(self):
        self.assertEqual(backend.gripper_io_due(100., 100., 100.), (True, False))
        # After reading, only the read deadline advances; send on the next tick.
        self.assertEqual(backend.gripper_io_due(100.02, 100.1, 100.), (False, True))
        # A late control cycle must not keep skipping overdue feedback.
        self.assertEqual(backend.gripper_io_due(100.16, 100.1, 100.12), (True, False))
        self.assertEqual(backend.gripper_io_due(100., 100., 100., background=True), (False, True))


class FakeHardware:
    instances = []
    fail_connect = False
    fail_send = False
    move_ticks = 0
    prepared = set()
    home_order = []
    homing = False
    home_barrier = None
    opened = []

    def __init__(self, arm, control):
        self.arm = arm
        self.closed = False
        self.calls = []
        self.reads = 0
        self.grip_actual = 375.
        self.leader = self
        self.base_info = {"type": 1, "dof": 1}
        type(self).instances.append(self)

    def connect(self):
        if self.fail_connect:
            raise RuntimeError("injected connection failure")

    def read_joints(self):
        return np.zeros(6), time.perf_counter()

    def read_gripper(self):
        return self.grip_actual, time.perf_counter()

    def open_gripper(self, stop):
        self.grip_actual = float(self.arm["robot_gripper_open"])
        type(self).opened.append(self.arm["leader_port"])

    def wait_trigger_release(self, stop):
        if len(type(self).opened) != 2:
            raise AssertionError("both grippers must open before waiting for trigger release")

    def prepare_home(self):
        type(self).prepared.add(self.arm["leader_port"])

    def home(self, stop):
        if len(type(self).prepared) != 2:
            raise AssertionError("both arms must prepare before any homing")
        type(self).home_order.append(self.arm["leader_port"])
        if type(self).home_barrier is not None:
            # Both workers must enter home before either is allowed to finish.
            type(self).home_barrier.wait(timeout=1.)
        time.sleep(.02)

    def read(self):
        self.reads += 1
        return np.full(6, 1000 + (self.move_ticks if self.reads > 1 else 0)), 1200

    def check_health(self):
        pass

    def send(self, joints, grip):
        self.calls.append((joints.copy(), grip))
        if self.fail_send:
            raise RuntimeError("injected send failure")

    def close(self):
        self.closed = True

    def stop(self):
        self.paused = True


class StopOnOutput(queue.Queue):
    def __init__(self, stop):
        super().__init__()
        self.stop = stop

    def put_nowait(self, item):
        super().put_nowait(item)
        self.stop.set()


class WorkerTests(unittest.TestCase):
    def setUp(self):
        FakeHardware.instances = []
        FakeHardware.fail_connect = FakeHardware.fail_send = False
        FakeHardware.move_ticks = 0
        self.raw = settings()
        self.stop, self.run = threading.Event(), threading.Event()
        self.events = queue.Queue()
        self.output = StopOnOutput(self.stop)
        self.heartbeat = SimpleNamespace(value=time.perf_counter())

    def worker(self, execute):
        backend.arm_worker("left", self.raw["left"], self.raw["control"], self.output,
                           self.events, self.stop, self.run, self.heartbeat, execute, FakeHardware)

    def test_readonly_never_writes_and_closes(self):
        self.run.set()
        self.worker(False)
        self.assertEqual(FakeHardware.instances[0].calls, [])
        self.assertTrue(FakeHardware.instances[0].closed)
        self.assertEqual(self.output.get_nowait()["state"][6], .375)

    def test_no_motion_until_both_ready_gate(self):
        thread = threading.Thread(target=self.worker, args=(True,))
        thread.start()
        try:
            self.assertTrue(self.events.get(timeout=1)["ready"])
            self.assertEqual(FakeHardware.instances[0].calls, [])
            self.assertTrue(self.output.empty())
        finally:
            self.stop.set()
            thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertEqual(FakeHardware.instances[0].calls, [])

    def test_auto_home_waits_for_coordinator_before_motion(self):
        class Hardware(FakeHardware):
            def prepare_home(inner_self):
                pass

            def home(inner_self, stop):
                homes.append("home")

        homes = []
        self.raw["left"]["initial_joints_deg"] = [0.] * 6
        self.raw["control"]["auto_home"] = True
        gate = threading.Event()
        thread = threading.Thread(target=backend.arm_worker, args=(
            "left", self.raw["left"], self.raw["control"], self.output, self.events,
            self.stop, self.run, self.heartbeat, True), kwargs={
                "hardware_factory": Hardware, "home_gate": gate})
        thread.start()
        try:
            self.assertEqual(self.events.get(timeout=1)["phase"], "home_ready")
            self.assertEqual(homes, [])
            self.assertTrue(self.output.empty())
            gate.set()
            self.assertTrue(self.events.get(timeout=1)["ready"])
            self.assertEqual(homes, ["home"])
            self.assertTrue(self.output.empty())
        finally:
            self.stop.set()
            thread.join(1)
        self.assertFalse(thread.is_alive())

    def test_readonly_does_not_home_even_when_configured(self):
        self.raw["control"]["auto_home"] = True
        self.raw["left"]["initial_joints_deg"] = [0.] * 6
        self.run.set()
        with patch.object(FakeHardware, "home", side_effect=AssertionError("read-only homing")):
            self.worker(False)
        self.assertTrue(self.events.get_nowait()["ready"])
        self.assertEqual(FakeHardware.instances[0].calls, [])

    def test_initial_command_has_no_arm_or_gripper_jump(self):
        self.run.set()
        self.worker(True)
        joints, grip = FakeHardware.instances[0].calls[0]
        np.testing.assert_array_equal(joints, np.zeros(6))
        self.assertEqual(grip, 375.)

    def test_follow_gate_waits_and_reanchors_on_every_start(self):
        class Hardware(FakeHardware):
            joint = 0.
            ticks = 1000

            def read_joints(inner_self):
                return np.full(6, Hardware.joint), time.perf_counter()

            def read(inner_self):
                return np.full(6, Hardware.ticks), 1200

        gate = threading.Event()
        epoch = SimpleNamespace(value=0)
        output = queue.Queue()
        self.run.set()
        self.raw["control"]["stale_after_s"] = 2.
        thread = threading.Thread(target=backend.arm_worker, args=(
            "left", self.raw["left"], self.raw["control"], output, self.events,
            self.stop, self.run, self.heartbeat, True), kwargs={
                "hardware_factory": Hardware, "follow_gate": gate, "anchor_epoch": epoch})
        thread.start()

        def sample_where(predicate):
            deadline = time.perf_counter() + 1
            while time.perf_counter() < deadline:
                sample = output.get(timeout=1)
                if predicate(sample):
                    return sample
            self.fail("worker did not reach expected gate state")

        try:
            self.assertTrue(self.events.get(timeout=1)["ready"])
            sample_where(lambda sample: not sample["following"])
            hardware = Hardware.instances[0]
            self.assertEqual(hardware.calls, [])
            # Large idle leader movement must neither command nor trip joint limits.
            Hardware.ticks = 3000
            sample_where(lambda sample: not sample["following"])
            self.assertEqual(hardware.calls, [])
            for generation, joint, ticks in ((1, 0., 3000), (2, 10., 8000)):
                Hardware.joint, Hardware.ticks = joint, ticks
                epoch.value = generation
                message = self.events.get(timeout=1)
                self.assertEqual(message["phase"], "control_anchored")
                self.assertEqual(message["epoch"], generation)
                self.assertEqual(message["leader_zero_ticks"], [ticks] * 6)
                self.assertEqual(message["robot_zero_deg"], [joint] * 6)
                before = len(hardware.calls)
                sample_where(lambda sample: sample["epoch"] == generation and not sample["following"])
                self.assertEqual(len(hardware.calls), before)
                gate.set()
                sample = sample_where(lambda sample: sample["following"] and sample["epoch"] == generation)
                np.testing.assert_allclose(sample["action"][:6], np.deg2rad([joint] * 6))
                gate.clear()
                sample_where(lambda sample: not sample["following"])
                after = len(hardware.calls)
                sample_where(lambda sample: not sample["following"])
                self.assertEqual(len(hardware.calls), after)
                self.assertTrue(hardware.paused)
        finally:
            self.stop.set()
            thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertTrue(hardware.closed)

    def test_gated_startup_opens_but_does_not_require_trigger_release_or_send(self):
        class Hardware(FakeHardware):
            def prepare_home(inner_self):
                pass

            def home(inner_self, stop):
                pass

            def wait_trigger_release(inner_self, stop):
                raise AssertionError("paused startup must wait for S, not trigger release")

        self.raw["control"].update(auto_home=True, open_grippers_on_start=True)
        self.raw["left"]["initial_joints_deg"] = [0.] * 6
        home = threading.Event()
        home.set()
        self.run.set()
        backend.arm_worker(
            "left", self.raw["left"], self.raw["control"], self.output,
            self.events, self.stop, self.run, self.heartbeat, True,
            hardware_factory=Hardware, home_gate=home, follow_gate=threading.Event(),
            anchor_epoch=SimpleNamespace(value=0))
        sample = self.output.get_nowait()
        self.assertFalse(sample["following"])
        self.assertEqual(FakeHardware.instances[0].calls, [])
        self.assertEqual(FakeHardware.instances[0].grip_actual, self.raw["left"]["robot_gripper_open"])

    def test_slow_gripper_ack_refreshes_joint_feedback_before_publish(self):
        clock = [100.]
        reads = []

        class SlowHardware(FakeHardware):
            def read_joints(inner_self):
                reads.append(clock[0])
                return np.zeros(6), clock[0]

            def send(inner_self, joints, grip):
                super().send(joints, grip)
                clock[0] += .060

        self.run.set()
        self.heartbeat.value = clock[0]
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(backend.time, "perf_counter", side_effect=lambda: clock[0]),
              patch("builtins.print") as print_mock):
            trace_dir = Path(tmp)
            backend.arm_worker(
                "left", self.raw["left"], self.raw["control"], self.output,
                self.events, self.stop, self.run, self.heartbeat, True, SlowHardware, trace_dir=trace_dir)
            trace = json.loads((trace_dir / "left-001.json").read_text())
        sample = self.output.get_nowait()
        self.assertEqual(sample["command_time"], 100.060)
        self.assertEqual(sample["state_time"], 100.060)
        self.assertEqual(len(reads), 2)
        timing_line, = (call.args[0] for call in print_mock.call_args_list
                        if call.args[0].startswith("RM65_FOLLOW_TIMING "))
        timing = json.loads(timing_line.split(" ", 1)[1])
        self.assertEqual(timing["completed_samples"], 1)
        self.assertEqual(timing["cycles_over_period"], 1)
        self.assertEqual(timing["reason"], "stop")
        self.assertEqual(timing["metrics"]["send_ms"]["max"], 60.)
        self.assertNotIn("send_gap_ms", timing["metrics"])
        self.assertEqual(trace["reason"], "stop")
        self.assertIsNone(trace["fault"])
        row, = trace["cycles"]
        self.assertEqual(row["leader_ticks"], [1000] * 6)
        self.assertEqual(row["requested_deg"], [0.] * 6)
        np.testing.assert_allclose(np.deg2rad(row["command_deg"]), sample["action"][:6])
        self.assertEqual(row["command_time_s"], sample["command_time"])
        self.assertEqual(row["joint_feedback_time_s"], sample["state_time"])
        self.assertAlmostEqual(row["timing"]["send_ms"], 60.)

    def test_trace_keeps_interrupted_cycle_after_send_error(self):
        FakeHardware.fail_send = True
        self.run.set()
        with tempfile.TemporaryDirectory() as tmp:
            trace_dir = Path(tmp)
            backend.arm_worker(
                "left", self.raw["left"], self.raw["control"], self.output,
                self.events, self.stop, self.run, self.heartbeat, True, FakeHardware, trace_dir=trace_dir)
            trace = json.loads((trace_dir / "left-001.json").read_text())
        self.assertTrue(self.stop.is_set())
        self.assertTrue(FakeHardware.instances[0].closed)
        self.assertEqual(trace["reason"], "fault")
        self.assertIn("injected send failure", trace["fault"])
        self.assertEqual(trace["cycles"], [])
        self.assertEqual(trace["interrupted_cycle"]["stage"], "send")
        self.assertNotIn("command_time_s", trace["interrupted_cycle"])

    def test_slow_pause_trace_write_does_not_trip_hardware_timeout(self):
        clock = [100.]
        follow_gate = threading.Event()
        follow_gate.set()
        real_dump = json.dump

        class PauseThenQuit(queue.Queue):
            def put_nowait(inner_self, sample):
                if sample["following"]:
                    follow_gate.clear()
                else:
                    self.stop.set()
                super().put_nowait(sample)

        def slow_dump(*args, **kwargs):
            clock[0] += self.raw["control"]["stale_after_s"] + .1
            return real_dump(*args, **kwargs)

        self.run.set()
        self.heartbeat.value = clock[0]
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(backend.time, "perf_counter", side_effect=lambda: clock[0]),
              patch.object(backend.json, "dump", side_effect=slow_dump)):
            trace_dir = Path(tmp)
            output = PauseThenQuit()
            backend.arm_worker(
                "left", self.raw["left"], self.raw["control"], output,
                self.events, self.stop, self.run, self.heartbeat, True, FakeHardware,
                follow_gate=follow_gate, anchor_epoch=SimpleNamespace(value=1), trace_dir=trace_dir)
            trace = json.loads((trace_dir / "left-001.json").read_text())
            self.assertFalse((trace_dir / "left-002.json").exists())
        self.assertEqual(trace["reason"], "pause")
        self.assertEqual(len(trace["cycles"]), 1)
        self.assertTrue(output.get_nowait()["following"])
        self.assertFalse(output.get_nowait()["following"])

    def test_background_joint_query_can_remain_in_flight_across_sends(self):
        poll_started = threading.Event()
        release_poll = threading.Event()
        poll_closed = threading.Event()
        sync_reads = []
        follow_gate = threading.Event()
        follow_gate.set()

        class FeedbackClient:
            def __init__(inner_self, _config):
                inner_self._robot = inner_self

            def connect(inner_self):
                pass

            def rm_get_current_arm_state(inner_self):
                poll_started.set()
                if not release_poll.wait(1.):
                    raise TimeoutError("test did not release feedback query")
                return 0, {"err": {"err": ["0"], "err_len": 1}, "joint": [0.] * 6}

            def close(inner_self):
                poll_closed.set()

        class Hardware(FakeHardware):
            def read_joints(inner_self):
                sync_reads.append(time.perf_counter())
                return super().read_joints()

            def send(inner_self, joints, grip):
                if not poll_started.wait(.1):
                    raise TimeoutError("background joint query did not start")
                if release_poll.is_set():
                    raise AssertionError("query was released before the second command")
                super().send(joints, grip)
                if len(inner_self.calls) == 2:
                    self.stop.set()
                    release_poll.set()

        self.run.set()
        with (tempfile.TemporaryDirectory() as tmp,
              patch("uarm_rm65.teleop.RM65Client", FeedbackClient)):
            trace_dir = Path(tmp)
            backend.arm_worker(
                "left", self.raw["left"], self.raw["control"], queue.Queue(),
                self.events, self.stop, self.run, self.heartbeat, True, Hardware,
                follow_gate=follow_gate, anchor_epoch=SimpleNamespace(value=1),
                trace_dir=trace_dir, background_joint_feedback=True)
            trace = json.loads((trace_dir / "left-001.json").read_text())
        self.assertTrue(poll_closed.is_set())
        self.assertEqual(len(Hardware.instances[0].calls), 2)
        self.assertEqual(len(sync_reads), 2)
        self.assertEqual(trace["joint_feedback_mode"], "background")
        self.assertIsNone(trace["fault"])
        self.assertTrue(all("joint_query_ms" not in row["timing"] for row in trace["cycles"]))

    def test_gripper_reads_and_writes_use_separate_control_cycles(self):
        clock = [100.]
        reads, writes = [], []

        class Hardware(FakeHardware):
            sending = False

            def read_joints(inner_self):
                return np.zeros(6), clock[0]

            def read_gripper(inner_self):
                if inner_self.sending:
                    reads.append(clock[0])
                return 375., clock[0]

            def send(inner_self, joints, grip):
                inner_self.sending = True
                if grip is not None:
                    writes.append(clock[0])
                super().send(joints, grip)

        class Output(queue.Queue):
            def put_nowait(inner_self, sample):
                super().put_nowait(sample)
                clock[0] += .02
                self.heartbeat.value = clock[0]
                if inner_self.qsize() >= 30:
                    self.stop.set()

        output = Output()
        self.run.set()
        self.heartbeat.value = clock[0]
        with patch.object(backend.time, "perf_counter", side_effect=lambda: clock[0]):
            backend.arm_worker(
                "left", self.raw["left"], self.raw["control"], output,
                self.events, self.stop, self.run, self.heartbeat, True, Hardware)
        self.assertEqual(output.qsize(), 30)
        self.assertGreaterEqual(len(reads), 4)
        self.assertGreaterEqual(len(writes), 4)
        self.assertFalse(set(reads) & set(writes))
        self.assertLessEqual(max(np.diff(reads)), .120001)
        self.assertLessEqual(max(np.diff(writes)), .120001)

    def check_feedback_schedule(self, hz, state_hz, delays, expected_reads):
        clock = [100.]
        joint_reads = []
        self.raw["control"].update(hz=hz, state_hz=state_hz)

        class Hardware(FakeHardware):
            def read_joints(inner_self):
                joint_reads.append(clock[0])
                clock[0] += .006
                return np.zeros(6), clock[0]

        class Output(queue.Queue):
            def put_nowait(inner_self, sample):
                super().put_nowait(sample)
                index = inner_self.qsize() - 1
                if index == len(delays):
                    self.stop.set()
                else:
                    clock[0] = 100.006 + delays[index]
                    self.heartbeat.value = clock[0]

        output = Output()
        self.run.set()
        with patch.object(backend.time, "perf_counter", side_effect=lambda: clock[0]):
            backend.arm_worker(
                "left", self.raw["left"], self.raw["control"], output,
                self.events, self.stop, self.run, self.heartbeat, False, Hardware)
        self.assertEqual(output.qsize(), len(delays) + 1)
        # Exclude the initial connection read.
        np.testing.assert_allclose(np.array(joint_reads[1:]) - 100.006, expected_reads)
        messages = list(self.events.queue)
        self.assertFalse(any("error" in message for message in messages), messages)

    def test_15hz_feedback_reads_every_cycle_despite_query_latency(self):
        periods = [i / 15 + i * .00001 for i in range(1, 12)]
        self.check_feedback_schedule(15., 15., periods, [0., *periods])

    def test_50hz_control_keeps_25hz_feedback_on_fixed_schedule(self):
        periods = [i * .02001 for i in range(1, 12)]
        self.check_feedback_schedule(50., 25., periods, [0., *periods[1::2]])

    def test_feedback_skips_missed_slots_without_burst_or_phase_drift(self):
        self.check_feedback_schedule(
            50., 25., [.020, .121, .141, .161, .181],
            [0., .121, .161])

    def test_send_exceeding_cycle_timeout_stops_without_publishing(self):
        clock = [100.]

        class StalledHardware(FakeHardware):
            def send(inner_self, joints, grip):
                super().send(joints, grip)
                clock[0] += self.raw["control"]["stale_after_s"] + .01

        self.run.set()
        self.heartbeat.value = clock[0]
        with patch.object(backend.time, "perf_counter", side_effect=lambda: clock[0]):
            backend.arm_worker(
                "left", self.raw["left"], self.raw["control"], self.output,
                self.events, self.stop, self.run, self.heartbeat, True, StalledHardware)
        self.assertTrue(self.output.empty())
        self.assertTrue(self.stop.is_set())
        self.assertTrue(FakeHardware.instances[0].closed)
        self.assertTrue(self.events.get_nowait()["ready"])
        self.assertIn("cycle exceeded", self.events.get_nowait()["error"])

    def test_absolute_gripper_opens_gradually_from_closed_with_released_trigger(self):
        self.raw["control"]["gripper_mapping"] = "absolute"
        self.raw["left"].update(leader_gripper_open=600, leader_gripper_closed=1200,
                                robot_gripper_open=1000, robot_gripper_closed=0)
        self.run.set()
        with patch.object(FakeHardware, "read", return_value=(np.full(6, 1000), 600)), \
             patch.object(FakeHardware, "read_gripper", return_value=(0., time.perf_counter())):
            self.worker(True)
        joints, grip = FakeHardware.instances[0].calls[0]
        np.testing.assert_array_equal(joints, np.zeros(6))
        self.assertEqual(grip, 50.)

    def test_tracking_fault_includes_diagnostics_and_still_stops(self):
        class LaggingHardware(FakeHardware):
            joint_reads = 0

            def read_joints(inner_self):
                inner_self.joint_reads += 1
                actual = np.zeros(6)
                if inner_self.joint_reads > 1:
                    actual[4] = -9.
                return actual, time.perf_counter()

        self.run.set()
        with patch("builtins.print") as printed:
            backend.arm_worker(
                "left", self.raw["left"], self.raw["control"], self.output,
                self.events, self.stop, self.run, self.heartbeat, True, LaggingHardware)
        self.assertTrue(self.stop.is_set())
        self.assertTrue(FakeHardware.instances[0].closed)
        self.assertTrue(self.events.get_nowait()["ready"])
        fault = self.events.get_nowait()
        self.assertIn("tracking error", fault["error"])
        data = fault["tracking_diagnostics"]
        self.assertEqual(data["worst_joint"], 5)
        self.assertEqual(data["stage"], "after_read_fresh_feedback")
        self.assertEqual(data["actual_deg"][4], -9.)
        self.assertEqual(data["compared_command_deg"], [0.] * 6)
        self.assertGreaterEqual(data["feedback_query_ms"], 0.)
        self.assertGreaterEqual(data["joint_and_gripper_send_ms"], 0.)
        self.assertIsNotNone(data["current_command_time_s"])
        printed.assert_called_once()
        self.assertTrue(printed.call_args.args[0].startswith("RM65_TRACKING_DIAGNOSTIC "))

    def run_cached_tracking_recheck(self, outcome):
        clock = [100.]
        self.raw["control"].update(tracking_error_deg=1., max_step_deg=3.)
        FakeHardware.move_ticks = 100

        class Hardware(FakeHardware):
            joint_reads = 0

            def read_joints(inner_self):
                inner_self.joint_reads += 1
                if inner_self.joint_reads == 3:
                    if outcome == "query_failure":
                        raise RuntimeError("recheck query failed")
                    if outcome == "timeout":
                        clock[0] += .21
                    if outcome == "stop":
                        self.stop.set()
                    actual = inner_self.calls[-1][0].copy()
                    if outcome == "still_over":
                        actual[1] -= 2.
                    return actual, clock[0]
                return np.zeros(6), clock[0]

        class Output(queue.Queue):
            def put_nowait(inner_self, sample):
                super().put_nowait(sample)
                clock[0] += .04
                self.heartbeat.value = clock[0]
                if inner_self.qsize() >= 2:
                    self.stop.set()

        output = Output()
        self.run.set()
        self.heartbeat.value = clock[0]
        with patch.object(backend.time, "perf_counter", side_effect=lambda: clock[0]), \
             patch("builtins.print") as printed:
            backend.arm_worker(
                "left", self.raw["left"], self.raw["control"], output,
                self.events, self.stop, self.run, self.heartbeat, True, Hardware)
        return FakeHardware.instances[0], output, list(self.events.queue), printed

    def test_cached_over_bound_recovers_with_one_fresh_query_and_keeps_following(self):
        hardware, output, messages, printed = self.run_cached_tracking_recheck("recovered")
        self.assertEqual(len(hardware.calls), 2)
        self.assertEqual(output.qsize(), 2)
        # Connection + first-cycle query + recheck, with no duplicate scheduled query.
        self.assertEqual(hardware.joint_reads, 3)
        self.assertFalse(any("error" in message for message in messages), messages)
        printed.assert_called_once()
        self.assertTrue(printed.call_args.args[0].startswith("RM65_TRACKING_RECHECK "))

    def test_fresh_recheck_still_over_bound_stops_before_another_send(self):
        hardware, output, messages, _ = self.run_cached_tracking_recheck("still_over")
        self.assertEqual(len(hardware.calls), 1)
        self.assertEqual(output.qsize(), 1)
        self.assertTrue(hardware.closed)
        fault = next(message for message in messages if "error" in message)
        data = fault["tracking_diagnostics"]
        self.assertEqual(data["stage"], "before_send_fresh_recheck")
        self.assertEqual(data["worst_joint"], 2)
        self.assertEqual(data["max_error_deg"], 2.)
        self.assertEqual(data["history"][-2]["stage"], "before_send_cached_feedback")
        self.assertEqual(data["history"][-1]["stage"], "before_send_fresh_recheck")

    def test_failed_or_slow_recheck_does_not_send_another_command(self):
        for outcome, error in (("query_failure", "recheck query failed"),
                               ("timeout", "heartbeat expired")):
            with self.subTest(outcome=outcome):
                self.setUp()
                hardware, _, messages, _ = self.run_cached_tracking_recheck(outcome)
                self.assertEqual(len(hardware.calls), 1)
                self.assertTrue(hardware.closed)
                self.assertTrue(any(error in message.get("error", "") for message in messages))

    def test_stop_requested_during_recheck_prevents_another_send(self):
        hardware, output, messages, _ = self.run_cached_tracking_recheck("stop")
        self.assertEqual(len(hardware.calls), 1)
        self.assertEqual(output.qsize(), 1)
        self.assertTrue(hardware.closed)
        self.assertFalse(any("error" in message for message in messages), messages)

    def test_absolute_gripper_holds_closed_at_squeezed_trigger(self):
        self.raw["control"]["gripper_mapping"] = "absolute"
        self.raw["left"].update(leader_gripper_open=600, leader_gripper_closed=1200,
                                robot_gripper_open=1000, robot_gripper_closed=0)
        self.run.set()
        with patch.object(FakeHardware, "read_gripper", return_value=(0., time.perf_counter())):
            self.worker(True)
        self.assertEqual(FakeHardware.instances[0].calls[0][1], 0.)

    def check_binary_gripper(self, trigger, expected, *, opened=600, closed=1600):
        self.raw["control"].update(gripper_mapping="binary", gripper_open_threshold=.3)
        self.raw["left"].update(leader_gripper_open=opened, leader_gripper_closed=closed,
                                robot_gripper_open=1000, robot_gripper_closed=0)
        self.run.set()
        with patch.object(FakeHardware, "read", return_value=(np.full(6, 1000), trigger)), \
             patch.object(FakeHardware, "read_gripper", return_value=(500., time.perf_counter())):
            self.worker(True)
        self.assertEqual(FakeHardware.instances[0].calls[0][1], expected)

    def test_binary_below_30_percent_open_commands_fully_closed(self):
        self.check_binary_gripper(1301, 0.)

    def test_binary_exactly_30_percent_open_commands_fully_open(self):
        self.check_binary_gripper(1300, 1000.)

    def test_binary_above_30_percent_open_commands_fully_open(self):
        self.check_binary_gripper(1299, 1000.)

    def test_binary_supports_reversed_trigger_calibration(self):
        self.check_binary_gripper(899, 0., opened=1600, closed=600)

    def test_binary_supports_wrapped_trigger_calibration(self):
        self.check_binary_gripper(135, 0., opened=3561, closed=4231)

    def test_mapping_signs_radians_and_rate_limit(self):
        FakeHardware.move_ticks = 10
        self.run.set()
        self.worker(True)
        command = self.output.get_nowait()["action"]
        np.testing.assert_allclose(command[:6], np.deg2rad([-.5, .5, .5, -.5, -.5, -.5]))

    def test_over_limit_leader_target_holds_last_legal_command_without_exiting(self):
        FakeHardware.move_ticks = 5000
        self.run.set()
        self.worker(True)
        sample = self.output.get_nowait()
        np.testing.assert_allclose(sample["action"][:6], np.zeros(6))
        messages = []
        while not self.events.empty():
            messages.append(self.events.get_nowait())
        self.assertFalse(any("error" in message for message in messages))
        clamped = next(message for message in messages if message.get("phase") == "joint_limit_hold")
        self.assertEqual(clamped["target_deg"][2], 0.)
        self.assertEqual(set(clamped["joints"]), set(range(1, 7)))
        self.assertTrue(FakeHardware.instances[0].calls)

    def test_smoothed_roundoff_past_joint_boundary_is_held_and_never_sent(self):
        self.raw['control'].update(trajectory_smoothing=True, hz=50., max_step_deg=1.5,
                                  max_velocity_deg_s=[75.]*6, max_acceleration_deg_s2=[200.]*6,
                                  max_jerk_deg_s3=[2000.]*6)
        held_calls = []
        planner = SimpleNamespace(step=lambda _: np.array([0., 0., 132.000000001, 0., 0., 0.]),
                                  hold_joints=lambda mask, pos: held_calls.append((mask.copy(), pos.copy())))
        self.run.set()
        with patch('scripts.rm65_high_follow.JointTrajectory', return_value=planner):
            self.worker(True)
        self.assertFalse(any('error' in m for m in list(self.events.queue)))
        self.assertEqual(len(held_calls), 1)
        self.assertTrue(held_calls[0][0][2])
        self.assertEqual(held_calls[0][1][2], 0.)
        np.testing.assert_allclose(self.output.get_nowait()['action'][:6], 0.)

    def test_failure_trips_shared_stop_and_closes_partial_connection(self):
        FakeHardware.fail_connect = True
        self.worker(True)
        self.assertTrue(self.stop.is_set())
        self.assertTrue(FakeHardware.instances[0].closed)
        self.assertIn("connection failure", self.events.get_nowait()["error"])

    def test_first_send_failure_trips_shared_stop_and_closes(self):
        FakeHardware.fail_send = True
        self.run.set()
        self.worker(True)
        self.assertTrue(self.stop.is_set())
        self.assertTrue(FakeHardware.instances[0].closed)
        self.assertTrue(self.events.get_nowait()["ready"])
        self.assertIn("send failure", self.events.get_nowait()["error"])

    def test_expired_heartbeat_prevents_first_command(self):
        self.heartbeat.value = time.perf_counter() - 1
        self.run.set()
        self.worker(True)
        self.assertEqual(FakeHardware.instances[0].calls, [])
        self.assertTrue(self.stop.is_set())

    def test_paused_camera_maintenance_allows_old_heartbeat_without_motion(self):
        self.heartbeat.value = time.perf_counter() - 1
        self.run.set()
        backend.arm_worker("left", self.raw["left"], self.raw["control"], self.output,
                           self.events, self.stop, self.run, self.heartbeat, True, FakeHardware,
                           follow_gate=threading.Event(), anchor_epoch=SimpleNamespace(value=0))
        self.assertFalse(self.output.get_nowait()["following"])
        self.assertEqual(FakeHardware.instances[0].calls, [])
        self.assertFalse(any(item.get("error") for item in list(self.events.queue)))

    def test_following_gate_keeps_original_heartbeat_timeout(self):
        self.heartbeat.value = time.perf_counter() - 1
        self.run.set()
        gate = threading.Event()
        gate.set()
        backend.arm_worker("left", self.raw["left"], self.raw["control"], self.output,
                           self.events, self.stop, self.run, self.heartbeat, True, FakeHardware,
                           follow_gate=gate, anchor_epoch=SimpleNamespace(value=1))
        self.assertEqual(FakeHardware.instances[0].calls, [])
        self.assertTrue(any("heartbeat expired" in item.get("error", "") for item in list(self.events.queue)))

    def test_paused_heartbeat_still_exits_after_maintenance_timeout(self):
        self.heartbeat.value = time.perf_counter() - self.raw["control"]["startup_timeout_s"] - 1
        self.run.set()
        backend.arm_worker("left", self.raw["left"], self.raw["control"], self.output,
                           self.events, self.stop, self.run, self.heartbeat, True, FakeHardware,
                           follow_gate=threading.Event(), anchor_epoch=SimpleNamespace(value=0))
        self.assertEqual(FakeHardware.instances[0].calls, [])
        self.assertTrue(any("heartbeat expired" in item.get("error", "") for item in list(self.events.queue)))

    def test_expired_cached_feedback_prevents_command_before_telemetry_refresh(self):
        class Hardware(FakeHardware):
            def read_joints(inner_self):
                return np.zeros(6), time.perf_counter() - 1.

        self.run.set()
        backend.arm_worker(
            "left", self.raw["left"], self.raw["control"], self.output,
            self.events, self.stop, self.run, self.heartbeat, True, Hardware)
        self.assertEqual(FakeHardware.instances[0].calls, [])
        self.assertTrue(self.stop.is_set())
        self.assertTrue(self.events.get_nowait()["ready"])
        self.assertIn("feedback expired before command", self.events.get_nowait()["error"])

    def test_fault_in_either_arm_closes_both_workers(self):
        class FaultOneArm(FakeHardware):
            def send(inner_self, joints, grip):
                super().send(joints, grip)
                if inner_self.arm["robot_port"] == 9999:
                    raise RuntimeError("right arm fault")

        right = dict(self.raw["right"], robot_port=9999)
        outputs = {side: queue.Queue() for side in backend.SIDES}
        threads = [
            threading.Thread(target=backend.arm_worker, args=(
                side, arm, self.raw["control"], outputs[side], self.events,
                self.stop, self.run, self.heartbeat, True, FaultOneArm))
            for side, arm in (("left", self.raw["left"]), ("right", right))
        ]
        for thread in threads:
            thread.start()
        try:
            self.assertTrue(self.events.get(timeout=1)["ready"])
            self.assertTrue(self.events.get(timeout=1)["ready"])
            self.heartbeat.value = time.perf_counter()
            self.run.set()
            self.assertTrue(self.stop.wait(1))
        finally:
            self.stop.set()
            for thread in threads:
                thread.join(1)
        self.assertEqual(len(FakeHardware.instances), 2)
        self.assertTrue(all(hw.closed for hw in FakeHardware.instances))
        self.assertTrue(all(not thread.is_alive() for thread in threads))

    def test_partial_real_send_still_attempts_stop(self):
        hardware = object.__new__(backend.ArmHardware)
        hardware.control = {}
        hardware.started = False
        calls = []

        def fail(_joints):
            calls.append("write")
            raise RuntimeError("ACK failure after write")

        hardware.robot = SimpleNamespace(command_joints_deg=fail, stop=lambda: calls.append("stop"))
        with self.assertRaises(RuntimeError):
            hardware.send(np.zeros(6), None)
        hardware.stop()
        self.assertEqual(calls, ["write", "stop"])

    def test_low_follow_uses_canfd_and_preserves_gripper_and_timestamps(self):
        hardware = object.__new__(backend.ArmHardware)
        hardware.control = {"joint_command_mode": "canfd_low"}
        calls = []
        hardware.robot = SimpleNamespace(
            _robot=SimpleNamespace(rm_movej_canfd=lambda joints, **kw:
                                  (calls.append(("canfd", joints, kw)), 0)[1]),
            command_gripper_position=lambda value: calls.append(("gripper", value)))
        before = time.perf_counter()
        stamp = hardware.send(np.arange(6, dtype=float), 1000.)
        self.assertEqual(calls, [("canfd", [0., 1., 2., 3., 4., 5.], {"follow": False}),
                                 ("gripper", 1000)])
        self.assertLessEqual(before, stamp)
        self.assertLessEqual(stamp, time.perf_counter())
        self.assertTrue(hardware.started and hardware.gripper_started)

    def test_follow_mode_uses_original_joint_follow_interface(self):
        hardware = object.__new__(backend.ArmHardware)
        hardware.control = {"joint_command_mode": "follow"}
        calls = []
        hardware.robot = SimpleNamespace(command_joints_deg=lambda joints: calls.append(joints))
        hardware.send(np.arange(6, dtype=float), None)
        np.testing.assert_array_equal(calls, [np.arange(6, dtype=float)])

    def test_failed_canfd_send_attempts_stop_and_does_not_send_gripper(self):
        hardware = object.__new__(backend.ArmHardware)
        hardware.control = {"joint_command_mode": "canfd_low"}
        calls = []
        hardware.robot = SimpleNamespace(
            _robot=SimpleNamespace(rm_movej_canfd=lambda *args, **kw: -1),
            command_gripper_position=lambda value: calls.append(("gripper", value)),
            stop=lambda: calls.append("stop"))
        with self.assertRaisesRegex(RuntimeError, "follow=False.*-1"):
            hardware.send(np.zeros(6), 1000.)
        hardware.stop()
        self.assertEqual(calls, ["stop"])


class RobotFeedbackTests(unittest.TestCase):
    def hardware(self, errors):
        hardware = object.__new__(backend.ArmHardware)
        hardware.robot = SimpleNamespace(_robot=SimpleNamespace(
            rm_get_current_arm_state=lambda: (0, {"joint": [0.] * 6, "err": errors})))
        return hardware

    def test_live_controller_zero_string_with_count_one_is_normal(self):
        joints, stamp = self.hardware({"err_len": 1, "err": ["0"]}).read_joints()
        np.testing.assert_array_equal(joints, np.zeros(6))
        self.assertGreater(stamp, 0)

    def test_nonzero_code_is_a_fault(self):
        with self.assertRaisesRegex(RuntimeError, "arm errors"):
            self.hardware({"err_len": 1, "err": ["16"]}).read_joints()

    def test_incomplete_error_feedback_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            self.hardware({"err_len": 2, "err": ["0"]}).read_joints()

    def test_home_uses_planned_low_speed_motion_and_waits_for_arrival(self):
        hardware = object.__new__(backend.ArmHardware)
        hardware.arm = {"initial_joints_deg": [0.] * 6}
        hardware.control = {"home_speed_percent": 5, "home_tolerance_deg": .3}
        hardware.started = False
        calls = []
        stage, self_collision = [0], [False]
        robot = SimpleNamespace(
            rm_get_collision_stage=lambda: (0, stage[0]),
            rm_set_collision_state=lambda value: (stage.__setitem__(0, value), 0)[1],
            rm_get_self_collision_enable=lambda: (0, self_collision[0]),
            rm_set_self_collision_enable=lambda value: (self_collision.__setitem__(0, value), 0)[1],
            rm_movej=lambda *args: (calls.append(args), 0)[1],
        )
        hardware.robot = SimpleNamespace(_robot=robot)
        hardware.prepare_home = lambda: None
        samples = iter([np.ones(6) * 10, np.ones(6) * 5, np.zeros(6), np.zeros(6), np.zeros(6)])
        hardware.read_joints = lambda: (next(samples), time.perf_counter())
        hardware.planning_type = lambda: 0
        stop = SimpleNamespace(is_set=lambda: False, wait=lambda _seconds: None)
        hardware.home(stop)
        self.assertEqual(calls, [([0.] * 6, 5, 0, 0, 0)])
        self.assertTrue(hardware.started)
        self.assertEqual(stage[0], 3)
        self.assertTrue(self_collision[0])

    def test_home_failure_still_marks_motion_for_cleanup_stop(self):
        hardware = object.__new__(backend.ArmHardware)
        hardware.arm = {"initial_joints_deg": [0.] * 6}
        hardware.control = {}
        hardware.started = False
        hardware.prepare_home = lambda: None
        hardware.read_joints = lambda: (np.ones(6), time.perf_counter())
        stops = []
        hardware.robot = SimpleNamespace(stop=lambda: stops.append("stop"), _robot=SimpleNamespace(
            rm_get_collision_stage=lambda: (0, 3),
            rm_get_self_collision_enable=lambda: (0, True),
            rm_movej=lambda *_args: -2))
        with self.assertRaisesRegex(RuntimeError, "command failed"):
            hardware.home(threading.Event())
        hardware.stop()
        self.assertEqual(stops, ["stop"])

    def test_startup_opens_gripper_with_bounded_commands_and_feedback(self):
        hardware = object.__new__(backend.ArmHardware)
        hardware.arm = {"robot_gripper_open": 1000}
        hardware.control = {"gripper_speed_per_s": 500., "gripper_hz": 10.}
        actual = [0.]
        calls = []

        def send(value):
            calls.append(value)
            actual[0] = float(value)

        hardware.robot = SimpleNamespace(command_gripper_position=send)
        hardware.read_gripper = lambda: (actual[0], time.perf_counter())
        stop = SimpleNamespace(is_set=lambda: False, wait=lambda _seconds: None)
        hardware.open_gripper(stop)
        self.assertEqual(calls[0], 50)
        self.assertEqual(actual[0], 1000.)
        self.assertLessEqual(max(np.diff([0, *calls])), 50)
        self.assertTrue(hardware.started and hardware.gripper_started)


class DatasetTests(unittest.TestCase):
    def test_sdk_wait_timeout_does_not_permanently_kill_camera_polling(self):
        frames = []
        capture = SimpleNamespace(add_camera_frame=lambda *args: frames.append(args))
        cameras = collector.Cameras({"view": "serial"}, capture, 0)
        waits = []
        frame = SimpleNamespace(get_data=lambda: np.zeros((1, 1, 3), dtype=np.uint8))

        def wait(timeout):
            waits.append(timeout)
            if len(waits) == 2:
                raise RuntimeError("Frame didn't arrive within 1000")
            if len(waits) == 3:
                cameras.stop.set()
            return SimpleNamespace(get_color_frame=lambda: frame)

        cameras._poll("view", SimpleNamespace(wait_for_frames=wait))
        self.assertEqual(waits, [5000, 1000, 1000])
        self.assertEqual(len(frames), 2)
        self.assertIsNone(cameras.error)
        self.assertIn("view", cameras.latest)

    def test_camera_recovery_stops_after_three_failed_reopens(self):
        previous = SimpleNamespace(close=lambda: None)
        stop = SimpleNamespace(is_set=lambda: False, wait=lambda _seconds: False)
        with patch.object(collector, "Cameras") as camera_class, patch("builtins.print"):
            camera_class.return_value.connect.side_effect = collector.CameraStreamError("unplugged")
            with self.assertRaisesRegex(collector.CameraStreamError, "unplugged"):
                collector.recover_cameras(previous, settings(), None, stop)
        self.assertEqual(camera_class.call_count, 3)
        self.assertEqual(camera_class.return_value.close.call_count, 3)

    def test_memory_exhaustion_is_not_treated_as_camera_transport_failure(self):
        cameras = collector.Cameras({"camera": "serial"}, None, 0)
        cameras.error = "budget exceeded"
        cameras.failure = collector.CaptureBudgetExceeded("budget exceeded")
        with self.assertRaises(collector.CaptureBudgetExceeded):
            cameras.check()

    def test_camera_stale_error_identifies_missing_and_stalled_devices(self):
        cameras = collector.Cameras({"missing": "s1", "stalled": "s2", "healthy": "s3"}, None, 0)
        cameras.latest = {"stalled": 98., "healthy": 99.9}
        with patch.object(collector.time, "perf_counter", return_value=100.):
            with self.assertRaises(RuntimeError) as result:
                cameras.check()
        message = str(result.exception)
        self.assertIn("missing (serial=s1, no frames)", message)
        self.assertIn("stalled (serial=s2, last frame 2.00s ago)", message)
        self.assertNotIn("healthy", message)

    def test_camera_stream_failure_blocks_arm_preflight(self):
        raw = settings()
        raw["cameras"] = {"close": "test-camera"}
        raw["recording"]["camera_fps"] = 15
        device = SimpleNamespace(get_info=lambda _key: "test-camera")
        sdk = SimpleNamespace(camera_info=SimpleNamespace(serial_number=0),
                              context=lambda: SimpleNamespace(query_devices=lambda: [device]))
        with patch.dict(sys.modules, {"pyrealsense2": sdk}), patch.object(
            collector, "Cameras"
        ) as camera_class, patch.object(
            collector.mp, "get_context", side_effect=AssertionError("arm process must not start")
        ):
            camera_class.return_value.connect.side_effect = RuntimeError("frame timeout")
            report = collector.hardware_preflight(raw)
        self.assertFalse(report["ready"])
        self.assertFalse(report["hardware_connected"])
        self.assertEqual(report["arms"], {})
        self.assertIn("frame timeout", report["errors"][0])
        self.assertEqual(camera_class.call_args.kwargs["fps"], 15)
        camera_class.return_value.close.assert_called_once()

    def test_no_camera_features_have_no_empty_or_image_columns(self):
        raw = settings()
        raw["cameras"] = {}
        features = collector.dataset_features(raw)
        self.assertNotIn("observation.camera_time", features)
        self.assertFalse(any(value["dtype"] == "video" for value in features.values()))
        self.assertEqual(features["action"]["shape"], (14,))

    def test_no_camera_mode_does_not_import_camera_sdk(self):
        cameras = collector.Cameras({}, None, 1024)
        with patch.dict(sys.modules, {"pyrealsense2": None}):
            cameras.connect()
            cameras.check()
            cameras.close()

    def test_no_camera_cli_is_offline_and_separates_dataset(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            collector, "configure_imports", side_effect=AssertionError("hardware imported")
        ), patch("builtins.print") as output:
            collector.main(["--no-cameras", "--root", str(Path(tmp) / "dataset")])
        report = json.loads(output.call_args.args[0])
        self.assertEqual(report["settings"]["cameras"], {})
        self.assertTrue(report["settings"]["recording"]["repo_id"].endswith("-no-cameras"))
        self.assertEqual(report["sampling_clock"], "fixed_fps_dual_command_clock")

    def test_no_camera_flag_accepts_empty_camera_configuration(self):
        config = ROOT / "config/data_collection/rm65-dual-uarm-session.toml"
        raw = collector.load_settings(config, no_cameras=True)
        self.assertEqual(raw["cameras"], {})
        with self.assertRaisesRegex(ValueError, "camera"):
            collector.load_settings(config)

    def test_leader_probe_never_constructs_robot_sdk(self):
        from uarm_rm65 import teleop

        readers = []

        class Reader:
            def __init__(self, config):
                self.config = config
                self.closed = False
                readers.append(self)

            def connect(self):
                pass

            def read(self):
                return np.arange(6), 1200

            def check_health(self):
                pass

            def _read_byte(self, motor_id, address, name):
                return 73

            def close(self):
                self.closed = True

        with patch.object(teleop, "UArmReader", Reader), \
             patch.object(teleop, "RM65Client", side_effect=AssertionError("SDK constructed")), \
             patch.object(collector, "claim", lambda *_: None), patch.object(collector.time, "sleep"):
            report = collector.leaders_preflight(settings())
        self.assertTrue(report["ready"])
        self.assertEqual(len(readers), 2)
        self.assertTrue(all(reader.closed for reader in readers))
        self.assertEqual(report["arms"]["right"]["latest_ticks"][-1], 1200)

    def test_default_cli_is_offline_and_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            with patch.object(collector, "configure_imports", side_effect=AssertionError("hardware imported")):
                with patch("builtins.print"):
                    result = collector.main(["--root", str(root)])
            self.assertEqual(result, 0)
            self.assertFalse(root.exists())

    def test_existing_output_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "exists"):
                collector.validate_output(Path(tmp), settings(), False)

    def test_resume_contract_checks_and_json_shapes(self):
        raw = settings()
        raw["control"].update(gripper_mapping="binary", gripper_open_threshold=.3)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "meta").mkdir()
            manifest = root / "meta" / collector.MANIFEST
            manifest.write_text(json.dumps(collector.contract(raw)))
            features = collector.dataset_features(raw)
            for value in features.values():
                if value["dtype"] == "video":
                    value["video_info"] = {"video.codec": "h264"}
            (root / "meta/info.json").write_text(json.dumps({
                "codebase_version": "v3.0", "robot_type": "rm65_dual_follower",
                "fps": 15, "total_episodes": 1, "features": features}))
            collector.validate_output(root, raw, True)
            raw["control"]["gripper_open_threshold"] = .5
            collector.validate_output(root, raw, True)
            raw["control"].update(trajectory_smoothing=True, max_velocity_deg_s=[50.]*6,
                                  max_acceleration_deg_s2=[200.]*6, max_jerk_deg_s3=[2000.]*6)
            raw["control"]["max_step_deg"] = 1.25
            raw["control"]["tracking_error_deg"] = 12.0
            raw["control"]["j3_limit_margin_deg"] = 1.0
            collector.validate_output(root, raw, True)
            self.assertEqual(json.loads(manifest.read_text())["settings"]["control"]["gripper_open_threshold"], .3)
            raw["right"]["joint_signs"][0] = 1
            with self.assertRaisesRegex(ValueError, "contract"):
                collector.validate_output(root, raw, True)

    def test_alignment_rejection_writes_nothing(self):
        calls = []
        validated = threading.Event()
        dataset = SimpleNamespace(add_frame=lambda frame: calls.append("add"),
                                  save_episode=lambda: calls.append("save"))
        with patch.object(collector, "align_capture", side_effect=collector.AlignmentRejected("bad timestamps")):
            with self.assertRaises(collector.AlignmentRejected):
                collector.save_capture(None, dataset, settings(), validated=validated)
        self.assertEqual(calls, [])
        self.assertFalse(validated.is_set())

    def test_video_or_disk_failure_is_not_alignment_rejection(self):
        from dataclasses import make_dataclass
        Report = make_dataclass("Report", [("accepted", int)])
        frame = SimpleNamespace(
            action=SimpleNamespace(value=SimpleNamespace(
                action={"values": np.zeros(14)},
                observation={"values": np.ones(14), "sample_time": np.zeros(6)})),
            master=SimpleNamespace(timestamp_s=1., value=np.zeros((1, 1, 3))),
            follower=SimpleNamespace(timestamp_s=1., value=np.zeros((1, 1, 3))),
            additional_cameras={})
        result = SimpleNamespace(frames=[frame], report=Report(1))
        calls = []

        def fail(_frame):
            raise ValueError("disk/encoder failure")

        dataset = SimpleNamespace(add_frame=fail, clear_episode_buffer=lambda: calls.append("clear"))
        with patch.object(collector, "align_capture", return_value=result):
            with self.assertRaisesRegex(ValueError, "disk/encoder") as error:
                collector.save_capture(None, dataset, settings())
        self.assertNotIsInstance(error.exception, collector.AlignmentRejected)
        self.assertEqual(calls, ["clear"])


class ProcessCameraTests(unittest.TestCase):
    def test_unbound_uvc_interface_fails_without_calling_the_sdk(self):
        from scripts.rm65_camera_process import check_usb_video_bindings
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            device = root / "2-4.1.3"
            interface = device / "2-4.1.3:1.3"
            interface.mkdir(parents=True)
            (device / "idVendor").write_text("8086\n")
            (device / "idProduct").write_text("0b3a\n")
            (interface / "bInterfaceClass").write_text("0e\n")
            (interface / "bInterfaceSubClass").write_text("01\n")
            with self.assertRaisesRegex(collector.CameraStreamError, "2-4.1.3.*no driver"):
                check_usb_video_bindings(root)
            (interface / "driver").symlink_to(root, target_is_directory=True)
            check_usb_video_bindings(root)

    def test_missing_configured_serial_is_rejected_before_opening_any_stream(self):
        from scripts.rm65_camera_process import ProcessCameras
        camera = ProcessCameras.__new__(ProcessCameras)
        camera.serials = {"wrist": "old_serial"}
        device = SimpleNamespace(get_info=lambda _: "new_serial")
        sdk = SimpleNamespace(camera_info=SimpleNamespace(serial_number=0),
                              context=lambda: SimpleNamespace(query_devices=lambda: [device]))
        with patch.dict(sys.modules, {"pyrealsense2": sdk}), \
                patch("scripts.rm65_camera_process.check_usb_video_bindings"):
            with self.assertRaisesRegex(collector.CameraStreamError, "old_serial.*new_serial"):
                camera.connect()

    def make_camera(self, *, head, cursor, recording=True):
        from scripts.rm65_camera_process import ProcessCameras, SLOTS
        camera = ProcessCameras.__new__(ProcessCameras)
        camera.serials = {"view": "serial"}
        camera.latest = {}
        camera.recording = recording
        camera.active_bytes = 0
        camera.max_bytes = 1024
        received = []
        camera.capture = SimpleNamespace(add_camera_frame=lambda *args: received.append(args))
        camera.channels = {"view": {
            "head": SimpleNamespace(value=head), "cursor": cursor, "lock": threading.Lock(),
            "stamps": np.arange(SLOTS, dtype=float),
            "frames": np.arange(SLOTS, dtype=np.uint8).reshape(SLOTS, 1, 1, 1)}}
        return camera, received

    def test_recording_drains_every_frame_once_and_copies_ring_storage(self):
        camera, received = self.make_camera(head=4, cursor=1)
        camera._drain()
        self.assertEqual([item[1] for item in received], [1., 2., 3.])
        camera.channels["view"]["frames"][:] = 99
        self.assertEqual([item[2].item() for item in received], [1, 2, 3])
        camera._drain()
        self.assertEqual(len(received), 3)

    def test_idle_skips_old_frames_without_overrun_or_copying(self):
        camera, received = self.make_camera(head=100, cursor=0, recording=False)
        camera._drain()
        self.assertFalse(received)
        self.assertEqual(camera.channels["view"]["cursor"], 100)
        self.assertEqual(camera.latest["view"], 3.)

    def test_recording_overrun_fails_instead_of_silently_losing_video(self):
        camera, _ = self.make_camera(head=10, cursor=1)
        with self.assertRaisesRegex(collector.CameraStreamError, "overrun"):
            camera._drain()

    def test_budget_failure_is_not_a_reconnectable_transport_error(self):
        camera, _ = self.make_camera(head=3, cursor=0)
        camera.max_bytes = 2
        with self.assertRaises(collector.CaptureBudgetExceeded):
            camera._drain()

    def test_end_after_budget_failure_still_ends_recording(self):
        camera, _ = self.make_camera(head=3, cursor=0)
        camera.max_bytes = 2
        ended = []
        camera.capture.end = lambda: ended.append(True)
        with self.assertRaises(collector.CaptureBudgetExceeded):
            camera._drain()
        camera.end()
        self.assertFalse(camera.recording)
        self.assertEqual(ended, [True])

    def test_save_and_delete_keep_independent_camera_workers_connected(self):
        cameras = SimpleNamespace(independent_io=True, close=lambda: self.fail("camera closed during E/I"))
        capture = SimpleNamespace(begin=lambda names: None, end=lambda: None)
        with patch.object(collector, "save_capture", return_value={"accepted": 12}):
            self.assertEqual(collector.save_with_camera_pause(cameras, capture, None, settings()), {"accepted": 12})
        with patch.object(collector, "delete_last_capture", return_value="deleted"):
            self.assertEqual(collector.delete_with_camera_pause(cameras, None, settings(), None), "deleted")


class AsyncEpisodeSaveTests(unittest.TestCase):
    def test_detached_unique_images_are_released_in_small_batches(self):
        from scripts.ur10_aligned_recorder import EpisodeCaptureBuffer
        import weakref
        capture = EpisodeCaptureBuffer()
        capture.begin(['ego'])
        references = []
        for i in range(40):
            image = np.zeros((32, 32, 3), dtype=np.uint8)
            references.append(weakref.ref(image))
            capture.add_camera_frame('ego', i, image)
        del image
        capture.end()
        alive_at_yield = []
        with patch.object(collector.time, 'sleep', side_effect=lambda _: alive_at_yield.append(
                sum(ref() is not None for ref in references))):
            collector.release_detached_capture(capture, ['ego'])
        self.assertEqual(alive_at_yield, [32, 24, 16, 8, 0])
        self.assertEqual(capture.counts(), ({'ego': 0}, 0))

    def test_independent_validation_bounded_queue_and_ordered_writes(self):
        from concurrent.futures import ThreadPoolExecutor
        release = threading.Event()
        entered = threading.Event()
        writes = []
        first = SimpleNamespace(name="first", begin=lambda _: None, end=lambda: None, snapshot=lambda: ({}, []))
        second = SimpleNamespace(name="second", begin=lambda _: None, end=lambda: None, snapshot=lambda: ({}, []))

        def write(result, *_):
            if result == "first":
                entered.set()
                if not release.wait(3):
                    raise AssertionError("encoder was never released")
            writes.append(result)
            return {"accepted": 1}

        with ThreadPoolExecutor(max_workers=1) as executor, \
                patch.object(collector, "align_capture", side_effect=lambda c, _: c.name), \
                patch.object(collector, "save_aligned_capture", side_effect=write):
            queue_ = collector.AsyncEpisodeSaves(executor)
            try:
                one = queue_.submit(first, None, settings())
                self.assertTrue(entered.wait(2))
                self.assertFalse(one.future.done())
                self.assertFalse(queue_.can_start(), "S must wait until validation has requested home")
                one.home_requested = True
                self.assertTrue(queue_.can_start())
                two = queue_.submit(second, None, settings())
                self.assertTrue(two.validation_done.wait(2), "validation must not wait for the first encoder")
                self.assertTrue(two.accepted)
                self.assertFalse(queue_.can_start(), "two outstanding episodes fill the queue")
                with self.assertRaisesRegex(RuntimeError, "full"):
                    queue_.submit(second, None, settings())
                release.set()
                one.future.result(timeout=2)
                two.future.result(timeout=2)
                self.assertEqual(writes, ["first", "second"])
            finally:
                release.set()
                queue_.close()

    def test_failed_writer_prevents_later_dataset_writes(self):
        from concurrent.futures import ThreadPoolExecutor
        buffers = [SimpleNamespace(name=name, begin=lambda _: None, end=lambda: None, snapshot=lambda: ({}, []))
                   for name in ("first", "second")]
        with ThreadPoolExecutor(max_workers=1) as executor, \
                patch.object(collector, "align_capture", side_effect=lambda c, _: c.name), \
                patch.object(collector, "save_aligned_capture", side_effect=OSError("disk full")) as write:
            queue_ = collector.AsyncEpisodeSaves(executor)
            try:
                one = queue_.submit(buffers[0], None, settings())
                two = queue_.submit(buffers[1], None, settings())
                with self.assertRaisesRegex(OSError, "disk full"):
                    one.future.result(timeout=2)
                with self.assertRaisesRegex(RuntimeError, "previous background save failed"):
                    two.future.result(timeout=2)
                self.assertEqual(write.call_count, 1)
                self.assertFalse(queue_.can_start())
            finally:
                queue_.close()

    def test_rejected_alignment_is_archived_without_poisoning_next_save(self):
        from concurrent.futures import ThreadPoolExecutor
        bad = SimpleNamespace(begin=lambda _: None, end=lambda: None, snapshot=lambda: ({}, []))
        good = SimpleNamespace(begin=lambda _: None, end=lambda: None, snapshot=lambda: ({}, []))
        with ThreadPoolExecutor(max_workers=1) as executor, \
                patch.object(collector, "align_capture", side_effect=[collector.AlignmentRejected("bad clock"), "good"]), \
                patch.object(collector, "preserve_unaligned_capture", return_value="archive") as archive, \
                patch.object(collector, "save_aligned_capture", return_value={"accepted": 1}) as write:
            queue_ = collector.AsyncEpisodeSaves(executor)
            try:
                one = queue_.submit(bad, None, settings())
                two = queue_.submit(good, None, settings())
                with self.assertRaisesRegex(collector.AlignmentRejected, "archive"):
                    one.future.result(timeout=2)
                self.assertEqual(two.future.result(timeout=2), {"accepted": 1})
                self.assertFalse(one.accepted)
                self.assertTrue(two.accepted)
                archive.assert_called_once()
                write.assert_called_once()
                self.assertFalse(queue_.failed.is_set())
            finally:
                queue_.close()


class WorkflowTests(unittest.TestCase):
    """Exercise the real collector loop and real arm workers with fake I/O."""

    def test_start_save_and_coordinated_exit(self):
        self.run_workflow(False)

    def test_background_feedback_collection_can_save_and_reanchor(self):
        self.run_workflow(True, auto_reset=True, repeat=True, background_joint_feedback=True)

    def test_premature_save_keeps_recording_until_a_second_save_press(self):
        self.run_workflow(False, early_save=True)

    def test_standalone_smooth_teleop_reanchors_twice_without_dataset_writer(self):
        self.run_workflow(False, repeat=True, teleop_only=True)

    def test_resume_stops_at_cumulative_target_and_displays_total(self):
        self.run_workflow(False, existing_episodes=5)

    def test_validated_episode_homes_before_video_save_finishes(self):
        self.run_workflow(True, auto_reset=True, slow_save=True)

    def test_second_episode_records_and_ends_while_first_video_save_is_blocked(self):
        self.run_workflow(True, auto_reset=True, repeat=True, overlap_save=True)

    def test_quit_drains_pending_save_and_pending_target_blocks_extra_start(self):
        self.run_workflow(False, exit_during_save=True)

    def test_background_commit_preserves_camera_error_after_next_recording_faults(self):
        self.run_workflow(False, repeat=True, manual_recovery=True, late_camera_fault=True)

    def test_capture_and_cleanup_fault_still_stop_all_workers(self):
        self.run_workflow(False, capture_budget_fault=True)

    def test_auto_home_prepares_both_and_moves_concurrently(self):
        self.run_workflow(True)

    def test_startup_opens_both_grippers_before_following(self):
        self.run_workflow(True, open_grippers=True)

    def test_second_episode_reanchors_both_arms_after_save(self):
        self.run_workflow(True, open_grippers=True, repeat=True)

    def test_discard_then_start_again_saves_only_second_episode(self):
        self.run_workflow(False, discard_first=True)

    def test_episode_end_returns_both_arms_before_exit(self):
        self.run_workflow(True, open_grippers=True, auto_reset=True)

    def test_idle_home_key_returns_both_before_start(self):
        self.run_workflow(True, open_grippers=True, manual_home=True)

    def test_camera_fault_discards_episode_and_requires_new_start_after_recovery(self):
        self.run_workflow(False, camera_fault=True)

    def test_failed_camera_reconnect_keeps_session_alive_until_q(self):
        self.run_workflow(False, camera_fault=True, camera_recovery_fails=True)

    def test_manual_camera_recovery_policy_does_not_automatically_reopen_devices(self):
        self.run_workflow(False, camera_fault=True, camera_recovery_fails=True, manual_recovery=True)

    def test_home_remains_available_after_camera_fault_and_stopped_streams(self):
        self.run_workflow(True, camera_fault=True, camera_recovery_fails=True,
                          manual_recovery=True, home_after_fault=True)

    def test_q_then_s_in_same_key_batch_exits_without_starting_following(self):
        self.run_workflow(False, quit_batch=True)

    def run_workflow(self, auto_home, open_grippers=False, repeat=False, auto_reset=False, manual_home=False,
                     camera_fault=False, camera_recovery_fails=False, quit_batch=False,
                     discard_first=False, manual_recovery=False, home_after_fault=False,
                     capture_budget_fault=False, existing_episodes=0, slow_save=False, overlap_save=False,
                     exit_during_save=False, late_camera_fault=False, teleop_only=False, early_save=False,
                     background_joint_feedback=False):
        from dataclasses import make_dataclass

        raw = settings()
        if teleop_only:
            raw['cameras'] = {}
            raw['control'].update(trajectory_smoothing=True, hz=50., max_step_deg=1.,
                                  max_velocity_deg_s=[50.]*6, max_acceleration_deg_s2=[200.]*6,
                                  max_jerk_deg_s3=[2000.]*6)
        for side in backend.SIDES:
            raw[side]["gripper_calibrated"] = raw[side]["signs_verified"] = True
            if auto_home:
                raw[side]["initial_joints_deg"] = [0.] * 6
        raw["control"]["auto_home"] = auto_home
        raw["control"]["auto_reset_after_episode_end"] = auto_reset
        raw["control"]["open_grippers_on_start"] = open_grippers
        raw["recording"]["camera_auto_reconnect"] = not manual_recovery
        raw["right"]["robot_ip"] = "192.0.2.2"
        raw["control"].update(stale_after_s=1., max_pair_skew_s=.3, max_state_age_s=.5)
        FakeHardware.instances = []
        FakeHardware.fail_connect = FakeHardware.fail_send = False
        FakeHardware.move_ticks = 0
        FakeHardware.prepared = set()
        FakeHardware.home_order = []
        FakeHardware.homing = False
        FakeHardware.opened = []
        constructed_processes = []
        camera_objects = []
        datasets = []
        key_reader = SimpleNamespace(connect=lambda: None, disconnect=lambda: None)
        started = [None]
        key_state = [0]
        home_requested = [False]
        fault_seen = [False]
        recovered = threading.Event()
        blocked_start_sent = [False]
        quit_requested = threading.Event()
        camera_error_shown = threading.Event()
        early_save_actions = [None]

        def poll():
            if not datasets:
                return []
            now = time.perf_counter()
            if started[0] is None:
                started[0] = now
            elapsed = now - started[0]
            if late_camera_fault and fault_seen[0]:
                return ["q"] if datasets[0].meta.total_episodes == 1 else []
            if exit_during_save and key_state[0] == 2:
                if elapsed > .5:
                    quit_requested.set()
                    return ["q"]
                if elapsed > .4 and not blocked_start_sent[0]:
                    blocked_start_sent[0] = True
                    return ["s"]  # Pending first save already reserves the only target slot.
            if quit_batch and elapsed > .12:
                return ["q", "s"]
            if camera_recovery_fails and fault_seen[0]:
                if home_after_fault:
                    if not home_requested[0] and elapsed > .6:
                        home_requested[0] = True
                        return ["h"]
                    return ["q"] if len(FakeHardware.home_order) == 4 else []
                return ["q"] if elapsed > .6 else []
            if camera_fault and fault_seen[0] and key_state[0] == 1:
                self.assertEqual(datasets[0].meta.total_episodes, 0)
                if not recovered.is_set():
                    if not blocked_start_sent[0]:
                        blocked_start_sent[0] = True
                        return ["s"]
                    return []
                self.assertFalse(datasets[0].frames)
                FakeHardware.move_ticks = 2000
                key_state[0] = 3
                return ["s"]
            if manual_home and not home_requested[0]:
                home_requested[0] = True
                return ["h"]
            if manual_home and len(FakeHardware.home_order) < 4:
                return []
            if key_state[0] == 0 and elapsed > .12:
                self.assertTrue(all(not hw.calls for hw in FakeHardware.instances))
                FakeHardware.move_ticks = 1000
                key_state[0] = 1
                return ["s"]
            if key_state[0] == 1 and elapsed > .23 and not camera_fault:
                if early_save:
                    if early_save_actions[0] is None:
                        early_save_actions[0] = len(camera_objects[-1].capture.actions)
                        return ['e']
                    self.assertEqual(datasets[0].meta.total_episodes, 0)
                    if elapsed < .55:
                        return []
                    self.assertGreater(len(camera_objects[-1].capture.actions), early_save_actions[0],
                                       'premature E must keep the same episode recording')
                key_state[0] = 2
                return ["d"] if discard_first else ["e"]
            if (repeat or discard_first) and key_state[0] == 2 and elapsed > .45:
                if overlap_save:
                    self.assertEqual(datasets[0].meta.total_episodes, 0,
                                     "first save must still be blocked when the second S is pressed")
                if discard_first:
                    self.assertFalse(datasets[0].frames)
                    self.assertEqual(datasets[0].meta.total_episodes, 0)
                FakeHardware.move_ticks = 2000
                key_state[0] = 3
                return ["s"]
            if (repeat or camera_fault or discard_first) and key_state[0] == 3 and elapsed > .65:
                key_state[0] = 4
                return ["e"]
            return ["q"] if elapsed > 2 else []
        key_reader.poll = poll

        class ClosableQueue(queue.Queue):
            def close(self):
                pass

        class Process:
            def __init__(self, target, args, kwargs=None):
                self.thread = threading.Thread(target=target, args=args, kwargs=kwargs or {})
                self.exitcode = 0
                self.pid = 123
                constructed_processes.append(self)

            def start(self):
                self.thread.start()

            def join(self, timeout):
                self.thread.join(timeout)

            def is_alive(self):
                return self.thread.is_alive()

            def terminate(self):
                raise AssertionError("normal exit must stop workers cooperatively")

        class Capture:
            def __init__(self):
                self.actions = []

            def begin(self, _names):
                self.actions = []

            def end(self):
                pass

            def add_action(self, stamp, action, observation):
                self.actions.append(SimpleNamespace(timestamp_s=stamp, value=SimpleNamespace(
                    action=action, observation=observation)))

            def counts(self):
                return {}, len(self.actions)

            def snapshot(self):
                return {}, list(self.actions)

        class Cameras:
            independent_io = slow_save or overlap_save or exit_during_save or late_camera_fault
            def __init__(self, _serials, capture, _max_bytes, *, fps=30):
                self.capture = capture
                self.closed = False
                camera_objects.append(self)

            def connect(self):
                pass

            def check(self):
                if late_camera_fault and key_state[0] == 3 and self.capture.actions and not fault_seen[0]:
                    fault_seen[0] = True
                    raise collector.CameraStreamError("injected left wrist disconnection during second episode")
                if capture_budget_fault and self.capture.actions:
                    raise collector.CaptureBudgetExceeded("injected buffer limit")
                if camera_fault and self.capture.actions and not fault_seen[0]:
                    fault_seen[0] = True
                    raise collector.CameraStreamError("injected camera stall")

            def begin(self):
                self.capture.begin([])

            def end(self):
                if capture_budget_fault and self.capture.actions:
                    raise collector.CaptureBudgetExceeded("injected cleanup fault")
                self.capture.end()

            def close(self):
                self.closed = True

        class Dataset:
            def __init__(self, path_or_repo, *, root=None, **kwargs):
                root = root or path_or_repo
                self.meta = SimpleNamespace(total_episodes=existing_episodes)
                self.frames = []
                self.finalized = self.writer_stopped = False
                (root / "meta").mkdir(parents=True, exist_ok=True)
                datasets.append(self)

            def start_image_writer(self, **kwargs):
                pass

            @classmethod
            def create(cls, _repo_id, _fps, _features, **kwargs):
                return cls(kwargs["root"])

            def add_frame(self, frame):
                if teleop_only:
                    raise AssertionError('standalone teleop must never record dataset frames')
                self.frames.append(frame)

            def save_episode(self):
                if teleop_only:
                    raise AssertionError('standalone teleop must never save episodes')
                if late_camera_fault and not camera_error_shown.wait(3):
                    raise AssertionError("camera fault was not detected while save was pending")
                if exit_during_save and not quit_requested.wait(3):
                    raise AssertionError("Q did not remain responsive during background encoding")
                if overlap_save and self.meta.total_episodes == 0:
                    deadline = time.perf_counter() + 3.
                    while key_state[0] < 4 and time.perf_counter() < deadline:
                        time.sleep(.01)
                    if key_state[0] < 4:
                        raise AssertionError("second episode could not finish while first save was blocked")
                if slow_save:
                    deadline = time.perf_counter() + 3.
                    while len(FakeHardware.home_order) < 4 and time.perf_counter() < deadline:
                        time.sleep(.01)
                    # Encoding is still blocked here: homing must already have started.
                    if len(FakeHardware.home_order) != 4:
                        raise AssertionError("homing waited for video encoding to finish")
                self.meta.total_episodes += 1

            def finalize(self):
                self.finalized = True

            def stop_image_writer(self):
                self.writer_stopped = True

        monitor_updates = []
        def update_monitor(**kwargs):
            monitor_updates.append(kwargs)
            if kwargs.get("phase") == "camera_error" and "cameras unavailable" in kwargs.get("last_message", ""):
                camera_error_shown.set()
        monitor = SimpleNamespace(start=lambda: None, stop=lambda: None,
                                  update=update_monitor, update_capture_counts=lambda **kwargs: None)
        modules = {
            "scripts.ur10_aligned_recorder": SimpleNamespace(EpisodeCaptureBuffer=Capture),
            "scripts.ur10_gello_input": SimpleNamespace(make_control_reader=lambda *args: key_reader),
            "scripts.ur10_recording_monitor": SimpleNamespace(RecordingMonitor=lambda **kwargs: monitor),
        }
        context = SimpleNamespace(Event=threading.Event, Queue=ClosableQueue, Process=Process,
                                  Value=lambda _type, value: SimpleNamespace(value=value))
        Report = make_dataclass("Report", [("accepted", int)])

        def align(capture, _raw):
            self.assertIn(key_state[0], (2, 4), "only E may finish an unlimited episode")
            self.assertTrue(capture.actions, "S must record samples before E")
            sample = capture.actions[0]
            camera = SimpleNamespace(timestamp_s=sample.timestamp_s, value=np.zeros((1, 1, 3), dtype=np.uint8))
            frame = SimpleNamespace(action=sample, master=camera, follower=camera, additional_cameras={})
            return SimpleNamespace(frames=[frame], report=Report(1))

        def worker(*args, **kwargs):
            backend.arm_worker(*args, hardware_factory=FakeHardware, **kwargs)

        class FeedbackClient:
            def __init__(self, _config):
                self._robot = self

            def connect(self):
                pass

            def rm_get_current_arm_state(self):
                return 0, {"err": {"err": ["0"], "err_len": 1}, "joint": [0.] * 6}

            def close(self):
                pass

        def recover(previous, _raw, capture, stop):
            self.assertFalse(manual_recovery, "manual policy must not reopen cameras before an S retry")
            previous.close()
            if camera_recovery_fails:
                raise collector.CameraStreamError("persistent injected camera outage")
            if camera_fault and not recovered.is_set():
                # Let the real arm workers observe the cleared following gate.
                time.sleep(.12)
                sends = [len(hw.calls) for hw in FakeHardware.instances]
                time.sleep(.12)
                self.assertEqual(sends, [len(hw.calls) for hw in FakeHardware.instances])
                self.assertFalse(capture.actions, "faulted episode must be discarded")
                recovered.set()
            return Cameras(_raw["cameras"], capture, 1024)

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            # Scale the wall-clock limit for simulated I/O; teleop must still
            # pause immediately even when the real three-second guard is active.
            stack.enter_context(patch.object(collector, 'MIN_EPISODE_SAVE_S',
                                             3. if teleop_only else .25 if early_save else 0.))
            root = Path(tmp) / "dataset"
            episodes = 2 if repeat else 1
            args = SimpleNamespace(root=root, resume=False, controls="keypad", monitor_port=8880, episodes=episodes)
            args.teleop_only = teleop_only
            args.background_joint_feedback = background_joint_feedback
            if background_joint_feedback:
                stack.enter_context(patch("uarm_rm65.teleop.RM65Client", FeedbackClient))
            if existing_episodes:
                (root / "meta").mkdir(parents=True)
                (root / "meta/info.json").write_text(json.dumps({"total_episodes": existing_episodes}))
                args.resume = True
                args.total_episodes = existing_episodes + episodes
                args.episodes = 99  # The cumulative target must override a new-episode quota.
            stack.enter_context(patch.object(FakeHardware, "home_barrier", threading.Barrier(2)))
            stack.enter_context(patch.dict(sys.modules, modules))
            stack.enter_context(patch.object(collector.mp, "get_context", return_value=context))
            stack.enter_context(patch.object(collector, "Cameras", Cameras))
            dataset_loader = stack.enter_context(patch.object(collector, "lerobot_class", return_value=Dataset))
            if teleop_only:
                stack.enter_context(patch.object(collector, 'TeleopSession', Dataset))
            stack.enter_context(patch.object(collector, "claim", lambda *_: None))
            stack.enter_context(patch.object(collector, "check_robot_endpoints", lambda *_: None))
            stack.enter_context(patch.object(collector, "arm_worker", worker))
            stack.enter_context(patch.object(collector, "recover_cameras", recover))
            stack.enter_context(patch.object(collector, "align_capture", align))
            stack.enter_context(patch.object(Path, "exists", return_value=True))
            # The actual output validation was covered separately; only fake device existence here.
            stack.enter_context(patch.object(collector, "validate_output", lambda *_: None))
            stack.enter_context(patch("builtins.print"))
            if capture_budget_fault:
                with self.assertRaisesRegex(collector.CaptureBudgetExceeded, "buffer limit"):
                    collector.collect(raw, args)
                self.assertTrue(all(hw.closed for hw in FakeHardware.instances))
                self.assertTrue(all(not p.is_alive() for p in constructed_processes))
                self.assertTrue(all(c.closed for c in camera_objects))
                self.assertTrue(datasets[0].finalized and datasets[0].writer_stopped)
                return
            result = collector.collect(raw, args)
            session = json.loads(next((root / "meta").glob("rm65_session_*.json")).read_text())
        self.assertEqual(result["saved_episodes"], 0 if camera_recovery_fails or quit_batch or teleop_only else 1 if late_camera_fault else episodes)
        if background_joint_feedback:
            self.assertEqual(session["joint_feedback_mode"], "background")
        if teleop_only:
            dataset_loader.assert_not_called()
            self.assertFalse(datasets[0].frames)
        if late_camera_fault:
            saved_update = next(u for u in monitor_updates if u.get("last_message", "").startswith("episode saved;"))
            self.assertEqual(saved_update["phase"], "camera_error")
            self.assertEqual(len(session["camera_faults"]), 1)
            self.assertTrue(session["camera_faults"][0]["episode_discarded"])
        if exit_during_save:
            self.assertTrue(blocked_start_sent[0])
            self.assertEqual(len(session["episode_anchors"]), 2, "S must not exceed the pending cumulative quota")
            self.assertEqual(datasets[0].meta.total_episodes, 1)
        if existing_episodes:
            self.assertEqual(datasets[0].meta.total_episodes, existing_episodes + episodes)
            self.assertEqual(monitor_updates[0]["saved_episodes_total"], existing_episodes)
            self.assertEqual(monitor_updates[0]["target_total_episodes"], existing_episodes + episodes)
            self.assertTrue(any(u.get("saved_episodes_total") == existing_episodes + episodes
                                for u in monitor_updates))
        generations = 0 if quit_batch else (1 if camera_recovery_fails else episodes + int(camera_fault) + int(discard_first))
        for generation in range(1, generations + 1):
            anchors = [item for item in session["episode_anchors"] if item["epoch"] == generation]
            self.assertEqual({item["side"] for item in anchors}, set(backend.SIDES))
            self.assertTrue(all(item["leader_zero_ticks"] == [1000 + generation * 1000] * 6
                                for item in anchors))
        self.assertEqual(len(FakeHardware.instances), 2)
        if camera_fault:
            if not camera_recovery_fails:
                self.assertTrue(blocked_start_sent[0])
            self.assertEqual(len(session["camera_faults"]), 1)
            self.assertTrue(session["camera_faults"][0]["episode_discarded"])
            self.assertEqual(session["camera_faults"][0]["saved_episodes"], 0)
        self.assertTrue(all(hw.closed for hw in FakeHardware.instances))
        if quit_batch:
            self.assertFalse(any(hw.calls for hw in FakeHardware.instances))
            self.assertEqual(session["episode_anchors"], [])
        else:
            self.assertTrue(all(hw.calls for hw in FakeHardware.instances))
        self.assertTrue(all(not process.is_alive() for process in constructed_processes))
        self.assertTrue(datasets[0].finalized and datasets[0].writer_stopped)
        if camera_recovery_fails or quit_batch or teleop_only:
            self.assertFalse(datasets[0].frames)
        else:
            self.assertEqual(datasets[0].frames[0]["action"].shape, (14,))
            self.assertEqual(datasets[0].frames[0]["observation.state"].shape, (14,))
        if auto_home:
            self.assertCountEqual(FakeHardware.home_order, [
                raw["left"]["leader_port"], raw["right"]["leader_port"]] * (1 + episodes * int(auto_reset) + int(manual_home) + int(home_after_fault)))
        if open_grippers:
            self.assertCountEqual(FakeHardware.opened, [
                raw["left"]["leader_port"], raw["right"]["leader_port"]] * (1 + int(auto_reset) + int(manual_home)))


class MinorJitterTests(unittest.TestCase):
    @staticmethod
    def build(count=588, bad=(100, 400)):
        from scripts.ur10_aligned_recorder import EpisodeCaptureBuffer
        raw = settings()
        raw["cameras"] = {"view0": "s0", "view1": "s1"}
        raw["recording"].update(max_dropped_action_frames=3, max_dropped_action_fraction=.01,
                                max_consecutive_dropped_frames=2)
        capture = EpisodeCaptureBuffer()
        capture.begin(list(raw["cameras"]))
        capture.arm_samples = {side: [] for side in backend.SIDES}
        for i in range(count * 2 - 1):
            for index, name in enumerate(raw["cameras"]):
                capture.add_camera_frame(name, 100 + i / 30,
                                         np.full((8, 8, 3), index * 120, dtype=np.uint8))
        for i in range(count):
            stamp = 100 + i / 15
            grip_time = stamp - (10 if i in bad else .02)
            for side in backend.SIDES:
                capture.arm_samples[side].append({"command_time": stamp, "state_time": stamp - .01,
                    "gripper_time": grip_time, "action": np.full(7, i), "state": np.full(7, i + 100)})
            capture.add_action(stamp + .01, {"values": np.full(14, i)}, {
                "values": np.full(14, i + 100),
                "sample_time": np.array([stamp, stamp - .01, grip_time] * 2)})
        capture.end()
        return raw, capture

    def test_two_invalid_ticks_out_of_588_keep_586_valid_samples(self):
        raw, capture = self.build()
        result = collector.align_capture(capture, raw)
        self.assertEqual(result.report.master_considered, 588)
        self.assertEqual(result.report.accepted, 586)
        self.assertEqual(result.report.dropped_action_lag, 2)
        self.assertTrue(result.report.is_strictly_aligned)
        for frame in result.frames:
            times = frame.action.value.observation["sample_time"]
            self.assertLessEqual(max(abs(times[[0, 3]] - frame.master.timestamp_s)), .03)
            self.assertLessEqual(max(abs(times[[2, 5]] - frame.master.timestamp_s)), .2)

    def test_more_than_three_invalid_ticks_still_rejected(self):
        raw, capture = self.build(bad=(100, 200, 300, 400))
        with self.assertRaises(collector.AlignmentRejected):
            collector.align_capture(capture, raw)

    def test_more_than_one_percent_still_rejected(self):
        raw, capture = self.build(count=100, bad=(20, 70))
        with self.assertRaises(collector.AlignmentRejected):
            collector.align_capture(capture, raw)

    def test_three_consecutive_invalid_ticks_still_rejected(self):
        raw, capture = self.build(bad=(100, 101, 102))
        with self.assertRaisesRegex(collector.AlignmentRejected, "consecutive"):
            collector.align_capture(capture, raw)


class CommandClockTests(unittest.TestCase):
    def test_long_video_with_command_phase_change_selects_valid_neighbor_frames(self):
        from scripts.ur10_aligned_recorder import EpisodeCaptureBuffer
        raw = self.raw()
        raw["cameras"] = {f"view{i}": f"serial{i}" for i in range(4)}
        capture = EpisodeCaptureBuffer()
        capture.begin(list(raw["cameras"]))
        capture.arm_samples = {side: [] for side in backend.SIDES}
        for i in range(1081):
            for camera_index, name in enumerate(raw["cameras"]):
                capture.add_camera_frame(name, 100 + i / 30 + camera_index * .001,
                                         np.full((1, 1, 3), camera_index, dtype=np.uint8))
        for i in range(541):
            left = 100 + i / 15 + .020
            right = 100 + i / 15 + (.034 if i < 10 else 0.)
            for side, stamp in zip(backend.SIDES, (left, right), strict=True):
                capture.arm_samples[side].append({"command_time": stamp, "state_time": stamp - .01,
                    "gripper_time": stamp - .02, "action": np.full(7, i), "state": np.full(7, i + 100)})
            # Emulate parent sampling that misses two out of three publications.
            if i % 3 == 0:
                capture.add_action(max(left, right) + .06, {"values": np.full(14, i)}, {
                    "values": np.full(14, i + 100),
                    "sample_time": np.array([left, left - .01, left - .02,
                                             right, right - .01, right - .02])})
        capture.end()
        result = collector.align_capture(capture, raw)
        self.assertTrue(result.report.is_strictly_aligned)
        self.assertGreaterEqual(result.report.accepted, 530)
        for frame in result.frames:
            times = frame.action.value.observation["sample_time"]
            self.assertLessEqual(max(abs(times[[0, 3]] - frame.master.timestamp_s)), .03)
        self.assertTrue(all(a.master.timestamp_s < b.master.timestamp_s
                            for a, b in zip(result.frames, result.frames[1:])))

    def test_four_camera_save_uses_actual_per_arm_clocks_and_preserves_views(self):
        from scripts.ur10_aligned_recorder import EpisodeCaptureBuffer
        raw = self.raw()
        raw["cameras"] = {f"view{i}": f"serial{i}" for i in range(4)}
        capture = EpisodeCaptureBuffer()
        capture.begin(list(raw["cameras"]))
        for i in range(21):
            for index, name in enumerate(raw["cameras"]):
                capture.add_camera_frame(name, 100 + i / 30 + index * .001,
                                         np.full((2, 2, 3), index, dtype=np.uint8))
        # Parent receipt trails physical command clocks by 60ms.
        samples = self.capture([(100.06 + i * .02, 100 + i * .02, 99.99 + i * .02, i, i + 50)
                                for i in range(36)]).snapshot()[1]
        for sample in samples:
            capture.add_action(sample.timestamp_s, sample.value.action, sample.value.observation)
        capture.end()
        frames = []
        dataset = SimpleNamespace(add_frame=frames.append, save_episode=lambda: None,
                                  clear_episode_buffer=lambda: self.fail("valid episode must save"))
        report = collector.save_capture(capture, dataset, raw)
        self.assertGreater(report["accepted"], 5)
        for frame in frames:
            for index, name in enumerate(raw["cameras"]):
                np.testing.assert_array_equal(frame[f"observation.images.{name}"], index)
            camera_time = frame["observation.camera_time"][0]
            times = frame["observation.sample_time"]
            self.assertLessEqual(max(abs(times[[0, 3]] - camera_time)), .03)
            self.assertNotEqual(frame["action"][0], frame["action"][7])

    def capture(self, samples):
        from scripts.ur10_aligned_recorder import EpisodeCaptureBuffer

        capture = EpisodeCaptureBuffer()
        capture.begin([])
        for received, left, right, left_value, right_value in samples:
            capture.add_action(received, {"values": np.r_[np.full(7, left_value), np.full(7, right_value)]}, {
                "values": np.r_[np.full(7, left_value + 100), np.full(7, right_value + 100)],
                "sample_time": np.array([left, left - .02, left - .08,
                                         right, right - .02, right - .08])})
        capture.end()
        return capture

    def raw(self):
        raw = settings()
        raw["cameras"] = {}
        raw["control"].update(max_state_age_s=.15, max_gripper_age_s=.2)
        return raw

    def test_delayed_receipt_aligns_independent_commands_and_preserves_actual_timestamps(self):
        # Receive time trails the commands by >30ms; the two command streams
        # also arrive in different pairs, so one shared nearest pair is wrong.
        samples = [
            (100.060 + i * .02, 100. + i * .02, 99.990 + i * .02, i, i + 50)
            for i in range(51)]
        result = collector.align_capture(self.capture(samples), self.raw())
        self.assertTrue(result.report.is_strictly_aligned)
        self.assertGreaterEqual(len(result.frames), 14)
        for frame in result.frames:
            sample = frame.action.value
            times = sample.observation["sample_time"]
            self.assertLessEqual(max(abs(times[[0, 3]] - frame.master.timestamp_s)), .03)
            left_i = round((times[0] - 100.) / .02)
            right_i = round((times[3] - 99.990) / .02)
            np.testing.assert_array_equal(sample.action["values"][:7], [left_i] * 7)
            np.testing.assert_array_equal(sample.action["values"][7:], [right_i + 50] * 7)
            np.testing.assert_array_equal(sample.observation["values"][:7], [left_i + 100] * 7)

    def test_large_command_gap_is_still_rejected(self):
        with self.assertRaisesRegex(collector.AlignmentRejected, "alignment"):
            collector.align_capture(self.capture([
                (100.06, 100., 100., 0, 0), (100.26, 100.2, 100.2, 1, 1)]), self.raw())

    def test_stale_actual_feedback_is_still_rejected(self):
        raw = self.raw()
        raw["control"]["max_gripper_age_s"] = .01
        with self.assertRaisesRegex(collector.AlignmentRejected, "feedback"):
            collector.align_capture(self.capture([
                (100.06 + i * .02, 100. + i * .02, 100. + i * .02, i, i)
                for i in range(20)]), raw)

    def test_capture_longer_than_two_minutes_keeps_entire_timeline(self):
        result = collector.align_capture(self.capture([
            (100.06 + i * .02, 100. + i * .02, 100. + i * .02, i, i)
            for i in range(6101)]), self.raw())
        self.assertEqual(result.report.accepted, 1831)
        self.assertAlmostEqual(result.frames[-1].master.timestamp_s - result.frames[0].master.timestamp_s, 122.)


@unittest.skipUnless(os.environ.get("RM65_DATASET_INTEGRATION") == "1",
                     "set RM65_DATASET_INTEGRATION=1 in the server environment")
class RealDatasetTests(unittest.TestCase):
    def test_direct_save_format_matches_png_baseline(self):
        import hashlib
        import pyarrow.parquet as pq
        from scripts.ur10_aligned_recorder import EpisodeCaptureBuffer
        raw = settings()
        raw['cameras'] = dict(ego='1', third_side='2', right_wrist='3', left_wrist='4')
        cls = collector.lerobot_class(raw)
        capture = EpisodeCaptureBuffer()
        capture.begin(list(raw['cameras']))
        image = np.random.default_rng(9).integers(0, 256, (480, 640, 3), dtype=np.uint8)
        for i in range(13):
            for name in raw['cameras']:
                capture.add_camera_frame(name, 100+i/30, image)
        for i in range(21):
            stamp = 100+i/50
            capture.add_action(stamp, {'values': np.full(14, i/100, dtype=np.float32)},
                               {'values': np.zeros(14), 'sample_time': np.full(6, stamp)})
        capture.end()
        with tempfile.TemporaryDirectory(prefix='rm65-format-match-') as tmp:
            roots = [Path(tmp)/'baseline', Path(tmp)/'direct']
            for root, mode in zip(roots, ('1', '0')):
                dataset = cls.create(raw['recording']['repo_id'], 15, collector.dataset_features(raw),
                                     root=root, robot_type='rm65_dual_follower', vcodec='h264',
                                     encoder_threads=2, image_writer_threads=4)
                try:
                    with patch.dict(os.environ, {'RM65_SAVE_PNG_BASELINE': mode}):
                        collector.save_capture(capture, dataset, raw)
                finally:
                    dataset.stop_image_writer()
                    dataset.finalize()
            files = sorted(str(p.relative_to(roots[0])) for p in roots[0].rglob('*') if p.is_file())
            self.assertEqual(files, sorted(str(p.relative_to(roots[1]))
                                         for p in roots[1].rglob('*') if p.is_file()))
            for rel in files:
                a, b = [root/rel for root in roots]
                if rel.endswith('.json'):
                    self.assertEqual(json.loads(a.read_text()), json.loads(b.read_text()), rel)
                elif rel.endswith('.parquet'):
                    old, new = pq.read_table(a), pq.read_table(b)
                    self.assertTrue(old.schema.equals(new.schema, check_metadata=True), rel)
                    self.assertTrue(old.equals(new), rel)
                elif rel.endswith('.mp4'):
                    self.assertEqual(hashlib.sha256(a.read_bytes()).digest(),
                                     hashlib.sha256(b.read_bytes()).digest(), rel)

    def test_direct_encoder_preserves_image_stats_and_rejects_missing_frames(self):
        collector.lerobot_class(settings())
        from scripts.rm65_save_process import DirectVideoEncoder
        from lerobot.datasets.compute_stats import get_feature_stats, sample_indices
        import av
        images = [np.full((38, 54, 3), i*7, dtype=np.uint8) for i in range(21)]
        with tempfile.TemporaryDirectory() as tmp:
            encoder = DirectVideoEncoder(15, len(images))
            try:
                encoder.start_episode(['ego'], Path(tmp))
                for image in images:
                    encoder.feed_frame('ego', image)
                path, stats = encoder.finish_episode()['ego']
                selected = np.stack([images[i].transpose(2, 0, 1) for i in sample_indices(len(images))])
                expected = get_feature_stats(selected, axis=(0, 2, 3), keepdims=True)
                for key in expected:
                    np.testing.assert_allclose(stats[key], expected[key])
                with av.open(str(path)) as video:
                    self.assertEqual(sum(1 for _ in video.decode(video=0)), len(images))
            finally:
                encoder.close()
            encoder = DirectVideoEncoder(15, 2)
            try:
                encoder.start_episode(['ego'], Path(tmp))
                encoder.feed_frame('ego', np.zeros((38, 54, 3), dtype=np.uint8))
                with self.assertRaisesRegex(RuntimeError, 'count mismatch'):
                    encoder.finish_episode()
            finally:
                encoder.close()
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_async_two_episodes_keep_real_four_view_videos_and_actions_separate(self):
        from concurrent.futures import ThreadPoolExecutor
        import av
        import pyarrow.parquet as pq
        from scripts.ur10_aligned_recorder import EpisodeCaptureBuffer
        raw = settings()
        raw["cameras"] = dict(ego="1", third_side="2", right_wrist="3", left_wrist="4")
        cls = collector.lerobot_class(raw)
        captures = []
        for episode, color in enumerate((50, 180)):
            capture = EpisodeCaptureBuffer()
            capture.begin(list(raw["cameras"]))
            for i in range(13):
                for name in raw["cameras"]:
                    capture.add_camera_frame(name, 100 + episode + i / 30,
                                             np.full((480, 640, 3), color, dtype=np.uint8))
            for i in range(21):
                stamp = 100 + episode + i / 50
                capture.add_action(stamp, {"values": np.full(14, (episode + 1) / 10, dtype=np.float32)},
                                   {"values": np.zeros(14), "sample_time": np.full(6, stamp)})
            capture.end()
            captures.append(capture)
        live = EpisodeCaptureBuffer()
        live.begin(list(raw["cameras"]))
        live.add_action(200., {"values": np.ones(14)}, {"values": np.ones(14)})
        with tempfile.TemporaryDirectory(prefix="rm65-async-four-view-") as tmp:
            root = Path(tmp) / "dataset"
            dataset = cls.create(raw["recording"]["repo_id"], 15, collector.dataset_features(raw),
                                 root=root, robot_type="rm65_dual_follower", vcodec="h264",
                                 encoder_threads=2, image_writer_threads=4)
            try:
                with patch.object(cls, 'add_frame', side_effect=AssertionError(
                        'image writes must run in the save child')), ThreadPoolExecutor(max_workers=1) as writer:
                    queue_ = collector.AsyncEpisodeSaves(writer)
                    try:
                        jobs = [queue_.submit(capture, dataset, raw) for capture in captures]
                        self.assertEqual([job.future.result(timeout=30)["accepted"] for job in jobs], [7, 7])
                    finally:
                        queue_.close()
            finally:
                dataset.finalize()
                dataset.stop_image_writer()
            self.assertEqual(live.counts()[1], 1, "background cleanup must not reset the next episode")
            self.assertEqual(dataset.meta.total_episodes, 2)
            self.assertNotEqual(dataset._rm65_last_save_pid, os.getpid(),
                                "LeRobot Map/statistics/encoding must run outside the collector process")
            data = [row for p in (root / "data").rglob("*.parquet")
                    for row in pq.read_table(p, columns=["episode_index", "action"]).to_pylist()]
            self.assertEqual(len(data), 14)
            for row in data:
                np.testing.assert_allclose(row["action"], (row["episode_index"] + 1) / 10)
            for view in raw["cameras"]:
                means = []
                for p in sorted((root / "videos" / f"observation.images.{view}").rglob("*.mp4")):
                    with av.open(str(p)) as video:
                        means.extend(float(frame.to_ndarray(format="rgb24").mean()) for frame in video.decode(video=0))
                self.assertEqual(len(means), 14)
                np.testing.assert_allclose(means[:7], 50, atol=5)
                np.testing.assert_allclose(means[7:], 180, atol=5)

    def test_rejected_recording_retains_all_source_frames_and_timestamps(self):
        import av
        raw, capture = MinorJitterTests.build(count=10, bad=(3, 4, 5))
        with tempfile.TemporaryDirectory() as tmp:
            dataset = SimpleNamespace(root=Path(tmp))
            with self.assertRaisesRegex(collector.AlignmentRejected, "full unaligned backup"):
                collector.save_with_camera_pause(SimpleNamespace(close=lambda: None), capture, dataset, raw)
            manifest_path = next(Path(tmp).rglob("manifest.json"))
            manifest = json.loads(manifest_path.read_text())
            self.assertEqual(manifest["status"], "complete")
            self.assertFalse(manifest["training_success"])
            self.assertEqual(manifest["video_frames"], {"view0": 19, "view1": 19})
            arrays = np.load(manifest_path.parent / "timestamps-and-actions.npz")
            self.assertEqual(len(arrays["camera_view0_time"]), 19)
            self.assertEqual(len(arrays["left_times"]), 10)
            self.assertAlmostEqual(arrays["left_times"][3, 2], 100 + 3 / 15 - 10)
            for path in manifest_path.parent.glob("*.mp4"):
                with av.open(str(path)) as video:
                    self.assertEqual(sum(1 for _ in video.decode(video=0)), 19)

    def test_no_camera_real_parquet_save_resume_and_bad_timestamps(self):
        raw = settings()
        raw["cameras"] = {}
        cls = collector.lerobot_class(raw)
        from scripts.ur10_aligned_recorder import EpisodeCaptureBuffer

        capture = EpisodeCaptureBuffer()
        capture.begin([])
        for i in range(21):
            stamp = 100 + i / 50
            capture.add_action(
                stamp, {"values": np.full(14, i / 100, dtype=np.float32)},
                {"values": np.full(14, i / 200, dtype=np.float32),
                 "sample_time": np.full(6, stamp, dtype=np.float64)})
        capture.end()
        with tempfile.TemporaryDirectory(prefix="rm65-no-camera-smoke-") as tmp:
            root = Path(tmp) / "dataset"
            dataset = cls.create(raw["recording"]["repo_id"], 15, collector.dataset_features(raw),
                                 root=root, robot_type="rm65_dual_follower", image_writer_threads=0)
            try:
                (root / "meta" / collector.MANIFEST).write_text(json.dumps(collector.contract(raw)))
                self.assertEqual(collector.save_capture(capture, dataset, raw)["accepted"], 7)
            finally:
                dataset.finalize()
                dataset.stop_image_writer()
            collector.validate_output(root, raw, True)
            resumed = cls(raw["recording"]["repo_id"], root=root)
            try:
                self.assertEqual(collector.save_capture(capture, resumed, raw)["accepted"], 7)
            finally:
                resumed.finalize()
                resumed.stop_image_writer()
            collector.validate_output(root, raw, True)
            import pyarrow.parquet as pq
            tables = [pq.read_table(path) for path in (root / "data").rglob("*.parquet")]
            self.assertEqual(sum(table.num_rows for table in tables), 14)
            self.assertNotIn("observation.camera_time", tables[0].column_names)
            self.assertFalse(list(root.rglob("*.mp4")))

        empty = EpisodeCaptureBuffer()
        empty.begin([])
        empty.end()
        with self.assertRaises(collector.AlignmentRejected):
            collector.align_capture(empty, raw)
        bad = EpisodeCaptureBuffer()
        bad.begin([])
        for stamp in (100., 100.2):
            bad.add_action(stamp, {"values": np.zeros(14)}, {
                "values": np.zeros(14), "sample_time": np.full(6, stamp)})
        bad.end()
        with self.assertRaisesRegex(collector.AlignmentRejected, "alignment"):
            collector.align_capture(bad, raw)

    def test_real_alignment_video_save_and_resume_schema(self):
        raw = settings()
        cls = collector.lerobot_class(raw)
        from scripts.ur10_aligned_recorder import EpisodeCaptureBuffer

        capture = EpisodeCaptureBuffer()
        capture.begin(list(raw["cameras"]))
        for i in range(13):
            for camera_index, name in enumerate(raw["cameras"]):
                image = np.zeros((480, 640, 3), dtype=np.uint8)
                image[:, :, camera_index] = i * 15
                capture.add_camera_frame(name, 100 + i / 30 + camera_index * .002, image)
        for i in range(21):
            stamp = 100 + i / 50
            capture.add_action(
                stamp, {"values": np.full(14, i / 100, dtype=np.float32)},
                {"values": np.full(14, i / 200, dtype=np.float32),
                 "sample_time": np.full(6, stamp, dtype=np.float64)})
        capture.end()
        with tempfile.TemporaryDirectory(prefix="rm65-dataset-smoke-") as tmp:
            root = Path(tmp) / "dataset"
            dataset = cls.create(raw["recording"]["repo_id"], 15, collector.dataset_features(raw),
                                 root=root, robot_type="rm65_dual_follower", vcodec="h264",
                                 encoder_threads=2, image_writer_threads=2)
            try:
                (root / "meta" / collector.MANIFEST).write_text(json.dumps(collector.contract(raw)))
                result = collector.save_capture(capture, dataset, raw)
                self.assertEqual(result["accepted"], 7)
            finally:
                dataset.finalize()
                dataset.stop_image_writer()
            collector.validate_output(root, raw, True)
            resumed = cls(raw["recording"]["repo_id"], root=root, vcodec="h264", encoder_threads=2)
            resumed.start_image_writer(num_processes=0, num_threads=2)
            try:
                collector.save_capture(capture, resumed, raw)
            finally:
                resumed.finalize()
                resumed.stop_image_writer()
            collector.validate_output(root, raw, True)
            self.assertEqual(json.loads((root / "meta/info.json").read_text())["total_episodes"], 2)
            import pyarrow.parquet as pq
            tables = [pq.read_table(path) for path in (root / "data").rglob("*.parquet")]
            self.assertEqual(sum(table.num_rows for table in tables), 14)
            self.assertEqual(len(tables[0]["action"][0].as_py()), 14)
            self.assertEqual(len(tables[0]["observation.state"][0].as_py()), 14)
            self.assertNotEqual(tables[0]["action"][1].as_py(), tables[0]["observation.state"][1].as_py())
            self.assertGreaterEqual(len(list((root / "videos").rglob("*.mp4"))), len(raw["cameras"]))
            # Exercise the actual I-key helper, including its backup and reopen,
            # then verify recording can continue into that dataset.
            latest = cls(raw["recording"]["repo_id"], root=root, vcodec="h264", encoder_threads=2)
            updated, previous_count, backup = collector.delete_last_capture(latest, raw, root)
            try:
                self.assertEqual(previous_count, 2)
                self.assertTrue(Path(backup).exists())
                self.assertEqual(updated.meta.total_episodes, 1)
                collector.save_capture(capture, updated, raw)
            finally:
                updated.finalize()
                updated.stop_image_writer()
            self.assertEqual(json.loads((root / "meta/info.json").read_text())["total_episodes"], 2)


if __name__ == "__main__":
    unittest.main()
