from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.teleop_ur10_gello import run_teleop


def test_quit_before_start_never_connects_robot():
    robot, teleop, reader = Mock(), Mock(), Mock()
    reader.poll.return_value = ["q"]
    run_teleop(robot, teleop, reader, control_hz=25)
    robot.connect.assert_not_called()
    teleop.connect.assert_not_called()
    teleop.execute_control_sample.assert_not_called()
    reader.disconnect.assert_called()


def test_start_follows_and_quit_stops_without_another_command():
    robot, teleop, reader = Mock(), Mock(), Mock()
    reader.poll.return_value = ["s"]
    motion = SimpleNamespace(quit_requested=False)
    teleop.poll.side_effect = [motion, SimpleNamespace(quit_requested=True)]
    teleop.is_input_ready.return_value = True
    run_teleop(robot, teleop, reader, control_hz=25)
    teleop.execute_control_sample.assert_called_once_with(robot, motion)
    teleop.disconnect.assert_called_once()
    robot.disconnect.assert_called_once()


def test_lost_input_stops_without_sending_motion():
    robot, teleop, reader = Mock(), Mock(), Mock()
    reader.poll.return_value = ["s"]
    teleop.poll.return_value = SimpleNamespace(quit_requested=False)
    teleop.is_input_ready.return_value = False
    with pytest.raises(RuntimeError, match="input unavailable"):
        run_teleop(robot, teleop, reader, control_hz=25)
    teleop.execute_control_sample.assert_not_called()
    teleop.disconnect.assert_called_once()
    robot.disconnect.assert_called_once()
