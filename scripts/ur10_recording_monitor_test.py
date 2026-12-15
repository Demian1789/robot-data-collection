from __future__ import annotations

import json

from scripts.ur10_recording_monitor import RecordingMonitor
from scripts.ur10_recording_monitor import RecordingStatus
from scripts.ur10_recording_monitor import format_status_line
from scripts.ur10_recording_monitor import render_status_html


def test_format_status_line_shows_episode_progress_and_elapsed_time():
    status = RecordingStatus(
        phase="recording",
        current_episode=34,
        current_task="Pick up the apple and place it into the basket.",
        saved_episodes_total=34,
        saved_episodes_this_run=0,
        target_new_episodes=50,
        target_total_episodes=50,
        episode_elapsed_s=12.3,
        episode_limit_s=60.0,
        camera_counts={"third": 181, "wrist": 180},
        action_count=720,
    )

    line = format_status_line(status)

    assert "recording" in line
    assert "episode=34" in line
    assert "task=Pick up the apple and place it into the basket." in line
    assert "saved=34/50" in line
    assert "remaining=16" in line
    assert "elapsed=12.3/60.0s" in line
    assert "third=181" in line
    assert "actions=720" in line


def test_format_status_line_shows_unlimited_episode_limit():
    status = RecordingStatus(phase="recording", current_episode=35, episode_elapsed_s=12.3, episode_limit_s=None)

    line = format_status_line(status)

    assert "elapsed=12.3/-s" in line


def test_format_status_line_remaining_never_becomes_negative():
    status = RecordingStatus(
        phase="complete",
        saved_episodes_total=51,
        saved_episodes_this_run=2,
        target_new_episodes=2,
        target_total_episodes=50,
    )

    line = format_status_line(status)

    assert "saved=51/50" in line
    assert "remaining=0" in line


def test_render_status_html_embeds_latest_snapshot_as_json():
    status = RecordingStatus(
        phase="waiting",
        current_episode=35,
        current_task="Pick up the persimmon and place it into the basket.",
        saved_episodes_total=35,
    )

    html = render_status_html(status)

    assert "UR10 Recording Monitor" in html
    assert '"phase": "waiting"' in html
    assert "Current Task" in html
    assert '"current_task": "Pick up the persimmon and place it into the basket."' in html
    assert json.dumps(status.to_dict(), sort_keys=True) in html


def test_recording_monitor_tracks_updates_and_stop_without_starting_threads():
    monitor = RecordingMonitor(enabled=False)
    monitor.update(phase="recording", current_episode=1, episode_elapsed_s=3.0)
    monitor.update_capture_counts(camera_counts={"third": 10}, action_count=20)

    snapshot = monitor.snapshot()
    monitor.stop()

    assert snapshot.phase == "recording"
    assert snapshot.current_episode == 1
    assert snapshot.episode_elapsed_s == 3.0
    assert snapshot.camera_counts == {"third": 10}
    assert snapshot.action_count == 20
