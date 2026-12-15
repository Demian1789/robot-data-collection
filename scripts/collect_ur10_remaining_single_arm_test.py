"""Validate the remaining spatial and pose tasks against the current collector standard."""

import json
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import collect_ur10_task6 as task6
from scripts import collect_ur10_task7 as task7
from scripts.collect_ur10_task3_test import FourManualCameras
from scripts.collect_ur10_task3_test import images
from scripts.collect_ur10_three_camera_test import fake_encoder
from scripts.collect_ur10_three_camera_test import payload
from scripts.record_replay_ur10_gello_test import SimBackend
from scripts.ur10_async_camera_session import AsyncCameraSession
from scripts.ur10_async_camera_session_test import blocked_writer
from scripts.ur10_async_camera_session_test import wait_until
from scripts.ur10_task6_episode import Task6Store
from scripts.ur10_task7_episode import Task7Store

TOOLS = (task6, task7)


def make_store(tool, root, instruction="I01"):
    args = tool.parse_args(["--root", str(root), "--instruction", instruction])
    contract = tool.collection_contract(args)
    contract["camera_shape"] = [48, 64, 3]
    store_type = Task6Store if tool is task6 else Task7Store
    store = store_type(root, contract)
    store.initialize()
    return store


@pytest.mark.parametrize(
    ("tool", "instruction", "label", "quota", "field", "value"),
    [
        (task6, "I01", "Place the block to the left of the toolbox.", 50, "placement_side", "left"),
        (task6, "I02", "Place the block to the right of the toolbox.", 50, "placement_side", "right"),
        (task6, "I03", "Place the block in front of the toolbox.", 50, "placement_side", "front"),
        (task6, "I04", "Place the block behind the toolbox.", 50, "placement_side", "behind"),
        (task7, "I01", "Place the upright marker in the toolbox.", 100, "marker_pose", "upright"),
        (task7, "I02", "Place the marker that is lying down in the toolbox.", 100, "marker_pose", "lying"),
    ],
)
def test_real_four_view_episodes_preserve_original_labels_and_native_timestamps(
    tmp_path, tool, instruction, label, quota, field, value
):
    import av

    store = make_store(tool, tmp_path, instruction)
    saved = store.save(payload(), images(), 10.0)
    meta = json.loads((saved / "episode.json").read_text())
    trajectory = json.loads((saved / "trajectory.json").read_text())
    task_id = "T06" if tool is task6 else "T07"
    assert meta["task_id"] == trajectory["task_id"] == task_id
    assert meta["instruction_id"] == trajectory["instruction_id"] == task_id + "-" + instruction
    assert meta["task"] == trajectory["task"] == label
    assert (saved / "instruction.txt").read_text().strip() == label
    if tool is task7:
        assert label in (tool.ROOT / "docs/ur10-single-arm-collection.md").read_text()
    assert store.capacity == quota
    assert store.contract[field] == value
    if tool is task7:
        assert store.contract["scene_marker_count"] == 2
    assert {p.name for p in saved.iterdir()} == set(store.files)
    assert meta["review_status"] == "operator_saved_pending_quality_review"
    for name, samples in images().items():
        expected = [sample.timestamp_s - 10.0 for sample in samples]
        with av.open(str(saved / f"{name}.mp4")) as video:
            actual = [float(frame.pts * frame.time_base) for frame in video.decode(video=0)]
        assert actual == pytest.approx(expected, abs=0.002)
        timestamps = json.loads((saved / f"{name}_timestamps.json").read_text())
        assert [frame["t"] for frame in timestamps["frames"]] == pytest.approx(expected)


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("missing", ["third", "side_left", "side_right", "wrist"])
def test_a_missing_view_rejects_the_whole_episode_before_encoding(tmp_path, tool, missing):
    store, views = make_store(tool, tmp_path), images()
    del views[missing]
    encoder = Mock()
    with pytest.raises(ValueError, match=missing):
        store.save(payload(), views, 10.0, encoder=encoder)
    encoder.assert_not_called()
    assert store.count == 0


@pytest.mark.parametrize("tool", TOOLS)
def test_encoding_failure_rolls_back_and_retry_never_duplicates(tmp_path, tool):
    store = make_store(tool, tmp_path)

    def fail(path, *args):
        fake_encoder(path, *args)
        if path.name == "wrist.mp4":
            raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        store.save(payload(), images(), 10.0, encoder=fail)
    assert {p.name for p in tmp_path.iterdir()} == {"collection.json"}
    saved = store.save(payload(), images(), 10.0, encoder=fake_encoder)
    assert store.save(payload(), images(), 10.0, encoder=fail) == saved
    assert store.count == 1


@pytest.mark.parametrize("tool", TOOLS)
def test_resume_keeps_episodes_and_refuses_other_side_pose_or_task(tmp_path, tool):
    store = make_store(tool, tmp_path)
    first = store.save(payload(), images(), 10.0, encoder=fake_encoder)
    original = (first / "trajectory.json").read_bytes()
    resumed = make_store(tool, tmp_path)
    assert resumed.count == 1
    assert resumed.save(payload("second"), images(), 10.0, encoder=fake_encoder).name == "episode_0002"
    with pytest.raises(ValueError, match="differs"):
        make_store(tool, tmp_path, "I02")
    with pytest.raises(ValueError, match="differs"):
        make_store(task7 if tool is task6 else task6, tmp_path)
    assert (first / "trajectory.json").read_bytes() == original


def record_and_submit(session, cameras, clock, value=17):
    session.tick(["s"])
    assert session.phase == "recording"
    for i in range(1, 81):
        clock.return_value = session.started + i * 0.04
        for name in session.store.contract["cameras"]:
            cameras.capture.add_camera_frame(name, clock.return_value, np.full((48, 64, 3), value, dtype=np.uint8))
        session.tick([])
    clock.return_value += 0.04
    session.tick(["e"])


@pytest.mark.parametrize("tool", TOOLS)
def test_default_guard_and_async_save_allow_next_recording_and_quit_drains_queue(tmp_path, monkeypatch, tool):
    store = make_store(tool, tmp_path)
    backend = SimBackend()
    backend.home_stationary.return_value = True
    cameras, clock = FourManualCameras(), Mock(return_value=0.0)
    session = AsyncCameraSession(backend, store, cameras, monotonic=clock)
    started, release = blocked_writer(monkeypatch, store)
    try:
        record_and_submit(session, cameras, clock, 17)
        assert started.wait(1)
        first = session.save_jobs[0]
        assert first.payload["duration_s"] > 3.0
        record_and_submit(session, cameras, clock, 83)
        assert not first.future.done()
        assert backend.follow_count == 160
        assert len(session.save_jobs) == 2
        session.tick(["q"])
        assert session.running
        release.set()
        wait_until(session, lambda: not session.running)
        assert store.count == 2
        assert store.latest()["instruction_id"] == ("T06-I01" if tool is task6 else "T07-I01")
    finally:
        release.set()
        session.close()


@pytest.mark.parametrize(("tool", "quota"), [(task6, 50), (task7, 100)])
def test_last_slot_saves_then_stops_and_full_restart_opens_no_hardware(tmp_path, monkeypatch, tool, quota):
    store = make_store(tool, tmp_path)
    for i in range(quota - 1):
        store.save(payload(str(i)), images(), 10.0, encoder=fake_encoder)
    original = store.save
    monkeypatch.setattr(store, "save", lambda *args: original(*args, encoder=fake_encoder))
    backend = SimBackend()
    backend.home_stationary.return_value = True
    cameras, clock = FourManualCameras(), Mock(return_value=0.0)
    session = AsyncCameraSession(backend, store, cameras, monotonic=clock)
    try:
        record_and_submit(session, cameras, clock)
        wait_until(session, lambda: not session.running)
        assert store.count == quota
    finally:
        session.close()
    with pytest.raises(ValueError, match=f"{quota} episode slots"):
        original(payload("extra"), images(), 10.0, encoder=fake_encoder)
    run = Mock()
    monkeypatch.setattr(tool, "run_collection", run)
    monkeypatch.setattr(tool, "collection_contract", lambda _args: store.contract)
    assert tool.main(["--root", str(tmp_path), "--execute"]) == 0
    run.assert_not_called()


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("instruction", ["I01", "I02"])
def test_check_config_is_read_only_with_independent_roots(tmp_path, monkeypatch, tool, instruction):
    root = tmp_path / "not-created"
    run = Mock()
    monkeypatch.setattr(tool, "run_collection", run)
    assert tool.main(["--root", str(root), "--instruction", instruction, "--check-config"]) == 0
    assert not root.exists()
    run.assert_not_called()
    args = tool.parse_args(["--instruction", instruction])
    prefix = "T06" if tool is task6 else "T07"
    assert (
        args.root
        == tool.ROOT
        / f"captures/ur10-{prefix}-four-cameras/{prefix}-{instruction}-{tool.INSTRUCTIONS[instruction]['name']}"
    )
    assert args.robot_host == "192.168.1.50"
    assert args.camera_fps == 30
    assert args.control_hz == 25
    assert args.max_pending_saves == 2


@pytest.mark.parametrize("tool", TOOLS)
def test_entry_wires_current_async_session_with_requested_queue_capacity(tmp_path, monkeypatch, tool):
    run = Mock(return_value=0)
    monkeypatch.setattr(tool, "run_collection", run)
    assert tool.main(["--root", str(tmp_path), "--instruction", "I02", "--max-pending-saves", "3", "--execute"]) == 0
    factory = run.call_args.kwargs["session_factory"]
    assert factory.func is AsyncCameraSession
    assert factory.keywords == {"max_pending_saves": 3}


def test_t06_recollection_routes_all_directions_away_from_existing_data(tmp_path, monkeypatch):
    old_root = tmp_path / "previous"
    new_root = tmp_path / "recollection"
    monkeypatch.setattr(task6, "DEFAULT_ROOT", old_root)
    monkeypatch.setattr(task6, "RECOLLECTION_ROOT", new_root)
    previous = task6.parse_args(["--instruction", "I01"]).root
    previous.mkdir(parents=True)
    prior_file = previous / "existing-data"
    prior_file.write_text("old batch")
    roots = []
    for instruction in ("I01", "I02", "I03", "I04"):
        args = task6.parse_args(["--instruction", instruction, "--recollect"])
        assert args.root.parent == new_root
        roots.append(args.root)
        assert task6.main(["--instruction", instruction, "--recollect", "--check-config"]) == 0
    assert len(set(roots)) == 4
    assert not new_root.exists()
    assert prior_file.read_text() == "old batch"


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize(
    "argv",
    [
        ["--instruction", "I05"],
        ["--wrist-camera-serial", "243322071744"],
        ["--max-pending-saves", "0"],
        ["--control-hz", "nan"],
    ],
)
def test_invalid_instruction_duplicate_camera_and_invalid_runtime_options_are_rejected(tool, argv):
    with pytest.raises(SystemExit):
        tool.parse_args(argv)
