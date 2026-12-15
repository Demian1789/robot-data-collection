#!/usr/bin/env python3
"""Standalone dual-arm teleoperation; no cameras or training dataset."""
import argparse
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.collect_rm65_dual_uarm import load_settings, main as collect_main
from scripts.rm65_dual_backend import validate_settings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'config/data_collection/rm65-dual-T05-I01-basket-four-cameras.toml')
    parser.add_argument('--check-config', action='store_true', help='offline validation; no hardware connections')
    parser.add_argument('--timing', action='store_true', help='print per-arm timing summaries after pausing or stopping')
    parser.add_argument('--trace-dir', type=Path, help='save per-cycle diagnostic traces to a new directory')
    parser.add_argument('--background-joint-feedback', action='store_true',
                        help='test periodic joint feedback on a separate SDK connection')
    args = parser.parse_args(argv)
    if args.check_config and args.trace_dir is not None:
        parser.error('--trace-dir requires a live teleoperation session')
    raw = load_settings(args.config, no_cameras=True)
    validate_settings(raw, execute=True)
    if args.background_joint_feedback and raw['control'].get('joint_command_mode', 'follow') != 'follow':
        parser.error('--background-joint-feedback requires rm_movej_follow')
    if args.check_config:
        feedback = 'background' if args.background_joint_feedback else 'synchronous'
        print(f"Config OK: {raw['control']['hz']} Hz; smoothing={raw['control'].get('trajectory_smoothing', False)}; "
              f"step <= {raw['control']['max_step_deg']} deg; joint feedback={feedback}; cameras=0; no training-data writer")
        return 0
    home = bool(raw['control'].get('auto_home', False))
    open_grippers = bool(raw['control'].get('open_grippers_on_start', False))
    print(f"Standalone teleoperation: startup homing={'ON' if home else 'OFF'}; "
          f"startup gripper opening={'ON' if open_grippers else 'OFF'}.", flush=True)
    home_key = 'home after pause' if home else 'disabled by config'
    print(f'USB keypad: S=follow, E/D=pause in place, H={home_key}, Q=quit.', flush=True)
    with tempfile.TemporaryDirectory(prefix='rm65-teleop-') as tmp:
        collect_args = ['--config', str(args.config), '--root', str(Path(tmp)/'session'),
                        '--teleop-only', '--controls', 'keypad', '--execute']
        if args.timing:
            collect_args.append('--timing')
        if args.trace_dir is not None:
            collect_args.extend(['--trace-dir', str(args.trace_dir)])
        if args.background_joint_feedback:
            collect_args.append('--background-joint-feedback')
        return collect_main(collect_args)


if __name__ == '__main__':
    raise SystemExit(main())
