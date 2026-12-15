import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from multiprocessing.shared_memory import SharedMemory

from scripts import rm65_save_process as process


class CommitTests(unittest.TestCase):
    def make_dataset(self):
        self.calls = []
        return SimpleNamespace(
            image_writer=object(), root=Path('/tmp/test-rm65-dataset'),
            episode_buffer={'size': 1},
            meta=SimpleNamespace(total_episodes=1, info={'total_episodes': 1}),
            stop_image_writer=lambda: self.calls.append('stop'),
            finalize=lambda: self.calls.append('finalize'),
            clear_episode_buffer=lambda **kwargs: self.calls.append('clear'),
            start_image_writer=lambda **kwargs: self.calls.append('start'),
        )

    def test_commit_normalizes_shapes_and_refreshes_parent_only_after_success(self):
        dataset = self.make_dataset()

        def run(args, **kwargs):
            folder = Path(args[-1])
            (folder/'result.json').write_text(json.dumps({
                'pid': 1234, 'info': {'total_episodes': 2, 'features': {'action': {'shape': [14]}}}}))

        raw = {'paths': {'lerobot_root': '/tmp/lerobot'}, 'cameras': {'ego': '1'}}
        with patch.object(process.subprocess, 'run', side_effect=run):
            process.commit_episode(dataset, raw)
        self.assertEqual(dataset.meta.info['features']['action']['shape'], (14,))
        self.assertEqual(dataset.meta.info['total_episodes'], 2)
        self.assertEqual(dataset._rm65_last_save_pid, 1234)
        self.assertEqual(self.calls, ['stop', 'finalize', 'clear', 'start'])

    def test_child_failure_does_not_advance_saved_count_or_restart_writer(self):
        dataset = self.make_dataset()
        raw = {'paths': {'lerobot_root': '/tmp/lerobot'}, 'cameras': {}}
        with patch.object(process.subprocess, 'run', side_effect=subprocess.CalledProcessError(1, 'worker')):
            with self.assertRaises(subprocess.CalledProcessError):
                process.commit_episode(dataset, raw)
        self.assertEqual(dataset.meta.info['total_episodes'], 1)
        self.assertFalse(hasattr(dataset, '_rm65_process_commits'))
        self.assertEqual(self.calls, ['stop', 'finalize'])


class SharedHandoffTests(unittest.TestCase):
    def test_large_view_handoff_is_chunked_and_preserves_frame_order(self):
        frames = []
        for i in range(6):
            camera = SimpleNamespace(value=np.full((1024, 1024, 3), i, dtype=np.uint8), timestamp_s=float(i))
            sample = SimpleNamespace(action={'values': np.ones(14)},
                observation={'values': np.zeros(14), 'sample_time': np.ones(6)})
            frames.append(SimpleNamespace(master=camera, follower=camera, additional_cameras={},
                                           action=SimpleNamespace(value=sample)))

        def commit(dataset, raw, prepared):
            parts = prepared['views']['ego']
            self.assertEqual([part['shape'][0] for part in parts], [5, 1])
            for part in parts:
                self.assertLessEqual(np.prod(part['shape']), 16*1024**2)
                memory = SharedMemory(name=part['name'])
                try:
                    pixels = np.ndarray(part['shape'], dtype=np.uint8, buffer=memory.buf)
                    for offset in range(len(pixels)):
                        self.assertTrue((pixels[offset] == part['start']+offset).all())
                finally:
                    memory.close()
        with patch.object(process, 'commit_episode', side_effect=commit):
            process.save_aligned_episode(SimpleNamespace(frames=frames), None, {'cameras': {'ego': '1'}})

    def test_images_are_detached_and_shared_memory_is_released_on_success_and_failure(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                source = np.full((4, 6, 3), 57, dtype=np.uint8)
                camera = SimpleNamespace(value=source, timestamp_s=1.)
                sample = SimpleNamespace(action={'values': np.ones(14)},
                    observation={'values': np.zeros(14), 'sample_time': np.ones(6)})
                frame = SimpleNamespace(master=camera, follower=camera,
                    additional_cameras={}, action=SimpleNamespace(value=sample))
                names = []

                def commit(dataset, raw, prepared):
                    self.assertNotIn('episode_buffer', prepared)
                    for descriptor in [part for parts in prepared['views'].values() for part in parts]:
                        names.append(descriptor['name'])
                        memory = SharedMemory(name=descriptor['name'])
                        try:
                            pixels = np.ndarray(descriptor['shape'], dtype=np.uint8, buffer=memory.buf)
                            np.testing.assert_array_equal(pixels[0], source)
                            self.assertFalse(np.shares_memory(pixels, source))
                        finally:
                            memory.close()
                    if fail:
                        raise RuntimeError('save failed')

                with patch.object(process, 'commit_episode', side_effect=commit):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, 'save failed'):
                            process.save_aligned_episode(SimpleNamespace(frames=[frame]), None,
                                                         {'cameras': {'ego': '1', 'wrist': '2'}})
                    else:
                        process.save_aligned_episode(SimpleNamespace(frames=[frame]), None,
                                                     {'cameras': {'ego': '1', 'wrist': '2'}})
                self.assertEqual(len(names), 2)
                for name in names:
                    with self.assertRaises(FileNotFoundError):
                        SharedMemory(name=name)
                self.assertTrue((source == 57).all())


if __name__ == '__main__':
    unittest.main()
