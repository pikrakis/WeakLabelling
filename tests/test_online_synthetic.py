"""Parallel preparation must preserve batch contents, masks and errors."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

from clip_classifier.data import LABELS
from clip_classifier.online_synthetic import OnlineSynthetic


class DeterministicMixer(OnlineSynthetic):
    def __init__(self):
        self.seed = 42
        self.parent_pid = os.getpid()

    def sample(self, epoch, index, audio=True):
        if os.getpid() != self.parent_pid:
            assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
            assert 'tensorflow' not in sys.modules
            from threadpoolctl import threadpool_info
            assert all(pool['num_threads'] == 1 for pool in threadpool_info())
        length = 2 + index % 3
        features = np.full((length, 128), epoch * 100 + index, dtype=np.float32)
        targets = np.zeros((length, len(LABELS)), dtype=np.float32)
        targets[:, index % len(LABELS)] = 1.
        return features, targets


class FailingMixer(DeterministicMixer):
    def sample(self, epoch, index, audio=True):
        raise ValueError('Synthetic render failed')


class OnlinePreparationTest(unittest.TestCase):
    def test_worker_count_preserves_mixed_batches(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            path = root / 'real.wav'
            sf.write(path, np.random.default_rng(42).normal(0, .01, 3200), 16000)
            records = [dict(path=str(path), events=[
                dict(onset=0., offset=.05, label=LABELS[0])])]
            cache = root / 'cache'
            cache.mkdir()
            mixer = DeterministicMixer()
            serial = list(mixer.batches(records, cache, 2., 3., 2, 4, 1, workers=1))
            parallel = list(mixer.batches(records, cache, 2., 3., 2, 4, 1, workers=2))
            self.assertEqual([len(target) for _, target in parallel], [2, 2, 1])
            for (expected, expected_target), (actual, actual_target) in zip(serial, parallel):
                np.testing.assert_array_equal(actual['features'], expected['features'])
                np.testing.assert_array_equal(actual['valid_frames'], expected['valid_frames'])
                np.testing.assert_array_equal(actual_target, expected_target)

    def test_worker_exception_reaches_training(self):
        mixer = FailingMixer()
        with self.assertRaisesRegex(ValueError, 'Synthetic render failed'):
            list(mixer.batches([], None, 0., 1., 2, 3, 0, workers=2))

    def test_empty_pool(self):
        self.assertEqual(list(DeterministicMixer().batches(
            [], None, 0., 1., 2, 0, 0, workers=2)), [])


if __name__ == '__main__':
    unittest.main()
