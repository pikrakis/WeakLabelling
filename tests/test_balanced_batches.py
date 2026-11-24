import unittest
import numpy as np
from clip_classifier.data import BalancedBatchSampler


class BalancedBatchTests(unittest.TestCase):
    def test_actual_multilabel_counts_equal_and_samples_unique(self):
        # Equal anchor quotas would double-count classes 0/1. Actual counts
        # must instead use three joint clips and three class-2 clips per batch.
        targets = [[1, 1, 0]] * 6 + [[0, 0, 1]] * 3
        records = [dict(target=y) for y in targets]
        sampler = BalancedBatchSampler(records, 6)
        first = list(sampler.index_batches(42))
        self.assertEqual(len(first), 2)
        for batch in first:
            self.assertEqual(len(set(batch)), 6)
            np.testing.assert_array_equal(np.asarray(targets)[batch].sum(axis=0), [3, 3, 3])
        for a, b in zip(first, sampler.index_batches(42)):
            np.testing.assert_array_equal(a, b)

    def test_impossible_multilabel_batch_is_rejected(self):
        records = [dict(target=[1, 1, 0])] * 4 + [dict(target=[0, 0, 1])] * 4
        with self.assertRaisesRegex(ValueError, 'Cannot construct exactly balanced'):
            BalancedBatchSampler(records, 3)

    def test_missing_class_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'no positives'):
            BalancedBatchSampler([dict(target=[1, 0])] * 4, 2)
