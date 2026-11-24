import unittest

import numpy as np
import tensorflow as tf

from train_clip_classifier import batch_mean_bce, clip_metrics


class LossTests(unittest.TestCase):
    def test_per_class_confusion_counts_and_metrics(self):
        targets = np.zeros((4, 10))
        probabilities = np.zeros((4, 10))
        targets[:2, 0] = 1
        probabilities[[0, 2], 0] = 0.7
        values = next(iter(clip_metrics(targets, probabilities, 0.6)['classes'].values()))
        self.assertEqual([values[k] for k in ['tp', 'fp', 'fn', 'tn']], [1, 1, 1, 1])
        self.assertEqual([values[k] for k in ['precision', 'recall', 'f1']], [0.5]*3)
        self.assertEqual(values['positive_clips'], 2)
        self.assertEqual(values['predicted_positive_clips'], 2)

    def test_sum_classes_mean_batch_and_gradients(self):
        logits = tf.Variable(tf.zeros((2, 10)))
        targets = tf.zeros((2, 10))
        with tf.GradientTape() as tape:
            loss = batch_mean_bce(targets, logits)
        self.assertAlmostEqual(float(loss), 10 * np.log(2), places=5)
        np.testing.assert_allclose(tape.gradient(loss, logits), np.full((2, 10), 0.25))

    def test_batch_duplication_preserves_mean_but_classes_are_summed(self):
        targets = tf.constant([[1., 0.]])
        logits = tf.constant([[2., -1.]])
        loss = batch_mean_bce(targets, logits)
        self.assertAlmostEqual(float(loss), np.logaddexp(0, -2) + np.logaddexp(0, -1), places=6)
        self.assertAlmostEqual(float(loss), float(batch_mean_bce(
            tf.repeat(targets, 3, axis=0), tf.repeat(logits, 3, axis=0))), places=6)
