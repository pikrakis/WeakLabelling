import tempfile
from pathlib import Path
import unittest
import numpy as np
import tensorflow as tf
from clip_classifier.model import AutoregressiveSED, build_models
from clip_classifier.losses import frame_bce


class AutoregressiveTests(unittest.TestCase):
    def test_teacher_shift_and_free_running(self):
        tf.keras.utils.set_random_seed(12)
        head = AutoregressiveSED(classes=2, hidden_units=4)
        features = tf.ones((1, 4, 3))
        valid = tf.ones((1,4), dtype=tf.bool)
        free = head([features, valid])
        labels = tf.zeros((1,4,2))
        baseline = head.decode(features, valid, targets=labels)
        changed = tf.tensor_scatter_nd_update(labels, [[0,1,0]], [1.])
        altered = head.decode(features, valid, targets=changed)
        # y_1 first influences prediction at frame 2; never its own prediction.
        np.testing.assert_allclose(baseline[:, :2], altered[:, :2])
        self.assertGreater(float(tf.norm(baseline[:,2] - altered[:,2])), 0)
        np.testing.assert_allclose(free[:,0], baseline[:,0])
        self.assertGreater(float(tf.norm(free[:,1:] - baseline[:,1:])), 0)
        # Explicit reference decoding checks predicted-probability feedback.
        state = tf.zeros((1,4))
        previous = tf.zeros((1,2))
        expected = []
        for t in range(4):
            output, states = head.cell(tf.concat([features[:,t], previous], axis=-1), [state])
            state = states[0]
            logits = head.classifier(output)
            expected.append(logits)
            previous = tf.sigmoid(logits)
        np.testing.assert_allclose(free, tf.stack(expected, axis=1), atol=1e-6)

    def test_padding_and_teacher_gradients(self):
        head = AutoregressiveSED(classes=2, hidden_units=4)
        features = tf.Variable(tf.ones((2,4,3)))
        valid = tf.constant([[True,True,False,False],[True,True,True,True]])
        head([features, valid])
        with tf.GradientTape() as tape:
            logits = head.decode(features, valid, targets=tf.zeros((2,4,2)), training=True)
            loss, _ = frame_bce(tf.zeros_like(logits), logits, valid)
        gradients = tape.gradient(loss, [features]+head.trainable_variables)
        self.assertTrue(all(g is not None for g in gradients))
        self.assertTrue(all(np.isfinite(g.numpy()).all() for g in gradients))
        np.testing.assert_array_equal(gradients[0][0,2:], 0)
        np.testing.assert_array_equal(logits[0,2:], 0)

    def test_save_load_and_dynamic_lengths(self):
        model, _ = build_models(dimension=8, heads=2, layers=1, dropout=0,
            sed_head=True, sed_decoder='autoregressive', sed_hidden_units=4,
            masked_feature_head=True)
        inputs = dict(features=tf.ones((1,4,128)), valid_frames=tf.ones((1,4), dtype=tf.bool))
        expected = model(inputs, training=False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'model.keras'
            model.save(path)
            restored = tf.keras.models.load_model(path, compile=False)
            actual = restored(inputs, training=False)
            for first, second in zip(expected, actual):
                np.testing.assert_allclose(first, second, atol=1e-6)
            self.assertEqual(restored(dict(features=tf.ones((2,7,128)),
                valid_frames=tf.ones((2,7), dtype=tf.bool)))[1].shape, (2,7,10))
