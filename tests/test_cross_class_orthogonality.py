import tempfile
import unittest
from pathlib import Path
import numpy as np
import tensorflow as tf
from clip_classifier.model import ClassAttentionPooling, build_models

class CrossClassTests(unittest.TestCase):
    def test_pair_mean_and_gradients(self):
        head = ClassAttentionPooling(2, queries_per_class=2, cross_class_orthogonality_weight=.7)
        head([tf.ones((1, 3, 4)), tf.ones((1, 3), dtype=tf.bool)])
        head.queries.assign([[[1.,0,0,0],[0,1.,0,0]], [[1.,0,0,0],[0,0,1.,0]]])
        self.assertAlmostEqual(float(head.cross_class_orthogonality_penalty()), .25)
        head.queries.assign(tf.random.normal(head.queries.shape, seed=42))
        with tf.GradientTape() as tape:
            penalty = head.weighted_cross_class_penalty()
        gradient = tape.gradient(penalty, head.queries)
        self.assertTrue(np.isfinite(gradient.numpy()).all())
        self.assertGreater(float(tf.norm(gradient)), 0)

    def test_single_queries(self):
        head = ClassAttentionPooling(2, cross_class_orthogonality_weight=1.)
        head([tf.ones((1,3,2)), tf.ones((1,3), dtype=tf.bool)])
        head.queries.assign([[1.,0],[0,1.]])
        self.assertEqual(float(head.cross_class_orthogonality_penalty()), 0.)
        head.queries.assign([[2.,0],[-3.,0]])
        self.assertAlmostEqual(float(head.cross_class_orthogonality_penalty()), 1.)

    def test_serialization(self):
        model, _ = build_models(dimension=8, heads=2, layers=1, speech_head='mlp',
                                cross_class_orthogonality_weight=.4)
        self.assertEqual(model.get_layer('class_attention').classes, 9)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.keras'
            model.save(path)
            restored = tf.keras.models.load_model(path, compile=False)
            self.assertEqual(restored.get_layer('class_attention').cross_class_orthogonality_weight, .4)

    def test_invalid_weight(self):
        for weight in (-1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                ClassAttentionPooling(2, cross_class_orthogonality_weight=weight)
