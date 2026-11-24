import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tensorflow as tf

from clip_classifier.checkpoint import load_checkpoint, save_checkpoint
from clip_classifier.model import build_models
from train_clip_classifier import batch_mean_bce
from clip_classifier.losses import FrequencyWeightedBCE


class CheckpointTests(unittest.TestCase):
    def test_optimizer_rng_epoch_and_history_restore(self):
        tf.keras.utils.set_random_seed(13)
        model, _ = build_models(features=8, dimension=16, heads=2, layers=1, feedforward=32, dropout=.1,
                                queries_per_class=3,query_aggregation='sum',orthogonality_weight=.1,
                                normalize_queries=True,attention_smoothness_weight=.2,
                                speech_head='mlp',speech_hidden_units=16)
        optimizer=tf.keras.optimizers.Adam(1e-3)
        model.compile(optimizer=optimizer,loss=FrequencyWeightedBCE([2.]*10,[.5]*10))
        inputs={'features':tf.random.normal((2,4,8)), 'valid_frames':tf.ones((2,4),tf.bool)}
        with tf.GradientTape() as tape:
            loss=batch_mean_bce(tf.ones((2,10)),model(inputs,training=True))
        optimizer.apply_gradients(zip(tape.gradient(loss,model.trainable_variables),model.trainable_variables))
        expected_weights=[v.numpy().copy() for v in model.trainable_variables]
        expected_optimizer=[v.numpy().copy() for v in optimizer.variables]
        expected_rng=[v.numpy().copy() for v in model.non_trainable_variables]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            state=dict(completed_epochs=3,best_validation_bce=2.,bad_epochs=2,
                       history=[{'epoch':3}],patience=5,target_epochs=10)
            save_checkpoint(model,root,state)
            (root/'history.jsonl').write_text('uncommitted interrupted epoch\n')
            restored, recovered=load_checkpoint(root)
            self.assertEqual(recovered['bad_epochs'],2)
            self.assertEqual(recovered['completed_epochs'],3)
            self.assertEqual(int(restored.optimizer.iterations.numpy()),1)
            self.assertIsInstance(restored.loss,FrequencyWeightedBCE)
            self.assertEqual(restored.loss.positive_weights,[2.]*10)
            self.assertEqual(restored.loss.negative_weights,[.5]*10)
            self.assertEqual(restored.get_layer('class_attention').query_aggregation,'sum')
            self.assertEqual(restored.get_layer('class_attention').orthogonality_weight,.1)
            self.assertTrue(restored.get_layer('class_attention').normalize_queries)
            self.assertEqual(restored.get_layer('class_attention').attention_smoothness_weight,.2)
            self.assertEqual(restored.get_layer('speech_head').hidden_units,16)
            self.assertEqual(json.loads((root/'history.jsonl').read_text()),{'epoch':3})
            for variable, expected in zip(restored.trainable_variables,expected_weights):
                np.testing.assert_array_equal(variable,expected)
            for variable, expected in zip(restored.optimizer.variables,expected_optimizer):
                np.testing.assert_array_equal(variable,expected)
            for variable, expected in zip(restored.non_trainable_variables,expected_rng):
                np.testing.assert_array_equal(variable,expected)

