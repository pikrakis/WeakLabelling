"""Transformer SED must preserve teacher causality and cached decoding."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings

import numpy as np
import soundfile as sf
import tensorflow as tf

from clip_classifier.losses import frame_bce
from clip_classifier.model import TransformerSED, build_models


class TransformerSEDTests(unittest.TestCase):
    def head(self):
        tf.keras.utils.set_random_seed(42)
        return TransformerSED(classes=2, dimension=8, layers=2, heads=2,
                              feedforward=16, dropout=0.)

    def test_teacher_causality_and_cached_free_running(self):
        head = self.head()
        features = tf.random.normal((2, 5, 6))
        valid = tf.ones((2, 5), tf.bool)
        free = head([features, valid])
        labels = tf.zeros((2, 5, 2))
        baseline = head.decode(features, valid, targets=labels)
        changed = tf.tensor_scatter_nd_update(labels, [[0, 1, 0]], [1.])
        altered = head.decode(features, valid, targets=changed)
        np.testing.assert_allclose(baseline[:, :2], altered[:, :2], atol=1e-6)
        self.assertGreater(float(tf.norm(baseline[0, 2] - altered[0, 2])), 1e-5)
        np.testing.assert_allclose(free[:, 0], baseline[:, 0], atol=1e-5)
        # Recompute full causal prefixes using the generated probabilities.
        labels = tf.zeros_like(free)
        for t in range(5):
            reference = head.decode(features, valid, targets=labels)
            np.testing.assert_allclose(free[:, t], reference[:, t], atol=1e-5)
            mask = tf.one_hot(t, 5)[None, :, None]
            labels += mask * tf.sigmoid(free[:, t:t+1])

    def test_initial_step_avoids_singleton_softmax_warning(self):
        head = TransformerSED(classes=2, dimension=8, layers=1, heads=2,
                              feedforward=16, dropout=.1)
        features = tf.ones((2, 4, 6))
        valid = tf.ones((2, 4), tf.bool)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always')
            head([features, valid], training=False)
            output = head.decode(features, valid, training=True)
        self.assertTrue(np.isfinite(output.numpy()).all())
        self.assertFalse(any('softmax over axis' in str(item.message) for item in captured))

    def test_padding_and_gradients(self):
        head = self.head()
        features = tf.Variable(tf.random.normal((2, 5, 6)))
        valid = tf.constant([[True, True, True, False, False], [True]*5])
        head([features, valid])
        with tf.GradientTape() as tape:
            logits = head.decode(features, valid, targets=tf.zeros((2, 5, 2)), training=True)
            loss, _ = frame_bce(tf.zeros_like(logits), logits, valid)
        gradients = tape.gradient(loss, [features]+head.trainable_variables)
        self.assertTrue(all(g is not None for g in gradients))
        self.assertTrue(all(np.isfinite(g.numpy()).all() for g in gradients))
        np.testing.assert_array_equal(gradients[0][0, 3:], 0.)
        np.testing.assert_array_equal(logits[0, 3:], 0.)
        changed = features.numpy()
        changed[0, 3:] = 1000.
        np.testing.assert_allclose(
            head([features, valid])[0, :3], head([changed, valid])[0, :3], atol=1e-5)

    def test_save_load_and_dynamic_shapes(self):
        model, _ = build_models(
            dimension=8, heads=2, layers=1, dropout=0., sed_head=True,
            sed_decoder='transformer', sed_decoder_dimension=8,
            sed_decoder_layers=1, sed_decoder_heads=2,
            sed_decoder_feedforward=16, sed_decoder_dropout=0.)
        inputs = dict(features=tf.ones((1, 4, 128)), valid_frames=tf.ones((1, 4), tf.bool))
        expected = model(inputs)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/'model.keras'
            model.save(path)
            restored = tf.keras.models.load_model(path, compile=False)
            for before, after in zip(expected, restored(inputs)):
                np.testing.assert_allclose(before, after, atol=1e-5)
            @tf.function(input_signature=[
                tf.TensorSpec((None, None, 128), tf.float32),
                tf.TensorSpec((None, None), tf.bool)])
            def predict(features, valid):
                return restored(dict(features=features, valid_frames=valid))[1]
            self.assertEqual(predict(tf.ones((2, 7, 128)), tf.ones((2, 7), tf.bool)).shape, (2, 7, 10))
            self.assertEqual(predict(tf.ones((1, 3, 128)), tf.ones((1, 3), tf.bool)).shape, (1, 3, 10))

    def test_training_pair_losses_resume_and_prediction(self):
        repository = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name in ('train', 'val'):
                sf.write(root/f'{name}.wav', np.sin(np.arange(4000)*.1)*.1, 16000)
                (root/f'{name}.tsv').write_text(
                    f'filename\tonset\toffset\tevent_label\n{name}.wav\t.024\t.12\tSpeech\n')
            run = root/'run'
            command = [
                sys.executable, 'train_clip_classifier.py', '--sed-only',
                '--include-strong-real', '--strong-real-task', 'sed',
                '--strong-real-audio-dir', str(root), '--strong-real-metadata', str(root/'train.tsv'),
                '--validation-audio-dir', str(root), '--validation-metadata', str(root/'val.tsv'),
                '--sed-head', 'transformer', '--sed-decoder-dimension', '8',
                '--sed-decoder-layers', '1', '--sed-decoder-heads', '2',
                '--sed-decoder-feedforward', '16', '--sed-decoder-dropout', '0',
                '--dimension', '8', '--layers', '1', '--heads', '2', '--feedforward', '16',
                '--dropout', '0', '--attention-distance-bias', '.05',
                '--sed-class-weighting', 'balanced', '--sed-agreement-weight', '.1',
                '--sed-negative-agreement-weight', '.1', '--sed-mixed-pair-weight', '.1',
                '--batch-size', '1', '--epochs', '1', '--output-dir', str(run),
                '--feature-cache-dir', str(root/'cache')]
            env = dict(os.environ, TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1')

            def execute(arguments):
                result = subprocess.run(arguments, cwd=repository, env=env,
                                        capture_output=True, text=True, timeout=180)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)

            execute(command)
            metrics = json.loads((run/'best_metrics.json').read_text())
            self.assertGreater(metrics['train_sed_bce'], 0)
            for name in ('agreement', 'negative_agreement', 'mixed_pair'):
                self.assertIn('train_sed_'+name, metrics)
            self.assertEqual(metrics['best_validation_bce'], metrics['validation_sed_bce'])
            execute([sys.executable, 'train_clip_classifier.py', '--resume', str(run), '--epochs', '2'])
            execute([sys.executable, 'predict_clip_classifier.py', '--run-dir', str(run),
                     '--audio', str(root/'val.wav'), '--sed-output', str(root/'prediction.json')])
            prediction = json.loads((root/'prediction.json').read_text())
            self.assertEqual(len(prediction['frame_probabilities'][0]), 10)

            joint_run = root/'joint'
            joint = command.copy()
            joint.remove('--sed-only')
            joint[joint.index('--output-dir') + 1] = str(joint_run)
            joint += ['--audio-dir', str(root), '--metadata', str(root/'train.tsv'),
                      '--weak-sed-agreement-weight', '.5']
            execute(joint)
            joint_metrics = json.loads((joint_run/'best_metrics.json').read_text())
            self.assertIn('train_weak_sed_agreement', joint_metrics)
            self.assertTrue(np.isfinite(joint_metrics['train_objective']))
            self.assertEqual(joint_metrics['best_validation_bce'], joint_metrics['validation_sed_bce'])


if __name__ == '__main__':
    unittest.main()
