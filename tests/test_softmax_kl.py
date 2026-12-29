"""Normalized multi-hot KL math, inference semantics, and resumable training."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np
import tensorflow as tf

from clip_classifier.losses import SoftmaxKLDivergence, clip_loss_terms, clip_probabilities


class SoftmaxKLTests(unittest.TestCase):
    def test_uniform_positive_targets_and_gradient(self):
        targets = tf.constant([[1., 1., 1., 0.], [0., 1., 0., 0.]])
        logits = tf.Variable([[.3, -.2, 1., -2.], [2., .1, -.5, .7]])
        q = np.asarray([[1/3, 1/3, 1/3, 0], [0, 1, 0, 0]], dtype=np.float32)
        with tf.GradientTape() as tape:
            loss = SoftmaxKLDivergence()(targets, logits)
        p = tf.nn.softmax(logits).numpy()
        selected = q > 0
        expected = np.zeros_like(q)
        expected[selected] = q[selected]*np.log(q[selected]/p[selected])
        self.assertAlmostEqual(float(loss), float(expected.sum(axis=1).mean()), places=6)
        np.testing.assert_allclose(tape.gradient(loss, logits), (p-q)/2, atol=1e-7)
        self.assertAlmostEqual(float(loss), float(SoftmaxKLDivergence()(
            tf.repeat(targets, 2, 0), tf.repeat(logits, 2, 0))), places=6)
        # Exactly matching nonzero distributions have zero KL, not target entropy.
        self.assertAlmostEqual(float(SoftmaxKLDivergence()([[1., 1., 1.]], tf.zeros((1, 3)))), 0., places=6)

    def test_empty_targets_and_extreme_logits(self):
        with self.assertRaises(tf.errors.InvalidArgumentError):
            SoftmaxKLDivergence()(tf.zeros((1, 3)), tf.zeros((1, 3)))
        loss = SoftmaxKLDivergence()([[1., 0., 1.]], tf.constant([[-1000., 1000., 0.]]))
        self.assertTrue(np.isfinite(float(loss)))
        np.testing.assert_allclose(clip_probabilities(tf.zeros((2, 3)), 'softmax-kl').numpy().sum(1), 1.)
        np.testing.assert_allclose(clip_probabilities(tf.zeros((2, 3))).numpy(), .5)

    def test_train_predict_oracle_and_resume(self):
        import soundfile as sf
        from event_oracle.model import EventOracle
        from clip_classifier.checkpoint import load_checkpoint
        repository = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for i in range(4):
                sf.write(root/f'{i}.wav', .1*np.sin(np.arange(3200)*(.04+.01*i)), 16000)
            (root/'train.tsv').write_text('filename\tevent_labels\n0.wav\tSpeech,Dog,Cat\n1.wav\tDog\n')
            (root/'val.tsv').write_text('filename\tevent_labels\n2.wav\tSpeech,Dog,Cat\n3.wav\tSpeech\n')
            run = root/'run'
            env = dict(os.environ, TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1')

            def call(command, success=True):
                result = subprocess.run([sys.executable]+command, cwd=repository, env=env,
                                        capture_output=True, text=True, timeout=90)
                if success:
                    self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
                return result

            command = ['train_clip_classifier.py', '--audio-dir', str(root), '--metadata', str(root/'train.tsv'),
                '--validation-audio-dir', str(root), '--validation-metadata', str(root/'val.tsv'),
                '--encoder', 'bigru', '--dimension', '8', '--layers', '1', '--dropout', '0',
                '--batch-size', '2', '--validation-batch-size', '2', '--epochs', '1',
                '--clip-loss', 'softmax-kl', '--class-weighting', 'none',
                '--output-dir', str(run), '--feature-cache-dir', str(root/'cache')]
            result = call(command)
            self.assertIn('validation KL=', result.stdout)
            config = json.loads((run/'config.json').read_text())
            self.assertEqual(config['clip_output_activation'], 'softmax')
            self.assertEqual(config['checkpoint_selection'], 'lowest_validation_kl')
            metrics = json.loads((run/'best_metrics.json').read_text())
            self.assertIn('validation_kl', metrics)
            self.assertNotIn('validation_bce', metrics)
            self.assertAlmostEqual(sum(v['validation_kl'] for v in metrics['classes'].values()),
                                   metrics['validation_kl'], places=5)
            with np.load(run/'validation_predictions.npz') as predictions:
                p, y = predictions['probabilities'], predictions['targets']
            np.testing.assert_allclose(p.sum(1), 1., atol=1e-6)
            q = y/y.sum(axis=-1, keepdims=True)
            expected = sum(float(np.sum(row[row > 0]*np.log(row[row > 0]/prob[row > 0])))
                           for row, prob in zip(q, p))/len(q)
            self.assertAlmostEqual(metrics['validation_kl'], expected, places=5)
            oracle = EventOracle(run)
            oracle_scores = oracle.predict_audio(root/'2.wav')[0]
            self.assertAlmostEqual(float(oracle_scores.sum()), 1., places=6)
            predicted = call(['predict_clip_classifier.py', '--run-dir', str(run), '--audio', str(root/'2.wav'),
                              '--feature-cache-dir', str(root/'cache')])
            values = list(json.loads(predicted.stdout)['probabilities'].values())
            np.testing.assert_allclose(values, oracle_scores, atol=1e-6)
            result = call(['train_clip_classifier.py', '--resume', str(run), '--epochs', '2'])
            self.assertIn('Resuming after epoch 1; optimizer updates=1', result.stdout)
            model, state = load_checkpoint(run)
            self.assertIsInstance(model.loss, SoftmaxKLDivergence)
            self.assertEqual(state['completed_epochs'], 2)
            self.assertEqual(int(model.optimizer.iterations.numpy()), 2)
            history = [json.loads(row) for row in (run/'history.jsonl').read_text().splitlines()]
            self.assertEqual([r['epoch'] for r in history], [1, 2])
            self.assertTrue(all('validation_kl' in r for r in history))
            incompatible = command.copy()
            incompatible[incompatible.index('none')] = 'balanced'
            incompatible[incompatible.index(str(run))] = str(root/'incompatible')
            result = call(incompatible, success=False)
            self.assertIn('--class-weighting none', result.stderr)
            (root/'val.tsv').write_text('filename\tevent_labels\n2.wav\t\n3.wav\tSpeech\n')
            empty = command.copy()
            empty[empty.index(str(run))] = str(root/'empty')
            result = call(empty, success=False)
            self.assertIn('cannot normalize empty labels', result.stderr)
            (root/'train.tsv').write_text('filename\tevent_labels\n0.wav\t\n1.wav\tDog\n')
            ignored = command.copy()
            ignored[ignored.index(str(run))] = str(root/'ignored')
            result = call(ignored+['--ignore-empty-labels'])
            self.assertIn('Empty-label clip recordings excluded: train=1, validation=1', result.stdout)
            manifest = json.loads((root/'ignored/split_manifest.json').read_text())
            self.assertEqual([r['filename'] for r in manifest['train']], ['1.wav'])
            self.assertEqual([r['filename'] for r in manifest['validation']], ['3.wav'])
            self.assertEqual(manifest['empty_label_exclusions']['train'][0]['filename'], '0.wav')
            self.assertEqual(manifest['empty_label_exclusions']['validation'][0]['filename'], '2.wav')
            with np.load(root/'ignored/validation_predictions.npz') as predictions:
                self.assertEqual(predictions['filenames'].tolist(), ['3.wav'])
            # Resume must retain the saved filtered split, not rescan changed TSVs.
            (root/'train.tsv').write_text('filename\tevent_labels\n0.wav\t\n1.wav\t\n')
            (root/'val.tsv').write_text('filename\tevent_labels\n2.wav\t\n3.wav\t\n')
            result = call(['train_clip_classifier.py', '--resume', str(root/'ignored'), '--epochs', '2'])
            self.assertIn('Empty-label clip recordings excluded: train=1, validation=1', result.stdout)
            self.assertIn('Epoch 2/2', result.stdout)


if __name__ == '__main__':
    unittest.main()
