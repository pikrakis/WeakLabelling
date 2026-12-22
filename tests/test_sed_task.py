import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import soundfile as sf
import tensorflow as tf
from clip_classifier.data import frame_targets, LABELS, read_strong_manifest
from clip_classifier.losses import frame_attention_agreement, frame_attention_mixed_pair, frame_bce
from clip_classifier.model import TransformerBlock, build_models

class SedTests(unittest.TestCase):
    def test_encoder_distance_bias_preserves_raw_pair_logits(self):
        features = tf.reshape(tf.range(32, dtype=tf.float32), (1, 4, 8))
        valid = tf.constant([[True, True, True, False]])
        plain = TransformerBlock(8, 2, 16, dropout=0.)
        biased = TransformerBlock(8, 2, 16, dropout=0., attention_distance_bias=0.5)
        plain([features, valid])
        biased([features, valid])
        biased.set_weights(plain.get_weights())
        np.testing.assert_allclose(biased.frame_pair_logits(features),
                                   plain.frame_pair_logits(features), atol=1e-6)
        zeros = tf.zeros_like(features)
        _, attention = biased.attention(zeros, zeros, attention_mask=valid[:, None, :],
                                        return_attention_scores=True)
        for t in range(3):
            expected = np.exp(-0.5 * abs(t - np.arange(3)))
            np.testing.assert_allclose(attention[0, 0, t, :3], expected / expected.sum(), atol=1e-6)
        np.testing.assert_array_equal(attention[..., 3], 0.)

    def test_frame_alignment_and_overlap(self):
        record = dict(events=[dict(onset=.024, offset=.072, label='Dog'),
                              dict(onset=.048, offset=.096, label='Cat')])
        targets = frame_targets(record, 5)
        np.testing.assert_array_equal(targets[:, LABELS.index('Dog')], [0,1,1,0,0])
        np.testing.assert_array_equal(targets[:, LABELS.index('Cat')], [0,0,1,1,0])

    def test_loss_masks_padding_and_means_clips(self):
        logits = tf.Variable(tf.zeros((2, 4, 10)))
        valid = tf.constant([[True,False,False,False],[True,True,True,True]])
        with tf.GradientTape() as tape:
            loss, per_class = frame_bce(tf.zeros_like(logits), logits, valid)
        gradient = tape.gradient(loss, logits).numpy()
        self.assertAlmostEqual(float(loss), 10*np.log(2), places=5)
        self.assertAlmostEqual(float(tf.reduce_sum(per_class)), float(loss), places=5)
        self.assertTrue((gradient[0,1:] == 0).all())
        self.assertAlmostEqual(gradient[0,0,0], 4*gradient[1,0,0])

    def test_frame_agreement_weights_shared_events_and_detaches_scores(self):
        probabilities = np.array([[[.9, .8], [.5, .2], [.4, .3], [.1, .9]]], np.float32)
        logits = tf.Variable(np.log(probabilities / (1 - probabilities)))
        targets = tf.constant([[[1., 1.], [1., 0.], [1., 0.], [1., 1.]]])
        valid = tf.constant([[True, True, True, False]])
        scores = tf.Variable([[[0., 2., 0., 10.], [0., 0., -1., 10.],
                               [0., -1., 0., 10.], [10., 10., 10., 0.]]])
        with tf.GradientTape() as tape:
            loss = frame_attention_agreement(targets, logits, valid, scores)
        logits_grad, scores_grad = tape.gradient(loss, [logits, scores])
        weights = 1 / (1 + np.exp(-np.array([1., 0., -1.])))
        expected = np.average([.4**2, .5**2, .1**2], weights=weights)
        self.assertAlmostEqual(float(loss), expected, places=6)
        np.testing.assert_array_equal(logits_grad.numpy()[0, :, 1], 0.)
        np.testing.assert_array_equal(logits_grad.numpy()[0, 3], 0.)
        self.assertIsNone(scores_grad)
        self.assertEqual(float(frame_attention_agreement(tf.zeros_like(targets), logits, valid, scores)), 0.)
        negative = frame_attention_agreement(targets, logits, valid, scores, negative=True)
        self.assertAlmostEqual(float(negative), (.2 - .3)**2, places=6)
        no_negative = frame_attention_agreement(tf.ones_like(targets), logits, valid, scores, negative=True)
        self.assertEqual(float(no_negative), 0.)

    def test_mixed_pair_ranks_opposite_labels_with_detached_weights(self):
        logits = tf.Variable([[[0.], [2.], [-1.], [50.]]])
        labels = tf.constant([[[1.], [1.], [0.], [0.]]])
        valid = tf.constant([[True, True, True, False]])
        high = np.log(4.)
        scores = tf.Variable([[[0., 0., high, 0.], [0., 0., -high, 0.],
                               [high, -high, 0., 0.], [0., 0., 0., 0.]]], dtype=tf.float32)
        with tf.GradientTape() as tape:
            loss = frame_attention_mixed_pair(labels, logits, valid, scores, margin=2.)
        logits_grad, scores_grad = tape.gradient(loss, [logits, scores])
        self.assertAlmostEqual(float(loss), .8, places=6)
        np.testing.assert_allclose(logits_grad.numpy().ravel(), [-.8, 0., .8, 0.], atol=1e-6)
        self.assertIsNone(scores_grad)
        empty = frame_attention_mixed_pair(tf.ones_like(labels), logits, valid, scores)
        self.assertEqual(float(empty), 0.)

    def test_sed_updates_encoder_without_updating_clip_head(self):
        for encoder in ['transformer', 'bigru']:
            model, _ = build_models(dimension=8, heads=2, layers=1, dropout=0,
                                    encoder=encoder, speech_head='mlp', sed_head=True)
            inputs = dict(features=tf.ones((2, 4, 128)), valid_frames=tf.ones((2, 4), dtype=tf.bool))
            with tf.GradientTape() as tape:
                _, logits = model(inputs)
                loss, _ = frame_bce(tf.zeros_like(logits), logits, inputs['valid_frames'])
            gradients = tape.gradient(loss, model.trainable_variables)
            by_id = {id(v): g for v, g in zip(model.trainable_variables, gradients)}
            self.assertIsNotNone(by_id[id(model.get_layer('feature_projection').kernel)])
            self.assertIsNotNone(by_id[id(model.get_layer('sed_logits').kernel)])
            self.assertIsNone(by_id[id(model.get_layer('class_attention').queries)])

    def test_multitask_train_resume_predict(self):
        repository = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ['weak', 'real', 'synth', 'val', 'unlabeled']:
                sf.write(root/f'{name}.wav', np.sin(np.arange(4000)*.1)*.1, 16000)
            (root/'weak.tsv').write_text('filename\tevent_labels\nweak.wav\tSpeech\n')
            for name, label in [('real','Dog'), ('synth','Cat'), ('val','Speech')]:
                (root/f'{name}.tsv').write_text(
                    f'filename\tonset\toffset\tevent_label\n{name}.wav\t.024\t.12\t{label}\n')
            run = root/'run'
            env = dict(os.environ, TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1',
                       NUMBA_CACHE_DIR='/private/tmp/weaklab-sed-numba')
            command = [sys.executable, 'train_clip_classifier.py', '--audio-dir', str(root),
                '--metadata', str(root/'weak.tsv'), '--validation-audio-dir', str(root),
                '--validation-metadata', str(root/'val.tsv'), '--output-dir', str(run),
                '--epochs','1','--batch-size','2','--dimension','8','--layers','1',
                '--heads','2','--feedforward','16','--dropout','0',
                '--include-strong-real','--strong-real-audio-dir',str(root),
                '--strong-real-metadata',str(root/'real.tsv'),'--strong-real-task','sed',
                '--include-synthetic','--synthetic-audio-dir',str(root),
                '--synthetic-metadata',str(root/'synth.tsv'),'--synthetic-task','both',
                '--sed-loss-weight','.3','--sed-agreement-weight','.2','--sed-head','autoregressive','--sed-hidden-units','8']
            def execute(args):
                result = subprocess.run(args, cwd=repository, env=env, capture_output=True, text=True, timeout=180)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                return result
            execute(command)
            manifest = json.loads((run/'split_manifest.json').read_text())
            self.assertEqual({r['source'] for r in manifest['train']}, {'weak','synthetic'})
            self.assertEqual({r['source'] for r in manifest['sed_train']}, {'strong_real','synthetic'})
            metrics = json.loads((run/'best_metrics.json').read_text())
            self.assertGreater(metrics['train_sed_bce'], 0)
            self.assertGreater(metrics['train_sed_agreement'], 0)
            self.assertAlmostEqual(metrics['train_objective'],
                metrics['train_bce']+.3*metrics['train_sed_bce']+.2*metrics['train_sed_agreement'], places=5)
            self.assertAlmostEqual(sum(v['validation_bce'] for v in metrics['sed_classes'].values()),
                                   metrics['validation_sed_bce'], places=5)
            # The two strong sources cover complementary classes in a balanced batch.
            for name, labels in [('real', LABELS[:5]), ('synth', LABELS[5:])]:
                (root/f'{name}.tsv').write_text('filename\tonset\toffset\tevent_label\n' +
                    ''.join(f'{name}.wav\t.024\t.12\t{label}\n' for label in labels))
            (root/'unlabeled.tsv').write_text('filename\nunlabeled.wav\nval.wav\nreal.wav\n')
            sed_only_run = root/'sed-only'
            sed_only = command[:2] + [
                '--sed-only', '--output-dir', str(sed_only_run),
                '--validation-audio-dir', str(root), '--validation-metadata', str(root/'val.tsv'),
                '--include-strong-real', '--strong-real-audio-dir', str(root),
                '--strong-real-metadata', str(root/'real.tsv'), '--strong-real-task', 'sed',
                '--include-synthetic', '--synthetic-audio-dir', str(root),
                '--synthetic-metadata', str(root/'synth.tsv'), '--synthetic-task', 'sed',
                '--batch-sampling', 'balanced',
                '--sed-mixed-pair-weight', '.2', '--sed-mixed-pair-margin', '1.5',
                '--sed-negative-agreement-weight', '.1', '--sed-class-weighting', 'balanced',
                '--attention-distance-bias', '.05',
                '--include-unlabeled', '--unlabeled-audio-dir', str(root),
                '--unlabeled-metadata', str(root/'unlabeled.tsv'), '--masked-feature-weight', '.1',
                '--epochs', '1', '--batch-size', '2',
                '--dimension', '8', '--heads', '2', '--layers', '1', '--feedforward', '16']
            execute(sed_only)
            sed_only_metrics = json.loads((sed_only_run/'best_metrics.json').read_text())
            self.assertEqual(sed_only_metrics['task_updates'], dict(clip=0, sed=1, masked=1))
            sed_manifest = json.loads((sed_only_run/'split_manifest.json').read_text())
            self.assertEqual([r['filename'] for r in sed_manifest['unlabeled_train']], ['unlabeled.wav'])
            self.assertGreater(sed_only_metrics['train_masked_feature_mse'], 0)
            self.assertGreater(sed_only_metrics['train_sed_mixed_pair'], 0)
            self.assertNotIn('train_sed_agreement', sed_only_metrics)
            self.assertGreater(sed_only_metrics['train_sed_negative_agreement'], 0)
            stats = json.loads((sed_only_run/'config.json').read_text())['sed_frame_weight_statistics']
            np.testing.assert_array_equal(stats['positive_counts'], [4] * len(LABELS))
            np.testing.assert_array_equal(stats['negative_counts'], [18] * len(LABELS))
            np.testing.assert_allclose(np.array(stats['positive_weights']) * 4, 11)
            np.testing.assert_allclose(np.array(stats['negative_weights']) * 18, 11)
            self.assertAlmostEqual(sed_only_metrics['train_objective'],
                sed_only_metrics['train_sed_weighted_bce'] + .2 * sed_only_metrics['train_sed_mixed_pair']
                + .1 * sed_only_metrics['train_sed_negative_agreement']
                + .1 * sed_only_metrics['train_masked_feature_mse'],
                places=5)
            self.assertEqual(sed_only_metrics['best_validation_bce'], sed_only_metrics['validation_sed_bce'])
            execute([sys.executable, 'train_clip_classifier.py', '--resume', str(sed_only_run),
                     '--epochs', '2', '--validation-batch-size', '1'])
            resumed = json.loads((sed_only_run/'config.json').read_text())
            self.assertEqual(resumed['batch_size'], 2)
            self.assertEqual(resumed['validation_batch_size'], 1)
            for name in ['weak','real','synth','val']:
                (root/f'{name}.tsv').write_text('changed')
            execute([sys.executable,'train_clip_classifier.py','--resume',str(run),'--epochs','2'])
            prediction = execute([sys.executable,'predict_clip_classifier.py','--run-dir',str(run),
                                  '--audio',str(root/'val.wav'),'--sed-output',str(root/'sed.json')])
            self.assertEqual(len(json.loads(prediction.stdout)['probabilities']),10)
            self.assertEqual(len(json.loads((root/'sed.json').read_text())['frame_probabilities'][0]),10)
