import tempfile
import unittest
from pathlib import Path
import numpy as np
import tensorflow as tf
from clip_classifier.model import SelectedSequenceHead, build_models

class SelectedSequenceTests(unittest.TestCase):
    def test_compact_sequence_and_empty(self):
        h = SelectedSequenceHead(2, hidden_units=3)
        x = tf.constant([[[2., 0.], [-2., 0.], [1., 0.], [50., 0.]]])
        v = tf.constant([[True, True, True, False]])
        h([x, v]); h.queries.assign([[1., 0.], [-1., 0.]])
        logits, p = h([x, v])
        self.assertEqual(float(p[0, 3, 0]), 0.)
        for c, indices in enumerate(([0, 2], [1])):
            state = tf.zeros([1, 3])
            for i in indices:
                state, _ = h.cell(x[:, i], [state])
            expected = tf.reduce_sum(state * h.classifiers[c], -1) + h.bias[c]
            np.testing.assert_allclose(logits[:, c], expected, atol=1e-6)
        h.selection_bias.assign([-100., -100.])
        np.testing.assert_allclose(h([x, v])[0], h.bias[None], atol=1e-6)

    def test_learned_threshold_changes_selection(self):
        h = SelectedSequenceHead(1, hidden_units=3, selection_threshold=.8, learnable_threshold=True)
        x = tf.constant([[[1., 0.]]]); v = tf.constant([[True]])
        h([x, v]); h.queries.assign([[1., 0.]])
        np.testing.assert_allclose(h.selection_thresholds, [.8], atol=1e-6)
        np.testing.assert_allclose(h([x, v])[0], h.bias[None], atol=1e-6)
        h.threshold_logits.assign([-2.])
        state, _ = h.cell(x[:, 0], [tf.zeros([1, 3])])
        expected = tf.reduce_sum(state * h.classifiers[0], axis=-1) + h.bias[0]
        np.testing.assert_allclose(h([x, v])[0][:, 0], expected, atol=1e-6)

    def test_gradient_continuity_save_and_dynamic(self):
        tf.keras.utils.set_random_seed(12)
        model, inspector = build_models(features=4, classes=2, dimension=4,
            encoder='bigru', layers=1, dropout=0, pooling='selected_sequence',
            selection_hidden_units=3, selection_continuity_weight=.2)
        inputs = {'features': tf.random.normal([2, 5, 4]),
                  'valid_frames': tf.constant([[True]*5, [True]*3+[False]*2])}
        h = model.get_layer('class_attention')
        with tf.GradientTape() as tape:
            logits, _ = inspector(inputs, training=True)
            bce = tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(
                labels=tf.constant([[1., 0.], [0., 1.]]), logits=logits))
        grad, threshold_grad = tape.gradient(bce, [h.queries, h.threshold_logits])
        self.assertTrue(np.isfinite(threshold_grad.numpy()).all())
        self.assertGreater(float(tf.linalg.norm(threshold_grad)), 0.)
        before = h.selection_thresholds.numpy().copy()
        h.threshold_logits.assign_sub(.1 * threshold_grad)
        self.assertGreater(float(np.max(np.abs(h.selection_thresholds.numpy() - before))), 0.)
        self.assertTrue(np.isfinite(grad.numpy()).all())
        self.assertGreater(float(tf.linalg.norm(grad)), 0.)
        p = tf.constant([[[0.], [1.], [0.], [1.]]])
        v = tf.constant([[True, True, True, False]])
        self.assertEqual(float(h.continuity_penalty(p, v)), 2.)
        self.assertEqual(float(h.continuity_penalty(tf.ones_like(p), v)), 0.)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'model.keras'; model.save(path)
            restored = tf.keras.models.load_model(path, compile=False)
            np.testing.assert_allclose(model(inputs), restored(inputs), atol=1e-6)
        @tf.function(input_signature=[tf.TensorSpec([None, None, 4], tf.float32), tf.TensorSpec([None, None], tf.bool)])
        def dynamic(x, v):
            return model({'features': x, 'valid_frames': v})
        self.assertEqual(dynamic(inputs['features'], inputs['valid_frames']).shape, (2, 2))

class SelectionTrainingSmokeTest(unittest.TestCase):
    def test_train_resume_predict(self):
        import json
        import os
        import subprocess
        import sys
        import soundfile as sf
        from clip_classifier.data import LABELS
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = ['filename\tevent_labels']
            val = ['filename\tevent_labels']
            for i in range(30):
                t = np.arange(4000) / 16000
                sf.write(root / f'{i}.wav', .1 * np.sin(2*np.pi*(200+i*50)*t), 16000)
                (rows if i < 20 else val).append(f'{i}.wav\t{LABELS[i % 10]}')
            (root/'train.tsv').write_text('\n'.join(rows)+'\n')
            (root/'val.tsv').write_text('\n'.join(val)+'\n')
            env = dict(os.environ, TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1', NUMBA_CACHE_DIR=str(root/'numba'))
            def run(args):
                result = subprocess.run([sys.executable]+args, env=env, capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            run(['train_clip_classifier.py', '--audio-dir', d, '--metadata', str(root/'train.tsv'),
                 '--validation-audio-dir', d, '--validation-metadata', str(root/'val.tsv'),
                 '--output-dir', str(root/'run'), '--feature-cache-dir', str(root/'cache'),
                 '--epochs', '1', '--batch-size', '10', '--dimension', '8', '--heads', '2',
                 '--layers', '1', '--pooling', 'selected_sequence', '--selection-hidden-units', '4',
                 '--selection-continuity-weight', '.01'])
            history = json.loads((root/'run/history.jsonl').read_text().splitlines()[0])
            self.assertTrue(np.isfinite(history['validation_bce']))
            run(['train_clip_classifier.py', '--resume', str(root/'run'), '--epochs', '2'])
            run(['predict_clip_classifier.py', '--run-dir', str(root/'run'), '--audio', str(root/'0.wav'),
                 '--attention-output', str(root/'selection.npz')])
            with np.load(root/'selection.npz') as data:
                np.testing.assert_array_equal(data['selected_mask'], data['weights'] > data['selection_threshold'])

if __name__ == '__main__':
    unittest.main()
