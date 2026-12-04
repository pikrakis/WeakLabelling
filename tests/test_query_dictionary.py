"""Sparse shared query dictionary: exact support, learning, pooling and checkpoints."""
import tempfile
import unittest
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
import soundfile as sf

from clip_classifier.model import ClassAttentionPooling, build_models
from clip_classifier.data import LABELS


class QueryDictionaryTests(unittest.TestCase):
    def test_training_cli_resume_and_prediction_export(self):
        repository = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ('train', 'validation'):
                rows = ['filename\tevent_labels']
                for index, label in enumerate(LABELS):
                    name = f'{split}{index}.wav'
                    time = np.arange(4000)/16000
                    sf.write(root/name, .1*np.sin(2*np.pi*(200+index*50)*time), 16000)
                    rows.append(f'{name}\t{label}')
                (root/f'{split}.tsv').write_text('\n'.join(rows)+'\n')
            env = dict(os.environ, TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1',
                       NUMBA_CACHE_DIR=str(root/'numba'))

            def run(arguments):
                result = subprocess.run([sys.executable]+arguments, cwd=repository,
                    env=env, capture_output=True, text=True, timeout=180)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)

            output = root/'run'
            run(['train_clip_classifier.py', '--audio-dir', str(root),
                 '--metadata', str(root/'train.tsv'), '--output-dir', str(output),
                 '--validation-audio-dir', str(root), '--validation-metadata', str(root/'validation.tsv'),
                 '--feature-cache-dir', str(root/'cache'), '--epochs', '1', '--batch-size', '10',
                 '--dimension', '8', '--heads', '2', '--layers', '1', '--feedforward', '16',
                 '--dropout', '0', '--query-aggregation', 'dictionary',
                 '--query-dictionary-size', '5', '--queries-per-class', '2',
                 '--attention-smoothness-weight', '.1'])
            config = json.loads((output/'config.json').read_text())
            self.assertEqual(config['query_dictionary_size'], 5)
            run(['train_clip_classifier.py', '--resume', str(output), '--epochs', '2'])
            self.assertEqual(len((output/'history.jsonl').read_text().splitlines()), 2)
            run(['predict_clip_classifier.py', '--run-dir', str(output),
                 '--audio', str(root/'train0.wav'), '--attention-output', str(root/'attention.npz')])
            with np.load(root/'attention.npz') as exported:
                self.assertEqual(exported['query_atoms'].shape, (5, 8))
                self.assertEqual(exported['selected_query_indices'].shape, (10, 2))
                coefficients = exported['class_query_weights']
                np.testing.assert_array_equal(np.count_nonzero(coefficients, axis=1), 2)
                np.testing.assert_allclose(exported['weights'].sum(axis=0), 1, atol=1e-6)

    def test_exact_support_context_mixture_and_selection_gradients(self):
        tf.keras.utils.set_random_seed(17)
        for k in (1, 2, 4):
            head = ClassAttentionPooling(3, queries_per_class=k,
                                         query_aggregation='dictionary', query_dictionary_size=4)
            features = tf.random.normal((2, 5, 6))
            valid = tf.constant([[True]*5, [True]*3+[False]*2])
            head([features, valid])
            with tf.GradientTape() as tape:
                logits, weights = head([features, valid])
                loss = tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(
                    labels=tf.constant([[1., 0., 1.], [0., 1., 0.]]), logits=logits))
            gradients = tape.gradient(loss, [head.queries, head.selection_logits])
            for gradient in gradients:
                self.assertIsNotNone(gradient)
                self.assertTrue(np.isfinite(gradient.numpy()).all())
                self.assertGreater(float(tf.linalg.norm(gradient)), 0)
            coefficients = head.dictionary_coefficients().numpy()
            np.testing.assert_array_equal(np.count_nonzero(coefficients, axis=1), k)
            np.testing.assert_allclose(coefficients.sum(axis=1), 1, atol=1e-6)
            scores = tf.einsum('btd,md->btm', features, head.queries) / np.sqrt(6.)
            scores = tf.where(valid[..., None], scores, float('-inf'))
            contexts = tf.einsum('btm,btd->bmd', tf.nn.softmax(scores, axis=1), features)
            pooled = tf.einsum('cm,bmd->bcd', coefficients, contexts)
            expected = tf.einsum('bcd,cd->bc', pooled, head.classifiers) + head.bias
            np.testing.assert_allclose(logits, expected, atol=1e-6)
            np.testing.assert_array_equal(weights[1, 3:], 0)
            np.testing.assert_allclose(tf.reduce_sum(weights, axis=1), 1, atol=1e-6)
            padded = tf.concat([features, tf.ones((2, 2, 6))*1000], axis=1)
            mask = tf.concat([valid, tf.zeros((2, 2), tf.bool)], axis=1)
            np.testing.assert_allclose(head([padded, mask])[0], logits, atol=1e-6)

    def test_model_training_and_reload_with_auxiliary_heads(self):
        for encoder in ('transformer', 'bigru'):
            model, _ = build_models(features=8, classes=3, dimension=8, heads=2,
                layers=1, feedforward=16, dropout=0, encoder=encoder, speech_head='mlp',
                sed_head=True, masked_feature_head=True, queries_per_class=2,
                query_aggregation='dictionary', query_dictionary_size=5,
                attention_smoothness_weight=.1)
            inputs = dict(features=tf.random.normal((2, 5, 8)), valid_frames=tf.ones((2, 5), tf.bool))
            head = model.get_layer('class_attention')
            before = [v.numpy().copy() for v in (head.queries, head.selection_logits)]
            with tf.GradientTape() as tape:
                outputs = model(inputs, training=True)
                loss = sum(tf.reduce_sum(tf.square(x)) for x in outputs) + sum(model.losses)
            gradients = tape.gradient(loss, model.trainable_variables)
            tf.keras.optimizers.Adam(.01).apply_gradients(zip(gradients, model.trainable_variables))
            for old, new in zip(before, (head.queries, head.selection_logits)):
                self.assertFalse(np.array_equal(old, new.numpy()))
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/'model.keras'
                model.save(path)
                restored = tf.keras.models.load_model(path, compile=False)
                for actual, expected in zip(restored(inputs), model(inputs)):
                    np.testing.assert_allclose(actual, expected, atol=1e-6)
                np.testing.assert_array_equal(restored.get_layer('class_attention').dictionary_coefficients(),
                                              head.dictionary_coefficients())

    def test_input_power_contexts_are_mixed_after_atom_pooling(self):
        head = ClassAttentionPooling(2, queries_per_class=2, query_dictionary_size=3,
            query_aggregation='dictionary', context_source='input',
            input_context_pooling='linear_power', input_std=[1., 2.])
        features = tf.random.normal((1, 4, 6))
        values = tf.random.normal((1, 4, 2))
        valid = tf.ones((1, 4), tf.bool)
        logits, _ = head([features, valid, values])
        scores = tf.einsum('btd,md->btm', features, head.queries)/np.sqrt(6.)
        attention = tf.nn.softmax(scores, axis=1)
        scale = np.log(10.)/10.
        powers = tf.exp(values * tf.constant([1., 2.]) * scale)
        atom_power = tf.einsum('btm,btd->bmd', attention, powers)
        atom_contexts = tf.math.log(atom_power)/(tf.constant([1., 2.])*scale)
        pooled = tf.einsum('cm,bmd->bcd', head.dictionary_coefficients(), atom_contexts)
        expected = tf.einsum('bcd,cd->bc', pooled, head.classifiers)+head.bias
        np.testing.assert_allclose(logits, expected, atol=2e-6)

    def test_invalid_configuration(self):
        for kwargs in (dict(query_dictionary_size=1, queries_per_class=2),
                       dict(query_dictionary_size=4, orthogonality_weight=.1),
                       dict(query_dictionary_size=4, cross_class_orthogonality_weight=.1)):
            with self.assertRaises(ValueError):
                ClassAttentionPooling(3, query_aggregation='dictionary', **kwargs)
        with self.assertRaises(ValueError):
            ClassAttentionPooling(3, query_dictionary_size=4)


if __name__ == '__main__':
    unittest.main()
