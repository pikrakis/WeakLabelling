"""Behavior checks for masking, learned queries, serialization, and data preparation."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from clip_classifier import data
from clip_classifier.model import ClassAttentionPooling, build_models


class ClipClassifierTests(unittest.TestCase):
    def setUp(self):
        tf.keras.utils.set_random_seed(7)

    def test_bigru_mask_gradients_and_serialization(self):
        model, inspector = build_models(features=8, dimension=18, layers=2,
                                        dropout=0, queries_per_class=3, encoder='bigru')
        inputs = {'features': tf.random.normal((2,5,8)),
                  'valid_frames': tf.constant([[True]*5,[True]*3+[False]*2])}
        with tf.GradientTape() as tape:
            logits, weights = inspector(inputs, training=True)
            loss = tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(
                labels=tf.ones((2,10)),logits=logits))
        gradients = tape.gradient(loss,model.trainable_variables)
        self.assertTrue(all(g is not None and np.isfinite(g.numpy()).all() for g in gradients))
        self.assertFalse(any(layer.name=='position_encoding' for layer in model.layers))
        self.assertEqual(model.get_layer('bigru_0').rnn.forward_layer.units,9)
        padded={'features':tf.concat([inputs['features'],tf.ones((2,3,8))*1000],axis=1),
                'valid_frames':tf.concat([inputs['valid_frames'],tf.zeros((2,3),tf.bool)],axis=1)}
        np.testing.assert_allclose(model(padded,training=False),model(inputs,training=False),atol=2e-6)
        np.testing.assert_array_equal(weights[1,3:],0)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'bigru.keras'
            model.save(path)
            restored=tf.keras.models.load_model(path,compile=False)
            np.testing.assert_allclose(restored(inputs,training=False),model(inputs,training=False),atol=1e-6)
        with self.assertRaisesRegex(ValueError,'even'):
            build_models(dimension=17,encoder='bigru')

    def test_multiple_queries_mask_gradients_concatenation_and_reload(self):
        model, inspector = build_models(features=8, dimension=16, heads=2, layers=1,
                                        feedforward=32, dropout=0, queries_per_class=3)
        inputs = {'features': tf.random.normal((2, 5, 8)),
                  'valid_frames': tf.constant([[True]*5, [True]*3+[False]*2])}
        head = model.get_layer('class_attention')
        with tf.GradientTape() as tape:
            logits, weights = inspector(inputs, training=False)
            loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
                labels=tf.cast(tf.random.uniform((2,10))>.5, tf.float32), logits=logits))
        gradient = tape.gradient(loss, head.queries).numpy()
        self.assertEqual(weights.shape, (2,5,10,3))
        self.assertEqual(head.classifiers.shape, (10,48))
        self.assertTrue((np.linalg.norm(gradient, axis=-1)>0).all())
        np.testing.assert_allclose(tf.reduce_sum(weights, axis=1), np.ones((2,10,3)), atol=1e-6)
        np.testing.assert_array_equal(weights[1,3:], 0)
        padded = {'features': tf.concat([inputs['features'],tf.ones((2,2,8))*1000],axis=1),
                  'valid_frames': tf.concat([inputs['valid_frames'],tf.zeros((2,2),tf.bool)],axis=1)}
        np.testing.assert_allclose(model(padded,training=False),logits,atol=2e-6)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.keras'
            model.save(path)
            restored=tf.keras.models.load_model(path,compile=False)
            self.assertEqual(restored.get_layer('class_attention').queries_per_class,3)
            np.testing.assert_allclose(restored(inputs,training=False),logits,atol=1e-6)

    def test_query_count_validation_and_legacy_configuration(self):
        for count in [0,-1,1.5]:
            with self.assertRaises(ValueError):
                ClassAttentionPooling(10,queries_per_class=count)
        head=ClassAttentionPooling.from_config({'classes':10})
        head([tf.ones((1,3,8)),tf.ones((1,3),tf.bool)])
        self.assertEqual(head.queries.shape,(10,8))
        self.assertEqual(head.classifiers.shape,(10,8))

    def test_padding_does_not_change_predictions_or_receive_attention(self):
        model, inspector = build_models(features=8, dimension=16, heads=2, layers=1, feedforward=32, dropout=0)
        features = tf.random.normal((1, 5, 8))
        short = {'features': features, 'valid_frames': tf.ones((1, 5), dtype=tf.bool)}
        padded = {'features': tf.concat([features, tf.ones((1, 4, 8)) * 1000], axis=1),
                  'valid_frames': tf.constant([[True] * 5 + [False] * 4])}
        logits, attention = inspector(padded, training=False)
        np.testing.assert_allclose(model(short, training=False), logits, atol=2e-6)
        np.testing.assert_allclose(tf.reduce_sum(attention, axis=1), np.ones((1, 10)), atol=1e-6)
        np.testing.assert_array_equal(attention[:, 5:], 0)

    def test_each_class_query_receives_classification_gradients(self):
        model, _ = build_models(features=8, dimension=16, heads=2, layers=1, feedforward=32, dropout=0)
        inputs = {'features': tf.random.normal((3, 6, 8)),
                  'valid_frames': tf.ones((3, 6), dtype=tf.bool)}
        targets = tf.cast(tf.random.uniform((3, 10)) > 0.5, tf.float32)
        queries = model.get_layer('class_attention').queries
        with tf.GradientTape() as tape:
            loss = tf.keras.losses.binary_crossentropy(targets, model(inputs), from_logits=True)
        gradients = tape.gradient(loss, queries).numpy()
        self.assertTrue(np.isfinite(gradients).all())
        self.assertTrue((np.linalg.norm(gradients, axis=1) > 0).all())

    def test_model_round_trip_preserves_predictions(self):
        model, _ = build_models(features=8, dimension=16, heads=2, layers=1, feedforward=32, dropout=0)
        inputs = {'features': tf.random.normal((2, 5, 8)),
                  'valid_frames': tf.constant([[True] * 5, [True] * 3 + [False] * 2])}
        expected = model(inputs, training=False).numpy()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.keras'
            model.save(path)
            restored = tf.keras.models.load_model(path, compile=False)
            np.testing.assert_allclose(restored(inputs, training=False), expected, atol=1e-6)

    def test_empty_clip_mask_is_rejected(self):
        head = ClassAttentionPooling(10)
        with self.assertRaises(tf.errors.InvalidArgumentError):
            head([tf.zeros((1, 5, 8)), tf.zeros((1, 5), dtype=tf.bool)])

    def test_manifest_uses_only_named_audio_and_reports_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'a.wav').touch()
            (root / 'a.partial.wav').touch()
            metadata = root / 'weak.tsv'
            metadata.write_text('filename\tevent_labels\na.wav\tSpeech,Dog\nb.wav\tCat\n')
            records, missing = data.read_manifest(metadata, root)
            self.assertEqual(len(records), 1)
            self.assertEqual(sum(records[0]['target']), 2)
            self.assertEqual(missing, ['b.wav'])
            metadata.write_text('filename\tonset\toffset\tevent_label\na.wav\t0\t1\tSpeech\n'
                                'a.wav\t1\t2\tDog\n')
            records, _ = data.read_manifest(metadata, root)
            self.assertEqual(len(records), 1)
            self.assertEqual(sum(records[0]['target']), 2)

    def test_statistics_and_batch_masks_ignore_padding(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root/'a', root/'b']
            for path in paths:
                path.touch()
            records = [dict(path=str(paths[0]), target=[0.] * 10),
                       dict(path=str(paths[1]), target=[1.] * 10)]
            features = {str(paths[0]): np.ones((2, 128), np.float32),
                        str(paths[1]): np.full((4, 128), 3, np.float32)}
            with patch.object(data, 'extract_features', side_effect=lambda path, cache: features[path]):
                mean, std = data.training_statistics(records, root/'cache')
                np.testing.assert_allclose(mean, 7 / 3)
                np.testing.assert_allclose(std, np.sqrt(8 / 9), rtol=1e-6)
                inputs, targets = next(data.batches(records, root/'cache', mean, std, 2))
                np.testing.assert_array_equal(inputs['valid_frames'], [[True, True, False, False], [True] * 4])
                np.testing.assert_array_equal(inputs['features'][0, 2:], 0)
                self.assertEqual(targets.shape, (2, 10))



if __name__ == '__main__':
    unittest.main()
