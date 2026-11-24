from pathlib import Path
import tempfile
import unittest

import numpy as np
import tensorflow as tf

from clip_classifier.model import SpeechPoolingHead, build_inspection_model, build_models


class SeparateSpeechTests(unittest.TestCase):
    def test_both_encoders_share_features_and_preserve_class_order(self):
        for encoder in ['transformer','bigru']:
            model,inspector=build_models(features=8,dimension=16,heads=2,layers=1,feedforward=32,
                dropout=0,queries_per_class=3,query_aggregation='sum',encoder=encoder,
                speech_head='mlp',speech_hidden_units=12)
            inputs={'features':tf.random.normal((2,5,8)),
                    'valid_frames':tf.constant([[True]*5,[True]*3+[False]*2])}
            with tf.GradientTape(persistent=True) as tape:
                logits,weights=inspector(inputs)
                speech_loss=tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(
                    labels=tf.ones((2,)),logits=logits[:,0]))
                events_loss=tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(
                    labels=tf.ones((2,9)),logits=logits[:,1:]))
            shared=model.get_layer('feature_projection').kernel
            queries=model.get_layer('class_attention').queries
            self.assertGreater(float(tf.norm(tape.gradient(speech_loss,shared))),0)
            self.assertGreater(float(tf.norm(tape.gradient(events_loss,shared))),0)
            query_gradient=tape.gradient(speech_loss,queries)
            self.assertTrue(query_gradient is None or np.all(query_gradient.numpy()==0))
            speech_classifier=model.get_layer('speech_head').classifier
            self.assertGreater(float(tf.norm(tape.gradient(speech_loss,speech_classifier.kernel))),0)
            event_gradient=tape.gradient(events_loss,speech_classifier.kernel)
            self.assertTrue(event_gradient is None or np.all(event_gradient.numpy()==0))
            self.assertEqual(logits.shape,(2,10))
            self.assertEqual(weights.shape,(2,5,9))
            self.assertEqual(queries.shape,(9,3,16))
            padded={'features':tf.concat([inputs['features'],tf.ones((2,3,8))*1000],axis=1),
                    'valid_frames':tf.concat([inputs['valid_frames'],tf.zeros((2,3),tf.bool)],axis=1)}
            np.testing.assert_allclose(model(padded,training=False),logits,atol=2e-6)
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/'model.keras'
                model.save(path)
                restored=tf.keras.models.load_model(path,compile=False)
                restored_logits,restored_attention=build_inspection_model(restored)(inputs)
                np.testing.assert_allclose(restored_logits,logits,atol=1e-6)
                self.assertEqual(restored_attention.shape[-1],9)
            # First output is Speech; event output order is unchanged.
            speech_classifier.kernel.assign(tf.zeros_like(speech_classifier.kernel))
            speech_classifier.bias.assign([2.])
            event_head=model.get_layer('class_attention')
            event_head.classifiers.assign(tf.zeros_like(event_head.classifiers))
            event_head.bias.assign(np.arange(9,dtype=np.float32))
            np.testing.assert_array_equal(model(inputs).numpy(),np.tile([2.]+list(range(9)),(2,1)))

    def test_pooling_rejects_empty_mask(self):
        with self.assertRaises(tf.errors.InvalidArgumentError):
            SpeechPoolingHead()([tf.ones((1,3,8)),tf.zeros((1,3),tf.bool)])
