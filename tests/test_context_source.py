import tempfile
from pathlib import Path
import unittest

import numpy as np
import tensorflow as tf
from clip_classifier.model import ClassAttentionPooling, build_models


class ContextSourceTests(unittest.TestCase):
    def test_input_values_with_encoder_scores_both_aggregations(self):
        for aggregation in ['concat','sum']:
            encoded = tf.Variable([[[1.,0.],[0.,2.],[10.,10.]]])
            inputs = tf.Variable([[[2.,4.,8.],[3.,5.,9.],[100.,100.,100.]]])
            valid = tf.constant([[True,True,False]])
            head = ClassAttentionPooling(1,queries_per_class=2,query_aggregation=aggregation,
                                         context_source='input')
            head([encoded,valid,inputs])
            head.queries.assign([[[1.,0.],[0.,1.]]])
            head.classifiers.assign(tf.ones_like(head.classifiers))
            head.bias.assign([0.])
            with tf.GradientTape() as tape:
                logits, weights = head([encoded,valid,inputs])
                loss = tf.reduce_sum(logits)
            gradients = tape.gradient(loss,[encoded,inputs,head.queries])
            self.assertTrue(all(g is not None and np.isfinite(g.numpy()).all() for g in gradients))
            self.assertGreater(float(tf.norm(gradients[0])),0)
            np.testing.assert_array_equal(gradients[1][:,2],0)
            scores = tf.einsum('btd,ckd->btck',encoded,head.queries)/np.sqrt(2.)
            if aggregation == 'sum':
                expected_weights = tf.nn.softmax(tf.reduce_sum(scores[:,:2],axis=-1),axis=1)
                expected = tf.einsum('btc,btf->bcf',expected_weights,inputs[:,:2])
                np.testing.assert_allclose(weights[:,:2],expected_weights,atol=1e-6)
            else:
                expected_weights = tf.nn.softmax(scores[:,:2],axis=1)
                expected = tf.einsum('btck,btf->bckf',expected_weights,inputs[:,:2])
                np.testing.assert_allclose(weights[:,:2],expected_weights,atol=1e-6)
            self.assertAlmostEqual(float(logits[0,0]),float(tf.reduce_sum(expected)),places=5)

    def test_different_dimensions_serialization_and_speech(self):
        for encoder in ['transformer','bigru']:
            for aggregation in ['sum','concat']:
                model,_ = build_models(dimension=8,heads=2,layers=1,encoder=encoder,
                    dropout=0,queries_per_class=2,query_aggregation=aggregation,
                    context_source='input',speech_head='mlp',sed_head=True)
                values = dict(features=tf.ones((1,4,128)),valid_frames=tf.ones((1,4),dtype=tf.bool))
                expected = model(values,training=False)
                width = 128 if aggregation == 'sum' else 256
                self.assertEqual(model.get_layer('class_attention').classifiers.shape,(9,width))
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory)/'model.keras'
                    model.save(path)
                    restored = tf.keras.models.load_model(path,compile=False)
                    self.assertEqual(restored.get_layer('class_attention').context_source,'input')
                    for first,second in zip(expected,restored(values,training=False)):
                        np.testing.assert_allclose(first,second,atol=1e-6)

    def test_legacy_config_defaults_to_encoder(self):
        head = ClassAttentionPooling(2)
        config = head.get_config()
        config.pop('context_source')
        self.assertEqual(ClassAttentionPooling.from_config(config).context_source,'encoder')
