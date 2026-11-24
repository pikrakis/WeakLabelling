import tempfile
from pathlib import Path
import unittest

import numpy as np
import tensorflow as tf

from clip_classifier.model import ClassAttentionPooling, build_models


class QueryAggregationTests(unittest.TestCase):
    def test_normalized_queries_are_scale_invariant_in_both_modes(self):
        features=tf.constant([[[1.,0.],[0.,1.],[1.,2.],[999.,999.]]])
        valid=tf.constant([[True,True,True,False]])
        for aggregation in ['concat','sum']:
            head=ClassAttentionPooling(1,queries_per_class=2,query_aggregation=aggregation,
                                       normalize_queries=True)
            head([features,valid])
            head.queries.assign([[[3.,0.],[0.,4.]]])
            logits,weights=head([features,valid])
            head.queries.assign([[[300.,0.],[0.,.04]]])
            scaled_logits,scaled_weights=head([features,valid])
            np.testing.assert_allclose(logits,scaled_logits,atol=1e-6)
            np.testing.assert_allclose(weights,scaled_weights,atol=1e-6)
            if aggregation=='sum':
                scores=features.numpy()[0,:3] @ np.array([1.,1.])/np.sqrt(2)
                expected=np.exp(scores-scores.max());expected/=expected.sum()
                np.testing.assert_allclose(weights.numpy()[0,:3,0],expected,atol=1e-6)
            self.assertTrue(head.get_config()['normalize_queries'])

    def test_sum_is_before_softmax_and_produces_one_context(self):
        features=tf.constant([[[1.,0.],[0.,1.],[2.,1.],[999.,999.]]])
        valid=tf.constant([[True,True,True,False]])
        head=ClassAttentionPooling(1,queries_per_class=2,query_aggregation='sum')
        head([features,valid])
        queries=np.asarray([[[1.,0.],[0.,2.]]],np.float32)
        head.queries.assign(queries)
        head.classifiers.assign([[1.,-1.]])
        logits,weights=head([features,valid])
        expected_scores=(features.numpy()[0,:3] @ queries[0].sum(axis=0))/np.sqrt(2)
        expected_weights=np.exp(expected_scores-expected_scores.max())
        expected_weights/=expected_weights.sum()
        expected_context=expected_weights @ features.numpy()[0,:3]
        self.assertEqual(weights.shape,(1,4,1))
        np.testing.assert_allclose(weights.numpy()[0,:3,0],expected_weights,atol=1e-6)
        self.assertEqual(float(weights[0,3,0]),0.)
        np.testing.assert_allclose(logits,[[expected_context[0]-expected_context[1]]],atol=1e-6)

    def test_penalty_is_within_class_scale_invariant_and_differentiable(self):
        head=ClassAttentionPooling(2,queries_per_class=2,query_aggregation='sum',orthogonality_weight=.3)
        inputs=[tf.zeros((1,3,2)),tf.ones((1,3),tf.bool)]
        head(inputs)
        head.queries.assign([[[1.,0.],[0.,1.]],[[1.,0.],[0.,1.]]])
        self.assertAlmostEqual(float(head.orthogonality_penalty()),0.)
        head.queries.assign([[[1.,0.],[2.,0.]],[[1.,0.],[0.,1.]]])
        self.assertAlmostEqual(float(head.orthogonality_penalty()),1.,places=6)
        head.queries.assign([[[10.,0.],[.02,0.]],[[1.,0.],[0.,1.]]])
        self.assertAlmostEqual(float(head.orthogonality_penalty()),1.,places=6)
        head.queries.assign([[[1.,0.],[1.,1.]],[[1.,0.],[0.,1.]]])
        with tf.GradientTape() as tape:
            head(inputs)
            penalty=tf.add_n(head.losses)
        np.testing.assert_allclose(penalty,.15,atol=1e-6)
        gradient=tape.gradient(penalty,head.queries).numpy()
        self.assertTrue(np.isfinite(gradient).all())
        self.assertGreater(np.linalg.norm(gradient[0]),0)
        self.assertAlmostEqual(float(np.linalg.norm(gradient[1])),0.,places=6)
        head.queries.assign(tf.zeros_like(head.queries))
        self.assertGreater(float(head.orthogonality_penalty()),0.)

    def test_sum_model_gradients_save_reload_and_invalid_count(self):
        model,inspector=build_models(features=8,dimension=16,layers=1,heads=2,feedforward=32,
                                    dropout=0,queries_per_class=3,query_aggregation='sum',orthogonality_weight=.1,
                                    normalize_queries=True,attention_smoothness_weight=.2)
        inputs={'features':tf.random.normal((2,5,8)), 'valid_frames':tf.ones((2,5),tf.bool)}
        with tf.GradientTape() as tape:
            logits,weights=inspector(inputs)
            loss=tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
                labels=tf.ones((2,10)),logits=logits))+tf.add_n(inspector.losses)
        self.assertTrue(all(g is not None for g in tape.gradient(loss,inspector.trainable_variables)))
        self.assertEqual(weights.shape,(2,5,10))
        self.assertEqual(model.get_layer('class_attention').classifiers.shape,(10,16))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.keras'
            model.save(path)
            restored=tf.keras.models.load_model(path,compile=False)
            self.assertEqual(restored.get_layer('class_attention').query_aggregation,'sum')
            self.assertEqual(restored.get_layer('class_attention').orthogonality_weight,.1)
            self.assertTrue(restored.get_layer('class_attention').normalize_queries)
            self.assertEqual(restored.get_layer('class_attention').attention_smoothness_weight,.2)
            np.testing.assert_allclose(restored(inputs),logits,atol=1e-6)
        with self.assertRaisesRegex(ValueError,'cannot exceed'):
            build_models(dimension=8,queries_per_class=9,orthogonality_weight=.1)
