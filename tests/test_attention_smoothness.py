import unittest
import numpy as np
import tensorflow as tf

from clip_classifier.model import ClassAttentionPooling


class AttentionSmoothnessTests(unittest.TestCase):
    def test_smooth_weights_cost_less_than_isolated_spike(self):
        smooth=tf.constant([[[0.],[.5],[.5],[0.]]])
        spike=tf.constant([[[0.],[1.],[0.],[0.]]])
        valid=tf.ones((1,4),tf.bool)
        penalty=ClassAttentionPooling.smoothness_penalty
        self.assertAlmostEqual(float(penalty(smooth,valid)),.5)
        self.assertAlmostEqual(float(penalty(spike,valid)),2.)
        self.assertEqual(float(penalty(tf.ones((1,4,1))*.25,valid)),0.)
        multiple=tf.stack([smooth,spike],axis=-1)
        self.assertAlmostEqual(float(penalty(multiple,valid)),1.25)

    def test_padding_boundaries_and_single_frame_are_excluded(self):
        penalty=ClassAttentionPooling.smoothness_penalty
        self.assertEqual(float(penalty(tf.constant([[[.5],[.5],[0.],[0.]]]),
                                       tf.constant([[True,True,False,False]]))),0.)
        self.assertEqual(float(penalty(tf.ones((1,1,1)),tf.ones((1,1),tf.bool))),0.)
        weights=tf.constant([[[0.],[.5],[.5],[0.]]])
        padded=tf.pad(weights,[[0,0],[0,3],[0,0]])
        np.testing.assert_allclose(penalty(weights,tf.ones((1,4),tf.bool)),
            penalty(padded,tf.constant([[True]*4+[False]*3])))

    def test_enabled_loss_has_query_gradients_and_disabled_has_no_loss(self):
        inputs=[tf.constant([[[1.,0.],[0.,1.],[2.,0.],[0.,0.]]]),tf.ones((1,4),tf.bool)]
        for mode in ['concat','sum']:
            head=ClassAttentionPooling(1,queries_per_class=2,query_aggregation=mode,
                                       attention_smoothness_weight=.5)
            head(inputs)
            head.queries.assign([[[2.,1.],[1.,-1.]]])
            with tf.GradientTape() as tape:
                _,weights=head(inputs)
                loss=tf.add_n(head.losses)
            gradient=tape.gradient(loss,head.queries).numpy()
            self.assertTrue(np.isfinite(gradient).all())
            self.assertGreater(np.linalg.norm(gradient),0)
            np.testing.assert_allclose(loss,.5*head.smoothness_penalty(weights,inputs[1]))
        disabled=ClassAttentionPooling(1)
        disabled(inputs)
        self.assertEqual(disabled.losses,[])

