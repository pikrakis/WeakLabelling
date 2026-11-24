import unittest
import numpy as np
import tensorflow as tf

from clip_classifier.losses import FrequencyWeightedBCE, frequency_weight_statistics


class FrequencyWeightingTests(unittest.TestCase):
    def test_inverse_frequency_weights_balance_each_outcome(self):
        targets=np.asarray([[1,1],[1,0],[1,0],[0,0]],np.float32)
        stats=frequency_weight_statistics([dict(target=y) for y in targets],balanced=True)
        np.testing.assert_allclose(stats['positive_weights'],[2/3,2])
        np.testing.assert_allclose(stats['negative_weights'],[2,2/3])
        np.testing.assert_allclose(targets.sum(0)*stats['positive_weights'],[2,2])
        np.testing.assert_allclose((4-targets.sum(0))*stats['negative_weights'],[2,2])
        loss_fn=FrequencyWeightedBCE(stats['positive_weights'],stats['negative_weights'])
        logits=tf.Variable(tf.zeros((4,2)))
        with tf.GradientTape() as tape:
            loss=loss_fn(targets,logits)
        np.testing.assert_allclose(loss,2*np.log(2),rtol=1e-6)
        expected=np.where(targets==1,np.asarray(stats['positive_weights']),np.asarray(stats['negative_weights']))*(.5-targets)/4
        np.testing.assert_allclose(tape.gradient(loss,logits),expected,rtol=1e-6)
        # Duplicating clips preserves the batch mean; duplicating classes doubles it.
        np.testing.assert_allclose(loss_fn(np.tile(targets,(2,1)),tf.zeros((8,2))),loss)
        doubled=FrequencyWeightedBCE(stats['positive_weights']*2,stats['negative_weights']*2)
        np.testing.assert_allclose(doubled(np.tile(targets,(1,2)),tf.zeros((4,4))),2*loss)

    def test_absent_outcomes_are_finite_and_disabled_weights_are_one(self):
        records=[dict(target=[0,1]),dict(target=[0,1])]
        stats=frequency_weight_statistics(records,balanced=True)
        self.assertEqual(stats['positive_weights'],[0.,1.])
        self.assertEqual(stats['negative_weights'],[1.,0.])
        loss_fn=FrequencyWeightedBCE(stats['positive_weights'],stats['negative_weights'])
        self.assertTrue(np.isfinite(float(loss_fn([[0.,1.]],tf.constant([[-100.,100.]])))))
        disabled=frequency_weight_statistics(records)
        self.assertEqual(disabled['positive_weights'],[1.,1.])
        self.assertEqual(disabled['negative_weights'],[1.,1.])
