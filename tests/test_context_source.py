import tempfile
from pathlib import Path
import unittest

import numpy as np
import tensorflow as tf
from clip_classifier.model import ClassAttentionPooling, build_models


class ContextSourceTests(unittest.TestCase):
    def test_legacy_log_average_is_preserved(self):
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
                    context_source='input',speech_head='mlp',sed_head=True, input_std=[2.]*128)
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

    def test_linear_power_context_matches_explicit_power_average(self):
        for aggregation in ['concat','sum']:
            encoded = tf.Variable([[[1.,0.],[0.,2.],[10.,10.]]])
            std = np.array([2.,3.,4.],dtype=np.float32)
            mean = np.array([5.,-10.,20.],dtype=np.float32)
            db = np.array([[[0.,10.,20.],[20.,0.,10.],[10000.,10000.,10000.]]],dtype=np.float32)
            values = tf.Variable((db-mean)/std)
            valid = tf.constant([[True,True,False]])
            head = ClassAttentionPooling(1,queries_per_class=2,query_aggregation=aggregation,
                context_source='input',input_context_pooling='linear_power',input_std=std)
            head([encoded,valid,values])
            head.queries.assign([[[1.,0.],[0.,1.]]])
            head.classifiers.assign(tf.ones_like(head.classifiers))
            head.bias.assign([0.])
            with tf.GradientTape() as tape:
                logits,weights = head([encoded,valid,values])
                loss = tf.reduce_sum(logits)
            gradients = tape.gradient(loss,[encoded,values,head.queries])
            self.assertTrue(all(g is not None and np.isfinite(g.numpy()).all() for g in gradients))
            np.testing.assert_array_equal(gradients[1][:,2],0)
            power = 10.**(db[:,:2]/10.)
            if aggregation == 'sum':
                averaged = np.einsum('btc,btf->bcf',weights.numpy()[:,:2],power)
            else:
                averaged = np.einsum('btck,btf->bckf',weights.numpy()[:,:2],power)
            expected = (10.*np.log10(averaged)-mean)/std
            self.assertAlmostEqual(float(logits[0,0]),float(expected.sum()),places=5)

    def test_equal_weights_average_power_not_db_and_stay_finite(self):
        head = ClassAttentionPooling(1,context_source='input',input_context_pooling='linear_power',
                                     input_std=[2.])
        encoded = tf.ones((1,2,2))
        valid = tf.ones((1,2),dtype=tf.bool)
        values = tf.Variable([[[-2.5],[7.5]]])  # dB 0,20 with mean=5/std=2
        head([encoded,valid,values])
        head.classifiers.assign([[1.]])
        head.bias.assign([0.])
        logits,_ = head([encoded,valid,values])
        expected = (10*np.log10(50.5)-5)/2
        self.assertAlmostEqual(float(logits[0,0]),expected,places=5)
        self.assertNotAlmostEqual(float(logits[0,0]),2.5,places=3)  # old log average
        extreme = tf.Variable([[[-10000.],[10000.]]])
        with tf.GradientTape() as tape:
            logits,_ = head([encoded,valid,extreme])
            loss = tf.reduce_sum(logits)
        gradient = tape.gradient(loss,extreme)
        self.assertTrue(np.isfinite(logits.numpy()).all())
        self.assertTrue(np.isfinite(gradient.numpy()).all())

    def test_zero_context_with_tiny_std_has_no_numeric_offset(self):
        head = ClassAttentionPooling(2,context_source='input',input_context_pooling='linear_power',
                                     input_std=[1e-5,1e-5])
        encoded = tf.random.normal((1,7,3),seed=42)
        values = tf.zeros((1,7,2))
        valid = tf.ones((1,7),dtype=tf.bool)
        head([encoded,valid,values])
        head.classifiers.assign(tf.ones_like(head.classifiers))
        head.bias.assign(tf.zeros_like(head.bias))
        logits,_ = head([encoded,valid,values])
        np.testing.assert_allclose(logits,0.,atol=1e-7)

    def test_power_pooling_compiled_optimizer_step(self):
        model,_ = build_models(dimension=8,heads=2,layers=1,dropout=0,
            context_source='input',input_std=[1e-5]+[2.]*127,query_aggregation='sum')
        optimizer = tf.keras.optimizers.Adam(1e-4)
        optimizer.build(model.trainable_variables)
        inputs = dict(features=tf.random.normal((2,4,128),seed=42),
                      valid_frames=tf.ones((2,4),dtype=tf.bool))
        @tf.function
        def step():
            with tf.GradientTape() as tape:
                logits = model(inputs,training=True)
                loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
                    labels=tf.zeros_like(logits),logits=logits))
            gradients = tape.gradient(loss,model.trainable_variables)
            optimizer.apply_gradients(zip(gradients,model.trainable_variables))
            return loss
        self.assertTrue(np.isfinite(float(step())))
        self.assertEqual(int(optimizer.iterations),1)

    def test_legacy_config_defaults_to_encoder(self):
        head = ClassAttentionPooling(2)
        config = head.get_config()
        config.pop('context_source')
        self.assertEqual(ClassAttentionPooling.from_config(config).context_source,'encoder')
        legacy_input = ClassAttentionPooling(2,context_source='input').get_config()
        legacy_input.pop('input_context_pooling')
        legacy_input.pop('input_std')
        self.assertEqual(ClassAttentionPooling.from_config(legacy_input).input_context_pooling,'log_average')
