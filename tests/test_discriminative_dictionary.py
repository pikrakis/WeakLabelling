import tempfile
from pathlib import Path
import unittest
import numpy as np
import tensorflow as tf
from clip_classifier.discriminative_dictionary import build_discriminative_dictionary, supervised_objective


class DiscriminativeDictionaryTests(unittest.TestCase):
    def test_graph_gradients_padding_and_serialization(self):
        tf.keras.utils.set_random_seed(42)
        model=build_discriminative_dictionary(2,2,2,features=4,iterations=3,
                                             max_active_atoms=2,sparsity_weight=0.)
        x=dict(features=tf.random.normal((2,5,4)),valid_frames=tf.constant([[True]*5,[True]*3+[False]*2]))
        y=tf.constant([[[1.,0.]]*5,[[0.,1.]]*5])
        with tf.GradientTape() as tape:
            out=model(x)
            metrics=supervised_objective(x,y,out,model.get_layer('classification').graph)
        gradients=tape.gradient(metrics['objective'],model.trainable_variables)
        self.assertTrue(all(g is not None and np.isfinite(g.numpy()).all() for g in gradients))
        self.assertLessEqual(np.max(np.count_nonzero(out['codes'],axis=-1)),2)
        changed=dict(x,features=tf.concat([x['features'][:1],
            tf.concat([x['features'][1:2,:3],tf.ones((1,2,4))*1000],axis=1)],axis=0))
        np.testing.assert_allclose(model(changed)['logits'][1,:3],out['logits'][1,:3],atol=1e-6)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.keras';model.save(path)
            restored=tf.keras.models.load_model(path,compile=False)
            for k,v in out.items(): np.testing.assert_allclose(v,restored(x)[k],atol=1e-6)
            # Loaded classification must refer to the SAME dictionary used to decode.
            restored.get_layer('classification').graph.raw_dictionary.assign(tf.ones((4,6)))
            self.assertFalse(np.allclose(out['evidence'],restored(x)['evidence']))

    def test_absence_penalty_ungated_and_overlaps(self):
        model=build_discriminative_dictionary(2,1,1,features=2,iterations=1,
                                             max_active_atoms=1,sparsity_weight=0.)
        x=dict(features=tf.constant([[[1.,0.]]]),valid_frames=tf.constant([[True]]))
        model(x)
        graph=model.get_layer('classification').graph
        graph.raw_dictionary.assign([[1.,1.,0.],[0.,0.,1.]])
        out=model(x)
        # Both event atoms respond although only one can survive top-k.
        self.assertTrue(np.all(out['evidence'].numpy()>.99))
        absent=supervised_objective(x,tf.constant([[[1.,0.]]]),out,graph)
        overlap=supervised_objective(x,tf.constant([[[1.,1.]]]),out,graph)
        self.assertGreater(float(absent['discrimination']),.99)
        self.assertEqual(float(overlap['discrimination']),0.)

    def test_background_target_and_padding_loss(self):
        model=build_discriminative_dictionary(2,1,1,features=2,iterations=1,
                                             max_active_atoms=1,sparsity_weight=0.)
        x=dict(features=tf.constant([[[1.,0.],[99.,99.]]]),
               valid_frames=tf.constant([[True,False]]))
        y=tf.zeros((1,2,2))
        out=model(x)
        metrics=supervised_objective(x,y,out,model.get_layer('classification').graph)
        expected=tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
            labels=tf.constant([0.,0.,1.]),logits=out['logits'][0,0]))
        self.assertAlmostEqual(float(metrics['bce']),float(expected),places=6)
        self.assertTrue(np.isfinite(float(metrics['objective'])))

    def test_merge_strong_sources_preserves_timing_and_excludes_overlap(self):
        from train_discriminative_dictionary import merge_strong_sources
        from unittest.mock import patch
        event=dict(onset=.1,offset=.5,label='Speech')
        def record(name):
            return dict(filename=name+'.wav',path='/audio/'+name+'.wav',events=[event],target=[1.])
        with tempfile.TemporaryDirectory() as directory:
            with patch('train_discriminative_dictionary.read_strong_manifest',side_effect=[
                    ([record('real'),record('validation')],[]),
                    ([record('synthetic'),record('real')],['missing.wav'])]):
                records,reports=merge_strong_sources([
                    ('real','real.tsv',directory),('synthetic','synthetic.tsv',directory)],
                    [record('validation')])
        self.assertEqual([r['filename'] for r in records],['real.wav','synthetic.wav'])
        self.assertEqual(records[1]['events'],[event])
        self.assertEqual(reports[0]['validation_overlap'],1)
        self.assertEqual(reports[1]['duplicates'],1)
        self.assertEqual(reports[1]['missing'],1)


if __name__=='__main__': unittest.main()
