import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf
import tensorflow as tf

from clip_classifier.masked import masked_batches, read_unlabeled_manifest, time_span_mask
from clip_classifier.losses import masked_feature_mse
from clip_classifier.model import build_models, build_inspection_model


class MaskedFeatureTests(unittest.TestCase):
    def test_mask_counts_spans_and_reproducibility(self):
        for length in [1, 2, 17, 100]:
            first = time_span_mask(length, .3, 5, np.random.default_rng(42))
            second = time_span_mask(length, .3, 5, np.random.default_rng(42))
            np.testing.assert_array_equal(first, second)
            self.assertEqual(first.sum(), max(1, min(length-1, round(length*.3))))
        mask = time_span_mask(100, .3, 5, np.random.default_rng(42))
        # Thirty masked frames are drawn from contiguous five-frame blocks.
        self.assertLess(np.count_nonzero(np.diff(np.r_[False, mask, False])), 30)

    def test_loss_ignores_visible_frames_and_padding(self):
        predicted = tf.Variable(tf.ones((2, 3, 2)))
        masked = tf.constant([[True,False,True], [True,True,False]])
        valid = tf.constant([[True,True,False], [True,True,True]])
        with tf.GradientTape() as tape:
            loss = masked_feature_mse(tf.zeros_like(predicted), predicted, masked, valid)
        gradient = tape.gradient(loss, predicted).numpy()
        self.assertAlmostEqual(float(loss), 1.)
        self.assertTrue((gradient[0,1:] == 0).all())
        self.assertTrue((gradient[1,2] == 0).all())
        self.assertAlmostEqual(gradient[0,0,0], 2*gradient[1,0,0])

    def test_unlabeled_overlap_and_masked_batch_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sf.write(root/'new.wav', np.sin(np.arange(4000)*.1), 16000)
            (root/'unlabeled.tsv').write_text('filename\nnew.wav\nmissing.wav\nYabcdefghijk_10.000_20.000.wav\n')
            records, report = read_unlabeled_manifest(root/'unlabeled.tsv', root,
                [dict(filename='Yabcdefghijk_0.000_10.000.wav', path='/reserved.wav')])
            self.assertEqual(len(records), 1)
            self.assertEqual(report['missing'], ['missing.wav'])
            self.assertEqual(len(report['excluded_overlap']), 1)
            args = (records, root/'cache', np.zeros(128), np.ones(128), 1, 42, .3, 3)
            inputs, original, masked = next(masked_batches(*args))
            again = next(masked_batches(*args))
            np.testing.assert_array_equal(masked, again[2])
            self.assertTrue((inputs['features'][masked] == 0).all())
            np.testing.assert_array_equal(inputs['features'][~masked], original[~masked])
            self.assertTrue((original[masked] != 0).any())

    def test_shared_encoder_gradient_without_classifier_gradient(self):
        for encoder in ['bigru', 'transformer']:
            model, inspector = build_models(dimension=8, heads=2, layers=1, dropout=0,
                encoder=encoder, sed_head=True, masked_feature_head=True)
            view = tf.keras.Model(model.input, model.get_layer('masked_feature_prediction').output)
            inputs = dict(features=tf.ones((1,4,128)), valid_frames=tf.ones((1,4), dtype=tf.bool))
            with tf.GradientTape() as tape:
                predicted = view(inputs)
                loss = masked_feature_mse(tf.zeros_like(predicted), predicted,
                                         tf.ones((1,4), dtype=tf.bool), inputs['valid_frames'])
            gradients = tape.gradient(loss, model.trainable_variables)
            by_id = {id(v): g for v,g in zip(model.trainable_variables, gradients)}
            self.assertIsNotNone(by_id[id(model.get_layer('feature_projection').kernel)])
            self.assertIsNone(by_id[id(model.get_layer('sed_logits').kernel)])
            self.assertIsNone(by_id[id(model.get_layer('class_attention').queries)])
            self.assertEqual(inspector(inputs)[0].shape, (1,10))

    def test_training_resume_and_prediction(self):
        repository = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ['weak','val','real','unlabeled']:
                sf.write(root/f'{name}.wav', np.sin(np.arange(4000)*.1)*.1, 16000)
            (root/'weak.tsv').write_text('filename\tevent_labels\nweak.wav\tDog\n')
            for name in ['val','real']:
                (root/f'{name}.tsv').write_text(
                    f'filename\tonset\toffset\tevent_label\n{name}.wav\t0\t.12\tDog\n')
            (root/'unlabeled.tsv').write_text('filename\nunlabeled.wav\nval.wav\n')
            run = root/'run'
            env = dict(os.environ, TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1',
                       NUMBA_CACHE_DIR='/private/tmp/weaklab-masked-numba')
            base = [sys.executable,'train_clip_classifier.py','--audio-dir',str(root),
                '--metadata',str(root/'weak.tsv'),'--validation-audio-dir',str(root),
                '--validation-metadata',str(root/'val.tsv'),'--output-dir',str(run),
                '--epochs','1','--batch-size','2','--dimension','8','--layers','1',
                '--encoder','bigru','--heads','2','--dropout','0',
                '--include-unlabeled','--unlabeled-audio-dir',str(root),
                '--unlabeled-metadata',str(root/'unlabeled.tsv'),
                '--masked-feature-weight','.2','--mask-fraction','.4','--mask-span-frames','3']
            def execute(command):
                result = subprocess.run(command,cwd=repository,env=env,capture_output=True,text=True,timeout=180)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                return result
            # Clip + masked features must work without a SED head as well.
            execute(base)
            metrics = json.loads((run/'best_metrics.json').read_text())
            self.assertGreater(metrics['train_masked_feature_mse'], 0)
            self.assertAlmostEqual(metrics['train_objective'],
                                   metrics['train_bce']+.2*metrics['train_masked_feature_mse'],places=5)
            manifest = json.loads((run/'split_manifest.json').read_text())
            self.assertEqual(len(manifest['unlabeled_train']), 1)
            self.assertEqual(manifest['unlabeled_report']['excluded_overlap'], ['val.wav'])
            (root/'unlabeled.tsv').write_text('changed')
            execute([sys.executable,'train_clip_classifier.py','--resume',str(run),'--epochs','2'])
            result = execute([sys.executable,'predict_clip_classifier.py','--run-dir',str(run),
                              '--audio',str(root/'val.wav')])
            self.assertEqual(len(json.loads(result.stdout)['probabilities']),10)
            # Exercise all three tasks together with their independent heads.
            (root/'unlabeled.tsv').write_text('filename\nunlabeled.wav\n')
            combined = list(base)
            combined[combined.index('--output-dir')+1] = str(root/'combined')
            combined += ['--include-strong-real','--strong-real-task','sed',
                         '--strong-real-metadata',str(root/'real.tsv'),'--strong-real-audio-dir',str(root)]
            execute(combined)
            combined_metrics = json.loads((root/'combined'/'best_metrics.json').read_text())
            self.assertGreater(combined_metrics['train_sed_bce'], 0)
            self.assertGreater(combined_metrics['train_masked_feature_mse'], 0)
