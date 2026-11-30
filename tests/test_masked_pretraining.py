import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import tensorflow as tf

from clip_classifier.data import recording_key
from clip_classifier.model import build_models
from clip_classifier.pretraining import encoder_view, load_pretrained_encoder


class MaskedPretrainingTests(unittest.TestCase):
    def test_pretrain_resume_transfer_and_supervised_run(self):
        repository = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = ['Yabcdefghijk_0.000_1.000.wav','Yabcdefghijk_1.000_2.000.wav',
                     'u2.wav','u3.wav','u4.wav','u5.wav']
            for index,name in enumerate(names+['weak.wav','val.wav']):
                sf.write(root/name,.1*np.sin(np.arange(2400)*(.1+index*.002)),16000)
            (root/'unlabeled.tsv').write_text('filename\n'+'\n'.join(names)+'\n')
            for name in ['weak','val']:
                (root/f'{name}.tsv').write_text(f'filename\tevent_labels\n{name}.wav\tDog\n')
            run = root/'pretrain'
            env = dict(os.environ,TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',
                       NUMBA_CACHE_DIR='/private/tmp/weaklab-pretrain-numba')
            args = [sys.executable,'train_clip_classifier.py','--masked-only',
                '--unlabeled-audio-dir',str(root),'--unlabeled-metadata',str(root/'unlabeled.tsv'),
                '--output-dir',str(run),'--feature-cache-dir',str(root/'cache'),
                '--encoder','bigru','--dimension','8','--layers','1','--dropout','0',
                '--batch-size','2','--epochs','1','--patience','5']
            def execute(command):
                result = subprocess.run(command,cwd=repository,env=env,capture_output=True,text=True,timeout=180)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                return result
            execute(args)
            config = json.loads((run/'config.json').read_text())
            self.assertEqual(config['checkpoint_selection'],'lowest_validation_masked_feature_mse')
            manifest = json.loads((run/'split_manifest.json').read_text())
            self.assertFalse({recording_key(r) for r in manifest['train']} &
                             {recording_key(r) for r in manifest['validation']})
            model = tf.keras.models.load_model(run/'best.keras',compile=False)
            self.assertNotIn('class_attention',[layer.name for layer in model.layers])
            self.assertNotIn('sed_logits',[layer.name for layer in model.layers])
            metrics = json.loads((run/'best_metrics.json').read_text())
            self.assertEqual(metrics['task_updates']['clip'],0)
            self.assertEqual(metrics['task_updates']['sed'],0)
            self.assertGreater(metrics['validation_masked_feature_mse'],0)
            (root/'unlabeled.tsv').write_text('changed')
            execute([sys.executable,'train_clip_classifier.py','--resume',str(run),'--epochs','2'])
            self.assertEqual(len((run/'history.jsonl').read_text().splitlines()),2)
            # Transfer weights exactly, while excluding the pretraining prediction head.
            settings = SimpleNamespace(**{key:config[key] for key in
                ['encoder','dimension','layers','heads','feedforward','dropout']})
            pretrained, mean, std, _ = load_pretrained_encoder(run,settings,[])
            target,_ = build_models(encoder='bigru',dimension=8,layers=1,dropout=0)
            encoder_view(target).set_weights(pretrained.get_weights())
            inputs = dict(features=tf.ones((1,5,128)),valid_frames=tf.ones((1,5),dtype=tf.bool))
            np.testing.assert_allclose(encoder_view(target)(inputs),pretrained(inputs),atol=1e-6)
            with self.assertRaisesRegex(ValueError,'overlaps'):
                load_pretrained_encoder(run,settings,[manifest['train'][0]])
            settings.dimension = 16
            with self.assertRaisesRegex(ValueError,'settings differ'):
                load_pretrained_encoder(run,settings,[])
            fine = root/'fine'
            execute([sys.executable,'train_clip_classifier.py','--audio-dir',str(root),
                '--metadata',str(root/'weak.tsv'),'--validation-audio-dir',str(root),
                '--validation-metadata',str(root/'val.tsv'),'--output-dir',str(fine),
                '--pretrained-encoder',str(run),'--encoder','bigru','--dimension','8',
                '--layers','1','--dropout','0','--batch-size','2','--epochs','1',
                '--feature-cache-dir',str(root/'cache')])
            with np.load(fine/'normalization.npz') as actual:
                np.testing.assert_array_equal(actual['mean'],mean)
                np.testing.assert_array_equal(actual['std'],std)
            self.assertTrue((fine/'best.keras').is_file())

    def test_rejects_supervised_flags_in_masked_only_mode(self):
        repository = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable,'train_clip_classifier.py','--masked-only',
            '--audio-dir','/unused','--output-dir','/unused'],cwd=repository,
            capture_output=True,text=True,timeout=30)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('does not use these supervised options',result.stderr)
