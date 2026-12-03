"""Small end-to-end check; generated audio only, never the research dataset."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np
import soundfile as sf
from clip_classifier.data import LABELS


class TrainingSmokeTest(unittest.TestCase):
    def test_train_save_reload_and_predict(self):
        repository = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = ['filename\tevent_labels']
            validation_rows = ['filename\tevent_labels']
            for index in range(30):
                time = np.arange(4000 + (index % 6) * 400) / 16000
                sf.write(root / f'clip{index}.wav', 0.1 * np.sin(2 * np.pi * (200 + 50 * index) * time), 16000)
                row = f'clip{index}.wav\t{LABELS[index % 10]}'
                (rows if index < 20 else validation_rows).append(row)
            metadata = root / 'weak.tsv'
            metadata.write_text('\n'.join(rows) + '\n')
            validation_metadata = root / 'validation.tsv'
            validation_metadata.write_text('\n'.join(validation_rows) + '\n')
            run = root / 'run'
            env = dict(os.environ, TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1',
                       NUMBA_CACHE_DIR=str(root / 'numba'))
            command = [sys.executable, 'train_clip_classifier.py', '--audio-dir', str(root),
                       '--metadata', str(metadata), '--output-dir', str(run), '--epochs', '1',
                       '--batch-size', '10', '--dimension', '16', '--heads', '2', '--layers', '1',
                       '--validation-audio-dir', str(root), '--validation-metadata', str(validation_metadata),
                       '--feedforward', '32', '--dropout', '0', '--threshold', '0.7',
                       '--queries-per-class', '3', '--cross-class-orthogonality-weight', '0.4', '--context-source', 'input']
            trained = subprocess.run(command, cwd=repository, env=env, capture_output=True, text=True, timeout=180)
            self.assertEqual(trained.returncode, 0, trained.stdout + trained.stderr)
            self.assertTrue((run / 'best.keras').exists())
            metrics = json.loads((run / 'best_metrics.json').read_text())
            self.assertTrue(np.isfinite(metrics['validation_bce']))
            self.assertGreater(metrics['train_weighted_cross_class_orthogonality'], 0)
            self.assertGreater(metrics['validation_weighted_cross_class_orthogonality'], 0)
            self.assertEqual(json.loads((run / 'config.json').read_text())['cross_class_orthogonality_weight'], .4)
            self.assertIn('Best so far: epoch 1', trained.stdout)
            self.assertIn('[NEW BEST]', trained.stdout)
            self.assertEqual(metrics['best_epoch'], 1)
            self.assertEqual(metrics['best_validation_bce'], metrics['validation_bce'])
            self.assertAlmostEqual(sum(v['validation_bce'] for v in metrics['classes'].values()),
                                   metrics['validation_bce'], places=5)
            self.assertAlmostEqual(sum(v['train_bce'] for v in metrics['classes'].values()),
                                   metrics['train_bce'], places=5)
            self.assertIn('Actual+', trained.stdout)
            self.assertIn('precision', next(iter(metrics['classes'].values())))
            self.assertEqual({v['training_positive_draws'] for v in metrics['classes'].values()}, {2})
            self.assertEqual(metrics['training_samples_drawn'], 20)
            self.assertEqual(metrics['threshold'], 0.7)
            self.assertEqual(json.loads((run / 'config.json').read_text())['queries_per_class'], 3)
            self.assertEqual(json.loads((run / 'config.json').read_text())['batch_sampling'], 'shuffle')
            self.assertEqual(json.loads((run / 'config.json').read_text())['threshold'], 0.7)
            self.assertEqual(json.loads((run / 'history.jsonl').read_text().splitlines()[0])['threshold'], 0.7)
            manifest = json.loads((run / 'split_manifest.json').read_text())
            self.assertFalse({r['filename'] for r in manifest['train']} &
                             {r['filename'] for r in manifest['validation']})
            attention = root / 'attention.npz'
            predicted = subprocess.run([sys.executable, 'predict_clip_classifier.py', '--run-dir', str(run),
                                        '--audio', str(root / 'clip0.wav'), '--attention-output', str(attention),
                                        '--threshold', '0.7'],
                                       cwd=repository, env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(predicted.returncode, 0, predicted.stdout + predicted.stderr)
            result = json.loads(predicted.stdout)
            self.assertEqual(result['threshold'], 0.7)
            probabilities = result['probabilities']
            self.assertEqual(len(probabilities), 10)
            self.assertTrue(all(0 <= probability <= 1 for probability in probabilities.values()))
            self.assertEqual(result['predictions'], {label: p >= 0.7 for label, p in probabilities.items()})
            with np.load(attention) as output:
                self.assertEqual(output['weights'].shape[1], 10)
                self.assertEqual(output['weights'].shape[2], 3)
                self.assertEqual(int(output['queries_per_class']), 3)
                np.testing.assert_allclose(output['weights'].sum(axis=0), np.ones((10,3)), atol=1e-6)
            repeated = subprocess.run(command, cwd=repository, env=env, capture_output=True, text=True, timeout=30)
            self.assertNotEqual(repeated.returncode, 0)
            self.assertIn('existing runs are never overwritten', repeated.stderr)
            with zipfile.ZipFile(run/'last.keras') as archive:
                state=json.loads(archive.read('training_state.json'))
            self.assertEqual(state['completed_epochs'],1)
            resumed=subprocess.run([sys.executable,'train_clip_classifier.py','--resume',str(run),
                                    '--epochs','2','--patience','5'],cwd=repository,env=env,
                                   capture_output=True,text=True,timeout=180)
            self.assertEqual(resumed.returncode,0,resumed.stdout+resumed.stderr)
            self.assertIn('Resuming after epoch 1; optimizer updates=2',resumed.stdout)
            self.assertIn('Epoch 2/2',resumed.stdout)
            self.assertEqual([json.loads(line)['epoch'] for line in (run/'history.jsonl').read_text().splitlines()],[1,2])
            with zipfile.ZipFile(run/'last.keras') as archive:
                state=json.loads(archive.read('training_state.json'))
            self.assertEqual(state['completed_epochs'],2)
            self.assertEqual(state['patience'],5)
            forbidden=subprocess.run([sys.executable,'train_clip_classifier.py','--resume',str(run),
                                      '--dimension','32'],cwd=repository,env=env,capture_output=True,text=True,timeout=30)
            self.assertNotEqual(forbidden.returncode,0)
            self.assertIn('only --epochs and --patience',forbidden.stderr)
            # Negligible learning rate keeps validation loss unchanged: patience=1
            # must stop after the first non-improving epoch and retain that counter.
            patience_run=root/'patience-run'
            patience_command=list(command)
            patience_command[patience_command.index('--output-dir')+1]=str(patience_run)
            patience_command[patience_command.index('--epochs')+1]='5'
            patience_command.extend(['--patience','1','--learning-rate','1e-40'])
            stopped=subprocess.run(patience_command,cwd=repository,env=env,capture_output=True,text=True,timeout=180)
            self.assertEqual(stopped.returncode,0,stopped.stdout+stopped.stderr)
            self.assertIn('Early stopping',stopped.stdout)
            self.assertEqual(stopped.stdout.count('Best so far: epoch 1'),2)
            with zipfile.ZipFile(patience_run/'last.keras') as archive:
                stopping_state=json.loads(archive.read('training_state.json'))
            self.assertEqual(stopping_state['completed_epochs'],2)
            self.assertEqual(stopping_state['bad_epochs'],1)
            continued=subprocess.run([sys.executable,'train_clip_classifier.py','--resume',str(patience_run),
                                      '--patience','2'],cwd=repository,env=env,capture_output=True,text=True,timeout=180)
            self.assertEqual(continued.returncode,0,continued.stdout+continued.stderr)
            with zipfile.ZipFile(patience_run/'last.keras') as archive:
                stopping_state=json.loads(archive.read('training_state.json'))
            self.assertEqual(stopping_state['completed_epochs'],3)
            self.assertEqual(stopping_state['bad_epochs'],2)
            bigru_run = root / 'bigru-run'
            bigru_command = list(command)
            bigru_command[bigru_command.index('--output-dir')+1] = str(bigru_run)
            bigru_command.extend(['--encoder','bigru','--query-aggregation','sum',
                                  '--orthogonality-weight','0.1','--normalize-queries',
                                  '--attention-smoothness-weight','0.5',
                                  '--speech-head','mlp','--speech-hidden-units','16'])
            bigru_trained = subprocess.run(bigru_command,cwd=repository,env=env,capture_output=True,text=True,timeout=180)
            self.assertEqual(bigru_trained.returncode,0,bigru_trained.stdout+bigru_trained.stderr)
            self.assertEqual(json.loads((bigru_run/'config.json').read_text())['encoder'],'bigru')
            self.assertTrue(json.loads((bigru_run/'config.json').read_text())['normalize_queries'])
            self.assertEqual(json.loads((bigru_run/'config.json').read_text())['speech_head'],'mlp')
            regularized_metrics=json.loads((bigru_run/'best_metrics.json').read_text())
            self.assertGreater(regularized_metrics['train_weighted_orthogonality'],0)
            self.assertGreater(regularized_metrics['train_weighted_attention_smoothness'],0)
            self.assertGreaterEqual(regularized_metrics['validation_weighted_attention_smoothness'],0)
            self.assertAlmostEqual(regularized_metrics['train_objective'],regularized_metrics['train_bce']+
                                   regularized_metrics['train_weighted_orthogonality']+
                                   regularized_metrics['train_weighted_attention_smoothness']+
                                   regularized_metrics['train_weighted_cross_class_orthogonality'],places=6)
            self.assertAlmostEqual(regularized_metrics['validation_objective'],regularized_metrics['validation_bce']+
                                   regularized_metrics['validation_weighted_orthogonality']+
                                   regularized_metrics['validation_weighted_attention_smoothness']+
                                   regularized_metrics['validation_weighted_cross_class_orthogonality'],places=6)
            bigru_predicted = subprocess.run([sys.executable,'predict_clip_classifier.py',
                '--run-dir',str(bigru_run),'--audio',str(root/'clip0.wav'),
                '--attention-output',str(root/'speech-attention.npz')],
                cwd=repository,env=env,capture_output=True,text=True,timeout=120)
            self.assertEqual(bigru_predicted.returncode,0,bigru_predicted.stdout+bigru_predicted.stderr)
            self.assertEqual(len(json.loads(bigru_predicted.stdout)['probabilities']),10)
            with np.load(root/'speech-attention.npz') as output:
                self.assertEqual(output['weights'].shape[1],9)
                np.testing.assert_array_equal(output['labels'],LABELS[1:])


if __name__ == '__main__':
    unittest.main()
