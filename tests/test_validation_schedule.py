"""Validation delay must survive resume and leave training checkpoints usable."""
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


class ValidationScheduleTests(unittest.TestCase):
    def test_delayed_validation_and_resume(self):
        repository = Path(__file__).resolve().parents[1]
        env = dict(os.environ, TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1')
        for mode in ('sed', 'joint', 'masked'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                audio = np.sin(np.arange(4000) * .1).astype(np.float32) * .1
                sf.write(root/'train.wav', audio, 16000)
                # Any attempt to read validation audio during epoch 1 must fail.
                (root/'val.wav').write_bytes(b'validation audio is intentionally unavailable')
                (root/'strong.tsv').write_text(
                    'filename\tonset\toffset\tevent_label\ntrain.wav\t.024\t.12\tSpeech\n')
                (root/'val.tsv').write_text(
                    'filename\tonset\toffset\tevent_label\nval.wav\t.024\t.12\tSpeech\n')
                (root/'weak.tsv').write_text('filename\tevent_labels\ntrain.wav\tSpeech\n')
                (root/'unlabeled.tsv').write_text('filename\ntrain.wav\n')
                run = root/'run'
                command = [
                    sys.executable, 'train_clip_classifier.py', '--output-dir', str(run),
                    '--validation-audio-dir', str(root), '--validation-metadata', str(root/'val.tsv'),
                    '--validation-start-epoch', '2', '--patience', '1', '--epochs', '1',
                    '--batch-size', '1', '--dimension', '8', '--layers', '1',
                    '--heads', '2', '--feedforward', '16', '--dropout', '0',
                    '--feature-cache-dir', str(root/'cache')]
                if mode == 'masked':
                    command += ['--masked-only', '--unlabeled-audio-dir', str(root),
                                '--unlabeled-metadata', str(root/'unlabeled.tsv')]
                else:
                    command += [
                        '--include-strong-real', '--strong-real-task', 'sed',
                        '--strong-real-audio-dir', str(root),
                        '--strong-real-metadata', str(root/'strong.tsv'),
                        '--sed-head', 'autoregressive', '--sed-hidden-units', '8',
                        '--sed-agreement-weight', '.1', '--sed-negative-agreement-weight', '.1',
                        '--sed-mixed-pair-weight', '.1']
                    if mode == 'sed':
                        command += ['--sed-only']
                    else:
                        command += ['--audio-dir', str(root), '--metadata', str(root/'weak.tsv'),
                                    '--select-by-sed-validation']

                def execute(arguments):
                    result = subprocess.run(arguments, cwd=repository, env=env,
                                            capture_output=True, text=True, timeout=180)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

                execute(command)
                self.assertFalse((run/'best.keras').exists())
                with zipfile.ZipFile(run/'last.keras') as archive:
                    state = json.loads(archive.read('training_state.json'))
                self.assertEqual(state['completed_epochs'], 1)
                self.assertEqual(state['bad_epochs'], 0)
                first = state['history'][0]
                self.assertFalse(first['validation_performed'])
                self.assertFalse(first['is_new_best'])
                self.assertNotIn('validation_objective', first)
                self.assertTrue(np.isfinite(first['train_objective']))

                sf.write(root/'val.wav', audio, 16000)
                execute([sys.executable, 'train_clip_classifier.py', '--resume', str(run), '--epochs', '3'])
                history = [json.loads(line) for line in (run/'history.jsonl').read_text().splitlines()]
                self.assertEqual(len(history), 3)
                self.assertEqual([row['validation_performed'] for row in history], [False, True, True])
                self.assertTrue(history[1]['is_new_best'])
                best = json.loads((run/'best_metrics.json').read_text())
                self.assertIn(best['epoch'], (2, 3))
                key = 'validation_masked_feature_mse' if mode == 'masked' else 'validation_sed_bce'
                self.assertEqual(best[key], min(row[key] for row in history if key in row))


if __name__ == '__main__':
    unittest.main()
