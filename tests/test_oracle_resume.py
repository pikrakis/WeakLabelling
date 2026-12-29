"""Compare uninterrupted oracle training against an epoch-boundary resume."""
import hashlib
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


class OracleResumeTests(unittest.TestCase):
    def test_cli_resume_preserves_training_trajectory(self):
        from clip_classifier.checkpoint import load_checkpoint
        import clip_classifier.model  # Register custom layers.
        repository = Path(__file__).resolve().parents[1]
        environment = dict(os.environ, TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1',
                           TF_ENABLE_ONEDNN_OPTS='0')
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            bank = root/'bank'
            for i, label in enumerate(('Dog', 'Speech')):
                (bank/label).mkdir(parents=True)
                for j in range(4):
                    sf.write(bank/label/f'{1000+100*i+j}_0.wav',
                             .1*np.sin(np.arange(3200)*(.04+.02*i+.001*j)), 16000)
            full, split = root/'full', root/'split'
            base = [sys.executable, 'train_oracle.py', '--soundbank', str(bank), '--target-class', 'Dog',
                '--validation-fraction', '.25', '--encoder', 'bigru', '--dimension', '8', '--layers', '1',
                '--dropout', '.2', '--class-weighting', 'balanced', '--batch-size', '2',
                '--validation-batch-size', '2', '--patience', '10', '--seed', '19',
                '--feature-cache-dir', str(root/'cache')]

            def run(arguments, success=True):
                result = subprocess.run(arguments, cwd=repository, env=environment,
                                        capture_output=True, text=True, timeout=90)
                if success:
                    self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
                return result

            run(base+['--output-dir', str(full), '--epochs', '2'])
            run(base+['--output-dir', str(split), '--epochs', '1'])
            normalization = hashlib.sha256((split/'model/normalization.npz').read_bytes()).hexdigest()
            manifest = (split/'data/split_manifest.json').read_bytes()
            with zipfile.ZipFile(split/'model/last.keras') as archive:
                before = json.loads(archive.read('training_state.json'))
            self.assertEqual(before['completed_epochs'], 1)
            # Reporting files from an interrupted next epoch are not authoritative.
            (split/'model/history.json').write_text('interrupted')
            (split/'model/best_metrics.json').write_text('interrupted')
            resumed = run([sys.executable, 'train_oracle.py', '--resume', str(split), '--epochs', '2'])
            self.assertIn('Resuming after epoch 1; next epoch=2; optimizer updates=3', resumed.stdout)
            self.assertIn('Epoch 2/2', resumed.stdout)
            self.assertNotIn('Before training', resumed.stdout)
            full_model, expected = load_checkpoint(full/'model')
            split_model, actual = load_checkpoint(split/'model')
            self.assertEqual(actual['completed_epochs'], 2)
            self.assertEqual(actual['history'], expected['history'])
            self.assertEqual(actual['bad_epochs'], expected['bad_epochs'])
            self.assertEqual(actual['best_validation_bce'], expected['best_validation_bce'])
            self.assertEqual(int(split_model.optimizer.iterations.numpy()), 6)
            for a, b in zip(full_model.variables, split_model.variables):
                np.testing.assert_array_equal(a.numpy(), b.numpy())
            for a, b in zip(full_model.optimizer.variables, split_model.optimizer.variables):
                np.testing.assert_array_equal(a.numpy(), b.numpy())
            history = json.loads((split/'model/history.json').read_text())
            self.assertEqual([r['epoch'] for r in history], [1, 2])
            self.assertEqual(hashlib.sha256((split/'model/normalization.npz').read_bytes()).hexdigest(), normalization)
            self.assertEqual((split/'data/split_manifest.json').read_bytes(), manifest)
            self.assertEqual(json.loads((split/'model/best_metrics.json').read_text()),
                             json.loads((full/'model/best_metrics.json').read_text()))
            # Objective overrides and legacy checkpoints fail explicitly.
            rejected = run([sys.executable, 'train_oracle.py', '--resume', str(split),
                            '--class-weighting', 'none'], success=False)
            self.assertIn('all other settings come from the saved run', rejected.stderr)
            legacy = root/'legacy'
            (legacy/'model').mkdir(parents=True)
            rejected = run([sys.executable, 'train_oracle.py', '--resume', str(legacy)], success=False)
            self.assertIn('best.keras alone cannot provide exact resume', rejected.stderr)


if __name__ == '__main__':
    unittest.main()
