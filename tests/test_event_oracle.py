"""One local end-to-end check of preparation, training, and oracle queries."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import librosa
import numpy as np
import soundfile as sf

from clip_classifier.data import waveform_features
from event_oracle.model import EventOracle


class EventOracleTests(unittest.TestCase):
    def test_grouped_training_and_variable_length_predictions(self):
        repository = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            bank = root/'foreground'
            for category, label in enumerate(('Speech', 'Dog', 'Background')):
                folder = bank/label
                folder.mkdir(parents=True)
                for source in range(4):
                    for variant, length in enumerate((3200, 4800)):
                        audio = .1*np.sin(np.arange(length)*(.04+.02*category))
                        sf.write(folder/f'{1000+100*category+source}_{variant}_nOn.wav', audio, 16000)
            # One physical source referenced by two class folders has both labels.
            (bank/'Dog/1000_alias.wav').symlink_to(bank/'Speech/1000_0_nOn.wav')
            run = root/'oracle'
            env = dict(os.environ, TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1')
            command = [
                sys.executable, 'train_oracle.py', '--soundbank', str(bank),
                '--output-dir', str(run), '--target-class', 'Dog', '--validation-fraction', '.4',
                '--encoder', 'bigru', '--dimension', '8', '--layers', '1',
                '--dropout', '0', '--epochs', '1', '--batch-size', '4',
                '--validation-batch-size', '4', '--feature-cache-dir', str(root/'cache')]
            result = subprocess.run(command, cwd=repository, env=env,
                                    capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            manifest = json.loads((run/'data/split_manifest.json').read_text())
            self.assertTrue({r['group'] for r in manifest['train']}.isdisjoint(
                {r['group'] for r in manifest['validation']}))
            records = manifest['train']+manifest['validation']
            self.assertEqual(len(records), 24)
            self.assertTrue(all(r['labels'] in ([], ['Dog']) for r in records))
            self.assertTrue(any(r['labels'] == ['Dog'] for r in records))
            self.assertTrue(any(not r['labels'] for r in records))
            self.assertTrue(all(path.is_symlink() for path in (run/'data/audio').iterdir()))
            oracle = EventOracle(run)
            self.assertEqual(oracle.labels, ['Dog'])
            self.assertEqual(oracle.model.output_shape[-1], 1)
            config = json.loads((run/'model/config.json').read_text())
            self.assertEqual(config['objective'], 'binary_one_vs_all')
            self.assertFalse(oracle.model.trainable)
            paths = [bank/'Dog/1100_0_nOn.wav', bank/'Dog/1100_1_nOn.wav']
            sequences = []
            for path in paths:
                audio, _ = librosa.load(path, sr=16000, mono=True)
                sequences.append(waveform_features(audio))
            together = oracle.predict_features(sequences)
            self.assertEqual(together.shape, (2, 1))
            self.assertTrue(np.isfinite(together).all())
            self.assertTrue(((together >= 0) & (together <= 1)).all())
            np.testing.assert_allclose(oracle.predict_features(sequences[0])[0], together[0], atol=1e-5)
            np.testing.assert_allclose(oracle.predict_audio(paths), together, atol=1e-5)
            np.testing.assert_allclose(oracle.score_class(sequences, 'Dog'), together[:, 0], atol=1e-5)
            joined = np.concatenate([sequences[0][:2], sequences[0][-2:]])
            self.assertEqual(oracle.score_class(joined, 'Dog').shape, (1,))


if __name__ == '__main__':
    unittest.main()
