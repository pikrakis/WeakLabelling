"""Full-recording binary targets, split protection, and fine-tuning checks."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from event_oracle.data import prepare_recording_dataset


def write_metadata(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(['filename', 'event_labels'])
        writer.writerows(rows)


class RecordingDataTests(unittest.TestCase):
    def test_binary_targets_and_original_labels(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name in ('train_dog.wav', 'train_other.wav', 'val_dog.wav', 'val_other.wav'):
                (root/name).touch()
            write_metadata(root/'train.tsv', [('train_dog.wav', 'Dog,Speech'), ('train_other.wav', 'Speech')])
            write_metadata(root/'val.tsv', [('val_dog.wav', 'Dog'), ('val_other.wav', 'Cat')])
            split = prepare_recording_dataset(root, root/'train.tsv', root, root/'val.tsv', root/'run', 'Dog')
            self.assertEqual(split['labels'], ['Dog'])
            self.assertEqual(split['dataset_mode'], 'recordings')
            positive = next(r for r in split['train'] if r['labels'])
            self.assertEqual(positive['labels'], ['Dog'])
            self.assertEqual(set(positive['source_labels']), {'Dog', 'Speech'})
            self.assertTrue(all(p.is_symlink() for p in (root/'run/data/audio').iterdir()))
            # Same physical recording in both splits is rejected before output is written.
            with self.assertRaisesRegex(ValueError, 'overlap'):
                prepare_recording_dataset(root, root/'train.tsv', root, root/'train.tsv', root/'bad', 'Dog')
            self.assertFalse((root/'bad').exists())

    def test_youtube_overlap_and_optional_isolated_sources(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            names = ['Yabcdefghijk_0.0_10.0.wav', 'Yabcdefghijk_10.0_20.0.wav', 'other.wav', 'val.wav']
            for name in names:
                (root/name).touch()
            write_metadata(root/'train.tsv', [(names[0], 'Dog'), ('other.wav', 'Speech')])
            write_metadata(root/'val.tsv', [(names[1], 'Dog'), ('val.wav', 'Speech')])
            with self.assertRaisesRegex(ValueError, 'overlap'):
                prepare_recording_dataset(root, root/'train.tsv', root, root/'val.tsv', root/'bad', 'Dog')
            write_metadata(root/'val.tsv', [('val.wav', 'Dog'), (names[1], 'Speech')])
            write_metadata(root/'train.tsv', [('other.wav', 'Speech')])
            (root/'bank/Dog').mkdir(parents=True)
            (root/'bank/Dog/123_0.wav').touch()
            split = prepare_recording_dataset(root, root/'train.tsv', root, root/'val.tsv',
                                              root/'mixed', 'Dog', soundbank=root/'bank')
            self.assertEqual(len(split['train']), 2)
            self.assertEqual({r['source'] for r in split['train']}, {'real_train', 'isolated'})
            self.assertEqual({r['source'] for r in split['validation']}, {'real_validation'})


class FineTuneTests(unittest.TestCase):
    def test_cli_fine_tuning_preserves_normalization_and_original_checkpoint(self):
        import soundfile as sf
        from clip_classifier.data import FEATURE_CONFIG
        from clip_classifier.model import build_models
        from event_oracle.model import EventOracle
        repository = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            initial = root/'initial'
            (initial/'model').mkdir(parents=True)
            settings = dict(encoder='bigru', dimension=8, layers=1, heads=4, feedforward=32, dropout=0.)
            model, _ = build_models(classes=1, **settings)
            model.save(initial/'model/best.keras')
            checksum = hashlib.sha256((initial/'model/best.keras').read_bytes()).hexdigest()
            (initial/'oracle.json').write_text(json.dumps(dict(model_dir='model', labels=['Dog'], target_class='Dog')))
            (initial/'model/config.json').write_text(json.dumps(dict(labels=['Dog'], features=FEATURE_CONFIG, **settings)))
            mean = np.linspace(-60, -40, 128).astype('float32')
            std = np.full(128, 10., dtype='float32')
            np.savez(initial/'model/normalization.npz', mean=mean, std=std)
            for split in ('train', 'validation'):
                rows = []
                for i, label in enumerate(('Dog', 'Speech')):
                    name = f'{split}_{i}.wav'
                    sf.write(root/name, .1*np.sin(np.arange(3200)*(.05+.03*i)), 16000)
                    rows.append((name, label))
                write_metadata(root/f'{split}.tsv', rows)
            run = root/'oracle'
            command = [sys.executable, 'train_oracle.py', '--target-class', 'Dog',
                '--initialize-from', str(initial), '--audio-dir', str(root), '--metadata', str(root/'train.tsv'),
                '--validation-audio-dir', str(root), '--validation-metadata', str(root/'validation.tsv'),
                '--output-dir', str(run), '--feature-cache-dir', str(root/'cache'), '--epochs', '1',
                '--batch-size', '2', '--validation-batch-size', '2']
            result = subprocess.run(command, cwd=repository,
                env=dict(os.environ, TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1'),
                capture_output=True, text=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            oracle = EventOracle(run)
            np.testing.assert_array_equal(oracle.mean, mean)
            np.testing.assert_array_equal(oracle.std, std)
            self.assertEqual(oracle.model.output_shape[-1], 1)
            self.assertEqual(oracle.predict_audio(root/'validation_0.wav').shape, (1, 1))
            config = json.loads((run/'model/config.json').read_text())
            self.assertEqual(config['dimension'], 8)
            self.assertEqual(config['layers'], 1)
            self.assertEqual(config['positive_weight'], 1.)
            baseline = json.loads((run/'model/initial_validation.json').read_text())
            best = json.loads((run/'model/best_metrics.json').read_text())
            self.assertLessEqual(best['validation_bce'], baseline['validation_bce'])
            self.assertTrue({'tp', 'fp', 'fn', 'tn', 'brier'}.issubset(best))
            self.assertEqual(hashlib.sha256((initial/'model/best.keras').read_bytes()).hexdigest(), checksum)


if __name__ == '__main__':
    unittest.main()
