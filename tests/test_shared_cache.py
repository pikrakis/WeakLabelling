import os
import json
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from clip_classifier.cache import atomic_save, legacy_cache_directories, reuse_legacy_features
from clip_classifier.data import extract_features, feature_key, training_statistics


class SharedCacheTests(unittest.TestCase):
    def test_legacy_reuse_does_not_extract_or_duplicate_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root/'audio.wav'
            sf.write(audio, np.sin(np.arange(2400)*.1), 16000)
            legacy = root/'outputs'/'old'/'feature_cache'
            expected = extract_features(audio, legacy)
            shared = root/'shared'
            with patch('clip_classifier.cache.DEFAULT_FEATURE_CACHE', root/'shared'):
                report = reuse_legacy_features(shared, legacy_cache_directories(root/'outputs'/'new'))
            self.assertEqual(report['linked'], 1)
            old_file = legacy/(feature_key(audio)+'.npy')
            new_file = shared/old_file.name
            self.assertEqual(old_file.stat().st_ino, new_file.stat().st_ino)
            with patch('clip_classifier.data.librosa.load', side_effect=AssertionError('re-extracted')):
                np.testing.assert_array_equal(extract_features(audio, shared), expected)
            self.assertEqual(reuse_legacy_features(shared,[legacy]), dict(linked=0,copied=0))

    def test_statistics_reused_and_invalidated_by_audio_set_or_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root/'a.wav', root/'b.wav']
            for index,path in enumerate(paths):
                sf.write(path,np.sin(np.arange(2400)*(.1+index*.01)),16000)
            records = [dict(path=str(path)) for path in paths]
            cache = root/'shared'
            first = training_statistics(records,cache)
            with patch('clip_classifier.data.extract_features', side_effect=AssertionError('statistics recomputed')):
                second = training_statistics(list(reversed(records)),cache)
            for a,b in zip(first,second):
                np.testing.assert_array_equal(a,b)
            training_statistics(records[:1],cache)
            self.assertEqual(len(list((cache/'statistics').glob('*.npz'))),2)
            old_key = feature_key(paths[0])
            info = paths[0].stat()
            os.utime(paths[0],ns=(info.st_atime_ns,info.st_mtime_ns+1000000000))
            self.assertNotEqual(feature_key(paths[0]),old_key)
            training_statistics(records,cache)
            self.assertEqual(len(list((cache/'statistics').glob('*.npz'))),3)

    def test_corrupt_feature_rebuilt_atomically(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root/'a.wav'
            sf.write(audio,np.zeros(2400),16000)
            cache = root/'cache'
            cache.mkdir()
            (cache/(feature_key(audio)+'.npy')).write_bytes(b'partial')
            actual = extract_features(audio,cache)
            self.assertEqual(actual.shape[1],128)
            self.assertTrue(np.isfinite(actual).all())
            self.assertFalse(list(cache.glob('.cache-*')))

    def test_preprocessing_change_invalidates_features(self):
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory)/'a.wav'
            sf.write(audio,np.zeros(2400),16000)
            first = feature_key(audio)
            from clip_classifier.data import FEATURE_CONFIG
            with patch.dict(FEATURE_CONFIG, feature_type='different'):
                self.assertNotEqual(first,feature_key(audio))


    def test_new_runs_reuse_normalization_and_resume_can_move_cache(self):
        repository = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ['train', 'val']:
                sf.write(root/f'{name}.wav', np.sin(np.arange(2400)*.1)*.1, 16000)
                (root/f'{name}.tsv').write_text(f'filename\tevent_labels\n{name}.wav\tDog\n')
            first_cache, second_cache = root/'cache1', root/'cache2'
            run = root/'run'
            env = dict(os.environ, TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1',
                       NUMBA_CACHE_DIR='/private/tmp/weaklab-cache-integration-numba')
            command = [sys.executable,'train_clip_classifier.py','--audio-dir',str(root),
                '--metadata',str(root/'train.tsv'),'--validation-audio-dir',str(root),
                '--validation-metadata',str(root/'val.tsv'),'--output-dir',str(run),
                '--feature-cache-dir',str(first_cache),'--epochs','1',
                '--batch-size','2','--dimension','8','--heads','2','--layers','1',
                '--feedforward','16','--dropout','0']
            def execute(args):
                result = subprocess.run(args,cwd=repository,env=env,capture_output=True,text=True,timeout=180)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                return result
            execute(command)
            self.assertFalse((run/'feature_cache').exists())
            original_normalization = (run/'normalization.npz').read_bytes()
            key = feature_key(root/'train.wav')+'.npy'
            execute([sys.executable,'train_clip_classifier.py','--resume',str(run),'--epochs','2',
                     '--feature-cache-dir',str(second_cache)])
            self.assertEqual(json.loads((run/'config.json').read_text())['feature_cache_dir'],str(second_cache.resolve()))
            self.assertEqual((run/'normalization.npz').read_bytes(),original_normalization)
            self.assertEqual((first_cache/key).stat().st_ino,(second_cache/key).stat().st_ino)
            command[command.index('--output-dir')+1] = str(root/'another-run')
            new_run = execute(command)
            self.assertIn('Reusing training normalization:',new_run.stdout)
