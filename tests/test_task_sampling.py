import itertools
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
import tensorflow as tf

from clip_classifier.task_sampling import PersistentTaskSampler, task_rounds
from clip_classifier import model as registered_model_layers


class TaskSamplingTests(unittest.TestCase):
    @staticmethod
    def records(size):
        return [dict(filename=f'{i}.wav', path=f'/audio/{i}.wav') for i in range(size)]

    def test_without_replacement_cursor_resume_and_reshuffle(self):
        records = self.records(11)
        sampler = PersistentTaskSampler(records, 3, 42)
        first_epoch = np.concatenate([sampler.next_indices() for _ in range(2)])
        state = json.loads(json.dumps(sampler.state_dict()))
        restored = PersistentTaskSampler(records, 3, 42, state)
        second_epoch = np.concatenate([sampler.next_indices() for _ in range(2)])
        restored_epoch = np.concatenate([restored.next_indices() for _ in range(2)])
        np.testing.assert_array_equal(second_epoch, restored_epoch)
        self.assertEqual(len(set(np.r_[first_epoch, second_epoch])), 11)
        self.assertEqual(len(first_epoch)+len(second_epoch), 11)
        self.assertEqual(sampler.position, 11)
        next_batch = sampler.next_indices()
        self.assertEqual(sampler.cycle, 1)
        self.assertEqual(len(next_batch), 3)
        self.assertFalse(np.array_equal(sampler.order, np.asarray(state['order'])))
        np.testing.assert_array_equal(next_batch, restored.next_indices())

    def test_scheduling_and_short_auxiliary_pool(self):
        sed = itertools.count()
        masked = itertools.count()
        rounds = list(task_rounds(iter(range(4)), sed, masked, 'balanced'))
        self.assertEqual(len(rounds), 4)
        self.assertEqual(next(sed), 4)  # no hidden look-ahead after clip exhaustion
        self.assertEqual(next(masked), 4)
        exhaustive = list(task_rounds(iter(range(2)), iter(range(5)), None, 'exhaustive'))
        self.assertEqual(len(exhaustive), 5)
        self.assertIsNone(exhaustive[-1][0])
        sampler = PersistentTaskSampler(self.records(2), 3, 7)
        for _ in range(5):
            self.assertEqual(set(sampler.next_indices()), {0,1})
        self.assertEqual(sampler.cycle, 4)

    def test_rejects_changed_source_and_invalid_cursor(self):
        records = self.records(5)
        state = PersistentTaskSampler(records, 2, 42).state_dict()
        with self.assertRaises(ValueError):
            PersistentTaskSampler(list(reversed(records)), 2, 42, state)
        with self.assertRaises(ValueError):
            PersistentTaskSampler(records, 3, 42, state)
        state['position'] = 6
        with self.assertRaises(ValueError):
            PersistentTaskSampler(records, 2, 42, state)

    def test_balanced_training_counts_and_exact_resume(self):
        repository = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weak = ['w0.wav','w1.wav','w2.wav']
            sed = [f's{i}.wav' for i in range(5)]
            unlabeled = [f'u{i}.wav' for i in range(7)]
            for index, name in enumerate(weak+sed+unlabeled+['val.wav']):
                sf.write(root/name, .1*np.sin(np.arange(2400)*(.1+index*.001)), 16000)
            (root/'weak.tsv').write_text('filename\tevent_labels\n'+
                ''.join(f'{name}\tDog\n' for name in weak))
            (root/'sed.tsv').write_text('filename\tonset\toffset\tevent_label\n'+
                ''.join(f'{name}\t0\t.1\tDog\n' for name in sed))
            (root/'val.tsv').write_text('filename\tonset\toffset\tevent_label\nval.wav\t0\t.1\tDog\n')
            (root/'unlabeled.tsv').write_text('filename\n'+'\n'.join(unlabeled)+'\n')
            run = root/'run'
            env = dict(os.environ, TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',
                       NUMBA_CACHE_DIR='/private/tmp/weaklab-task-numba')
            command = [sys.executable,'train_clip_classifier.py','--audio-dir',str(root),
                '--metadata',str(root/'weak.tsv'),'--validation-audio-dir',str(root),
                '--validation-metadata',str(root/'val.tsv'),'--output-dir',str(run),
                '--epochs','1','--batch-size','2','--dimension','8','--layers','1',
                '--heads','2','--feedforward','16','--dropout','0','--task-sampling','balanced',
                '--include-strong-real','--strong-real-task','sed','--strong-real-audio-dir',str(root),
                '--strong-real-metadata',str(root/'sed.tsv'),'--include-unlabeled',
                '--unlabeled-audio-dir',str(root),'--unlabeled-metadata',str(root/'unlabeled.tsv'),
                '--masked-feature-weight','.2']
            def execute(args):
                result = subprocess.run(args,cwd=repository,env=env,capture_output=True,text=True,timeout=180)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            def state(path):
                with zipfile.ZipFile(path/'last.keras') as archive:
                    return json.loads(archive.read('training_state.json'))
            execute(command)
            first = state(run)
            self.assertEqual(first['task_sampling_state']['sed']['position'], 4)
            self.assertEqual(first['task_sampling_state']['masked']['position'], 4)
            self.assertEqual(first['history'][0]['task_updates'],dict(clip=2,sed=2,masked=2))
            execute([sys.executable,'train_clip_classifier.py','--resume',str(run),'--epochs','2'])
            resumed = state(run)
            second = resumed['history'][1]
            self.assertEqual(second['task_updates'],dict(clip=2,sed=2,masked=2))
            self.assertEqual(second['task_samples_drawn'],dict(clip=3,sed=3,masked=3))
            self.assertEqual(resumed['task_sampling_state']['sed']['cycle'], 1)
            self.assertEqual(resumed['task_sampling_state']['sed']['position'], 2)
            self.assertEqual(resumed['task_sampling_state']['masked']['position'], 7)
            self.assertAlmostEqual(sum(v['train_bce'] for v in second['sed_classes'].values()),
                                   second['train_sed_bce'],places=5)
            self.assertAlmostEqual(second['train_objective'],second['train_bce']+
                                   second['train_sed_bce']+.2*second['train_masked_feature_mse'],places=5)
            uninterrupted = root/'uninterrupted'
            command[command.index('--output-dir')+1] = str(uninterrupted)
            command[command.index('--epochs')+1] = '2'
            execute(command)
            final = state(uninterrupted)
            self.assertEqual(resumed['task_sampling_state'], final['task_sampling_state'])
            for key in ['train_bce','train_sed_bce','train_masked_feature_mse','validation_bce']:
                self.assertAlmostEqual(second[key],final['history'][1][key],places=6)
            one = tf.keras.models.load_model(run/'last.keras', compile=False)
            two = tf.keras.models.load_model(uninterrupted/'last.keras', compile=False)
            for actual, expected in zip(one.trainable_variables,two.trainable_variables):
                np.testing.assert_allclose(actual.numpy(),expected.numpy(),atol=1e-6)
