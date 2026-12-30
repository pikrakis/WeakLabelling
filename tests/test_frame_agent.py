"""Single-frame transitions, terminal rewards, memory, and exact resume."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import numpy as np

from frame_agent.environment import FrameEpisode, EpisodeConfig, detected_classes


class VectorOracle:
    labels = ['Dog', 'Speech', 'Cat']

    def __init__(self, scores):
        self.scores = iter(scores)
        self.calls = []

    def predict_features(self, features):
        self.calls.append(features.copy())
        return np.asarray([next(self.scores)], dtype=np.float32)


class EpisodeTests(unittest.TestCase):
    def test_default_allows_more_than_32_removals(self):
        config = EpisodeConfig()
        self.assertEqual(config.max_removals, 0)
        e = FrameEpisode(np.zeros((40, 128)), VectorOracle([[.7, .1, .2]]*40),
                         config, labels=[1, 0, 0])
        for _ in range(39):
            self.assertTrue(e.can_remove)
            e.remove(0)
        self.assertEqual(e.steps, 39)
        self.assertEqual(len(e.features), 1)
        self.assertFalse(e.can_remove)
        self.assertEqual(e.stop(), 1.)

    def test_cli_default_has_no_cap(self):
        from train_frame_agent import arguments
        with tempfile.TemporaryDirectory() as work:
            command = ['train_frame_agent.py']
            for name in ('oracle-dir', 'audio-dir', 'metadata', 'validation-audio-dir',
                         'validation-metadata', 'output-dir'):
                command.extend(['--'+name, str(Path(work)/name)])
            with patch.object(sys, 'argv', command):
                self.assertEqual(arguments().max_removals, 0)

    def test_only_final_outcome_counts_and_one_frame_is_removed(self):
        features = np.arange(6*128, dtype=np.float32).reshape(6, 128)
        oracle = VectorOracle([[.8, .1, .1], [.1, .8, .1], [.1, .1, .8]])
        e = FrameEpisode(features, oracle, EpisodeConfig(max_removals=3), labels=[1, 0, 1])
        self.assertEqual(e.remove(2), 0.)
        self.assertEqual(e.remove(2), 0.)
        np.testing.assert_array_equal(e.features, features[[0, 1, 4, 5]])
        self.assertEqual([t['original_frame_index'] for t in e.trace], [2, 3])
        self.assertEqual(len(oracle.calls), 3)  # Initial plus exactly one call per removal.
        self.assertEqual(e.stop(), 1.)  # Intermediate false positive Speech is not accumulated.
        self.assertEqual(e.trace[-1]['detected_classes'], ['Cat'])
        self.assertEqual(len(oracle.calls), 3)  # STOP uses the current oracle vector.
        with self.assertRaises(ValueError):
            e.remove(0)
        self.assertNotIn('labels', e.observe())
        self.assertNotIn('reward', e.observe())

    def test_reward_uniqueness_false_positives_and_strict_threshold(self):
        e = FrameEpisode(np.zeros((4, 128)), VectorOracle([[.7, .8, .5]]*3),
                         EpisodeConfig(detection_threshold=.5), labels=[1, 0, 1])
        e.remove(0); e.remove(0)
        self.assertEqual(e.stop(), 0.)  # Dog +1 once, Speech -1 once, Cat equals threshold: absent.
        np.testing.assert_array_equal(detected_classes([.5, .6, .1], e.config), [False, True, False])
        inference = FrameEpisode(np.zeros((2, 128)), VectorOracle([[.7, .8, .5], [.1, .2, .7]]), EpisodeConfig())
        self.assertIsNone(inference.remove(0))
        self.assertFalse(inference.can_remove)
        self.assertIsNone(inference.stop())
        self.assertTrue(all(t['reward'] is None for t in inference.trace))


class PolicyTests(unittest.TestCase):
    def test_validation_samples_stop_and_frames_reproducibly(self):
        import tensorflow as tf
        from frame_agent.policy import FramePolicy
        from frame_agent.experiment import evaluate
        model = FramePolicy(3, 8).initialize()
        for variable in model.trainable_variables:
            variable.assign(tf.zeros_like(variable))
        model.stop_head.bias.assign([np.log(.4/.6)])
        before = [v.numpy().copy() for v in model.variables]
        records = [dict(filename=f'{i}.wav', path=f'/fake/{i}.wav', oracle_targets=[1, 0, 0]) for i in range(30)]

        def oracle():
            value = VectorOracle([[.8, .1, .1]]*300)
            value.mean, value.std = np.zeros(128, dtype=np.float32), np.ones(128, dtype=np.float32)
            return value

        with patch('frame_agent.experiment.extract_features', return_value=np.zeros((8, 128), dtype=np.float32)):
            metrics, rows = evaluate(records, oracle(), EpisodeConfig(), model, '.', {}, validation_seed=9)
            repeated_metrics, repeated = evaluate(records, oracle(), EpisodeConfig(), model, '.', {}, validation_seed=9)
        self.assertEqual(rows, repeated)
        self.assertEqual(metrics, repeated_metrics)
        self.assertEqual(metrics['action_selection'], 'sampled')
        # A 0.4 STOP probability is sampled, not rejected by a 0.5 gate.
        self.assertTrue(any(r['removals'] == 0 for r in rows))
        self.assertTrue(any(r['removals'] > 0 and r['trace'][-1]['reason'] == 'policy' for r in rows))
        # Uniform frame logits must sample nonzero indices, rather than always argmax=0.
        self.assertTrue(any(t['current_frame_index'] > 0 for r in rows for t in r['trace'] if t['action'] == 'remove'))
        for previous, variable in zip(before, model.variables):
            np.testing.assert_array_equal(previous, variable.numpy())

    def test_history_memory_and_forced_terminal_credit(self):
        import tensorflow as tf
        from frame_agent.policy import FramePolicy, policy_inputs
        from frame_agent.learning import rollout, update_episode, returns_to_go
        tf.keras.utils.set_random_seed(5)
        model = FramePolicy(3, 8).initialize()
        model.compile(optimizer=tf.keras.optimizers.Adam(.001))
        model.optimizer.build(model.trainable_variables)
        model.stop_head.bias.assign([-20.])
        e = FrameEpisode(np.ones((5, 128), dtype=np.float32),
                         VectorOracle([[.2, .4, .4], [.2, .4, .4], [.8, .1, .1]]),
                         EpisodeConfig(max_removals=2), labels=[1, 0, 0])
        mean, std = np.zeros(128, dtype=np.float32), np.ones(128, dtype=np.float32)
        decisions = rollout(e, model, mean, std, rng=np.random.default_rng(4))
        self.assertEqual([d['reward'] for d in decisions], [0., 0., 1.])
        self.assertEqual([d['trainable'] for d in decisions], [True, True, False])
        np.testing.assert_array_equal(returns_to_go(decisions), [1., 1., 1.])
        obs = e.observe()
        other = dict(obs, removed_frame=np.zeros(128, dtype=np.float32))
        a = model(policy_inputs(obs, mean, std, tf.zeros(8)))
        b = model(policy_inputs(other, mean, std, tf.zeros(8)))
        self.assertFalse(np.array_equal(a['memory'].numpy(), b['memory'].numpy()))
        before = [v.numpy().copy() for v in model.trainable_variables]
        loss = update_episode(model, decisions, mean, std)
        self.assertTrue(all(np.isfinite(v) for v in loss.values()))
        self.assertTrue(any(np.any(a != b.numpy()) for a, b in zip(before, model.trainable_variables)))
        self.assertEqual(int(model.optimizer.iterations.numpy()), 1)


class CommandTests(unittest.TestCase):
    def test_training_resume_inference_and_episode_analysis(self):
        import soundfile as sf
        from clip_classifier.data import FEATURE_CONFIG
        from clip_classifier.model import build_models
        from clip_classifier.checkpoint import load_checkpoint
        import frame_agent.policy  # Register policy class.
        repository = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            oracle = root/'oracle'
            oracle.mkdir()
            settings = dict(labels=['Speech', 'Dog'], features=FEATURE_CONFIG, threshold=.2, clip_loss='softmax-kl')
            (oracle/'config.json').write_text(json.dumps(settings))
            np.savez(oracle/'normalization.npz', mean=np.full(128, -50., dtype=np.float32), std=np.full(128, 10., dtype=np.float32))
            model, _ = build_models(classes=2, encoder='bigru', dimension=8, layers=1, dropout=0.)
            model.save(oracle/'best.keras')
            checksum = hashlib.sha256((oracle/'best.keras').read_bytes()).hexdigest()
            for split in ('train', 'validation'):
                rows = ['filename\tevent_labels']
                for i, labels in enumerate(('Dog', 'Speech,Dog', '')):
                    name = f'{split}_{i}.wav'
                    sf.write(root/name, .1*np.sin(np.arange(3200)*(.05+.03*i)), 16000)
                    rows.append(name+'\t'+labels)
                (root/f'{split}.tsv').write_text('\n'.join(rows)+'\n')
            env = dict(os.environ, TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1', TF_ENABLE_ONEDNN_OPTS='0')

            def run(command):
                result = subprocess.run([sys.executable]+command, cwd=repository, env=env,
                                        capture_output=True, text=True, timeout=90)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                return result

            base = ['train_frame_agent.py', '--oracle-dir', str(oracle), '--audio-dir', str(root),
                    '--metadata', str(root/'train.tsv'), '--validation-audio-dir', str(root),
                    '--validation-metadata', str(root/'validation.tsv'), '--hidden-units', '8',
                    '--max-removals', '2', '--feature-cache-dir', str(root/'cache'), '--seed', '11',
                    '--log-every-episodes', '2']
            full, split = root/'full', root/'split'
            run(base+['--output-dir', str(full), '--epochs', '2'])
            first = run(base+['--output-dir', str(split), '--epochs', '1'])
            self.assertIn('Episode 1/3', first.stdout)
            first_log = (split/'episodes/train_epoch_0001.jsonl').read_bytes()
            # Simulate an existing threshold-validation run. A bogus old best
            # score must be replaced by re-evaluation under the sampled rule.
            path = split/'last.keras'
            with zipfile.ZipFile(path) as archive:
                entries = {name: archive.read(name) for name in archive.namelist()}
            legacy = json.loads(entries['training_state.json'])
            legacy.pop('validation_action_selection')
            legacy['best_validation_reward'] = 999.
            legacy['bad_epochs'] = 9
            entries['training_state.json'] = json.dumps(legacy).encode()
            with zipfile.ZipFile(path, 'w') as archive:
                for name, value in entries.items():
                    archive.writestr(name, value)
            resumed = run(['train_frame_agent.py', '--resume', str(split), '--epochs', '2'])
            self.assertIn('Resuming after epoch 1', resumed.stdout)
            self.assertIn('Re-evaluating the saved best checkpoint', resumed.stdout)
            self.assertTrue((split/'validation_reassessment.json').is_file())
            full_model, expected = load_checkpoint(full)
            resumed_model, actual = load_checkpoint(split)
            self.assertEqual(actual['completed_epochs'], 2)
            self.assertEqual(actual['best_validation_reward'], expected['best_validation_reward'])
            self.assertEqual(actual['bad_epochs'], expected['bad_epochs'])
            self.assertEqual(actual['numpy_rng_state'], expected['numpy_rng_state'])
            self.assertEqual(actual['validation_action_selection'], 'sampled')
            self.assertEqual(int(full_model.optimizer.iterations.numpy()), int(resumed_model.optimizer.iterations.numpy()))
            for a, b in zip(full_model.variables, resumed_model.variables):
                np.testing.assert_array_equal(a.numpy(), b.numpy())
            for a, b in zip(full_model.optimizer.variables, resumed_model.optimizer.variables):
                np.testing.assert_array_equal(a.numpy(), b.numpy())
            self.assertEqual((split/'episodes/train_epoch_0001.jsonl').read_bytes(), first_log)
            logs = [json.loads(s) for s in (split/'episodes/validation_epoch_0002.jsonl').read_text().splitlines()]
            self.assertEqual(len(logs), 3)
            self.assertTrue(all(r['action_selection'] == 'sampled' for r in logs))
            self.assertEqual({tuple(r['targets']) for r in logs}, {(0, 1), (1, 1), (0, 0)})
            for r in logs:
                self.assertEqual(sum(t['reward'] for t in r['trace']), r['tp']-r['fp'])
                self.assertTrue(all(t['reward'] == 0 for t in r['trace'][:-1]))
            run(['predict_frame_agent.py', '--agent-dir', str(split), '--audio', str(root/'validation_0.wav'),
                 '--output', str(root/'prediction.json'), '--feature-cache-dir', str(root/'cache')])
            prediction = json.loads((root/'prediction.json').read_text())['predictions'][0]
            self.assertNotIn('targets', prediction)
            self.assertTrue(all(t['reward'] is None for t in prediction['trace']))
            run(['analyze_frame_agent.py', '--run-dir', str(split), '--epoch', '2', '--show', '1'])
            summary = json.loads((split/'analysis/validation_epoch_0002/summary.json').read_text())
            self.assertEqual(summary['episodes'], 3)
            self.assertTrue(summary['committed_epoch'])
            self.assertEqual(hashlib.sha256((oracle/'best.keras').read_bytes()).hexdigest(), checksum)


if __name__ == '__main__':
    unittest.main()
