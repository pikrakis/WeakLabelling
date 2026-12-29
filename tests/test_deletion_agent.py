"""Reward, repeated evidence, interval validity, and learned-policy smoke checks."""
from pathlib import Path
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from deletion_agent.environment import (DeletionGame, GameConfig, start_mask, end_mask,
                                        original_ranges, log_score)


class ScriptedOracle:
    def __init__(self, scores):
        self.scores = iter(scores)

    def score_class(self, sequences, target):
        return [next(self.scores) for _ in sequences]


class GameTests(unittest.TestCase):
    def test_repeated_occurrences_and_telescoping(self):
        game = DeletionGame(np.zeros((100, 128)),
            ScriptedOracle([.4, .8, .7, .9, .1, .02, .05]), 'Dog', GameConfig(), label=1)
        rewards = [game.delete(0, 9), game.delete(0, 9), game.delete(0, 19)]
        np.testing.assert_allclose(rewards, [.65314718056, .07778303566, -.06], atol=1e-10)
        self.assertAlmostEqual(sum(rewards), log_score(.9, 1, 1e-6)-log_score(.4, 1, 1e-6)-.2*.4-.02*3)
        self.assertAlmostEqual(game.probability, .9)
        np.testing.assert_array_equal(game.indices, np.arange(40, 100))
        self.assertEqual(game.stop(), 0)
        self.assertTrue(game.done)
        self.assertEqual(game.observe()['summary'].shape, (11,))
        self.assertNotIn('label', game.observe())

    def test_negative_label_and_inference(self):
        features = np.zeros((10, 128))
        config = GameConfig(max_steps=1)
        negative = DeletionGame(features, ScriptedOracle([.1, .6, .2]), 'Dog', config, label=0)
        self.assertAlmostEqual(negative.delete(0, 0), np.log(.4/.9)-.04)
        self.assertTrue(negative.done)
        inference = DeletionGame(features, ScriptedOracle([.1, .6, .2]), 'Dog', config)
        self.assertIsNone(inference.delete(0, 0))
        self.assertAlmostEqual(negative.probability, inference.probability)

    def test_gap_crossing_and_constraints(self):
        game = DeletionGame(np.zeros((8, 128)), ScriptedOracle([.2]*5), 'Dog',
                            GameConfig(min_block_frames=2, max_block_frames=3, min_remaining_frames=2))
        game.delete(2, 3)
        game.delete(1, 3)
        self.assertEqual(game.trace[-1]['original_frame_ranges'], [[1, 2], [4, 6]])
        self.assertFalse(start_mask(3, game.config).any())
        with self.assertRaises(ValueError):
            game.delete(0, 1)
        for n in range(1, 10):
            for start in np.flatnonzero(start_mask(n, game.config)):
                endpoints = np.flatnonzero(end_mask(n, start, game.config))
                self.assertGreater(len(endpoints), 0)
                for end in endpoints:
                    self.assertGreaterEqual(n-(end-start+1), 2)
                    self.assertTrue(2 <= end-start+1 <= 3)
        self.assertEqual(original_ranges([1, 2, 5]), [[1, 3], [5, 6]])

    def test_score_can_decrease_and_stop_is_free(self):
        game = DeletionGame(np.zeros((10, 128)), ScriptedOracle([.8, .1, .15]),
                            'Dog', GameConfig(), label=0)
        self.assertGreater(game.delete(0, 0), 0)
        self.assertAlmostEqual(game.probability, .15)
        self.assertEqual(game.stop(), 0.)
        with self.assertRaises(ValueError):
            game.stop()


class PolicyTests(unittest.TestCase):
    def test_class_conditioning_and_vector_cache(self):
        import tensorflow as tf
        from deletion_agent.policy import DeletionPolicy, policy_inputs
        from deletion_agent.experiment import make_game
        from deletion_agent.learning import rollout, update_episode

        class VectorOracle:
            labels = ['Speech', 'Dog']
            calls = 0

            def predict_features(self, features):
                self.calls += 1
                return np.asarray([[.2, .9]])

        oracle = VectorOracle()
        record = dict(path='/fake/recording.wav', weak_labels={'Dog': 1, 'Speech': 0})
        cache = {}
        features = np.zeros((8, 128), dtype='float32')
        with patch('deletion_agent.experiment.extract_features', return_value=features):
            speech = make_game(record, oracle, 'Speech', GameConfig(), '.', cache, class_index=0)
            dog = make_game(record, oracle, 'Dog', GameConfig(), '.', cache, class_index=1)
        self.assertEqual(oracle.calls, 1)
        self.assertAlmostEqual(speech.initial_probability, .2)
        self.assertAlmostEqual(dog.initial_probability, .9)
        self.assertEqual((speech.label, dog.label), (0, 1))
        self.assertEqual(dog.observe()['class_index'], 1)
        self.assertNotIn('weak_labels', dog.observe())
        tf.keras.utils.set_random_seed(17)
        policy = DeletionPolicy(8, num_classes=2, class_embedding_units=4).initialize()
        mean, std = np.zeros(128, dtype='float32'), np.ones(128, dtype='float32')
        observation = dog.observe()
        a = policy(policy_inputs(observation, mean, std, tf.zeros(8)))
        b = policy(policy_inputs(dict(observation, class_index=0), mean, std, tf.zeros(8)))
        self.assertFalse(np.array_equal(a['memory'].numpy(), b['memory'].numpy()))
        policy.stop_head.bias.assign([20.])
        optimizer = tf.keras.optimizers.Adam(.001)
        optimizer.build(policy.trainable_variables)
        before = policy.class_embedding.embeddings.numpy().copy()
        decisions = rollout(dog, policy, mean, std)
        update_episode(policy, optimizer, decisions, mean, std, dog.config)
        after = policy.class_embedding.embeddings.numpy()
        self.assertTrue(np.any(after[1] != before[1]))
        np.testing.assert_array_equal(after[0], before[0])

    def test_policy_gradient_and_weights(self):
        import tensorflow as tf
        from deletion_agent.policy import DeletionPolicy, policy_inputs
        from deletion_agent.learning import rollout, update_episode
        tf.keras.utils.set_random_seed(7)
        policy = DeletionPolicy(8).initialize()
        policy.stop_head.bias.assign([-8.])
        optimizer = tf.keras.optimizers.Adam(.001)
        optimizer.build(policy.trainable_variables)
        features = np.random.default_rng(1).normal(size=(8, 128)).astype('float32')
        game = DeletionGame(features, ScriptedOracle([.4, .8, .2, .9, .1]),
                            'Dog', GameConfig(max_steps=2), label=1)
        mean, std = np.zeros(128, dtype='float32'), np.ones(128, dtype='float32')
        decisions = rollout(game, policy, mean, std, rng=np.random.default_rng(5))
        self.assertEqual(len(decisions), 2)
        before = [v.numpy().copy() for v in policy.trainable_variables]
        observation = game.observe()
        losses = update_episode(policy, optimizer, decisions, mean, std, game.config)
        self.assertTrue(all(np.isfinite(v) for v in losses.values()))
        self.assertTrue(any(np.any(a != b.numpy()) for a, b in zip(before, policy.trainable_variables)))
        with tempfile.TemporaryDirectory() as work:
            checkpoint = Path(work)/'policy.weights.h5'
            policy.save_weights(checkpoint)
            restored = DeletionPolicy(8).initialize()
            restored.load_weights(checkpoint)
            inputs = policy_inputs(observation, mean, std, tf.zeros(8))
            a, b = policy(inputs), restored(inputs)
            for key in ('stop_logit', 'start_logits', 'value', 'memory'):
                np.testing.assert_allclose(a[key].numpy(), b[key].numpy(), atol=1e-6)
            policy.stop_head.bias.assign([20.])
            stopped = DeletionGame(features, ScriptedOracle([.4]), 'Dog', GameConfig(), label=1)
            decisions = rollout(stopped, policy, mean, std)
            self.assertIsNone(decisions[0]['action'])
            losses = update_episode(policy, optimizer, decisions, mean, std, stopped.config)
            self.assertTrue(np.isfinite(losses['total_loss']))


class CommandTests(unittest.TestCase):
    def test_training_and_unlabeled_inference(self):
        self._exercise(['Dog'])

    def test_shared_multilabel_training_and_inference(self):
        self._exercise(['Speech', 'Dog'], direct_oracle=True)

    def _exercise(self, labels, direct_oracle=False):
        import soundfile as sf
        from clip_classifier.data import FEATURE_CONFIG
        from clip_classifier.model import build_models
        repository = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            oracle = root/'oracle'
            (oracle/'model').mkdir(parents=True)
            (oracle/'oracle.json').write_text(json.dumps(dict(model_dir='model',
                                                            labels=labels, target_class=labels[0] if len(labels) == 1 else None)))
            (oracle/'model/config.json').write_text(json.dumps(dict(labels=labels, features=FEATURE_CONFIG)))
            np.savez(oracle/'model/normalization.npz', mean=np.zeros(128, dtype='float32'),
                     std=np.ones(128, dtype='float32'))
            model, _ = build_models(classes=len(labels), encoder='bigru', dimension=8, layers=1, dropout=0.)
            model.save(oracle/'model/best.keras')
            checksum = hashlib.sha256((oracle/'model/best.keras').read_bytes()).hexdigest()
            for split in ('train', 'validation'):
                with (root/f'{split}.tsv').open('w', newline='') as stream:
                    writer = csv.writer(stream, delimiter='\t')
                    writer.writerow(['filename', 'event_labels'])
                    for i, label in enumerate(('Dog', 'Speech')):
                        name = f'{split}_{i}.wav'
                        sf.write(root/name, .1*np.sin(np.arange(3200)*(.05+.03*i)), 16000)
                        writer.writerow([name, label])
            run = root/'agent'
            oracle_path = oracle/'model' if direct_oracle else oracle
            command = [sys.executable, 'train_deletion_agent.py', '--oracle-dir', str(oracle_path),
                       '--audio-dir', str(root), '--metadata', str(root/'train.tsv'),
                       '--validation-audio-dir', str(root), '--validation-metadata', str(root/'validation.tsv'),
                       '--output-dir', str(run), '--feature-cache-dir', str(root/'cache'),
                       '--epochs', '1', '--hidden-units', '8', '--max-steps', '2']
            env = dict(os.environ, TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1')
            result = subprocess.run(command, cwd=repository, env=env, capture_output=True, text=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            self.assertTrue((run/'best.weights.h5').is_file())
            metrics = json.loads((run/'best_validation.json').read_text())['metrics']
            self.assertTrue(np.isfinite(metrics['discounted_return']))
            self.assertEqual(metrics['episodes'], 2*len(labels))
            self.assertEqual(set(metrics['per_class']), set(labels))
            for label in labels:
                self.assertEqual(metrics['per_class'][label]['positive_episodes'], 1)
                self.assertEqual(metrics['per_class'][label]['negative_episodes'], 1)
            config = json.loads((run/'config.json').read_text())
            self.assertEqual(config['classes'], labels)
            history = json.loads((run/'history.json').read_text())
            self.assertEqual(history[0]['train']['episodes'], 2*len(labels))
            # Version-one single-class agents keep their original checkpoint layout.
            if len(labels) == 1:
                config.pop('classes')
                config.pop('oracle_labels')
                config['version'] = 1
                (run/'config.json').write_text(json.dumps(config))
            command = [sys.executable, 'predict_deletion_agent.py', '--agent-dir', str(run),
                       '--audio', str(root/'validation_0.wav'), '--output', str(root/'prediction.json'),
                       '--feature-cache-dir', str(root/'cache')]
            result = subprocess.run(command, cwd=repository, env=env, capture_output=True, text=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            predictions = json.loads((root/'prediction.json').read_text())['predictions']
            self.assertEqual([r['target_class'] for r in predictions], labels)
            for prediction in predictions:
                self.assertNotIn('true_label', prediction)
                self.assertTrue(all(step['reward'] is None for step in prediction['trace']))
            if len(labels) > 1:
                # Reordering requested classes must retain their learned embedding indices.
                result = subprocess.run(command+['--classes', 'Dog', 'Speech'], cwd=repository,
                                        env=env, capture_output=True, text=True, timeout=90)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                reordered = json.loads((root/'prediction.json').read_text())['predictions']
                self.assertEqual(reordered, [predictions[1], predictions[0]])
            self.assertEqual(hashlib.sha256((oracle/'model/best.keras').read_bytes()).hexdigest(), checksum)


if __name__ == '__main__':
    unittest.main()
