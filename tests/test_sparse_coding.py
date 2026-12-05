"""Sparse inference equations, learned atoms, masking, and label-free data."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf
import tensorflow as tf

from clip_classifier.sparse_coding import (SparseCodingGraph, build_sparse_coding_model,
                                         reconstruction_metrics)
from train_sparse_coding import prepare_splits, read_sources


class SparseCodingTests(unittest.TestCase):
    def test_one_iteration_matches_soft_thresholded_orthogonal_dictionary(self):
        graph = SparseCodingGraph(atoms=2, iterations=1, sparsity_weight=.5)
        x = tf.constant([[[2., -.2], [-1., 3.]]])
        valid = tf.ones((1, 2), tf.bool)
        graph([x, valid])
        graph.raw_dictionary.assign(tf.eye(2))
        reconstruction, codes = graph([x, valid])
        expected = np.array([[[1.5, 0.], [-.5, 2.5]]])
        np.testing.assert_allclose(codes, expected, atol=1e-6)
        np.testing.assert_allclose(reconstruction, expected, atol=1e-6)

    def test_group_threshold_selects_atom_rows_for_whole_clip(self):
        graph = SparseCodingGraph(atoms=2, iterations=1, sparsity_weight=1., sparsity_structure='atom')
        x = tf.constant([[[3., .3], [4., .4]]])
        valid = tf.ones((1, 2), tf.bool)
        graph([x, valid])
        graph.raw_dictionary.assign(tf.eye(2))
        _, codes = graph([x, valid])
        np.testing.assert_allclose(codes, [[[2.4, 0.], [3.2, 0.]]], atol=1e-6)

    def test_fixed_ista_objective_decreases_with_more_iterations(self):
        tf.keras.utils.set_random_seed(73)
        x = tf.random.normal((2, 6, 4))
        valid = tf.ones((2, 6), tf.bool)
        for structure in ('element', 'atom'):
            short = SparseCodingGraph(atoms=7, iterations=1, sparsity_weight=.1, sparsity_structure=structure)
            long = SparseCodingGraph(atoms=7, iterations=12, sparsity_weight=.1, sparsity_structure=structure)
            first, a = short([x, valid])
            long([x, valid])
            long.set_weights(short.get_weights())
            last, b = long([x, valid])
            before = reconstruction_metrics(x, first, a, valid, .1, structure)['objective']
            after = reconstruction_metrics(x, last, b, valid, .1, structure)['objective']
            self.assertLess(float(after), float(before))

    def test_padding_gradients_learning_and_serialization(self):
        for structure in ('element', 'atom'):
            tf.keras.utils.set_random_seed(37)
            model = build_sparse_coding_model(features=4, atoms=6, iterations=3,
                sparsity_structure=structure, sparsity_weight=.02, learn_inference=True)
            x = tf.random.normal((2, 5, 4))
            valid = tf.constant([[True]*5, [True]*3+[False]*2])
            inputs = dict(features=x, valid_frames=valid)
            graph = model.get_layer('sparse_coding')
            old = graph.dictionary().numpy().copy()
            with tf.GradientTape() as tape:
                reconstruction, codes = model(inputs)
                values = reconstruction_metrics(x, reconstruction, codes, valid, .02, structure)
            gradients = tape.gradient(values['objective'], model.trainable_variables)
            for gradient in gradients:
                self.assertIsNotNone(gradient)
                self.assertTrue(np.isfinite(gradient.numpy()).all())
                self.assertGreater(float(tf.linalg.norm(gradient)), 0)
            padded = dict(features=tf.concat([x, tf.ones((2, 2, 4))*10000], axis=1),
                          valid_frames=tf.concat([valid, tf.zeros((2, 2), tf.bool)], axis=1))
            extra_reconstruction, extra_codes = model(padded)
            np.testing.assert_allclose(extra_reconstruction[:, :5], reconstruction, atol=1e-6)
            np.testing.assert_allclose(extra_codes[:, :5], codes, atol=1e-6)
            np.testing.assert_array_equal(extra_codes[:, 5:], 0)
            extra = reconstruction_metrics(padded['features'], extra_reconstruction, extra_codes,
                                            padded['valid_frames'], .02, structure)
            for key in values:
                self.assertAlmostEqual(float(extra[key]), float(values[key]), places=5)
            tf.keras.optimizers.Adam(.01).apply_gradients(zip(gradients, model.trainable_variables))
            self.assertFalse(np.array_equal(old, graph.dictionary().numpy()))
            np.testing.assert_allclose(tf.linalg.norm(graph.dictionary(), axis=0), 1., atol=1e-6)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/'model.keras'
                model.save(path)
                restored = tf.keras.models.load_model(path, compile=False)
                for actual, expected in zip(restored(inputs), model(inputs)):
                    np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_empty_mask_and_invalid_settings(self):
        graph = SparseCodingGraph(atoms=3)
        with self.assertRaises(tf.errors.InvalidArgumentError):
            graph([tf.ones((1, 2, 4)), tf.zeros((1, 2), tf.bool)])
        for kwargs in (dict(atoms=0), dict(iterations=0), dict(sparsity_weight=-1.),
                       dict(sparsity_weight=float('nan')), dict(sparsity_structure='other'),
                       dict(atoms=4, max_active_atoms=5), dict(max_active_atoms=0),
                       dict(max_active_atoms=2, sparsity_structure='atom'),
                       dict(reconstruction_weighting='power'), dict(weight_floor=-.1),
                       dict(weight_exponent=0.), dict(reconstruction_weighting='invalid')):
            with self.assertRaises(ValueError):
                SparseCodingGraph(**kwargs)

    def test_hard_frame_cap_preserves_largest_signed_coefficients(self):
        graph = SparseCodingGraph(atoms=4, iterations=1, sparsity_weight=0., max_active_atoms=2)
        x = tf.constant([[[1., -4., 3., .2], [0., 0., 0., 0.]]])
        valid = tf.ones((1, 2), tf.bool)
        graph([x, valid])
        graph.raw_dictionary.assign(tf.eye(4))
        reconstruction, codes = graph([x, valid])
        np.testing.assert_allclose(codes, [[[0., -4., 3., 0.], [0., 0., 0., 0.]]], atol=1e-6)
        np.testing.assert_array_equal(reconstruction, codes)
        self.assertTrue((np.count_nonzero(codes.numpy(), axis=-1) <= 2).all())
        config = graph.get_config()
        config.pop('max_active_atoms')
        self.assertIsNone(SparseCodingGraph.from_config(config).max_active_atoms)

    def test_frame_cap_gradients_and_reload(self):
        tf.keras.utils.set_random_seed(58)
        for weight in (0., .02):
            for cap in (1, 3, 6):
                model = build_sparse_coding_model(features=4, atoms=6, iterations=4,
                    sparsity_weight=weight, max_active_atoms=cap, learn_inference=True)
                x = tf.random.normal((2, 5, 4))
                valid = tf.constant([[True]*5, [True]*3+[False]*2])
                inputs = dict(features=x, valid_frames=valid)
                with tf.GradientTape() as tape:
                    reconstruction, codes = model(inputs)
                    objective = reconstruction_metrics(x, reconstruction, codes, valid, weight, 'element')['objective']
                gradients = tape.gradient(objective, model.trainable_variables)
                for gradient in gradients:
                    self.assertIsNotNone(gradient)
                    self.assertTrue(np.isfinite(gradient.numpy()).all())
                self.assertGreater(float(tf.linalg.norm(gradients[0])), 0.)
                np.testing.assert_array_less(np.count_nonzero(codes.numpy(), axis=-1), cap+1)
                np.testing.assert_array_equal(codes[1, 3:], 0.)
                tf.keras.optimizers.Adam(.001).apply_gradients(zip(gradients, model.trainable_variables))
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory)/'model.keras'
                    model.save(path)
                    restored = tf.keras.models.load_model(path, compile=False)
                    self.assertEqual(restored.get_layer('sparse_coding').max_active_atoms, cap)
                    for actual, expected in zip(restored(inputs), model(inputs)):
                        np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_power_weights_use_original_db_and_reduce_quiet_bin_error(self):
        graph = SparseCodingGraph(atoms=2, iterations=1, sparsity_weight=0.,
            reconstruction_weighting='power', input_mean=[-10., -50.], input_std=[2., 10.])
        # Both standardized values are zero, but their absolute target powers differ.
        x = tf.zeros((1, 1, 2))
        valid = tf.ones((1, 1), tf.bool)
        w = graph.reconstruction_weights(x, valid)
        np.testing.assert_allclose(w, [[[2./1.01, .02/1.01]]], rtol=1e-6)
        code = tf.zeros((1, 1, 2))
        loud = reconstruction_metrics(x, tf.constant([[[1., 0.]]]), code, valid, 0., 'element', w)
        quiet = reconstruction_metrics(x, tf.constant([[[0., 1.]]]), code, valid, 0., 'element', w)
        self.assertAlmostEqual(float(quiet['objective']/loud['objective']), .01, places=6)
        self.assertEqual(float(quiet['mse']), float(loud['mse']))
        # Floor=1 is an exact uniform-weighting setting.
        graph.weight_floor = 1.
        np.testing.assert_array_equal(graph.reconstruction_weights(x, valid), 1.)

    def test_weighted_inference_matches_diagonal_weighted_step(self):
        graph = SparseCodingGraph(atoms=2, iterations=1, sparsity_weight=0.,
            reconstruction_weighting='power', input_mean=[0., 0.], input_std=[1., 1.], weight_floor=0.)
        x = tf.constant([[[-10., -30.]]])
        valid = tf.ones((1, 1), tf.bool)
        graph([x, valid])
        graph.raw_dictionary.assign(tf.eye(2))
        _, codes = graph([x, valid])
        # Relative power^.5 weights are 1 and .1; step = 1/max(normalized weights).
        np.testing.assert_allclose(codes, [[[-10., -3.]]], atol=1e-5)

    def test_weighted_padding_batch_independence_and_gradients(self):
        tf.keras.utils.set_random_seed(91)
        for structure, cap in [('element', 2), ('atom', None)]:
            model = build_sparse_coding_model(features=4, atoms=6, iterations=3,
                sparsity_structure=structure, sparsity_weight=.02, learn_inference=True,
                max_active_atoms=cap, reconstruction_weighting='power',
                input_mean=[-10., -20., -30., -40.], input_std=[1., 2., 3., 4.])
            x = tf.random.normal((2, 5, 4))
            valid = tf.constant([[True]*5, [True]*3+[False]*2])
            head = model.get_layer('sparse_coding')
            with tf.GradientTape() as tape:
                reconstructed, codes = model(dict(features=x, valid_frames=valid))
                w = head.reconstruction_weights(x, valid)
                objective = reconstruction_metrics(x, reconstructed, codes, valid, .02, structure, w)['objective']
            for gradient in tape.gradient(objective, model.trainable_variables):
                self.assertIsNotNone(gradient)
                self.assertTrue(np.isfinite(gradient.numpy()).all())
            for index in range(2):
                single = model(dict(features=x[index:index+1], valid_frames=valid[index:index+1]))
                np.testing.assert_allclose(single[0], reconstructed[index:index+1], atol=1e-6)
            padded_x = tf.concat([x, tf.ones((2, 2, 4))*100000], axis=1)
            padded_valid = tf.concat([valid, tf.zeros((2, 2), tf.bool)], axis=1)
            padded = model(dict(features=padded_x, valid_frames=padded_valid))
            np.testing.assert_allclose(padded[0][:, :5], reconstructed, atol=1e-6)
            np.testing.assert_array_equal(head.reconstruction_weights(padded_x, padded_valid)[:, 5:], 0.)
            np.testing.assert_allclose(tf.reduce_sum(w, axis=[1, 2]),
                                       tf.reduce_sum(tf.cast(valid, tf.float32), axis=1)*4., atol=1e-5)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/'model.keras'
                model.save(path)
                restored = tf.keras.models.load_model(path, compile=False)
                self.assertEqual(restored.get_layer('sparse_coding').reconstruction_weighting, 'power')
                for actual, expected in zip(restored(dict(features=x, valid_frames=valid)), (reconstructed, codes)):
                    np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_legacy_config_keeps_uniform_weighting(self):
        graph = SparseCodingGraph(atoms=3, iterations=2)
        x, valid = tf.ones((1, 3, 4)), tf.ones((1, 3), tf.bool)
        expected = graph([x, valid])
        config = graph.get_config()
        for key in ('reconstruction_weighting', 'weight_exponent', 'weight_floor', 'input_mean', 'input_std',
                    'coefficient_refit', 'refit_ridge'):
            config.pop(key)
        restored = SparseCodingGraph.from_config(config)
        restored([x, valid])
        restored.set_weights(graph.get_weights())
        self.assertEqual(restored.reconstruction_weighting, 'uniform')
        for a, b in zip(restored([x, valid]), expected):
            np.testing.assert_array_equal(a, b)

    def test_refit_corrects_values_without_changing_support(self):
        graph = SparseCodingGraph(atoms=3, iterations=1, sparsity_weight=0., max_active_atoms=2)
        x = tf.constant([[[2., -3., 10.], [0., 0., 0.]]])
        valid = tf.ones((1, 2), tf.bool)
        graph([x, valid])
        graph.raw_dictionary.assign(tf.eye(3))
        a = tf.constant([[[.2, -.3, 0.], [0., 0., 0.]]])
        improved = graph.refit_coefficients(x, tf.ones_like(x), graph.dictionary(), a)
        np.testing.assert_allclose(improved, [[[2., -3., 0.], [0., 0., 0.]]], atol=5e-6)
        np.testing.assert_array_equal((a == 0), (improved == 0))
        self.assertFalse(graph.coefficient_refit)  # Helper must not mutate inference mode.
        before = tf.reduce_sum(tf.square(tf.einsum('btm,fm->btf', a, graph.dictionary())-x))
        after = tf.reduce_sum(tf.square(tf.einsum('btm,fm->btf', improved, graph.dictionary())-x))
        self.assertLess(float(after), float(before))

    def test_refit_rank_loss_padding_gradients_and_reload(self):
        tf.keras.utils.set_random_seed(101)
        model = build_sparse_coding_model(features=4, atoms=6, iterations=3, sparsity_weight=0.,
            max_active_atoms=2, coefficient_refit=True, learn_inference=True,
            reconstruction_weighting='power', input_mean=[-10., -20., -30., -40.], input_std=[1.]*4)
        x = tf.random.normal((2, 5, 4))
        valid = tf.constant([[True]*5, [True]*3+[False]*2])
        head = model.get_layer('sparse_coding')
        with tf.GradientTape() as tape:
            reconstructed, codes = model(dict(features=x, valid_frames=valid))
            objective = reconstruction_metrics(x, reconstructed, codes, valid, 0., 'element',
                                               head.reconstruction_weights(x, valid))['objective']
        gradients = tape.gradient(objective, model.trainable_variables)
        for gradient in gradients:
            self.assertIsNotNone(gradient)
            self.assertTrue(np.isfinite(gradient.numpy()).all())
        self.assertGreater(float(tf.linalg.norm(gradients[0])), 0.)
        tf.keras.optimizers.Adam(.001).apply_gradients(zip(gradients, model.trainable_variables))
        np.testing.assert_array_equal(codes[1, 3:], 0.)
        self.assertTrue((np.count_nonzero(codes.numpy(), axis=-1) <= 2).all())
        padded = dict(features=tf.concat([x, tf.ones((2, 2, 4))*10000], axis=1),
                      valid_frames=tf.concat([valid, tf.zeros((2, 2), tf.bool)], axis=1))
        actual = model(padded)
        expected = model(dict(features=x, valid_frames=valid))
        for a, b in zip(actual, expected):
            np.testing.assert_allclose(a[:, :5], b, atol=1e-5)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'model.keras'
            model.save(path)
            restored = tf.keras.models.load_model(path, compile=False)
            self.assertTrue(restored.get_layer('sparse_coding').coefficient_refit)
            for a, b in zip(restored(dict(features=x, valid_frames=valid)), expected):
                np.testing.assert_allclose(a, b, atol=1e-6)
        # Duplicate atoms and zero frequency weights must not make the solve singular.
        duplicate = tf.constant([[1., 1., 0.], [0., 0., 1.]])
        old = tf.constant([[[.1, .2, 0.]]])
        graph = SparseCodingGraph(atoms=3, sparsity_weight=0., max_active_atoms=2)
        result = graph.refit_coefficients(tf.constant([[[2., 1.]]]), tf.constant([[[1., 0.]]]), duplicate, old)
        self.assertTrue(np.isfinite(result.numpy()).all())
        self.assertEqual(float(result[0, 0, 2]), 0.)

    def test_refit_rejects_incompatible_objectives(self):
        for settings in (dict(sparsity_weight=.1, max_active_atoms=2),
                         dict(sparsity_weight=0.), dict(sparsity_weight=0., max_active_atoms=2, refit_ridge=0.)):
            with self.assertRaises(ValueError):
                SparseCodingGraph(coefficient_refit=True, **settings)

    def test_refit_partial_final_chunk_eager_compiled_and_gradients(self):
        # 1172 rows -> two chunks of 512, then 148 (the real validation failure).
        graph = SparseCodingGraph(atoms=4, sparsity_weight=0., max_active_atoms=2)
        x = tf.constant(np.tile([[[2., -3., .5, 1.]]], (2, 586, 1)), tf.float32)
        a = tf.Variable(np.tile([[[.2, -.3, 0., 0.]]], (2, 586, 1)), dtype=tf.float32)
        dictionary = tf.Variable(tf.eye(4))
        weights = tf.ones_like(x)
        expected = np.tile([[[2., -3., 0., 0.]]], (2, 586, 1))
        eager = graph.refit_coefficients(x, weights, dictionary, a)
        np.testing.assert_allclose(eager, expected, atol=5e-6)

        @tf.function(input_signature=[tf.TensorSpec([None, None, 4], tf.float32)])
        def compiled(codes):
            return graph.refit_coefficients(x, weights, dictionary, codes)

        np.testing.assert_allclose(compiled(a), eager, atol=1e-6)
        with tf.GradientTape() as tape:
            fitted = compiled(a)
            loss = tf.reduce_sum(tf.square(tf.einsum('btm,fm->btf', fitted, dictionary)-x))
        for gradient in tape.gradient(loss, [a, dictionary]):
            self.assertIsNotNone(gradient)
            self.assertTrue(np.isfinite(gradient.numpy()).all())
        # Compare with independent frame calls: chunk boundaries cannot change fits.
        np.testing.assert_allclose(eager[:, -1:],
            graph.refit_coefficients(x[:, -1:], weights[:, -1:], dictionary, a[:, -1:]), atol=1e-6)

    def test_existing_checkpoint_can_enable_refit_without_changing_saved_weights(self):
        tf.keras.utils.set_random_seed(95)
        model = build_sparse_coding_model(features=4, atoms=6, iterations=1,
            sparsity_weight=0., max_active_atoms=2)
        inputs = dict(features=tf.random.normal((1, 5, 4)), valid_frames=tf.ones((1, 5), tf.bool))
        before, old_codes = model(inputs)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'model.keras'
            model.save(path)
            restored = tf.keras.models.load_model(path, compile=False)
            restored.get_layer('sparse_coding').configure_refit(True)
            after, new_codes = restored(inputs)
            self.assertLess(float(tf.reduce_sum(tf.square(after-inputs['features']))),
                            float(tf.reduce_sum(tf.square(before-inputs['features']))))
            self.assertFalse(bool(tf.reduce_any((old_codes == 0) & (new_codes != 0))))
            # File remains the unmodified checkpoint, not silently migrated.
            original = tf.keras.models.load_model(path, compile=False)
            self.assertFalse(original.get_layer('sparse_coding').coefficient_refit)

    def test_weighted_fixed_ista_objective_decreases(self):
        tf.keras.utils.set_random_seed(22)
        x, valid = tf.random.normal((2, 6, 4)), tf.ones((2, 6), tf.bool)
        for structure in ('element', 'atom'):
            settings = dict(atoms=7, sparsity_weight=.03, sparsity_structure=structure,
                reconstruction_weighting='power', input_mean=[-10., -20., -30., -40.], input_std=[1.]*4)
            short, long = SparseCodingGraph(iterations=1, **settings), SparseCodingGraph(iterations=12, **settings)
            first, a = short([x, valid])
            long([x, valid])
            long.set_weights(short.get_weights())
            last, b = long([x, valid])
            weights = short.reconstruction_weights(x, valid)
            before = reconstruction_metrics(x, first, a, valid, .03, structure, weights)['objective']
            after = reconstruction_metrics(x, last, b, valid, .03, structure, weights)['objective']
            self.assertLess(float(after), float(before))

    def test_labels_ignored_and_validation_recordings_excluded(self):
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = ['Yabcdefghijk_0.000_1.000.wav', 'Yabcdefghijk_2.000_3.000.wav', 'other.wav']
            for name in names:
                (root/name).touch()
            train = root/'train.tsv'
            train.write_text('filename\tevent_label\n'+names[0]+'\tNotAnAudioClass\n'+names[2]+'\tWhatever\n')
            validation = root/'validation.tsv'
            validation.write_text('filename\n'+names[1]+'\n')
            args = Namespace(audio_dir=[root], metadata=[train], validation_audio_dir=[root],
                validation_metadata=[validation], seed=42, validation_fraction=.2)
            manifest = prepare_splits(args)
            self.assertEqual([r['filename'] for r in manifest['train']], ['other.wav'])
            self.assertEqual(manifest['training_report']['excluded_overlap'], 1)
            records, _ = read_sources([root, root], None)
            self.assertEqual(len(records), 3)

    def test_training_reconstruction_and_resume_cli(self):
        repository = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ('train', 'validation'):
                rows = ['filename\tevent_label']
                for i in range(2):
                    name = f'{split}{i}.wav'
                    time = np.arange(2400+i*400)/16000
                    sf.write(root/name, .1*np.sin(2*np.pi*(200+i*50)*time), 16000)
                    rows.append(f'{name}\tIgnoredLabel')
                (root/f'{split}.tsv').write_text('\n'.join(rows)+'\n')
            env = dict(os.environ, TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1',
                       NUMBA_CACHE_DIR=str(root/'numba'))
            run = root/'run'

            def execute(arguments):
                result = subprocess.run([sys.executable, 'train_sparse_coding.py']+arguments,
                    cwd=repository, env=env, text=True, capture_output=True, timeout=180)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)

            execute(['--audio-dir', str(root), '--metadata', str(root/'train.tsv'),
                '--validation-audio-dir', str(root), '--validation-metadata', str(root/'validation.tsv'),
                '--output-dir', str(run), '--feature-cache-dir', str(root/'cache'),
                '--atoms', '8', '--iterations', '3', '--sparsity-weight', '0', '--learn-inference',
                '--max-active-atoms', '2',
                '--reconstruction-weighting', 'power',
                '--coefficient-refit',
                '--epochs', '1', '--batch-size', '2'])
            self.assertEqual(json.loads((run/'config.json').read_text())['training_mode'],
                             'sparse-coding-reconstruction-v1')
            self.assertTrue((run/'best.keras').is_file())
            execute(['--resume', str(run), '--epochs', '2'])
            history = [json.loads(line) for line in (run/'history.jsonl').read_text().splitlines()]
            self.assertEqual([row['epoch'] for row in history], [1, 2])
            self.assertTrue(np.isfinite([row['validation_objective'] for row in history]).all())
            self.assertTrue(all(row['validation_max_active_per_frame'] <= 2 for row in history))
            from clip_classifier.checkpoint import load_checkpoint
            restored, state = load_checkpoint(run)
            self.assertEqual(state['completed_epochs'], 2)
            self.assertEqual(int(restored.optimizer.iterations), 2)
            with np.load(run/'dictionary_last.npz') as output:
                self.assertEqual(output['atoms'].shape, (128, 8))
                np.testing.assert_allclose(np.linalg.norm(output['atoms'], axis=0), 1., atol=1e-6)
            exported = root/'reconstruction.npz'
            result = subprocess.run([sys.executable, 'reconstruct_sparse_coding.py',
                '--run-dir', str(run), '--audio', str(root/'validation0.wav'), '--output', str(exported)],
                cwd=repository, env=env, text=True, capture_output=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            self.assertGreater(json.loads(result.stdout)['frames'], 0)
            with np.load(exported) as output:
                self.assertEqual(output['coefficients'].shape[-1], 8)
                self.assertEqual(int(output['max_active_atoms']), 2)
                self.assertEqual(str(output['reconstruction_weighting']), 'power')
                self.assertTrue(bool(output['coefficient_refit']))
                self.assertEqual(output['reconstruction_weights'].shape, output['original'].shape)
                self.assertTrue((np.count_nonzero(output['coefficients'], axis=-1) <= 2).all())
                np.testing.assert_allclose(output['coefficients']@output['atoms'].T,
                                           output['reconstruction'], atol=1e-6)
                np.testing.assert_allclose(output['reconstruction']*output['std']+output['mean'],
                                           output['reconstruction_db'], atol=1e-6)
            evaluation = root/'evaluation.json'
            result = subprocess.run([sys.executable, 'evaluate_sparse_coding.py', '--run-dir', str(run),
                '--output', str(evaluation), '--batch-size', '1'], cwd=repository, env=env,
                text=True, capture_output=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            report = json.loads(evaluation.read_text())
            self.assertEqual(report['validation_clips'], 2)
            self.assertLessEqual(report['refitted']['weighted_mse'], report['baseline']['weighted_mse']+1e-6)
            self.assertLessEqual(report['refitted']['max_active_per_frame'], 2)


if __name__ == '__main__':
    unittest.main()
