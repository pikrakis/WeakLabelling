"""Unrolled sparse coding with a tied learned dictionary and optional frame cap."""
import math

import numpy as np
import tensorflow as tf

from .data import extract_features, recording_key


@tf.keras.utils.register_keras_serializable(package='SparseCoding')
class SparseCodingGraph(tf.keras.layers.Layer):
    """Infer [B,T,M] signed codes, reconstruct [B,T,F], and learn [F,M] atoms.

    The same normalized dictionary is used for analysis, residuals, and decoding.
    The spectral step bound is differentiated, not detached. Soft thresholds are
    eta*lambda (optionally with learned positive per-layer scale factors).
    """
    def __init__(self, atoms=256, iterations=10, sparsity_weight=.1,
                 sparsity_structure='element', learn_inference=False, max_active_atoms=None,
                 reconstruction_weighting='uniform', weight_exponent=.5, weight_floor=.01,
                 input_mean=None, input_std=None, coefficient_refit=False, refit_ridge=1e-6, **kwargs):
        super().__init__(**kwargs)
        if not isinstance(atoms, int) or atoms < 1:
            raise ValueError('atoms must be a positive integer')
        if not isinstance(iterations, int) or iterations < 1:
            raise ValueError('iterations must be a positive integer')
        if not math.isfinite(sparsity_weight) or sparsity_weight < 0:
            raise ValueError('sparsity_weight must be finite and nonnegative')
        if sparsity_structure not in ('element', 'atom'):
            raise ValueError('sparsity_structure must be element or atom')
        self.atoms, self.iterations = atoms, iterations
        self.sparsity_weight, self.sparsity_structure = sparsity_weight, sparsity_structure
        self.learn_inference = learn_inference
        if max_active_atoms is not None:
            if not isinstance(max_active_atoms, int) or not 1 <= max_active_atoms <= atoms:
                raise ValueError('max_active_atoms must be an integer between 1 and atoms')
            if sparsity_structure != 'element':
                raise ValueError('max_active_atoms requires element sparsity (per-frame constraint)')
        self.max_active_atoms = max_active_atoms
        self.configure_refit(coefficient_refit, refit_ridge)
        if reconstruction_weighting not in ('uniform', 'power'):
            raise ValueError('reconstruction_weighting must be uniform or power')
        if not math.isfinite(weight_exponent) or weight_exponent <= 0:
            raise ValueError('weight_exponent must be finite and positive')
        if not math.isfinite(weight_floor) or not 0 <= weight_floor <= 1:
            raise ValueError('weight_floor must be finite and between 0 and 1')
        self.reconstruction_weighting = reconstruction_weighting
        self.weight_exponent, self.weight_floor = weight_exponent, weight_floor
        self.input_mean = None if input_mean is None else [float(x) for x in input_mean]
        self.input_std = None if input_std is None else [float(x) for x in input_std]
        if reconstruction_weighting == 'power':
            if self.input_mean is None or self.input_std is None:
                raise ValueError('Power weighting requires input_mean and input_std')
            if (not np.isfinite(self.input_mean).all() or not np.isfinite(self.input_std).all()
                    or any(x <= 0 for x in self.input_std)):
                raise ValueError('Normalization must be finite with positive standard deviations')

    def build(self, input_shape):
        if self.reconstruction_weighting == 'power' and (
                len(self.input_mean) != input_shape[0][-1] or len(self.input_std) != input_shape[0][-1]):
            raise ValueError('Normalization must match the input feature dimension')
        self.raw_dictionary = self.add_weight(name='raw_dictionary',
            shape=(input_shape[0][-1], self.atoms), initializer='glorot_uniform')
        if self.learn_inference:
            self.step_logits = self.add_weight(name='step_logits', shape=(self.iterations,),
                initializer=tf.keras.initializers.Constant(math.log(.95/.05)))
            if self.sparsity_weight > 0:
                self.threshold_logits = self.add_weight(name='threshold_logits', shape=(self.iterations,),
                    initializer=tf.keras.initializers.Constant(math.log(math.expm1(1.))))
        super().build(input_shape)

    def dictionary(self):
        return tf.math.l2_normalize(self.raw_dictionary, axis=0, epsilon=1e-12)

    def configure_refit(self, enabled=True, ridge=None):
        ridge = getattr(self, 'refit_ridge', 1e-6) if ridge is None else ridge
        if not math.isfinite(ridge) or ridge <= 0:
            raise ValueError('refit_ridge must be finite and positive')
        if enabled and (self.max_active_atoms is None or self.sparsity_weight != 0
                        or self.sparsity_structure != 'element'):
            raise ValueError('Coefficient refit requires a per-frame atom cap and sparsity_weight=0')
        self.coefficient_refit, self.refit_ridge = bool(enabled), float(ridge)

    def refit_coefficients(self, features, weights, dictionary, coefficients):
        """Damped weighted least-squares correction on the existing support only.

        Solve (D_S^T W D_S + ridge I) delta = D_S^T W (x-D_S a).
        The damping acts on the correction, preserving a differentiable path
        through the inferred values. No additional atoms can become active.
        Float64 CPU solves and frame chunks bound memory and handle rank loss.
        """
        if self.max_active_atoms is None or self.sparsity_weight != 0 or self.sparsity_structure != 'element':
            raise ValueError('Coefficient refit requires a per-frame atom cap and sparsity_weight=0')
        original_shape = tf.shape(coefficients)
        flat_codes = tf.reshape(coefficients, [-1, self.atoms])
        flat_features = tf.reshape(features, [-1, tf.shape(features)[-1]])
        flat_weights = tf.reshape(weights, [-1, tf.shape(weights)[-1]])
        count = tf.shape(flat_codes)[0]
        outputs = tf.TensorArray(coefficients.dtype, size=0, dynamic_size=True, infer_shape=False,
                                 element_shape=tf.TensorShape([None, self.atoms]))

        def body(start, part, outputs):
            end = tf.minimum(start+512, count)
            a = flat_codes[start:end]
            indices = tf.math.top_k(tf.abs(a), k=self.max_active_atoms).indices
            selected = tf.gather(a, indices, axis=1, batch_dims=1)
            active = selected != 0
            with tf.device('/CPU:0'):
                # [frames, F, L], with zero columns for inactive selected slots.
                design = tf.transpose(tf.gather(tf.transpose(dictionary), indices), [0, 2, 1])
                design = tf.cast(design, tf.float64)*tf.cast(active[:, None, :], tf.float64)
                x, w = tf.cast(flat_features[start:end], tf.float64), tf.cast(flat_weights[start:end], tf.float64)
                selected64 = tf.cast(selected, tf.float64)
                residual = x-tf.einsum('nfl,nl->nf', design, selected64)
                gram = tf.einsum('nfl,nf,nfk->nlk', design, w, design)
                rhs = tf.einsum('nfl,nf,nf->nl', design, w, residual)
                gram += tf.eye(self.max_active_atoms, dtype=tf.float64)[None]*self.refit_ridge
                delta = tf.linalg.cholesky_solve(tf.linalg.cholesky(gram), rhs[..., None])[..., 0]
                proposed = tf.cast(selected64+delta, coefficients.dtype)
                proposed = tf.where(active, proposed, tf.zeros_like(proposed))
                # Guard rounding/conditioning: retain the old values if worse.
                new_residual = x-tf.einsum('nfl,nl->nf', design, tf.cast(proposed, tf.float64))
                old_cost = tf.reduce_sum(w*tf.square(residual), axis=-1)
                new_cost = tf.reduce_sum(w*tf.square(new_residual), axis=-1)
                accepted = new_cost < old_cost-1e-7*tf.maximum(old_cost, 1.)
                values = tf.where(accepted[:, None], proposed, selected)
            rows = tf.broadcast_to(tf.range(end-start)[:, None], tf.shape(indices))
            locations = tf.reshape(tf.stack([rows, indices], axis=-1), [-1, 2])
            updated = tf.scatter_nd(locations, tf.reshape(values, [-1]), tf.shape(a))
            return end, part+1, outputs.write(part, updated)

        _, _, outputs = tf.while_loop(lambda start, part, outputs: start < count,
                                     body, (tf.constant(0), tf.constant(0), outputs), parallel_iterations=1)
        return tf.reshape(outputs.concat(), original_shape)

    def reconstruction_weights(self, features, valid):
        """Target-derived relative power weights; valid-bin mean is one per clip.

        Standardized values must first be mapped back to dB. Padding and other
        recordings never influence the reference or normalization.
        """
        if self.reconstruction_weighting == 'uniform':
            return tf.where(valid[..., None], tf.ones_like(features), tf.zeros_like(features))
        db = features*tf.constant(self.input_std, features.dtype)+tf.constant(self.input_mean, features.dtype)
        db = tf.where(valid[..., None], db, tf.cast(float('-inf'), features.dtype))
        reference = tf.reduce_max(db, axis=[1, 2], keepdims=True)
        relative = tf.exp((db-reference)*tf.cast(math.log(10.)/10.*self.weight_exponent, features.dtype))
        raw = tf.maximum(relative, tf.cast(self.weight_floor, features.dtype))
        raw = tf.where(valid[..., None], raw, tf.zeros_like(raw))
        count = tf.reduce_sum(tf.cast(valid, features.dtype), axis=1)*tf.cast(tf.shape(features)[-1], features.dtype)
        average = tf.reduce_sum(raw, axis=[1, 2])/count
        return tf.math.divide_no_nan(raw, average[:, None, None])

    def shrink(self, coefficients, threshold):
        if self.sparsity_structure == 'element':
            shrunk = tf.nn.relu(coefficients-threshold)-tf.nn.relu(-coefficients-threshold)
            if self.max_active_atoms is not None:
                # Scatter selected values without a large [B,T,L,M] one-hot tensor.
                flat = tf.reshape(shrunk, [-1, self.atoms])
                indices = tf.math.top_k(tf.abs(flat), k=self.max_active_atoms).indices
                values = tf.gather(flat, indices, axis=1, batch_dims=1)
                rows = tf.broadcast_to(tf.range(tf.shape(flat)[0])[:, None], tf.shape(indices))
                locations = tf.reshape(tf.stack([rows, indices], axis=-1), [-1, 2])
                flat = tf.scatter_nd(locations, tf.reshape(values, [-1]), tf.shape(flat))
                shrunk = tf.reshape(flat, tf.shape(coefficients))
            return shrunk
        # A row of A in mathematical [M,T] notation is an atom across time.
        squared = tf.reduce_sum(tf.square(coefficients), axis=1, keepdims=True)
        norms = tf.sqrt(tf.maximum(squared, tf.cast(1e-24, coefficients.dtype)))
        return coefficients * tf.nn.relu(1.-threshold/norms)

    def call(self, inputs):
        features, valid = inputs
        tf.debugging.assert_equal(tf.shape(features)[:2], tf.shape(valid))
        tf.debugging.assert_equal(tf.reduce_all(tf.reduce_any(valid, axis=1)), True,
                                  message='Each recording must have at least one valid frame')
        features = tf.where(valid[..., None], features, tf.zeros_like(features))
        weights = self.reconstruction_weights(features, valid)
        dictionary = self.dictionary()
        # ||D||_2^2 is the Lipschitz constant of the reconstruction gradient.
        lipschitz = tf.maximum(tf.square(tf.linalg.svd(dictionary, compute_uv=False)[0]),
                               tf.cast(1e-6, features.dtype))
        # Bound ||D^T diag(w_t) D||_2 for every frame in each recording.
        lipschitz = lipschitz*tf.reduce_max(weights, axis=[1, 2], keepdims=True)
        coefficients = tf.zeros([tf.shape(features)[0], tf.shape(features)[1], self.atoms], features.dtype)
        for index in range(self.iterations):
            fraction = tf.sigmoid(self.step_logits[index]) if self.learn_inference else 1.
            step = fraction/lipschitz
            threshold_scale = (tf.nn.softplus(self.threshold_logits[index])
                               if self.learn_inference and self.sparsity_weight > 0 else 1.)
            residual = features-tf.einsum('btm,fm->btf', coefficients, dictionary)
            candidate = coefficients + step*tf.einsum('btf,fm->btm', weights*residual, dictionary)
            coefficients = self.shrink(candidate, step*self.sparsity_weight*threshold_scale)
            coefficients = tf.where(valid[..., None], coefficients, tf.zeros_like(coefficients))
        if self.coefficient_refit:
            coefficients = self.refit_coefficients(features, weights, dictionary, coefficients)
        reconstruction = tf.einsum('btm,fm->btf', coefficients, dictionary)
        return reconstruction, coefficients

    def get_config(self):
        return dict(super().get_config(), atoms=self.atoms, iterations=self.iterations,
                    sparsity_weight=self.sparsity_weight, sparsity_structure=self.sparsity_structure,
                    learn_inference=self.learn_inference, max_active_atoms=self.max_active_atoms,
                    reconstruction_weighting=self.reconstruction_weighting,
                    weight_exponent=self.weight_exponent, weight_floor=self.weight_floor,
                    input_mean=self.input_mean, input_std=self.input_std,
                    coefficient_refit=self.coefficient_refit, refit_ridge=self.refit_ridge)


def build_sparse_coding_model(features=128, **kwargs):
    inputs = tf.keras.Input(shape=(None, features), name='features')
    valid = tf.keras.Input(shape=(None,), dtype='bool', name='valid_frames')
    reconstruction, coefficients = SparseCodingGraph(name='sparse_coding', **kwargs)([inputs, valid])
    return tf.keras.Model(dict(features=inputs, valid_frames=valid),
                          [reconstruction, coefficients], name='sparse_coding_reconstruction')


def reconstruction_metrics(original, reconstruction, coefficients, valid, weight, structure,
                           reconstruction_weights=None):
    """Classical per-clip energy / valid frames, then mean clips (padding excluded)."""
    mask = tf.cast(valid, original.dtype)
    counts = tf.reduce_sum(mask, axis=1)
    error = tf.where(valid[..., None], reconstruction-original, tf.zeros_like(original))
    unweighted_energy = .5*tf.reduce_sum(tf.square(error), axis=[1, 2])/counts
    energy = (unweighted_energy if reconstruction_weights is None else
              .5*tf.reduce_sum(reconstruction_weights*tf.square(error), axis=[1, 2])/counts)
    coefficients = tf.where(valid[..., None], coefficients, tf.zeros_like(coefficients))
    if structure == 'element':
        penalty = tf.reduce_sum(tf.abs(coefficients), axis=[1, 2])/counts
    else:
        # Exact norm in forward; finite subgradient chosen as zero at zero rows.
        squared = tf.reduce_sum(tf.square(coefficients), axis=1)
        safe = tf.sqrt(tf.maximum(squared, tf.cast(1e-24, squared.dtype)))
        norms = tf.where(squared > 0, safe, tf.zeros_like(safe))
        penalty = tf.reduce_sum(norms, axis=1)/counts
    active = tf.reduce_sum(tf.cast(coefficients != 0, original.dtype), axis=[1, 2])/counts
    active_atoms = tf.reduce_sum(tf.cast(tf.reduce_any(coefficients != 0, axis=1), original.dtype), axis=1)
    maximum_active = tf.reduce_max(tf.reduce_sum(tf.cast(coefficients != 0, original.dtype), axis=-1))
    return dict(objective=tf.reduce_mean(energy+weight*penalty),
                reconstruction_energy=tf.reduce_mean(energy),
                mse=2.*tf.reduce_mean(unweighted_energy)/tf.cast(tf.shape(original)[-1], original.dtype),
                weighted_mse=2.*tf.reduce_mean(energy)/tf.cast(tf.shape(original)[-1], original.dtype),
                sparsity_penalty=tf.reduce_mean(penalty),
                active_per_frame=tf.reduce_mean(active), max_active_per_frame=maximum_active,
                active_atoms_per_clip=tf.reduce_mean(active_atoms))


def reconstruction_batches(records, cache, mean, std, batch_size, seed=None):
    """Use the classifier's cached features, with no labels or fake targets."""
    order = np.arange(len(records))
    if seed is not None:
        np.random.default_rng(seed).shuffle(order)
    for start in range(0, len(order), batch_size):
        selected = [records[i] for i in order[start:start+batch_size]]
        sequences = [(extract_features(r['path'], cache)-mean)/std for r in selected]
        features = np.zeros((len(selected), max(map(len, sequences)), len(mean)), np.float32)
        valid = np.zeros(features.shape[:2], bool)
        for index, sequence in enumerate(sequences):
            features[index, :len(sequence)] = sequence
            valid[index, :len(sequence)] = True
        yield dict(features=features, valid_frames=valid)


def merge_reconstruction_records(sources, reserved=()):
    """Deduplicate audio paths; exclude all videos/paths reserved for validation."""
    reserved_keys = {recording_key(r) for r in reserved}
    seen_paths = {str(r['path']) for r in reserved}
    result, overlaps, duplicates = [], 0, 0
    for records in sources:
        for record in records:
            if recording_key(record) in reserved_keys:
                overlaps += 1
            elif record['path'] in seen_paths:
                duplicates += 1
            else:
                result.append(record)
                seen_paths.add(record['path'])
    return result, dict(excluded_overlap=overlaps, duplicates=duplicates)
