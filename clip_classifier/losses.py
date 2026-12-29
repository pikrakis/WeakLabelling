"""Optional inverse-frequency weighting for multilabel binary classification."""
import numpy as np
import tensorflow as tf


def clip_probabilities(logits, loss_mode='bce'):
    if loss_mode == 'softmax-kl':
        return tf.nn.softmax(logits, axis=-1)
    if loss_mode != 'bce':
        raise ValueError(f'Unknown clip loss: {loss_mode}')
    return tf.sigmoid(logits)


def clip_loss_terms(targets, logits, loss_mode='bce'):
    """Per-class contributions; KL is D(target distribution || softmax(logits))."""
    targets = tf.cast(targets, logits.dtype)
    if loss_mode == 'bce':
        return tf.nn.sigmoid_cross_entropy_with_logits(labels=targets, logits=logits)
    if loss_mode != 'softmax-kl':
        raise ValueError(f'Unknown clip loss: {loss_mode}')
    tf.debugging.assert_non_negative(targets, message='KL targets must be nonnegative')
    mass = tf.reduce_sum(targets, axis=-1, keepdims=True)
    tf.debugging.assert_positive(mass, message='Softmax KL requires at least one present class per recording')
    q = targets/mass
    return tf.math.xlogy(q, q)-q*tf.nn.log_softmax(logits, axis=-1)


@tf.keras.utils.register_keras_serializable(package='ClipClassifier')
class SoftmaxKLDivergence(tf.keras.losses.Loss):
    """Normalize multi-hot targets, sum KL over classes and average recordings."""
    def __init__(self, name='softmax_kl_divergence', reduction='sum_over_batch_size', **kwargs):
        super().__init__(name=name, reduction=reduction, **kwargs)

    def elementwise(self, targets, logits):
        return clip_loss_terms(targets, logits, 'softmax-kl')

    def call(self, targets, logits):
        return tf.reduce_sum(self.elementwise(targets, logits), axis=-1)


def frequency_weight_statistics(records, balanced=False):
    targets = np.asarray([record['target'] for record in records], dtype=np.float64)
    if targets.ndim != 2 or not len(targets) or not np.isin(targets, [0, 1]).all():
        raise ValueError('Frequency weights need nonempty binary training targets')
    positive = targets.sum(axis=0)
    negative = len(targets) - positive
    positive_weights, negative_weights = binary_frequency_weights(positive, negative, balanced)
    return dict(training_clips=len(targets), positive_counts=positive.astype(int).tolist(),
                negative_counts=negative.astype(int).tolist(), positive_weights=positive_weights.tolist(),
                negative_weights=negative_weights.tolist())


def binary_frequency_weights(positive, negative, balanced=True):
    """Equalize aggregate positive and negative weight within each observed class."""
    positive_weights = np.ones(len(positive))
    negative_weights = np.ones(len(positive))
    if balanced:
        both = (positive > 0) & (negative > 0)
        positive_weights[both] = (positive[both] + negative[both]) / (2 * positive[both])
        negative_weights[both] = (positive[both] + negative[both]) / (2 * negative[both])
        # No evidence for one outcome: do not invent an infinite weight for it.
        # Keep the observed outcome at unit weight and the absent outcome at zero.
        positive_weights[positive == 0] = 0
        negative_weights[negative == 0] = 0
    return positive_weights, negative_weights


@tf.keras.utils.register_keras_serializable(package='ClipClassifier')
class FrequencyWeightedBCE(tf.keras.losses.Loss):
    """Weight each sample/class label; sum classes, average over batch only."""
    def __init__(self, positive_weights, negative_weights, name='frequency_weighted_bce',
                 reduction='sum_over_batch_size', **kwargs):
        super().__init__(name=name, reduction=reduction, **kwargs)
        self.positive_weights = list(positive_weights)
        self.negative_weights = list(negative_weights)
        values = np.asarray([self.positive_weights, self.negative_weights])
        if values.ndim != 2 or not values.shape[1] or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('BCE weights must be finite nonnegative class vectors of equal length')

    def elementwise(self, targets, logits):
        targets = tf.cast(targets, logits.dtype)
        tf.debugging.assert_equal(tf.shape(logits)[-1], len(self.positive_weights))
        weights = tf.where(targets > 0.5, tf.cast(self.positive_weights, logits.dtype),
                           tf.cast(self.negative_weights, logits.dtype))
        return weights * tf.nn.sigmoid_cross_entropy_with_logits(labels=targets, logits=logits)

    def call(self, targets, logits):
        return tf.reduce_sum(self.elementwise(targets, logits), axis=-1)

    def get_config(self):
        return dict(super().get_config(), positive_weights=self.positive_weights,
                    negative_weights=self.negative_weights)


def frame_bce(targets, logits, valid):
    """Sum classes; average valid frames per clip, then average clips."""
    raw = tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.cast(targets, logits.dtype), logits=logits)
    mask = tf.cast(valid, raw.dtype)
    per_class = tf.math.divide_no_nan(tf.reduce_sum(raw * mask[..., None], axis=1),
                                     tf.reduce_sum(mask, axis=1)[:, None])
    return tf.reduce_mean(tf.reduce_sum(per_class, axis=-1)), tf.reduce_mean(per_class, axis=0)


def _frame_pair_weights(valid, pair_logits):
    pair_logits = tf.stop_gradient(tf.cast(pair_logits, tf.float32))
    weights = tf.sigmoid(0.5 * (pair_logits + tf.linalg.matrix_transpose(pair_logits)))
    weights = tf.where(valid[:, :, None] & valid[:, None, :], weights, 0.)
    return tf.linalg.set_diag(weights, tf.zeros_like(tf.linalg.diag_part(weights)))


def frame_attention_agreement(targets, logits, valid, pair_logits, *, negative=False):
    """Average squared prediction differences weighted by detached frame affinities.

    Count valid distinct frame pairs sharing a positive or negative class label.
    The symmetric sum counts each pair twice in both numerator and denominator.
    """
    weights = _frame_pair_weights(valid, pair_logits)
    selected = targets <= 0.5 if negative else targets > 0.5
    eligible = tf.cast(selected & valid[..., None], tf.float32)
    probabilities = tf.sigmoid(tf.cast(logits, tf.float32))
    gated = eligible * probabilities
    # Expand (p_i-p_j)^2 using matrix products instead of forming [B,T,T,C].
    degree = tf.matmul(weights, eligible)
    denominator = tf.reduce_sum(eligible * degree)
    numerator = 2. * tf.reduce_sum(gated * (probabilities * degree - tf.matmul(weights, gated)))
    return tf.math.divide_no_nan(tf.maximum(numerator, 0.), denominator)


def frame_attention_mixed_pair(targets, logits, valid, pair_logits, margin=1.0):
    """Attention-weighted logit ranking for opposite labels within each clip."""
    weights = _frame_pair_weights(valid, pair_logits)
    labels = tf.transpose(targets > 0.5, [2, 0, 1])
    scores = tf.transpose(tf.cast(logits, tf.float32), [2, 0, 1])

    def class_totals(inputs):
        positive, score = inputs
        # The first frame is always positive and the second always negative.
        # This orientation counts every eligible pair once.
        selected = positive[:, :, None] & ~positive[:, None, :]
        class_weights = tf.where(selected, weights, 0.)
        penalty = tf.nn.relu(margin - (score[:, :, None] - score[:, None, :]))
        return tf.reduce_sum(class_weights * penalty), tf.reduce_sum(class_weights)

    penalties, masses = tf.map_fn(class_totals, (labels, scores),
                                  fn_output_signature=(tf.float32, tf.float32),
                                  parallel_iterations=1)
    return tf.math.divide_no_nan(tf.reduce_sum(penalties), tf.reduce_sum(masses))


def masked_feature_mse(targets, predictions, masked, valid):
    """Mean mel bins and masked valid frames per clip, then mean clips."""
    selected = tf.cast(masked & valid, predictions.dtype)
    squared = tf.reduce_mean(tf.square(tf.cast(targets, predictions.dtype) - predictions), axis=-1)
    per_clip = tf.math.divide_no_nan(tf.reduce_sum(squared * selected, axis=1),
                                    tf.reduce_sum(selected, axis=1))
    return tf.reduce_mean(per_clip)


def weak_sed_ranking_agreement(targets, clip_logits, frame_logits, valid, weak, clip_loss='bce'):
    """Use confident clip rankings to supervise present–absent SED pairs."""
    valid = tf.cast(valid[..., None], frame_logits.dtype)
    scores = tf.math.divide_no_nan(
        tf.reduce_sum(tf.sigmoid(frame_logits) * valid, axis=1),
        tf.reduce_sum(valid, axis=1))
    clip_scores = tf.stop_gradient(clip_probabilities(clip_logits, clip_loss))
    present = tf.cast(targets, tf.bool)
    pairs = present[:, :, None] & ~present[:, None, :] & weak[:, None, None]
    pairs = tf.cast(pairs, scores.dtype)
    confidence = tf.nn.relu(clip_scores[:, :, None] - clip_scores[:, None, :])
    gaps = scores[:, :, None] - scores[:, None, :]
    penalties = pairs * tf.cast(confidence, scores.dtype) * tf.nn.relu(0.1 - gaps)
    per_clip = tf.math.divide_no_nan(tf.reduce_sum(penalties, axis=(1, 2)),
                                     tf.reduce_sum(pairs, axis=(1, 2)))
    return tf.reduce_mean(per_clip)
