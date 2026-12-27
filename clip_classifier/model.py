"""Transformer or bidirectional GRU with configurable class attention pooling."""
from contextlib import nullcontext
import math

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package='ClipClassifier')
class PositionEncoding(tf.keras.layers.Layer):
    def call(self, inputs):
        features, valid = inputs
        dimension = tf.shape(features)[-1]
        position = tf.cast(tf.range(tf.shape(features)[1])[:, None], features.dtype)
        coordinate = tf.range(dimension)[None, :]
        exponent = tf.cast(2 * (coordinate // 2), features.dtype) / tf.cast(dimension, features.dtype)
        angle = position / tf.pow(tf.cast(10000, features.dtype), exponent)
        encoding = tf.where(coordinate % 2 == 0, tf.sin(angle), tf.cos(angle))
        return tf.where(valid[..., None], features + encoding[None], tf.zeros_like(features))


@tf.keras.utils.register_keras_serializable(package='ClipClassifier')
class DevicePlacedLayer(tf.keras.layers.Wrapper):
    """Build and execute a single-input layer on a saved TensorFlow device."""

    def __init__(self, layer, device, **kwargs):
        super().__init__(layer, **kwargs)
        self.device = device

    def build(self, input_shape):
        with tf.device(self.device):
            super().build(input_shape)

    def call(self, inputs):
        with tf.device(self.device):
            return self.layer(inputs)

    def get_config(self):
        config = super().get_config()
        # Defer the inner build to this wrapper so restore uses the same device.
        config['layer'].pop('build_config', None)
        return dict(config, device=self.device)


@tf.keras.utils.register_keras_serializable(package='ClipClassifier')
class DistanceBiasedAttention(tf.keras.layers.MultiHeadAttention):
    """Add a symmetric per-frame distance penalty before attention softmax."""

    def __init__(self, distance_bias, **kwargs):
        super().__init__(**kwargs)
        self.distance_bias = distance_bias

    def _compute_attention(self, query, key, value, attention_mask=None,
                           training=None, return_attention_scores=False,
                           use_causal_mask=False):
        query_positions = tf.range(tf.shape(query)[1])[:, None]
        key_positions = tf.range(tf.shape(key)[1])[None, :]
        distance = tf.abs(query_positions - key_positions)
        scaled_query = query * tf.cast(self._inverse_sqrt_key_dim, query.dtype)
        scores = tf.einsum('bqhd,bkhd->bhqk', scaled_query, key)
        scores -= tf.cast(self.distance_bias, scores.dtype) * tf.cast(distance, scores.dtype)
        if use_causal_mask:
            causal = (key_positions <= query_positions)[None, :, :]
            attention_mask = causal if attention_mask is None else attention_mask & causal
        probabilities = self._masked_softmax(scores, attention_mask)
        context_weights = self._dropout_layer(probabilities, training=training)
        return tf.einsum('bhqk,bkhd->bqhd', context_weights, value), probabilities

    def get_config(self):
        return dict(super().get_config(), distance_bias=self.distance_bias)


@tf.keras.utils.register_keras_serializable(package='ClipClassifier')
class TransformerBlock(tf.keras.layers.Layer):
    def __init__(self, dimension, heads, feedforward, dropout=0.1, device=None, attention_distance_bias=0.0, **kwargs):
        super().__init__(**kwargs)
        self.device = device
        self.dimension, self.heads = dimension, heads
        self.feedforward, self.dropout_rate = feedforward, dropout
        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        if not math.isfinite(attention_distance_bias) or attention_distance_bias < 0:
            raise ValueError('Attention distance bias must be finite and nonnegative')
        self.attention_distance_bias = attention_distance_bias
        attention_kwargs = dict(num_heads=heads, key_dim=dimension // heads, dropout=dropout)
        if attention_distance_bias:
            self.attention = DistanceBiasedAttention(attention_distance_bias, **attention_kwargs)
        else:
            self.attention = tf.keras.layers.MultiHeadAttention(**attention_kwargs)
        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(feedforward, activation='gelu'),
            tf.keras.layers.Dropout(dropout), tf.keras.layers.Dense(dimension)])
        self.drop1 = tf.keras.layers.Dropout(dropout)
        self.drop2 = tf.keras.layers.Dropout(dropout)

    def build(self, input_shape):
        with (tf.device(self.device) if self.device is not None else nullcontext()):
            shape = input_shape[0]
            self.norm1.build(shape)
            self.norm2.build(shape)
            self.attention.build(shape, shape)
            self.ffn.build(shape)
            super().build(input_shape)

    def call(self, inputs, training=None):
        with (tf.device(self.device) if self.device is not None else nullcontext()):
            features, valid = inputs
            hidden = self.norm1(features)
            attended = self.attention(hidden, hidden, attention_mask=valid[:, None, :], training=training)
            hidden = features + self.drop1(attended, training=training)
            hidden = hidden + self.drop2(self.ffn(self.norm2(hidden), training=training), training=training)
            return tf.where(valid[..., None], hidden, tf.zeros_like(hidden))

    def frame_pair_logits(self, features):
        """Mean raw query-key logits used by pair losses, before distance bias and masks."""
        with (tf.device(self.device) if self.device is not None else nullcontext()):
            hidden = self.norm1(features)
            queries = tf.cast(self.attention.query_dense(hidden), tf.float32)
            keys = tf.cast(self.attention.key_dense(hidden), tf.float32)
            # Flatten heads so one matmul sums the dot products without a [B,H,T,T] tensor.
            shape = tf.shape(hidden)
            queries = tf.reshape(queries, [shape[0], shape[1], self.dimension])
            keys = tf.reshape(keys, [shape[0], shape[1], self.dimension])
            scale = self.heads * (self.dimension // self.heads) ** 0.5
            return tf.matmul(queries, keys, transpose_b=True) / scale

    def get_config(self):
        return dict(super().get_config(), dimension=self.dimension, heads=self.heads,
                    feedforward=self.feedforward, dropout=self.dropout_rate, device=self.device,
                    attention_distance_bias=self.attention_distance_bias)


@tf.keras.utils.register_keras_serializable(package='ClipClassifier')
class BiGRUBlock(tf.keras.layers.Layer):
    """Concatenate forward/backward states, preserving the requested width."""
    def __init__(self, dimension, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.dimension, self.dropout_rate = dimension, dropout
        self.rnn = tf.keras.layers.Bidirectional(tf.keras.layers.GRU(
            dimension // 2, return_sequences=True, dropout=dropout,
            zero_output_for_mask=True), merge_mode='concat')

    def build(self, input_shape):
        self.rnn.build(input_shape[0])
        super().build(input_shape)

    def call(self, inputs, training=None):
        features, valid = inputs
        hidden = self.rnn(features, mask=valid, training=training)
        return tf.where(valid[..., None], hidden, tf.zeros_like(hidden))

    def get_config(self):
        return dict(super().get_config(), dimension=self.dimension, dropout=self.dropout_rate)


@tf.keras.utils.register_keras_serializable(package='ClipClassifier')
class ClassAttentionPooling(tf.keras.layers.Layer):
    """Class-specific queries or a shared dictionary with K selected atoms/class.

    Concat exports [B,T,C,K] for K>1; sum/dictionary export [B,T,C].
    Legacy K=1 parameter shapes and configuration defaults remain unchanged.
    """
    def __init__(self, classes, queries_per_class=1, query_aggregation='concat',
                 orthogonality_weight=0.0, normalize_queries=False,
                 attention_smoothness_weight=0.0, cross_class_orthogonality_weight=0.0, context_source='encoder', input_context_pooling='log_average', input_std=None, query_dictionary_size=0, dictionary_selection='dynamic', **kwargs):
        super().__init__(**kwargs)
        if not isinstance(queries_per_class, int) or queries_per_class < 1:
            raise ValueError('queries_per_class must be a positive integer')
        if context_source not in ('encoder', 'input'):
            raise ValueError('context_source must be encoder or input')
        if input_context_pooling not in ('log_average', 'linear_power'):
            raise ValueError('input_context_pooling must be log_average or linear_power')
        self.input_context_pooling = input_context_pooling
        self.input_std = None if input_std is None else [float(x) for x in input_std]
        if self.input_std is not None and any(not math.isfinite(x) or x <= 0 for x in self.input_std):
            raise ValueError('input_std must contain finite positive values')
        self.context_source = context_source
        self.classes = classes
        self.queries_per_class = queries_per_class
        if query_aggregation not in ('concat', 'sum', 'dictionary'):
            raise ValueError('query_aggregation must be concat, sum or dictionary')
        if not isinstance(query_dictionary_size, int) or query_dictionary_size < 0:
            raise ValueError('query_dictionary_size must be a nonnegative integer')
        if query_aggregation == 'dictionary':
            if query_dictionary_size < queries_per_class:
                raise ValueError('query_dictionary_size must be at least queries_per_class')
            if orthogonality_weight or cross_class_orthogonality_weight:
                raise ValueError('Class query orthogonality penalties are unavailable for a shared dictionary')
        elif query_dictionary_size:
            raise ValueError('query_dictionary_size requires dictionary aggregation')
        self.query_dictionary_size = query_dictionary_size
        if dictionary_selection not in ('static', 'dynamic'):
            raise ValueError('dictionary_selection must be static or dynamic')
        self.dictionary_selection = dictionary_selection
        if not math.isfinite(orthogonality_weight) or orthogonality_weight < 0:
            raise ValueError('orthogonality_weight must be finite and nonnegative')
        self.query_aggregation = query_aggregation
        self.orthogonality_weight = orthogonality_weight
        if not math.isfinite(cross_class_orthogonality_weight) or cross_class_orthogonality_weight < 0:
            raise ValueError('cross_class_orthogonality_weight must be finite and nonnegative')
        self.cross_class_orthogonality_weight = cross_class_orthogonality_weight
        self.normalize_queries = normalize_queries
        if not math.isfinite(attention_smoothness_weight) or attention_smoothness_weight < 0:
            raise ValueError('attention_smoothness_weight must be finite and nonnegative')
        self.attention_smoothness_weight = attention_smoothness_weight

    def build(self, input_shape):
        dimension = input_shape[0][-1]
        if self.orthogonality_weight and self.queries_per_class > dimension:
            raise ValueError('Orthogonal query count cannot exceed the feature dimension')
        query_shape = ((self.classes, dimension) if self.queries_per_class == 1 else
                       (self.classes, self.queries_per_class, dimension))
        if self.query_aggregation == 'dictionary':
            query_shape = (self.query_dictionary_size, dimension)
            self.selection_logits = self.add_weight(
                name='selection_logits', shape=(self.classes, self.query_dictionary_size),
                initializer=tf.keras.initializers.RandomNormal(stddev=0.01))
            if self.dictionary_selection == 'dynamic':
                self.selector_projection = self.add_weight(
                    name='selector_projection', shape=(dimension, dimension), initializer='glorot_uniform')
                self.selector_bias = self.add_weight(name='selector_bias', shape=(dimension,), initializer='zeros')
                self.selector_classes = self.add_weight(
                    name='selector_classes', shape=(self.classes, dimension), initializer='glorot_uniform')
        self.queries = self.add_weight(name='queries', shape=query_shape, initializer='glorot_uniform')
        value_dimension = input_shape[2][-1] if self.context_source == 'input' else dimension
        if self.context_source == 'input' and self.input_std is not None and len(self.input_std) != value_dimension:
            raise ValueError('input_std must match the input feature dimension')
        width = self.queries_per_class * value_dimension if self.query_aggregation == 'concat' else value_dimension
        self.classifiers = self.add_weight(name='classifiers', shape=(self.classes, width), initializer='glorot_uniform')
        self.bias = self.add_weight(name='bias', shape=(self.classes,), initializer='zeros')
        super().build(input_shape)

    def dictionary_selection_scores(self, atom_contexts):
        """Class-conditioned scores from encoder atom contexts, never input powers."""
        batch = tf.shape(atom_contexts)[0]
        base = tf.broadcast_to(self.selection_logits[None],
                               [batch, self.classes, self.query_dictionary_size])
        if self.dictionary_selection == 'static':
            return base
        hidden = tf.tanh(tf.einsum('bmd,df->bmf', atom_contexts, self.selector_projection)
                         + self.selector_bias)
        return base + tf.einsum('bmf,cf->bcm', hidden, self.selector_classes) / tf.sqrt(
            tf.cast(tf.shape(hidden)[-1], hidden.dtype))

    def dictionary_coefficients(self, features=None, valid=None, surrogate_gradient=False, selection_scores=None):
        """Exactly K positive entries per recording/class, with learned selection.

        A dense softmax straight-through gradient lets unselected candidates learn,
        including K=1 (whose hard normalized coefficient is otherwise constant).
        The forward pass always uses the hard top-K coefficients.
        """
        if selection_scores is None:
            if features is None:
                if self.dictionary_selection == 'dynamic':
                    raise ValueError('Dynamic dictionary selection requires encoder features and valid frames')
                selection_scores = self.selection_logits
            else:
                attention = tf.nn.softmax(self.dictionary_attention_scores(features, valid), axis=1)
                contexts = tf.einsum('btm,btd->bmd', attention, features)
                selection_scores = self.dictionary_selection_scores(contexts)
        indices = tf.math.top_k(selection_scores, k=self.queries_per_class).indices
        mask = tf.reduce_sum(tf.one_hot(indices, self.query_dictionary_size,
                                       dtype=selection_scores.dtype), axis=-2) > 0
        hard = tf.nn.softmax(tf.where(mask, selection_scores,
                                     tf.cast(float('-inf'), selection_scores.dtype)), axis=-1)
        if surrogate_gradient:
            soft = tf.nn.softmax(selection_scores, axis=-1)
            return tf.stop_gradient(hard) + (soft - tf.stop_gradient(soft))
        return hard

    def dictionary_attention_scores(self, features, valid):
        queries = (tf.math.l2_normalize(self.queries, axis=-1, epsilon=1e-12)
                   if self.normalize_queries else self.queries)
        scores = tf.einsum('btd,md->btm', features, queries)
        scores /= tf.sqrt(tf.cast(tf.shape(features)[-1], features.dtype))
        return tf.where(valid[..., None], scores, tf.cast(float('-inf'), scores.dtype))

    def dictionary_context(self, features, valid, values):
        scores = self.dictionary_attention_scores(features, valid)
        atom_attention = tf.nn.softmax(scores, axis=1)
        encoder_contexts = tf.einsum('btm,btd->bmd', atom_attention, features)
        selection_scores = self.dictionary_selection_scores(encoder_contexts)
        coefficients = self.dictionary_coefficients(selection_scores=selection_scores, surrogate_gradient=True)
        weights = tf.einsum('bcm,btm->btc', coefficients, atom_attention)
        if self.context_source == 'input' and self.input_context_pooling == 'linear_power':
            # Mix atom attention before power pooling: summing log contexts would
            # give a geometric rather than arithmetic mixture of acoustic power.
            # Work in log space throughout, including very small atom attention.
            indices = tf.math.top_k(selection_scores, k=self.queries_per_class).indices
            selected_scores = tf.gather(selection_scores, indices, axis=2, batch_dims=2)
            log_coefficients = tf.stop_gradient(tf.nn.log_softmax(
                tf.cast(selected_scores, tf.float64), axis=-1))
            log_attention = tf.nn.log_softmax(tf.cast(scores, tf.float64), axis=1)
            # Avoid an all-minus-infinity reduction on padded frames in backward.
            log_attention = tf.where(valid[..., None], log_attention, tf.zeros_like(log_attention))
            selected_attention = tf.gather(log_attention, indices, axis=2, batch_dims=1)
            mixed_scores = tf.reduce_logsumexp(
                selected_attention + log_coefficients[:, None], axis=-1)
            # Retain exact atom/frame gradients through the stable log mixture;
            # use the dense surrogate only for the discrete class selection.
            surrogate_weights = tf.einsum('bcm,btm->btc', coefficients, tf.stop_gradient(atom_attention))
            safe_weights = tf.where(valid[..., None], surrogate_weights, tf.ones_like(surrogate_weights))
            surrogate_scores = tf.math.log(tf.maximum(safe_weights, tf.cast(1e-30, weights.dtype)))
            surrogate_scores = tf.cast(surrogate_scores, tf.float64)
            mixed_scores = (mixed_scores +
                            (surrogate_scores - tf.stop_gradient(surrogate_scores)))
            mixed_scores = tf.where(valid[..., None], mixed_scores,
                                    tf.constant(float('-inf'), tf.float64))
            pooled = self.power_context(mixed_scores[..., None], values)[:, :, 0]
        else:
            contexts = tf.einsum('btm,btd->bmd', atom_attention, values)
            pooled = tf.einsum('bcm,bmd->bcd', coefficients, contexts)
        return pooled, weights

    def orthogonality_penalty(self):
        """Sum class penalties; normalize query directions and average ordered pairs.

        Diagonal terms are zero for nonzero normalized queries, but keep an
        all-zero query set from giving a misleading zero penalty.
        """
        if self.queries_per_class == 1:
            return tf.zeros((), dtype=self.queries.dtype)
        normalized = tf.math.l2_normalize(self.queries, axis=-1, epsilon=1e-12)
        gram = tf.einsum('ckd,cjd->ckj', normalized, normalized)
        difference = gram - tf.eye(self.queries_per_class, dtype=gram.dtype)[None]
        return tf.reduce_sum(tf.square(difference)) / (self.queries_per_class * (self.queries_per_class - 1))

    def cross_class_orthogonality_penalty(self):
        """Mean squared cosine across all query pairs from distinct classes."""
        if self.classes < 2:
            return tf.zeros((), dtype=self.queries.dtype)
        queries = tf.reshape(self.queries, [self.classes, self.queries_per_class, -1])
        normalized = tf.math.l2_normalize(queries, axis=-1, epsilon=1e-12)
        gram = tf.einsum('ckf,djf->cdkj', normalized, normalized)
        mask = 1 - tf.eye(self.classes, dtype=gram.dtype)
        return tf.reduce_sum(tf.square(gram) * mask[:, :, None, None]) / (
            self.classes * (self.classes - 1) * self.queries_per_class ** 2)

    def weighted_cross_class_penalty(self):
        if not self.cross_class_orthogonality_weight:
            return tf.zeros((), dtype=self.queries.dtype)
        return self.cross_class_orthogonality_weight * self.cross_class_orthogonality_penalty()

    @staticmethod
    def smoothness_penalty(weights, valid):
        """Sum valid adjacent differences squared over time/classes; mean queries/clips."""
        if weights.shape.rank == 3:
            weights = weights[..., None]
        adjacent = valid[:, 1:] & valid[:, :-1]
        differences = weights[:, 1:] - weights[:, :-1]
        squared = tf.where(adjacent[..., None, None], tf.square(differences),
                           tf.zeros_like(differences))
        per_clip_query = tf.reduce_sum(squared, axis=[1, 2])
        return tf.reduce_mean(per_clip_query)

    def weighted_penalties(self, weights, valid):
        zero = tf.zeros((), dtype=weights.dtype)
        orthogonality = (self.orthogonality_weight * self.orthogonality_penalty()
                         if self.orthogonality_weight else zero)
        smoothness = (self.attention_smoothness_weight * self.smoothness_penalty(weights, valid)
                      if self.attention_smoothness_weight else zero)
        return orthogonality, smoothness

    def power_context(self, scores, values):
        """Normalized log of weighted arithmetic mean power, via logsumexp.

        x = (10 log10(P) - mean)/std. The frequency-wise mean cancels
        when converting pooled power back to the same normalized log scale.
        """
        output_dtype = values.dtype
        # Small per-bin std values amplify round-off after the final division.
        # Keep the power/log reduction in float64; return the model's usual dtype.
        values = tf.cast(values, tf.float64)
        scores = tf.cast(scores, tf.float64)
        scale = tf.constant(math.log(10.) / 10., dtype=tf.float64)
        std = tf.ones_like(values[0, 0]) if self.input_std is None else tf.constant(self.input_std, tf.float64)
        log_power = values * std * scale
        log_weights = tf.nn.log_softmax(scores, axis=1)
        if self.query_aggregation == 'sum':
            terms = log_weights[..., None] + log_power[:, :, None, :]
        else:
            terms = log_weights[..., None] + log_power[:, :, None, None, :]
        normalizer = tf.reduce_logsumexp(log_weights, axis=1)[..., None]
        pooled = (tf.reduce_logsumexp(terms, axis=1) - normalizer) / (std * scale)
        return tf.cast(pooled, output_dtype)

    def call(self, inputs):
        features, valid = inputs[:2]
        values = inputs[2] if self.context_source == 'input' else features
        tf.debugging.assert_equal(tf.shape(features)[:2], tf.shape(values)[:2],
                                  message='Scores and context values need matching batch/time axes')
        tf.debugging.assert_equal(tf.reduce_all(tf.reduce_any(valid, axis=1)), True,
                                  message='Each clip must have at least one valid frame')
        if self.query_aggregation == 'dictionary':
            pooled, weights = self.dictionary_context(features, valid, values)
            if self.attention_smoothness_weight:
                self.add_loss(self.attention_smoothness_weight * self.smoothness_penalty(weights, valid))
            return tf.einsum('bcd,cd->bc', pooled, self.classifiers) + self.bias, weights
        queries = self.queries[:, None, :] if self.queries_per_class == 1 else self.queries
        if self.normalize_queries:
            queries = tf.math.l2_normalize(queries, axis=-1, epsilon=1e-12)
        scores = tf.einsum('btd,ckd->btck', features, queries)
        scores /= tf.sqrt(tf.cast(tf.shape(features)[-1], features.dtype))
        if self.query_aggregation == 'sum':
            # Sum raw dot-product scores BEFORE masking and temporal softmax.
            scores = tf.reduce_sum(scores, axis=-1)
            scores = tf.where(valid[..., None], scores, tf.cast(float('-inf'), scores.dtype))
            weights = tf.nn.softmax(scores, axis=1)
            pooled = (self.power_context(scores, values)
                      if self.context_source == 'input' and self.input_context_pooling == 'linear_power'
                      else tf.einsum('btc,btd->bcd', weights, values))
        else:
            scores = tf.where(valid[..., None, None], scores, tf.cast(float('-inf'), scores.dtype))
            weights = tf.nn.softmax(scores, axis=1)
            pooled = (self.power_context(scores, values)
                      if self.context_source == 'input' and self.input_context_pooling == 'linear_power'
                      else tf.einsum('btck,btd->bckd', weights, values))
            pooled = tf.reshape(pooled, [tf.shape(features)[0], self.classes,
                                         self.queries_per_class * tf.shape(values)[-1]])
        if self.orthogonality_weight:
            self.add_loss(self.orthogonality_weight * self.orthogonality_penalty())
        if self.cross_class_orthogonality_weight:
            self.add_loss(self.weighted_cross_class_penalty())
        if self.attention_smoothness_weight:
            self.add_loss(self.attention_smoothness_weight * self.smoothness_penalty(weights, valid))
        logits = tf.einsum('bcd,cd->bc', pooled, self.classifiers) + self.bias
        if self.query_aggregation == 'concat' and self.queries_per_class == 1:
            weights = weights[..., 0]
        return logits, weights

    def get_config(self):
        return dict(super().get_config(), classes=self.classes, queries_per_class=self.queries_per_class,
                    query_aggregation=self.query_aggregation, orthogonality_weight=self.orthogonality_weight,
                    normalize_queries=self.normalize_queries,
                    attention_smoothness_weight=self.attention_smoothness_weight,
                    cross_class_orthogonality_weight=self.cross_class_orthogonality_weight,
                    context_source=self.context_source,
                    input_context_pooling=self.input_context_pooling, input_std=self.input_std,
                    query_dictionary_size=self.query_dictionary_size,
                    dictionary_selection=self.dictionary_selection)

    @classmethod
    def from_config(cls, config):
        # Old dictionary checkpoints contain only the static selection matrix.
        config = dict(config)
        config.setdefault('dictionary_selection', 'static')
        return cls(**config)


@tf.keras.utils.register_keras_serializable(package='ClipClassifier')
class SelectedSequenceHead(tf.keras.layers.Layer):
    """Hard sigmoid frame selection followed by a shared, skip-state GRU.

    Forward states equal running the GRU on the compact selected sequence.
    Straight-through gates provide a biased surrogate gradient to the selector.
    Empty selections have zero state and produce only the class bias.
    """
    def __init__(self, classes, hidden_units=128, selection_threshold=0.5,
                 continuity_weight=0.0, normalize_queries=False, learnable_threshold=False, **kwargs):
        super().__init__(**kwargs)
        if classes < 1 or hidden_units < 1:
            raise ValueError('classes and hidden_units must be positive')
        if not math.isfinite(selection_threshold) or not 0 < selection_threshold < 1:
            raise ValueError('selection_threshold must be in (0,1)')
        if not math.isfinite(continuity_weight) or continuity_weight < 0:
            raise ValueError('continuity_weight must be finite and nonnegative')
        self.classes, self.hidden_units = classes, hidden_units
        self.selection_threshold = selection_threshold
        self.learnable_threshold = learnable_threshold
        self.continuity_weight = continuity_weight
        self.normalize_queries = normalize_queries
        # Interface used by the existing training diagnostics.
        self.query_aggregation, self.context_source = 'selection', 'encoder'
        self.queries_per_class, self.input_context_pooling = 1, 'none'
        self.cell = tf.keras.layers.GRUCell(hidden_units)

    def build(self, input_shape):
        dimension = input_shape[0][-1]
        self.queries = self.add_weight(name='queries', shape=(self.classes, dimension), initializer='glorot_uniform')
        if self.learnable_threshold:
            initial_logit = math.log(self.selection_threshold / (1 - self.selection_threshold))
            self.threshold_logits = self.add_weight(name='threshold_logits', shape=(self.classes,),
                initializer=tf.keras.initializers.Constant(initial_logit))
        else:
            self.selection_bias = self.add_weight(name='selection_bias', shape=(self.classes,), initializer='zeros')
        self.classifiers = self.add_weight(name='classifiers', shape=(self.classes, self.hidden_units), initializer='glorot_uniform')
        self.bias = self.add_weight(name='bias', shape=(self.classes,), initializer='zeros')
        self.cell.build((None, dimension))
        super().build(input_shape)

    @property
    def selection_thresholds(self):
        """Current probability threshold for each class, including legacy heads."""
        if self.learnable_threshold:
            return tf.sigmoid(self.threshold_logits)
        return tf.fill([self.classes], tf.cast(self.selection_threshold, self.compute_dtype))

    @staticmethod
    def continuity_penalty(probabilities, valid):
        adjacent = valid[:, 1:] & valid[:, :-1]
        differences = tf.abs(probabilities[:, 1:] - probabilities[:, :-1])
        # Sum time/classes per recording, then average recordings.
        return tf.reduce_mean(tf.reduce_sum(tf.where(adjacent[..., None], differences,
                                                     tf.zeros_like(differences)), axis=[1, 2]))

    def weighted_penalties(self, weights, valid):
        return tf.zeros((), weights.dtype), self.continuity_weight * self.continuity_penalty(weights, valid)

    def weighted_cross_class_penalty(self):
        return tf.zeros((), self.compute_dtype)

    def call(self, inputs, training=None):
        features, valid = inputs
        queries = tf.math.l2_normalize(self.queries, axis=-1) if self.normalize_queries else self.queries
        scores = tf.einsum('btd,cd->btc', features, queries) / tf.sqrt(tf.cast(tf.shape(features)[-1], features.dtype))
        if self.learnable_threshold:
            probabilities = tf.where(valid[..., None], tf.sigmoid(scores), tf.zeros_like(scores))
            hard = tf.cast((scores > self.threshold_logits) & valid[..., None], features.dtype)
            surrogate = tf.where(valid[..., None], tf.sigmoid(scores - self.threshold_logits), tf.zeros_like(scores))
        else:
            probabilities = tf.where(valid[..., None], tf.sigmoid(scores + self.selection_bias), tf.zeros_like(scores))
            hard = tf.cast(probabilities > self.selection_threshold, features.dtype)
            surrogate = probabilities
        gates = surrogate + tf.stop_gradient(hard - surrogate)
        batch = tf.shape(features)[0]
        state = tf.zeros([batch * self.classes, self.hidden_units], features.dtype)

        def body(t, state):
            frame = tf.repeat(features[:, t], self.classes, axis=0)
            candidate, _ = self.cell(frame, [state], training=training)
            gate = tf.reshape(gates[:, t], [-1, 1])
            return t + 1, state + gate * (candidate - state)

        _, state = tf.while_loop(lambda t, _: t < tf.shape(features)[1], body,
                                 (tf.constant(0), state))
        state = tf.reshape(state, [batch, self.classes, self.hidden_units])
        logits = tf.einsum('bcu,cu->bc', state, self.classifiers) + self.bias
        if self.continuity_weight:
            self.add_loss(self.continuity_weight * self.continuity_penalty(probabilities, valid))
        return logits, probabilities

    def get_config(self):
        return dict(super().get_config(), classes=self.classes, hidden_units=self.hidden_units,
                    selection_threshold=self.selection_threshold, continuity_weight=self.continuity_weight,
                    normalize_queries=self.normalize_queries, learnable_threshold=self.learnable_threshold)


@tf.keras.utils.register_keras_serializable(package='ClipClassifier')
class SpeechPoolingHead(tf.keras.layers.Layer):
    """No attention: masked temporal mean/max, an MLP, and one speech logit."""
    def __init__(self, hidden_units=128, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.hidden_units, self.dropout_rate = hidden_units, dropout
        self.hidden = tf.keras.layers.Dense(hidden_units, activation='relu')
        self.dropout = tf.keras.layers.Dropout(dropout)
        self.classifier = tf.keras.layers.Dense(1)

    def build(self, input_shape):
        dimension = input_shape[0][-1]
        self.hidden.build((None, 2 * dimension))
        self.classifier.build((None, self.hidden_units))
        super().build(input_shape)

    def call(self, inputs, training=None):
        features, valid = inputs
        count = tf.reduce_sum(tf.cast(valid, features.dtype), axis=1, keepdims=True)
        tf.debugging.assert_positive(count, message='Speech pooling needs at least one valid frame')
        mean = tf.reduce_sum(tf.where(valid[..., None], features, tf.zeros_like(features)), axis=1) / count
        maximum = tf.reduce_max(tf.where(valid[..., None], features,
                                         tf.cast(float('-inf'), features.dtype)), axis=1)
        pooled = tf.concat([mean, maximum], axis=-1)
        return self.classifier(self.dropout(self.hidden(pooled), training=training))

    def get_config(self):
        return dict(super().get_config(), hidden_units=self.hidden_units, dropout=self.dropout_rate)



@tf.keras.utils.register_keras_serializable(package='ClipClassifier')
class AutoregressiveSED(tf.keras.layers.Layer):
    """GRU decoder; teacher labels are accepted only by explicit decode calls."""
    def __init__(self, classes=10, hidden_units=128, **kwargs):
        super().__init__(**kwargs)
        if classes < 1 or hidden_units < 1:
            raise ValueError('classes and hidden_units must be positive')
        self.classes = classes
        self.hidden_units = hidden_units
        self.cell = tf.keras.layers.GRUCell(hidden_units)
        self.classifier = tf.keras.layers.Dense(classes)

    def build(self, input_shape):
        self.cell.build((None, input_shape[0][-1] + self.classes))
        self.classifier.build((None, self.hidden_units))
        super().build(input_shape)

    def decode(self, features, valid, targets=None, training=False):
        """Predict current labels from h_t and previous labels/probabilities."""
        batch, steps = tf.shape(features)[0], tf.shape(features)[1]
        state = tf.zeros((batch, self.hidden_units), dtype=features.dtype)
        previous = tf.zeros((batch, self.classes), dtype=features.dtype)
        teacher = (tf.concat([tf.zeros_like(targets[:, :1]), targets[:, :-1]], axis=1)
                   if targets is not None else None)
        outputs = tf.TensorArray(features.dtype, size=steps)

        def body(t, state, previous, outputs):
            feedback = tf.cast(teacher[:, t], features.dtype) if teacher is not None else previous
            hidden, new_state = self.cell(tf.concat([features[:, t], feedback], axis=-1),
                                          [state], training=training)
            logits = self.classifier(hidden)
            active = valid[:, t, None]
            state = tf.where(active, new_state[0], state)
            previous = tf.where(active, tf.sigmoid(logits), previous)
            logits = tf.where(active, logits, tf.zeros_like(logits))
            return t + 1, state, previous, outputs.write(t, logits)

        _, _, _, outputs = tf.while_loop(lambda t, *_: t < steps, body,
                                         (tf.constant(0), state, previous, outputs))
        return tf.transpose(outputs.stack(), [1, 0, 2])

    def call(self, inputs, training=False):
        # Ordinary model calls, validation and inference are always free-running.
        return self.decode(inputs[0], inputs[1], training=training)

    def get_config(self):
        return dict(super().get_config(), classes=self.classes, hidden_units=self.hidden_units)


@tf.keras.utils.register_keras_serializable(package='ClipClassifier')
class SEDDecoderBlock(tf.keras.layers.Layer):
    """Causal label self-attention followed by attention to encoder frames."""
    def __init__(self, dimension, heads, feedforward, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.dimension, self.heads = dimension, heads
        self.feedforward, self.dropout_rate = feedforward, dropout
        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.norm3 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        options = dict(num_heads=heads, key_dim=dimension // heads, dropout=dropout)
        self.self_attention = tf.keras.layers.MultiHeadAttention(**options)
        self.cross_attention = tf.keras.layers.MultiHeadAttention(**options)
        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(feedforward, activation='gelu'),
            tf.keras.layers.Dropout(dropout),
            tf.keras.layers.Dense(dimension)])
        self.drop1 = tf.keras.layers.Dropout(dropout)
        self.drop2 = tf.keras.layers.Dropout(dropout)
        self.drop3 = tf.keras.layers.Dropout(dropout)

    def build(self, input_shape):
        shape, memory_shape, _ = input_shape
        for norm in (self.norm1, self.norm2, self.norm3):
            norm.build(shape)
        self.self_attention.build(shape, shape)
        self.cross_attention.build(shape, memory_shape)
        self.ffn.build(shape)
        super().build(input_shape)

    def _finish(self, hidden, context, valid, training):
        hidden = hidden + self.drop2(context, training=training)
        hidden = hidden + self.drop3(self.ffn(self.norm3(hidden), training=training), training=training)
        return tf.where(valid[..., None], hidden, tf.zeros_like(hidden))

    def call(self, inputs, training=False):
        hidden, memory, valid = inputs
        normalized = self.norm1(hidden)
        attended = self.self_attention(
            normalized, normalized, attention_mask=valid[:, None, :],
            use_causal_mask=True, training=training)
        hidden = hidden + self.drop1(attended, training=training)
        context = self.cross_attention(
            self.norm2(hidden), memory, attention_mask=valid[:, None, :], training=training)
        return self._finish(hidden, context, valid, training)

    def step(self, hidden, memory_keys, memory_values, valid, t, cache, training):
        # Use the same MHA projections and computation as the parallel pass.
        normalized = self.norm1(hidden)
        queries = self.self_attention.query_dense(normalized)
        keys = self.self_attention.key_dense(normalized)
        values = self.self_attention.value_dense(normalized)
        indices = tf.stack([tf.range(tf.shape(hidden)[0]),
                            tf.fill([tf.shape(hidden)[0]], t)], axis=1)
        keys = tf.tensor_scatter_nd_update(cache[0], indices, keys[:, 0])
        values = tf.tensor_scatter_nd_update(cache[1], indices, values[:, 0])
        def first_position():
            # A single valid key has probability one. Preserve attention
            # dropout without applying softmax to a singleton dimension.
            weights = tf.broadcast_to(
                tf.cast(valid[:, None, None, :1], values.dtype),
                [tf.shape(hidden)[0], self.heads, 1, 1])
            weights = self.self_attention._dropout_layer(weights, training=training)
            return values[:, :1] * tf.transpose(weights, [0, 2, 1, 3])

        def later_positions():
            attended, _ = self.self_attention._compute_attention(
                queries, keys[:, :t + 1], values[:, :t + 1],
                attention_mask=valid[:, None, :t + 1], training=training)
            return attended

        attended = tf.cond(tf.equal(t, 0), first_position, later_positions)
        hidden = hidden + self.drop1(self.self_attention.output_dense(attended), training=training)
        queries = self.cross_attention.query_dense(self.norm2(hidden))
        context, _ = self.cross_attention._compute_attention(
            queries, memory_keys, memory_values,
            attention_mask=valid[:, None, :], training=training)
        context = self.cross_attention.output_dense(context)
        return self._finish(hidden, context, valid[:, t:t + 1], training), (keys, values)

    def get_config(self):
        return dict(super().get_config(), dimension=self.dimension, heads=self.heads,
                    feedforward=self.feedforward, dropout=self.dropout_rate)


@tf.keras.utils.register_keras_serializable(package='ClipClassifier')
class TransformerSED(tf.keras.layers.Layer):
    """Teacher-forced training and cached autoregressive multi-label inference."""
    def __init__(self, classes=10, dimension=128, layers=2, heads=4,
                 feedforward=512, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        if min(classes, dimension, layers, heads, feedforward) < 1 or dimension % heads:
            raise ValueError('Decoder needs positive sizes and dimension divisible by heads')
        if not 0 <= dropout < 1:
            raise ValueError('Decoder dropout must be in [0,1)')
        self.classes, self.dimension, self.layers = classes, dimension, layers
        self.heads, self.feedforward, self.dropout_rate = heads, feedforward, dropout
        self.label_projection = tf.keras.layers.Dense(dimension)
        self.memory_projection = tf.keras.layers.Dense(dimension)
        self.position = PositionEncoding()
        self.blocks = [SEDDecoderBlock(dimension, heads, feedforward, dropout)
                       for _ in range(layers)]
        self.output_norm = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.classifier = tf.keras.layers.Dense(classes)

    def build(self, input_shape):
        shape = (None, None, self.dimension)
        self.label_projection.build((None, None, self.classes))
        self.memory_projection.build(input_shape[0])
        for block in self.blocks:
            block.build([shape, shape, input_shape[1]])
        self.output_norm.build(shape)
        self.classifier.build(shape)
        super().build(input_shape)

    def decode(self, features, valid, targets=None, training=False):
        if not self.built:
            self.build([features.shape, valid.shape])
        memory = self.memory_projection(features)
        if targets is not None:
            teacher = tf.concat([tf.zeros_like(targets[:, :1]), targets[:, :-1]], axis=1)
            hidden = self.position([self.label_projection(tf.cast(teacher, features.dtype)), valid])
            for block in self.blocks:
                hidden = block([hidden, memory, valid], training=training)
            logits = self.classifier(self.output_norm(hidden))
            return tf.where(valid[..., None], logits, tf.zeros_like(logits))

        batch, steps = tf.shape(features)[0], tf.shape(features)[1]
        positions = self.position([tf.zeros_like(memory), valid])
        previous = tf.zeros((batch, self.classes), dtype=features.dtype)
        cache_shape = [batch, steps, self.heads, self.dimension // self.heads]
        caches = tuple((tf.zeros(cache_shape, features.dtype), tf.zeros(cache_shape, features.dtype))
                       for _ in self.blocks)
        memories = tuple((block.cross_attention.key_dense(memory),
                          block.cross_attention.value_dense(memory)) for block in self.blocks)
        outputs = tf.TensorArray(features.dtype, size=steps)

        def body(t, previous, caches, outputs):
            hidden = self.label_projection(previous[:, None]) + positions[:, t:t + 1]
            updated = []
            for block, cached, projected in zip(self.blocks, caches, memories):
                hidden, cached = block.step(hidden, projected[0], projected[1],
                                            valid, t, cached, training)
                updated.append(cached)
            logits = self.classifier(self.output_norm(hidden))[:, 0]
            active = valid[:, t, None]
            previous = tf.where(active, tf.sigmoid(logits), previous)
            logits = tf.where(active, logits, tf.zeros_like(logits))
            return t + 1, previous, tuple(updated), outputs.write(t, logits)

        _, _, _, outputs = tf.while_loop(
            lambda t, *_: t < steps, body, (tf.constant(0), previous, caches, outputs))
        return tf.transpose(outputs.stack(), [1, 0, 2])

    def call(self, inputs, training=False):
        return self.decode(inputs[0], inputs[1], training=training)

    def get_config(self):
        return dict(super().get_config(), classes=self.classes, dimension=self.dimension,
                    layers=self.layers, heads=self.heads, feedforward=self.feedforward,
                    dropout=self.dropout_rate)


def build_inspection_model(model):
    """Keep ALL class logits, but expose only classes that actually use attention."""
    clip_output = model.output[0] if isinstance(model.output, list) else model.output
    return tf.keras.Model(model.input, [clip_output, model.get_layer('class_attention').output[1]],
                          name='clip_attention_inspector')


def build_models(features=128, classes=10, dimension=128, heads=4, layers=2,
                 feedforward=512, dropout=0.1, queries_per_class=1, encoder='transformer',
                 query_aggregation='concat', orthogonality_weight=0.0, normalize_queries=False,
                 attention_smoothness_weight=0.0, speech_head='attention', speech_hidden_units=128,
                 cross_class_orthogonality_weight=0.0, sed_head=False, masked_feature_head=False, masked_hidden_units=128,
                 sed_decoder='linear', sed_hidden_units=128, context_source='encoder',
                 input_context_pooling='linear_power', input_std=None, query_dictionary_size=0,
                 pooling='attention', selection_threshold=0.5, selection_hidden_units=128,
                 selection_continuity_weight=0.0, transformer_devices=None,
                 attention_distance_bias=0.0, sed_decoder_dimension=128,
                 sed_decoder_layers=2, sed_decoder_heads=4, sed_decoder_feedforward=512,
                 sed_decoder_dropout=0.1):
    """Return classifier and an inspection model sharing all parameters.

    For input contexts, input_std must match the per-bin standard deviations
    used to normalize the supplied features (None means unit deviations).
    """
    if min(features, classes, dimension, layers) <= 0:
        raise ValueError('Model dimensions and layer count must be positive')
    if sed_decoder not in ('linear', 'autoregressive', 'transformer'):
        raise ValueError('sed_decoder must be linear, autoregressive, or transformer')
    if sed_hidden_units < 1:
        raise ValueError('sed_hidden_units must be positive')
    if encoder not in ('transformer', 'bigru'):
        raise ValueError('encoder must be transformer or bigru')
    if speech_head not in ('attention', 'mlp'):
        raise ValueError('speech_head must be attention or mlp')
    if speech_head == 'mlp' and (classes < 2 or speech_hidden_units < 1):
        raise ValueError('Separate speech head needs at least two classes and positive hidden units')
    if not 0 <= dropout < 1:
        raise ValueError('dropout must be in [0,1)')
    if encoder == 'transformer' and (heads < 1 or feedforward < 1 or dimension % heads):
        raise ValueError('Transformer needs positive heads/feedforward and dimension divisible by heads')
    if attention_distance_bias and encoder != 'transformer':
        raise ValueError('Attention distance bias requires a Transformer encoder')
    if encoder == 'bigru' and dimension % 2:
        raise ValueError('BiGRU dimension must be even: half the units run in each direction')
    if transformer_devices is not None:
        if encoder != 'transformer' or not sed_head or sed_decoder != 'linear':
            raise ValueError('Transformer device placement requires a Transformer and a linear SED head')
        if len(transformer_devices) != layers:
            raise ValueError('Specify one device for each Transformer block')

    def place(layer, name, device):
        if device is None:
            return layer
        return DevicePlacedLayer(layer, device, name=name)

    first_device = transformer_devices[0] if transformer_devices is not None else None
    last_device = transformer_devices[-1] if transformer_devices is not None else None
    inputs = tf.keras.Input(shape=(None, features), name='features')
    valid = tf.keras.Input(shape=(None,), dtype='bool', name='valid_frames')
    hidden = place(tf.keras.layers.Dense(dimension, name='feature_projection'),
                   'feature_projection', first_device)(inputs)
    if encoder == 'transformer':
        hidden = place(PositionEncoding(name='position_encoding'), 'position_encoding',
                       first_device)([hidden, valid])
        for index in range(layers):
            device = transformer_devices[index] if transformer_devices is not None else None
            hidden = TransformerBlock(dimension, heads, feedforward, dropout, device=device,
                                      attention_distance_bias=attention_distance_bias,
                                      name=f'transformer_{index}')([hidden, valid])
    else:
        for index in range(layers):
            hidden = BiGRUBlock(dimension, dropout, name=f'bigru_{index}')([hidden, valid])
    hidden = place(tf.keras.layers.LayerNormalization(epsilon=1e-6, name='encoder_output'),
                   'encoder_output', last_device)(hidden)
    # Label order in this project is Speech, then the nine other event classes.
    attention_classes = classes if speech_head == 'attention' else classes - 1
    if pooling not in ('attention', 'selected_sequence'):
        raise ValueError('pooling must be attention or selected_sequence')
    if pooling == 'selected_sequence':
        if (queries_per_class != 1 or query_dictionary_size or query_aggregation != 'concat'
                or context_source != 'encoder' or orthogonality_weight
                or cross_class_orthogonality_weight or attention_smoothness_weight):
            raise ValueError('Selected sequences require one query/class, encoder values, and no attention penalties; use selection_continuity_weight')
        logits, weights = SelectedSequenceHead(
            attention_classes, hidden_units=selection_hidden_units,
            selection_threshold=selection_threshold, continuity_weight=selection_continuity_weight,
            normalize_queries=normalize_queries, learnable_threshold=True, name='class_attention')([hidden, valid])
    else:
        logits, weights = ClassAttentionPooling(attention_classes, queries_per_class=queries_per_class,
                                               query_aggregation=query_aggregation,
                                               query_dictionary_size=query_dictionary_size,
                                               orthogonality_weight=orthogonality_weight,
                                               cross_class_orthogonality_weight=cross_class_orthogonality_weight,
                                               normalize_queries=normalize_queries,
                                               attention_smoothness_weight=attention_smoothness_weight,
                                               context_source=context_source,
                                               input_context_pooling=input_context_pooling, input_std=input_std,
                                               name='class_attention')(
                                                   [hidden, valid, inputs] if context_source == 'input' else [hidden, valid])
    if speech_head == 'mlp':
        speech_logit = SpeechPoolingHead(speech_hidden_units, dropout, name='speech_head')([hidden, valid])
        logits = tf.keras.layers.Concatenate(axis=-1, name='class_logits')([speech_logit, logits])
    model_inputs = {'features': inputs, 'valid_frames': valid}
    outputs = [logits]
    if sed_head:
        if sed_decoder == 'transformer':
            outputs.append(TransformerSED(
                classes=classes, dimension=sed_decoder_dimension, layers=sed_decoder_layers,
                heads=sed_decoder_heads, feedforward=sed_decoder_feedforward,
                dropout=sed_decoder_dropout, name='sed_logits')([hidden, valid]))
        elif sed_decoder == 'autoregressive':
            outputs.append(AutoregressiveSED(classes, sed_hidden_units, name='sed_logits')([hidden, valid]))
        else:
            outputs.append(place(tf.keras.layers.Dense(classes, name='sed_logits'),
                                 'sed_logits', last_device)(hidden))
    if masked_feature_head:
        if masked_hidden_units < 1:
            raise ValueError('masked_hidden_units must be positive')
        prediction = tf.keras.layers.Dense(masked_hidden_units, activation='gelu', name='masked_feature_hidden')(hidden)
        outputs.append(tf.keras.layers.Dense(features, name='masked_feature_prediction')(prediction))
    if len(outputs) == 1:
        outputs = outputs[0]
    model = tf.keras.Model(model_inputs, outputs, name=f'{encoder}_clip_classifier')
    return model, build_inspection_model(model)
