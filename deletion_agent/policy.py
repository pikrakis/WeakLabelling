"""Recurrent actor-critic with a stop gate and conditional interval decisions."""
import numpy as np
import tensorflow as tf

from .environment import start_mask, end_mask


class DeletionPolicy(tf.keras.Model):
    def __init__(self, hidden_units=64, num_classes=1, class_embedding_units=16):
        super().__init__(name='deletion_policy')
        if hidden_units < 4 or hidden_units % 2:
            raise ValueError('Policy hidden units must be an even integer >= 4')
        self.hidden_units = hidden_units
        if num_classes < 1 or class_embedding_units < 1:
            raise ValueError('Class count and class embedding size must be positive')
        self.num_classes = num_classes
        self.class_embedding_units = class_embedding_units
        # A single-class model keeps the original architecture and checkpoint layout.
        self.class_embedding = (tf.keras.layers.Embedding(num_classes, class_embedding_units)
                                if num_classes > 1 else None)
        self.projection = tf.keras.layers.Dense(hidden_units, activation='tanh')
        self.encoder = tf.keras.layers.Bidirectional(
            tf.keras.layers.GRU(hidden_units//2, return_sequences=True))
        self.history = tf.keras.layers.GRUCell(hidden_units)
        self.stop_head = tf.keras.layers.Dense(1)
        self.value_head = tf.keras.layers.Dense(1)
        self.start_features = tf.keras.layers.Dense(hidden_units)
        self.start_context = tf.keras.layers.Dense(hidden_units)
        self.start_head = tf.keras.layers.Dense(1)
        self.end_hidden = tf.keras.layers.Dense(hidden_units, activation='tanh')
        self.end_head = tf.keras.layers.Dense(1)

    def build(self, input_shape):
        h = self.hidden_units
        self.projection.build((1, None, 129))
        self.encoder.build((1, None, h))
        if self.class_embedding is not None:
            self.class_embedding.build(())
        self.history.build((1, h+11+(self.class_embedding_units if self.class_embedding is not None else 0)))
        for layer in (self.stop_head, self.value_head, self.start_features,
                      self.start_context, self.start_head, self.end_head):
            layer.build((None, h))
        self.end_hidden.build((None, 3*h+1))
        super().build(input_shape)

    def call(self, inputs, training=False):
        features, positions, summary, memory = (inputs[k] for k in
                                               ('features', 'positions', 'summary', 'memory'))
        x = tf.concat([features, positions[:, None]], axis=-1)[None]
        encoded = self.encoder(self.projection(x), training=training)[0]
        context_inputs = [tf.reduce_mean(encoded, axis=0), summary]
        if self.class_embedding is not None:
            context_inputs.append(self.class_embedding(inputs['class_index']))
        global_input = tf.concat(context_inputs, axis=0)[None]
        context, _ = self.history(global_input, [memory[None]], training=training)
        context = context[0]
        start_logits = self.start_head(tf.tanh(
            self.start_features(encoded)+self.start_context(context[None])))[:, 0]
        return dict(stop_logit=self.stop_head(context[None])[0, 0],
                    value=self.value_head(context[None])[0, 0], start_logits=start_logits,
                    encoded=encoded, context=context, memory=context)

    def endpoint_logits(self, output, start):
        encoded, context = output['encoded'], output['context']
        n = tf.shape(encoded)[0]
        selected = tf.broadcast_to(encoded[start][None], tf.shape(encoded))
        context = tf.broadcast_to(context[None], tf.shape(encoded))
        lengths = (tf.cast(tf.range(n)-start+1, tf.float32)/tf.cast(n, tf.float32))[:, None]
        return self.end_head(self.end_hidden(tf.concat([encoded, selected, context, lengths], -1)))[:, 0]

    def initialize(self):
        inputs = dict(features=tf.zeros((2, 128)), positions=tf.zeros(2),
                      summary=tf.zeros(11), memory=tf.zeros(self.hidden_units), class_index=tf.constant(0))
        output = self(inputs)
        self.endpoint_logits(output, 0)
        return self


def policy_inputs(observation, mean, std, memory):
    return dict(features=tf.convert_to_tensor((observation['features']-mean)/std, tf.float32),
                positions=tf.convert_to_tensor(observation['positions'], tf.float32),
                summary=tf.convert_to_tensor(observation['summary'], tf.float32), memory=memory,
                class_index=tf.convert_to_tensor(observation.get('class_index', 0), tf.int32))


def categorical_terms(logits, mask, choice):
    logits = tf.where(tf.convert_to_tensor(mask), logits, tf.constant(-1e9, logits.dtype))
    logs = tf.nn.log_softmax(logits)
    entropy = -tf.reduce_sum(tf.exp(logs)*logs)
    return logs[choice], entropy


def action_terms(policy, output, action, length, config):
    """Log probability of the sampled joint action and local head entropies."""
    stop = output['stop_logit']
    p = tf.sigmoid(stop)
    entropy = -(p*tf.math.log_sigmoid(stop)+(1-p)*tf.math.log_sigmoid(-stop))
    if action is None:
        return tf.math.log_sigmoid(stop), entropy
    start, end = action
    start_log, start_entropy = categorical_terms(output['start_logits'], start_mask(length, config), start)
    end_log, end_entropy = categorical_terms(policy.endpoint_logits(output, start),
                                             end_mask(length, start, config), end)
    return tf.math.log_sigmoid(-stop)+start_log+end_log, entropy+start_entropy+end_entropy


def choose_action(policy, output, length, config, rng=None, stop_threshold=.5):
    """rng selects sampling; None selects the deterministic inference procedure."""
    stop_probability = float(tf.sigmoid(output['stop_logit']))
    stop = rng.random() < stop_probability if rng is not None else stop_probability >= stop_threshold
    if stop:
        return None

    def choose(logits, mask):
        valid = np.flatnonzero(mask)
        scores = np.asarray(logits.numpy(), dtype=np.float64)[valid]
        if rng is None:
            return int(valid[np.argmax(scores)])
        probabilities = np.exp(scores-scores.max())
        probabilities /= probabilities.sum()
        return int(rng.choice(valid, p=probabilities))

    start = choose(output['start_logits'], start_mask(length, config))
    end = choose(policy.endpoint_logits(output, start), end_mask(length, start, config))
    return start, end
