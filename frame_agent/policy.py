"""Recurrent action/outcome memory and a STOP-or-single-frame actor/critic."""
import numpy as np
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package='FrameAgent')
class FramePolicy(tf.keras.Model):
    def __init__(self, classes, hidden_units=64, **kwargs):
        super().__init__(**kwargs)
        if classes < 1 or hidden_units < 4 or hidden_units % 2:
            raise ValueError('Class count must be positive; hidden units must be even and >= 4')
        self.classes, self.hidden_units = classes, hidden_units
        self.projection = tf.keras.layers.Dense(hidden_units, activation='tanh')
        self.encoder = tf.keras.layers.Bidirectional(tf.keras.layers.GRU(hidden_units//2, return_sequences=True))
        self.memory_cell = tf.keras.layers.GRUCell(hidden_units)
        self.context_layer = tf.keras.layers.Dense(hidden_units, activation='tanh')
        self.frame_features = tf.keras.layers.Dense(hidden_units)
        self.frame_context = tf.keras.layers.Dense(hidden_units)
        self.frame_head = tf.keras.layers.Dense(1)
        self.stop_head = tf.keras.layers.Dense(1)
        self.value_head = tf.keras.layers.Dense(1)

    def build(self, input_shape):
        h = self.hidden_units
        self.projection.build((1, None, 129))
        self.encoder.build((1, None, h))
        self.memory_cell.build((1, 134+2*self.classes))
        self.context_layer.build((1, 2*h+self.classes))
        for layer in (self.frame_features, self.frame_context, self.frame_head, self.stop_head, self.value_head):
            layer.build((None, h))
        super().build(input_shape)

    def call(self, inputs, training=False):
        encoded = self.encoder(self.projection(tf.concat(
            [inputs['features'], inputs['positions'][:, None]], axis=-1)[None]), training=training)[0]
        # Memory updates only from the latest action/outcome event, not pooled audio.
        memory, _ = self.memory_cell(inputs['event'][None], [inputs['memory'][None]], training=training)
        context = self.context_layer(tf.concat([memory[0], tf.reduce_mean(encoded, axis=0),
                                                inputs['probabilities']], axis=-1)[None])
        frame_logits = self.frame_head(tf.tanh(self.frame_features(encoded)+self.frame_context(context)))[:, 0]
        return dict(frame_logits=frame_logits, stop_logit=self.stop_head(context)[0, 0],
                    value=self.value_head(context)[0, 0], memory=memory[0])

    def initialize(self):
        self(dict(features=tf.zeros((2, 128)), positions=tf.zeros(2),
                  event=tf.zeros(134+2*self.classes), probabilities=tf.zeros(self.classes),
                  memory=tf.zeros(self.hidden_units)))
        return self

    def get_config(self):
        return dict(super().get_config(), classes=self.classes, hidden_units=self.hidden_units)


def policy_inputs(observation, mean, std, memory):
    removed = ((observation['removed_frame']-mean)/std if observation['summary'][0]
               else np.zeros(128, dtype=np.float32))
    event = np.concatenate([observation['probabilities'], observation['probability_change'], removed,
                            observation['removal_coordinates'], observation['summary']])
    return dict(features=tf.convert_to_tensor((observation['features']-mean)/std, tf.float32),
                positions=tf.convert_to_tensor(observation['positions'], tf.float32),
                probabilities=tf.convert_to_tensor(observation['probabilities'], tf.float32),
                event=tf.convert_to_tensor(event, tf.float32), memory=memory)


def action_terms(output, action):
    stop = output['stop_logit']
    p = tf.sigmoid(stop)
    logs = tf.nn.log_softmax(output['frame_logits'])
    frame_entropy = -tf.reduce_sum(tf.exp(logs)*logs)
    gate_entropy = -(p*tf.math.log_sigmoid(stop)+(1-p)*tf.math.log_sigmoid(-stop))
    entropy = gate_entropy+(1-p)*frame_entropy  # Exact joint STOP/frame entropy.
    log_probability = tf.math.log_sigmoid(stop) if action is None else tf.math.log_sigmoid(-stop)+logs[action]
    return log_probability, entropy


def choose_action(output, rng=None, stop_threshold=.5):
    p = float(tf.sigmoid(output['stop_logit']))
    stop = rng.random() < p if rng is not None else p >= stop_threshold
    if stop:
        return None
    if rng is None:
        return int(tf.argmax(output['frame_logits']))
    scores = np.asarray(output['frame_logits'], dtype=np.float64)
    probabilities = np.exp(scores-scores.max())
    return int(rng.choice(len(scores), p=probabilities/probabilities.sum()))
