"""Class-owned sparse atoms with audio-only evidence and temporal supervision."""
import tensorflow as tf
from .sparse_coding import SparseCodingGraph


@tf.keras.utils.register_keras_serializable(package='SparseCoding')
class DictionaryEvidence(tf.keras.layers.Layer):
    """Evidence is the mean squared weighted cosine to each class's atoms.

    Dense probes deliberately bypass support selection: an absent class cannot
    escape the discrimination loss merely by losing a top-k competition.
    """
    def __init__(self, classes, atoms_per_class, background_atoms, **kwargs):
        super().__init__(**kwargs)
        self.classes = classes
        self.atoms_per_class = atoms_per_class
        self.background_atoms = background_atoms

    def build(self, input_shape):
        self.log_scale = self.add_weight(name='log_scale', shape=(self.classes,),
                                         initializer=tf.keras.initializers.Constant(2.))
        self.bias = self.add_weight(name='bias', shape=(self.classes,), initializer='zeros')
        self.background_bias = self.add_weight(name='background_bias', shape=(), initializer='zeros')
        super().build(input_shape)

    def call(self, inputs):
        features, codes, dictionary, weights, valid = inputs
        event_count = self.classes*self.atoms_per_class
        background = tf.einsum('btm,fm->btf', codes[..., event_count:], dictionary[:, event_count:])
        # Do not let the probe loss train background to erase event evidence.
        residual = features-tf.stop_gradient(background)
        atoms = dictionary[:, :event_count]
        correlation = tf.einsum('btf,fm->btm', weights*residual, atoms)
        atom_energy = tf.einsum('btf,fm->btm', weights, tf.square(atoms))
        signal_energy = tf.reduce_sum(weights*tf.square(residual), axis=-1, keepdims=True)
        cosine_squared = tf.math.divide_no_nan(tf.square(correlation),
                                               tf.maximum(atom_energy*signal_energy, 1e-8))
        evidence = tf.reduce_mean(tf.reshape(cosine_squared,
            [tf.shape(features)[0], tf.shape(features)[1], self.classes, self.atoms_per_class]), axis=-1)
        logits = tf.nn.softplus(self.log_scale)*tf.math.log1p(100.*evidence)+self.bias
        # No-event probability: all foreground classes absent; ambient atoms
        # themselves may remain active underneath events.
        log_background = tf.reduce_sum(tf.math.log_sigmoid(-logits), axis=-1, keepdims=True)
        bg_logits = log_background-tf.math.log(-tf.math.expm1(tf.minimum(log_background, -1e-7)))
        logits = tf.concat([logits, bg_logits+self.background_bias], axis=-1)
        return tf.where(valid[..., None], logits, tf.zeros_like(logits)), evidence

    def get_config(self):
        return dict(super().get_config(), classes=self.classes, atoms_per_class=self.atoms_per_class,
                    background_atoms=self.background_atoms)


def build_discriminative_dictionary(classes, atoms_per_class=32, background_atoms=32, features=128, **kwargs):
    if min(classes, atoms_per_class, background_atoms) < 1:
        raise ValueError('Class and atom counts must be positive')
    x = tf.keras.Input((None, features), name='features')
    valid = tf.keras.Input((None,), dtype='bool', name='valid_frames')
    graph = SparseCodingGraph(atoms=classes*atoms_per_class+background_atoms, name='sparse_coding', **kwargs)
    wrapper = DiscriminativeGraph(graph, classes, atoms_per_class, background_atoms, name='classification')
    outputs = wrapper([x, valid])
    return tf.keras.Model(dict(features=x, valid_frames=valid), outputs)


@tf.keras.utils.register_keras_serializable(package='SparseCoding')
class DiscriminativeGraph(tf.keras.layers.Layer):
    def __init__(self, graph, classes, atoms_per_class, background_atoms, **kwargs):
        super().__init__(**kwargs)
        self.graph = (tf.keras.layers.deserialize(graph) if isinstance(graph, dict) else graph)
        self.classes, self.atoms_per_class, self.background_atoms = classes, atoms_per_class, background_atoms
        self.head = DictionaryEvidence(classes, atoms_per_class, background_atoms)

    def build(self, input_shape):
        if not self.graph.built:
            self.graph.build(input_shape)
        if not self.head.built:
            self.head.build(None)
        super().build(input_shape)

    def call(self, inputs):
        x, valid = inputs
        reconstruction, codes = self.graph([x, valid])
        logits, evidence = self.head([x, codes, self.graph.dictionary(), self.graph.reconstruction_weights(x, valid), valid])
        return dict(reconstruction=reconstruction, codes=codes, logits=logits, evidence=evidence)

    def get_config(self):
        return dict(super().get_config(), graph=tf.keras.layers.serialize(self.graph), classes=self.classes,
                    atoms_per_class=self.atoms_per_class, background_atoms=self.background_atoms)


def supervised_objective(inputs, targets, outputs, graph, classification_weight=1., discrimination_weight=1.):
    valid = tf.cast(inputs['valid_frames'], tf.float32)
    def average(values):
        return tf.reduce_mean(tf.math.divide_no_nan(tf.reduce_sum(values*valid, axis=1),
                                                    tf.reduce_sum(valid, axis=1)))
    background_target = 1.-tf.reduce_max(targets, axis=-1, keepdims=True)
    all_targets = tf.concat([targets, background_target], axis=-1)
    bce = average(tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
        labels=all_targets, logits=outputs['logits']), axis=-1))
    absent = 1.-targets
    discrimination = average(tf.math.divide_no_nan(tf.reduce_sum(absent*outputs['evidence'], axis=-1),
                                                   tf.reduce_sum(absent, axis=-1)))
    weights = graph.reconstruction_weights(inputs['features'], inputs['valid_frames'])
    mse = average(tf.reduce_mean(weights*tf.square(outputs['reconstruction']-inputs['features']), axis=-1))
    l1 = average(tf.reduce_sum(tf.abs(outputs['codes']), axis=-1))
    objective = mse+graph.sparsity_weight*l1+classification_weight*bce+discrimination_weight*discrimination
    predictions = tf.sigmoid(outputs['logits']) >= .5
    truth = all_targets >= .5
    mask = inputs['valid_frames'][..., None]
    tp = tf.reduce_sum(tf.cast(predictions & truth & mask, tf.float32))
    fp = tf.reduce_sum(tf.cast(predictions & ~truth & mask, tf.float32))
    fn = tf.reduce_sum(tf.cast(~predictions & truth & mask, tf.float32))
    return dict(objective=objective, weighted_mse=mse, bce=bce, discrimination=discrimination,
                l1=l1, tp=tp, fp=fp, fn=fn)
