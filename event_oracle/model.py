"""Frozen variable-length oracle for audio and concatenated log-mel sequences."""
import json
from pathlib import Path

import librosa
import numpy as np
import tensorflow as tf

from clip_classifier.data import FEATURE_CONFIG, pad_features, waveform_features
from clip_classifier.losses import clip_probabilities
import clip_classifier.model  # Register the saved classifier's custom layers.


class EventOracle:
    def __init__(self, directory):
        directory = Path(directory).resolve()
        if (directory / 'oracle.json').is_file():
            definition = json.loads((directory / 'oracle.json').read_text())
            model_dir = directory / definition['model_dir']
        else:
            # A standard trained clip classifier is also a multi-label oracle.
            model_dir = directory
            definition = dict(labels=json.loads((model_dir / 'config.json').read_text())['labels'])
        config = json.loads((model_dir / 'config.json').read_text())
        self.model_dir = model_dir
        self.decision_threshold = float(config.get('threshold', .5))
        if config['features'] != FEATURE_CONFIG:
            raise ValueError('Oracle feature configuration differs from this implementation')
        self.labels = definition['labels']
        self.clip_loss = config.get('clip_loss', 'bce')
        self.class_indices = [config['labels'].index(label) for label in self.labels]
        with np.load(model_dir / 'normalization.npz', allow_pickle=False) as statistics:
            self.mean = statistics['mean'].copy()
            self.std = statistics['std'].copy()
        self.model = tf.keras.models.load_model(model_dir / 'best.keras', compile=False)
        shape = self.model.output_shape
        if isinstance(shape, list) or len(shape) != 2 or shape[-1] != len(config['labels']):
            raise ValueError('Oracle must be a clip classifier with one (batch, classes) logits output')
        self.model.trainable = False

    @tf.function(reduce_retracing=True)
    def _infer(self, features, valid):
        logits = self.model(dict(features=features, valid_frames=valid), training=False)
        return tf.gather(clip_probabilities(logits, self.clip_loss), self.class_indices, axis=-1)

    def predict_features(self, sequences):
        """Return batch x classes scores for raw, unnormalized log-mel sequences."""
        if isinstance(sequences, np.ndarray) and sequences.ndim == 2:
            sequences = [sequences]
        sequences = [np.asarray(sequence, dtype=np.float32) for sequence in sequences]
        if not sequences or any(sequence.ndim != 2 or sequence.shape[1] != 128
                                or not len(sequence) or not np.isfinite(sequence).all()
                                for sequence in sequences):
            raise ValueError('Supply nonempty, finite log-mel arrays with shape (frames, 128)')
        inputs = pad_features([(sequence - self.mean) / self.std for sequence in sequences])
        return self._infer(inputs['features'], inputs['valid_frames']).numpy()

    def score_class(self, sequences, label):
        """Return one probability per sequence for a selected one-vs-all class."""
        return self.predict_features(sequences)[:, self.labels.index(label)]

    def predict_audio(self, paths):
        if isinstance(paths, (str, Path)):
            paths = [paths]
        sequences = []
        for path in paths:
            audio, _ = librosa.load(path, sr=FEATURE_CONFIG['sample_rate'], mono=True)
            sequences.append(waveform_features(audio, path))
        return self.predict_features(sequences)
