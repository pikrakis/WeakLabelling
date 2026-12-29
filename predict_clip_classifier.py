"""Predict clip-level probabilities and thresholded decisions; optionally export attention."""
import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import tensorflow as tf

from clip_classifier.data import LABELS, extract_features
from clip_classifier.cache import DEFAULT_FEATURE_CACHE, legacy_cache_directories, reuse_legacy_features
from clip_classifier.losses import clip_probabilities
from clip_classifier.model import (BiGRUBlock, ClassAttentionPooling, PositionEncoding,
                                   SpeechPoolingHead, TransformerBlock, build_inspection_model)


def prediction_result(probabilities, threshold):
    return dict(threshold=threshold, probabilities=dict(zip(LABELS, probabilities.tolist())),
                predictions=dict(zip(LABELS, (probabilities >= threshold).tolist())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--feature-cache-dir', type=Path)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--attention-output', type=Path)
    parser.add_argument('--sed-output', type=Path, help='Save frame probabilities and thresholded event intervals as JSON')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Class is present when its probability >= threshold (default: 0.5)')
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error('--threshold must be a finite value between 0 and 1')
    config = json.loads((args.run_dir / 'config.json').read_text())
    if config.get('training_mode') == 'masked-only':
        parser.error('Masked-only checkpoint has no classifiers; initialize a supervised run with --pretrained-encoder')
    if config['labels'] != LABELS:
        raise ValueError('Saved label order does not match this implementation')
    model = tf.keras.models.load_model(args.run_dir / 'best.keras', compile=False)
    stats = np.load(args.run_dir / 'normalization.npz', allow_pickle=False)
    cache = Path(args.feature_cache_dir or config.get('feature_cache_dir') or DEFAULT_FEATURE_CACHE).resolve()
    legacy_directories = legacy_cache_directories(args.run_dir)
    if config.get('feature_cache_dir'):
        legacy_directories.append(Path(config['feature_cache_dir']))
    reuse_legacy_features(cache, legacy_directories)
    features = (extract_features(args.audio, cache) - stats['mean']) / stats['std']
    inputs = {'features': features[None], 'valid_frames': np.ones((1, len(features)), dtype=bool)}
    inspector = build_inspection_model(model)
    logits, attention = inspector(inputs, training=False)
    probabilities = clip_probabilities(logits, config.get('clip_loss', 'bce')).numpy()[0]
    print(json.dumps(prediction_result(probabilities, args.threshold), indent=2))
    if args.sed_output:
        if not any(layer.name == 'sed_logits' for layer in model.layers):
            parser.error('This checkpoint has no SED head')
        frame_model = tf.keras.Model(model.input, model.get_layer('sed_logits').output)
        frame_probabilities = tf.sigmoid(frame_model(inputs, training=False)).numpy()[0]
        step = 384 / 16000
        duration = librosa.get_duration(path=args.audio)
        intervals = []
        for index, label in enumerate(LABELS):
            active = frame_probabilities[:, index] >= args.threshold
            changes = np.diff(np.r_[False, active, False].astype(int))
            for onset, offset in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
                start, end = float(onset * step), min(duration, float(offset * step))
                if end > start:
                    intervals.append(dict(event_label=label, onset=start, offset=end))
        args.sed_output.write_text(json.dumps(dict(labels=LABELS, threshold=args.threshold,
            frame_step_seconds=step, frame_probabilities=frame_probabilities.tolist(),
            events=intervals), indent=2))
    if args.attention_output:
        attention_labels = LABELS[1:] if any(layer.name == 'speech_head' for layer in model.layers) else LABELS
        head = model.get_layer('class_attention')
        dictionary = {}
        if head.query_aggregation == 'selection':
            dictionary = dict(selection_threshold=head.selection_thresholds.numpy(),
                              selected_mask=attention.numpy()[0] > head.selection_thresholds.numpy())
        if head.query_aggregation == 'dictionary':
            head_inputs = tf.keras.Model(model.input, head.input)(inputs, training=False)
            coefficients = head.dictionary_coefficients(head_inputs[0], head_inputs[1]).numpy()[0]
            dictionary = dict(query_atoms=head.queries.numpy(), class_query_weights=coefficients,
                              selected_query_indices=np.argsort(-coefficients, axis=-1)[:, :head.queries_per_class],
                              query_dictionary_size=head.query_dictionary_size,
                              dictionary_selection=head.dictionary_selection)
        np.savez(args.attention_output, weights=attention.numpy()[0], labels=np.asarray(attention_labels),
                 **dictionary,
                 queries_per_class=model.get_layer('class_attention').queries_per_class,
                 query_aggregation=model.get_layer('class_attention').query_aggregation,
                 normalize_queries=model.get_layer('class_attention').normalize_queries,
                 context_source=model.get_layer('class_attention').context_source,
                 input_context_pooling=model.get_layer('class_attention').input_context_pooling,
                 frame_step_seconds=384 / 16000)


if __name__ == '__main__':
    main()
