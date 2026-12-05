"""Export reconstructed log-mel features, sparse codes and atoms for one recording."""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from clip_classifier.cache import DEFAULT_FEATURE_CACHE
from clip_classifier.data import FEATURE_CONFIG, extract_features
from clip_classifier.sparse_coding import SparseCodingGraph, reconstruction_metrics
from train_sparse_coding import MODE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='NPZ output; feature reconstruction, not a waveform')
    parser.add_argument('--checkpoint', choices=['best', 'last'], default='best')
    parser.add_argument('--feature-cache-dir', type=Path)
    parser.add_argument('--coefficient-refit', action='store_true', help='Refit an existing checkpoint\'s selected coefficients')
    args = parser.parse_args()
    config = json.loads((args.run_dir/'config.json').read_text())
    if config.get('training_mode') != MODE or config.get('features') != FEATURE_CONFIG:
        parser.error('Expected a sparse-coding reconstruction run with matching features')
    model = tf.keras.models.load_model(args.run_dir/f'{args.checkpoint}.keras', compile=False)
    with np.load(args.run_dir/'normalization.npz', allow_pickle=False) as stats:
        mean, std = stats['mean'].copy(), stats['std'].copy()
    cache = args.feature_cache_dir or config.get('feature_cache_dir') or DEFAULT_FEATURE_CACHE
    original_db = extract_features(args.audio, cache)
    original = (original_db-mean)/std
    valid = np.ones((1, len(original)), bool)
    head = model.get_layer('sparse_coding')
    if args.coefficient_refit:
        try:
            head.configure_refit(True)
        except ValueError as error:
            parser.error(str(error))
    reconstruction, codes = model(dict(features=original[None], valid_frames=valid), training=False)
    reference_weights = head.reconstruction_weights(tf.constant(original[None]), tf.constant(valid))
    values = reconstruction_metrics(tf.constant(original[None]), reconstruction, codes,
        tf.constant(valid), head.sparsity_weight, head.sparsity_structure, reference_weights)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Use an open stream so NumPy does not silently append another .npz suffix.
    with args.output.open('wb') as stream:
        np.savez_compressed(stream, original=original, reconstruction=reconstruction.numpy()[0],
            original_db=original_db, reconstruction_db=reconstruction.numpy()[0]*std+mean,
            coefficients=codes.numpy()[0], atoms=head.dictionary().numpy(), mean=mean, std=std,
            valid_frames=valid[0], frame_step_seconds=FEATURE_CONFIG['hop_length']/FEATURE_CONFIG['sample_rate'],
            sparsity_structure=head.sparsity_structure, sparsity_weight=head.sparsity_weight,
            reconstruction_weights=reference_weights.numpy()[0], reconstruction_weighting=head.reconstruction_weighting,
            coefficient_refit=head.coefficient_refit, refit_ridge=head.refit_ridge,
            max_active_atoms=head.max_active_atoms if head.max_active_atoms is not None else -1)
    print(json.dumps(dict(frames=len(original), atoms=head.atoms,
        **{key: float(value) for key, value in values.items()}, output=str(args.output)), indent=2))


if __name__ == '__main__':
    main()
