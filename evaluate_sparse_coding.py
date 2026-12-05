"""Compare saved sparse inference and support-preserving refits on the full saved validation split."""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from clip_classifier.cache import DEFAULT_FEATURE_CACHE
from clip_classifier.data import FEATURE_CONFIG
from clip_classifier.sparse_coding import (SparseCodingGraph, reconstruction_batches, reconstruction_metrics)
from train_sparse_coding import MODE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', choices=['best', 'last'], default='best')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--feature-cache-dir', type=Path)
    parser.add_argument('--refit-ridge', type=float, default=1e-6)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch-size must be positive')
    if args.output.exists():
        parser.error('Output already exists; choose a new evaluation filename')
    config = json.loads((args.run_dir/'config.json').read_text())
    if config.get('training_mode') != MODE or config.get('features') != FEATURE_CONFIG:
        parser.error('Expected a matching sparse-coding reconstruction run')
    records = json.loads((args.run_dir/'split_manifest.json').read_text())['validation']
    if not records or any(not Path(r['path']).is_file() for r in records):
        parser.error('Validation audio is missing or empty')
    with np.load(args.run_dir/'normalization.npz', allow_pickle=False) as stats:
        mean, std = stats['mean'].copy(), stats['std'].copy()
    model = tf.keras.models.load_model(args.run_dir/f'{args.checkpoint}.keras', compile=False)
    head = model.get_layer('sparse_coding')
    checkpoint_refit = head.coefficient_refit
    try:
        head.configure_refit(True, args.refit_ridge)
        head.configure_refit(False)
    except ValueError as error:
        parser.error(str(error))
    cache = args.feature_cache_dir or config.get('feature_cache_dir') or DEFAULT_FEATURE_CACHE

    @tf.function(reduce_retracing=True)
    def compare(inputs):
        reconstruction, codes = model(inputs, training=False)
        weights = head.reconstruction_weights(inputs['features'], inputs['valid_frames'])
        improved_codes = head.refit_coefficients(inputs['features'], weights, head.dictionary(), codes)
        improved_reconstruction = tf.einsum('btm,fm->btf', improved_codes, head.dictionary())
        # A refit must never introduce an atom absent from the inferred support.
        tf.debugging.assert_equal(tf.reduce_any((codes == 0) & (improved_codes != 0)), False)
        tf.debugging.assert_less_equal(tf.reduce_max(tf.math.count_nonzero(improved_codes, axis=-1)),
                                       tf.cast(head.max_active_atoms, tf.int64))
        baseline = reconstruction_metrics(inputs['features'], reconstruction, codes, inputs['valid_frames'],
                                           0., head.sparsity_structure, weights)
        improved = reconstruction_metrics(inputs['features'], improved_reconstruction, improved_codes,
                                           inputs['valid_frames'], 0., head.sparsity_structure, weights)
        return baseline, improved

    sums = {'baseline': {}, 'refitted': {}}
    done, frames = 0, 0
    for batch, inputs in enumerate(reconstruction_batches(records, cache, mean, std, args.batch_size), 1):
        results = compare(inputs)
        size = len(inputs['features'])
        for name, result in zip(sums, results):
            for key, value in result.items():
                scalar = float(value)
                if not np.isfinite(scalar):
                    raise RuntimeError(f'Nonfinite {name} {key}')
                sums[name][key] = (max(sums[name].get(key, 0.), scalar) if key == 'max_active_per_frame'
                                    else sums[name].get(key, 0.)+scalar*size)
        done += size
        frames += int(inputs['valid_frames'].sum())
        if batch % 10 == 0 or done == len(records):
            print(f'Validated {done}/{len(records)} clips', flush=True)
    metrics = {name: {key: value if key == 'max_active_per_frame' else value/done
                     for key, value in values.items()} for name, values in sums.items()}
    report = dict(run_dir=str(args.run_dir.resolve()), checkpoint=args.checkpoint,
        validation_clips=done, validation_frames=frames, iterations=head.iterations,
        atoms=head.atoms, max_active_atoms=head.max_active_atoms, refit_ridge=args.refit_ridge,
        reconstruction_weighting=head.reconstruction_weighting, **metrics)
    report['checkpoint_coefficient_refit'] = checkpoint_refit
    baseline_error = metrics['baseline']['weighted_mse']
    report['weighted_mse_reduction_percent'] = (100.*(1.-metrics['refitted']['weighted_mse']/baseline_error)
                                               if baseline_error > 0 else None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        stream.write(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
