"""Learn audio feature dictionary atoms with an unrolled sparse reconstruction graph."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import tensorflow as tf

from clip_classifier.cache import DEFAULT_FEATURE_CACHE, legacy_cache_directories, reuse_legacy_features
from clip_classifier.checkpoint import load_checkpoint, save_checkpoint
from clip_classifier.data import FEATURE_CONFIG, recording_key, training_statistics
from clip_classifier.masked import read_unlabeled_manifest
from clip_classifier.sparse_coding import (build_sparse_coding_model, merge_reconstruction_records,
                                         reconstruction_batches, reconstruction_metrics)


MODE = 'sparse-coding-reconstruction-v1'


def read_sources(directories, metadata):
    """Weak/strong/unlabeled TSVs are only filename lists; labels are ignored."""
    if not directories:
        raise ValueError('Need at least one audio directory')
    if metadata and len(metadata) != len(directories):
        raise ValueError('Supply one --metadata per --audio-dir, or omit all metadata to scan WAVs')
    sources, reports = [], []
    for directory, table in zip(directories, metadata or [None]*len(directories)):
        directory = Path(directory).resolve()
        if not directory.is_dir():
            raise ValueError(f'Audio directory does not exist: {directory}')
        if table is not None and str(table) != '-':
            records, report = read_unlabeled_manifest(table, directory, [])
        else:
            records = [dict(filename=p.name, path=str(p.resolve())) for p in sorted(directory.rglob('*.wav'))]
            report = dict(included=len(records), missing=[])
        if not records:
            raise ValueError(f'No available audio in source: {directory}')
        sources.append(records)
        reports.append(dict(audio_dir=str(directory), metadata=str(table) if table else None, **report))
    merged, deduplication = merge_reconstruction_records(sources)
    return merged, dict(sources=reports, **deduplication)


def prepare_splits(args):
    records, report = read_sources(args.audio_dir, args.metadata)
    if args.validation_audio_dir:
        validation, validation_report = read_sources(args.validation_audio_dir, args.validation_metadata)
        train, overlap = merge_reconstruction_records([records], validation)
        report.update(overlap)
    else:
        if args.validation_metadata:
            raise ValueError('--validation-metadata requires --validation-audio-dir')
        keys = sorted({recording_key(r) for r in records})
        if len(keys) < 2:
            raise ValueError('Need at least two recordings for an automatic validation split')
        shuffled = np.random.default_rng(args.seed).permutation(len(keys))
        count = max(1, min(len(keys)-1, round(args.validation_fraction*len(keys))))
        held = {keys[i] for i in shuffled[:count]}
        train = [r for r in records if recording_key(r) not in held]
        validation = [r for r in records if recording_key(r) in held]
        validation_report = dict(split='grouped by source video / filename')
    if not train or not validation:
        raise ValueError('Need nonempty training and validation audio after overlap filtering')
    return dict(train=train, validation=validation, training_report=report,
                validation_report=validation_report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audio-dir', type=Path, action='append', help='Repeat to combine sources')
    parser.add_argument('--metadata', type=Path, action='append',
                        help='Repeat in audio-dir order; TSV filename column only, or - to scan WAVs')
    parser.add_argument('--validation-audio-dir', type=Path, action='append')
    parser.add_argument('--validation-metadata', type=Path, action='append')
    parser.add_argument('--validation-fraction', type=float, default=.2)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--feature-cache-dir', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--atoms', type=int, default=256)
    parser.add_argument('--iterations', type=int, default=10, help='Unrolled inference steps')
    parser.add_argument('--sparsity-weight', type=float, default=.1)
    parser.add_argument('--max-active-atoms', type=int,
                        help='Hard per-frame cap L (1..atoms); requires element sparsity')
    parser.add_argument('--sparsity-structure', choices=['element', 'atom'], default='element',
                        help='Elementwise L1 (per frame), or group L2,1 (atom rows across each clip)')
    parser.add_argument('--learn-inference', action='store_true',
                        help='Learn positive threshold scales and bounded step fractions per layer')
    parser.add_argument('--coefficient-refit', action='store_true',
                        help='Final weighted least-squares correction on the inferred support; requires cap and lambda=0')
    parser.add_argument('--refit-ridge', type=float, default=1e-6,
                        help='Positive damping on the least-squares correction')
    parser.add_argument('--reconstruction-weighting', choices=['uniform', 'power'], default='uniform',
                        help='Power mode downweights bins below the recording peak using original target dB')
    parser.add_argument('--power-weight-exponent', type=float, default=.5,
                        help='Exponent on relative target power (power weighting only; default .5)')
    parser.add_argument('--min-reconstruction-weight', type=float, default=.01,
                        help='Floor on relative power weights before clip normalization (default .01)')
    parser.add_argument('--batch-size', type=int, default=20)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=42)
    tokens = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(tokens)
    supplied = {token.split('=')[0] for token in tokens if token.startswith('--')}
    saved = None
    if args.resume:
        if supplied - {'--resume', '--epochs', '--patience', '--feature-cache-dir'}:
            parser.error('Resume allows only --epochs, --patience, and --feature-cache-dir overrides')
        try:
            saved = json.loads((args.resume/'config.json').read_text())
        except OSError as error:
            parser.error(str(error))
        if saved.get('training_mode') != MODE or saved.get('features') != FEATURE_CONFIG:
            parser.error('Expected a matching sparse-coding reconstruction run')
        for key in vars(args):
            if key in ('resume', 'output_dir', 'feature_cache_dir'):
                continue
            if key in ('epochs', 'patience') and '--'+key in supplied:
                continue
            if key in saved:
                value = saved[key]
                if key in ('audio_dir', 'metadata', 'validation_audio_dir', 'validation_metadata'):
                    value = [Path(p) for p in value] if value else None
                setattr(args, key, value)
        args.output_dir = args.resume
    elif not args.audio_dir or not args.output_dir:
        parser.error('--audio-dir and --output-dir are required for a new run')
    elif args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('output-dir must be new or empty; existing runs are never overwritten')
    if min(args.atoms, args.iterations, args.batch_size, args.epochs, args.patience) < 1:
        parser.error('atoms, iterations, batch-size, epochs and patience must be positive')
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('learning-rate must be finite and positive')
    if not math.isfinite(args.sparsity_weight) or args.sparsity_weight < 0:
        parser.error('sparsity-weight must be finite and nonnegative')
    if args.max_active_atoms is not None:
        if not 1 <= args.max_active_atoms <= args.atoms or args.sparsity_structure != 'element':
            parser.error('--max-active-atoms must be between 1 and --atoms, with element sparsity')
    if not math.isfinite(args.refit_ridge) or args.refit_ridge <= 0:
        parser.error('refit-ridge must be finite and positive')
    if args.coefficient_refit and (args.max_active_atoms is None or args.sparsity_weight != 0
                                   or args.sparsity_structure != 'element'):
        parser.error('--coefficient-refit requires --max-active-atoms and --sparsity-weight 0 with element sparsity')
    if not 0 < args.validation_fraction < 1:
        parser.error('validation-fraction must be between 0 and 1')
    if not math.isfinite(args.power_weight_exponent) or args.power_weight_exponent <= 0:
        parser.error('power-weight-exponent must be finite and positive')
    if not math.isfinite(args.min_reconstruction_weight) or not 0 <= args.min_reconstruction_weight <= 1:
        parser.error('min-reconstruction-weight must be between 0 and 1')
    args.feature_cache_dir = Path(args.feature_cache_dir or (saved or {}).get('feature_cache_dir')
                                  or DEFAULT_FEATURE_CACHE).resolve()
    tf.keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()
    try:
        if saved:
            manifest = json.loads((args.output_dir/'split_manifest.json').read_text())
            if any(not Path(r['path']).is_file() for r in manifest['train']+manifest['validation']):
                raise ValueError('Saved training/validation audio is missing')
            if not (args.output_dir/'last.keras').is_file():
                raise ValueError('Missing last.keras checkpoint')
        else:
            manifest = prepare_splits(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    train, validation = manifest['train'], manifest['validation']
    args.output_dir.mkdir(parents=True, exist_ok=True)
    legacy = legacy_cache_directories(args.output_dir)
    if saved and saved.get('feature_cache_dir'):
        legacy.append(Path(saved['feature_cache_dir']))
    reused = reuse_legacy_features(args.feature_cache_dir, legacy)
    print(f'Sparse reconstruction: {len(train)} train / {len(validation)} validation clips; '
          'labels ignored, no classifier or attention.', flush=True)
    print(f'Feature cache: {args.feature_cache_dir}; legacy reuse: {reused}', flush=True)
    report = manifest['training_report']
    print('Training sources: ' + '; '.join(
        f'{r["audio_dir"]}: available={r["included"]}, missing={len(r["missing"])}'
        for r in report['sources']) +
        f'; validation overlaps excluded={report.get("excluded_overlap", 0)}; '
        f'duplicates={report.get("duplicates", 0)}', flush=True)
    if saved:
        with np.load(args.output_dir/'normalization.npz', allow_pickle=False) as stats:
            mean, std = stats['mean'].copy(), stats['std'].copy()
        model, state = load_checkpoint(args.output_dir)
        start, best, best_epoch, bad = (state[k] for k in
            ('completed_epochs', 'best_validation_objective', 'best_epoch', 'bad_epochs'))
        history = state['history']
        if '--epochs' not in supplied:
            args.epochs = state.get('target_epochs', args.epochs)
        if '--patience' not in supplied:
            args.patience = state.get('patience', args.patience)
        config = dict(saved, feature_cache_dir=str(args.feature_cache_dir),
                      epochs=args.epochs, patience=args.patience)
    else:
        mean, std = training_statistics(train, args.feature_cache_dir)
        np.savez(args.output_dir/'normalization.npz', mean=mean, std=std)
        model = build_sparse_coding_model(atoms=args.atoms, iterations=args.iterations,
            sparsity_weight=args.sparsity_weight, sparsity_structure=args.sparsity_structure,
            learn_inference=args.learn_inference, max_active_atoms=args.max_active_atoms,
            reconstruction_weighting=args.reconstruction_weighting,
            weight_exponent=args.power_weight_exponent, weight_floor=args.min_reconstruction_weight,
            coefficient_refit=args.coefficient_refit, refit_ridge=args.refit_ridge,
            input_mean=mean.tolist() if args.reconstruction_weighting == 'power' else None,
            input_std=std.tolist() if args.reconstruction_weighting == 'power' else None)
        optimizer = tf.keras.optimizers.Adam(args.learning_rate, clipnorm=1.)
        model.compile(optimizer=optimizer)
        optimizer.build(model.trainable_variables)
        start, best, best_epoch, bad, history = 0, float('inf'), 0, 0, []
        config = {k: ([str(p) for p in v] if isinstance(v, list) else str(v) if isinstance(v, Path) else v)
                  for k, v in vars(args).items()}
        config.update(training_mode=MODE, features=FEATURE_CONFIG,
            checkpoint_selection='lowest_validation_objective',
            observation='normalized log-mel sequence; frame vectors reconstructed',
            loss_reduction='(half weighted summed squared error + lambda penalty) / valid frames per clip; mean clips')
        (args.output_dir/'split_manifest.json').write_text(json.dumps(manifest, indent=2))
    (args.output_dir/'config.json').write_text(json.dumps(config, indent=2))
    head = model.get_layer('sparse_coding')
    print(f'Reconstruction weighting: {head.reconstruction_weighting}', flush=True)
    print(f'Final coefficient refit: {head.coefficient_refit}; damping={head.refit_ridge:g}', flush=True)

    def checkpoint(completed):
        save_checkpoint(model, args.output_dir, dict(completed_epochs=completed,
            best_validation_objective=best, best_epoch=best_epoch, bad_epochs=bad,
            target_epochs=args.epochs, patience=args.patience, history=history))

    def metrics(inputs, training=False):
        reconstruction, codes = model(inputs, training=training)
        return reconstruction_metrics(inputs['features'], reconstruction, codes, inputs['valid_frames'],
                                      args.sparsity_weight, args.sparsity_structure,
                                      head.reconstruction_weights(inputs['features'], inputs['valid_frames']))

    @tf.function(reduce_retracing=True)
    def step(inputs):
        with tf.GradientTape() as tape:
            values = metrics(inputs, training=True)
            tf.debugging.assert_all_finite(values['objective'], 'Nonfinite sparse-coding objective')
        gradients = tape.gradient(values['objective'], model.trainable_variables)
        for gradient in gradients:
            tf.debugging.assert_all_finite(gradient, 'Nonfinite sparse-coding gradient')
        model.optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return values

    if not saved:
        checkpoint(0)
    if bad >= args.patience:
        print('Saved patience counter reached; increase --patience to continue.', flush=True)
        return
    for epoch in range(start, args.epochs):
        totals = {}
        for split, records in [('train', train), ('validation', validation)]:
            sums = {}
            for inputs in reconstruction_batches(records, args.feature_cache_dir, mean, std, args.batch_size,
                                                  args.seed+epoch if split == 'train' else None):
                values = step(inputs) if split == 'train' else metrics(inputs)
                size = len(inputs['features'])
                for key, value in values.items():
                    scalar = float(value)
                    if not math.isfinite(scalar):
                        raise RuntimeError(f'Nonfinite {split} {key}')
                    if key == 'max_active_per_frame':
                        sums[key] = max(sums.get(key, 0.), scalar)
                    else:
                        sums[key] = sums.get(key, 0.)+scalar*size
            totals.update({f'{split}_{key}': value if key == 'max_active_per_frame' else value/len(records)
                           for key, value in sums.items()})
        improved = totals['validation_objective'] < best
        if improved:
            best, best_epoch, bad = totals['validation_objective'], epoch+1, 0
        else:
            bad += 1
        row = dict(epoch=epoch+1, **totals, best_validation_objective=best,
                   best_epoch=best_epoch, is_new_best=improved)
        if improved:
            model.save(args.output_dir/'best.keras')
            (args.output_dir/'best_metrics.json').write_text(json.dumps(row, indent=2))
        history.append(row)
        (args.output_dir/'history.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in history))
        checkpoint(epoch+1)
        np.savez(args.output_dir/'dictionary_last.npz', atoms=head.dictionary().numpy(), mean=mean, std=std)
        print(f'Epoch {epoch+1}/{args.epochs}: objective train={row["train_objective"]:.6f} '
              f'validation={row["validation_objective"]:.6f}; weighted MSE={row["validation_weighted_mse"]:.6f}; '
              f'unweighted MSE={row["validation_mse"]:.6f}; '
              f'active/frame={row["validation_active_per_frame"]:.2f}/{args.atoms}; '
              f'max/frame={row["validation_max_active_per_frame"]:.0f}; '
              f'active atoms/clip={row["validation_active_atoms_per_clip"]:.2f}; best={best_epoch}'
              + (' [NEW BEST]' if improved else ''), flush=True)
        if bad >= args.patience:
            print('Early stopping on validation reconstruction + sparsity objective.', flush=True)
            break
    print(f'Best model: {args.output_dir/"best.keras"}', flush=True)


if __name__ == '__main__':
    main()
