"""Masked-only encoder pretraining, plus explicit supervised initialization."""
import json
import math
from pathlib import Path
import sys

import numpy as np
import tensorflow as tf

from .cache import DEFAULT_FEATURE_CACHE, legacy_cache_directories, reuse_legacy_features
from .checkpoint import load_checkpoint, save_checkpoint
from .data import FEATURE_CONFIG, recording_key, training_statistics
from .losses import masked_feature_mse
from .masked import masked_batches, read_unlabeled_manifest
from .model import build_models

ENCODER_SETTINGS = ('encoder', 'dimension', 'layers', 'heads', 'feedforward', 'dropout')


def encoder_view(model):
    return tf.keras.Model(model.input, model.get_layer('encoder_output').output)


def load_pretrained_encoder(path, args, validation):
    path = Path(path)
    checkpoint = path / 'best.keras' if path.is_dir() else path
    directory = checkpoint.parent
    config = json.loads((directory / 'config.json').read_text())
    if config.get('training_mode') != 'masked-only' or config['features'] != FEATURE_CONFIG:
        raise ValueError('Expected a masked-only pretraining checkpoint with matching features')
    # Heads/feedforward have no role for a BiGRU encoder.
    settings = [key for key in ENCODER_SETTINGS if
                key not in ('heads', 'feedforward') or args.encoder == 'transformer']
    mismatches = [key for key in settings if config[key] != getattr(args, key)]
    if mismatches:
        raise ValueError('Pretrained encoder settings differ: ' + ', '.join(mismatches))
    manifest = json.loads((directory / 'split_manifest.json').read_text())
    reserved = {recording_key(r) for r in validation}
    reserved_paths = {r['path'] for r in validation}
    if any(recording_key(r) in reserved or r['path'] in reserved_paths for r in manifest['train']):
        raise ValueError('Pretraining training audio overlaps supervised validation recordings')
    pretrained = tf.keras.models.load_model(checkpoint, compile=False)
    with np.load(directory / 'normalization.npz', allow_pickle=False) as statistics:
        mean, std = statistics['mean'].copy(), statistics['std'].copy()
    return encoder_view(pretrained), mean, std, str(checkpoint.resolve())


def run_masked_pretraining(args, parser):
    saved = None
    supplied = {token.split('=')[0] for token in sys.argv[1:] if token.startswith('--')}
    if args.resume:
        if not (args.resume / 'last.keras').is_file():
            parser.error('No last.keras checkpoint for masked pretraining')
        saved = json.loads((args.resume / 'config.json').read_text())
        if saved.get('training_mode') != 'masked-only':
            parser.error('Cannot switch a supervised run to masked-only via --resume; start a new run')
        allowed = {'--resume', '--epochs', '--patience', '--feature-cache-dir'}
        if supplied - allowed:
            parser.error('Masked pretraining resume allows only --epochs, --patience and --feature-cache-dir')
        for key, value in saved.items():
            if hasattr(args, key) and key not in ('resume', 'epochs', 'patience', 'feature_cache_dir'):
                if key.endswith('_dir') or key.endswith('_metadata'):
                    value = Path(value) if value else None
                setattr(args, key, value)
        args.output_dir = args.resume
        if '--epochs' not in supplied:
            args.epochs = saved['epochs']
        if '--patience' not in supplied:
            args.patience = saved.get('patience')
        if saved.get('features') != FEATURE_CONFIG:
            parser.error('Preprocessing configuration differs from saved pretraining run')
    else:
        # These options would otherwise misleadingly suggest supervised updates.
        irrelevant = {'--validation-batch-size', '--transformer-gpu-split', '--sed-only', '--audio-dir', '--metadata', '--include-strong-real', '--include-synthetic',
                      '--pretrained-encoder', '--speech-head', '--queries-per-class',
                      '--orthogonality-weight', '--cross-class-orthogonality-weight',
                      '--attention-smoothness-weight', '--class-weighting', '--batch-sampling',
                      '--sed-decoder-dimension', '--sed-decoder-layers', '--sed-decoder-heads',
                      '--sed-decoder-feedforward', '--sed-decoder-dropout',
                      '--task-sampling', '--sed-head', '--sed-loss-weight', '--sed-hidden-units', '--sed-agreement-weight',
                      '--sed-mixed-pair-weight', '--sed-mixed-pair-margin', '--sed-negative-agreement-weight', '--sed-class-weighting',
                      '--query-aggregation', '--normalize-queries', '--speech-hidden-units',
                      '--strong-real-task', '--synthetic-task', '--strong-real-audio-dir',
                      '--strong-real-metadata', '--synthetic-audio-dir', '--synthetic-metadata',
                      '--threshold', '--context-source'}
        if supplied & irrelevant:
            parser.error('Masked-only mode does not use these supervised options: ' +
                         ', '.join(sorted(supplied & irrelevant)))
        if not args.output_dir:
            parser.error('--output-dir is required')
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            parser.error('output-dir must be empty or new; existing runs are never overwritten')
    args.feature_cache_dir = Path(args.feature_cache_dir or
        (saved or {}).get('feature_cache_dir') or DEFAULT_FEATURE_CACHE).resolve()
    if (args.epochs < 1 or args.batch_size < 1 or not math.isfinite(args.learning_rate)
            or args.learning_rate <= 0 or args.masked_hidden_units < 1 or args.mask_span_frames < 1):
        parser.error('epochs, batch size, learning rate and masked head/span sizes must be positive')
    if not 0 < args.mask_fraction < 1 or not math.isfinite(args.masked_feature_weight) or args.masked_feature_weight <= 0:
        parser.error('Need 0 < mask-fraction < 1 and finite positive masked-feature-weight')
    if args.patience is not None and args.patience < 1:
        parser.error('--patience must be positive')
    if bool(args.validation_audio_dir) != bool(args.validation_metadata):
        parser.error('Supply both validation arguments or neither')
    if not 0 < args.validation_fraction < 1:
        parser.error('--validation-fraction must be strictly between 0 and 1')
    tf.keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()
    if args.resume:
        manifest = json.loads((args.output_dir / 'split_manifest.json').read_text())
        train, validation = manifest['train'], manifest['validation']
        if any(not Path(r['path']).is_file() for r in train + validation):
            parser.error('Saved pretraining audio is missing')
    else:
        try:
            if args.validation_metadata:
                validation, validation_report = read_unlabeled_manifest(
                    args.validation_metadata, args.validation_audio_dir, [])
                train, report = read_unlabeled_manifest(args.unlabeled_metadata, args.unlabeled_audio_dir, validation)
            else:
                records, report = read_unlabeled_manifest(args.unlabeled_metadata, args.unlabeled_audio_dir, [])
                keys = sorted({recording_key(r) for r in records})
                if len(keys) < 2:
                    raise ValueError('Need at least two recordings for masked-only train/validation splitting')
                indices = np.random.default_rng(args.seed).permutation(len(keys))
                count = max(1, min(len(keys)-1, round(len(keys)*args.validation_fraction)))
                held_out = {keys[i] for i in indices[:count]}
                train = [r for r in records if recording_key(r) not in held_out]
                validation = [r for r in records if recording_key(r) in held_out]
                validation_report = {}
            if not train or not validation:
                raise ValueError('Need available audio in both masked pretraining splits')
        except (ValueError, OSError) as error:
            parser.error(str(error))
        manifest = dict(train=train, validation=validation, training_report=report,
                        validation_report=validation_report)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache = args.feature_cache_dir
    legacy = legacy_cache_directories(args.output_dir)
    if saved and saved.get('feature_cache_dir'):
        legacy.append(Path(saved['feature_cache_dir']))
    imported = reuse_legacy_features(cache, legacy)
    print(f'Masked-only pretraining: {len(train)} training / {len(validation)} validation clips. '
          'No classification, SED, or query penalties.', flush=True)
    print(f'Shared feature cache: {cache}; legacy reuse: {imported}', flush=True)
    config = {key: str(value) if isinstance(value, Path) else value for key,value in vars(args).items()}
    config.update(training_mode='masked-only', features=FEATURE_CONFIG,
                  checkpoint_selection='lowest_validation_masked_feature_mse',
                  loss_reduction='mean_bins_mean_masked_frames_per_clip_mean_clips')
    if args.resume:
        saved['feature_cache_dir'] = str(cache)
        (args.output_dir / 'config.json').write_text(json.dumps(saved, indent=2))
        with np.load(args.output_dir / 'normalization.npz', allow_pickle=False) as stats:
            mean, std = stats['mean'], stats['std']
        model, state = load_checkpoint(args.output_dir)
        optimizer = model.optimizer
        start, best, bad, history = state['completed_epochs'], state['best_validation_mse'], state['bad_epochs'], state['history']
        if '--epochs' not in supplied:
            args.epochs = state.get('target_epochs', args.epochs)
        if '--patience' not in supplied:
            args.patience = state.get('patience', args.patience)
    else:
        mean, std = training_statistics(train, cache)
        np.savez(args.output_dir / 'normalization.npz', mean=mean, std=std)
        try:
            base, _ = build_models(**{key: getattr(args,key) for key in ENCODER_SETTINGS},
                                   attention_distance_bias=args.attention_distance_bias,
                                   masked_feature_head=True, masked_hidden_units=args.masked_hidden_units)
        except ValueError as error:
            parser.error(str(error))
        # Prune both the unused clip head and its query variables from the saved graph.
        model = tf.keras.Model(base.input, base.get_layer('masked_feature_prediction').output,
                               name='masked_feature_pretraining')
        optimizer = tf.keras.optimizers.Adam(learning_rate=args.learning_rate, clipnorm=1.)
        model.compile(optimizer=optimizer, loss=tf.keras.losses.MeanSquaredError())
        optimizer.build(model.trainable_variables)
        start, best, bad, history = 0, float('inf'), 0, []
        (args.output_dir / 'config.json').write_text(json.dumps(config, indent=2))
        (args.output_dir / 'split_manifest.json').write_text(json.dumps(manifest, indent=2))

    def checkpoint(epoch):
        save_checkpoint(model, args.output_dir, dict(completed_epochs=epoch, best_validation_mse=best,
            bad_epochs=bad, history=history, target_epochs=args.epochs, patience=args.patience))
    if not args.resume:
        checkpoint(0)

    @tf.function(reduce_retracing=True)
    def step(inputs, original, masked):
        with tf.GradientTape() as tape:
            predicted = model(inputs, training=True)
            mse = masked_feature_mse(original, predicted, masked, inputs['valid_frames'])
            loss = args.masked_feature_weight * mse
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return mse

    if args.patience is not None and bad >= args.patience:
        print('Saved patience counter reached; increase --patience to continue.', flush=True)
        return
    for epoch in range(start, args.epochs):
        totals = {}
        updates = 0
        for name, records, seed in [('train',train,args.seed+epoch),
                                    ('validation',validation,args.seed+1000000000)]:
            if name == 'validation' and epoch + 1 < args.validation_start_epoch:
                continue
            total = 0.
            for inputs, original, masked in masked_batches(records,cache,mean,std,args.batch_size,
                                                           seed,args.mask_fraction,args.mask_span_frames):
                if name == 'train':
                    mse = step(inputs,original,masked)
                    updates += 1
                else:
                    mse = masked_feature_mse(original,model(inputs,training=False),masked,inputs['valid_frames'])
                total += float(mse)*len(original)
            totals[name] = total/len(records)
        if not np.isfinite(list(totals.values())).all():
            raise RuntimeError('Nonfinite masked pretraining loss')
        if 'validation' not in totals:
            row = dict(epoch=epoch+1, train_masked_feature_mse=totals['train'],
                       train_objective=args.masked_feature_weight*totals['train'],
                       task_updates=dict(clip=0, sed=0, masked=updates),
                       validation_performed=False, is_new_best=False)
            history.append(row)
            (args.output_dir/'history.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in history))
            checkpoint(epoch+1)
            print(f'Epoch {epoch+1}/{args.epochs}: masked MSE train={totals["train"]:.6f}; '
                  f'validation starts at epoch {args.validation_start_epoch}', flush=True)
            continue
        improved = totals['validation'] < best
        row = dict(epoch=epoch+1, train_masked_feature_mse=totals['train'],
                   validation_masked_feature_mse=totals['validation'],
                   train_objective=args.masked_feature_weight*totals['train'],
                   validation_objective=args.masked_feature_weight*totals['validation'],
                   task_updates=dict(clip=0,sed=0,masked=updates), validation_performed=True, is_new_best=improved)
        if improved:
            best, bad = totals['validation'], 0
            row['best_epoch'] = epoch+1
        else:
            bad += 1
            row['best_epoch'] = min((r for r in history if 'validation_masked_feature_mse' in r),
                                    key=lambda r:r['validation_masked_feature_mse'])['epoch']
        row['best_validation_mse'] = best
        if improved:
            model.save(args.output_dir/'best.keras')
            (args.output_dir/'best_metrics.json').write_text(json.dumps(row,indent=2))
        history.append(row)
        (args.output_dir/'history.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in history))
        checkpoint(epoch+1)
        print(f'Epoch {epoch+1}/{args.epochs}: masked MSE train={totals["train"]:.6f}, '
              f'validation={totals["validation"]:.6f}; best epoch={row["best_epoch"]} '
              f'MSE={best:.6f}' + (' [NEW BEST]' if improved else ''), flush=True)
        if args.patience is not None and bad >= args.patience:
            print('Early stopping on masked validation MSE.',flush=True)
            break
    if (args.output_dir/'best.keras').is_file():
        print(f'Best pretrained model: {args.output_dir / "best.keras"}',flush=True)
    else:
        print(f'Latest checkpoint: {args.output_dir / "last.keras"}; validation has not started yet.',flush=True)
