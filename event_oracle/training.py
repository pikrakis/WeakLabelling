"""Independent binary oracle training; no shared trainable weights across runs."""
import json
from pathlib import Path
import time

import numpy as np
import tensorflow as tf

from clip_classifier.data import FEATURE_CONFIG, batches, training_statistics
from clip_classifier.model import build_models
from clip_classifier.checkpoint import load_checkpoint, save_checkpoint


def evaluate_binary(model, records, cache, mean, std, batch_size, threshold):
    total, truth, scores = 0., [], []
    last_log = time.monotonic()
    for inputs, targets in batches(records, cache, mean, std, batch_size):
        logits = model(inputs, training=False)
        total += float(tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(labels=targets, logits=logits)))
        truth.extend(targets[:, 0])
        scores.extend(tf.sigmoid(logits).numpy()[:, 0])
        if time.monotonic()-last_log >= 30:
            print(f'  Validation clips {len(truth)}/{len(records)}', flush=True)
            last_log = time.monotonic()
    truth, scores = np.asarray(truth, dtype=bool), np.asarray(scores)
    predictions = scores >= threshold
    tp, fp, fn, tn = [int(x.sum()) for x in (truth & predictions, ~truth & predictions,
                                            truth & ~predictions, ~truth & ~predictions)]
    return dict(validation_bce=total/len(records), precision=tp/max(tp+fp, 1),
                recall=tp/max(tp+fn, 1), f1=2*tp/max(2*tp+fp+fn, 1),
                tp=tp, fp=fp, fn=fn, tn=tn,
                brier=float(np.mean((scores-truth.astype(float))**2)))


def train_binary(args, split):
    tf.keras.utils.set_random_seed(args.seed)
    directory = args.output_dir / 'model'
    directory.mkdir(exist_ok=bool(args.resume))
    cache = (args.feature_cache_dir or Path(__file__).resolve().parents[1] / 'feature_cache').resolve()
    train, validation = ([dict(r, target=[float(args.target_class in r['labels'])])
                          for r in split[name]] for name in ('train', 'validation'))
    if args.resume:
        config = json.loads((directory / 'config.json').read_text())
        if config['features'] != FEATURE_CONFIG:
            raise ValueError('Saved oracle feature configuration does not match this implementation')
        with np.load(directory / 'normalization.npz', allow_pickle=False) as statistics:
            mean, std = statistics['mean'].copy(), statistics['std'].copy()
        model, state = load_checkpoint(directory)
        optimizer = model.optimizer
        weights = [config['negative_weight'], config['positive_weight']]
        start_epoch, best = state['completed_epochs'], state['best_validation_bce']
        stale, history = state['bad_epochs'], state['history']
        (directory / 'history.json').write_text(json.dumps(history, indent=2))
        print(f'Resuming after epoch {start_epoch}; next epoch={start_epoch+1}; '
              f'optimizer updates={int(optimizer.iterations.numpy())}; '
              f'early-stopping counter={stale}/{args.patience}', flush=True)
    elif args.initialize_from:
        from .model import EventOracle
        initial = EventOracle(args.initialize_from)
        mean, std = initial.mean, initial.std
        model = initial.model
        model.trainable = True
    else:
        mean, std = training_statistics(train, cache)
        model, _ = build_models(classes=1, **{k: getattr(args, k) for k in
                                ('encoder', 'dimension', 'layers', 'heads', 'feedforward', 'dropout')})
    if not args.resume:
        np.savez(directory / 'normalization.npz', mean=mean, std=std)
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        positive = sum(r['target'][0] for r in train)
        negative = len(train) - positive
        weights = ([len(train)/(2*negative), len(train)/(2*positive)]
                   if args.class_weighting == 'balanced' else [1., 1.])
        config.update(labels=[args.target_class], features=FEATURE_CONFIG,
                      objective='binary_one_vs_all', negative_weight=weights[0],
                      positive_weight=weights[1], checkpoint_selection='lowest_validation_bce')
        optimizer = tf.keras.optimizers.Adam(args.learning_rate)
        # Attach the optimizer to the Keras archive while retaining the custom
        # weighted training step. Build slots even before the first update.
        model.compile(optimizer=optimizer, loss=tf.keras.losses.BinaryCrossentropy(from_logits=True))
        optimizer.build(model.trainable_variables)
    config.update(epochs=args.epochs, patience=args.patience,
                  feature_cache_dir=str(cache), validation_batch_size=args.validation_batch_size)
    (directory / 'config.json').write_text(json.dumps(config, indent=2))

    def checkpoint(completed_epochs):
        save_checkpoint(model, directory, dict(completed_epochs=completed_epochs,
            best_validation_bce=best, bad_epochs=stale, history=history,
            target_epochs=args.epochs, patience=args.patience))

    @tf.function(reduce_retracing=True)
    def step(inputs, targets):
        with tf.GradientTape() as tape:
            logits = model(inputs, training=True)
            bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=targets, logits=logits)
            loss = tf.reduce_mean(bce * (targets*weights[1] + (1-targets)*weights[0]))
            if model.losses:
                loss += tf.add_n(model.losses)
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss

    if not args.resume:
        print('Evaluating the initial oracle on the validation recordings.', flush=True)
        initial_metrics = evaluate_binary(model, validation, cache, mean, std,
                                          args.validation_batch_size, args.threshold)
        (directory / 'initial_validation.json').write_text(json.dumps(initial_metrics, indent=2))
        print(f'  Before training: BCE={initial_metrics["validation_bce"]:.6f}; '
              f'F1={initial_metrics["f1"]:.4f}; FP={initial_metrics["fp"]}; FN={initial_metrics["fn"]}', flush=True)
        model.save(directory / 'best.keras')
        start_epoch, best, stale, history = 0, initial_metrics['validation_bce'], 0, []
        (directory / 'best_metrics.json').write_text(json.dumps(dict(epoch=0, **initial_metrics), indent=2))
        checkpoint(0)
    if start_epoch >= args.epochs:
        print(f'Already completed {start_epoch} epochs; --epochs is the total target, not additional epochs.', flush=True)
        return 0
    if stale >= args.patience:
        print('The saved early-stopping counter has reached patience; increase --patience to continue.', flush=True)
        return 0
    for epoch in range(start_epoch+1, args.epochs+1):
        print(f'Epoch {epoch}/{args.epochs} — training', flush=True)
        last_log = time.monotonic()
        total, count = 0., 0
        for inputs, targets in batches(train, cache, mean, std, args.batch_size, args.seed+epoch):
            total += float(step(inputs, targets))*len(targets)
            count += len(targets)
            if time.monotonic()-last_log >= 30:
                print(f'  Training clips {count}/{len(train)}', flush=True)
                last_log = time.monotonic()
        train_loss = total/count
        print(f'Epoch {epoch}/{args.epochs} — validation', flush=True)
        metrics = evaluate_binary(model, validation, cache, mean, std,
                                   args.validation_batch_size, args.threshold)
        val_loss = metrics['validation_bce']
        improved = val_loss < best
        if improved:
            best, stale = val_loss, 0
            model.save(directory / 'best.keras')
            (directory / 'best_metrics.json').write_text(json.dumps(dict(epoch=epoch, **metrics), indent=2))
        else:
            stale += 1
        row = dict(epoch=epoch, train_loss=train_loss, **metrics, best=improved,
                   optimizer_updates=int(optimizer.iterations.numpy()))
        history.append(row)
        # Atomic last.keras includes optimizer slots, RNG state, history, best
        # checkpoint and best metrics. Interrupted work rolls back to this epoch.
        checkpoint(epoch)
        (directory / 'history.json').write_text(json.dumps(history, indent=2))
        print(f'Epoch {epoch}/{args.epochs}: training={train_loss:.6f}; '
              f'validation BCE={val_loss:.6f}; precision={row["precision"]:.4f}; '
              f'recall={row["recall"]:.4f}; F1={row["f1"]:.4f}; '
              f'FP={row["fp"]}; FN={row["fn"]}'
              + (' [NEW BEST]' if improved else ''), flush=True)
        if stale >= args.patience:
            break
    return 0
