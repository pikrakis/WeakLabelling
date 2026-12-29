"""Independent binary oracle training; no shared trainable weights across runs."""
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from clip_classifier.data import FEATURE_CONFIG, batches, training_statistics
from clip_classifier.model import build_models


def train_binary(args, split):
    tf.keras.utils.set_random_seed(args.seed)
    directory = args.output_dir / 'model'
    directory.mkdir()
    cache = (args.feature_cache_dir or Path(__file__).resolve().parents[1] / 'feature_cache').resolve()
    train, validation = ([dict(r, target=[float(args.target_class in r['labels'])])
                          for r in split[name]] for name in ('train', 'validation'))
    mean, std = training_statistics(train, cache)
    np.savez(directory / 'normalization.npz', mean=mean, std=std)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    positive = sum(r['target'][0] for r in train)
    negative = len(train) - positive
    weights = ([len(train)/(2*negative), len(train)/(2*positive)]
               if args.class_weighting == 'balanced' else [1., 1.])
    config.update(labels=[args.target_class], features=FEATURE_CONFIG,
                  objective='binary_one_vs_all', negative_weight=weights[0],
                  positive_weight=weights[1], checkpoint_selection='lowest_validation_bce')
    (directory / 'config.json').write_text(json.dumps(config, indent=2))
    model, _ = build_models(classes=1, **{k: getattr(args, k) for k in
                            ('encoder', 'dimension', 'layers', 'heads', 'feedforward', 'dropout')})
    optimizer = tf.keras.optimizers.Adam(args.learning_rate)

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

    best, stale, history = float('inf'), 0, []
    for epoch in range(1, args.epochs+1):
        total, count = 0., 0
        for inputs, targets in batches(train, cache, mean, std, args.batch_size, args.seed+epoch):
            total += float(step(inputs, targets))*len(targets)
            count += len(targets)
        train_loss = total/count
        total, truth, scores = 0., [], []
        for inputs, targets in batches(validation, cache, mean, std, args.validation_batch_size):
            logits = model(inputs, training=False)
            # Unweighted validation BCE measures the natural validation distribution.
            total += float(tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(
                labels=targets, logits=logits)))
            truth.extend(targets[:, 0])
            scores.extend(tf.sigmoid(logits).numpy()[:, 0])
        val_loss = total/len(validation)
        truth, predictions = np.asarray(truth, dtype=bool), np.asarray(scores) >= args.threshold
        tp = int(np.sum(truth & predictions))
        fp = int(np.sum(~truth & predictions))
        fn = int(np.sum(truth & ~predictions))
        improved = val_loss < best
        if improved:
            best, stale = val_loss, 0
            model.save(directory / 'best.keras')
        else:
            stale += 1
        row = dict(epoch=epoch, train_loss=train_loss, validation_bce=val_loss,
                   precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1),
                   f1=2*tp/max(2*tp+fp+fn, 1), best=improved)
        history.append(row)
        (directory / 'history.json').write_text(json.dumps(history, indent=2))
        print(f'Epoch {epoch}/{args.epochs}: training={train_loss:.6f}; '
              f'validation BCE={val_loss:.6f}; F1={row["f1"]:.4f}'
              + (' [NEW BEST]' if improved else ''), flush=True)
        if stale >= args.patience:
            break
    return 0
