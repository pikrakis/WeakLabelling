"""Train a sequential deletion actor-critic with weak recording labels."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import tensorflow as tf

from clip_classifier.data import FEATURE_CONFIG, LABELS, read_manifest, recording_key
from event_oracle.model import EventOracle
from deletion_agent.environment import GameConfig
from deletion_agent.experiment import make_game, episode_result, evaluate, aggregate
from deletion_agent.learning import rollout, update_episode
from deletion_agent.policy import DeletionPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--oracle-dir', type=Path, required=True)
    parser.add_argument('--audio-dir', type=Path, required=True)
    parser.add_argument('--metadata', type=Path, required=True)
    parser.add_argument('--validation-audio-dir', type=Path, required=True)
    parser.add_argument('--validation-metadata', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--feature-cache-dir', type=Path,
                        default=Path(__file__).resolve().parent / 'feature_cache')
    parser.add_argument('--hidden-units', type=int, default=64)
    parser.add_argument('--classes', nargs='+', choices=LABELS,
                        help='Target classes to train (default: all labels exposed by the oracle)')
    parser.add_argument('--class-embedding-units', type=int, default=16)
    parser.add_argument('--max-steps', type=int, default=8)
    parser.add_argument('--min-block-frames', type=int, default=1)
    parser.add_argument('--max-block-frames', type=int, default=0)
    parser.add_argument('--min-remaining-frames', type=int, default=1)
    parser.add_argument('--length-penalty', type=float, default=.2)
    parser.add_argument('--action-penalty', type=float, default=.02)
    parser.add_argument('--reward-epsilon', type=float, default=1e-6)
    parser.add_argument('--gamma', type=float, default=1.)
    parser.add_argument('--value-weight', type=float, default=.5)
    parser.add_argument('--entropy-weight', type=float, default=.01)
    parser.add_argument('--gradient-clip', type=float, default=1.)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--episodes-per-epoch', type=int, default=0,
                        help='Zero uses every recording-class pair; otherwise cap the number of shuffled pairs')
    parser.add_argument('--validation-limit', type=int, default=0,
                        help='Zero uses all validation clips; positive values select a fixed seeded subset')
    parser.add_argument('--threshold', type=float, default=.5, help='Final class-decision threshold')
    parser.add_argument('--stop-threshold', type=float, default=.5, help='Stop-gate threshold in validation/inference')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    try:
        game_config = GameConfig(args.max_steps, args.min_block_frames, args.max_block_frames,
                                 args.min_remaining_frames, args.length_penalty, args.action_penalty,
                                 args.reward_epsilon)
        if args.hidden_units < 4 or args.hidden_units % 2:
            raise ValueError('Hidden units must be an even integer >= 4')
        if args.class_embedding_units < 1:
            raise ValueError('Class embedding size must be positive')
        if min(args.epochs, args.patience) < 1 or min(args.episodes_per_epoch, args.validation_limit) < 0:
            raise ValueError('Epochs/patience must be positive; episode limits must be nonnegative')
        if not 0 < args.gamma <= 1:
            raise ValueError('Gamma must lie in (0, 1]')
        if not all(math.isfinite(x) and x >= 0 for x in (args.value_weight, args.entropy_weight)):
            raise ValueError('Value and entropy weights must be finite and nonnegative')
        if not all(math.isfinite(x) and x > 0 for x in (args.learning_rate, args.gradient_clip)):
            raise ValueError('Learning rate and gradient clip must be finite and positive')
        if not all(0 <= x <= 1 for x in (args.threshold, args.stop_threshold)):
            raise ValueError('Thresholds must lie in [0, 1]')
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            raise ValueError('Output directory must be new or empty')
        oracle = EventOracle(args.oracle_dir)
        classes = list(oracle.labels if args.classes is None else args.classes)
        if not classes or len(set(classes)) != len(classes):
            raise ValueError('Select a nonempty list of distinct classes')
        if any(label not in oracle.labels or label not in LABELS for label in classes):
            raise ValueError('Selected classes must be project labels exposed by the oracle')
        train, missing_train = read_manifest(args.metadata, args.audio_dir)
        validation, missing_validation = read_manifest(args.validation_metadata, args.validation_audio_dir)
        if not train or not validation:
            raise ValueError('Training and validation both require available recordings')
        overlap = {recording_key(r) for r in train} & {recording_key(r) for r in validation}
        overlap_paths = {r['path'] for r in train} & {r['path'] for r in validation}
        if overlap or overlap_paths:
            raise ValueError('Training/validation overlap detected; provide disjoint recordings')
        for record in train+validation:
            record['weak_labels'] = {label: int(record['target'][LABELS.index(label)]) for label in classes}
    except (ValueError, OSError) as error:
        parser.error(str(error))
    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.validation_limit:
        selection = np.random.default_rng(args.seed).permutation(len(validation))[:args.validation_limit]
        validation = [validation[i] for i in selection]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(target_class=classes[0] if len(classes) == 1 else None,
                  classes=classes, oracle_labels=list(oracle.labels),
                  game=asdict(game_config), features=FEATURE_CONFIG,
                  checkpoint_selection='highest_greedy_validation_discounted_return',
                  algorithm='class_conditioned_recurrent_actor_critic_monte_carlo', version=2)
    (args.output_dir / 'config.json').write_text(json.dumps(config, indent=2))
    (args.output_dir / 'data_manifest.json').write_text(json.dumps(dict(
        train=train, validation=validation, missing_train=missing_train,
        missing_validation=missing_validation), indent=2))
    policy = DeletionPolicy(args.hidden_units, len(classes), args.class_embedding_units).initialize()
    optimizer = tf.keras.optimizers.Adam(args.learning_rate)
    optimizer.build(policy.trainable_variables)
    scores, history, best, stale = {}, [], -float('inf'), 0
    print(f'Shared deletion agent for {classes}: {len(train)} training / {len(validation)} validation clips; '
          f'missing audio excluded: {len(missing_train)} train / {len(missing_validation)} validation', flush=True)
    print(f'Oracle frozen. {len(train)*len(classes)} training / '
          f'{len(validation)*len(classes)} validation recording-class pairs. '
          'One optimizer update per episode. '
          'Checkpoint selection: greedy validation return.', flush=True)
    for epoch in range(1, args.epochs+1):
        started = last_log = time.monotonic()
        selected = rng.permutation(len(train)*len(classes))
        if args.episodes_per_epoch:
            selected = selected[:args.episodes_per_epoch]
        results, losses = [], []
        print(f'Epoch {epoch}/{args.epochs} — training ({len(selected)} episodes)', flush=True)
        for episode, pair in enumerate(selected, 1):
            i, class_index = divmod(int(pair), len(classes))
            target = classes[class_index]
            record = train[i]
            game = make_game(record, oracle, target, game_config, args.feature_cache_dir, scores,
                             class_index=class_index)
            decisions = rollout(game, policy, oracle.mean, oracle.std, rng=rng)
            losses.append(update_episode(policy, optimizer, decisions, oracle.mean, oracle.std,
                game_config, args.gamma, args.value_weight, args.entropy_weight, args.gradient_clip))
            result = episode_result(game, args.threshold, args.gamma)
            result['initial_prediction'] = int(game.initial_probability >= args.threshold)
            results.append(result)
            if time.monotonic()-last_log >= 30:
                print(f'  Episode {episode}/{len(selected)} | elapsed {time.monotonic()-started:.0f}s', flush=True)
                last_log = time.monotonic()
        training_metrics = aggregate(results)
        loss_metrics = {key: float(np.mean([r[key] for r in losses])) for key in losses[0]}
        print(f'  Mean return {training_metrics["episode_return"]:.6f}; '
              f'actor loss {loss_metrics["actor_loss"]:.6f}; '
              f'weighted critic {args.value_weight*loss_metrics["critic_loss"]:.6f}; '
              f'entropy contribution {-args.entropy_weight*loss_metrics["entropy"]:.6f}', flush=True)
        print(f'Epoch {epoch}/{args.epochs} — validation ({len(validation)*len(classes)} episodes)', flush=True)
        metrics, predictions = evaluate(validation, oracle, classes, game_config, policy,
            args.feature_cache_dir, scores, args.threshold, args.stop_threshold, args.gamma)
        improved = metrics['discounted_return'] > best
        if improved:
            best, stale = metrics['discounted_return'], 0
            policy.save_weights(args.output_dir / 'best.weights.h5')
            (args.output_dir / 'best_validation.json').write_text(json.dumps(
                dict(epoch=epoch, metrics=metrics, predictions=predictions), indent=2))
        else:
            stale += 1
        row = dict(epoch=epoch, train=training_metrics, losses=loss_metrics,
                   validation=metrics, best=improved, elapsed_seconds=time.monotonic()-started)
        history.append(row)
        (args.output_dir / 'history.json').write_text(json.dumps(history, indent=2))
        print(f'  Return={metrics["episode_return"]:.6f}; '
              f'BCE {metrics["initial_bce"]:.6f} -> {metrics["final_bce"]:.6f}; '
              f'micro-F1 {metrics["initial_f1"]:.4f} -> {metrics["final_f1"]:.4f}; '
              f'macro-F1 {metrics["initial_macro_f1"]:.4f} -> {metrics["final_macro_f1"]:.4f}; '
              f'deletions/clip={metrics["deletions"]:.2f}; '
              f'elapsed={row["elapsed_seconds"]:.1f}s'+(' [NEW BEST]' if improved else ''), flush=True)
        for label in classes:
            values = metrics['per_class'][label]
            print(f'    {label}: return={values["episode_return"]:.6f}; '
                  f'F1 {values["initial_f1"]:.4f} -> {values["final_f1"]:.4f}; '
                  f'FP={values["final_fp"]}; FN={values["final_fn"]}', flush=True)
        if stale >= args.patience:
            print('Early stopping.', flush=True)
            break


if __name__ == '__main__':
    main()
