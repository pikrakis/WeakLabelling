"""Dataset evaluation, run configuration, and checkpoint loading."""
import json
from pathlib import Path
import time

import numpy as np

from clip_classifier.data import extract_features
from event_oracle.model import EventOracle
from .environment import DeletionGame, GameConfig, log_score
from .learning import rollout
from .policy import DeletionPolicy


def load_agent(directory, oracle_dir=None):
    directory = Path(directory).resolve()
    config = json.loads((directory / 'config.json').read_text())
    oracle = EventOracle(oracle_dir or config['oracle_dir'])
    classes = config.get('classes', [config.get('target_class')])
    if not classes or any(label not in oracle.labels for label in classes):
        raise ValueError('The supplied oracle does not expose all saved agent classes')
    if 'oracle_labels' in config and oracle.labels != config['oracle_labels']:
        raise ValueError('Oracle label order differs from the saved training oracle')
    config['classes'] = classes
    policy = DeletionPolicy(config['hidden_units'], len(classes),
                            config.get('class_embedding_units', 16)).initialize()
    policy.load_weights(directory / 'best.weights.h5')
    return config, GameConfig(**config['game']), oracle, policy


def make_game(record, oracle, target, game_config, cache, initial_scores, label=True, class_index=0):
    features = extract_features(record['path'], cache)
    if record['path'] not in initial_scores:
        # Cache the complete oracle vector once per original recording, not one
        # scalar that could accidentally be reused for a different target class.
        scores = oracle.predict_features(features)[0]
        initial_scores[record['path']] = dict(zip(oracle.labels, map(float, scores)))
    initial = initial_scores[record['path']][target]
    weak_label = (record['weak_labels'][target] if 'weak_labels' in record else record['weak_label']) if label else None
    game = DeletionGame(features, oracle, target, game_config,
                        label=weak_label, initial_score=initial, class_index=class_index)
    return game


def episode_result(game, threshold, gamma=1.):
    result = dict(target_class=game.target_class,
                  initial_probability=float(game.initial_probability), probability=float(game.probability),
                  predicted_label=int(game.probability >= threshold),
                  deletions=game.steps, deleted_fraction=game.deleted_frames/game.original_length,
                  original_frames=game.original_length, remaining_frames=len(game.features),
                  trace=game.trace)
    if game.label is not None:
        result.update(true_label=int(game.label),
                      episode_return=float(sum(t['reward'] for t in game.trace)),
                      discounted_return=float(sum(gamma**k*t['reward'] for k, t in enumerate(game.trace))),
                      initial_bce=-log_score(game.initial_probability, game.label, game.config.epsilon),
                      final_bce=-log_score(game.probability, game.label, game.config.epsilon))
    return result


def _aggregate_base(results):
    names = ('episode_return', 'discounted_return', 'initial_bce', 'final_bce', 'deletions', 'deleted_fraction')
    metrics = {name: float(np.mean([r[name] for r in results])) for name in names}
    metrics.update(episodes=len(results), positive_episodes=sum(r['true_label'] for r in results),
                   negative_episodes=sum(1-r['true_label'] for r in results))
    for prefix in ('initial', 'final'):
        # Thresholded predictions are precomputed for both oracle and agent.
        predicted = [r['initial_prediction'] if prefix == 'initial' else r['predicted_label'] for r in results]
        truth = np.asarray([r['true_label'] for r in results], dtype=bool)
        predicted = np.asarray(predicted, dtype=bool)
        tp, fp, fn, tn = [int(x.sum()) for x in (truth & predicted, ~truth & predicted,
                                                truth & ~predicted, ~truth & ~predicted)]
        metrics.update({prefix+'_tp': tp, prefix+'_fp': fp, prefix+'_fn': fn, prefix+'_tn': tn,
                        prefix+'_precision': tp/max(tp+fp, 1), prefix+'_recall': tp/max(tp+fn, 1),
                        prefix+'_f1': 2*tp/max(2*tp+fp+fn, 1)})
    return metrics


def aggregate(results):
    if not results:
        raise ValueError('Cannot aggregate an empty episode set')
    metrics = _aggregate_base(results)
    classes = sorted({r['target_class'] for r in results})
    metrics['per_class'] = {label: _aggregate_base([r for r in results if r['target_class'] == label])
                            for label in classes}
    for prefix in ('initial', 'final'):
        metrics[prefix+'_macro_f1'] = float(np.mean([m[prefix+'_f1'] for m in metrics['per_class'].values()]))
    return metrics


def evaluate(records, oracle, classes, game_config, policy, cache, initial_scores,
             threshold=.5, stop_threshold=.5, gamma=1.):
    results = []
    last_log = time.monotonic()
    if isinstance(classes, str):
        classes = [classes]
    total = len(records)*len(classes)
    for record in records:
        for class_index, target in enumerate(classes):
            game = make_game(record, oracle, target, game_config, cache, initial_scores, class_index=class_index)
            rollout(game, policy, oracle.mean, oracle.std, stop_threshold=stop_threshold)
            result = episode_result(game, threshold, gamma)
            result.update(filename=record['filename'], path=record['path'],
                          initial_prediction=int(game.initial_probability >= threshold))
            results.append(result)
            if time.monotonic()-last_log >= 30:
                print(f'  Validation episode {len(results)}/{total}', flush=True)
                last_log = time.monotonic()
    return aggregate(results), results
