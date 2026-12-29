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
    if oracle.labels != [config['target_class']]:
        raise ValueError('This agent requires an independent binary oracle for its target class')
    policy = DeletionPolicy(config['hidden_units']).initialize()
    policy.load_weights(directory / 'best.weights.h5')
    return config, GameConfig(**config['game']), oracle, policy


def make_game(record, oracle, target, game_config, cache, initial_scores, label=True):
    features = extract_features(record['path'], cache)
    initial = initial_scores.get(record['path'])
    game = DeletionGame(features, oracle, target, game_config,
                        label=record['weak_label'] if label else None, initial_score=initial)
    initial_scores[record['path']] = game.initial_probability
    return game


def episode_result(game, threshold, gamma=1.):
    result = dict(initial_probability=float(game.initial_probability), probability=float(game.probability),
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


def aggregate(results):
    names = ('episode_return', 'discounted_return', 'initial_bce', 'final_bce', 'deletions', 'deleted_fraction')
    metrics = {name: float(np.mean([r[name] for r in results])) for name in names}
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


def evaluate(records, oracle, target, game_config, policy, cache, initial_scores,
             threshold=.5, stop_threshold=.5, gamma=1.):
    results = []
    last_log = time.monotonic()
    for record in records:
        game = make_game(record, oracle, target, game_config, cache, initial_scores)
        rollout(game, policy, oracle.mean, oracle.std, stop_threshold=stop_threshold)
        result = episode_result(game, threshold, gamma)
        result.update(filename=record['filename'], path=record['path'],
                      initial_prediction=int(game.initial_probability >= threshold))
        results.append(result)
        if time.monotonic()-last_log >= 30:
            print(f'  Validation episode {len(results)}/{len(records)}', flush=True)
            last_log = time.monotonic()
    return aggregate(results), results
