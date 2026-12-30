"""Saved runs, complete-recording metrics, and frozen-oracle identity."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import tensorflow as tf

from clip_classifier.data import extract_features
from event_oracle.model import EventOracle
from .environment import FrameEpisode, EpisodeConfig, detected_classes, terminal_counts
from .learning import rollout
from .policy import FramePolicy  # Register serialization.
from .logging import short_episode
from .metrics import aggregate


def oracle_fingerprint(oracle):
    digest = hashlib.sha256(json.dumps(dict(labels=oracle.labels, clip_loss=oracle.clip_loss), sort_keys=True).encode())
    for name in ('best.keras', 'normalization.npz'):
        with (oracle.model_dir/name).open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
    return digest.hexdigest()


def make_episode(record, oracle, config, cache, scores, training=True):
    features = extract_features(record['path'], cache)
    if record['path'] not in scores:
        scores[record['path']] = oracle.predict_features(features)[0].copy()
    return FrameEpisode(features, oracle, config, labels=record['oracle_targets'] if training else None,
                        initial_probabilities=scores[record['path']])


def episode_result(episode):
    predicted = detected_classes(episode.probabilities, episode.config)
    initial = detected_classes(episode.initial_probabilities, episode.config)
    result = dict(probabilities=episode.probabilities.tolist(), initial_probabilities=episode.initial_probabilities.tolist(),
                  predictions=predicted.astype(int).tolist(), initial_predictions=initial.astype(int).tolist(),
                  detected_classes=[c for c, active in zip(episode.oracle.labels, predicted) if active],
                  removals=episode.steps, original_frames=episode.original_length,
                  remaining_frames=len(episode.features), trace=episode.trace)
    if episode.labels is not None:
        result.update(targets=episode.labels.astype(int).tolist(), **terminal_counts(episode.labels, predicted),
                      initial_reward=terminal_counts(episode.labels, initial)['reward'])
    return result


def evaluate(records, oracle, config, policy, cache, scores, validation_seed=42,
             logger=None, console_every=0, trace_steps=2):
    results, last_log = [], time.monotonic()
    # A separate, reproducible stream samples the same action distributions as
    # training without consuming training's action/shuffle RNG. Reuse its seed
    # each evaluation so a fixed policy has repeatable validation trajectories.
    rng = np.random.default_rng(np.random.SeedSequence([validation_seed, 0x56414C]))
    for record in records:
        episode = make_episode(record, oracle, config, cache, scores)
        rollout(episode, policy, oracle.mean, oracle.std, rng=rng)
        result = episode_result(episode)
        result.update(filename=record['filename'], path=record['path'])
        results.append(result)
        if logger:
            logger.write(result, len(results), action_selection='sampled')
        if console_every and (len(results) == 1 or len(results) % console_every == 0):
            short_episode(result, len(results), len(records), oracle.labels, trace_steps)
        if time.monotonic()-last_log >= 30:
            print(f'  Validation episode {len(results)}/{len(records)}', flush=True)
            last_log = time.monotonic()
    metrics = aggregate(results, oracle.labels)
    metrics.update(action_selection='sampled', validation_seed=int(validation_seed))
    return metrics, results


def load_agent(directory, oracle_dir=None):
    directory = Path(directory).resolve()
    config = json.loads((directory/'config.json').read_text())
    if config.get('algorithm') != 'single_frame_terminal_tp_fp':
        raise ValueError('This is not a single-frame episodic agent run')
    oracle = EventOracle(oracle_dir or config['oracle_dir'])
    if oracle_fingerprint(oracle) != config['oracle_fingerprint']:
        raise ValueError('The oracle differs from the frozen oracle used for this agent')
    policy = tf.keras.models.load_model(directory/'best.keras', compile=False)
    if not isinstance(policy, FramePolicy) or policy.classes != len(oracle.labels):
        raise ValueError('Saved policy and oracle class counts do not match')
    return config, EpisodeConfig(**config['episode']), oracle, policy
