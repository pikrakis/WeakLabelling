"""Deletion game and reward, independent of the policy implementation."""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class GameConfig:
    max_steps: int = 8
    min_block_frames: int = 1
    max_block_frames: int = 0  # Zero means no additional upper bound.
    min_remaining_frames: int = 1
    length_penalty: float = .2
    action_penalty: float = .02
    epsilon: float = 1e-6

    def __post_init__(self):
        if min(self.max_steps, self.min_block_frames, self.min_remaining_frames) < 1:
            raise ValueError('Step budget, minimum block and minimum remainder must be positive')
        if self.max_block_frames < 0 or (self.max_block_frames and
                                        self.max_block_frames < self.min_block_frames):
            raise ValueError('Maximum block must be zero or at least the minimum block')
        if any(not math.isfinite(x) or x < 0 for x in (self.length_penalty, self.action_penalty)):
            raise ValueError('Reward penalties must be finite and nonnegative')
        if not 0 < self.epsilon < .5:
            raise ValueError('Reward epsilon must lie strictly between zero and .5')


def start_mask(length, config):
    """Feasible starts; selected block endpoints are inclusive."""
    positions = np.arange(length)
    possible = length - config.min_remaining_frames >= config.min_block_frames
    return (positions <= length-config.min_block_frames) & possible


def end_mask(length, start, config):
    sizes = np.arange(length)-start+1
    maximum = length-config.min_remaining_frames
    if config.max_block_frames:
        maximum = min(maximum, config.max_block_frames)
    return (sizes >= config.min_block_frames) & (sizes <= maximum)


def log_score(probability, label, epsilon):
    p = float(np.clip(probability, epsilon, 1-epsilon))
    return math.log(p) if label else math.log1p(-p)


def original_ranges(indices):
    """Compress original frame indices to half-open intervals [start, end)."""
    indices = np.asarray(indices)
    boundaries = np.flatnonzero(np.diff(indices) != 1)+1
    return [[int(part[0]), int(part[-1])+1] for part in np.split(indices, boundaries) if len(part)]


class DeletionGame:
    def __init__(self, features, oracle, target_class, config, label=None, initial_score=None, class_index=0):
        self.features = np.asarray(features, dtype=np.float32)
        if (self.features.ndim != 2 or self.features.shape[1] != 128 or
                not len(self.features) or not np.isfinite(self.features).all()):
            raise ValueError('Expected nonempty finite log-mel features (frames, 128)')
        if label is not None and label not in (0, 1):
            raise ValueError('Weak label must be binary, or None at inference')
        self.oracle, self.target_class, self.config, self.label = oracle, target_class, config, label
        self.class_index = int(class_index)
        if self.class_index < 0:
            raise ValueError('Class index must be nonnegative')
        self.original_length = len(self.features)
        self.indices = np.arange(self.original_length)
        self.initial_probability = self._score([self.features])[0] if initial_score is None else float(initial_score)
        if not math.isfinite(self.initial_probability) or not 0 <= self.initial_probability <= 1:
            raise ValueError('Initial oracle score must be finite and lie in [0, 1]')
        self.remaining_probability = self.initial_probability
        self.evidence = 0.
        self.probability = self.initial_probability
        self.previous_block_probability = 0.
        self.previous_start = self.previous_end = self.previous_length = 0.
        self.steps, self.deleted_frames, self.done = 0, 0, False
        self.trace = []

    def _score(self, sequences):
        scores = np.asarray(self.oracle.score_class(sequences, self.target_class), dtype=float).reshape(-1)
        if len(scores) != len(sequences) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            raise ValueError('Oracle must return one finite score in [0, 1] per sequence')
        return scores

    def observe(self):
        """No label or label-dependent reward is exposed to the policy."""
        summary = np.asarray([
            self.initial_probability, self.remaining_probability, self.evidence, self.probability,
            len(self.features)/self.original_length, self.deleted_frames/self.original_length,
            self.steps/self.config.max_steps, self.previous_block_probability,
            self.previous_start, self.previous_end, self.previous_length,
        ], dtype=np.float32)
        return dict(features=self.features, positions=self.indices.astype(np.float32)/self.original_length,
                    summary=summary, class_index=self.class_index)

    @property
    def can_delete(self):
        return not self.done and bool(start_mask(len(self.features), self.config).any())

    def stop(self):
        if self.done:
            raise ValueError('Episode already finished')
        self.done = True
        reward = 0. if self.label is not None else None
        self.trace.append(dict(action='stop', probability=self.probability, reward=reward))
        return reward

    def delete(self, start, end):
        if self.done:
            raise ValueError('Episode already finished')
        n = len(self.features)
        if (not 0 <= start < n or not 0 <= end < n or
                not start_mask(n, self.config)[start] or not end_mask(n, start, self.config)[end]):
            raise ValueError('Infeasible deletion; endpoints are inclusive')
        previous = self.probability
        block = self.features[start:end+1]
        remaining = np.concatenate([self.features[:start], self.features[end+1:]], axis=0)
        q, p = self._score([block, remaining])
        self.evidence = max(self.evidence, q)
        self.remaining_probability = p
        self.probability = max(self.evidence, p)
        length = end-start+1
        cost = self.config.length_penalty*length/self.original_length + self.config.action_penalty
        gain = (log_score(self.probability, self.label, self.config.epsilon)
                - log_score(previous, self.label, self.config.epsilon)) if self.label is not None else None
        reward = gain-cost if gain is not None else None
        self.trace.append(dict(action='delete', start_frame=int(start), end_frame_exclusive=int(end+1),
            original_frame_ranges=original_ranges(self.indices[start:end+1]), frames_removed=length,
            block_probability=float(q), remaining_probability=float(p), evidence=float(self.evidence),
            probability=float(self.probability), score_gain=gain, cost=float(cost), reward=reward))
        self.previous_block_probability = q
        self.previous_start, self.previous_end = start/n, (end+1)/n
        self.previous_length = length/self.original_length
        self.indices = np.concatenate([self.indices[:start], self.indices[end+1:]])
        self.features = remaining
        self.deleted_frames += length
        self.steps += 1
        self.done = self.steps >= self.config.max_steps
        return reward
