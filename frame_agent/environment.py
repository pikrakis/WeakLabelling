"""Single-frame edits and final-outcome reward; no policy dependencies."""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class EpisodeConfig:
    max_removals: int = 32  # Zero allows all removals down to the minimum remainder.
    min_remaining_frames: int = 1
    detection_threshold: float = .5

    def __post_init__(self):
        if self.max_removals < 0 or self.min_remaining_frames < 1:
            raise ValueError('Removal limit must be nonnegative and minimum remainder positive')
        if not math.isfinite(self.detection_threshold) or not 0 <= self.detection_threshold <= 1:
            raise ValueError('Detection threshold must lie in [0, 1]')


def detected_classes(probabilities, config):
    p = np.asarray(probabilities)
    return p > config.detection_threshold


def terminal_counts(labels, predictions):
    truth, predictions = np.asarray(labels, dtype=bool), np.asarray(predictions, dtype=bool)
    tp = int(np.sum(truth & predictions))
    fp = int(np.sum(~truth & predictions))
    fn = int(np.sum(truth & ~predictions))
    return dict(tp=tp, fp=fp, fn=fn, reward=tp-fp)


class FrameEpisode:
    def __init__(self, features, oracle, config, labels=None, initial_probabilities=None):
        self.features = np.asarray(features, dtype=np.float32)
        if (self.features.ndim != 2 or self.features.shape[1] != 128 or
                not len(self.features) or not np.isfinite(self.features).all()):
            raise ValueError('Expected finite nonempty log-mel sequence (frames, 128)')
        self.oracle, self.config = oracle, config
        self.labels = None if labels is None else np.asarray(labels, dtype=np.float32)
        if self.labels is not None and (self.labels.shape != (len(oracle.labels),) or
                                       not np.isin(self.labels, [0, 1]).all()):
            raise ValueError('Ground truth must contain one binary label per oracle class')
        self.original_length = len(self.features)
        self.indices = np.arange(self.original_length)
        possible = max(0, self.original_length-config.min_remaining_frames)
        self.horizon = min(possible, config.max_removals) if config.max_removals else possible
        self.probabilities = self._validate(initial_probabilities) if initial_probabilities is not None else self._predict()
        self.initial_probabilities = self.probabilities.copy()
        self.previous_probabilities = self.probabilities.copy()
        self.removed_frame = np.zeros(128, dtype=np.float32)
        self.removal_coordinates = np.zeros(2, dtype=np.float32)
        self.steps, self.done, self.trace = 0, False, []

    def _validate(self, values):
        p = np.asarray(values, dtype=np.float32)
        if p.shape != (len(self.oracle.labels),) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError('Oracle must return one finite score in [0, 1] per class')
        return p.copy()

    def _predict(self):
        return self._validate(self.oracle.predict_features(self.features)[0])

    @property
    def can_remove(self):
        return not self.done and self.steps < self.horizon

    def observe(self):
        # Ground truth and rewards are deliberately absent from the policy input.
        return dict(features=self.features, positions=self.indices.astype(np.float32)/self.original_length,
                    probabilities=self.probabilities.copy(),
                    probability_change=self.probabilities-self.previous_probabilities,
                    removed_frame=self.removed_frame.copy(), removal_coordinates=self.removal_coordinates.copy(),
                    summary=np.asarray([float(self.steps > 0), len(self.features)/self.original_length,
                                        self.steps/max(1, self.horizon), self.steps/self.original_length], dtype=np.float32))

    def remove(self, index):
        if not self.can_remove or not 0 <= index < len(self.features):
            raise ValueError('Infeasible single-frame removal')
        before_length = len(self.features)
        remaining = np.concatenate([self.features[:index], self.features[index+1:]], axis=0)
        p = self._validate(self.oracle.predict_features(remaining)[0])
        original_index = int(self.indices[index])
        self.removed_frame = self.features[index].copy()
        self.removal_coordinates = np.asarray([original_index/self.original_length, index/before_length], dtype=np.float32)
        self.previous_probabilities = self.probabilities.copy()
        self.probabilities = p
        self.features = remaining
        self.indices = np.delete(self.indices, index)
        self.steps += 1
        reward = 0. if self.labels is not None else None
        self.trace.append(dict(action='remove', current_frame_index=int(index), original_frame_index=original_index,
                               probabilities=p.tolist(), reward=reward))
        return reward

    def stop(self, reason='policy'):
        if self.done:
            raise ValueError('Episode already stopped')
        self.done = True
        detected = detected_classes(self.probabilities, self.config)
        reward = float(terminal_counts(self.labels, detected)['reward']) if self.labels is not None else None
        self.trace.append(dict(action='stop', reason=reason, probabilities=self.probabilities.tolist(),
                               detected_classes=[c for c, value in zip(self.oracle.labels, detected) if value], reward=reward))
        return reward
