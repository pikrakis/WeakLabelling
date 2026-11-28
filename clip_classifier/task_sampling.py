"""Persistent shuffled auxiliary pools and epoch scheduling, independent of TF."""
import hashlib
from itertools import zip_longest
import json

import numpy as np


class PersistentTaskSampler:
    """Consume a permutation without replacement, retaining the cursor across epochs.

    The last batch of a pass may be smaller. A new permutation is generated
    only after the previous pass is exhausted; no clips are dropped.
    """
    def __init__(self, records, batch_size, seed, state=None):
        if not records or batch_size < 1:
            raise ValueError('Task sampler needs records and a positive batch size')
        self.size, self.batch_size, self.seed = len(records), batch_size, seed
        self.fingerprint = hashlib.sha256(json.dumps(
            [(r['filename'], r['path']) for r in records]).encode()).hexdigest()
        self.cycle, self.position = 0, 0
        self.order = self._permutation()
        if state is not None:
            if (state['fingerprint'] != self.fingerprint or state['batch_size'] != batch_size
                    or state['seed'] != seed):
                raise ValueError('Saved task sampler does not match its records/settings')
            order = np.asarray(state['order'])
            if (not np.array_equal(np.sort(order), np.arange(self.size))
                    or not 0 <= state['position'] <= self.size or state['cycle'] < 0):
                raise ValueError('Invalid saved task sampler order/cursor')
            self.order = order.astype(int)
            self.position, self.cycle = state['position'], state['cycle']

    def _permutation(self):
        return np.random.default_rng(np.random.SeedSequence([self.seed, self.cycle])).permutation(self.size)

    def next_indices(self):
        if self.position == self.size:
            self.cycle += 1
            self.position = 0
            self.order = self._permutation()
        end = min(self.position + self.batch_size, self.size)
        selected = self.order[self.position:end].copy()
        self.position = end
        return selected

    def state_dict(self):
        return dict(fingerprint=self.fingerprint, batch_size=self.batch_size,
                    seed=self.seed, order=self.order.tolist(), position=self.position, cycle=self.cycle)


def persistent_batches(records, sampler, make_batch):
    while True:
        selected = [records[i] for i in sampler.next_indices()]
        yield make_batch(selected)


def task_rounds(clip_batches, sed_batches=None, masked_batches=None, mode='exhaustive'):
    """Balanced mode takes exactly one enabled auxiliary batch per clip batch."""
    if mode == 'balanced':
        for clip in clip_batches:
            yield (clip, next(sed_batches) if sed_batches is not None else None,
                   next(masked_batches) if masked_batches is not None else None)
    elif mode == 'exhaustive':
        yield from zip_longest(clip_batches,
                               sed_batches if sed_batches is not None else (),
                               masked_batches if masked_batches is not None else ())
    else:
        raise ValueError('Task sampling must be balanced or exhaustive')
