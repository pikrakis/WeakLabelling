"""Unlabeled audio and reproducible contiguous time-span masking."""
import csv
import hashlib
from pathlib import Path

import numpy as np

from .data import LABELS, batches, recording_key


def read_unlabeled_manifest(metadata, audio_dir, excluded):
    """Never treat unlabeled clips as negative examples; exclude reserved recordings."""
    reserved = {recording_key(r) for r in excluded}
    paths = {r['path'] for r in excluded}
    with Path(metadata).open() as source:
        reader = csv.DictReader(source, delimiter='\t')
        if 'filename' not in (reader.fieldnames or []):
            raise ValueError('Unlabeled metadata must contain filename')
        names = sorted({row['filename'] for row in reader})
    records, missing, overlaps = [], [], []
    for name in names:
        if Path(name).name != name or not name.endswith('.wav'):
            raise ValueError(f'Expected a WAV basename: {name}')
        record = dict(filename=name, path=str(Path(audio_dir).resolve() / name), source='unlabeled')
        if recording_key(record) in reserved or record['path'] in paths:
            overlaps.append(name)
        elif not Path(record['path']).is_file():
            missing.append(name)
        else:
            records.append(record)
    return records, dict(included=len(records), missing=missing, excluded_overlap=overlaps)


def time_span_mask(length, fraction, span_frames, rng):
    """Mask a requested frame count using shuffled contiguous blocks.

    A random partition offset avoids fixed block boundaries. The last selected
    block may be shortened to hit the count exactly. Adjacent blocks can merge.
    """
    if length < 1 or not 0 < fraction < 1 or span_frames < 1:
        raise ValueError('Need positive length/span and mask fraction strictly between 0 and 1')
    count = max(1, min(length - 1, round(length * fraction))) if length > 1 else 1
    offset = int(rng.integers(span_frames))
    boundaries = sorted({0, length, *range(offset, length, span_frames)})
    blocks = [(a, b) for a, b in zip(boundaries[:-1], boundaries[1:])]
    rng.shuffle(blocks)
    mask = np.zeros(length, dtype=bool)
    for start, end in blocks:
        take = min(count, end - start)
        if take:
            # Randomize which end is truncated in the final block.
            start += int(rng.integers(end - start - take + 1))
            mask[start:start + take] = True
            count -= take
        if not count:
            break
    return mask


def masked_batches(records, cache_dir, mean, std, batch_size, seed, fraction, span_frames, shuffle=True):
    indices = np.random.default_rng(seed).permutation(len(records)) if shuffle else range(len(records))
    ordered = [records[i] for i in indices]
    for start in range(0, len(ordered), batch_size):
        selected = ordered[start:start + batch_size]
        # The generic feature batcher expects clip targets; these placeholders
        # are discarded here and never enter a classification loss or statistics.
        placeholders = [dict(r, target=[0.] * len(LABELS)) for r in selected]
        inputs, _ = next(batches(placeholders, cache_dir, mean, std, batch_size))
        original = inputs['features'].copy()
        masked = np.zeros(inputs['valid_frames'].shape, dtype=bool)
        for index, record in enumerate(selected):
            key = hashlib.sha256(f"{seed}:{record['filename']}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(key[:8], 'little'))
            length = int(inputs['valid_frames'][index].sum())
            masked[index, :length] = time_span_mask(length, fraction, span_frames, rng)
        inputs['features'] = np.where(masked[..., None], 0., original).astype(np.float32)
        yield inputs, original, masked
