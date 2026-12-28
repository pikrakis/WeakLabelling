"""Official weak TSV labels, variable-length features, and training-only statistics."""
import csv
import hashlib
import json
import re
import sys
import warnings
import zipfile
from pathlib import Path

import librosa
import numpy as np

from event_detector.hparams import labels as LABELS
from .cache import atomic_save

FEATURE_CONFIG = dict(sample_rate=16000, n_fft=2048, hop_length=384, n_mels=128,
                      feature_type='power_mel_db', remove_dc=True)


def read_manifest(metadata, audio_dir):
    """Accept clip labels or union strong labels into clip-presence targets."""
    grouped = {}
    with Path(metadata).open() as source:
        reader = csv.DictReader(source, delimiter='\t')
        if not {'filename'}.issubset(reader.fieldnames or []):
            raise ValueError('Metadata must contain filename')
        if not {'event_labels', 'event_label'}.intersection(reader.fieldnames):
            raise ValueError('Metadata must contain event_labels or event_label')
        for row in reader:
            filename = row['filename']
            if Path(filename).name != filename or not filename.endswith('.wav'):
                raise ValueError(f'Expected a WAV basename: {filename}')
            events = row.get('event_labels', row.get('event_label', '')) or ''
            grouped.setdefault(filename, set()).update(x.strip() for x in events.split(',') if x.strip())
    records, missing = [], []
    for filename, events in sorted(grouped.items()):
        unknown = events - set(LABELS)
        if unknown:
            raise ValueError(f'Unknown labels for {filename}: {sorted(unknown)}')
        path = Path(audio_dir).resolve() / filename
        if not path.is_file():
            missing.append(filename)
            continue
        records.append(dict(filename=filename, path=str(path),
                            target=[float(label in events) for label in LABELS]))
    return records, missing


def recording_key(record):
    """Protect validation videos even when another source uses different timestamps."""
    match = re.fullmatch(r'Y(.{11})_[\d.]+_[\d.]+\.wav', record['filename'])
    return ('youtube', match[1]) if match else ('filename', record['filename'])


def add_training_sources(train, validation, sources):
    """Append labeled sources, preserving the original weak split and its labels.

    sources: iterable of (source_name, metadata_path, audio_directory).
    Weak/existing training records take precedence over duplicate extra clips.
    """
    merged = [dict(record, source=record.get('source', 'weak')) for record in train]
    validation = [dict(record, source=record.get('source', 'validation')) for record in validation]
    reserved = {recording_key(record) for record in validation}
    reserved_paths = {record['path'] for record in validation}
    seen = {record['filename'] for record in merged}
    seen_paths = {record['path'] for record in merged}
    reports = {}
    for name, metadata, audio_dir in sources:
        if not Path(metadata).is_file() or not Path(audio_dir).is_dir():
            raise ValueError(f'{name} requested but metadata/audio directory is missing: '
                             f'{metadata}, {audio_dir}. Synthetic audio must be extracted separately.')
        records, missing = read_manifest(metadata, audio_dir)
        report = dict(available=len(records), included=0, missing=missing,
                      excluded_validation_overlap=[], excluded_training_duplicate=[])
        for record in records:
            if recording_key(record) in reserved or record['path'] in reserved_paths:
                report['excluded_validation_overlap'].append(record['filename'])
            elif record['filename'] in seen or record['path'] in seen_paths:
                report['excluded_training_duplicate'].append(record['filename'])
            else:
                merged.append(dict(record, source=name))
                report['included'] += 1
                seen.add(record['filename'])
                seen_paths.add(record['path'])
        if not report['included']:
            raise ValueError(f'{name} contributes no usable new training clips after missing-file '
                             'and overlap checks')
        reports[name] = report
    return merged, validation, reports


def feature_signature(path):
    path = Path(path)
    return dict(config=FEATURE_CONFIG, path=str(path.resolve()),
                size=path.stat().st_size, mtime=path.stat().st_mtime_ns)


def feature_key(path):
    return hashlib.sha256(json.dumps(feature_signature(path), sort_keys=True).encode()).hexdigest()


def extract_features(path, cache_dir):
    path = Path(path)
    key = feature_key(path)
    cached = Path(cache_dir) / f'{key}.npy'
    if cached.exists():
        try:
            features = np.load(cached, allow_pickle=False)
            if features.ndim == 2 and features.shape[1] == 128 and len(features):
                return features
        except (ValueError, EOFError, OSError):
            pass
        print(f'Rebuilding invalid cached features: {cached}', file=sys.stderr, flush=True)
    audio, _ = librosa.load(path, sr=FEATURE_CONFIG['sample_rate'], mono=True)
    features = waveform_features(audio, path)
    atomic_save(cached, features=features)
    return features


def waveform_features(audio, source='generated soundscape'):
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError(f'Empty or nonfinite audio: {source}')
    audio = audio - audio.mean()
    # Centered zero-padding already supports clips shorter than one window.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            'ignore', message=r'^n_fft=2048 is too large for input signal of length=\d+$',
            category=UserWarning, module=r'^librosa\.core\.spectrum$')
        mel = librosa.feature.melspectrogram(y=audio, sr=16000, n_fft=2048, hop_length=384,
                                           n_mels=128, power=2, center=True, pad_mode='constant')
    features = librosa.power_to_db(mel, ref=1.0, top_db=None).T.astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError(f'Nonfinite features: {source}')
    return features


def training_statistics(records, cache_dir):
    records = sorted({str(Path(r['path']).resolve()): r for r in records}.values(), key=lambda r: str(Path(r['path']).resolve()))
    signature = dict(version=1, audio=[feature_signature(r['path']) for r in records])
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    statistics_path = Path(cache_dir) / 'statistics' / f'{key}.npz'
    if statistics_path.exists():
        try:
            with np.load(statistics_path, allow_pickle=False) as statistics:
                mean, std = statistics['mean'], statistics['std']
            if (mean.shape == std.shape == (128,) and np.isfinite(mean).all()
                    and np.isfinite(std).all() and (std > 0).all()):
                print(f'Reusing training normalization: {statistics_path}', flush=True)
                return mean, std
        except (ValueError, KeyError, EOFError, OSError, zipfile.BadZipFile):
            pass
    print('Computing training normalization; cached features are reused, only missing/changed features are extracted.', flush=True)
    count = 0
    mean = np.zeros(128, dtype=np.float64)
    m2 = np.zeros(128, dtype=np.float64)
    for index, record in enumerate(records, 1):
        features = extract_features(record['path'], cache_dir).astype(np.float64)
        frames = len(features)
        delta = features.mean(axis=0) - mean
        combined = count + frames
        m2 += ((features - features.mean(axis=0)) ** 2).sum(axis=0) + delta ** 2 * count * frames / combined
        mean += delta * frames / combined
        count = combined
        if index % 100 == 0:
            print(f'Training statistics: {index}/{len(records)}', flush=True)
    if not count:
        raise ValueError('No training frames')
    mean = mean.astype(np.float32)
    std = np.maximum(np.sqrt(m2 / count), 1e-5).astype(np.float32)
    atomic_save(statistics_path, mean=mean, std=std)
    return mean, std


class BalancedBatchSampler:
    """Exact equal positive counts for multilabel batches, without relabeling.

    An integer program selects counts of label combinations, not individual
    clips. Clips are unique within a batch; rare groups can recur across batches.
    An epoch contains ceil(N / batch_size) full batches, not a pass over all clips.
    """
    def __init__(self, records, batch_size):
        from scipy.optimize import Bounds, LinearConstraint
        self.batch_size = batch_size
        self.targets = np.asarray([record['target'] for record in records])
        if self.targets.ndim != 2 or not np.isin(self.targets, [0, 1]).all():
            raise ValueError('Balanced sampling requires binary multilabel targets')
        if not len(records) or batch_size < 1 or batch_size > len(records):
            raise ValueError('Balanced batch size must be between 1 and the number of training clips')
        missing = np.flatnonzero(self.targets.sum(axis=0) == 0)
        if len(missing):
            raise ValueError(f'Cannot balance training batches: classes with no positives: '
                             f'{[LABELS[i] for i in missing]}')
        combinations, inverse = np.unique(self.targets, axis=0, return_inverse=True)
        self.groups = [np.flatnonzero(inverse == i) for i in range(len(combinations))]
        self.capacities = np.asarray([len(group) for group in self.groups])
        # Last variable k is the common positive count. All C counts equal k.
        self.matrix = np.vstack([
            np.r_[np.ones(len(combinations)), 0],
            np.column_stack([combinations.T, -np.ones(self.targets.shape[1])])])
        self.rhs = np.r_[batch_size, np.zeros(self.targets.shape[1])]
        self.constraint = LinearConstraint(self.matrix, self.rhs, self.rhs)
        self.bounds = Bounds(np.r_[np.zeros(len(combinations)), 1],
                             np.r_[self.capacities, batch_size])
        self._solve(np.random.default_rng(0), np.zeros(len(self.groups)))

    def _solve(self, rng, usage):
        from scipy.optimize import milp
        cost = np.r_[usage / self.capacities + rng.uniform(0, 0.25, len(self.groups)), 0]
        result = milp(cost, integrality=np.ones(len(cost)), bounds=self.bounds,
                      constraints=self.constraint, options={'time_limit': 10})
        if result.x is None:
            raise ValueError(f'Cannot construct exactly balanced batches of {self.batch_size} '
                             f'clips with these multilabel targets. Try another batch size. '
                             f'Solver: {result.message}')
        solution = np.rint(result.x).astype(int)
        if (not np.array_equal(self.matrix @ solution, self.rhs)
                or np.any(solution < self.bounds.lb) or np.any(solution > self.bounds.ub)):
            raise ValueError('Solver did not return an exactly balanced integer batch')
        return solution[:-1]

    def index_batches(self, seed):
        rng = np.random.default_rng(seed)
        group_usage = np.zeros(len(self.groups))
        clip_usage = np.zeros(len(self.targets))
        for _ in range((len(self.targets) + self.batch_size - 1) // self.batch_size):
            counts = self._solve(rng, group_usage)
            selected = []
            for group, count in zip(self.groups, counts):
                # Prefer less-used members and randomize ties; no duplicates in a batch.
                order = np.lexsort((rng.random(len(group)), clip_usage[group]))
                selected.extend(group[order[:count]])
            selected = np.asarray(selected, dtype=int)
            rng.shuffle(selected)
            positives = self.targets[selected].sum(axis=0)
            if len(selected) != self.batch_size or not np.all(positives == positives[0]) or positives[0] < 1:
                raise RuntimeError('Balanced sampler invariant failed')
            clip_usage[selected] += 1
            group_usage += counts
            yield selected


def batches(records, cache_dir, mean, std, batch_size, seed=None, sampler=None, *, include_weak_mask=False):
    """Padding happens after normalization; valid_frames excludes it everywhere."""
    indices = np.arange(len(records))
    if seed is not None:
        np.random.default_rng(seed).shuffle(indices)
    selections = (sampler.index_batches(seed) if sampler is not None else
                  (indices[start:start + batch_size] for start in range(0, len(indices), batch_size)))
    for selected_indices in selections:
        selected = [records[i] for i in selected_indices]
        sequences = [(extract_features(r['path'], cache_dir) - mean) / std for r in selected]
        batch = pad_features(sequences), np.asarray([r['target'] for r in selected], dtype=np.float32)
        if include_weak_mask:
            yield (*batch, np.asarray([r.get('source', 'weak') == 'weak' for r in selected]))
        else:
            yield batch


def pad_features(sequences):
    length = max(len(sequence) for sequence in sequences)
    features = np.zeros((len(sequences), length, 128), dtype=np.float32)
    valid = np.zeros((len(sequences), length), dtype=bool)
    for i, sequence in enumerate(sequences):
        features[i, :len(sequence)] = sequence
        valid[i, :len(sequence)] = True
    return {'features': features, 'valid_frames': valid}


def read_strong_manifest(metadata, audio_dir):
    """Read temporal annotations without discarding timing; reject malformed events."""
    records, missing = read_manifest(metadata, audio_dir)
    events = {}
    with Path(metadata).open() as source:
        reader = csv.DictReader(source, delimiter='\t')
        if not {'filename', 'onset', 'offset', 'event_label'}.issubset(reader.fieldnames or []):
            raise ValueError('SED metadata requires filename, onset, offset, event_label')
        for row in reader:
            if not row.get('event_label'):
                continue
            onset, offset = float(row['onset']), float(row['offset'])
            if not np.isfinite([onset, offset]).all() or onset < 0 or offset <= onset:
                raise ValueError(f"Invalid temporal annotation: {row}")
            events.setdefault(row['filename'], []).append(
                dict(onset=onset, offset=offset, label=row['event_label']))
    for record in records:
        record['events'] = events.get(record['filename'], [])
    return records, missing


def frame_targets(record, length):
    """Frame-center convention: onset <= t*hop/sample_rate < offset."""
    times = np.arange(length) * FEATURE_CONFIG['hop_length'] / FEATURE_CONFIG['sample_rate']
    target = np.zeros((length, len(LABELS)), dtype=np.float32)
    for event in record['events']:
        target[(times >= event['onset']) & (times < event['offset']),
               LABELS.index(event['label'])] = 1.
    return target


def strong_frame_counts(records, cache_dir):
    """Count class presences on the same valid frames used by SED training."""
    positive = np.zeros(len(LABELS), dtype=np.int64)
    total = 0
    for record in records:
        length = len(extract_features(record['path'], cache_dir))
        positive += frame_targets(record, length).sum(axis=0, dtype=np.int64)
        total += length
    if not total:
        raise ValueError('Frame weighting requires nonempty strongly annotated training audio')
    return positive, total - positive


def sed_batches(records, cache_dir, mean, std, batch_size, seed=None, sampler=None):
    # Reuse the same feature-padding implementation as clip batches.
    indices = np.arange(len(records))
    if seed is not None and sampler is None:
        indices = np.random.default_rng(seed).permutation(len(records))
    selections = (sampler.index_batches(seed) if sampler is not None else
                  (indices[start:start + batch_size] for start in range(0, len(indices), batch_size)))
    for selected_indices in selections:
        selected = [records[i] for i in selected_indices]
        inputs, _ = next(batches(selected, cache_dir, mean, std, batch_size))
        targets = np.zeros((*inputs['valid_frames'].shape, len(LABELS)), dtype=np.float32)
        for index, record in enumerate(selected):
            length = int(inputs['valid_frames'][index].sum())
            targets[index, :length] = frame_targets(record, length)
        yield inputs, targets
