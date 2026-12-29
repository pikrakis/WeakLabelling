"""Class-folder soundbanks, source-disjoint splits, and flat training manifests."""
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re

from event_detector.hparams import labels as LABELS


def scan_soundbank(soundbank):
    soundbank = Path(soundbank).resolve()
    if not soundbank.is_dir():
        raise ValueError(f'Soundbank directory does not exist: {soundbank}')
    recordings = {}
    for folder in sorted(soundbank.iterdir()):
        if not folder.is_dir():
            continue
        label = folder.name.split('_nO')[0]
        for audio in sorted(folder.rglob('*.wav')):
            path = audio.resolve()
            if not path.is_file():
                raise ValueError(f'Missing source recording: {audio}')
            record = recordings.setdefault(str(path), dict(path=str(path), labels=set()))
            if label in LABELS:
                record['labels'].add(label)
    if not recordings:
        raise ValueError(f'No class-folder WAV recordings found in {soundbank}')
    records = []
    for path, record in sorted(recordings.items()):
        name = Path(path).name
        source = re.match(r'^(\d+)(?:_|\.|$)', name)
        record['group'] = 'freesound:' + source[1] if source else 'path:' + path
        record['filename'] = hashlib.sha256(path.encode()).hexdigest()[:16] + '__' + name
        record['labels'] = sorted(record['labels'])
        records.append(record)
    return records


def split_recordings(records, validation_fraction, seed):
    if not 0 < validation_fraction < 1:
        raise ValueError('Validation fraction must be strictly between zero and one')
    labels = sorted({label for record in records for label in record['labels']})
    if not labels:
        raise ValueError('No recordings belong to the target event classes')
    groups = sorted({record['group'] for record in records})
    for label in labels:
        positive = {r['group'] for r in records if label in r['labels']}
        negative = {r['group'] for r in records if label not in r['labels']}
        if len(positive) < 2 or len(negative) < 2:
            raise ValueError(f'{label} needs at least two positive and two negative source groups')
    size = max(1, min(len(groups) - 1, math.ceil(len(groups) * validation_fraction)))
    rng = random.Random(seed)
    for _ in range(1000):
        rng.shuffle(groups)
        held_out = set(groups[:size])
        train = [r for r in records if r['group'] not in held_out]
        validation = [r for r in records if r['group'] in held_out]
        if all(any(label in r['labels'] for r in split)
               and any(label not in r['labels'] for r in split)
               for split in (train, validation) for label in labels):
            return train, validation, labels
    raise ValueError('Could not find a source-disjoint split with positives and negatives '
                     'for every class. Adjust validation fraction or provide more source groups.')


def prepare_dataset(soundbank, output_dir, validation_fraction=.2, seed=42, target_class=None):
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f'Output directory must be empty or new: {output_dir}')
    records = scan_soundbank(soundbank)
    if target_class is not None:
        if target_class not in LABELS:
            raise ValueError(f'Unknown target class: {target_class}')
        records = [dict(r, labels=[target_class] if target_class in r['labels'] else [])
                   for r in records]
    train, validation, labels = split_recordings(records, validation_fraction, seed)
    manifest = dict(soundbank=str(Path(soundbank).resolve()), labels=labels, seed=seed,
                    target_class=target_class, dataset_mode='isolated',
                    validation_fraction=validation_fraction, train=train, validation=validation,
                    source_grouping='Numeric Freesound ID, otherwise resolved source path')
    return _write_dataset(output_dir, manifest)


def _write_dataset(output_dir, manifest):
    output_dir = Path(output_dir).resolve()
    data = output_dir / 'data'
    audio_dir = data / 'audio'
    audio_dir.mkdir(parents=True, exist_ok=True)
    train, validation = manifest['train'], manifest['validation']
    records = {r['path']: r for r in train+validation}.values()
    for record in records:
        (audio_dir / record['filename']).symlink_to(record['path'])
    for name, split in [('train', train), ('validation', validation)]:
        with (data / f'{name}.tsv').open('w', newline='') as stream:
            writer = csv.writer(stream, delimiter='\t')
            writer.writerow(['filename', 'event_labels'])
            writer.writerows((r['filename'], ','.join(r['labels'])) for r in split)
    (data / 'split_manifest.json').write_text(json.dumps(manifest, indent=2))
    (output_dir / 'oracle.json').write_text(json.dumps(
        dict(model_dir='model', labels=manifest['labels'], target_class=manifest['target_class'],
             input='unnormalized power-mel dB, time x 128'),
        indent=2))
    return manifest


def prepare_recording_dataset(audio_dir, metadata, validation_audio_dir, validation_metadata,
                              output_dir, target_class, soundbank=None, seed=42):
    """Use explicit real-recording splits; optionally append isolated training sources."""
    from clip_classifier.data import read_manifest, recording_key

    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f'Output directory must be empty or new: {output_dir}')
    if target_class not in LABELS:
        raise ValueError(f'Unknown target class: {target_class}')

    def convert(directory, table, source):
        records, missing = read_manifest(table, directory)
        converted = []
        for r in records:
            path = str(Path(r['path']).resolve())
            source_labels = [label for label, value in zip(LABELS, r['target']) if value]
            converted.append(dict(path=path, original_filename=r['filename'],
                filename=hashlib.sha256(path.encode()).hexdigest()[:16]+'__'+Path(path).name,
                labels=[target_class] if target_class in source_labels else [],
                source_labels=source_labels, source=source,
                group='recording:'+json.dumps(recording_key(r))))
        return converted, missing

    train, missing_train = convert(audio_dir, metadata, 'real_train')
    validation, missing_validation = convert(validation_audio_dir, validation_metadata, 'real_validation')
    if soundbank is not None:
        for r in scan_soundbank(soundbank):
            train.append(dict(r, source_labels=r['labels'], source='isolated',
                              labels=[target_class] if target_class in r['labels'] else []))
    # Keep one physical training file and reject contradictory duplicate targets.
    unique = {}
    for r in train:
        if r['path'] in unique and r['labels'] != unique[r['path']]['labels']:
            raise ValueError(f'Conflicting labels for training source: {r["path"]}')
        unique.setdefault(r['path'], r)
    train = list(unique.values())
    if ({r['path'] for r in train} & {r['path'] for r in validation}
            or {r['group'] for r in train} & {r['group'] for r in validation}):
        raise ValueError('Training and validation recordings overlap; provide disjoint sources')
    for name, split in [('training', train), ('validation', validation)]:
        if not any(target_class in r['labels'] for r in split) or not any(not r['labels'] for r in split):
            raise ValueError(f'{name} requires both positive and negative {target_class} recordings')
    manifest = dict(labels=[target_class], target_class=target_class, seed=seed,
                    dataset_mode='recordings', train=train, validation=validation,
                    audio_dir=str(Path(audio_dir).resolve()), metadata=str(Path(metadata).resolve()),
                    validation_audio_dir=str(Path(validation_audio_dir).resolve()),
                    validation_metadata=str(Path(validation_metadata).resolve()),
                    soundbank=str(Path(soundbank).resolve()) if soundbank else None,
                    missing_train=missing_train, missing_validation=missing_validation,
                    source_grouping='YouTube recording ID or filename for real clips; Freesound ID for isolated sources')
    return _write_dataset(output_dir, manifest)
