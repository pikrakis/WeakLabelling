"""Build a local, portable code + class-covering pilot-data package. No network IO."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import tarfile
import zipfile

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
LABELS = ['Speech', 'Dog', 'Cat', 'Alarm_bell_ringing', 'Dishes', 'Frying',
          'Blender', 'Running_water', 'Vacuum_cleaner', 'Electric_shaver_toothbrush']


def video_key(filename):
    match = re.fullmatch(r'Y(.{11})_[\d.]+_[\d.]+\.wav', filename)
    return ('youtube', match[1]) if match else ('filename', filename)


def metadata(text):
    reader = csv.DictReader(io.StringIO(text), delimiter='\t')
    fields = reader.fieldnames
    rows = list(reader)
    grouped = {}
    for row in rows:
        name = row['filename']
        if Path(name).name != name:
            raise ValueError(f'Unexpected metadata path: {name}')
        events = row.get('event_labels', row.get('event_label', '')) or ''
        grouped.setdefault(name, set()).update(x.strip() for x in events.split(',') if x.strip())
    return fields, rows, grouped


def select(records, count, minimum, seed):
    """Guarantee class coverage, then fill randomly to preserve some natural variety."""
    if len(records) < count:
        raise ValueError(f'Only {len(records)} eligible clips, but {count} requested')
    rng = random.Random(seed)
    remaining = list(records)
    rng.shuffle(remaining)
    support = Counter(label for r in remaining for label in r['labels'])
    if any(support[label] < minimum for label in LABELS):
        raise ValueError(f'Not enough class coverage: {dict(support)}')
    selected, coverage = [], Counter()
    while any(coverage[label] < minimum for label in LABELS):
        deficit = [label for label in LABELS if coverage[label] < minimum]
        rarest = min(deficit, key=lambda label: sum(label in r['labels'] for r in remaining))
        candidates = [r for r in remaining if rarest in r['labels']]
        best = max(candidates, key=lambda r: sum(1 / (coverage[label]+1) for label in r['labels'] if label in deficit))
        selected.append(best)
        remaining.remove(best)
        coverage.update(best['labels'])
        if len(selected) > count:
            raise ValueError('Class coverage exceeds clip budget; increase --per-source')
    selected.extend(remaining[:count-len(selected)])
    return sorted(selected, key=lambda r: r['filename'])


def write_metadata(path, fields, rows, selected):
    wanted = {r['filename'] for r in selected}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=fields, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(row for row in rows if row['filename'] in wanted)


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024*1024), b''):
            result.update(chunk)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--per-source', type=int, default=100)
    parser.add_argument('--minimum-per-class', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('output-dir must not exist; existing packages are never overwritten')
    if min(args.per_source, args.minimum_per_class) < 1:
        parser.error('Subset sizes must be positive')
    original = WORKSPACE / 'data/desed_2022'
    root = args.output_dir / 'WeakLabelling'
    target_data = root / 'data/desed_2022'
    reports = {}
    reserved_videos, selected_training = set(), set()
    selected_paths = []
    specifications = [
        ('validation', 'metadata/validation/validation.tsv', 'audio/validation'),
        ('weak', 'metadata/train/weak.tsv', 'audio/train/weak'),
        ('strong_real', 'downloads/audioset_strong.tsv', 'audio/train/strong_label_real')]
    for index, (name, meta_path, audio_path) in enumerate(specifications):
        fields, rows, grouped = metadata((original / meta_path).read_text())
        records = []
        for filename, labels in sorted(grouped.items()):
            path = original / audio_path / filename
            if not path.is_file() or filename in selected_training:
                continue
            if name != 'validation' and video_key(filename) in reserved_videos:
                continue
            if set(labels) - set(LABELS):
                raise ValueError(f'Unknown labels: {labels}')
            records.append(dict(filename=filename, labels=sorted(labels), source=str(path)))
        selected = select(records, args.per_source, args.minimum_per_class, args.seed+index)
        if name == 'validation':
            reserved_videos.update(video_key(r['filename']) for r in selected)
        else:
            selected_training.update(r['filename'] for r in selected)
        for record in selected:
            dest = target_data / audio_path / record['filename']
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(record['source'], dest)
            selected_paths.append(dest)
        write_metadata(target_data / meta_path, fields, rows, selected)
        reports[name] = dict(clips=len(selected), class_positives=dict(Counter(
            label for r in selected for label in r['labels'])),
            multilabel_clips=sum(len(r['labels'])>1 for r in selected),
            filenames=[r['filename'] for r in selected])
    # Read only selected synthetic members; never expand the full archive.
    with zipfile.ZipFile(original / 'downloads/dcase_synth.zip') as archive:
        meta_path = 'dcase_synth/metadata/train/synthetic21_train/soundscapes.tsv'
        audio_path = 'dcase_synth/audio/train/synthetic21_train/soundscapes'
        fields, rows, grouped = metadata(archive.read(meta_path).decode())
        members = set(archive.namelist())
        records = [dict(filename=filename, labels=sorted(labels), member=f'{audio_path}/{filename}')
                   for filename, labels in sorted(grouped.items())
                   if f'{audio_path}/{filename}' in members and filename not in selected_training]
        selected = select(records, args.per_source, args.minimum_per_class, args.seed+3)
        for record in selected:
            dest = target_data / record['member']
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(record['member']) as source, dest.open('wb') as output:
                shutil.copyfileobj(source, output)
            selected_paths.append(dest)
        write_metadata(target_data / meta_path, fields, rows, selected)
        reports['synthetic'] = dict(clips=len(selected), class_positives=dict(Counter(
            label for r in selected for label in r['labels'])),
            multilabel_clips=sum(len(r['labels'])>1 for r in selected),
            filenames=[r['filename'] for r in selected])
    # Preserve original Git history, current branch, and every uncommitted source
    # file, but never copy Mac environments, feature caches, or local experiments.
    def ignored(directory, names):
        return [name for name in names if name in ('outputs', '__pycache__', '.DS_Store', 'data', 'feature_cache')
                or name.startswith('.venv') or name.endswith('.pyc')]
    shutil.copytree(PROJECT, root / PROJECT.name, ignore=ignored)
    for folder in ['technical-reports', 'archive', 'scripts']:
        if (WORKSPACE / folder).exists():
            shutil.copytree(WORKSPACE / folder, root / folder, ignore=ignored)
    shutil.copy2(WORKSPACE / '.gitignore', root / '.gitignore')
    git = lambda *command: subprocess.check_output(['git', '-C', str(PROJECT), *command], text=True).strip()
    summary = dict(seed=args.seed, minimum_per_class=args.minimum_per_class,
                   purpose='Class-covering pilot subset, not a full-data benchmark', sources=reports,
                   audio_bytes=sum(p.stat().st_size for p in selected_paths),
                   git_branch=git('branch', '--show-current'), git_head=git('rev-parse', 'HEAD'),
                   uncommitted_status=git('status', '--short'),
                   omitted=['Mac virtual environments', 'experiment outputs and caches',
                            'full dataset archives', 'unlabeled audio', 'outer workspace .git'])
    (root / 'TRANSFER_MANIFEST.json').write_text(json.dumps(summary, indent=2))
    instructions = PROJECT / 'deployment/SOUNDS_SETUP.txt'
    shutil.copy2(instructions, root / 'SOUNDS_SETUP.txt')
    files = sorted(p for p in root.rglob('*') if p.is_file())
    with (root / 'SHA256SUMS').open('w') as output:
        for path in files:
            output.write(f'{digest(path)}  {path.relative_to(root).as_posix()}\n')
    archive_path = args.output_dir / 'WeakLabelling-sounds.tar.gz'
    with tarfile.open(archive_path, 'w:gz', compresslevel=3) as output:
        output.add(root, arcname='WeakLabelling')
    (args.output_dir / 'WeakLabelling-sounds.tar.gz.sha256').write_text(
        f'{digest(archive_path)}  {archive_path.name}\n')
    print(json.dumps(dict(archive=str(archive_path), archive_bytes=archive_path.stat().st_size,
                         audio_bytes=summary['audio_bytes'], sources=reports), indent=2))


if __name__ == '__main__':
    main()
