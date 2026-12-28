"""Prepare a source-disjoint isolated soundbank and train its event oracle."""
import argparse
from pathlib import Path
import subprocess
import sys

from event_oracle.data import prepare_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--soundbank', type=Path, required=True,
                        help='Foreground root containing one subdirectory per event class')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--validation-fraction', type=float, default=.2)
    parser.add_argument('--encoder', choices=['bigru', 'transformer'], default='bigru')
    parser.add_argument('--dimension', type=int, default=128)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--heads', type=int, default=4)
    parser.add_argument('--feedforward', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=.1)
    parser.add_argument('--batch-size', type=int, default=20)
    parser.add_argument('--validation-batch-size', type=int, default=10)
    parser.add_argument('--class-weighting', choices=['none', 'balanced'], default='none')
    parser.add_argument('--learning-rate', type=float, default=.0001)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--threshold', type=float, default=.5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--feature-cache-dir', type=Path)
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    try:
        split = prepare_dataset(args.soundbank, args.output_dir, args.validation_fraction, args.seed)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f'Oracle data: {len(split["train"])} training / {len(split["validation"])} validation '
          f'isolated clips; classes={split["labels"]}', flush=True)
    print(f'Dataset and source groups: {args.output_dir / "data/split_manifest.json"}', flush=True)
    if args.prepare_only:
        return
    data = args.output_dir / 'data'
    command = [
        sys.executable, str(Path(__file__).with_name('train_clip_classifier.py')),
        '--audio-dir', str(data / 'audio'), '--metadata', str(data / 'train.tsv'),
        '--validation-audio-dir', str(data / 'audio'),
        '--validation-metadata', str(data / 'validation.tsv'),
        '--output-dir', str(args.output_dir / 'model'),
        '--batch-sampling', 'shuffle']
    for name in ('encoder', 'dimension', 'layers', 'heads', 'feedforward', 'dropout',
                 'batch_size', 'validation_batch_size', 'class_weighting', 'learning_rate',
                 'epochs', 'patience', 'threshold', 'seed'):
        command.extend(['--' + name.replace('_', '-'), str(getattr(args, name))])
    if args.feature_cache_dir:
        command.extend(['--feature-cache-dir', str(args.feature_cache_dir.resolve())])
    return subprocess.run(command).returncode


if __name__ == '__main__':
    raise SystemExit(main())
