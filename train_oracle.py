"""Train a binary event oracle on isolated sources or labelled full recordings."""
import argparse
import json
import math
from pathlib import Path
import sys

from event_oracle.data import prepare_dataset, prepare_recording_dataset
from event_detector.hparams import labels as LABELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--soundbank', type=Path,
                        help='Class-folder foreground root; optionally augments full-recording training')
    parser.add_argument('--audio-dir', type=Path, help='Full-recording training audio')
    parser.add_argument('--metadata', type=Path, help='Weak or strong TSV; strong labels are reduced to clip presence')
    parser.add_argument('--validation-audio-dir', type=Path)
    parser.add_argument('--validation-metadata', type=Path)
    parser.add_argument('--initialize-from', type=Path,
                        help='Fine-tune an existing binary oracle; preserves its architecture and normalization')
    parser.add_argument('--resume', type=Path, help='Resume a run from its last completed epoch, including optimizer state')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--target-class', choices=LABELS,
                        help='Train one independent binary oracle: this class versus all others')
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
    supplied = {token.split('=', 1)[0] for token in sys.argv[1:] if token.startswith('--')}
    if args.resume:
        allowed = {'--resume', '--epochs', '--patience', '--feature-cache-dir', '--validation-batch-size'}
        if supplied - allowed:
            parser.error('With --resume, only --epochs, --patience, --feature-cache-dir and '
                         '--validation-batch-size may be overridden; all other settings come from the saved run')
        run = args.resume.resolve()
        if run.name == 'model' and (run.parent / 'oracle.json').is_file():
            run = run.parent
        if not (run / 'model/last.keras').is_file():
            parser.error('No model/last.keras resume checkpoint in this run. Earlier oracle trainers '
                         'did not save optimizer state; best.keras alone cannot provide exact resume.')
        try:
            saved = json.loads((run / 'model/config.json').read_text())
            if saved.get('objective') != 'binary_one_vs_all' or saved.get('labels') != [saved.get('target_class')]:
                raise ValueError('Resume requires a binary one-vs-all oracle run')
            path_fields = {'soundbank', 'audio_dir', 'metadata', 'validation_audio_dir',
                           'validation_metadata', 'initialize_from', 'feature_cache_dir'}
            for name, value in saved.items():
                if (hasattr(args, name) and name not in {'resume', 'output_dir'}
                        and '--'+name.replace('_', '-') not in supplied):
                    setattr(args, name, Path(value) if name in path_fields and value is not None else value)
            args.output_dir = args.resume = run
            split = json.loads((run / 'data/split_manifest.json').read_text())
            if split['labels'] != [args.target_class]:
                raise ValueError('Saved data and model target classes differ')
            missing = [r['path'] for name in ('train', 'validation') for r in split[name]
                       if not Path(r['path']).is_file()]
            if missing:
                raise ValueError(f'{len(missing)} saved audio files are missing; first: {missing[0]}')
        except (ValueError, KeyError, OSError) as error:
            parser.error(str(error))
    elif args.output_dir is None or args.target_class is None:
        parser.error('--output-dir and --target-class are required for a new run')
    if min(args.batch_size, args.validation_batch_size, args.epochs, args.patience) < 1:
        parser.error('Batch sizes, epochs and patience must be positive')
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or not 0 <= args.threshold <= 1:
        parser.error('Learning rate must be positive and threshold must lie in [0, 1]')
    recording_args = (args.audio_dir, args.metadata, args.validation_audio_dir, args.validation_metadata)
    if any(v is not None for v in recording_args) and not all(v is not None for v in recording_args):
        parser.error('Full-recording mode requires --audio-dir, --metadata, '
                     '--validation-audio-dir and --validation-metadata together')
    if not args.audio_dir and not args.soundbank:
        parser.error('Provide --soundbank or the full-recording training and validation paths')
    args.output_dir = args.output_dir.resolve()
    try:
        if args.initialize_from and not args.resume:
            args.initialize_from = args.initialize_from.resolve()
            definition = json.loads((args.initialize_from / 'oracle.json').read_text())
            if definition['labels'] != [args.target_class]:
                raise ValueError('Initialization requires a binary oracle for the same target class')
            initial_config = json.loads((args.initialize_from / definition['model_dir'] / 'config.json').read_text())
            for name in ('encoder', 'dimension', 'layers', 'heads', 'feedforward', 'dropout'):
                setattr(args, name, initial_config[name])
            print(f'Fine-tuning {args.initialize_from}; architecture and normalization are preserved.', flush=True)
        if args.resume:
            pass  # Reuse the saved split; never rescan or repartition on resume.
        elif args.audio_dir:
            split = prepare_recording_dataset(args.audio_dir, args.metadata, args.validation_audio_dir,
                args.validation_metadata, args.output_dir, args.target_class, args.soundbank, args.seed)
        else:
            split = prepare_dataset(args.soundbank, args.output_dir, args.validation_fraction,
                                    args.seed, target_class=args.target_class)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f'Oracle data: {len(split["train"])} training / {len(split["validation"])} validation '
          f'clips; mode={split["dataset_mode"]}; classes={split["labels"]}', flush=True)
    for name in ('train', 'validation'):
        positive = sum(args.target_class in r['labels'] for r in split[name])
        print(f'  {name}: positive={positive}, negative={len(split[name])-positive}; '
              f'missing={len(split.get("missing_"+name, []))}', flush=True)
    print(f'Dataset and source groups: {args.output_dir / "data/split_manifest.json"}', flush=True)
    if args.prepare_only:
        return
    from event_oracle.training import train_binary
    return train_binary(args, split)


if __name__ == '__main__':
    raise SystemExit(main())
