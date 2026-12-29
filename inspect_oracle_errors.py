"""Export oracle false positives and false negatives from a saved data split."""
import argparse
import csv
import json
import math
from pathlib import Path


FIELDS = ['filename', 'manifest_filename', 'path', 'source_group', 'target_class',
          'true_label', 'predicted_label', 'probability', 'threshold', 'outcome']


def prediction_row(record, probability, target_class, threshold):
    probability = float(probability)
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError(f'Invalid probability for {record["path"]}: {probability}')
    truth = int(target_class in record['labels'])
    prediction = int(probability >= threshold)
    outcome = ('TP' if truth else 'FP') if prediction else ('FN' if truth else 'TN')
    return dict(filename=Path(record['path']).name, manifest_filename=record['filename'],
                path=record['path'], source_group=record['group'], target_class=target_class,
                true_label=truth, predicted_label=prediction, probability=probability,
                threshold=threshold, outcome=outcome)


def write_reports(rows, output_dir, metadata):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Highest-scoring false positives and lowest-scoring false negatives first.
    false_positives = sorted((r for r in rows if r['outcome'] == 'FP'),
                             key=lambda r: -r['probability'])
    false_negatives = sorted((r for r in rows if r['outcome'] == 'FN'),
                             key=lambda r: r['probability'])
    for name, selected in [('predictions', rows), ('false_positives', false_positives),
                           ('false_negatives', false_negatives)]:
        with (output_dir / f'{name}.tsv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter='\t')
            writer.writeheader()
            writer.writerows(selected)
        if name != 'predictions':
            (output_dir / f'{name}.txt').write_text(''.join(r['path']+'\n' for r in selected))
    counts = {name: sum(r['outcome'] == name for r in rows) for name in ('TP', 'FP', 'FN', 'TN')}
    tp, fp, fn = counts['TP'], counts['FP'], counts['FN']
    summary = dict(metadata, clips=len(rows), **counts,
                   precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1),
                   f1=2*tp/max(2*tp+fp+fn, 1))
    (output_dir / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--oracle-dir', type=Path, required=True,
                        help='Run directory containing oracle.json and data/split_manifest.json')
    parser.add_argument('--split', choices=['train', 'validation'], default='validation')
    parser.add_argument('--target-class', help='Defaults to the binary oracle target')
    parser.add_argument('--threshold', type=float, help='Defaults to the saved training threshold')
    parser.add_argument('--batch-size', type=int, default=10)
    parser.add_argument('--feature-cache-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    run = args.oracle_dir.resolve()
    definition = json.loads((run / 'oracle.json').read_text())
    model_dir = run / definition['model_dir']
    config = json.loads((model_dir / 'config.json').read_text())
    target = args.target_class or definition.get('target_class')
    if target is None and len(definition['labels']) == 1:
        target = definition['labels'][0]
    if target not in definition['labels']:
        parser.error('Select --target-class from: '+', '.join(definition['labels']))
    threshold = args.threshold if args.threshold is not None else config.get('threshold', .5)
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        parser.error('--threshold must be finite and lie in [0, 1]')
    manifest_path = run / 'data/split_manifest.json'
    records = json.loads(manifest_path.read_text())[args.split]
    if not records:
        parser.error('Selected split is empty')
    missing = [r['path'] for r in records if not Path(r['path']).is_file()]
    if missing:
        parser.error(f'{len(missing)} source files are missing; first: {missing[0]}')
    output = args.output_dir or run / 'inspection' / args.split
    cache = args.feature_cache_dir or Path(__file__).resolve().parent / 'feature_cache'
    from clip_classifier.data import extract_features
    from event_oracle.model import EventOracle
    oracle = EventOracle(run)
    rows = []
    print(f'Evaluating {len(records)} {args.split} clips for {target}; threshold={threshold}', flush=True)
    for start in range(0, len(records), args.batch_size):
        selected = records[start:start+args.batch_size]
        scores = oracle.score_class([extract_features(r['path'], cache) for r in selected], target)
        rows.extend(prediction_row(r, p, target, threshold) for r, p in zip(selected, scores))
        print(f'\rEvaluated {len(rows)}/{len(records)} clips', end='', flush=True)
    print(flush=True)
    summary = write_reports(rows, output, dict(oracle_dir=str(run),
        checkpoint=str(model_dir / 'best.keras'), manifest=str(manifest_path),
        split=args.split, target_class=target, threshold=threshold))
    print(f'TP={summary["TP"]} FP={summary["FP"]} FN={summary["FN"]} TN={summary["TN"]}')
    print(f'Precision={summary["precision"]:.4f} Recall={summary["recall"]:.4f} F1={summary["f1"]:.4f}')
    print(f'Reports: {output.resolve()}')


if __name__ == '__main__':
    main()
