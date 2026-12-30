"""Summarize logged frame-agent episodes, including completed records of a live epoch."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from frame_agent.metrics import aggregate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--split', choices=['train', 'validation'], default='validation')
    p.add_argument('--epoch', type=int, help='Defaults to the latest completed epoch, or the latest available log')
    p.add_argument('--show', type=int, default=5, help='Number of worst episodes to print')
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    if args.show < 0:
        p.error('--show must be nonnegative')
    config = json.loads((args.run_dir/'config.json').read_text())
    history_path = args.run_dir/'history.jsonl'
    history = [json.loads(s) for s in history_path.read_text().splitlines()] if history_path.exists() else []
    completed = {r['epoch'] for r in history}
    epoch = args.epoch
    if epoch is None:
        if completed:
            epoch = max(completed)
        else:
            logs = sorted((args.run_dir/'episodes').glob(f'{args.split}_epoch_*.jsonl'))
            if not logs:
                p.error('No episode logs are available')
            epoch = int(logs[-1].stem.rsplit('_', 1)[1])
    source = args.run_dir/'episodes'/f'{args.split}_epoch_{epoch:04d}.jsonl'
    rows = []
    with source.open() as stream:
        for line in stream:
            if line.endswith('\n'):
                rows.append(json.loads(line))
            # A partially written final record is not an evaluated episode yet.
    if not rows:
        p.error('No complete episodes in the selected log yet')
    summary = aggregate(rows, config['classes'])
    summary.update(epoch=epoch, split=args.split, committed_epoch=epoch in completed,
        improved_episodes=sum(r['reward'] > r['initial_reward'] for r in rows),
        worsened_episodes=sum(r['reward'] < r['initial_reward'] for r in rows),
        unchanged_episodes=sum(r['reward'] == r['initial_reward'] for r in rows),
        reward_counts={str(value): sum(r['reward'] == value for r in rows) for value in sorted({r['reward'] for r in rows})})
    terminal_estimates = [(r['reward'], t['value_estimate']) for r in rows for t in r['trace'] if 'value_estimate' in t]
    if terminal_estimates:
        summary['critic_return_mse'] = float(np.mean([(r-v)**2 for r, v in terminal_estimates]))
    output = args.output_dir or args.run_dir/'analysis'/f'{args.split}_epoch_{epoch:04d}'
    output.mkdir(parents=True, exist_ok=True)
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    fields = ['filename', 'path', 'reward', 'initial_reward', 'reward_change', 'tp', 'fp', 'fn',
              'removals', 'stop_reason', 'detected_classes']
    ranked = sorted(rows, key=lambda r: (r['reward']-r['initial_reward'], r['reward']))
    with (output/'episodes.tsv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        for r in ranked:
            writer.writerow(dict({k: r[k] for k in ('filename', 'path', 'reward', 'initial_reward', 'tp', 'fp', 'fn', 'removals')},
                reward_change=r['reward']-r['initial_reward'], stop_reason=r['trace'][-1]['reason'],
                detected_classes=','.join(r['detected_classes'])))
    print(f'{args.split} epoch {epoch}: {len(rows)} episodes; committed={epoch in completed}')
    print(f'Mean reward: {summary["initial_mean_reward"]:+.4f} -> {summary["mean_reward"]:+.4f}; '
          f'improved={summary["improved_episodes"]} worsened={summary["worsened_episodes"]} unchanged={summary["unchanged_episodes"]}')
    print(f'Mean removals={summary["mean_removals"]:.2f}; immediate STOP={summary["immediate_stop_fraction"]:.1%}; '
          f'forced STOP={summary["forced_stop_fraction"]:.1%}')
    print(f'Reward counts: {summary["reward_counts"]}')
    for label, values in summary['final_classes'].items():
        print(f'  {label}: TP={values["tp"]} FP={values["fp"]} FN={values["fn"]} F1={values["f1"]:.4f}')
    for r in ranked[:args.show]:
        print(f'  {r["filename"]}: reward {r["initial_reward"]:+d} -> {r["reward"]:+d}; removals={r["removals"]}')
    print(f'Analysis files: {output.resolve()}')


if __name__ == '__main__':
    main()
