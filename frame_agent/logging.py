"""Full JSONL trajectories and deliberately brief console observations."""
import json
from pathlib import Path


class EpisodeLog:
    def __init__(self, directory, split, epoch):
        path = Path(directory)/'episodes'/f'{split}_epoch_{epoch:04d}.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        # An interrupted epoch is replayed, replacing that epoch's partial log.
        self.stream = path.open('w')
        self.split, self.epoch = split, epoch

    def write(self, result, index, **extra):
        self.stream.write(json.dumps(dict(result, epoch=self.epoch, split=self.split,
                                         episode=index, **extra))+'\n')
        self.stream.flush()

    def close(self):
        self.stream.close()


def short_episode(result, index, total, labels, trace_steps=2):
    classes = ','.join(result['detected_classes']) or 'none'
    removed = [str(t['original_frame_index']) for t in result['trace'] if t['action'] == 'remove']
    shown = ','.join(removed[:trace_steps]) if trace_steps else ''
    if len(removed) > trace_steps:
        shown = shown+',...' if shown else '...'
    top = sorted(range(len(labels)), key=lambda i: -result['probabilities'][i])[:2]
    scores = ', '.join(f'{labels[i]}:{result["initial_probabilities"][i]:.2f}->{result["probabilities"][i]:.2f}' for i in top)
    print(f'  Episode {index}/{total} | {result["filename"]} | removals={result["removals"]} '
          f'[{shown}] | STOP={result["trace"][-1]["reason"]} | '
          f'TP={result["tp"]} FP={result["fp"]} FN={result["fn"]} | '
          f'reward={result["reward"]:+d} (initial {result["initial_reward"]:+d}) | detected={classes} | {scores}', flush=True)
