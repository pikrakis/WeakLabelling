"""Run single-frame deletion episodes without ground-truth labels."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from frame_agent.experiment import load_agent, make_episode, episode_result
from frame_agent.learning import rollout


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--agent-dir', type=Path, required=True)
    p.add_argument('--audio', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--oracle-dir', type=Path, help='Relocate the same frozen oracle')
    p.add_argument('--feature-cache-dir', type=Path, default=Path(__file__).resolve().parent/'feature_cache')
    p.add_argument('--detection-threshold', type=float)
    p.add_argument('--stop-threshold', type=float)
    args = p.parse_args()
    config, episode_config, oracle, policy = load_agent(args.agent_dir, args.oracle_dir)
    if args.detection_threshold is not None:
        episode_config = replace(episode_config, detection_threshold=args.detection_threshold)
    stop_threshold = config['stop_threshold'] if args.stop_threshold is None else args.stop_threshold
    if not 0 <= stop_threshold <= 1:
        p.error('Stop threshold must lie in [0, 1]')
    results, scores = [], {}
    for path in args.audio:
        record = dict(path=str(path.resolve()))
        episode = make_episode(record, oracle, episode_config, args.feature_cache_dir, scores, training=False)
        rollout(episode, policy, oracle.mean, oracle.std, stop_threshold=stop_threshold)
        result = episode_result(episode)
        result['path'] = record['path']
        results.append(result)
        print(f'{path.name}: removals={episode.steps}; detected={result["detected_classes"]}', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(classes=oracle.labels, detection_threshold=episode_config.detection_threshold,
        decision='score strictly greater than threshold', predictions=results), indent=2)+'\n')


if __name__ == '__main__':
    main()
