"""Run a trained deletion policy with its frozen oracle, without ground truth."""
import argparse
import json
from pathlib import Path

from clip_classifier.data import FEATURE_CONFIG, extract_features
from deletion_agent.environment import DeletionGame
from deletion_agent.experiment import load_agent, episode_result
from deletion_agent.learning import rollout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agent-dir', type=Path, required=True)
    parser.add_argument('--audio', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True, help='JSON results and frame-selection traces')
    parser.add_argument('--oracle-dir', type=Path, help='Override the saved oracle location after moving a run')
    parser.add_argument('--feature-cache-dir', type=Path,
                        default=Path(__file__).resolve().parent / 'feature_cache')
    parser.add_argument('--threshold', type=float)
    parser.add_argument('--stop-threshold', type=float)
    parser.add_argument('--classes', nargs='+', help='Classes to run (default: all classes learned by the agent)')
    args = parser.parse_args()
    try:
        config, game_config, oracle, policy = load_agent(args.agent_dir, args.oracle_dir)
        threshold = config['threshold'] if args.threshold is None else args.threshold
        stop_threshold = config['stop_threshold'] if args.stop_threshold is None else args.stop_threshold
        classes = config['classes'] if args.classes is None else args.classes
        if not classes or len(set(classes)) != len(classes) or any(c not in config['classes'] for c in classes):
            raise ValueError('Select distinct classes learned by this agent: '+', '.join(config['classes']))
        if not all(0 <= v <= 1 for v in (threshold, stop_threshold)):
            raise ValueError('Thresholds must lie in [0, 1]')
        missing = [str(p) for p in args.audio if not p.is_file()]
        if missing:
            raise ValueError('Missing audio: '+', '.join(missing))
    except (ValueError, OSError) as error:
        parser.error(str(error))
    results = []
    for path in args.audio:
        features = extract_features(path, args.feature_cache_dir)
        initial_scores = dict(zip(oracle.labels, map(float, oracle.predict_features(features)[0])))
        for target in classes:
            game = DeletionGame(features, oracle, target, game_config, label=None,
                initial_score=initial_scores[target], class_index=config['classes'].index(target))
            rollout(game, policy, oracle.mean, oracle.std, stop_threshold=stop_threshold)
            result = episode_result(game, threshold)
            result['path'] = str(path.resolve())
            results.append(result)
            print(f'{path.name} [{target}]: {game.initial_probability:.6f} -> {game.probability:.6f}; '
                  f'prediction={result["predicted_label"]}; deletions={game.steps}', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(target_class=classes[0] if len(classes) == 1 else None,
        classes=classes,
        threshold=threshold, stop_threshold=stop_threshold, features=FEATURE_CONFIG,
        frame_intervals='Half-open ranges in original log-mel frame indices; not waveform timestamps',
        predictions=results), indent=2)+'\n')


if __name__ == '__main__':
    main()
