"""Train a recording-level single-frame deletion agent with terminal TP-FP reward."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import tensorflow as tf

from clip_classifier.checkpoint import save_checkpoint, load_checkpoint
from clip_classifier.data import LABELS, FEATURE_CONFIG, read_manifest, recording_key
from event_oracle.model import EventOracle
from frame_agent.environment import EpisodeConfig
from frame_agent.policy import FramePolicy
from frame_agent.learning import rollout, update_episode
from frame_agent.experiment import oracle_fingerprint, make_episode, episode_result, aggregate, evaluate
from frame_agent.logging import EpisodeLog, short_episode


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--resume', type=Path)
    for name in ('oracle-dir', 'audio-dir', 'metadata', 'validation-audio-dir', 'validation-metadata', 'output-dir'):
        p.add_argument('--'+name, type=Path)
    p.add_argument('--feature-cache-dir', type=Path, default=Path(__file__).resolve().parent/'feature_cache')
    p.add_argument('--hidden-units', type=int, default=64)
    p.add_argument('--max-removals', type=int, default=0, help='Optional explicit cap; default 0 lets the agent choose STOP until the minimum remainder')
    p.add_argument('--min-remaining-frames', type=int, default=1)
    p.add_argument('--detection-threshold', type=float, help='Scores strictly above this threshold are reported; defaults to oracle setting')
    p.add_argument('--stop-threshold', type=float, default=.5,
                   help='Inference-only STOP threshold; training and validation sample STOP')
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--value-weight', type=float, default=.5)
    p.add_argument('--entropy-weight', type=float, default=.01)
    p.add_argument('--gradient-clip', type=float, default=1.)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--episodes-per-epoch', type=int, default=0)
    p.add_argument('--validation-limit', type=int, default=0)
    p.add_argument('--log-every-episodes', type=int, default=250, help='Console sample interval; zero disables episode summaries, not disk logs')
    p.add_argument('--trace-steps', type=int, default=2, help='Maximum removed frame indices shown in each console sample')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    supplied = {s.split('=')[0] for s in sys.argv[1:] if s.startswith('--')}
    if args.resume:
        allowed = {'--resume', '--epochs', '--patience', '--feature-cache-dir', '--log-every-episodes', '--trace-steps'}
        if supplied-allowed:
            p.error('Resume permits overrides only for epochs, patience, feature cache and console logging')
        args.resume = args.resume.resolve()
        if not (args.resume/'last.keras').is_file():
            p.error('No last.keras checkpoint in this frame-agent run')
        saved = json.loads((args.resume/'config.json').read_text())
        if saved.get('algorithm') != 'single_frame_terminal_tp_fp':
            p.error('Resume requires a single-frame episodic agent run')
        for name, value in saved.items():
            if hasattr(args, name) and name not in ('resume', 'output_dir') and '--'+name.replace('_', '-') not in supplied:
                setattr(args, name, Path(value) if name.endswith('_dir') or name.endswith('metadata') else value)
        args.output_dir = args.resume
    elif any(getattr(args, name) is None for name in
             ('oracle_dir', 'audio_dir', 'metadata', 'validation_audio_dir', 'validation_metadata', 'output_dir')):
        p.error('A new run requires oracle, training and validation paths and --output-dir')
    try:
        if min(args.epochs, args.patience) < 1 or min(args.episodes_per_epoch, args.validation_limit,
                args.log_every_episodes, args.trace_steps) < 0:
            raise ValueError('Epochs/patience must be positive; limits and console intervals nonnegative')
        if not all(math.isfinite(x) and x >= 0 for x in (args.value_weight, args.entropy_weight)):
            raise ValueError('Loss weights must be finite and nonnegative')
        if not all(math.isfinite(x) and x > 0 for x in (args.learning_rate, args.gradient_clip)):
            raise ValueError('Learning rate and gradient clip must be finite and positive')
        if not 0 <= args.stop_threshold <= 1:
            raise ValueError('Stop threshold must lie in [0, 1]')
        if args.hidden_units < 4 or args.hidden_units % 2:
            raise ValueError('Hidden units must be an even integer >= 4')
        if not args.resume and args.output_dir.exists() and any(args.output_dir.iterdir()):
            raise ValueError('New run output directory must be empty')
        if args.max_removals < 0 or args.min_remaining_frames < 1:
            raise ValueError('Invalid removal limits')
    except ValueError as error:
        p.error(str(error))
    return args


def main():
    args = arguments()
    tf.keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()
    oracle = EventOracle(args.oracle_dir)
    fingerprint = oracle_fingerprint(oracle)
    if args.detection_threshold is None:
        args.detection_threshold = oracle.decision_threshold
    episode_config = EpisodeConfig(args.max_removals, args.min_remaining_frames, args.detection_threshold)
    rng = np.random.default_rng(args.seed)
    if args.resume:
        config = json.loads((args.output_dir/'config.json').read_text())
        if fingerprint != config['oracle_fingerprint'] or config['features'] != FEATURE_CONFIG:
            raise ValueError('The frozen oracle or feature configuration has changed since this run')
        data = json.loads((args.output_dir/'data_manifest.json').read_text())
        train, validation = data['train'], data['validation']
        if any(not Path(r['path']).is_file() for r in train+validation):
            raise ValueError('Saved episode audio is missing')
        policy, state = load_checkpoint(args.output_dir)
        start, best, stale, history = state['completed_epochs'], state['best_validation_reward'], state['bad_epochs'], state['history']
        best_epoch = state['best_epoch']
        rng.bit_generator.state = state['numpy_rng_state']
        validation_changed = state.get('validation_action_selection') != 'sampled'
        print(f'Resuming after epoch {start}; optimizer updates={int(policy.optimizer.iterations.numpy())}; stale={stale}', flush=True)
    else:
        if any(c not in LABELS for c in oracle.labels):
            raise ValueError('Oracle classes must match project metadata labels')
        train, missing_train = read_manifest(args.metadata, args.audio_dir)
        validation, missing_validation = read_manifest(args.validation_metadata, args.validation_audio_dir)
        if not train or not validation:
            raise ValueError('Both splits require available recordings')
        if ({recording_key(r) for r in train} & {recording_key(r) for r in validation}
                or {str(Path(r['path']).resolve()) for r in train} & {str(Path(r['path']).resolve()) for r in validation}):
            raise ValueError('Training and validation recordings overlap')
        for r in train+validation:
            r['oracle_targets'] = [int(r['target'][LABELS.index(c)]) for c in oracle.labels]
        if args.validation_limit:
            validation = [validation[i] for i in np.random.default_rng(args.seed).permutation(len(validation))[:args.validation_limit]]
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir/'data_manifest.json').write_text(json.dumps(dict(train=train, validation=validation,
            missing_train=missing_train, missing_validation=missing_validation), indent=2))
        policy = FramePolicy(len(oracle.labels), args.hidden_units).initialize()
        policy.compile(optimizer=tf.keras.optimizers.Adam(args.learning_rate))
        policy.optimizer.build(policy.trainable_variables)
        start, best, best_epoch, stale, history = 0, -float('inf'), None, 0, []
        validation_changed = False
        config = {}
    config.update({k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()})
    config.update(algorithm='single_frame_terminal_tp_fp', version=1, classes=oracle.labels,
                  episode=asdict(episode_config), features=FEATURE_CONFIG, oracle_fingerprint=fingerprint,
                  checkpoint_selection='highest_mean_validation_terminal_reward',
                  validation_action_selection='sampled', validation_seed=args.seed)
    (args.output_dir/'config.json').write_text(json.dumps(config, indent=2))

    def checkpoint(completed):
        save_checkpoint(policy, args.output_dir, dict(completed_epochs=completed, best_validation_reward=best,
            best_epoch=best_epoch, bad_epochs=stale, history=history, numpy_rng_state=rng.bit_generator.state,
            target_epochs=args.epochs, patience=args.patience, validation_action_selection='sampled'))

    if not args.resume:
        checkpoint(0)
    scores = {}
    if validation_changed:
        print('Validation now samples STOP and frame selection. Re-evaluating the saved best checkpoint; '
              'resetting the old validation non-improvement counter.', flush=True)
        previous_best = best
        if (args.output_dir/'best.keras').is_file():
            best_policy = tf.keras.models.load_model(args.output_dir/'best.keras', compile=False)
            reassessed, _ = evaluate(validation, oracle, episode_config, best_policy,
                                      args.feature_cache_dir, scores, args.seed)
            best = reassessed['mean_reward']
            (args.output_dir/'best_metrics.json').write_text(json.dumps(dict(epoch=best_epoch, **reassessed), indent=2))
            (args.output_dir/'validation_reassessment.json').write_text(json.dumps(dict(
                previous_validation_rule='threshold', previous_best_reward=previous_best,
                best_epoch=best_epoch, metrics=reassessed), indent=2))
            print(f'  Saved best reward: {previous_best:+.4f} -> {best:+.4f} under sampled validation', flush=True)
            del best_policy
        stale = 0
        checkpoint(start)
    if start >= args.epochs or stale >= args.patience:
        print('Saved epoch target or early-stopping limit already reached; increase epochs or patience to continue.', flush=True)
        return
    print(f'Episodic frame agent: {len(train)} train / {len(validation)} validation recordings; '
          f'{len(oracle.labels)} classes; detection score > {args.detection_threshold:g}.', flush=True)
    print('Reward only at STOP: TP-FP. Full episode logs: '+str(args.output_dir/'episodes'), flush=True)
    for epoch in range(start+1, args.epochs+1):
        started = last_log = time.monotonic()
        indices = rng.permutation(len(train))
        if args.episodes_per_epoch:
            indices = indices[:args.episodes_per_epoch]
        results, losses = [], []
        print(f'Epoch {epoch}/{args.epochs} — training ({len(indices)} episodes)', flush=True)
        logger = EpisodeLog(args.output_dir, 'train', epoch)
        try:
            for i, index in enumerate(indices, 1):
                record = train[index]
                episode = make_episode(record, oracle, episode_config, args.feature_cache_dir, scores)

                def progress(transition):
                    nonlocal last_log
                    if time.monotonic()-last_log >= 30:
                        print(f'  Episode {i}/{len(indices)} | removals={episode.steps} | elapsed {time.monotonic()-started:.0f}s', flush=True)
                        last_log = time.monotonic()

                decisions = rollout(episode, policy, oracle.mean, oracle.std, rng, args.stop_threshold, progress)
                loss = update_episode(policy, decisions, oracle.mean, oracle.std,
                                       args.value_weight, args.entropy_weight, args.gradient_clip)
                result = episode_result(episode)
                result.update(filename=record['filename'], path=record['path'])
                logger.write(result, i, losses=loss, optimizer_updates=int(policy.optimizer.iterations.numpy()))
                results.append(result)
                losses.append(loss)
                if args.log_every_episodes and (i == 1 or i % args.log_every_episodes == 0):
                    short_episode(result, i, len(indices), oracle.labels, args.trace_steps)
        finally:
            logger.close()
        training = aggregate(results, oracle.labels)
        mean_losses = {k: float(np.mean([v[k] for v in losses])) for k in losses[0]}
        training_seconds = time.monotonic()-started
        print(f'  Train reward={training["mean_reward"]:+.4f}; actor={mean_losses["actor_loss"]:.4f}; '
              f'weighted critic={args.value_weight*mean_losses["critic_loss"]:.4f}; '
              f'entropy contribution={-args.entropy_weight*mean_losses["entropy"]:.4f}', flush=True)
        print(f'Epoch {epoch}/{args.epochs} — validation ({len(validation)} episodes; sampled actions)', flush=True)
        validation_started = time.monotonic()
        logger = EpisodeLog(args.output_dir, 'validation', epoch)
        try:
            metrics, _ = evaluate(validation, oracle, episode_config, policy, args.feature_cache_dir, scores,
                                  args.seed, logger, args.log_every_episodes, args.trace_steps)
        finally:
            logger.close()
        improved = metrics['mean_reward'] > best
        if improved:
            best, best_epoch, stale = metrics['mean_reward'], epoch, 0
            policy.save(args.output_dir/'best.keras')
            (args.output_dir/'best_metrics.json').write_text(json.dumps(dict(epoch=epoch, **metrics), indent=2))
        else:
            stale += 1
        row = dict(epoch=epoch, train=training, validation=metrics, losses=mean_losses, new_best=improved,
                   best_epoch=best_epoch, best_reward=best, training_seconds=training_seconds,
                   validation_seconds=time.monotonic()-validation_started)
        history.append(row)
        checkpoint(epoch)
        (args.output_dir/'history.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in history))
        print(f'  Validation reward={metrics["mean_reward"]:+.4f} (initial {metrics["initial_mean_reward"]:+.4f}); '
              f'TP={metrics["final_tp"]} FP={metrics["final_fp"]} FN={metrics["final_fn"]}; '
              f'mean removals={metrics["mean_removals"]:.2f}; immediate STOP={metrics["immediate_stop_fraction"]:.1%}; '
              f'forced STOP={metrics["forced_stop_fraction"]:.1%}', flush=True)
        print(f'  Micro-F1 {metrics["initial_micro_f1"]:.4f} -> {metrics["final_micro_f1"]:.4f}; '
              f'macro-F1 {metrics["initial_macro_f1"]:.4f} -> {metrics["final_macro_f1"]:.4f}; '
              f'train={training_seconds:.1f}s validation={row["validation_seconds"]:.1f}s; '
              f'best epoch={best_epoch} reward={best:+.4f}'+(' [NEW BEST]' if improved else ''), flush=True)
        if stale >= args.patience:
            print('Early stopping.', flush=True)
            break


if __name__ == '__main__':
    main()
