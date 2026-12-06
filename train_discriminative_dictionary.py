"""Train class-owned audio dictionaries and frame classifiers using strong labels."""
import argparse
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from clip_classifier.cache import DEFAULT_FEATURE_CACHE
from clip_classifier.data import (LABELS, FEATURE_CONFIG, read_strong_manifest, recording_key,
                                  training_statistics, sed_batches)
from clip_classifier.discriminative_dictionary import build_discriminative_dictionary, supervised_objective


def merge_strong_sources(sources, validation):
    """Keep temporal annotations; reserve validation videos and deduplicate paths."""
    reserved = {recording_key(r) for r in validation}
    paths = {r['path'] for r in validation}
    seen, seen_paths, merged, reports = set(), set(), [], []
    for name, metadata, audio_dir in sources:
        if not Path(audio_dir).is_dir():
            raise ValueError(f'{name} audio directory is missing: {audio_dir}. Extract the dataset first.')
        records, missing = read_strong_manifest(metadata, audio_dir)
        report = dict(source=name, available=len(records), missing=len(missing),
                      included=0, validation_overlap=0, duplicates=0)
        for record in records:
            if recording_key(record) in reserved or record['path'] in paths:
                report['validation_overlap'] += 1
            elif record['filename'] in seen or record['path'] in seen_paths:
                report['duplicates'] += 1
            else:
                merged.append(dict(record, source=name))
                seen.add(record['filename']); seen_paths.add(record['path'])
                report['included'] += 1
        if not report['included']:
            raise ValueError(f'{name} contributes no usable training recordings: {report}')
        reports.append(report)
    return merged, reports


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('audio-dir', 'metadata', 'validation-audio-dir', 'validation-metadata', 'output-dir'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--include-synthetic', action='store_true')
    p.add_argument('--synthetic-audio-dir', type=Path, default=Path('../data/desed_2022/dcase_synth/audio/train/synthetic21_train/soundscapes'))
    p.add_argument('--synthetic-metadata', type=Path, default=Path('../data/desed_2022/dcase_synth/metadata/train/synthetic21_train/soundscapes.tsv'))
    p.add_argument('--feature-cache-dir', type=Path, default=DEFAULT_FEATURE_CACHE)
    for key, default in [('atoms-per-class',32), ('background-atoms',32), ('iterations',10),
                         ('batch-size',20), ('epochs',250), ('patience',20), ('seed',42)]:
        p.add_argument('--'+key, type=int, default=default)
    p.add_argument('--max-active-atoms', type=int, default=16)
    p.add_argument('--sparsity-weight', type=float, default=0.)
    p.add_argument('--learning-rate', type=float, default=.001)
    p.add_argument('--classification-weight', type=float, default=1.)
    p.add_argument('--discrimination-weight', type=float, default=1.)
    p.add_argument('--coefficient-refit', action='store_true')
    p.add_argument('--refit-ridge', type=float, default=1e-6)
    p.add_argument('--reconstruction-weighting', choices=['uniform','power'], default='power')
    p.add_argument('--power-weight-exponent', type=float, default=.5)
    p.add_argument('--min-reconstruction-weight', type=float, default=.01)
    a = p.parse_args(argv)
    for key in ('atoms_per_class','background_atoms','iterations','batch_size','epochs','patience'):
        if getattr(a,key) < 1: p.error(key+' must be positive')
    for key in ('classification_weight','discrimination_weight','sparsity_weight','learning_rate'):
        if not np.isfinite(getattr(a,key)) or getattr(a,key)<0: p.error(key+' must be finite and nonnegative')
    if a.learning_rate == 0: p.error('learning-rate must be positive')
    if a.output_dir.exists() and any(a.output_dir.iterdir()):
        p.error('Use a new empty output directory; this script does not resume runs')
    tf.keras.utils.set_random_seed(a.seed)
    val, missing_val = read_strong_manifest(a.validation_metadata,a.validation_audio_dir)
    sources = [('strong_real', a.metadata, a.audio_dir)]
    if a.include_synthetic:
        sources.append(('synthetic', a.synthetic_metadata, a.synthetic_audio_dir))
    try:
        train, source_reports = merge_strong_sources(sources, val)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    if not train or not val: p.error('Need nonempty disjoint strong training and validation sets')
    print(f'Strong supervision: {len(train)} train / {len(val)} validation; missing validation={len(missing_val)}',flush=True)
    for report in source_reports:
        print(f'Training source: {report}', flush=True)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    config.update(labels=list(LABELS)+['Background'], feature_config=FEATURE_CONFIG,
                  mode='discriminative-dictionary-v1', atom_order='class-major, then background')
    (a.output_dir/'config.json').write_text(json.dumps(config,indent=2))
    (a.output_dir/'split.json').write_text(json.dumps(dict(train=train,validation=val,source_reports=source_reports),indent=2))
    mean,std = training_statistics(train,a.feature_cache_dir)
    np.savez(a.output_dir/'normalization.npz',mean=mean,std=std)
    model = build_discriminative_dictionary(len(LABELS),a.atoms_per_class,a.background_atoms,
        iterations=a.iterations, max_active_atoms=a.max_active_atoms, sparsity_weight=a.sparsity_weight,
        coefficient_refit=a.coefficient_refit,refit_ridge=a.refit_ridge,
        reconstruction_weighting=a.reconstruction_weighting,weight_exponent=a.power_weight_exponent,
        weight_floor=a.min_reconstruction_weight,input_mean=mean.tolist(),input_std=std.tolist())
    graph = model.get_layer('classification').graph
    optimizer = tf.keras.optimizers.Adam(a.learning_rate,clipnorm=1.)
    @tf.function(reduce_retracing=True)
    def evaluate(x,y):
        return supervised_objective(x,y,model(x,training=False),graph,a.classification_weight,a.discrimination_weight)
    @tf.function(reduce_retracing=True)
    def step(x,y):
        with tf.GradientTape() as tape:
            metrics = supervised_objective(x,y,model(x,training=True),graph,a.classification_weight,a.discrimination_weight)
        gradients = tape.gradient(metrics['objective'],model.trainable_variables)
        optimizer.apply_gradients(zip(gradients,model.trainable_variables))
        return metrics
    best, stale, history = float('inf'),0,[]
    for epoch in range(1,a.epochs+1):
        result = {}
        for name,records,fn in [('train',train,step),('validation',val,evaluate)]:
            sums, count = {},0
            for x,y in sed_batches(records,a.feature_cache_dir,mean,std,a.batch_size,
                                    a.seed+epoch if name=='train' else None):
                values = fn(x,y); n=len(y); count+=n
                for k,v in values.items():
                    sums[k]=sums.get(k,0.)+float(v)*(1 if k in ('tp','fp','fn') else n)
            result[name]={k:v/count for k,v in sums.items() if k not in ('tp','fp','fn')}
            result[name]['frame_micro_f1']=2*sums['tp']/max(2*sums['tp']+sums['fp']+sums['fn'],1.)
        score=result['validation']['objective']
        if not np.isfinite(score): raise FloatingPointError('Nonfinite validation objective')
        improved=score<best
        if improved: best,stale=score,0; model.save(a.output_dir/'best.keras')
        else: stale+=1
        model.save(a.output_dir/'last.keras')
        history.append(dict(epoch=epoch,**result))
        (a.output_dir/'history.json').write_text(json.dumps(history,indent=2))
        print(f"Epoch {epoch}/{a.epochs}: validation objective={score:.6f}; weighted MSE={result['validation']['weighted_mse']:.6f}; frame micro F1={result['validation']['frame_micro_f1']:.4f}"+(' [NEW BEST]' if improved else ''),flush=True)
        if stale>=a.patience: break


if __name__=='__main__': main()
