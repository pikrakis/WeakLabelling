"""Export frame probabilities, clip maxima, reconstruction and codes for one WAV."""
import argparse
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from clip_classifier.data import extract_features, FEATURE_CONFIG
from clip_classifier.cache import DEFAULT_FEATURE_CACHE
import clip_classifier.discriminative_dictionary  # Register serialized layers.


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--audio',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',choices=['best','last'],default='best')
    p.add_argument('--feature-cache-dir',type=Path,default=DEFAULT_FEATURE_CACHE)
    a=p.parse_args()
    if a.output.exists(): p.error('Output already exists')
    config=json.loads((a.run_dir/'config.json').read_text())
    if config.get('mode')!='discriminative-dictionary-v1' or config['feature_config']!=FEATURE_CONFIG:
        p.error('Incompatible run configuration')
    with np.load(a.run_dir/'normalization.npz') as stats: mean,std=stats['mean'],stats['std']
    x=(extract_features(a.audio,a.feature_cache_dir)-mean)/std
    model=tf.keras.models.load_model(a.run_dir/(a.checkpoint+'.keras'),compile=False)
    values=model(dict(features=x[None],valid_frames=np.ones((1,len(x)),bool)),training=False)
    probabilities=tf.sigmoid(values['logits'])[0].numpy()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output,frame_probabilities=probabilities,clip_probabilities=probabilities.max(axis=0),
        labels=np.array(config['labels']),codes=values['codes'][0].numpy(),
        reconstruction=values['reconstruction'][0].numpy(),
        frame_times=np.arange(len(x))*FEATURE_CONFIG['hop_length']/FEATURE_CONFIG['sample_rate'])
    print(a.output)


if __name__=='__main__': main()
