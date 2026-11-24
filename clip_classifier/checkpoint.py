"""Atomic epoch checkpoints: model, optimizer, RNG state, and reporting artifacts."""
import json
import os
from pathlib import Path
import uuid
import zipfile

import tensorflow as tf

ARTIFACTS = ('best.keras', 'best_metrics.json', 'validation_predictions.npz')


def save_checkpoint(model, run_dir, state):
    run_dir = Path(run_dir)
    temporary = run_dir / f'.last-{uuid.uuid4().hex}.keras'
    state = dict(state, random_states=[v.numpy().tolist() for v in model.non_trainable_variables])
    try:
        model.save(temporary)
        with zipfile.ZipFile(temporary, 'a') as archive:
            archive.writestr('training_state.json', json.dumps(state))
            for filename in ARTIFACTS:
                path = run_dir / filename
                if path.exists():
                    archive.write(path, f'training_artifacts/{filename}')
        os.replace(temporary, run_dir / 'last.keras')
    finally:
        if temporary.exists():
            temporary.unlink()


def load_checkpoint(run_dir):
    run_dir = Path(run_dir)
    path = run_dir / 'last.keras'
    with zipfile.ZipFile(path) as archive:
        state = json.loads(archive.read('training_state.json'))
        artifacts = {filename: archive.read(f'training_artifacts/{filename}')
                     for filename in ARTIFACTS if f'training_artifacts/{filename}' in archive.namelist()}
    model = tf.keras.models.load_model(path)
    if model.optimizer is None:
        raise ValueError('Resume checkpoint has no optimizer')
    variables = model.non_trainable_variables
    if len(variables) != len(state['random_states']):
        raise ValueError('Checkpoint random-state structure does not match model')
    for variable, value in zip(variables, state['random_states']):
        variable.assign(value)
    # The checkpoint, not an interrupted epoch's reporting files, is authoritative.
    for filename, contents in artifacts.items():
        (run_dir / filename).write_bytes(contents)
    (run_dir / 'history.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in state['history']))
    return model, state
