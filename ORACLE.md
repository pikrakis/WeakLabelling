# Isolated-event oracle

The oracle is a variable-length clip classifier trained on isolated foreground
recordings. Each run trains one independent binary model for a selected target
class: one encoder and one sigmoid output, with no trainable parameters shared
with other class oracles. All recordings containing the target are positives;
all other recordings are negatives, including non-target soundbank classes. The default encoder is a two-layer BiGRU with
attention pooling. A Transformer encoder is also available.

## Train

Run from `SED_with_MultiTaskVAE`, with a locally accessible foreground bank.

```bash
.venv-clip/bin/python train_oracle.py \
  --soundbank /path/to/fg_tgt_ntgt \
  --output-dir outputs/isolated-event-oracle-dog-001 \
  --target-class Dog \
  --encoder bigru \
  --dimension 128 \
  --layers 2 \
  --dropout 0.1 \
  --validation-fraction 0.2 \
  --class-weighting none \
  --batch-size 20 \
  --validation-batch-size 10 \
  --learning-rate 0.0001 \
  --epochs 100 \
  --patience 10 \
  --threshold 0.5 \
  --seed 42
```

The foreground directory contains class subdirectories such as `Dog` and
`Speech`. Folders outside the ten project classes supply negative examples.
References to the same physical file are merged, combining their target labels.
Files sharing a numeric Freesound ID are assigned to the same split, including
segmented excerpts and onset/offset variants. Other files are grouped by resolved
source path. The selected target has positives and negatives in both splits. A recording
with multiple labels is positive whenever its labels include the target.

Preparation creates an audio view using symbolic links, two TSV manifests,
and a source-group manifest under `data/` in the output directory. Model files,
normalization, metrics, and checkpoints are stored under `model/`.
Use `--prepare-only` to prepare the split without starting training.

The modular binary training loop is in `event_oracle/training.py`. It uses
binary cross entropy and shuffled batches. `--class-weighting balanced` gives
positive and negative examples inverse-frequency weights computed on training
data. Checkpoint selection uses unweighted validation BCE. Each target run
requires its own output directory. Resume is not currently supported by this
entry point; existing multi-output checkpoints remain loadable for inference.

## Query

```python
import numpy as np
from event_oracle.model import EventOracle

oracle = EventOracle("outputs/isolated-event-oracle-dog-001")
probabilities = oracle.predict_audio(["bark.wav", "longer_bark.wav"])
print(oracle.labels)
print(probabilities)  # sequences x 1 (target probability)

# Input is unnormalized log-mel power in dB, shaped (frames, 128).
# The oracle applies its saved training normalization and masks batch padding.
dog_probability = oracle.score_class(log_mel, "Dog")[0]

# Variable-length batches and concatenated sequences use the same interface.
scores = oracle.predict_features([log_mel_a, log_mel_b])
remaining = np.concatenate([log_mel[:start], log_mel[end:]], axis=0)
remaining_probability = oracle.score_class(remaining, "Dog")[0]
```

Sequences must contain at least one frame. Labels are exposed in
`oracle.labels` order. Queries return continuous probabilities. The best
checkpoint is loaded with frozen weights.

## Modules

- `event_oracle/data.py` handles soundbank scanning, grouping, and manifests.
- `event_oracle/model.py` provides the frozen oracle interface.
- `train_oracle.py` provides preparation and training arguments.
- `event_oracle/training.py` trains and validates the independent binary model.

## Inspect false positives and false negatives

```bash
.venv-clip/bin/python inspect_oracle_errors.py \
  --oracle-dir outputs/isolated-oracle-dog-ova-001 \
  --split validation \
  --batch-size 10
```

This evaluates the saved best checkpoint. The target class and threshold default
to the saved run settings. Use `--threshold` to override the threshold, or
`--split train` for training errors. Older multi-output runs require
`--target-class Dog`. Features are cached; training normalization is reused.
Missing sources cause an error instead of silently changing the evaluation set.

Results go to `<oracle-dir>/inspection/<split>/` or `--output-dir`:

- `false_positives.tsv`: negative clips predicted as Dog, highest scores first.
- `false_negatives.tsv`: Dog clips missed, lowest scores first.
- `false_positives.txt` and `false_negatives.txt`: original absolute audio paths,
  one per line, in the same order as the corresponding TSV.
- `predictions.tsv`: all predictions with TP/FP/FN/TN outcomes.
- `summary.json`: counts, precision, recall, F1, threshold and checkpoint.

TSVs include original and prepared filenames, source paths/groups, binary labels,
predictions and probabilities. Errors are relative to the soundbank labels.
Repeated inspections in the same output directory replace the previous reports.
