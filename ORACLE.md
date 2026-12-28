# Isolated-event oracle

The oracle is a variable-length clip classifier trained on isolated foreground
recordings. Each target class has an independent sigmoid output, allowing a
one-vs-all query for any class. The default encoder is a two-layer BiGRU with
attention pooling. A Transformer encoder is also available.

## Train

Run from `SED_with_MultiTaskVAE`, with a locally accessible foreground bank.

```bash
.venv-clip/bin/python train_oracle.py \
  --soundbank /path/to/fg_tgt_ntgt \
  --output-dir outputs/isolated-event-oracle-001 \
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
source path. Every exposed class has positives and negatives in both splits.

Preparation creates an audio view using symbolic links, two TSV manifests,
and a source-group manifest under `data/` in the output directory. Model files,
normalization, metrics, and checkpoints are stored under `model/`.
Use `--prepare-only` to prepare the split without starting training.

The training entry point delegates to the existing clip classifier. Resume its
checkpoint using the existing training command.

```bash
.venv-clip/bin/python train_clip_classifier.py \
  --resume outputs/isolated-event-oracle-001/model
```

## Query

```python
import numpy as np
from event_oracle.model import EventOracle

oracle = EventOracle("outputs/isolated-event-oracle-001")
probabilities = oracle.predict_audio(["bark.wav", "longer_bark.wav"])
print(oracle.labels)
print(probabilities)  # sequences x exposed classes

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
- `train_clip_classifier.py` supplies the existing training implementation.
