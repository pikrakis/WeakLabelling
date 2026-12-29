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
requires its own output directory. Exact epoch-boundary resume is supported
for checkpoints written by the current trainer; existing multi-output
checkpoints remain loadable for inference.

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

## Train or fine-tune on complete recordings

The oracle can also learn Dog presence in complete recordings containing mixtures.
This addresses the input-distribution difference between isolated source training
and the recordings used by the deletion agent. A class-folder soundbank is not
required in this mode.

```bash
CUDA_VISIBLE_DEVICES=0 .venv-clip/bin/python train_oracle.py \
  --target-class Dog \
  --initialize-from outputs/isolated-oracle-dog-ova-001 \
  --audio-dir ../data/desed_2022_full/audio/train/weak \
  --metadata ../data/desed_2022_full/metadata/train/weak.tsv \
  --validation-audio-dir ../data/desed_2022_full/audio/validation \
  --validation-metadata ../data/desed_2022_full/metadata/validation/validation.tsv \
  --class-weighting none \
  --batch-size 20 \
  --validation-batch-size 10 \
  --learning-rate 0.00001 \
  --epochs 100 \
  --patience 10 \
  --threshold 0.5 \
  --seed 42 \
  --output-dir outputs/oracle-dog-real-finetuned-001
```

All four audio/metadata paths are required together. Dog-labelled recordings are
positive, including recordings with other co-occurring labelled events. Other
recordings are negative. Strong TSVs are accepted when labels use the project's
class names; event intervals are reduced to recording-level presence. There is
no random cropping with inherited weak labels: a crop need not contain the event.

`--initialize-from` loads the existing binary oracle's best weights and preserves
its architecture and normalization, overriding architecture arguments. Training
uses a fresh optimizer and a separate output directory; the original oracle is
unchanged. Omit initialization to train a new binary model from scratch, using
training-only normalization and the usual architecture arguments.

`--class-weighting none` uses the observed training proportions. Balanced loss
weighting remains optional, but changes the relative costs of positive and
negative errors and can shift scores away from the natural class prior. The
full-recording mode does not imply a guarantee of calibrated probabilities.

If `--soundbank` is also supplied, all its isolated recordings are appended to
training; validation remains exclusively the explicit recording validation set.
The internal `--validation-fraction` is used only in soundbank-only mode.
Soundbank folder labels are still treated as ground truth, so broad categories
that contain unlabelled Dog sounds can still supply incorrect negatives when
this optional augmentation is enabled.

The preparation step stores binary targets, original recording labels and source
information in `data/split_manifest.json`. Training/validation overlap by physical
path or source group is rejected; real source groups use the existing YouTube ID
or filename grouping. Missing audio is counted and recorded. Both splits must
contain positive and negative examples. The existing error-inspection script
works with these runs without changes.

Before the first update the oracle is evaluated on the recording validation set.
That baseline is saved in `model/initial_validation.json` and its checkpoint is
retained in the new run until a lower unweighted validation BCE is obtained.
`model/best_metrics.json` identifies the selected epoch (zero denotes the
initial checkpoint). Precision, recall, F1, TP/FP/FN/TN counts and the Brier score
are saved per epoch. BCE selects the checkpoint because the deletion reward
uses continuous scores rather than only thresholded decisions.

This adapts the oracle to full recordings. It does not establish that the oracle
is reliable on every short removed block or concatenated remainder; those remain
different inputs from the complete recordings used for validation.

## Resume the same training run

```bash
CUDA_VISIBLE_DEVICES=0 .venv-clip/bin/python train_oracle.py \
  --resume outputs/oracle-dog-real-finetuned-001 \
  --epochs 150
```

`--epochs` is the total target, not the number of additional epochs. If 37 epochs
have completed, the next epoch is 38. Omitting it uses the saved target. The run
root or its `model/` subdirectory may be passed to `--resume`.

Every completed epoch writes an atomic `model/last.keras` containing the latest
model, Adam's iterations and moment estimates, random states (including dropout),
completed epoch count, best validation BCE, early-stopping counter and history.
Best model/metrics artifacts are embedded too, so resume recovers the committed
epoch if an interruption left partially updated reporting files. Resume starts
from this latest checkpoint, not `best.keras`. An interruption in the middle of
an epoch replays that epoch; mid-batch recovery is not implemented.

The saved split, normalization, class weights and model settings are reused.
No source rescan or new split is performed. History continues in the same output
directory. Only `--epochs`, `--patience`, `--feature-cache-dir` and
`--validation-batch-size` may be overridden on resume. The optimizer learning
rate is restored from its checkpoint. Inference still loads `best.keras`.

The early-stopping counter is preserved. If the run had already stopped because
it reached patience, a larger `--patience` is required to continue; the counter
is never silently reset. For example:

```bash
CUDA_VISIBLE_DEVICES=0 .venv-clip/bin/python train_oracle.py \
  --resume outputs/oracle-dog-real-finetuned-001 \
  --epochs 150 \
  --patience 20
```

Earlier versions of the separate oracle trainer saved only `best.keras`, without
Adam state or a latest-epoch checkpoint. Those runs cannot be resumed exactly:
their missing state cannot be reconstructed. The script reports this explicitly.
`--initialize-from` remains a separate fresh-optimizer fine-tuning operation.

## Multi-label oracle with normalized targets

The multi-label oracle trained by `train_clip_classifier.py` also supports
`--clip-loss softmax-kl --class-weighting none`. Present labels are normalized
to equal masses and compared with softmax scores using D_KL(target || prediction).
The oracle loader respects this saved setting. Sigmoid/BCE remains the default;
softmax mass expresses relative allocation across classes rather than independent
presence probabilities. This option belongs to the multi-label clip trainer,
not the separate one-output binary trainer.
