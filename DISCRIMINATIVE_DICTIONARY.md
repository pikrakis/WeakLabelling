# Strongly supervised dictionary classification

`train_discriminative_dictionary.py` is a separate experiment. It leaves
`train_sparse_coding.py` and its checkpoints unchanged. Use strongly annotated
training and validation TSVs (`filename`, `onset`, `offset`, `event_label`).
Weak and unlabelled recordings are not accepted as temporal supervision.

## Graph

The learned unit-norm dictionary has C consecutive event groups of P atoms,
followed by Q background atoms: M = CP + Q. These groups have fixed ownership;
the atom values are learned. The existing unrolled sparse graph infers signed
coefficients from audio alone and reconstructs with all groups. The optional
hard cap L applies across ALL groups together, per frame. There is no label mask
in either training inference or prediction.

For frame x, codes a and diagonal reconstruction weights W, let
r = x - stop_gradient(D_background a_background). Each foreground atom d has
probe response

    e_d = (dᵀ W r)² / max((dᵀ W d)(rᵀ W r), 1e-8).

Class evidence e_c is the mean of its atoms' responses. The event logit is
softplus(s_c) log(1 + 100 e_c) + b_c. Trainable calibration is per class; there
is no unrestricted dense classifier that can reassign atoms to other classes.
Probes are dense, independent of top-L selection. Consequently an atom that
would match an absent class's frame receives a penalty even if another atom
wins the sparse competition. These probes are weighted one-atom projection
scores, not a second converged sparse-code solve.

Background atoms may reconstruct ambient sound during events. The additional
Background classification target means **no annotated foreground event**.
Its logit is the log-odds of the product of foreground absence probabilities,
plus a learned bias. This is a no-event output, not a claim that ambient sound
vanishes during foreground events. Background reconstruction is detached only
in the probe branch, so it cannot learn to erase foreground evidence through
that branch; reconstruction still trains it normally.

Loss:

    weighted_MSE + lambda * mean_frame(sum_atom |a|)
      + classification_weight * BCE(events plus no-event)
      + discrimination_weight * mean_absent_class(e_c).

Each term averages valid frames per recording, then recordings. BCE also
averages classes. Unlike the reconstruction-only script, reconstruction here
uses mean squared error per frequency bin directly, to make its scale explicit.
Overlapping events are simultaneous positives. A class is penalized only where
its annotation is absent. When all event classes are present the absence loss
is zero. Padding contributes nothing. Dictionary gradients flow through both
unrolled reconstruction and dense probes. This encourages discrimination; it
does not mathematically guarantee that an atom cannot reconstruct another sound.
Strong annotation completeness matters: unannotated sounds are treated as absent.

## Local example

From `SED_with_MultiTaskVAE`:

```bash
.venv-clip/bin/python train_discriminative_dictionary.py \
  --audio-dir ../data/desed_2022/audio/train/strong_label_real \
  --metadata ../data/desed_2022/downloads/audioset_strong.tsv \
  --validation-audio-dir ../data/desed_2022/audio/validation \
  --validation-metadata ../data/desed_2022/metadata/validation/validation.tsv \
  --atoms-per-class 32 \
  --background-atoms 32 \
  --max-active-atoms 16 \
  --iterations 10 \
  --sparsity-weight 0 \
  --classification-weight 1 \
  --discrimination-weight 1 \
  --reconstruction-weighting power \
  --batch-size 20 \
  --learning-rate 0.001 \
  --epochs 250 \
  --patience 20 \
  --output-dir outputs/discriminative-dictionary-strong-001
```

This creates 352 atoms for the ten DESED events plus background. Source video
and path overlaps with validation are excluded; normalization uses training
only. Missing files are reported. This script currently requires a new output
directory and does not implement resume. Early stopping selects validation
total objective. `history.json` separates MSE, BCE, L1 and discrimination and
reports frame micro F1 at 0.5, including the no-event class. This is a diagnostic,
not an event-based SED score. No research training results are implied.

```bash
.venv-clip/bin/python predict_discriminative_dictionary.py \
  --run-dir outputs/discriminative-dictionary-strong-001 \
  --audio /path/to/recording.wav \
  --output /path/to/prediction.npz
```

Prediction needs no labels. The NPZ contains label order, frame times, frame
probabilities, clip maxima, signed codes and normalized reconstruction. A clip
background maximum means at least one frame has high no-event probability;
it does not mean the entire recording contains no event. Checkpoints include
all dictionary and calibration parameters. Optional coefficient refit has the
same constraints as reconstruction training: hard cap and lambda zero.

## Add synthetic strong recordings

Pass `--include-synthetic` to append synthetic strong data. Default paths are
`../data/desed_2022/dcase_synth/audio/train/synthetic21_train/soundscapes`
and `../data/desed_2022/dcase_synth/metadata/train/synthetic21_train/soundscapes.tsv`.
Override with `--synthetic-audio-dir` and `--synthetic-metadata` as needed.
The archive must be extracted first. Temporal labels are retained, real data
wins duplicates, and both sources exclude validation videos and paths.
Normalization is computed over the combined training set. `split.json` stores
source membership and inclusion/missing/overlap counts.
