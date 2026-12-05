# Unrolled sparse coding for feature reconstruction

`train_sparse_coding.py` is an independent reconstruction experiment. It learns
dictionary atoms and infers signed, observation-dependent sparse coefficients.
There is no classifier, class embedding, attention query, or top-k query selector.
Audio labels are ignored. It reuses the existing 128-bin log-mel extraction,
shared feature cache, training-only normalization, and checkpoint utilities.
The target is normalized log-mel **features**, not a waveform or source-separated
audio. Unlike input-power attention pooling, this is a feature-space inverse
problem and the reconstruction error is measured directly in normalized log space.

## Computation graph

For each recording, write the normalized feature sequence as X of shape [F,T].
The learned dictionary D has shape [F,M], with unit-normalized columns. In code,
X is batched as [B,T,F], and coefficients A are [B,T,M]. The mathematical graph is:

```text
A_0 = 0
for l = 0,...,L-1:
    residual = X - D A_l
    candidate = A_l + eta_l D^T residual
    A_(l+1) = shrink(candidate, eta_l lambda)
X_hat = D A_L
```

The same dictionary is used in every inference layer and the decoder. Backprop
updates atoms through **both** reconstruction and inference. Codes are computed
activations, not a trainable matrix stored per recording. Raw atom parameters
are normalized inside the graph; scaling a dictionary cannot defeat the penalty.
Small numerical safeguards cover zero norms.

By default, eta = 1 / ||D||_2^2, computed using the largest singular value. This
keeps fixed-dictionary ISTA steps within the usual stable bound. All iterations
and the step-bound calculation remain in the differentiation graph. A finite
number of layers approximates sparse inference; it does not guarantee reaching
the optimum, nor does training guarantee a globally optimal dictionary.

`--learn-inference` additionally learns a sigmoid-bounded step fraction in (0,1)
and positive softplus threshold multiplier for each layer. These start at 0.95
and 1, respectively. Learned thresholds need not match the minimizer of the fixed
lambda objective, so the fixed-ISTA monotonicity interpretation no longer applies
to that learned inference network. The dictionary is always learned, with or
without this flag.

## Two sparsity structures

* `--sparsity-structure element` (default): signed soft thresholding
  S_tau(a) = sign(a) max(|a|-tau,0), using ReLUs in the graph. The penalty is
  sum over entries of |A|. Each frame can use a different subset of atoms.
* `--sparsity-structure atom`: group shrinkage of each atom's coefficient row
  across valid frames: A[m,:] = B[m,:] max(1-tau/||B[m,:]||_2,0).
  The penalty is sum_m ||A[m,:]||_2. This promotes a small set of atom rows for
  the recording as a whole; the chosen rows can differ between recordings.

Both yield exact zero activations at thresholded entries/groups. Lambda controls
sparsity; these shrinkage options alone do not set a fixed atom count. Group selection
does not require every coefficient in a selected row to be nonzero. Signed codes
are neither nonnegative nor constrained to sum to one.

## Hard limit of L atoms per frame

Use `--sparsity-structure element --max-active-atoms L`, where `1 <= L <= atoms`.
After every residual update and soft threshold, the graph keeps only the L
largest-magnitude coefficients **independently for each frame**, setting the
others exactly to zero. Thus every intermediate and final frame code has at
most L participating atoms. Frames may use different subsets, and zero/small
responses may give fewer than L nonzeros. Atoms remain learned and shared.

In mathematical notation the update is

```text
A_(l+1) = H_L( S_(eta_l lambda)( A_l + eta_l D^T(X - D A_l) ) )
```

H_L retains the L largest magnitudes in each column of mathematical A [M,T].
With `--sparsity-weight 0`, soft thresholding is disabled and this becomes
iterative hard thresholding for cardinality-constrained reconstruction. Use
this if the hard budget itself should be the only sparsity constraint. A positive
lambda additionally shrinks the retained coefficients and adds the L1 penalty
to the objective. Zero sparsity weight is also supported as a dense reconstruction
baseline without a cap. With learned inference and zero lambda, only step
fractions are learned; unused threshold parameters are not created.

For example, modify the training command below to use:

```bash
--sparsity-structure element --max-active-atoms 16 --sparsity-weight 0
```

Use a new output directory to change this setting; resume restores the original
checkpoint's cap (or lack of a cap). The hard frame cap cannot be combined with
atom-group sparsity. Without `--max-active-atoms`, prior soft/group behavior is
unchanged and older checkpoints still load without a cap.

Gradients flow through the retained coefficient values and the learned dictionary,
not through the discrete top-L indices. Unlike the attention query selector,
this graph uses no straight-through selection estimator. Residuals are recomputed
at every layer, so previously inactive atoms can enter a later update. The
cardinality-constrained problem is nonconvex; no global-optimum guarantee is
implied by imposing the cap.

Logs now include `max/frame`, the maximum number of active coefficients over
all valid validation frames (not an average). The history stores both train and
validation maxima. With L=16 these must never exceed 16, although
`active atoms/clip` can still be 256 because different frames can use different
atoms. Reconstruction exports store the cap as `max_active_atoms` (-1 means no
cap), and actual coefficient nonzeros can be checked directly.

The per-clip training objective is

```text
(0.5 * sum_valid_frames,bins (X_hat-X)^2 + lambda * penalty(A)) / valid_frames
```

Training averages this over clips, so each clip has equal weight in the reported
objective. With uniform reconstruction weighting, `mse` is the mean squared error per bin, frame, and
clip. The group penalty grows like a row L2 norm rather than an entrywise sum;
its effective sparsity pressure therefore depends on clip duration. Compare
lambda settings within a structure rather than assuming equal lambda gives
equal sparsity across structures. Padded values are masked inside every layer
and excluded from all metrics and losses.

## Give quieter target bins less reconstruction weight

The opt-in energy-weighted mode is enabled with:

```bash
--reconstruction-weighting power \
--power-weight-exponent 0.5 \
--min-reconstruction-weight 0.01
```

Let b[t,f] = mean[f] + std[f] X[t,f] be the original target dB values,
and b_ref be the maximum valid target dB value in this recording. First compute

```text
r[t,f] = max(weight_floor, 10 ** (exponent * (b[t,f] - b_ref) / 10))
w[t,f] = r[t,f] / mean_valid_bins(r)
```

The weighted objective replaces squared error by `w * squared_error`. Weights
come from the input/target, not from the predicted reconstruction: the model
cannot downweight a bin by predicting a quieter value. Normalized input values
are first mapped back to dB, because per-frequency standardization obscures
absolute energy levels. The mean/std constants are embedded in the saved graph.

With exponent 0.5 and floor 0.01, targets 20 dB below the recording peak receive
one tenth of its raw weight; targets 40 dB below receive one hundredth. The floor
prevents quieter bins from being entirely ignored. Exponent 1 uses relative
linear-power weights; smaller positive exponents produce a milder preference.
Weights are normalized to mean one over valid bins of each clip, preserving the
overall objective scale and approximate sparsity-weight balance. This is a
**relative within-recording weighting**, not an absolute dB cutoff: an entirely
quiet recording still contributes as a recording, and a spectrally flat recording
has uniform weights. It is not a perceptual frequency/hearing model, nor does it
turn the target into a linear-power reconstruction problem. Errors are still in
normalized log-mel coordinates.

The sparse inference layers use the same weighting:

```text
A_(l+1) = shrink(A_l + eta_l D^T [W .* (X - D A_l)], eta_l lambda)
eta_l <= 1 / (||D||_2^2 * max_valid_bins(w))
```

Here W is the fixed target weight map, not a coefficient matrix. The bound is
computed separately per clip. The atom cap H_L still applies after shrinkage,
so `--max-active-atoms 16` continues to mean at most 16 atoms per frame. Both
loss and inference therefore correspond to the same weighted reconstruction
problem; weighting just the final loss would not do that.

History now records `weighted_mse` as well as `mse` (unweighted); epoch logs
label both explicitly. Validation objective/checkpoint selection uses the weighted
reconstruction energy plus any sparsity penalty. Exported NPZ files include
`reconstruction_weights` [T,F] and `reconstruction_weighting`. A weight floor of
1 makes the power mode equivalent to uniform weighting.

Start a new output directory to change weighting. Uniform remains the default,
and old checkpoints resume with their original objective and inference behavior.
Weighted and unweighted validation objectives should not be compared as if they
were the same metric.

## Improve coefficients after selecting their support

Add `--coefficient-refit` to a new training run with `--max-active-atoms L` and
`--sparsity-weight 0`. After the unrolled inference layers have selected a support
S for a frame, a final weighted least-squares correction improves its coefficient
values **without introducing any new participating atoms**:

```text
r = x - D_S a_S
delta = solve(D_S^T W D_S + rho I, D_S^T W r)
a_S_new = a_S + delta
```

W is the same diagonal target-energy weighting used in inference and loss. The
positive damping rho defaults to `--refit-ridge 0.000001`. It penalizes the size
of the correction, not the absolute coefficients. With small damping and a
well-conditioned support, the result approaches a direct weighted least-squares
fit on that support. This is a final refit, not a support-search replacement and
not a refit after every unrolled step.

For the exact correction, weighted squared error changes by
`-delta^T (D_S^T W D_S) delta - 2 rho ||delta||^2`, so it cannot increase.
The implementation additionally checks the weighted error and retains the old
values if a proposed refit fails to lower it beyond a small numerical tolerance.
Zero coefficients among the selected slots stay inactive; padded frames remain
zero. The at-most-L constraint still holds. A positive L1 penalty is rejected
with this option because lowering reconstruction error alone need not lower
the L1-regularized objective.

Solves use float64 on CPU, positive damping and chunks of 512 frames to control
evaluation memory and handle rank-deficient selected atoms. Training differentiates
through the correction, its inputs, and the dictionary. Support indices remain
discrete. The damping preserves a path through the original inferred values,
though that path can become weak as the damping approaches zero. Training with
this option may cost more time and memory than the original inference graph.

Old checkpoints load with refitting disabled. New checkpoints save the setting
and damping, and resume preserves them. To try the refit on an existing checkpoint
without changing its files, add `--coefficient-refit` to
`reconstruct_sparse_coding.py`. The export records the setting and damping.

`evaluate_sparse_coding.py` compares the original unrefitted inference with its
refit on **every recording and frame in the saved validation split**, using the
same frozen atoms and inferred support:

```bash
.venv-clip/bin/python evaluate_sparse_coding.py \
  --run-dir outputs/sparse-coding-weak-mac-L16-weighted-001 \
  --batch-size 4 \
  --output outputs/sparse-coding-weak-mac-L16-weighted-001/evaluation-refit.json
```

This does not retrain or overwrite checkpoints. It refuses to overwrite an
existing evaluation file. Both weighted and unweighted MSE and active-count
metrics are saved, along with clip/frame counts and evaluation settings.
It also verifies that refitting never activates an atom outside the original
support. Even for a checkpoint trained with refitting, the baseline branch in
this comparison explicitly disables refitting. Full-validation results must not
be inferred from earlier small-sample diagnostics.

## Train on the Mac's existing weak set

From the repository folder:

```bash
.venv-clip/bin/python train_sparse_coding.py \
  --audio-dir ../data/desed_2022/audio/train/weak \
  --metadata ../data/desed_2022/metadata/train/weak.tsv \
  --validation-audio-dir ../data/desed_2022/audio/validation \
  --validation-metadata ../data/desed_2022/metadata/validation/validation.tsv \
  --atoms 256 \
  --iterations 10 \
  --sparsity-weight 0.1 \
  --sparsity-structure element \
  --batch-size 20 \
  --learning-rate 0.001 \
  --epochs 100 \
  --patience 20 \
  --output-dir outputs/sparse-coding-weak-001
```

These are starting hyperparameters, not tuned recommendations. Use a new/empty
output directory. No research-data training is launched automatically. On sounds,
substitute that machine's `desed_2022_full` paths and, if desired, prefix the
command with `CUDA_VISIBLE_DEVICES=0`.

## Reuse other datasets or combine them

Repeat `--audio-dir` and `--metadata` in matching order to combine weak,
unlabeled, strong-real or synthetic sources. Their TSVs only need a `filename`
column; event labels and onset/offset annotations are not used. Repeated event
rows for the same file are deduplicated. For example, add:

```bash
--audio-dir ../data/desed_2022/audio/train/unlabel_in_domain \
--metadata ../data/desed_2022/metadata/train/unlabel_in_domain.tsv
```

Alternatively omit all metadata arguments to scan WAVs recursively in the
supplied directories. If mixing TSV-backed and scanned sources, supply
`--metadata -` for each scanned source to preserve the pairing. Validation
sources accept the same repeated-directory conventions. If no validation source
is supplied, the script makes a deterministic grouped holdout using
`--validation-fraction 0.2`. Segments from the same recognized source video stay
in one split. With explicit validation sources, matching training paths/source
videos are excluded. Missing files and exclusions are recorded in the split
manifest and counts are printed. Normalization uses training audio only.

## Outputs and resume

The run stores `config.json`, `split_manifest.json`, `normalization.npz`,
`history.jsonl`, `best_metrics.json`, `best.keras`, and `last.keras`.
`dictionary_last.npz` is a convenience snapshot of the last exported normalized
atoms [F,M] and normalization statistics; the Keras checkpoint is authoritative.
The best checkpoint and early stopping use **validation reconstruction plus
sparsity objective**; validation MSE and active coefficients per frame/atom rows
per clip are reported separately. An all-zero code is possible for excessive
lambda and should be diagnosed with these metrics.

```bash
.venv-clip/bin/python train_sparse_coding.py \
  --resume outputs/sparse-coding-weak-001 --epochs 200
```

Resume restores the dictionary, optional inference parameters, optimizer state,
split, statistics and epoch history. Only epochs, patience, and cache location
can be overridden. These checkpoints are independent of classifier and masked
pretraining checkpoints.

## Reconstruct and inspect one recording

```bash
.venv-clip/bin/python reconstruct_sparse_coding.py \
  --run-dir outputs/sparse-coding-weak-001 \
  --audio /absolute/path/to/recording.wav \
  --output outputs/sparse-coding-weak-001/example.npz
```

The NPZ contains normalized `original`/`reconstruction` [T,F], dB versions,
`coefficients` [T,M], normalized `atoms` [F,M], and normalization statistics.
`reconstruction = coefficients @ atoms.T` up to floating-point rounding.
Sparse codes can therefore be examined per observation without class labels.
Use `--checkpoint last` for the latest model instead of the best model.
