# Clip classifier: Transformer or bidirectional GRU

This standalone experiment trains **clip-level multilabel classification only**.
It does not train the original detector, use unlabeled audio, reconstruct features,
sample Gaussian latents, or apply a KL penalty. The original VAE modules and their
weights remain independent.

## Encoder options

`--encoder transformer` is the default and uses the Transformer architecture
below. `--encoder bigru` instead uses an input linear projection followed by
`--layers` stacked bidirectional GRUs, then the same final normalization,
class-specific query pooling, and independent binary classifiers.

For BiGRU, `--dimension` is the concatenated output width and must be even:
the default dimension 128 means 64 GRU units in each direction. `--layers 2`
means two stacked bidirectional layers. Recurrent processing uses the valid-frame
mask; padded outputs are zeroed. There is no positional encoding, Transformer
self-attention, or feedforward block in the BiGRU encoder. `--heads` and
`--feedforward` apply only to the Transformer. `--dropout` configures the GRUs'
input dropout; recurrent dropout is zero. This is a plain stacked BiGRU option,
not a recreation of the original VAE residual encoder.

Both encoder types support `--queries-per-class`, the same BCE objective, and
the same batch-sampling/threshold options. The selected encoder is saved in the
run configuration and model; prediction restores it without another encoder flag.

For example, append `--encoder bigru --layers 2 --dimension 128` to the training
command below and use a new output directory for the comparison.

## Transformer architecture

Input is a variable-length sequence of 128 log-mel features per frame:

1. Linear projection to 128 dimensions and sinusoidal positional encoding.
2. Two non-causal, pre-normalized Transformer blocks, each with four attention
   heads, a 512-unit GELU feedforward layer, residual connections, and dropout 0.1.
3. Final layer normalization.
4. `--queries-per-class K` learned 128-dimensional attention queries per event
   class (default K=1). Each query independently scores valid time steps; its
   temporal softmax supplies a weighted feature average. The K summaries are
   concatenated by default, giving a K*128-dimensional vector per class.
   The optional score-summing mode and orthogonality penalty are described below.
5. One learned linear classifier per class maps that concatenated vector to a
   single logit, producing ten logits altogether. Training uses
   binary cross-entropy from logits; inference applies sigmoid independently.

Padding is excluded from Transformer keys and class attention pooling. Positional
encoding and Transformer outputs at padded positions are zeroed. Attention
weights can be exported as evidence weights, **not onset/offset predictions**.

## Shared sparse query dictionary

Append these options to a new clip-classifier training run:

```bash
--query-aggregation dictionary --query-dictionary-size 64 --queries-per-class 4
```

This learns a shared pool of M=64 query atoms and a recording-dependent selector.
Each atom independently attends over valid encoder frames and extracts an
encoder context z_m. A shared projection and class embeddings score these contexts:
`S[b,c,m] = bias[c,m] + e[c] dot tanh(z[b,m] R + beta) / sqrt(D)`.
The selector always uses encoder contexts, including when final contexts use
input mel power. For every recording, each class selects exactly K=4 distinct
atoms and combines their responses with positive coefficients summing to one.
Support and coefficients can change between recordings; atoms remain shared
across recordings and classes. The classifier receives one context vector per
class, rather than a concatenation. Selection occurs after each atom's temporal
softmax, not by combining query vectors or scores before temporal attention.

Both atoms and selection scores train jointly through classification. Forward
passes use hard top-K selection with softmax over selected scores. Backpropagation
uses a dense-softmax straight-through surrogate for the selection scores so that
unselected candidates can learn and K=1 selection receives gradients. This is a
biased gradient estimator, not differentiation through the discrete top-K support.
Selected atoms receive direct context gradients; other atoms can also learn
through their encoder contexts' effect on the selection surrogate. K must be
between 1 and M. There is no reconstruction loss or speedup objective.

Both encoders, auxiliary heads, query normalization, temporal smoothness,
checkpoint/resume and the optional separate Speech MLP are supported. With the
Speech MLP, only the other nine classes have dictionary coefficient rows.
The existing within-class and cross-class orthogonality options are rejected in
dictionary mode because their class-specific-query interpretation does not apply
to a shared pool. Existing concat/sum modes and legacy checkpoints retain their
behavior. Old dictionary checkpoints without a selection-version field retain
their static selector and print a legacy message. Start a new dictionary run
to use dynamic selection; the command-line options above are unchanged.

For `--context-source input`, new runs combine the selected atoms' temporal
attention maps, average linear mel power under that combined map, then convert
once to normalized log scale. This preserves the input-power convention used by
the other pooling modes: class coefficients never average logarithms of power.
The forward reduction uses float64 log-sum-exp to handle extreme values and small
normalization scales. Atom/frame gradients follow that stable reduction;
selection uses the straight-through surrogate (with a 1e-30 floor only in its
backward calculation). Legacy log-average checkpoints retain their convention.

Prediction's `--attention-output` exports effective class temporal weights with
shape [T,C], plus `query_atoms` [M,D], `class_query_weights` [C,M],
`selected_query_indices` [C,K], `query_dictionary_size`, and `dictionary_selection`.
The coefficients and indices describe the particular recording being predicted.
In a batched head call coefficients have shape [B,C,M]. The effective maps
are coefficient-weighted atom attention maps and define the class power pooling
in input mode. Learned dictionary
parameters are stored in Keras checkpoints; hyperparameters are saved in the run
configuration and restored on resume.

## Optional separate speech head

By default, `--speech-head attention` uses class-specific attention for all ten
classes. Add `--speech-head mlp` to share the same encoder and final normalization
but route Speech through a different head:

```text
Shared encoder frame features
  |-- nine event classes: class-query attention pooling -> binary logits
  `-- Speech: masked temporal mean + masked temporal max
              -> concatenate -> Dense(128, ReLU) -> dropout -> one binary logit
```

`--speech-hidden-units` sets the speech MLP width (default 128); its dropout uses
`--dropout`. The speech head itself has no attention or learned query. The shared
Transformer encoder, if selected, still uses its own self-attention. Either
encoder type is supported. Both branches backpropagate into the shared encoder.
The objective still sums ten binary BCE terms per clip (optionally frequency-weighted), then averages
over clips. Output order stays Speech first, then the original nine event labels.

Query count/aggregation/normalization and query orthogonality/attention smoothness
penalties apply only to the nine attention-based heads in this mode. Saved
attention exports consequently contain nine classes and list those nine labels;
probability and prediction JSON still contain all ten classes. The model retains
the head choice for inference and resume. Existing models remain compatible.

## Query aggregation and orthogonality

The default `--query-aggregation concat` pools separately for each query and
concatenates the K context vectors. Alternatively, use:

```bash
--queries-per-class 3 --query-aggregation sum --orthogonality-weight 0.01
```

In `sum` mode, each class computes `s[t,c] = sum_k dot(h[t], q[c,k]) / sqrt(D)`.
Only after that sum is one masked softmax applied over time. Its weighted sum
of encoder frames gives **one D-dimensional context vector per class**, feeding
one binary classifier. Query scores are summed, not averaged, and individual
attention distributions or context vectors are not summed. Equivalently, the
effective attention query is the sum of that class's queries.

`--orthogonality-weight` defaults to zero (disabled) and works with either mode.
For K>1, each query is L2-normalized for the penalty only. For each class, let
G be the K-by-K Gram matrix of its normalized query directions. The raw penalty
is `R = sum_c ||G[c] - I||_F^2 / (K*(K-1))`. It sums over classes and averages
over ordered query pairs. For nonzero queries the diagonal is already one;
the diagonal terms also keep zero query vectors from yielding zero penalty.
Normalizing directions prevents reducing the penalty simply by shrinking the
query magnitudes. Scores use the original, unnormalized queries by default.
Add `--normalize-queries` to L2-normalize **each query before its dot products**
in either aggregation mode. In sum mode, normalized individual queries are summed;
their sum is not normalized again. Encoder frame features are not additionally
normalized by this option, and the `1/sqrt(D)` score scaling remains in place.
Normalization is differentiable; raw query parameters still learn via backpropagation.
The setting is saved/restored with the model and needs no inference flag.

The training objective is `BCE + orthogonality_weight * R`. This is a soft
penalty, not a hard orthogonality constraint. There is no cross-class penalty.
For K=1 it is zero; with a positive weight, K cannot exceed D. Pure BCE,
weighted penalty, and their combined objective are logged separately. Best-model
selection and patience still monitor pure validation BCE. Both settings are
saved with the model and restored on resume/inference.

## Optional temporal attention smoothness

Add `--attention-smoothness-weight 1.0` to enable a squared-difference penalty
on consecutive attention weights; the default is zero (disabled). This example
coefficient is not a tuned recommendation. It penalizes isolated jumps while
allowing multiple separated regions to contribute; it does not impose a single
contiguous interval. Excessive weighting can favor uniform attention.

For each clip, the raw penalty sums `(a[t+1,c,k] - a[t,c,k])**2` over adjacent
valid frame pairs and classes, then averages over queries. It is averaged over
clips in the batch. In sum-score mode there is one final attention distribution
per class, so there is no query axis to average. In concatenation mode each
query's distribution is smoothed separately. Padding, including the transition
from a valid frame to padding, is excluded. A one-frame clip has zero penalty.
All classes are included, whether present or absent in the clip labels.

The objective is `BCE + weighted orthogonality + weighted attention smoothness`.
Both penalties are printed in scientific notation and saved separately for
training and validation. Unlike orthogonality, the smoothness term depends on
each clip; validation averages it over all clips with correct batch-size weights.
BCE remains separate, and checkpoint selection/patience still monitor validation
BCE alone. The option is saved and restored with model checkpoints.

## Environment

Use Python 3.11 and an isolated environment. These requirements do not install the
original VAE's TensorFlow Probability or gammatone dependencies.

```bash
python3.11 -m venv .venv-clip
.venv-clip/bin/python -m pip install -r requirements-clip.txt
.venv-clip/bin/python -m unittest discover -s tests -v
```

## Train

From the repository root, using the downloaded weak subset in the surrounding
workspace:

```bash
.venv-clip/bin/python train_clip_classifier.py \
  --audio-dir ../data/desed_2022/audio/train/weak \
  --metadata ../data/desed_2022/metadata/train/weak.tsv \
  --threshold 0.5 \
  --queries-per-class 3 \
  --output-dir outputs/clip-transformer-001
```

By default, a seeded random split reserves 20% of available weak clips for
validation. The split is recorded, and missing audio is explicitly listed and
excluded. It is not stratified; class support is printed for both partitions.
Partial WAV files are never selected. To use the DESED real validation set
instead, add both:

```bash
  --validation-audio-dir ../data/desed_2022/audio/validation \
  --validation-metadata ../data/desed_2022/metadata/validation/validation.tsv
```

Strong validation annotations are reduced to the union of events in each clip;
evaluation remains clip-level. Training/validation filename overlap is rejected.
Validation scores on incomplete recovered data are not directly comparable to
the paper's published full-dataset SED scores.

## Optional labeled training datasets

Weak-only training remains the default. Enable either source independently, or
both together, by appending:

```bash
--include-strong-real
# and/or
--include-synthetic
```

Real strong audio defaults to `../data/desed_2022/audio/train/strong_label_real`
and its annotations to `../data/desed_2022/downloads/audioset_strong.tsv`.
Override with `--strong-real-audio-dir` and `--strong-real-metadata`.
Synthetic defaults to the official extracted archive paths under
`../data/desed_2022/dcase_synth/`: audio in
`audio/train/synthetic21_train/soundscapes` and metadata in
`metadata/train/synthetic21_train/soundscapes.tsv`. Override with
`--synthetic-audio-dir` and `--synthetic-metadata`.

The synthetic archive must already be extracted; training does not extract or
download anything. Missing requested paths, or a source contributing no new
usable clips, cause an explicit error.

Strong timestamps are used only to identify classes present anywhere in a clip;
multiple occurrences of a class produce one positive binary target. This adds
clip supervision, not frame-level detection. No unlabeled audio is used.

The weak train/validation split is made **before** extra training sources are
added, so enabling a source leaves that split unchanged. Extra clips sharing a
YouTube video with a validation clip are excluded, including different timestamp
segments. Duplicate training basenames or paths are excluded; existing weak
training labels take precedence, then real strong, then synthetic. Source names,
missing files, and exclusion lists are recorded in `split_manifest.json`; source
counts are printed and saved in `config.json`.

Available training clips are pooled. With shuffled batching each included clip
is visited once per epoch, so larger sources contribute proportionally more
updates. No equal-source quotas or source-frequency loss weights are applied.
Optional class-balanced batching acts on the combined pool. Normalization is
fitted on the complete training pool only. Validation is never expanded with
these training sources. Use a new output directory for each dataset combination;
resume retains the saved mixture and does not add newly downloaded clips.

Training defaults to `--batch-sampling shuffle --batch-size 20`: each training
clip is visited once per epoch in shuffled order, with no class balancing.
Exact balancing is optional: pass `--batch-sampling balanced`. In that mode, every batch
has exactly equal, nonzero positive counts for all ten classes, counting every
label of each multilabel clip. This is not merely equal sampling quotas per
class. An integer program chooses label-combination counts and fails explicitly
if exact balance is infeasible for the requested batch size or a class is absent.
The common positive count can differ between batches; it is not batch-size/10
because clips can have multiple labels.

There are no repeated clips within a batch, but clips may recur across batches
to oversample rare classes. Each epoch draws ceil(training-clips/batch-size) full
batches; it does not guarantee visiting every clip. Less-used clips and label
combinations are preferred, with seeded random tie breaking. Per-class positive
draw counts and the total clips drawn are reported and saved every epoch. Epoch
training BCE is normalized by the actual number drawn, including repetitions.
Validation is not balanced or oversampled in either mode.

## Optional frequency-weighted BCE

Add `--class-weighting balanced` to weight each sample/class BCE term using
frequencies in the **combined training pool only**, after splitting, overlap
removal, and deduplication. The default `--class-weighting none` preserves the
unweighted objective. For a class with N training clips, P positives, and M
negatives, weights are `w_positive=N/(2P)` and `w_negative=N/(2M)`. A positive
label uses the first weight; an absent label uses the second. This balances the
total positive and negative weight per class, while keeping the mean sample
weight per class at one on the original training pool.

Multilabel clips receive a separate weight for each class's binary error, not
one ambiguous clip-wide scalar. Class losses are summed, then averaged over
clips as before; there is no division by class count or sum of weights. Weights
are fixed for the run, not recomputed per batch or from validation labels. If
one outcome never occurs, the observed outcome keeps unit weight and the absent
outcome gets zero rather than an infinite weight; the existing class-support
warning identifies such cases. The mode is independent of batch sampling.

Counts and weights are printed and saved in `config.json`; the serializable
loss in model checkpoints retains the weights for resume. Training optimizes
**frequency-weighted BCE + orthogonality + attention smoothness** when enabled.
Raw BCE remains in `train_bce`/`validation_bce`, while weighted values are saved
as `train_weighted_bce`/`validation_weighted_bce`, globally and per class. The
per-class table adds WTrain/WVal columns. Weighted validation BCE uses the same
training-derived weights; validation never determines them. Best checkpoint
selection and patience continue to monitor raw validation BCE for comparability.
Inference still outputs independent sigmoid scores; frequency weighting changes
the training objective, so those scores need not be calibrated to natural class
prevalences.

Features use mono 16 kHz audio, DC removal, FFT length 2048, hop 384 samples, and
128 power-mel bands converted with `power_to_db`. Unlike the legacy pipeline,
this experiment does not apply LUFS normalization and does not use
`amplitude_to_db` on a power spectrum. This is an explicit new preprocessing
configuration, not a reproduction of the old detector. Per-band normalization
statistics are fitted on **training frames only**. Feature caches incorporate
the source path, size, modification time, and extraction configuration.

The loss sums the independent BCE terms over classes for each clip, then takes
the mean over clips in the batch. Epoch losses weight each batch by its clip
count. This reduction is recorded in `config.json`; BCE values are ten times
those from the earlier class-averaged implementation for the same logits.
Every epoch prints a per-class table with training BCE, validation BCE,
validation precision/recall/F1, actual/predicted positive counts, and TP/FP/FN.
These and TN are saved under `classes` in the history and best-model metrics.
Each class BCE is averaged over clips only; summing class BCEs gives the total
reported BCE. Precision/recall/F1 with zero denominators are reported as zero.
The best model is chosen by validation BCE.
Each epoch also prints and records the best epoch so far, its validation BCE,
and its macro F1, marking new best checkpoints explicitly. This comparison is
within the current run, including its resumed history, not across run directories.
Reports also include clip-level
macro and micro F1 at `--threshold` (default 0.5) and per-class support/F1. The
validation threshold is saved in the run configuration and metric reports;
BCE and checkpoint selection are unaffected. They are not
event-based or segment-based SED metrics. Output directories must be new or
empty for new runs; existing runs require the explicit `--resume` option.
`best.keras` selects the best validation model for inference. `last.keras`
contains the full state required to resume the latest completed epoch.

## Resume and early stopping

New runs write an initial `last.keras` after setup and atomically replace it
after each completed epoch. It includes model parameters, Adam state and update
count, Keras random-generator states, completed epoch, best BCE, early-stopping
counter, history, and best-model reporting artifacts. Existing split manifests
and normalization are reused; newly downloaded audio is not added on resume.
If interrupted during an epoch, resume repeats that epoch from its beginning.

```bash
.venv-clip/bin/python train_clip_classifier.py \
  --resume outputs/clip-transformer-001 \
  --epochs 100 \
  --patience 10
```

`--epochs 100` means a total target of 100 epochs, not 100 additional epochs.
All other training settings come from the saved configuration. Only the epoch
target and patience may be changed when resuming, and changes are recorded in
`resume_events.jsonl`. Neither configuration nor data partitions are regenerated.
The checkpoint is authoritative: history and best-model artifacts are restored
to its saved state if the previous process stopped partway through saving files.

`--patience N` stops after N consecutive completed epochs without a strictly
lower validation BCE. Any improvement resets the counter. Early stopping is
disabled when patience is omitted on a new run. On resume, the saved patience
and counter are restored; an explicitly supplied patience replaces the limit.
An already exhausted limit stops immediately unless increased. `last.keras`
keeps the latest state, while `best.keras` remains the best validation model.

Runs created before full checkpointing was added cannot be resumed exactly:
their old `best.keras` files lack the full optimizer/epoch/random state. The
script reports this explicitly instead of pretending to perform exact resume.

Each run stores configuration, exact split/missing-file manifests, training-only
normalization, per-epoch metrics, best model/metrics, and validation predictions.
`outputs/`, virtual environments, and caches are excluded from Git.

## Predict

```bash
.venv-clip/bin/python predict_clip_classifier.py \
  --run-dir outputs/clip-transformer-001 \
  --audio ../data/desed_2022/audio/train/weak/FILE.wav \
  --threshold 0.5 \
  --attention-output outputs/clip-transformer-001/example-attention.npz
```

This prints JSON containing the threshold, ten event probabilities, and ten
independent boolean predictions (`probability >= threshold`). The threshold is
configurable between 0 and 1, defaults to 0.5, and does not change the probabilities
or the training-time validation metrics. It optionally saves a frames-by-classes
attention array with label order, query count, aggregation mode, and frame spacing.
In `concat` mode with K>1 its shape is frames x classes x queries. In `sum` mode
it is frames x classes, regardless of K. For K=1 the original frames x classes format
and original weight shapes are preserved, including for older saved models.
Inference obtains K from the saved model; it is not an inference parameter.

The graph in `diagrams/` depicts the default K=1 case.

Cross-class query orthogonality
-----------------------------

Use `--cross-class-orthogonality-weight 1.0` on a new run to penalize
the mean squared cosine between every pair of queries from different classes.
Default 0 disables it. Queries are L2-normalized for this penalty regardless
of `--normalize-queries`. It works with both query aggregation modes and with
one or multiple queries per class. The existing `--orthogonality-weight`
continues to control only within-class orthogonality. With `--speech-head mlp`,
only the nine attention classes participate.

The weighted penalty is added to the training objective and reported separately
for training and validation in the console and history. Best-checkpoint selection
and patience still use raw validation BCE. Configuration and checkpoints preserve
the weight on resume; older runs default to zero. This is a soft constraint:
cross-class orthogonality alone requires at least as many dimensions as classes;
mutual orthogonality of all queries requires C*K dimensions.

Optional strongly supervised SED task
------------------------------------

Each included strongly annotated dataset independently accepts a task mode:

- `--strong-real-task clip|sed|both`
- `--synthetic-task clip|sed|both`

The default is `clip`, preserving prior behavior. Inclusion still requires
`--include-strong-real` or `--include-synthetic`. For example:

```bash
--include-strong-real --strong-real-task sed \
--include-synthetic --synthetic-task sed \
--sed-loss-weight 1.0
```

In `sed` mode the source does not enter the clip-classification pool.
In `both` mode it supervises both heads. The shared encoder's final normalized
frame features feed a Dense(10) linear head with weights shared across time.
Every class, including Speech, has a frame logit, independently of the optional
clip-level speech MLP. There is no temporal pooling or attention in the SED head.

Targets use frame centers at t * 384 / 16000 seconds, with onset <= center <
offset. Overlapping classes and multiple intervals are preserved. Events beyond
the available audio simply have no target frames outside that audio.
SED BCE sums over classes, averages valid frames within each clip, then averages
clips; padded frames contribute neither loss nor metrics. `--sed-loss-weight`
(default 1, finite and positive) scales this loss. SED BCE is unweighted by
default. The `--class-weighting` flag controls clip BCE.

To balance SED frame BCE, pass `--sed-class-weighting balanced`. This counts
positive and negative valid frames per class over the strong training pool.
If a class has P positive and N negative frames, its positive weight is
`(P+N)/(2P)` and its negative weight is `(P+N)/(2N)`. If only one outcome
occurs, it gets weight 1. The weighted training loss sums valid weighted
frame/class terms and divides by batch size times the training pool's mean
frame count per clip. Counts and weights are saved in the run configuration
and reused on resume. The weighted BCE is logged in `train_sed_weighted_bce`.
Validation BCE and all three pair losses keep their own reductions.

Use `--sed-only` for frame classification with strong sources assigned to
`sed`. Omit `--audio-dir` and `--metadata` in this mode. You can also add
the unlabeled masked feature task described below.
Validation frame BCE controls checkpoint selection and early stopping.

Add `--batch-sampling balanced` in SED-only mode to get equal positive **clip
counts** per class in every training batch, using the union of each clip's
strong event labels. Real and synthetic sources share the same pool. This
does not equalize frame counts, event durations, or source proportions.
The sampler can repeat rare clips across batches and requires a feasible
exact balance at the requested batch size.

Use `--validation-batch-size 10` to validate with smaller batches while
keeping the training batch size. The default is the training batch size.
You can override the validation batch size on resume. The trainer saves
the override and uses it on subsequent resumes.

To split one SED-only Transformer across two GPUs, expose exactly two
devices with `CUDA_VISIBLE_DEVICES=0,1` and add `--transformer-gpu-split 2`
for a four-block encoder and `--sed-head linear`. The input projection and
first two blocks run on visible GPU 0. The remaining blocks, linear SED head
and losses run on visible GPU 1. The entire batch passes through both stages
and the optimizer makes one update per batch. This is sequential model
parallelism, so the two stages mostly take turns. The final block's
frame-pair tensors still have to fit on GPU 1. Resume uses the saved split
and requires the same two visible device slots.

For proximity in Transformer encoder attention, add
`--attention-distance-bias 0.05`. Each head subtracts
`strength * abs(query_frame - key_frame)` before softmax.
A strength of zero (the default) uses standard attention. The penalty is
symmetric in time and measured per frame. The SED pair losses continue to use
raw query–key scores without the distance penalty. This bias uses dense
attention and retains the existing padding mask.

To add prediction agreement to Transformer SED training, pass
`--sed-agreement-weight 0.1` together with a strong source assigned to `sed`
or `both`. The weight defaults to zero. This adds the weighted agreement
term to the existing frame BCE only on strongly annotated training batches.
For each valid pair of distinct frames within a clip, the loss averages squared
differences in sigmoid predictions for classes annotated as present in **both**
frames. It weights that average by the sigmoid of the last encoder block's
pre-softmax self-attention scores, averaged over heads and directions.
The weights are detached for this loss. Batches with no eligible pairs
contribute zero. Pair affinities require quadratic memory in frame count when
enabled. The raw term is logged as `train_sed_agreement` and its weighted
contribution is included in `train_objective`. Validation and checkpoint
selection use the existing metrics.

To compare opposite-label pairs instead, use `--sed-mixed-pair-weight 0.1`
and optionally `--sed-mixed-pair-margin 1.0` (the default margin, in logits).
The loss is off by default and can run independently of prediction agreement.
For each class within a recording, pair a valid positive frame with a valid
negative frame and penalize `max(0, margin - (positive_logit - negative_logit))`.
Average by the sum of eligible detached attention weights, using the same final
Transformer block scores as the agreement loss. A batch with no eligible pairs
contributes zero. The raw training term is logged as `train_sed_mixed_pair`.
Validation and checkpoint selection keep their existing metrics.

Use `--sed-negative-agreement-weight 0.1` to also encourage agreement where
both frames are annotated as negative for the same class. This option defaults
to zero and can be enabled independently. It uses squared differences of
sigmoid probabilities and the same detached attention affinities, with its own
normalization over negative pairs. The raw term is logged as
`train_sed_negative_agreement`, and the epoch summary prints its weighted
contribution alongside the other SED terms.

One epoch processes the clip pool and the SED pool. Their batches alternate while
both have batches left; the remaining batches of the longer pool then finish.
SED sampling is shuffled, without oversampling. A `both` clip receives one
update for each task. Each task updates its head and the shared encoder.
Query penalties are applied on clip updates only. The reported total objective
is the sum of task epoch means and query penalties; it is not an average over
all optimizer steps. Relative pool sizes also affect the number of task updates.

Normalization uses all unique training audio across both pools. Clip-frequency
weights use only the clip pool. Validation recordings are excluded from both
added training pools using YouTube recording IDs and paths. Duplicates are
removed within each pool; a clip may intentionally be present in both pools.
Source counts and temporal events are saved in the split manifest.

SED requires explicit validation metadata containing onset/offset/event_label.
It evaluates the existing validation clips for both tasks; strong training data
is never added to validation. Console/history include raw SED train/validation
BCE, per-class BCE, frame precision/recall/F1 and frame macro F1.
These are frame metrics, not event-based DCASE metrics.
`--threshold` controls both clip and frame validation decisions.
Best model selection and patience still use raw **clip validation BCE**.

Both heads, optimizer state, source assignments, and annotations are preserved
for resume; use the existing `--resume RUN` interface. Task modes cannot be
changed on resume. Older clip-only checkpoints remain supported.

The existing clip predictor works with either checkpoint type. To additionally
export SED frame probabilities and contiguous thresholded intervals:

```bash
.venv-clip/bin/python predict_clip_classifier.py \
  --run-dir outputs/RUN --audio /absolute/path/clip.wav \
  --threshold 0.5 --sed-output /absolute/path/sed.json
```

Intervals are formed on the feature frame grid, clipped to audio duration,
without median filtering or minimum-duration postprocessing.

Optional masked feature prediction on unlabeled audio
----------------------------------------------------

Add an independent self-supervised task to clip-only, clip+SED, or SED-only training:

```bash
--include-unlabeled \
--unlabeled-audio-dir ../data/desed_2022_full/audio/train/unlabel_in_domain \
--unlabeled-metadata ../data/desed_2022_full/metadata/train/unlabel_in_domain.tsv \
--masked-feature-weight 1.0 \
--mask-fraction 0.3 \
--mask-span-frames 10 \
--masked-hidden-units 128
```

The option is disabled by default. The unlabeled TSV needs only a filename
column. Missing files are reported. Clips sharing a YouTube recording ID,
basename, or resolved path with supervised training or validation are excluded.
The frozen unlabeled manifest and exclusions are saved for resume.
These clips never receive classification or SED targets.
In SED-only mode, masked feature prediction trains the shared encoder on
unlabeled clips, while frame BCE and pair losses train on strong clips.
Checkpoint selection uses frame BCE on the strong validation set.

On each unlabeled pass, full feature frames are hidden in contiguous blocks.
`--mask-span-frames` is the block length (10 frames = 0.24 seconds);
boundaries and the final block may be shorter, and adjacent blocks can merge.
`--mask-fraction` sets the requested fraction of valid frames, rounded to a
frame count, with at least one masked and one visible frame whenever possible.
Padding is never selected. Masks change by epoch and are reproducible from the
run seed and filename. Masked values become zero in normalized feature space;
the encoder still treats them as valid temporal positions.

The encoder processes the corrupted input. A per-frame Dense(hidden, GELU) ->
Dense(128, linear) head predicts the original normalized log-mel values.
The target never enters the encoder. MSE averages over mel bins, then masked
valid frames within each clip, then clips. `--masked-feature-weight` (default 1,
finite and positive) scales this loss; `--masked-hidden-units` defaults to 128.
No class weights or query penalties apply on these updates. Only the shared
encoder and prediction head receive masked-feature gradients.
There are no stochastic latents, event pseudo-labels, or teacher network.

Clip, SED (if enabled), and masked-feature batches are processed round-robin,
one batch from each non-exhausted pool per round. Every pool is exhausted once
per epoch, except optional balanced clip sampling. Thus pool sizes affect the
number of task updates as well as the explicit loss weights.

Normalization includes all unique training audio across the enabled pools.
Clip-frequency weights remain based on the clip pool alone.
Validation MSE uses the existing held-out validation audio, with fixed masks
across epochs (seed + 1,000,000,000); its labels are not used for this metric.
It is reported separately from classification and SED metrics and added with
its weight to the reported validation objective. Best checkpoint selection and
patience still depend only on raw clip validation BCE.

Both new MSE fields are saved in history/best metrics. Configuration, prediction
head, optimizer, and frozen file lists survive the standard `--resume RUN`
workflow. Older checkpoints continue to load with this task disabled.
The clip and SED prediction commands use the shared encoder and their own heads;
the masked-feature head is not run during those predictions.

Optional autoregressive SED decoder and teacher forcing
------------------------------------------------------

For any included source assigned to `sed` or `both`, select:

```bash
--sed-head autoregressive --sed-hidden-units 128
```

The default `--sed-head linear` preserves the original frame classifier.
Autoregressive mode requires an enabled SED task; it does not apply to clip
classification or masked feature prediction.

The autoregressive head is a GRUCell followed by a linear Dense(10) classifier.
Its input at frame t concatenates the shared encoder's normalized feature h_t
and a 10-dimensional previous-label vector. The GRU has its own recurrent
hidden state, initialized to zero per clip; `--sed-hidden-units` controls its
size (default 128). The first previous-label vector is all zero.

During supervised SED training, the previous-label vector is ground truth
from frame t-1 (full teacher forcing). Current or future labels never enter
the decoder's current prediction. During validation and prediction it receives
sigmoid probabilities of its own preceding logits instead. Feedback is not
thresholded. No ground-truth labels enter validation/inference decoding.
Ordinary saved-model calls are always free-running, even if called with
training=True; the training script explicitly invokes the teacher-forced path.

The encoder remains bidirectional/contextual as before; autoregression is in
the decoder and does not make this a streaming model. Both decoder state and
feedback reset at every clip/batch call. Padding neither changes their state nor
contributes loss/metrics. The existing frame BCE reduction, SED loss weight,
class order, thresholding, and event export are unchanged. Training BCE is
teacher-forced; validation BCE is free-running, so their conditioning differs.
There is no scheduled sampling or partial teacher-forcing ratio.

Configuration, decoder weights, and optimizer state are preserved in best/last
checkpoints. Use a new output directory when choosing a different head; resume
restores the saved choice and hidden size. Old linear checkpoints remain
supported. Clip prediction and optional SED JSON export use the same commands
as before; SED export automatically runs the selected decoder free-running.

Balanced task update counts
--------------------------

`--task-sampling exhaustive` is the default and preserves the previous behavior:
each task exhausts its available pool once per epoch (except optional balanced
clip sampling), alternating updates while pools have batches left.

Use `--task-sampling balanced` in a **new run** to anchor each epoch to the
clip-classification iterator. Every clip batch gets exactly one SED batch and
one masked-feature batch if those tasks are enabled. For example, 66 clip
batches yield 66 updates per enabled task. With only clip training, this option
makes no change. If additional sources are assigned to clip classification,
they are part of this anchor pool too.

Each auxiliary pool is shuffled independently, consumed without replacement,
and retains its order and cursor across epochs. It reshuffles only after a
complete pass. No clips are dropped: a pass's last batch may be smaller than
`--batch-size`. A smaller auxiliary pool starts another shuffled pass as
necessary to match the clip update count. Thus equal update counts do not
necessarily imply equal numbers of sampled clips or equal gradient magnitudes.
Loss weights still control gradient scale; the existing `--batch-sampling`
option separately controls sampling within the clip task.

Console/history report `task_updates` and `task_samples_drawn` for clip, SED,
and masked-feature tasks. Training losses average the clips actually drawn
that epoch, including partial auxiliary batches, rather than the whole pool.
Validation still evaluates all available validation clips, and best checkpoint
selection/patience remain based on raw clip validation BCE.

Auxiliary permutations, cursors, pass counters and source fingerprints are
stored inside the atomic `last.keras` checkpoint, including the epoch-zero
snapshot. Resume restores them with model/optimizer state. As before, an
interrupted partial epoch is replayed from the last completed checkpoint.
Old runs resume with exhaustive sampling; the sampling mode cannot be changed
via `--resume`.

Shared feature and normalization cache
--------------------------------------

New training runs and prediction now use `feature_cache/` at the project root,
rather than a separate feature cache inside each output directory. This folder
is already ignored by Git. To select another location:

```bash
--feature-cache-dir /absolute/path/to/shared-feature-cache
```

The resolved path is printed at startup and saved in the run configuration.
It may also be overridden with `--resume`, because it changes storage rather
than training settings. Resume retains the run's saved normalization values.

At startup, caches in the current run, sibling runs, and the project's standard
`outputs/*/feature_cache` folders are imported automatically. Originals remain
in place. On the same filesystem, hard links reuse their existing data without
duplicating feature storage. Across filesystems, files are copied, with a
diagnostic explaining the additional disk use. Counts are printed during
training. Existing destination files are not overwritten by the import.
For an older run elsewhere, use its existing cache directly with the path
option or place new runs beside it so automatic discovery finds it.

Feature keys still include the absolute audio path, size, modification time,
and preprocessing configuration. A changed file or configuration gets new
features. Features are published atomically, so concurrent runs never see a
partially written file. Invalid cached arrays are rebuilt.

Normalization statistics are additionally cached in `feature_cache/statistics`,
keyed by the unique training audio set (including enabled auxiliary pools),
audio signatures, preprocessing, and normalization algorithm version.
Changing targets alone does not change normalization. Changing the selected
audio set or its files invalidates it. Validation audio is never included.
Each run still saves its own small `normalization.npz` for portable inference.

The first new-style run for an audio set computes its statistics by reading
the cached features; later runs reuse them directly. Old normalization files
are not blindly imported because they lack audio-version signatures.
Startup explicitly distinguishes reused normalization from computing statistics.
Prediction accepts the same cache option and otherwise uses the run's saved
cache path, falling back to the project default for older runs.

Masked-only encoder pretraining
------------------------------

Use `--masked-only` for a separate pretraining stage. It needs only unlabeled
audio and a filename TSV; `--audio-dir`, weak metadata, and supervised inclusion
flags are not used. For example:

```bash
CUDA_VISIBLE_DEVICES=0 .venv-clip/bin/python train_clip_classifier.py \
  --masked-only \
  --unlabeled-audio-dir ../data/desed_2022_full/audio/train/unlabel_in_domain \
  --unlabeled-metadata ../data/desed_2022_full/metadata/train/unlabel_in_domain.tsv \
  --encoder transformer --dimension 128 --heads 4 --layers 2 \
  --mask-fraction 0.3 --mask-span-frames 10 --masked-hidden-units 128 \
  --epochs 250 --patience 20 --batch-size 20 \
  --output-dir outputs/masked-pretrain-001
```

The saved model contains only the encoder and masked-prediction MLP. There are
no clip queries/classifiers, SED head, supervised losses, or query penalties.
Every training clip is visited once per epoch. The shared feature/statistics
cache remains in use.

Without explicit validation arguments, `--validation-fraction` (default 0.2)
holds out unlabeled recordings, grouped by YouTube ID so segments of one
recording cannot enter both splits. Alternatively, supply
`--validation-audio-dir` and `--validation-metadata`; only filenames are read,
and overlapping training recordings are excluded. Normalization uses only
pretraining training audio. Masks vary by training epoch and are fixed for
validation. Best checkpoint selection and patience use **masked validation MSE**.

Resume without repeating the mode or dataset arguments:

```bash
.venv-clip/bin/python train_clip_classifier.py \
  --resume outputs/masked-pretrain-001 --epochs 300 --patience 25
```

To start supervised clip or multitask training afterward, add to a **new run**:

```bash
--pretrained-encoder outputs/masked-pretrain-001
```

This loads the best encoder checkpoint and its normalization. The optimizer and
all task heads are initialized afresh; the encoder remains trainable. Encoder
type, dimension, layers, dropout, and (for transformers) heads/feedforward size
must match the pretraining configuration. An explicit best/last `.keras` path
inside the pretraining run is also accepted. On supervised resume, the saved
supervised checkpoint is used; the pretraining run is not reloaded.

Pretraining training recordings are checked against supervised validation and
overlap is rejected. A masked-only checkpoint cannot directly produce clip/SED
predictions; initialize and train the supervised heads first.

Attention context source
------------------------

`--context-source encoder` (default) sums encoder features using temporal
attention weights. `--context-source input` instead averages the input mel
powers, converts the average back to dB, and applies the saved per-bin
normalization. Scores and attention weights are still computed from encoder
outputs and learned queries. It does not average logarithmic feature values.

This works with `concat` (one context per query, then concatenate) and `sum`
(sum query scores before one temporal softmax and one context per class).
The classifier width follows the value dimension: 128 input mel bins instead
of the encoder dimension, multiplied by queries-per-class in concat mode.
Gradients still reach the encoder through attention scores.

The option applies only to the clip attention heads. A separate speech MLP,
if enabled, still pools encoder features. SED and masked-prediction heads are
unchanged. Masked-only pretraining rejects this supervised-only option.
Choose the source for a new run; checkpoints/config preserve it on resume,
and older runs default to encoder context. Encoder transfer from masked
pretraining supports either context source. Attention exports record the source.


Linear-power input pooling correction
-------------------------------------

For normalized input x[t,f] = (dB[t,f] - mean[f]) / std[f], the new input
context is (10*log10(sum_t alpha[t]*10**(dB[t,f]/10)) - mean[f]) / std[f].
The powers are those represented by the cached log-mel features (including
the existing power-to-dB floor).

The implementation uses an equivalent log-sum-exp expression, so it avoids
explicit exponentiation of large dB values. The pooling reduction uses float64
to avoid magnifying round-off in bins with very small standard deviations, then
returns the model's usual dtype. The per-bin mean cancels
algebraically; the standard deviation is embedded in the saved attention layer.
This is differentiable through the values and the encoder-derived attention.
Padding is excluded exactly. Both sum and concat query aggregation are supported.

New runs with `--context-source input` use this correction automatically.
Encoder contexts, SED, masked-feature prediction, and separate speech MLP
pooling are unchanged. Existing input-context checkpoints preserve their old
log-average behavior when loaded/resumed and print a legacy-pooling message.
Start a new run to use corrected pooling; pretrained encoders remain usable.
Attention exports record the pooling convention.

## Sigmoid selection followed by sequence classification

Use these options on a new clip-classification run:

```bash
--pooling selected_sequence \
--selection-threshold 0.5 \
--selection-hidden-units 128 \
--selection-continuity-weight 0.01
```

This head replaces temporal softmax pooling. Each class has one learned query
producing independent sigmoid scores for valid encoded frames. Each class also
has a learned threshold, parameterized by a sigmoid to stay in (0,1).
`--selection-threshold` initializes these thresholds; training updates them. Scores
strictly above the corresponding learned threshold select the original encoder vectors in
temporal order. A shared GRU processes each class's selected sequence, followed
by a separate linear classification head per class. No weighted context sum is
formed. An empty selection produces a zero GRU state and the class output bias.
The selection threshold is separate from `--threshold`, which evaluates clip
predictions. Inspection outputs are sigmoid selection scores, not normalized
attention weights or calibrated frame-event probabilities.

The implementation scans original frames and skips the GRU state update for
rejected frames; its forward result equals processing a compact selected
sequence. This preserves order but does not encode the duration of removed gaps.
It still computes candidate states for rejected frames, so sparse selection does
not itself reduce training compute. A straight-through gate uses hard selection
in the forward pass and derivatives of sigmoid(score minus threshold logit)
in backpropagation, training both queries and thresholds. This is a biased
surrogate gradient, necessary because threshold indices are nondifferentiable.

Continuity is the absolute difference between adjacent sigmoid scores, summed
across valid adjacent frames and classes and averaged over recordings. Padding
and clip boundaries do not contribute. The example weight is a starting setting,
not a tuned value. Continuity encourages smooth selection but permits gaps and
does not prevent selecting all or no frames; inspect the learned scores.

Use one query per class, encoder contexts, and default `concat` aggregation.
Dictionary options and attention regularizers are rejected for this head; use
`--selection-continuity-weight` for continuity. Default `--speech-head attention`
applies sequence selection to every class; `--speech-head mlp` keeps the separate
speech MLP. Existing attention models and checkpoints retain their behavior.

Prediction exports include the learned per-class `selection_threshold` values
and `selected_mask`. Legacy fixed-threshold checkpoints retain their original
behavior when loaded or resumed; start a new run to learn thresholds.

### Online synthetic SED

Use the original Scaper specifications in the DESED **training** JAMS and
their matching training source banks. For example, add these arguments to a
strong-label run with `--batch-sampling shuffle` and `--task-sampling exhaustive`.

```bash
  --online-synthetic-clips 1000 \
  --online-synthetic-jams ../data/desed_2022_full/dcase_synth/audio/train/synthetic21_train/soundscapes \
  --online-synthetic-foreground /path/to/training/soundbank/fg_tgt_ntgt \
  --online-synthetic-background /path/to/training/soundbank/background
```

Install Scaper 1.6.5 with NumPy 1.x in the training environment and make SoX
available. Supply the matching DCASE 2021 training bank, including non-target
foreground sounds. Remove `--include-synthetic` to replace the pre-rendered
clips, or keep it to use both. Each generated clip draws one recipe with
replacement and rerolls its original stochastic parameters. The recipe
retains its source files and event composition. Scaper produces time
annotations alongside the waveform. The feature extraction, padding and
frame target convention are the same as for real strong audio. The renderer
prepares clips across four CPU processes, prefetches up to two batches, and
keeps generated features out of the disk cache. Validation uses the usual
fixed validation recordings.

With `--sed-class-weighting balanced`, training combines on-disk frame counts
with a fixed estimate from 512 online recipe draws scaled to the requested
clips per epoch. Normalization uses the existing on-disk training pool when
available. An online-only run estimates it from 64 fixed renders.

For joint weak and strong training, pass the weak training data through
`--audio-dir` and `--metadata`, assign strong sources to `sed`, and omit
`--sed-only`. Add `--select-by-sed-validation` so checkpoint selection and
early stopping use frame BCE from the strongly annotated validation set.
The trainer still reports clip metrics using clip labels derived from those
validation annotations.

Add `--weak-sed-agreement-weight 1.0` to enable weak-to-SED ranking
agreement in joint training. The default weight is zero. On each weak clip,
the loss averages SED probabilities over valid frames and compares scores
for each present–absent class pair. It penalizes a SED score gap below 0.1
and weights the penalty by the positive gap between the corresponding clip
probabilities. The clip probabilities provide a fixed target for the
agreement gradient, while clip BCE continues to train the clip head.
The epoch log reports the raw and weighted agreement losses. Enabling
this option selects checkpoints and stops early using strong validation
frame BCE.

Online rendering enables Scaper's clipping correction before reverb. When a
mixture exceeds the allowed amplitude range, Scaper scales the mixture and
its events together, preserving their relative levels. This can lower the
absolute level of the generated clip. The renderer suppresses the expected
clipping-correction notices and treats invalid SoX integer conversions as
errors.

Use `--online-synthetic-workers 4` to configure parallel CPU preparation.
Workers render independent clips, including resampling and log-mel extraction.
Each worker limits numerical libraries to one thread and runs without a GPU.
A bounded queue holds at most two batches of pending clips. Results are
assembled in the original shuffled order, so the epoch seed and clip
contents are independent of worker count. Set the option to 1 to use one
background thread. Worker count can also be changed when resuming a run.

Use `--validation-start-epoch 20` to run the first validation after training
epoch 20, then validate after every subsequent epoch. The default is 1.
Earlier epochs still report training losses and save `last.keras` with the
optimizer state. Checkpoint selection and patience begin with the first
validation result. History rows for skipped epochs have
`validation_performed: false` and omit validation metrics. The schedule is
saved in the run configuration and restored on resume. This option also
applies to masked-only pretraining. If training ends before validation starts,
the run has a resumable last checkpoint and has yet to select a best model.

### Transformer SED decoder

Select `--sed-head transformer` to replace the frame classifier with a
Transformer decoder. Its settings are independent of the encoder.

```bash
  --sed-head transformer \
  --sed-decoder-dimension 128 \
  --sed-decoder-layers 2 \
  --sed-decoder-heads 4 \
  --sed-decoder-feedforward 512 \
  --sed-decoder-dropout 0.1
```

The decoder projects the previous frame's multi-label class vector into its
hidden space and adds a sinusoidal position encoding. Each decoder block has
causal self-attention over label history, cross-attention to valid encoder
frames, and a feedforward network. Cross-attention can use the full recording.
The encoder's distance bias continues to apply to encoder attention.

Strong-label training uses shifted ground-truth labels and computes all
decoder frames in parallel. Validation, inference, and weak-label agreement
use free-running decoding with previous predicted sigmoid probabilities.
Both modes start with an all-zero previous-label vector. Free-running
decoding caches self-attention keys/values and precomputes the encoder
keys/values. It still advances one frame at a time.

All three strong-label pair losses work with this decoder. Their attention
weights continue to come from the encoder's original pair logits. Strong-label
validation frame BCE continues to select the best checkpoint in SED-only mode.
The `--sed-hidden-units` setting applies to the GRU autoregressive head.

## Optional normalized-label softmax KL objective

`--clip-loss softmax-kl --class-weighting none` replaces the clip sigmoid/BCE
objective with the following distributional objective. For multi-hot labels y,
let m be the number of present classes, q_c = y_c/m and p = softmax(logits). Thus,
three present classes receive target mass 1/3 each, and absent classes receive
zero. The loss is D_KL(q || p) = sum_c q_c log(q_c/p_c), averaged over recordings.
Zero-target terms contribute zero. This is the actual KL divergence, including
the target-entropy term, rather than only soft-target cross entropy. The
implementation uses log-softmax for numerical stability while the saved model
continues to expose logits.

The default remains `--clip-loss bce`, using independent sigmoid outputs.
Softmax KL does not support positive/negative BCE class weighting. Recordings
with no present labels are rejected with their split and an example filename;
an all-zero vector cannot be normalized into the requested distribution. An
unlabelled clip can still be used by the existing masked-feature task, which does
not use this clip objective. Frame-level SED losses remain sigmoid/BCE. The
optional weak-to-SED ranking term uses the selected clip activation.

For clip-based selection, KL runs select the smallest validation KL. Logs and
history contain `train_kl`, `validation_kl`, per-class KL contributions and the
weighted regularization terms. Individual per-class KL contributions can be
negative; their sum is the divergence. Threshold-based P/R/F1 are still reported
using the configured threshold, now applied to softmax mass. These masses sum
to one and are not independent event-presence probabilities.

Prediction and the `EventOracle` loader read the saved `clip_loss` setting and
apply the corresponding softmax or sigmoid. Old runs without the setting use
sigmoid. Exact training resume restores the saved loss and optimizer; the loss
cannot be changed through `--resume`. The checkpoint's legacy generic
`best_validation_bce` state field holds the selected scalar loss for backward
compatibility; KL best metrics also provide `best_validation_kl`.

### Ignore recordings without labelled events

Add `--ignore-empty-labels` to exclude empty-label recordings from the clip
training and validation pools. This allows softmax KL to use only recordings
whose positive labels can be normalized. The default retains those recordings
(and therefore still rejects them in softmax KL mode).

The exclusion occurs before clip normalization statistics, class-frequency
weights and batch sampling are constructed. Counts are printed and the excluded
records are saved under `empty_label_exclusions` in `split_manifest.json`.
Clip validation losses, predictions and metrics use the retained recordings;
they no longer measure performance on event-free recordings. Frame-level SED
pools and masked-feature pools are retained for those tasks. Resume reuses the
saved filtered split and exclusion report without rereading the metadata.
