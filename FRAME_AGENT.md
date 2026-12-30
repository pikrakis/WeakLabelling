# Episodic single-frame deletion agent

This is the new formulation. Its entry points are `train_frame_agent.py`,
`predict_frame_agent.py`, and `analyze_frame_agent.py`. The previous
`train_deletion_agent.py` implementation is retained separately and is not used
by these entry points.

## An episode

One episode is one complete recording, covering every class exposed by a frozen
oracle. Ground-truth labels are binary class-presence labels, including when the
oracle was trained with normalized targets and softmax KL. The oracle's saved
clip-loss setting determines whether its score vector uses softmax or sigmoid.

1. Query the oracle on the original sequence.
2. The policy receives the current remaining sequence, its original frame
   positions, the latest classification vector, and recurrent history.
3. Choose STOP, or one frame from the current sequence.
4. If a frame is removed, concatenate the remaining left and right pieces and
   query the oracle on that new sequence. Carry the removal and its consequence
   into the recurrent memory before the next decision.
5. At STOP, report every class whose current oracle score is **strictly greater
   than** `--detection-threshold`. Compare that set with the recording labels.

The reward is zero for every removal and `TP - FP` at STOP. Each class can
contribute at most once to TP or FP because the final prediction is a Boolean
class vector. Intermediate detections are not accumulated. Missed classes do
not subtract from reward; FN counts are reported for inspection.

There is no maximum-evidence accumulator, target-class embedding, log-score
reward, deletion cost, or removed-block oracle query. The oracle is evaluated
on the remaining sequence only: once initially and once per removal. Since
STOP leaves that sequence unchanged, its last oracle vector is the terminal
classification and is reused without a redundant query.

## Memory and policy

A GRU memory receives an event describing **what happened**: the previous
removed frame's normalized feature vector, its original and then-current
positions, the new oracle vector, its change from the preceding vector, and
progress indicators. At the initial decision, the removal descriptor is zero,
the previous-action flag is false, and the original oracle vector is supplied.

A separate frame projection and bidirectional GRU encode the current sequence.
The current sequence representation, classification vector and recurrent memory
condition a STOP gate, a categorical distribution over remaining frames, and a
scalar critic. The recurrent memory update itself receives action/outcome events,
not pooled audio. Ground truth and rewards are never policy inputs.

Training samples the STOP gate and frame distribution. With no discounting, each
sampled decision receives the episode's terminal reward as return-to-go. The
actor uses this return minus a learned critic baseline; critic squared error and
an optional entropy bonus are separate optimization terms. They do not change
the environment reward. Replaying a trajectory under one gradient tape retains
gradients through the recurrent history. The oracle is frozen and discrete
removals are learned by policy gradients, not gradients through the oracle.

There is no removal cap by default (`--max-removals 0`). The agent learns when
to choose STOP. An explicit positive value optionally imposes a cap. The oracle needs
a nonempty sequence; `--min-remaining-frames 1` is the default. Reaching either
limit forces STOP with the same terminal reward. Forced STOP is not treated as a
sampled policy action, but its reward is credited to preceding sampled actions.
A policy STOP can also occur before any removal.

## Training

Example, from `SED_with_MultiTaskVAE` (the oracle path must identify a trained run):

```bash
CUDA_VISIBLE_DEVICES=0 .venv-clip/bin/python train_frame_agent.py \
  --oracle-dir outputs/multilabel-oracle-transformer-weak-softmax-kl-balanced-001 \
  --audio-dir ../data/desed_2022_full/audio/train/weak \
  --metadata ../data/desed_2022_full/metadata/train/weak.tsv \
  --validation-audio-dir ../data/desed_2022_full/audio/validation \
  --validation-metadata ../data/desed_2022_full/metadata/validation/validation.tsv \
  --hidden-units 64 \
  --max-removals 0 \
  --min-remaining-frames 1 \
  --detection-threshold 0.1 \
  --stop-threshold 0.5 \
  --learning-rate 0.0001 \
  --value-weight 0.5 \
  --entropy-weight 0.01 \
  --gradient-clip 1.0 \
  --epochs 100 \
  --patience 10 \
  --episodes-per-epoch 0 \
  --validation-limit 0 \
  --log-every-episodes 250 \
  --trace-steps 2 \
  --seed 42 \
  --output-dir outputs/frame-agent-episodic-001
```

The example explicitly sets the detection threshold to 0.1; the script otherwise
inherits the threshold saved with the oracle (0.5 if absent). The STOP threshold
is a separate threshold on the policy's STOP gate, used only for deterministic
inference. Training and validation both sample STOP and frame selection.

Each epoch shuffles recordings and runs one episode per recording. A positive
`--episodes-per-epoch` caps that epoch's shuffled recordings; zero uses all.
`--validation-limit` optionally chooses a fixed seeded subset; zero uses all.
No class-specific episodes or class balancing are introduced. Unlike an oracle
training command with `--ignore-empty-labels`, this agent keeps event-free
recordings: every reported class on them is a false positive.

The saved normalization belongs to the oracle. Audio features are cached.
The initial oracle vector is reused across epochs because the oracle is frozen.
Validation samples STOP and frame selection from the same distributions used
in training, without gradients or optimizer updates, and selects the model with
the **highest mean terminal reward**. It uses a separate random stream derived
from the run seed, reset on every evaluation. A fixed policy therefore produces
repeatable validation trajectories, and validation never advances training's
action/shuffle RNG. `--stop-threshold` is not used during validation. F1, losses and the untouched oracle's reward
are diagnostic metrics, not checkpoint selection criteria.

## Console and full episode logs

The screen shows epoch boundaries, timed progress about every 30 seconds, and
the first/every 250th episode by default. A sampled episode line shows filename,
removal count and a few original indices, STOP reason, TP/FP/FN, terminal reward,
untouched reward, detected classes and two before/after oracle scores.
`--log-every-episodes 0` disables those samples but keeps progress and summaries;
`--trace-steps` limits the number of frame indices displayed.

The epoch summary reports training actor/critic/entropy contributions, validation
reward versus the untouched oracle, TP/FP/FN, removal counts, immediate and
forced STOP fractions, initial/final micro/macro F1, elapsed time and best epoch.

Every episode is written to `episodes/train_epoch_NNNN.jsonl` or
`episodes/validation_epoch_NNNN.jsonl`, regardless of console settings. Each row
contains targets, initial and final full vectors, final predictions, reward and
complete transition history. Removal entries include original/current frame
indices, post-removal oracle vectors, STOP probability, selected-frame
probability, joint action log probability, entropy, critic value and memory norm.
A forced STOP has no sampled-action statistics. Training records include losses
and optimizer update counts. The current record is flushed after each episode.
The original audio path plus removed original indices allow reconstruction of
the edited sequence. Raw audio/features are not duplicated in the logs.

```bash
.venv-clip/bin/python analyze_frame_agent.py \
  --run-dir outputs/frame-agent-episodic-001 \
  --split validation \
  --epoch 10 \
  --show 5
```

Analysis produces `analysis/validation_epoch_0010/summary.json` and `episodes.tsv`.
It reports reward distributions, improved/worsened/unchanged recordings,
immediate/forced STOP fractions, class confusion counts and critic return error.
The TSV ranks recordings by reward change then final reward, with source paths.
Omitting `--epoch` selects the latest completed epoch (or the latest available
log if no epoch has finished). An explicit current epoch can be analyzed while
training; an incomplete final JSON line is ignored. The summary marks whether
the epoch was committed. Analysis does not load TensorFlow or the oracle.

## Resume and inference

```bash
CUDA_VISIBLE_DEVICES=0 .venv-clip/bin/python train_frame_agent.py \
  --resume outputs/frame-agent-episodic-001 \
  --epochs 150 \
  --patience 20
```

`last.keras` atomically preserves the latest completed epoch's model, optimizer,
random states, history, best model/metrics, early-stopping counter and action/
shuffle RNG. Resume preserves the saved data split, oracle identity, thresholds
and reward. Only epochs, patience, feature-cache location and console settings
may be overridden. Epochs is the total target. Interrupted epochs are replayed,
replacing their partial per-epoch logs; completed log files are retained. The
saved early-stopping counter is retained, so an already stopped run needs a
larger patience to continue. One exception is migration from the old deterministic
validation rule: the saved best policy is re-evaluated with sampled actions,
the old validation counter is reset once, and the change is recorded in
`validation_reassessment.json`. Model/optimizer state and training RNG are
retained. Historical episode logs keep their original meaning; new validation
logs explicitly mark `action_selection: sampled`. The frozen oracle checkpoint and normalization
are fingerprinted; changing them is rejected. This resume is independent of
older RL implementations and cannot import their policies.

```bash
CUDA_VISIBLE_DEVICES=0 .venv-clip/bin/python predict_frame_agent.py \
  --agent-dir outputs/frame-agent-episodic-001 \
  --audio /path/to/recording.wav \
  --output outputs/frame-agent-episodic-001/prediction.json
```

Inference loads `best.keras` and requires no ground truth. The JSON contains
full vectors, detected classes and the removal trace; rewards are null.
`--oracle-dir` can relocate the same oracle, and detection/STOP thresholds can
be overridden for inference. Frame indices refer to log-mel observations, not
exact event timestamps.

## Modules

- `frame_agent/environment.py`: single-frame transitions and terminal reward.
- `frame_agent/policy.py`: recurrent history memory, frame actor, STOP and critic.
- `frame_agent/learning.py`: trajectory sampling and terminal-return learning.
- `frame_agent/experiment.py`: oracle identity, evaluation, checkpoint loading.
- `frame_agent/metrics.py`: metrics shared with the lightweight analysis script.
- `frame_agent/logging.py`: full episode logs and sampled console summaries.
