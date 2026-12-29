# Oracle-guided deletion agent

This implements the sequential deletion game for one target class. It trains an
agent using recording-level weak labels and a frozen, independently trained
one-vs-all oracle. The oracle is also required at inference. The implementation
is separate from the clip/SED training scripts.

## Game and reward

Let the original log-mel sequence have T frames. At decision k, the policy sees
the current sequence, its frame positions in the original sequence, oracle
scores and its recurrent memory. It either stops or selects a start and an
inclusive endpoint. The length is learned through the endpoint distribution;
it is not fixed. After deletion the left and right pieces are concatenated.
Later blocks may cross the joins introduced by earlier deletions. The trace
preserves original frame indices, including disconnected original ranges.

The oracle scores the removed block (q_k) and remaining sequence (p_k):

```text
E_0 = 0
P_0 = oracle(original)
E_k = max(E_(k-1), q_k)
P_k = max(E_k, p_k)
Phi_y(P) = y log(P) + (1-y) log(1-P)
r_k = Phi_y(P_k) - Phi_y(P_(k-1)) - lambda * length_k / T - eta
```

Scores are clipped to `[epsilon, 1-epsilon]` inside the logarithms. P_k is an
evidence score; it need not be calibrated. E_k cannot decrease; P_k can decrease
because the previous remainder's score is replaced. Keeping the removed
scores prevents losing evidence when repeated occurrences are removed.
STOP has reward zero and no deletion cost. A finite deletion budget and a
minimum nonempty remainder force termination. There is no terminal bonus.

With the default gamma=1, total reward is exactly the final log-score improvement
minus the total deleted fraction penalty and the number-of-deletions penalty.
The reward does not directly optimize event boundaries or exhaustive occurrence
coverage. Oracle errors can also receive positive reward: the environment does
not know whether a high-scoring removed block genuinely contains the event.

## Policy and learning

A frame projection and bidirectional GRU encode the current, variable-length
sequence and original positions. A separate GRU cell maintains memory between
decisions. Its inputs include pooled audio features and eleven summaries:
initial score, remaining score, accumulated evidence, combined score, remaining
fraction, deleted fraction, used budget fraction, previous block score, previous
start and endpoint relative to the preceding sequence, and previous removed
length relative to T. Neither y nor any label-dependent reward is an input.

The actor factorizes the decision into a Bernoulli STOP gate, a categorical start
position, and a categorical endpoint conditioned on the start. Invalid starts and
endpoints are masked. A scalar critic predicts future return from the same state.
The frame encoder is bidirectional within a current observation, while the
inter-decision memory only receives previously observed information.

Training samples actions and computes Monte Carlo return-to-go:

```text
G_t = r_t + gamma*r_(t+1) + ...
advantage_t = G_t - V(state_t)
actor loss = -sum_t gamma^t * stop_gradient(advantage_t) * log pi(action_t | history_t)
critic loss = mean_t (G_t - V(state_t))^2
loss = actor loss + value_weight * critic loss - entropy_weight * local_entropy
```

The entropy bonus sums the entropies of the evaluated decision distributions:
the stop gate at every decision, plus the start and selected-start conditional
endpoint distributions when continuation is sampled. This is a local head
regularizer; it is not an exact enumeration of the complete joint interval
entropy. A sampled STOP is included in actor/critic learning. Forced termination
has no learnable action. Gamma=1 is the base reward formulation; gamma<1 changes
the objective. Critic parameters are learned together with the actor. Gradients
through the sampled actions or oracle are not required.

The sampled trajectory is replayed under one gradient tape, retaining gradients
through recurrent memory. One optimizer update follows each complete episode.
There is no dropout between sampling and replay. The oracle is frozen and all
its outputs enter the agent as fixed numbers. Raw features are cached and
normalized using the oracle's saved training statistics. Initial oracle scores
are cached in memory across epochs because the oracle never changes.

## Training

Run from `SED_with_MultiTaskVAE`. The target class is inferred from the binary
oracle. Positive recordings contain that class in the metadata; every other
recording is negative. Training visits shuffled clips without class balancing.
Missing audio counts are printed and saved, and overlap between training and
validation is rejected.

```bash
CUDA_VISIBLE_DEVICES=0 .venv-clip/bin/python train_deletion_agent.py \
  --oracle-dir outputs/isolated-oracle-dog-ova-001 \
  --audio-dir ../data/desed_2022_full/audio/train/weak \
  --metadata ../data/desed_2022_full/metadata/train/weak.tsv \
  --validation-audio-dir ../data/desed_2022_full/audio/validation \
  --validation-metadata ../data/desed_2022_full/metadata/validation/validation.tsv \
  --hidden-units 64 \
  --max-steps 8 \
  --min-block-frames 1 \
  --max-block-frames 0 \
  --min-remaining-frames 1 \
  --length-penalty 0.2 \
  --action-penalty 0.02 \
  --reward-epsilon 0.000001 \
  --gamma 1.0 \
  --value-weight 0.5 \
  --entropy-weight 0.01 \
  --gradient-clip 1.0 \
  --learning-rate 0.0001 \
  --epochs 100 \
  --patience 10 \
  --threshold 0.5 \
  --stop-threshold 0.5 \
  --seed 42 \
  --output-dir outputs/deletion-agent-dog-001
```

`--max-block-frames 0` imposes no extra maximum beyond preserving the remainder.
The minimum and maximum lengths constrain the learned choices; they do not set
a fixed block length. Frame bounds refer to log-mel frames, not waveform samples.

`--episodes-per-epoch 0` (default) visits all training clips once per epoch;
a positive value limits each epoch to that many shuffled clips at most.
`--validation-limit 0` uses the full validation set; a positive limit selects a
fixed seeded subset, recorded in the saved manifest. These limits are optional.

Validation runs the deterministic inference procedure and selects the checkpoint
with the highest mean discounted return (equal to ordinary return at gamma=1).
Validation labels are used only for evaluation. Initial and final BCE, precision,
recall, F1 and confusion counts are saved so edited performance can be compared
with the untouched oracle. Logs show per-epoch actor, weighted critic and entropy
contributions, mean return, deletion counts and elapsed time. Progress is printed
on separate lines during training and validation.

Outputs:

- `config.json`: model, game and training settings and oracle location.
- `data_manifest.json`: evaluated recordings, labels and unavailable filenames.
- `best.weights.h5`: best actor/critic weights.
- `history.json`: epoch losses, returns, metrics and timing.
- `best_validation.json`: best epoch, metrics and per-recording deletion traces.

Each run requires an empty/new output directory. Resume is not implemented.
Training processes episodes sequentially; oracle queries occur after every
sampled deletion. This first implementation does not batch multiple episodes.

## Inference

```bash
CUDA_VISIBLE_DEVICES=0 .venv-clip/bin/python predict_deletion_agent.py \
  --agent-dir outputs/deletion-agent-dog-001 \
  --audio /path/to/recording.wav \
  --output outputs/deletion-agent-dog-001/prediction.json
```

Multiple paths may follow `--audio`. No labels are accepted or used. The policy
stops when its stop probability reaches the saved stop threshold; otherwise it
chooses the highest-probability start, then the highest-probability conditional
endpoint. This factorwise greedy procedure is not a global joint-MAP search.
The game also stops on budget exhaustion or when no valid deletion remains.
The final class decision compares P_K with the separate classification threshold.
The critic is not used to select inference actions.

The oracle is queried on the original sequence and on each removed block and
remainder: 1+2K sequence evaluations for K deletions. The JSON contains initial
and final scores, the final binary decision, removed original frame intervals
and oracle responses. Rewards are null because ground truth is unavailable.
Ranges are half-open `[start, end)` in original feature-frame indices; they are
not exact event timestamps. `--oracle-dir` can relocate the same frozen oracle
after moving files; threshold flags can override the saved inference settings.

## Modules

- `deletion_agent/environment.py`: interval constraints, edits, evidence, reward.
- `deletion_agent/policy.py`: recurrent actor/critic and conditional decisions.
- `deletion_agent/learning.py`: rollout and policy-gradient update.
- `deletion_agent/experiment.py`: evaluation and checkpoint loading.
- `train_deletion_agent.py`: training entry point.
- `predict_deletion_agent.py`: label-free inference entry point.
