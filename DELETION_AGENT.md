# Oracle-guided deletion agent

This documents the previous block-deletion formulation. The new episodic
single-frame formulation is documented in [FRAME_AGENT.md](FRAME_AGENT.md).

This implements a shared, class-conditioned sequential deletion policy. Each
episode is a recording-class pair: the policy receives the target class and
learns edits using that class's weak label and frozen oracle score. A multi-label
oracle supplies class logits. Its saved clip-loss setting determines whether
scores use sigmoid (default) or softmax (the optional normalized-label KL mode).
The same policy learns across all selected classes; it does not combine class
rewards into a joint deletion trajectory. The oracle is required at inference.
The implementation is separate from the clip/SED training scripts.

## Game and reward

For a selected target class c, let the original log-mel sequence have T frames. At decision k, the policy sees
the current sequence, its frame positions in the original sequence, oracle
scores, a learned target-class embedding and its recurrent memory. It either stops or selects a start and an
inclusive endpoint. The length is learned through the endpoint distribution;
it is not fixed. After deletion the left and right pieces are concatenated.
Later blocks may cross the joins introduced by earlier deletions. The trace
preserves original frame indices, including disconnected original ranges.

For target class c, the oracle scores the removed block (q_k) and remaining
sequence (p_k). Other class outputs do not enter this episode's reward:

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
decisions. A learned embedding identifies the target class and conditions the
stop, start, endpoint and critic heads through this recurrent context. Its inputs include pooled audio features and eleven summaries:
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
through recurrent memory. One optimizer update follows each complete recording-class episode.
There is no dropout between sampling and replay. The oracle is frozen and all
its outputs enter the agent as fixed numbers. Raw features are cached and
normalized using the oracle's saved training statistics. Initial oracle scores
are cached in memory across epochs because the oracle never changes.

## Training

Run from `SED_with_MultiTaskVAE`. By default all labels exposed by the oracle
are used; `--classes Dog Speech` selects a subset. The oracle directory can
contain `oracle.json`, or it can be a standard clip-classifier run with
`best.keras`, `config.json` and `normalization.npz`. The model must have one
(batch, classes) clip-logits output, not frame logits or multiple task outputs.
A binary oracle remains supported as a one-class special case.

Positive recording-class pairs contain the target class in the metadata; all
other pairs are negative. With N recordings and C selected classes, training
shuffles all N*C pairs. Every class receives one episode on every recording,
including its absent examples. This balances class identities, not the counts
of positive versus negative labels. Audio recordings themselves are not multiplied.
Missing audio counts are printed and saved, and overlap between training and
validation is rejected.

```bash
CUDA_VISIBLE_DEVICES=0 .venv-clip/bin/python train_deletion_agent.py \
  --oracle-dir outputs/multilabel-oracle-001 \
  --audio-dir ../data/desed_2022_full/audio/train/weak \
  --metadata ../data/desed_2022_full/metadata/train/weak.tsv \
  --validation-audio-dir ../data/desed_2022_full/audio/validation \
  --validation-metadata ../data/desed_2022_full/metadata/validation/validation.tsv \
  --hidden-units 64 \
  --class-embedding-units 16 \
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
  --output-dir outputs/deletion-agent-all-classes-001
```

`--max-block-frames 0` imposes no extra maximum beyond preserving the remainder.
The minimum and maximum lengths constrain the learned choices; they do not set
a fixed block length. Frame bounds refer to log-mel frames, not waveform samples.

`--episodes-per-epoch 0` (default) visits all recording-class pairs once per
epoch; a positive value caps the number of shuffled pairs, not recordings.
`--validation-limit 0` uses the full validation set; a positive limit selects a
fixed seeded subset of recordings, recorded in the saved manifest. All selected
classes are evaluated for each of those recordings. These limits are optional.

Validation runs the deterministic inference procedure over all validation
recording-class pairs. The checkpoint with the highest mean discounted return
across those pairs is selected (ordinary mean reward at gamma=1). Every class
has the same number of validation episodes, so this also equals the mean of
the per-class mean rewards.
Validation labels are used only for evaluation. Initial and final BCE, precision,
recall, F1 and confusion counts are saved globally and per class. Micro-F1 pools
all recording-class decisions; macro-F1 averages the per-class F1 values. Logs
include per-class reward, F1 and FP/FN counts. Logs show per-epoch actor, weighted critic and entropy
contributions, mean return, deletion counts and elapsed time. Progress is printed
on separate lines during training and validation.

Outputs:

- `config.json`: model, game and training settings and oracle location.
- `data_manifest.json`: evaluated recordings, labels and unavailable filenames.
- `best.weights.h5`: best actor/critic weights.
- `history.json`: epoch losses, returns, metrics and timing.
- `best_validation.json`: best epoch, metrics and per-recording deletion traces.

Each run requires an empty/new output directory. Resume is not implemented.
Training processes recording-class episodes sequentially; oracle queries occur after every
sampled deletion. This first implementation does not batch multiple episodes.

## Inference

```bash
CUDA_VISIBLE_DEVICES=0 .venv-clip/bin/python predict_deletion_agent.py \
  --agent-dir outputs/deletion-agent-all-classes-001 \
  --audio /path/to/recording.wav \
  --output outputs/deletion-agent-all-classes-001/prediction.json
```

Multiple paths may follow `--audio`. No labels are accepted or used. By default
each recording is processed independently for every class learned by the agent.
`--classes Dog Speech` restricts inference to selected learned classes. Each
class starts from the original recording with fresh evidence and recurrent
memory, and can choose a different sequence of deletions. The final score vector
therefore comes from separate class-specific trajectories, not a single edited
recording shared across classes. The policy
stops when its stop probability reaches the saved stop threshold; otherwise it
chooses the highest-probability start, then the highest-probability conditional
endpoint. This factorwise greedy procedure is not a global joint-MAP search.
The game also stops on budget exhaustion or when no valid deletion remains.
The final class decision compares P_K with the separate classification threshold.
The critic is not used to select inference actions. Single-class policies retain
their original architecture; existing version-one binary-agent checkpoints can
still be loaded. A new multi-class policy has an additional learned embedding
and must be trained as a new run.

The original recording's complete oracle score vector is computed once and
cached across its class episodes. Removed-block and remainder scores are queried
after each class-specific deletion. With K_c deletions for class c, inference
uses 1 + 2*sum_c K_c oracle sequence evaluations per recording. The JSON contains one result per recording-class pair, with the target class,
initial and final scores, the final binary decision, removed original frame
intervals and oracle responses. Rewards are null because ground truth is unavailable.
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
