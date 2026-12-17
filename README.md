# Flow-balanced RL for two-agent math reasoning (Team 12)

Course project for *Optimization*, Team 12.

We train one LLM to solve math problems in two roles that take turns:

* a **high-level agent** that decides *what to do next* ("check this step", "try another idea", "finish"), and
* a **low-level agent** that *does the actual math* for that turn.

This two-agent setup comes from **ReMA** (Wan et al., 2025), which trains it with GRPO.
Our project changes two things:

1. **Intents.** Every high-level turn starts with one of six tags
   `<action>idle|continue|exploration|backtracking|verification|finalize</action>`.
   The sequence of tags of a solution (e.g. `E V V F`) is its *intent structure*.
2. **Objective.** Instead of a policy-gradient loss we fit the policy with a
   GFlowNet-style **flow-balance loss**. The target distribution is the same as in
   KL-regularized RL, $\pi^*(\tau) \propto \pi_{ref}(\tau)\, e^{r(\tau)/\beta}$:

   $$\mathcal{L}(\tau) = R_0^2 + \frac{\alpha}{T}\sum_{t=1}^{T} R_t^2,\qquad
   R_t = \log F_\phi(s_t) + \log\frac{\pi_\theta(\tau_{t:})}{\pi_{ref}(\tau_{t:})} - \frac{r(\tau)}{\beta}$$

   $R_0$ is the trajectory-balance residual from the prompt (with $F_\phi(s_0)=Z(x)$).
   $R_t$ is the same residual starting right after the $t$-th intent tag.
   $F_\phi$ is a small MLP on the frozen reference model's hidden states.
   With $\alpha=0$ this is plain trajectory balance (TB).

   On top of that we add **intent structure replay**: a fraction $\varepsilon$ of the
   rollouts of a question are forced to follow an intent structure that already
   solved that question before. Only the tags are fixed; the text is generated again.

Our report (`Team_12_report.pdf`, submitted separately) describes the method, the setup and the results.

## Repository layout

```
twoagent/                our code (rebuilt from ReMA's two-agent multi-turn trainer)
  prompts.py             system prompts of the two agents, intent tags
  rollout.py             multi-turn vLLM rollout + packing into one token row per role
  objectives.py          flow-balance loss (TB + per-intent terms), flow head, GRPO baseline loss
  actor.py               log-probs, reference features, policy update
  replay.py              intent structure replay buffer
  reward.py              binary reward with math-verify
  workers.py             Ray/FSDP worker (policy + vLLM, frozen reference)
  trainer.py             training loop, validation (avg@n / pass@n), logging, checkpoints
  main.py                entry point (Hydra)
  config/train.yaml      all hyper-parameters (defaults = our 7B setting)
scripts/                 SFT, training, sweeps, evaluation, smoke test
tools/                   summarize.py (result table), plot_metrics.py (curves)
data/                    training / evaluation data (parquet)
verl/                    vendored veRL 0.7.0.dev (training framework used by ReMA and us)
```

## Setup

Linux x86_64, Python 3.12, NVIDIA GPUs with a driver for CUDA 12.8 or newer.
We tested this repository on RTX PRO 6000 GPUs (PyTorch 2.8.0 + CUDA 12.8, vLLM 0.11.0).
The full-scale runs in the report used A100-80GB GPUs.

```bash
bash install.sh .venv          # creates the venv and installs requirements.txt + flash-attn
source .venv/bin/activate
```

With plain pip this takes about 20 minutes and needs about 12 GB of disk for the venv
(we checked it in a fresh venv; `pip check` reports no broken requirements).

All scripts add the repository root to `PYTHONPATH`, so nothing else needs installing.

## Data

| file | rows | used for |
|---|---|---|
| `data/math_train.parquet` | 8,523 | RL training: MATH train, levels 3–5 (same split as ReMA) |
| `data/math500.parquet` | 500 | validation during training |
| `data/math_test.parquet` | 3,251 | final evaluation: GSM8K, MATH500, GaoKao23, Minerva, OlympiadBench, AIME25, AMC23 (+ AIME24) |
| `data/sft_intent.parquet` | 2,332 | intent SFT: 817 LIMO solutions rewritten as two-agent conversations with intent tags (one row per agent view) |

The RL files use the format from ReMA: `question`, `reward_model.ground_truth`, and `subset`, which names the benchmark.

## How to run

Everything runs on a single node. The full 7B experiments use 8 GPUs (80 GB).

**0. Smoke test (~5 min on 2 GPUs).** This checks the whole pipeline: 3 steps on 8 problems,
4 rollouts each, validation on 16 MATH500 problems, then a checkpoint is saved.

```bash
MODEL=/path/to/qwen2.5-1.5B-Instruct-Intent N_GPUS=2 bash scripts/smoke_test.sh
MODEL=... N_GPUS=2 ALPHA=0 bash scripts/smoke_test.sh                  # TB objective
MODEL=... N_GPUS=2 OBJECTIVE=grpo EPS=0 bash scripts/smoke_test.sh     # ReMA / GRPO objective
MODEL=... N_GPUS=2 OBJECTIVE=grpo EPS=0 bash scripts/smoke_test.sh algorithm.use_intents=false  # + ReMA's prompts
```

Extra arguments of all scripts are Hydra overrides (the last value of a key wins).

**1. Intent SFT.** Teach the base model the two-agent format with intent tags.

```bash
BASE_MODEL=Qwen/Qwen2.5-7B N_GPUS=8 bash scripts/sft_intent.sh
# -> checkpoints/sft_intent/global_step_*/huggingface
```

For the 1.5B sweeps and the smoke test, run the same script with
`BASE_MODEL=Qwen/Qwen2.5-1.5B-Instruct`.

**2. RL training** (250 steps, 128 problems × 16 rollouts per step).

```bash
MODEL=checkpoints/sft_intent/global_step_XXX/huggingface bash scripts/train_flow.sh      # ours
MODEL=<start checkpoint> bash scripts/train_rema_grpo.sh                                 # ReMA baseline
```

The variants in the report:

| report | command |
|---|---|
| Ours | `bash scripts/train_flow.sh` |
| TB only | `bash scripts/train_flow.sh algorithm.alpha=0` |
| Ours without replay | `bash scripts/train_flow.sh algorithm.replay_fraction=0` |
| GRPO + intents (ReMA objective, same start point as ours) | `INTENTS=true bash scripts/train_rema_grpo.sh` |
| ReMA (its own prompts, no intents) | `bash scripts/train_rema_grpo.sh` |
| α sweep (1.5B) | `MODEL=<1.5B intent model> bash scripts/sweep_alpha.sh` (α ∈ {0, 0.1, 0.2, 0.5}) |
| ε sweep (1.5B) | `MODEL=<1.5B intent model> bash scripts/sweep_replay.sh` (ε ∈ {0, 0.1, 0.25, 0.5}) |

The single-turn baselines in the main table (GRPO, FlowRL) and the bootstrapped
SubTB variant were run with other code and are not part of this repository.

Each run writes to `runs/<experiment_name>/`:
`metrics.jsonl` (one line per step), `val_generations/` (all validation samples)
and `global_step_*/actor/huggingface` (HF weights only, loadable by vLLM / transformers).

**3. Evaluation** (16 samples per problem, temperature 0.6, avg@16 and pass@16).

```bash
MODEL=runs/flow_7b/global_step_250/actor/huggingface NAME=eval_flow_7b bash scripts/eval.sh
python tools/summarize.py runs/eval_*                        # table, one row per run
python tools/plot_metrics.py runs/sweep_alpha_* --keys train/acc val/avg@16/MATH500 --out alpha.png
```

## Main hyper-parameters (`twoagent/config/train.yaml`)

| | value | |
|---|---|---|
| `algorithm.objective` | flow | `flow` (ours) or `grpo` (ReMA's objective) |
| `algorithm.alpha` | 0.2 | weight of the per-intent residuals (0 = TB) |
| `algorithm.beta` | 3.0 | reward temperature |
| `algorithm.replay_fraction` | 0.25 | ε, share of rollouts that follow a replayed intent structure |
| `algorithm.use_intents` | true | false = ReMA's original prompts (GRPO only) |
| `worker.actor.optim.lr` | 1e-6 | policy learning rate (AdamW, constant, grad-norm clip 1.0) |
| `worker.actor.optim.flow_head_lr` | 1e-4 | flow-head learning rate |
| `data.train_batch_size` × `worker.rollout.n` | 128 × 16 | problems × rollouts per step |
| `worker.actor.ppo_mini_batch_size` | 64 | problems per optimizer step (2 updates per batch) |
| `worker.rollout.max_num_turns` | 30 | max turns per agent |
| `worker.rollout.response_length` | 512 | max tokens per turn |

## Notes and known limitations

* This is a compact rebuild of our training code on top of ReMA. The full-scale
  numbers in the report were obtained with the same algorithm and hyper-parameters
  using our original research code base. With this repository we checked the full
  pipeline with short runs (smoke test above). One 7B run takes about two days
  on 8 A100-80GB GPUs (≈670 s per step × 250 steps).
* The ReMA baseline uses ReMA's loss: GRPO advantages with turn-level ratio
  clipping. It has no KL term, the same as ReMA's default. With
  `algorithm.use_intents=false` it also uses ReMA's original prompts.
* We only use verifiable math rewards (binary, math-verify).
* The intent tags are a fixed list of six, and the model has to learn them by SFT first.
* Not implemented yet: resuming from a checkpoint (optimizer, dataloader and
  replay-buffer state), multi-node training, sequence parallelism, and the
  bootstrapped SubTB objective that we compare against in the report.
* The frozen reference model keeps its RoPE frequencies in fp32. A plain
  `model.to(bfloat16)` would round them and make the reference score long
  conversations slightly differently from the policy.

## Acknowledgements

* ReMA (Wan et al., 2025, *ReMA: Learning to Meta-think for LLMs with Multi-agent
  Reinforcement Learning*): two-agent setup, multi-turn rollout, data.
  [code](https://github.com/qiaodan-cuhk/ReMA-public), Apache-2.0.
* veRL ([volcengine/verl](https://github.com/volcengine/verl), Apache-2.0): FSDP + vLLM training framework.
* LIMO (Ye et al., 2025): source problems and solutions of the intent SFT data.
* Trajectory balance / sub-trajectory balance (Malkin et al., 2022; Madan et al., 2023), FlowRL (Zhu et al., 2025).

See `NOTICE` for licenses.
