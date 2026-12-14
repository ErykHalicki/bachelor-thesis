# Agent RL loop: plan

One command runs the whole loop for a number of rounds:

```
python main.py run=agent_rl_genesis          # sim, eryk-pc
python main.py run=agent_rl_real             # real arm, harness on zima
```

Each round does four things:
1. **Collect** episodes with the current agent (base model plus the latest adapter).
2. **Retrain the critic** V(s, g) on all data so far.
3. **Update the agent** with the configured update rule (PPO by default), using advantages from the fresh critic, computed on the fly.
4. **Evaluate.**

Each stage is also a task you can run on its own. The update rule and the advantage estimator are config choices (see Update rules), so you can compare training methods without touching code. The loop runs on eryk-pc for testing, and on rented GPUs (1× H100, 2× 5090, A100 80 GB) by changing one placement config.

## Status

- **Built and run on Qwen4-35B:** the transcript dataset, the VLM agent with its backends, the update rules, the advantage estimators, the policy update task, their configs, and the environment setup script. Measurements are under Results.
- **Not built:** the harness change that records the model's text and reasoning, the agent runner, the llama.cpp lifecycle, the TRL critic and the outer loop.

## Pieces

| Piece | Where | Layer |
|---|---|---|
| Harness: record the model's text and reasoning | `experiments/agent/server.py`, `api.py` (+ the lerobot fork's language row) | experiments |
| Agent runner: plays episodes against the harness through an OpenAI-compatible model client | `experiments/agent/runner.py` (task `agent_rollout`) | experiments |
| llama.cpp server lifecycle: start with base + adapter, stop to free the GPU | `experiments/agent/llama_server.py` | experiments |
| Transcript dataset: episodes → messages, images, per-call frame indices | `datasets/agent_transcripts.py` | datasets |
| VLM agent policy: model, LoRA, chat template, token log-probs | `algorithms/vlm_agent.py` | algorithms |
| Update rules: PPO, GSPO, REINFORCE, AWR, filtered SFT, SFT | `algorithms/vlm_objectives.py` | algorithms |
| Backends: loading and placing the base model; the separate vision tower | `algorithms/vlm_backends/{hf,unsloth,qwen4_vision}.py` | algorithms |
| Environment: pinned versions and patches to Unsloth | `scripts/agent_train/{setup_env.sh,constraints.txt,patches/}` | scripts |
| Critic: TRL on hindsight-relabeled frames | GenericModel config `configs/algorithm/gc_trl.yaml` (+ the TRL loss and (i, k, j) sampling) | algorithms, datasets |
| Advantage estimators: one-step, n-step, GAE-style, success | `experiments/agent/advantages.py` | experiments |
| Policy update task | `experiments/agent/finetune.py` (task `agent_finetune`) | experiments |
| The RL loop: rounds of the four stages, resumable | `experiments/agent/rl.py` (task `agent_rl`) | experiments |

## Harness fix: record the model's text and reasoning

Today the transcript holds only the tool calls and their results. The model's own output (its reasoning, and the text before and between calls) isn't recorded, and training needs exactly what the model generated.

`execute_code(code)` stays as it is: it runs code and nothing else. The model's output is recorded separately:
- **Before each `execute_code`,** the client calls `log_message("assistant", content, reasoning)` with the text and reasoning the model produced before that call. The server writes it as its own assistant row. `execute_code` then writes the tool-call row and the result row, as it does now.
- **Text-only replies** use the same `log_message` call with no tool call after it.
- **Schema:** `log_message` takes an optional `reasoning`, and the language row gets a `reasoning` field in our lerobot fork, next to `role`, `content`, `style`, `camera` and `tool_calls`.
- **Who sends what:** the Qwen runner sends llama.cpp's `reasoning_content` and `content`. The MCP client sends whatever text Claude Code gives it. Claude's hidden reasoning isn't available.
- **Old recordings** without the field still load, with `reasoning = None`.

## Agent runner: `experiments/agent/runner.py`

The client plan step 1.3 called for, as a task (`agent_rollout`):
- It opens an `agent` session on the harness at `rollout.harness` (an address), so the same runner drives Genesis on eryk-pc or the real arm on zima.
- It talks to any OpenAI-compatible endpoint: the llama.cpp server or a frontier API.
- Thinking is on: the model's reasoning is generated, recorded and trained on, and never edited out of the context.
- **Per episode:** get a goal from the goal source, call `start_episode`, then for each model turn call `log_message("assistant", content, reasoning)` and then `execute_code(code)` if the turn called the tool. It applies the nudge and the token budget from the main plan and ends with `done`, a timeout or too many text-only replies.
- **Goal sources** (`rollout.goals`):
  - `sim`: the harness's own goal render;
  - `dataset`: a frame from earlier recordings, reachable from the current scene (reset-free practice);
  - `operator`: a person sets up and photographs the goal.
- **Optional:** with `rollout.log_sampler_logprobs`, the runner also records llama.cpp's token log-probs, to measure the gap between the sampler and the trainer.

## llama.cpp lifecycle: `experiments/agent/llama_server.py`

The loop starts `llama-server` as a subprocess, with the base GGUF, `--lora <round adapter>`, `--jinja` and the placement flags, waits until it's healthy, and stops it before training. On eryk-pc that's required, because the V100 can't serve and train at once. On a big rented GPU it's optional: `rl.keep_server: true` skips the restart and hot-swaps the adapter instead.

## Dataset: `datasets/agent_transcripts.py`

One sample is one episode, with:
- **Messages** in OpenAI format, rebuilt from `language_events`:
  - the system prompt;
  - the first observation: its text, then the goal image and each camera's first frame, exactly as the model got them (`views/<hash>.jpg`);
  - each assistant turn: an assistant text row directly followed by an assistant tool-call row, with no tool result between them, came from one model turn and is merged into one message (`reasoning`, `content`, `tool_calls`). The chat template then reproduces the exact sequence the model generated: reasoning, text, then the call;
  - each tool result, with its `show()` images loaded from `views/`.
- **Call frames:** for each assistant turn with a call, the frame index before the call ran and after it returned. These are the s and s′ of that call.
- **The outcome:** the model's own `done(success)` claim from the transcript, and the judged outcome from LeRobot's `next.success` on the episode's last frame (none for practice episodes recorded without a judge).
- **Selection:** which datasets (a list of roots: rounds, demos), and a split by episode.
- **Token budget:** training always backprops through the whole episode, so `max_tokens` defaults to no limit; an episode over a set `max_tokens`, or one that runs out of memory, stops the run with its name and length. Cutting at the last call boundary that fits (`over_budget: cut`) or skipping (`over_budget: skip`) is an explicit opt-in.

It holds no advantages: those depend on the critic, which changes every round.

## Update rules

The update has two independent parts. Each is a small registry selected in config:
- the **advantage estimator** turns critic values into one advantage per assistant turn;
- the **objective** turns per-token log-probs and those advantages into a loss.

### Advantage estimators: `experiments/agent/advantages.py`

```yaml
advantages:
  source: critic          # critic | success | uniform | random
  estimator: one_step     # one_step | n_step | gae
  n: 3                    # n_step
  lam: 0.9                # gae
  time_cost: 1.0          # weight on k, the call's robot seconds
  compute_cost: 0.0       # λ·cost, per call
  cost_kind: tokens       # constant | tokens | think_s
  terminal: true          # the last call pays V(s_final, g)
  normalize: batch        # batch | none
  clip: null              # clip |A| after normalizing
```

- `one_step`: A = V(s, g) − V(s′, g) − k, as in the main plan.
- `n_step` and `gae`: credit across calls within an episode, from the same values. This is the "credit across calls" item the main plan deferred.
- `success`: +1 for every call in a successful episode, −1 in a failed one. It runs every update rule before a critic exists.
- `uniform`: A = 1, for SFT.
- `random`: random advantages, for smoke tests of the policy-gradient rules.

The estimator runs in the experiment layer because it needs the critic and the frames. All the estimators share one critic pass over the round.

### Objectives: `algorithms/vlm_objectives.py`

Each objective is a function

```
loss(logp, logp_old, logp_ref, adv, mask, cfg) -> (loss, metrics)
```

over per-token tensors. `adv` is each turn's advantage broadcast to its tokens. Each objective also declares which inputs it needs (`needs_old`, `needs_ref`), so the preparation pass computes only those.

```yaml
objective:
  name: ppo               # ppo | gspo | reinforce | awr | filtered_sft | sft
  lr: null                # per-rule learning rate; ppo, gspo and reinforce set 1e-5
  clip_eps: 0.2           # ppo, gspo
  clip_eps_high: null     # asymmetric clip (DAPO-style); null = same as clip_eps
  ratio_level: token      # ppo: token | turn (geometric mean over the turn's tokens, GSPO-style)
  beta: 1.0               # awr temperature
  max_weight: 20          # awr
  keep: top_frac          # filtered_sft: top_frac | positive
  frac: 0.3
  kl: {coef: 0.0, estimator: k3}     # KL to the starting model (adapter off)
  entropy_coef: 0.0
  loss_agg: token_mean    # token_mean | turn_mean | episode_mean
  epochs: 2               # passes over the round's data
  target_kl: 0.05         # stop an epoch early past this KL to π_old (null for Qwen4: under its noise floor)
  tis_clip: null          # truncated importance weight for the sampler/trainer gap (not implemented yet)
  on_policy: true         # false lets off-policy-tolerant rules use older rounds
  rounds_window: 1        # rounds of data when on_policy is false
```

The rules:
- **`ppo`:** clipped ratio per token, with each turn's advantage on all of its tokens. With `ratio_level: turn` the ratio is the geometric mean over the turn's tokens, which is the GSPO variant, so it doesn't compound into the 82% clipping a per-call product gave.
- **`gspo`:** `ppo` with `ratio_level: turn`, as its own name for clarity.
- **`reinforce`:** −A·logπ, one epoch, no ratio.
- **`awr`:** −min(exp(A/β), max_weight)·logπ. Tolerates off-policy data, so it can use `rounds_window` > 1.
- **`filtered_sft`:** plain NLL on the top fraction of calls by A, or on those with A > 0.
- **`sft`:** plain NLL on every assistant token (A = 1). For overfitting and smoke tests.

Shared knobs:
- **KL penalty to the starting model.** One extra forward pass with every `lora_B` zeroed in place and restored afterwards, so there's no second copy of the model and the pass runs the policy's exact code path. PEFT's `disable_adapter` is not used: it takes a different numerical path, which moved log-probs by 0.047 nats on average before any update. The coefficient defaults to 0, and the main plan ablates it.
- **Entropy bonus.** Not available on the Unsloth backend, whose output head returns log-probs only.
- **Loss aggregation:** per token, per turn or per episode, which changes how long calls are weighted against short ones.
- **`target_kl` has to sit above the noise floor** (see Results): the measured KL to π_old is already 0.03–0.08 after one small update, so the Qwen4 config turns it off (`target_kl: null`).

Adding a rule is one function and one registry entry.

## Critic

**Inputs:** any number of cameras, plus a goal given as images from the same cameras. Nothing ties it to this rig's two cameras, so it can be pretrained on other datasets (Open X-Embodiment or similar) and then fine-tuned on ours. The camera set is read from each dataset's features. The model encodes every view with a shared encoder and pools them, so the camera count can differ between datasets.

**Pretraining (round 0):** train to convergence on a demonstration set before the loop starts. The set is undecided (human teleop, agent episodes, open datasets) and outside this work. The loop takes the result as `rl.critic.init`.

**Per round:** fine-tune from the previous critic for `rl.critic.steps` steps on a mixture of this round's data and all older data. How the two are weighted (`rl.critic.new_data_weight`) is undecided, so it's a knob.

`gc_trl` is a GenericModel config trained by `TrainingMixin`, run by the loop as a sub-experiment with the `rl.critic` config subtree. Two additions it needs:
- the TRL loss in `algorithms/rl_losses.py`;
- (i, k, j) triple sampling within a trajectory in `datasets/samples.py`.

**Use:** at the start of the policy stage, the frozen critic computes V at every call's s and s′ for the round, and the estimator turns those values into advantages. They stay in memory for the epochs: one number per call, nothing on disk. The critic is small next to the VLM. It sits on the same device, or on the CPU when the VLM needs every GPU byte, and its observation format comes from its own config.

## Algorithm: `algorithms/vlm_agent.py`

`VLMAgent(BaseAlgorithm)`. It knows nothing about critics, datasets or update rules. It provides:
- `token_logprobs(batch, adapter=True)`: renders the messages with the processor's chat template and returns the log-prob of every assistant token (reasoning, text and call), tagged with its turn. `adapter=False` gives the starting model's log-probs, for the KL term.
- `loss(batch)`: calls `token_logprobs`, then the configured objective from `vlm_objectives.py`, with the advantages and old log-probs carried in the batch.
- `optim_params()`: the LoRA parameters only.
- `save_adapter(dir)` and `export_gguf_adapter(dir)`: a PEFT adapter, plus a GGUF LoRA for `llama.cpp --lora`.

**Backends** (`algorithm.backend`) return the model with LoRA attached:
- `hf`: transformers + PEFT, optionally bitsandbytes NF4. For small or older models and any GPU.
- `unsloth`: Unsloth's packed GGUF loader (`gguf_file`), with its offloaded gradient checkpointing and layer offload. All Unsloth-specific code stays here. Three things it adds for Qwen4:
  - **Vision.** The GGUF loads text-only, so `qwen4_vision.py` builds the frozen vision tower from llama.cpp's `mmproj` file (fp32) and feeds image embeddings and their positions into the model.
  - **Output head.** Log-probs come straight from the packed head weights in vocabulary chunks, so there's never a tokens × vocabulary matrix.
  - **Router precision.** `router_fp32: true` scores the expert routers in fp32, as llama.cpp does.

**Placement** (`algorithm.placement`) is the only thing that changes between machines. Unsloth's offload needs every layer on one GPU, so there is no per-device memory map:

```yaml
placement:
  offload: 36                # layers kept off the GPU: auto | N | 0
  plan_seq_length: 8192      # the longest episode in tokens; the run stops if one is longer
  plan: {}                   # derive the long-episode placement from plan_seq_length (null: off)
  offload_dir: null          # disk tier for layers that don't fit in RAM
  host_limit: null           # cap on host RAM for offloaded layers
  compute_device: 0          # the GPU that trains when several are visible
  vision_device: cuda:1      # the vision tower's device
  head_device: cuda:1        # the output head's device
  env: {CUDA_VISIBLE_DEVICES: "1,0"}   # set before CUDA starts; also carries UNSLOTH_* knobs
```

- **eryk-pc** (above): the V100 trains and the 2060 holds the vision tower and the output head. `plan` splits the other layers and the gradient checkpoints between V100 memory, pinned RAM and the disk for the given episode length (see Results). Under Slurm the 2060 is device 0, so `env` swaps the order.
- **One 80 GB card:** `offload: 0`, `plan: null`, no `env`, `vision_device` and `head_device` null.
- **2× 5090:** the same plus `device_map: auto`. Not run yet.
- **A Slurm node with V100s:** the eryk-pc block without the second card. Not run yet.

No DDP.

**LoRA:** `r`, `alpha`, `targets`, `attention_modules`, `experts`, `max_trainable`, `vision: false`. The Qwen4 defaults follow Unsloth's recipe: rank 16 on the attention and Gated DeltaNet projections (14.3M parameters). `experts: true` adds 942M parameters and 9.4 GiB. `max_trainable` fails the load if the targets reach more parameters than intended.

## Policy update task: `experiments/agent/finetune.py`

This task is the policy stage of the loop, and also runs on its own. It knows no update rule by name:
1. **Build** the dataset (this round, or `rounds_window` rounds when the objective allows off-policy data), the VLM agent with the adapter that collected the data, and this round's critic if `advantages.source: critic`.
2. **Preparation pass,** with no gradients:
   - advantages from the estimator;
   - π_old per generated token from the trainer's model, if the objective needs it. Never take π_old from llama.cpp. The pass runs in the same mode and layout as the training forward, so the ratio starts within 1e-4 of 1;
   - the reference log-probs (`lora_B` zeroed in place), if the KL coefficient is above 0.
   All of it stays in memory.
3. **Epochs:** `objective.epochs` passes over the data in shuffled minibatches of `episodes_per_minibatch`. Each micro-batch is one episode, and gradients accumulate over a minibatch before the optimizer step. An epoch stops early past `objective.target_kl`.
4. **Optimizer:** AdamW on the LoRA parameters, warmup then a constant LR, gradient clipping, and fp16 (V100) or bf16. In fp16 the loss scaler starts at 1024, because the default 65536 overflowed.
5. **Log:** loss, the objective's own metrics (clip fraction, KL to π_old and to the starting model, ratio statistics, the weight distribution for AWR), the distribution of A, tokens/s, s/step, peak VRAM and RAM, and skipped episodes.
6. **Save** the PEFT adapter first, then export the GGUF LoRA with Unsloth's exporter. An export failure is reported and doesn't lose the adapter.

## The loop: `experiments/agent/rl.py`

```
outputs/agent_rl/<run>/
  round_000/  data/  critic/  adapter/  eval.json  DONE markers per stage
  round_001/  ...
```

For `round in range(rl.rounds)`:
1. **collect:** start llama-server with the previous adapter (none in round 0), run `agent_rollout` for `rl.episodes_per_round` episodes into `round_n/data`, then stop the server.
2. **critic:** fine-tune from the previous critic (the pretrained one in round 0) for `rl.critic.steps` steps on this round's data mixed with older data, and save it to `round_n/critic`.
3. **policy:** run `agent_finetune` with this round's critic, starting from the previous adapter, and save to `round_n/adapter`.
4. **eval:**
   - From this round's episodes: success rate (the sim's privileged check, or human labels on the real arm), robot seconds to the goal, calls and tokens per episode.
   - The critic's honesty gap: mean V(s₀, g) against the time actually spent.
   - The adapter's log-prob shift on high-A against low-A calls.

**Resuming:** the loop skips every stage that has a DONE marker, so a crash or a Slurm time limit costs one stage at most. Round 0's collect stage can be replaced by pointing it at existing recordings (`rl.seed_data`).

**One wandb run** covers the whole loop, with each stage's metrics stepped by round. Comparing training methods means one run per objective, e.g. `-m algorithm.objective.name=ppo,gspo,awr`, run one after another on eryk-pc.

## Configs

```
configs/algorithm/vlm_agent_common.yaml        LoRA, placement, backend, objective defaults
configs/algorithm/vlm_agent_qwen4_35b.yaml     unsloth, UD-Q4_K_XL GGUF, mmproj vision tower
configs/algorithm/vlm_agent_qwen_small.yaml    hf, Qwen3.5-0.8B, for smoke tests
configs/algorithm/objective/{ppo,gspo,reinforce,awr,filtered_sft,sft}.yaml
configs/dataset/agent_transcripts.yaml         roots, token budget, split
configs/experiment/agent_finetune.yaml         lr, episodes_per_minibatch, advantages
configs/run/agent_finetune_small.yaml          small model
configs/run/agent_finetune_qwen4.yaml          Qwen4-35B with the eryk-pc placement
scripts/slurm/local/agent_finetune.sbatch      the Slurm job on eryk-pc
```

Not written yet: `configs/algorithm/gc_trl.yaml` (the critic), `configs/experiment/agent_rl.yaml` and the `configs/run/agent_rl_*.yaml` run configs.

Switching rules is `algorithm/objective=awr` on the command line, and any knob is still an override (`algorithm.objective.clip_eps=0.1`).

## Dependencies

The training stack is the `agent-train` extra in `pyproject.toml`, with exact versions (unsloth 2026.12.7, unsloth-zoo 2026.12.6, transformers 5.18.0, peft, bitsandbytes, gguf, torch 2.8–2.14). It is declared in conflict with `baselines` and `all`, so the main environment never resolves against it.

One command builds the environment:

```
bash src/thesis/scripts/agent_train/setup_env.sh [VENV]      # default <repo>/.venv-agent-train
```

- It picks the CUDA 12.6 torch build when any GPU is older than sm_80 and the default build otherwise.
- It installs the extra with the versions in `constraints.txt`, repairs torchvision, and applies the patches in `patches/`. Each patch is idempotent.
- It ends by running a real Triton kernel on the GPU, so "ok" means the kernels work.
- `uv lock` fails on this repo with or without the extra, so `uv sync --extra agent-train` is not the path.

The patches to Unsloth:

| Patch | What it does |
|---|---|
| 01 | Plans the model on the meta device. Planning otherwise allocated the 20B-parameter n-gram table in RAM |
| 02 | Compiles Triton kernels at a lower optimization level on sm_70, where they failed at launch |
| 03 | A second GPU as a layer cache. Not useful on eryk-pc |
| 04 | Pins every offloaded layer in RAM (`UNSLOTH_PIN_RESIDENT_ARENA`, `UNSLOTH_PIN_RESERVE_GB`) |
| 05 | Routes the Gated DeltaNet kernels to Unsloth's PyTorch implementation on sm_70, in 2048-token segments (`UNSLOTH_GDN_SM70_TORCH`) |
| 06 | Query-chunked attention for the sparse-attention layers on sm_70 (`UNSLOTH_QSA_SDPA_CHUNK`); gradient checkpoints tiered across V100 memory, RAM and, as a last resort, NVMe (`UNSLOTH_GC_STASH_TIERED`) |

## Testing on eryk-pc

This work is the fine-tuning pipeline, tested by fine-tuning Qwen4-35B on eryk-pc. The rollout side at scale is not part of it: which sim tasks and goals, the Genesis setup during collection, the threshold for "goal reached", and the Qwen4 runner's success rate are all undecided.

**Test data:** a few dummy episodes recorded on the Genesis harness by a Claude Code subagent driving it through the MCP client (`scripts/agent_mcp.py`). They don't need to succeed: they just exercise the transcript format, the images and the call frames. Those episodes carry only what the MCP client sees (the calls and Claude's visible text), which is enough to test the pipeline. The Qwen runner's text and reasoning recording is covered by unit tests.

Each test runs through Slurm and is a gate for the next.

1. **Unit tests, no GPU:**
   - a synthetic `language_events` episode with reasoning and text rows becomes the right messages (text and call rows merged into one turn) and call frames, and cutting at a call boundary keeps whole turns;
   - the token mask covers exactly the assistant tokens of a small tokenizer's template, reasoning included, and each turn's advantage lands on its own tokens;
   - every objective on hand-made tensors: at ratio 1, `ppo`, `gspo` and `reinforce` give the same gradient; clipping engages where it should; `awr` caps its weights; `sft` ignores A;
   - the advantage estimators on a toy value sequence: `gae` with lam 0 equals `one_step`, and `n_step` with n = 1 equals `one_step`;
   - the harness records text and reasoning rows in order around the call rows.
2. **Small-model fine-tune** on the dummy episodes, as a fast end-to-end check of the code:
   - overfit them with `objective: sft`: the NLL goes near zero, and the GGUF LoRA loads in `llama.cpp --lora`;
   - one update each with `ppo`, `gspo`, `reinforce` and `awr`, using `advantages.source: success` or random advantages: the ratio is exactly 1 on the first minibatch, and every objective runs and logs its metrics.
3. **Qwen4-35B fine-tune** with the eryk-pc placement (UD-Q4_K_XL, Unsloth, offloaded to V100 + RAM + SSD). This answers:
   - whether sm_70 works at all (if not, try the 2060);
   - whether a full episode fits;
   - tokens/s and s/step on real episodes;
   - whether overfitting with `sft` drives the NLL down;
   - whether the GGUF LoRA serves in llama.cpp and changes the log-probs of the trained calls the same way the trainer saw. The check compares the log-prob change on the same calls in the trainer and in llama.cpp.
4. **A PPO update on Qwen4-35B** with dummy advantages: the preparation pass (π_old, and the reference model with the adapter off) and the epochs run within memory, with clip fraction and KL logged.

The critic, the full loop and Qwen4 rollouts come after this, once the tasks and goals are decided.

## Results

Measured on 2026-12-11 and 2026-12-12 with seven dummy Genesis episodes (about 4.5k tokens each, with images). Everything below is one episode per step unless it says otherwise.

**Raw timing, text only, seconds per step:**

| Tokens | eryk-pc train | eryk-pc score | A100 train | A100 score |
|---|---|---|---|---|
| 1,024 | 4.36 | 1.72 | 0.73 | 0.24 |
| 4,096 | 8.80 | 2.20 | 1.33 | 0.45 |
| 8,192 | 16.0 | 3.66 | 2.41 | 0.85 |
| 16,384 | 30.7 | 11.6 | 5.37 | 1.82 |
| 24,576 | 49.9 | 18.8 | not run | not run |
| 32,768 | out of V100 memory | 21.4 | 14.2 | 4.52 |
| 65,536 | not run | not run | 37.1 | 8.27 |

- eryk-pc is the V100 in fp16. Train is forward plus backward, and score is a no-gradient pass. Each row uses the placement planned for its length.
- Training time on eryk-pc is linear in length up to 24k tokens, at about 500 tokens/s.
- The A100 is a rented 80 GB card in bf16 with everything on the GPU, at $0.87 per hour.

**The pipeline with images** (2 episodes per step): 20–28 s per SFT step and 24 s per PPO step on eryk-pc, about 375–430 tokens/s. On the A100 both take 2.5–3.0 s, about 3,400 tokens/s. Load takes 75 s on eryk-pc and the first step adds 1–2.5 minutes of kernel compilation. The longest dummy episode (12,777 tokens, 19 frames) trains. With `placement.plan` on and `plan_seq_length` 8,300 (the `agent_finetune_qwen4` default placement), the same SFT step takes 30–32 s and load takes 5.4 minutes: 36 layers stream instead of 27, and two are read from disk. That is the price of headroom for 8k-token episodes; the peak is 10.6 GB on the V100 and 26.5 GB of host RAM.

**On real recorded episodes** (2026-12-12): the base-model evaluation's datasets train as recorded. With `plan_seq_length` 13,000, 7 of the 40 episodes fit (the rest are longer and were skipped); a step on an 11.8k-token episode with images takes 42 s (280 tokens/s) after a first step of 122 s, at 11.2 GB on the V100 and 27.0 GB of host RAM. Load took 9.5 minutes and encoding the 7 episodes 59 s.

**Where a training step goes on the V100** (8k tokens, before the long-episode changes): Gated DeltaNet kernels 42–45% of GPU time, ordinary fp16 matrix multiplies 21–26%, layer streaming 17–27%. Layers already copy at the PCIe limit (12 GB/s).

**Long episodes on eryk-pc.** Three things bounded length. Each was removed without truncating the gradient:
- **The attention mask.** The ten sparse-attention layers built a tokens × tokens mask on sm_70. Query-chunked dense attention replaces it (`UNSLOTH_QSA_SDPA_CHUNK`): 44% faster and 52% less memory per layer at 32k, with the same output.
- **Checkpoints against layer weights in RAM.** Checkpoints are 0.6 MB per token, and RAM already held 20 GB of pinned layers. The scratch NVMe writes at 0.2–0.3 GB/s, so checkpoints on disk cost 23 s per 8k step. Now checkpoints go to spare V100 memory and then RAM, and the layer weights that no longer fit are read from the GGUF on disk at 3 GB/s. Nothing is written during training.
- **DeltaNet kernels.** A segmented PyTorch path (patch 05) is 2.5× faster per call than the Triton kernels on sm_70.

`placement.plan` picks the split from `plan_seq_length`, the longest episode in the run: 34 layers pinned in RAM at 8k tokens, 18 at 16k, 9 at 24k. The run stops if an episode is longer than planned.

What the long-episode placement costs:
- A plan sized for 24k slows short episodes: 8k trains in 24.9 s against 16.0 s.
- Scoring is slower once layers sit on disk: 11.6 s at 16k against 6.0 s with all layers in RAM. A separate scoring process with all layers pinned avoids it.
- Loading takes 12–18 minutes with layers on disk, against 1.5–3 minutes with all of them pinned.

**What else made it faster:**
- Pinning the offloaded layers: 2–12% on training, 10–24% on scoring.
- Two episodes in one padded batch: 16.6 s against 18.6 s in sequence at 4,096 tokens.

**What didn't:**
- Unsloth's sparse-attention kernel, ported to sm_70: correct, but 1.7 s per layer at 8k against 0.17 s for chunked dense attention. A gather-based version: 1.8 s.
- Gradient checkpoints on NVMe at any length.
- Running layers on the 2060: break-even at 1k tokens, slower at 4k, out of memory at 8k.
- The 2060 as a layer cache, and sweeping layers across the episodes of a step.

**Checks that pass:**
- Vision: greedy answers match llama.cpp on all 9 test images.
- The chat template gives the same token ids as the reference encoder.
- The packed output head is within 0.0014 nats of the dense computation.
- Before any update on Qwen4, the PPO ratio is 1 to within 8e-5 and the KL to the base model is 2e-8.
- The exported GGUF LoRA loads in llama.cpp with every tensor matched. Its per-token change in log-prob agrees with the trainer's: correlation 0.84, slope 0.97 (144 tokens, text only, llama.cpp on CPU). With the fp16 router the slope was 0.90.
- Chunked attention gives the same output as the masked path, with gradients within 0.1%.
- The fine-tune test file passes (11 passed, 1 skipped) and the import-layer rule holds.

**The log-prob noise floor.** After any update, however small, PPO on Qwen4 sees a mean |log ratio| of 0.065, 4–5% of tokens outside a 0.2 clip, and a KL to the old policy of 0.03 (up to 0.08 on the A100 with seven episodes per step). The cause is expert routing: a 1e-6 change to the LoRA flips about half of all (token, layer) top-8 selections, starting from near-ties at the first layer and cascading with depth. Forcing the original experts cuts the log-prob change from 0.066 to 0.0025 nats. It is the same with or without images, with dense or sparse attention, and with the router in fp16 or fp32. LoRA gradients also differ by 7–12% between two identical runs. Neither is being engineered around. `target_kl` is off for Qwen4 because its default of 0.05 sat at this floor.

**Not verified yet:**
- The log-prob round trip on image turns. Serving an adapter on the V100 is verified: llama-server ran four benchmark episodes (images, tool calls, two slots) with an exported adapter and no CUDA error, and the text round trip on the V100 matches the CPU one (target-token delta correlation 0.86). The earlier CUDA crash did not reproduce.
- Training at 32k tokens on eryk-pc. It runs out of V100 memory in the expert layers.
- The PyTorch DeltaNet path in the full model. It was verified per layer; the noise floor hides a difference of that size in full-model log-probs.
- The 2× 5090 and Slurm V100 placements.

## Open questions

- **Critic data weighting per round:** how to weight this round's data against older data (`rl.critic.new_data_weight`).
- **Critic pretraining data:** human teleop, agent episodes or open datasets.
- **The task suite, goals and "goal reached" threshold** for the sim gate.
- **How long real episodes are.** eryk-pc trains 24k tokens today; an 80 GB card trains 65k.
- **Where `target_kl` should sit,** given a noise floor of 0.03–0.08 in the measured KL to π_old.

## Out of scope for now

- DDP and multi-node.
- Vision encoder fine-tuning.
- Rules that need several rollouts from the same state, such as GRPO groups. Real resets aren't identical, so they don't fit this setup.
