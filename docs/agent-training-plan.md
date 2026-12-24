# Training Qwen4-35B: hardware and Unsloth

How Qwen4-35B-A3B is fine-tuned on eryk-pc and on rented GPUs: loading, placement, speed and memory. What the training optimises is in `agent-rl-plan.md`.

The code is `algorithms/vlm_agent.py` and `algorithms/vlm_backends/{unsloth,qwen4_vision,offload_plan,hf}.py`. The configs are `configs/algorithm/vlm_agent_qwen4_35b.yaml` and `configs/run/agent_finetune_qwen4.yaml`, which holds eryk-pc's placement. The Slurm job is `scripts/slurm/local/agent_finetune.sbatch`.

## Backends

`algorithm.backend` returns the model with its LoRA attached:
- **`unsloth`:** Unsloth's packed GGUF loader (`gguf_file`), with its offloaded gradient checkpointing and layer offload. It adds three things for Qwen4:
  - **Vision.** The GGUF loads text-only, so `qwen4_vision.py` builds the frozen vision tower from llama.cpp's `mmproj` file (fp32) and feeds image embeddings and their positions into the model.
  - **Output head.** Log-probs come straight from the packed head weights in vocabulary chunks, so there's never a tokens × vocabulary matrix. The head returns log-probs only, not full logits.
  - **Router precision.** `router_fp32: true` scores the expert routers in fp32, as llama.cpp does.
- **`hf`:** transformers + PEFT, optionally bitsandbytes NF4. For small or older models and any GPU.

**LoRA:** the Qwen4 defaults follow Unsloth's recipe, rank 16 on the attention and Gated DeltaNet projections (14.3M parameters). `experts: true` adds 942M parameters and 9.4 GiB. `max_trainable` fails the load if the targets reach more parameters than intended.

**Base-model log-probs** come from zeroing every `lora_B` in place and restoring it afterwards, so there's no second copy of the model. PEFT's `disable_adapter` takes a different numerical path, which moved log-probs by 0.047 nats on average before any update.

**Precision:** fp16 on the V100, bf16 on newer cards. In fp16 the loss scaler starts at 1024, because the default 65536 overflowed.

**Saving:** the PEFT adapter first, then a GGUF LoRA for `llama.cpp --lora` from Unsloth's exporter. An export failure is reported and doesn't lose the adapter.

**Serving and training can't share the V100.** Stop llama-server on eryk-pc before training.

## Placement

`algorithm.placement` is the only thing that changes between machines. Unsloth's offload needs every layer on one GPU, so there is no per-device memory map:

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

- **eryk-pc** (above): the V100 trains and the 2060 holds the vision tower and the output head. `plan` splits the other layers and the gradient checkpoints between V100 memory, pinned RAM and the disk for the given episode length (see Long episodes). Under Slurm the 2060 is device 0, so `env` swaps the order.
- **One 80 GB card:** `offload: 0`, `plan: null`, no `env`, `vision_device` and `head_device` null.
- **2× 5090:** the same plus `device_map: auto`. Not run yet.
- **A Slurm node with V100s:** the eryk-pc block without the second card. Not run yet.

No DDP or multi-node.

## Environment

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

## Measurements

Measured on 2026-12-11 and 2026-12-12, one episode per step unless it says otherwise.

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

**With images** (2 episodes of about 4.5k tokens per step):
- eryk-pc: 20–28 s per step, about 375–430 tokens/s. Load takes 75 s, and the first step adds 1–2.5 minutes of kernel compilation.
- A100: 2.5–3.0 s per step, about 3,400 tokens/s.
- With `placement.plan` on and `plan_seq_length` 8,300, close to the `agent_finetune_qwen4` default, the eryk-pc step takes 30–32 s and load 5.4 minutes: 36 layers stream instead of 27, and two are read from disk. That is the price of headroom for 8k-token episodes. The peak is 10.6 GB on the V100 and 26.5 GB of host RAM.
- One 11.8k-token episode, with `plan_seq_length` 13,000: 42 s per step (280 tokens/s) after a first step of 122 s, at 11.2 GB on the V100 and 27.0 GB of host RAM. Load took 9.5 minutes.

**Where a training step goes on the V100** (8k tokens, before the long-episode changes): Gated DeltaNet kernels 42–45% of GPU time, ordinary fp16 matrix multiplies 21–26%, layer streaming 17–27%. Layers already copy at the PCIe limit (12 GB/s).

**Long episodes on eryk-pc.** Three things limited length. Each was removed without truncating the gradient:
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

## Checks

**Pass:**
- Vision: greedy answers match llama.cpp on all 9 test images.
- The chat template gives the same token ids as the reference encoder.
- The packed output head is within 0.0014 nats of the dense computation.
- Before any update, two passes over the same tokens agree: the probability ratio is 1 to within 8e-5.
- The exported GGUF LoRA loads in llama.cpp with every tensor matched. Its per-token change in log-prob agrees with the trainer's: correlation 0.84, slope 0.97 (144 tokens, text only, llama.cpp on CPU). With the fp16 router the slope was 0.90.
- llama-server serves an exported adapter on the V100 with images, tool calls and two slots. The text round trip there matches the CPU one (correlation 0.86).
- Chunked attention gives the same output as the masked path, with gradients within 0.1%.

**The log-prob noise floor.** After any update, however small, log-probs move by 0.065 nats per token on average. The cause is expert routing: a 1e-6 change to the LoRA flips about half of all (token, layer) top-8 selections, starting from near-ties at the first layer and cascading with depth. Forcing the original experts cuts the change from 0.066 to 0.0025 nats. It is the same with or without images, with dense or sparse attention, and with the router in fp16 or fp32. LoRA gradients also differ by 7–12% between two identical runs. Neither is being engineered around.

**Not verified yet:**
- The log-prob round trip on image turns.
- Training at 32k tokens on eryk-pc. It runs out of V100 memory in the expert layers.
- The PyTorch DeltaNet path in the full model. It was verified per layer; the noise floor hides a difference of that size in full-model log-probs.
- The 2× 5090 and Slurm V100 placements.
