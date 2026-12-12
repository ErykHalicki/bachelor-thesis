"""Where a block-swapped model's layers and gradient checkpoints live, planned once per run from the
longest episode in tokens (`algorithm.placement.plan`, read by `build_backend`).

Gradient checkpoints (`stash_gib_per_1k` per 1k tokens) go to the training GPU first and then to host
RAM, decided again at every forward by the tiered stash (agent_train patch 06). Host RAM goes to the
checkpoints first; the offloaded layers that still fit are pinned, and the rest stream read-only from
the GGUF through Unsloth's disk tier. Checkpoints are written to `stash_dir` only as a last-resort
overflow.

The defaults are eryk-pc's (V100 16 GB, 26.86 GiB job cgroup, 36 of Qwen4-35B-A3B's 40 layers
offloaded), fitted to jobs 3187, 3190 and 3191 on 2026-12-12: 34 pinned layers at 8k tokens, 18 at 16k,
9 at 24k.
"""


def plan(tokens, host_gib=26.86, base_gib=5.6, margin_gib=1.5, stash_gib_per_1k=0.6, layer_gib=0.543,
         offload_layers=36, gpu_stash_gib=7.5, gpu_stash_gib_per_1k=0.44, qsa_chunk=512, stash_dir=None):
    k = float(tokens) / 1000
    stash = stash_gib_per_1k * k
    stash_ram = max(0.0, stash - max(0.0, gpu_stash_gib - gpu_stash_gib_per_1k * k))
    layers_ram = max(0.0, host_gib - base_gib - margin_gib - stash_ram)
    pinned = min(int(offload_layers), int(layers_ram / layer_gib))
    env = {
        "UNSLOTH_GDN_SM70_TORCH": "1",
        "UNSLOTH_QSA_SDPA_CHUNK": str(int(qsa_chunk)),
        "UNSLOTH_GC_STASH_TIERED": "1",
        "UNSLOTH_GC_STASH_VRAM_WS": "20",
        "UNSLOTH_GC_STASH_VRAM_MARGIN_GB": "2",
        "UNSLOTH_PIN_RESIDENT_ARENA": "1",
        "UNSLOTH_PIN_RESERVE_GB": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    if stash_dir:
        env["UNSLOTH_GC_STASH_DIR"] = str(stash_dir)
    if pinned < int(offload_layers):
        env["UNSLOTH_OFFLOAD_HOST_LIMIT"] = f"{layers_ram * 2**30 / 1e9:.1f}GB"
    return {"tokens": int(tokens), "offload_layers": int(offload_layers), "stash_gib": round(stash, 2),
            "stash_ram_gib": round(stash_ram, 2), "pinned_layers": pinned,
            "disk_layers": int(offload_layers) - pinned, "env": env}
