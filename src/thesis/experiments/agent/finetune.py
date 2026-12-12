"""The policy update (task `agent_finetune`): fine-tune the VLM agent's LoRA adapter on
recorded agent episodes with the configured update rule.

    python main.py run=agent_finetune_small                          # small Qwen, hf backend
    python main.py run=agent_finetune_qwen4 algorithm/objective=awr  # any rule by name

It knows no rule by name: the objective (algorithm.objective) says what it needs.

1. Build the transcript dataset (dataset.roots) and the agent. Each episode is encoded
   once and always trained whole: no chunking, truncation or dropped tokens for compute.
   An episode over dataset.max_tokens (null: no limit), or one that runs out of GPU memory,
   stops the run naming the episode and its length. `dataset.over_budget: cut` (at the last
   turn boundary that fits) or `skip` is an explicit opt-in, never the default.
2. Preparation pass, no gradients: the advantages (experiment.advantages, see
   advantages.py), pi_old per generated token from this model when the rule needs it (so
   the first ratio is exactly 1), and the reference log-probs with the adapter off when
   the KL penalty is on. All kept in memory.
3. `objective.epochs` passes over shuffled minibatches of `episodes_per_minibatch`
   episodes; each micro-batch is one episode, gradients accumulate over the minibatch.
   An epoch stops early once the minibatch KL to pi_old passes `objective.target_kl`.
4. AdamW on the LoRA parameters, linear warmup then constant LR, grad-norm clipping;
   fp16 (with loss scaling) or bf16 as the backend picked.
5. Every optimizer step logs loss, the rule's metrics, tokens/s, s/step, peak VRAM per GPU
   and peak RSS to wandb (when on), stdout and <output_dir>/metrics.jsonl; the run's
   summary (including the preparation timings) goes to <output_dir>/summary.json.
6. The adapter is saved to <output_dir>/adapter, with its GGUF LoRA beside it.

The critic is not built here: `advantages.source: critic` takes its values from
`experiment.critic_values` (a callable episode, frames -> seconds) set by the caller.
"""

import contextlib
import json
import math
import resource
import time

import numpy as np
import torch

from thesis.datasets import build_dataset
from thesis.datasets.agent_transcripts import cut_turns
from thesis.utils.wandb import log_metrics, update_summary, wandb_enabled

from .advantages import compute_advantages


def _peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def _vram(reset=False):
    out = {}
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            out[f"vram_peak_gb/{i}"] = torch.cuda.max_memory_allocated(i) / 1024 ** 3
            out[f"vram_reserved_peak_gb/{i}"] = torch.cuda.max_memory_reserved(i) / 1024 ** 3
            if reset:
                torch.cuda.reset_peak_memory_stats(i)
    return out


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class MetricLog:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a")

    def __call__(self, metrics, step):
        record = {"step": step, **{k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                                   for k, v in metrics.items()}}
        self.f.write(json.dumps(record) + "\n")
        self.f.flush()
        print("[agent_finetune]", json.dumps(record), flush=True)
        if wandb_enabled():
            log_metrics(metrics, step=step)


def _encode_all(algo, source, max_tokens, log, over_budget="error"):
    if over_budget not in ("error", "cut", "skip"):
        raise ValueError(f"dataset.over_budget is '{over_budget}': error | cut | skip")
    episodes, encs, skipped, cut = [], [], [], 0
    t0 = time.perf_counter()
    for i in range(len(source)):
        sample = source[i]
        enc = algo.encode(sample, max_tokens=max_tokens)
        if enc["n_turns"] == 0:
            skipped.append({"episode": sample["episode"], "length": enc["length"], "turns": 0, "why": "no turns"})
            continue
        if max_tokens and enc["length"] > int(max_tokens):
            if over_budget == "error":
                raise ValueError(f"episode {sample['episode']} is {enc['length']} tokens, over dataset.max_tokens "
                                 f"({max_tokens}); episodes train whole. Raise or null max_tokens, or opt in to "
                                 f"dataset.over_budget: cut | skip")
            if over_budget == "skip" or enc["fit_turns"] == 0:
                skipped.append({"episode": sample["episode"], "length": enc["length"], "turns": enc["n_turns"],
                                "why": "over max_tokens"})
                continue
            sample = cut_turns(sample, enc["fit_turns"])
            enc = algo.encode(sample)
            cut += 1
        episodes.append(sample)
        encs.append(enc)
    lengths = [e["length"] for e in encs]
    log({"data/episodes": len(encs), "data/skipped": len(skipped), "data/cut": cut,
         "data/tokens_max": max(lengths, default=0), "data/tokens_mean": float(np.mean(lengths)) if lengths else 0,
         "data/generated_tokens": int(sum(int(e["turn_tokens"].sum()) for e in encs)),
         "data/turns": int(sum(e["n_turns"] for e in encs)),
         "time/encode_s": time.perf_counter() - t0}, 0)
    for s in skipped:
        print(f"[agent_finetune] skipped {s['episode']}: {s['length']} tokens, {s['why']}")
    return episodes, encs, skipped


@contextlib.contextmanager
def _whole_episode(episode, enc, what):
    try:
        yield
    except torch.OutOfMemoryError as err:
        raise RuntimeError(f"episode {episode['episode']} ({enc['length']} tokens) ran out of GPU memory in {what}; "
                           f"episodes train whole, so give it more memory (algorithm.placement) or opt in to "
                           f"dataset.max_tokens with dataset.over_budget: cut | skip") from err


def _prep_pass(algo, episodes, encs, needs_old, needs_ref):
    """pi_old and reference log-probs per episode ([turns, tokens], on CPU), with timings.
    Scored in training mode on exactly the encodings the epochs use: quantized kernels and
    MoE routing make eval-mode or differently laid-out forwards differ by ~0.01-0.03 nats,
    which would start the PPO ratio away from 1."""
    old, ref, times = [None] * len(encs), [None] * len(encs), {}
    algo.train()
    with torch.no_grad():
        for key, wanted, adapter, store in (("old", needs_old, True, old), ("ref", needs_ref, False, ref)):
            if not wanted:
                continue
            _sync()
            t0 = time.perf_counter()
            for i, enc in enumerate(encs):
                with _whole_episode(episodes[i], enc, f"the {key} pass"):
                    store[i] = algo.token_logprobs(enc, adapter=adapter)["logp"].float().cpu()
            _sync()
            times[f"time/prep_{key}_s"] = time.perf_counter() - t0
            times[f"time/prep_{key}_tokens_per_s"] = sum(e["length"] for e in encs) / max(times[f"time/prep_{key}_s"], 1e-9)
    return old, ref, times


def run(experiment):
    from thesis.algorithms.vlm_objectives import agg_units, get_objective, needs_ref

    root = experiment.root_cfg
    cfg = experiment.cfg
    out_dir = experiment.output_dir
    log = MetricLog(out_dir / "metrics.jsonl")
    summary = {}

    if root.algorithm.get("backend") == "unsloth" and not root.algorithm.get("compile_dir"):
        from omegaconf import open_dict

        with open_dict(root.algorithm):
            root.algorithm.compile_dir = str(out_dir / "unsloth_compiled_cache")
    t0 = time.perf_counter()
    algo = experiment._build_algo()
    summary["time/load_model_s"] = time.perf_counter() - t0
    summary.update({f"load/{k}": v for k, v in _vram(reset=True).items()})
    summary["load/rss_peak_gb"] = _peak_rss_gb()
    summary.update(algo.summary())
    print(f"[agent_finetune] model loaded in {summary['time/load_model_s']:.1f} s: {algo.summary()}")
    big = sorted(((p.numel(), n) for n, p in algo.model.named_parameters() if p.requires_grad), reverse=True)[:5]
    print(f"[agent_finetune] largest trainable tensors: {big}")

    obj_cfg = root.algorithm.objective
    objective = get_objective(obj_cfg)
    source = build_dataset(root.dataset, augment=False, split=cfg.get("split"))
    max_tokens = root.dataset.get("max_tokens")
    episodes, encs, skipped = _encode_all(algo, source, max_tokens, log, root.dataset.get("over_budget", "error"))
    if not encs:
        raise RuntimeError("no episode left to train on: every one was skipped")
    summary["data/skipped"] = len(skipped)
    summary["data/tokens_max"] = max(e["length"] for e in encs)
    placement = root.algorithm.get("placement") or {}
    planned = placement.get("plan_seq_length")
    if placement.get("plan") is not None and planned and summary["data/tokens_max"] > int(planned):
        raise ValueError(f"the longest episode is {summary['data/tokens_max']} tokens, over "
                         f"algorithm.placement.plan_seq_length ({planned}), which the memory placement was "
                         f"planned for; rerun with algorithm.placement.plan_seq_length={summary['data/tokens_max']}")

    adv_cfg = cfg.advantages
    advs = compute_advantages(episodes, adv_cfg, values=getattr(experiment, "critic_values", None),
                              turn_tokens=[e["turn_tokens"].numpy() for e in encs], seed=int(root.get("seed") or 0))
    if objective.prepare is not None:
        flat = objective.prepare(np.concatenate(advs), obj_cfg)
        splits = np.cumsum([len(a) for a in advs])[:-1]
        advs = list(np.split(flat, splits))
    flat = np.concatenate(advs)
    log({"adv/mean": flat.mean(), "adv/std": flat.std(), "adv/min": flat.min(), "adv/max": flat.max(),
         "adv/pos_frac": float((flat > 0).mean())}, 0)

    use_old = objective.needs_old
    use_ref = needs_ref(obj_cfg)
    old, ref, prep_times = _prep_pass(algo, episodes, encs, use_old, use_ref)
    if use_old and use_ref:
        gaps = [((o - r).abs() * (o != 0)).sum() / max(int((o != 0).sum()), 1) for o, r in zip(old, ref)]
        prep_times["prep/ref_vs_old_mean_abs"] = float(sum(gaps) / len(gaps))
    summary.update(prep_times)
    summary.update({f"prep/{k}": v for k, v in _vram(reset=True).items()})
    if prep_times:
        log(prep_times, 0)

    params = algo.optim_params()
    opt_cfg = cfg.optimizer
    lr = float(obj_cfg.get("lr") or opt_cfg.lr)
    summary["train/lr_base"] = lr
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=float(opt_cfg.get("weight_decay", 0.0)),
                                  betas=tuple(opt_cfg.get("betas", (0.9, 0.999))))
    warmup = int(cfg.get("lr_warmup_steps", 0))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / max(1, warmup)))
    fp16 = algo.dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", init_scale=float(cfg.get("loss_scale_init", 1024.0)),
                                  enabled=fp16 and torch.cuda.is_available())
    grad_clip = cfg.get("grad_clip")

    per_mb = max(1, int(cfg.episodes_per_minibatch))
    epochs = int(obj_cfg.get("epochs", 1))
    target_kl = obj_cfg.get("target_kl")
    loss_agg = obj_cfg.get("loss_agg", "token_mean")
    max_steps = cfg.get("max_steps")
    rng = np.random.default_rng(int(root.get("seed") or 0))
    step, stop = 0, False
    step_times, step_tokens = [], []
    for epoch in range(epochs):
        order = rng.permutation(len(encs))
        for mb_start in range(0, len(order), per_mb):
            mb = order[mb_start:mb_start + per_mb]
            units = [agg_units(loss_agg, int(encs[i]["turn_tokens"].sum()), encs[i]["n_turns"]) for i in mb]
            total = float(sum(units))
            _sync()
            t_step = time.perf_counter()
            acc, tokens = {}, 0
            for i, u in zip(mb, units):
                batch = {**encs[i], "adv": torch.as_tensor(advs[i], dtype=torch.float32),
                         "logp_old": old[i], "logp_ref": ref[i]}
                w = u / total
                with _whole_episode(episodes[i], encs[i], "the training step"):
                    out = algo.loss(batch)
                    scaler.scale(out["loss"] * w).backward()
                tokens += encs[i]["length"]
                for k, v in out.items():
                    acc[k] = acc.get(k, 0.0) + w * float(v.detach() if torch.is_tensor(v) else v)
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(params, float(grad_clip) if grad_clip else math.inf)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            _sync()
            dt = time.perf_counter() - t_step
            step += 1
            step_times.append(dt)
            step_tokens.append(tokens)
            metrics = {f"train/{k}": v for k, v in acc.items()}
            metrics.update({"train/grad_norm": float(grad_norm), "train/lr": scheduler.get_last_lr()[0],
                            "train/loss_scale": scaler.get_scale() if scaler.is_enabled() else 1.0,
                            "train/epoch": epoch, "time/s_per_step": dt, "time/tokens_per_s": tokens / dt,
                            "time/episodes_per_step": len(mb), "mem/rss_peak_gb": _peak_rss_gb(),
                            **{f"mem/{k}": v for k, v in _vram().items()}})
            log(metrics, step)
            if target_kl is not None and use_old and acc.get("approx_kl_old", 0.0) > float(target_kl):
                print(f"[agent_finetune] epoch {epoch}: KL to pi_old {acc['approx_kl_old']:.4f} > "
                      f"target_kl {target_kl}; stopping the epoch early")
                break
            if max_steps is not None and step >= int(max_steps):
                stop = True
                break
        if stop:
            break

    summary.update({"train/steps": step, "time/s_per_step_mean": float(np.mean(step_times)) if step_times else None,
                    "time/tokens_per_s_mean": float(sum(step_tokens) / sum(step_times)) if step_times else None,
                    "mem/rss_peak_gb": _peak_rss_gb(), **{f"train/{k}": v for k, v in _vram().items()}})
    if cfg.get("save_adapter", True):
        adapter_dir = algo.save_adapter(out_dir / "adapter")
        summary["adapter"] = str(adapter_dir)
        if cfg.get("export_gguf", True):
            t0 = time.perf_counter()
            try:
                gguf = algo.export_gguf_adapter(adapter_dir)
            except Exception as error:
                gguf = None
                summary["adapter_gguf_error"] = f"{type(error).__name__}: {error}"[:2000]
                print(f"[agent_finetune] gguf export failed, the PEFT adapter in {adapter_dir} is kept: "
                      f"{summary['adapter_gguf_error']}", flush=True)
            summary["adapter_gguf"] = None if gguf is None else str(gguf)
            summary["time/export_gguf_s"] = time.perf_counter() - t0
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    update_summary(summary)
    print("[agent_finetune] summary", json.dumps(summary, default=str), flush=True)
    experiment.finetune_summary = summary
