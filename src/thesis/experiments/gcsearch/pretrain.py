"""Offline pretraining of the goal value, policy, world model (and Q) before any practice.

    python main.py run=gcsearch_pusht experiment.tasks=[pretrain] [gcsearch.key.sub=value ...]

Dataset episodes go into the replay buffer exactly as practice episodes would (encoded rows,
normalized env actions) and every network trains on them; nothing touches the simulator
until the final held-out evaluation. With `pretrain.cache`, the encoded buffer is saved
there and reused, which matters for frozen pixel backbones. Checkpoints are written every
`pretrain.ckpt_every` steps (`step_<n>.pt`) and at the end (`pretrained.pt`); held-out
evaluations run every `pretrain.eval_every` steps and at the end.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import yaml

from thesis.algorithms.gcsearch.build import Evaluator, build, make_buffer, save_checkpoint
from thesis.algorithms.gcsearch.data import episodes, fill

from .common import Logger, device, eval_env, practice_env, seed_everything


def load_pretraining_buffer(cfg, env, encoder, seed, buf=None):
    """The pretraining episodes, encoded into `buf` (a fresh buffer when None), read from
    `pretrain.cache` when it exists and written there otherwise."""
    p = cfg["pretrain"]
    buf = make_buffer(env, encoder) if buf is None else buf
    cache = p.get("cache")
    if cache and os.path.exists(cache):
        buf.load(cache)
        return buf
    fill(buf, encoder, episodes(p, env, np.random.default_rng(seed)), p.get("episodes"))
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        buf.save(cache)
    return buf


def run(cfg):
    seed = cfg.get("seed", 0)
    seed_everything(seed)
    dev = device()
    p = cfg["pretrain"]
    out = Path(p["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    env = practice_env(cfg, dev, seed)
    encoder, learner = build(cfg, env, dev, seed)
    t0 = time.time()
    buf = load_pretraining_buffer(cfg, env, encoder, seed)
    print(json.dumps({"episodes": len(buf), "env_steps": buf.transitions, "z_dim": encoder.dim,
                      "load_s": round(time.time() - t0, 1)}), flush=True)
    logger = Logger()
    learner.norm.fit(buf, learner.gen)
    steps, batch, every = p["steps"], p.get("batch", 1024), p.get("log_every", 500)
    ckpt_every, eval_every = p.get("ckpt_every", 0), p.get("eval_every", 0)
    evaluator = Evaluator(cfg, eval_env(cfg, dev), encoder, learner) if cfg.get("eval", {}).get("tasks") else None
    t0 = time.time()
    for step in range(1, steps + 1):
        losses = learner.train(buf, 1, batch)
        if step % every == 0 or step == steps:
            logger.log(step, {**{f"train/{k}": v for k, v in losses.items()},
                              "steps_per_s": every / (time.time() - t0)})
            t0 = time.time()
        if ckpt_every and step % ckpt_every == 0 and step != steps:
            save_checkpoint(out / f"step_{step:06d}.pt", learner, cfg, step=step)
        if evaluator is not None and eval_every and step % eval_every == 0 and step != steps:
            logger.log(step, evaluator())
            t0 = time.time()
    save_checkpoint(out / "pretrained.pt", learner, cfg, step=steps)
    if evaluator is not None:
        logger.log(steps, evaluator())
    logger.finish()

