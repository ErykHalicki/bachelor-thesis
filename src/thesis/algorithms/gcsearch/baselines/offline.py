"""Offline goal-conditioned BC and RL baselines on the same data, features and tasks as gcsearch.

    python -m thesis.algorithms.gcsearch.baselines.offline configs/gcsearch/pusht_expert.yaml baseline.method=gciql seed=0

Every method sees the pretraining episodes (`pretrain.*`) through the same replay buffer, acts
in the same decision-level MDP (one action = one normalized chunk of `env.chunk` env steps)
and is scored with its own policy on the same suites:

    random    the held-out uniformly random tasks gcsearch is evaluated on (`eval.*`)
    demo      a demonstration state, goal the state `eval.demo_offset` decisions later in the
              same demonstration, budget `eval.demo_budget` decisions (`eval.suites`)

Methods (hyperparameters in `baseline.*`, defaults after OGBench where it has one):

    gcbc       goal-conditioned BC, MSE, hindsight goals uniform over the episode's future
    gcbc_flow  the same with a flow-matching policy (`flow_steps` Euler steps)
    gciql      IQL in goal space: twin Q, expectile V, AWR actor (`awr_temp`)
    hiql       action-free expectile V; a high policy picks the subgoal `subgoal` decisions
               ahead and a low policy reaches it, both by AWR
    crl        contrastive RL: InfoNCE critic phi(z, a) . psi(g), DDPG+BC actor (`bc_weight`)
    sac        goal-conditioned SAC with hindsight goals (`SAC`)
    dreamer    DreamerV3's imagination actor-critic, MLP dynamics instead of the RSSM (`Dreamer`)
    gcsearch   this package's Learner, scored with every planner in `eval.planners`

`online` runs the same agents in serial practice.

Rewards for the value-based methods: 0 when the goal is reached within the chunk (and the
episode ends), else -1. Value goals are the next decision's state (`p_cur`), a future state
of the same episode drawn geometrically (`p_traj`), or any state in the data (`p_rand`).
"""

import json
import time
from pathlib import Path

import yaml

from ..train_utils import Logger, cli, device, seed_everything
from ..build import Evaluator, build
from ..pretrain import load_pretraining_buffer
from .agents import save_agent, setup_agent
from .common import DEFAULTS


def main():
    cfg = cli(__doc__.splitlines()[0])
    b = {**DEFAULTS, **cfg.get("baseline", {})}
    method, seed = b.get("method", "gcbc"), cfg.get("seed", 0)
    seed_everything(seed)
    dev = device()
    out = Path(b.get("out_dir", "/mnt/hdd/gcsearch/baselines")) / f"{method}_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump({**cfg, "baseline": b}))
    env, encoder, learner = build({**cfg, "nets": {**cfg["nets"], "lr": b["lr"]}}, 1, dev, seed)
    buf = load_pretraining_buffer(cfg, env, encoder, 0)
    agent, planners, update = setup_agent(cfg, b, method, env, encoder, learner, buf, dev, seed)
    evaluator = Evaluator(cfg, encoder, learner, dev, planners)
    logger = Logger({**cfg, "baseline": b, "wandb": {**cfg.get("wandb", {}), "project": "thesis-gcsearch-baselines",
                                                       "name": f"offline_{b.get('tag', method)}_seed{seed}"}}, f"{method}_seed{seed}")
    t0 = time.time()
    for s in range(1, b["steps"] + 1):
        losses = update()
        if s % b["log_every"] == 0:
            logger.log(s, {**{f"train/{k}": float(v) for k, v in losses.items()},
                           "steps_per_s": b["log_every"] / (time.time() - t0)})
            t0 = time.time()
        if s % b["ckpt_every"] == 0 or s == b["steps"]:
            save_agent(out / f"step_{s:06d}.pt", agent, cfg, step=s)
        if s % b["eval_every"] == 0 or s == b["steps"]:
            res = evaluator()
            logger.log(s, res)
            with open(out / "evals.jsonl", "a") as f:
                f.write(json.dumps({"method": method, "seed": seed, "step": s, **res}) + "\n")
            t0 = time.time()
    logger.finish()


if __name__ == "__main__":
    main()
