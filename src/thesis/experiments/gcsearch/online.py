"""Online goal-conditioned RL baselines in gcsearch's serial practice setting.

    python main.py run=gcsearch_online gcsearch.online.method=sac seed=0

The protocol matches `practice.py`: one world, no resets, goals from `practice.goals`
(uniformly random), at most `practice.budget` decisions per episode, `practice.decisions`
decisions in all, robot hours at the env's control rate, a replay buffer that starts with the
pretraining episodes, and the same held-out evaluations every `practice.eval_every` decisions.
Each agent (`METHODS`) first takes `online.offline_steps` updates on those episodes
(offline-to-online), then `online.updates_per_episode` after every practice episode, acting
with its `explore` action (deterministic policies add `baseline.noise` Gaussian noise; SAC
and Dreamer sample their actors).

Unlike gcsearch, which ends an episode when its own value claims success, these methods have
no success detector of their own: the simulator's success check ends their episodes, which
favours them. Their updates relabel goals in hindsight exactly as offline training does, so
the commanded goals are never needed as reward labels.

    gcsl     goal-conditioned BC on everything collected (GCSL; SOAR's improvement operator,
             updated after every episode instead of once)
    gciql    IQL offline-to-online
    sac      SAC + HER with the demonstrations in the replay buffer (RLPD-style, no pretraining
             unless offline_steps > 0)
    dreamer  DreamerV3's imagination actor-critic (MLP dynamics, no RSSM)
"""

import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import yaml

from thesis.algorithms.gcsearch.baselines.agents import save_agent, setup_agent
from thesis.algorithms.gcsearch.baselines.common import DEFAULTS
from thesis.algorithms.gcsearch.build import Evaluator, build
from thesis.algorithms.gcsearch.goals import build_goals
from thesis.algorithms.gcsearch.rollout import to_env, to_steps

from .pretrain import load_pretraining_buffer
from .common import Logger, device, eval_env, practice_env, seed_everything

ALIASES = {"gcsl": "gcbc"}
ONLINE_DEFAULTS = dict(offline_steps=20000, updates_per_episode=10)


@torch.no_grad()
def episode(env, encoder, agent, goals, rng, budget):
    z = encoder(env.observe())
    g, goal_snap = goals(z, rng)
    rows, snaps, acts = [z], [env.snapshot()], []
    reached = False
    for _ in range(budget):
        a = agent.explore(z, g)
        seq, healthy = env.step(to_env(env, a))
        acts.append(to_steps(env, a)[0])
        z_seq = encoder(seq)[0]
        rows.append(z_seq)
        snaps.append(seq["snap"][0])
        z = z_seq[-1:]
        reached = bool(env.success(env.snapshot(), goal_snap)[0])
        if reached or not bool(healthy[0]):
            break
    return torch.cat(rows), torch.cat(acts), torch.cat(snaps), reached, len(acts), not bool(healthy[0])


def run(cfg):
    o = {**ONLINE_DEFAULTS, **cfg.get("online", {})}
    method = o.get("method", "sac")
    agent_name = ALIASES.get(method, method)
    b = {**DEFAULTS, **cfg.get("baseline", {}), "method": agent_name}
    p, seed = cfg["practice"], cfg.get("seed", 0)
    seed_everything(seed)
    dev = device()
    out = Path(o.get("out_dir", "/mnt/hdd/gcsearch/online")) / f"{method}_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump({**cfg, "online": o, "baseline": b}))
    env = practice_env(cfg, dev, seed)
    encoder, learner = build({**cfg, "nets": {**cfg["nets"], "lr": b["lr"]}}, env, dev, seed)
    buf = load_pretraining_buffer(cfg, env, encoder, 0)
    agent, planners, update = setup_agent(cfg, b, agent_name, env, encoder, learner, buf, dev, seed)
    evaluator = Evaluator(cfg, eval_env(cfg, dev), encoder, learner, planners)
    goals = build_goals(p.get("goals", {}), env, encoder, buf, learner)
    logger = Logger()
    rng = np.random.default_rng(seed)
    hours = lambda d: d * env.chunk / env.control_hz / 3600
    log = {"config": cfg, "episodes": [], "evals": []}

    def do_eval(decisions, episodes):
        res = {**evaluator(), "decisions": decisions, "episodes": episodes, "robot_hours": round(hours(decisions), 3)}
        log["evals"].append(res)
        logger.log(decisions, res)
        (out / "log.json").write_text(json.dumps(log))

    t0 = time.time()
    for s in range(1, o["offline_steps"] + 1):
        losses = update()
        if s % b["log_every"] == 0:
            logger.log(0, {**{f"offline/{k}": float(v) for k, v in losses.items()}, "offline/step": s,
                           "offline/steps_per_s": b["log_every"] / (time.time() - t0)})
            t0 = time.time()
    save_agent(out / "offline.pt", agent, cfg, step=o["offline_steps"])
    decisions = episodes = interventions = 0
    do_eval(0, 0)
    next_eval, next_ckpt = p.get("eval_every", 2500), p.get("ckpt_every", 5000)
    recent = deque(maxlen=p.get("window", 50))
    t_start = time.time()
    while decisions < p["decisions"]:
        t0 = time.time()
        z, acts, snaps, reached, n, unhealthy = episode(env, encoder, agent, goals, rng, p.get("budget", 25))
        buf.add(z, acts, snaps)
        if unhealthy:
            env.reset_worlds(torch.ones(1, dtype=torch.bool, device=dev), rng)
            interventions += 1
        t1 = time.time()
        for _ in range(o["updates_per_episode"]):
            losses = update()
        decisions, episodes = decisions + n, episodes + 1
        recent.append(reached)
        log["episodes"].append([decisions, int(reached), n])
        if episodes % p.get("log_every", 10) == 0:
            logger.log(decisions, {**{f"train/{k}": float(v) for k, v in losses.items()},
                                   "practice/episodes": episodes, "practice/robot_hours": hours(decisions),
                                   "practice/true_success": float(np.mean(recent)), "practice/interventions": interventions,
                                   "practice/act_s": round(t1 - t0, 3), "practice/train_s": round(time.time() - t1, 3),
                                   "wall_min": round((time.time() - t_start) / 60, 1)})
        if decisions >= next_eval:
            do_eval(decisions, episodes)
            next_eval += p.get("eval_every", 2500)
        if decisions >= next_ckpt:
            save_agent(out / f"ckpt_{decisions:07d}.pt", agent, cfg, decisions=decisions)
            next_ckpt += p.get("ckpt_every", 5000)
    if log["evals"][-1]["decisions"] != decisions:
        do_eval(decisions, episodes)
    save_agent(out / "final.pt", agent, cfg, decisions=decisions)
    logger.finish()

