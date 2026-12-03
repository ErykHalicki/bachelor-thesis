"""Collect privileged-expert Push-T demonstrations (`expert.CEMExpert`) on uniformly random tasks.

    python -m thesis.algorithms.gcsearch.collect_expert configs/gcsearch/pusht_expert.yaml [key=value ...]

Waves of `collect.batch` worlds each start at a random pose and aim at a random goal pose;
the expert acts until the simulator's success check passes or `collect.budget` decisions run
out. Every env step is recorded in the states-only layout `thesis.sim.Trajectories` reads
(state, action, episode_idx, step_idx, ep_offset, ep_len, plus each episode's goal), with a
zero action after each episode's last state, as the Push-T dataset has. Only successful
episodes are kept, until `collect.episodes` of them; the dataset so far is rewritten after
every wave, so an interrupted run keeps what it collected and resumes from it.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from .train_utils import Logger, cli, seed_everything
from .envs.pusht import PushTEnv, success
from .expert import CEMExpert


def save(path, episodes, meta):
    states = [s for s, _, _ in episodes]
    actions = [np.concatenate([a, np.zeros((1, 2), np.float32)]) for _, a, _ in episodes]
    lens = np.array([len(s) for s in states])
    tmp = str(path) + ".tmp.npz"
    np.savez(tmp, state=np.concatenate(states).astype(np.float32), action=np.concatenate(actions),
             episode_idx=np.repeat(np.arange(len(lens)), lens), step_idx=np.concatenate([np.arange(n) for n in lens]),
             ep_offset=np.concatenate([[0], np.cumsum(lens)[:-1]]), ep_len=lens,
             goal=np.stack([g for _, _, g in episodes]).astype(np.float32), meta=json.dumps(meta))
    os.replace(tmp, path)


def load(path):
    if not os.path.exists(path):
        return []
    z = np.load(path)
    return [(z["state"][o: o + n], z["action"][o: o + n - 1], z["goal"][i])
            for i, (o, n) in enumerate(zip(z["ep_offset"], z["ep_len"]))]


@torch.no_grad()
def wave(env, expert, rng, budget):
    """One batch of episodes -> list of (states (n + 1, 7), raw actions (n, 2), goal (7,)), success mask."""
    B, C = env.num_envs, env.chunk
    start, goal = env.random_states(B, rng), env.random_states(B, rng)
    env.set_states(start)
    expert.reset()
    states, actions = [start[:, None]], []
    alive = torch.ones(B, dtype=torch.bool, device=start.device)
    steps = torch.zeros(B, dtype=torch.long, device=start.device)
    hit = torch.zeros_like(alive)
    for _ in range(budget):
        if not alive.any():
            break
        a = torch.where(alive[:, None, None], expert(env.snapshot(), goal), torch.zeros(B, C, 2, device=start.device))
        obs, _ = env.step(a)
        states.append(obs["state"])
        actions.append(a)
        h = success(env.snapshot(), goal) & alive
        hit |= h
        steps += alive.long()
        alive &= ~h
    S, A = torch.cat(states, 1).cpu().numpy(), torch.cat(actions, 1).cpu().numpy()
    out = []
    for i in range(B):
        n = int(steps[i]) * C
        out.append((S[i, : n + 1], A[i, :n], goal[i].cpu().numpy()))
    return out, hit.cpu().numpy(), steps.cpu().numpy()


def main():
    cfg = cli(__doc__.splitlines()[0])
    c = cfg["collect"]
    seed = cfg.get("seed", 0)
    seed_everything(seed)
    path = Path(c["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    episodes = load(path)
    rng = np.random.default_rng([seed, len(episodes)])
    env = PushTEnv(c.get("batch", 128), chunk=cfg["env"].get("chunk", 10), control_hz=cfg["env"].get("control_hz", 10.0))
    expert = CEMExpert(env.num_envs, chunk=env.chunk, seed=seed, **c.get("expert", {}))
    meta = {"expert": c.get("expert", {}), "chunk": env.chunk, "budget": c["budget"], "seed": seed}
    logger = Logger({**cfg, "wandb": {**cfg.get("wandb", {}), "name": f"{cfg.get('wandb', {}).get('name', 'gcsearch')}_collect"}},
                    "gcsearch_collect")
    tried = succeeded = 0
    t0 = time.time()
    while len(episodes) < c["episodes"]:
        out, hit, steps = wave(env, expert, rng, c["budget"])
        tried += len(hit)
        succeeded += int(hit.sum())
        episodes += [ep for ep, h in zip(out, hit) if h][: c["episodes"] - len(episodes)]
        save(path, episodes, {**meta, "tried": tried, "succeeded": succeeded})
        logger.log(len(episodes), {"collect/episodes": len(episodes), "collect/wave_success": float(hit.mean()),
                                   "collect/success_rate": succeeded / tried,
                                   "collect/decisions_to_success": float(steps[hit].mean()) if hit.any() else float("nan"),
                                   "collect/env_steps": int(sum(len(a) for _, a, _ in episodes)),
                                   "collect/minutes": round((time.time() - t0) / 60, 2)})
    logger.finish()


if __name__ == "__main__":
    main()
