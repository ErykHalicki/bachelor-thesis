"""Practice goals and held-out tasks. A goal is a feature vector g = z[goal_dims] of some goal
observation, plus its simulator snapshot when one is known (only logging uses it).

    uniform    a fresh random env state, observed (and rendered) in a side env: the ideal sampler
    buffer_v   rows of the last `recent_episodes` episodes, scored by V(z_now, g); a goal is drawn
               from those whose value lies inside `band`, or the one closest to the band's middle
"""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Tasks:
    start: torch.Tensor
    goal: torch.Tensor
    goal_snap: torch.Tensor
    budget: torch.Tensor


def observe_goals(env, encoder, snaps):
    return encoder(env.observe_states(snaps))[..., encoder.goal_dims]


def demo_tasks(cfg, env, encoder):
    """Start rows of the `pusht_npz` pretraining episodes and the rows `eval.demo_offset`
    decisions later in the same demonstration, budget `eval.demo_budget` decisions."""
    from thesis.datasets.states import Trajectories

    ev, p = cfg.get("eval", {}), cfg["pretrain"]
    assert p["source"] == "pusht_npz", "demo tasks are drawn from pusht_npz pretraining data"
    traj = Trajectories.load(p["path"])
    K = int(ev.get("demo_offset", 5)) * env.chunk
    rng = np.random.default_rng(ev.get("seed", 42))
    cand = np.array([traj.ep_offset[e] + t for e in range(traj.num_episodes)
                     for t in range(0, traj.ep_len[e] - K, env.chunk)])
    rows = rng.choice(cand, min(int(ev.get("demo_tasks", 200)), len(cand)), replace=False)
    t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=env.device)
    start, goal = t(traj.state[rows]), t(traj.state[rows + K])
    budget = torch.full((len(rows),), int(ev.get("demo_budget", 10)), dtype=torch.long, device=env.device)
    return Tasks(start, observe_goals(env, encoder, goal), goal, budget)


def make_tasks(env, encoder, n, budget, seed):
    """n uniformly random (start, goal) pairs, fixed by `seed`."""
    rng = np.random.default_rng(seed)
    start, goal_snap = env.random_states(n, rng), env.random_states(n, rng)
    budget = torch.full((n,), int(budget), dtype=torch.long, device=start.device)
    return Tasks(start, observe_goals(env, encoder, goal_snap), goal_snap, budget)


class UniformGoals:
    def __init__(self, env, encoder):
        self.env, self.encoder = env, encoder

    def __call__(self, z_now, rng):
        snap = self.env.random_states(1, rng)
        return observe_goals(self.env, self.encoder, snap), snap


class BufferValueGoals:
    def __init__(self, buffer, learner, fallback, band=(0.2, 0.7), recent_episodes=50, candidates=256):
        self.buffer, self.learner, self.fallback = buffer, learner, fallback
        self.band, self.recent, self.candidates = tuple(band), recent_episodes, candidates

    def __call__(self, z_now, rng):
        if len(self.buffer) == 0:
            return self.fallback(z_now, rng)
        rows, snaps = self.buffer.recent_rows(self.recent)
        idx = torch.as_tensor(rng.integers(0, len(rows), self.candidates), device=rows.device)
        g = self.learner.goal_of(rows[idx])
        v = self.learner.value(z_now.expand(len(g), -1), g)
        inside = torch.nonzero((v >= self.band[0]) & (v <= self.band[1])).flatten()
        if len(inside):
            pick = inside[int(rng.integers(len(inside)))]
        else:
            pick = (v - 0.5 * sum(self.band)).abs().argmin()
        snap = snaps[idx[pick]][None] if snaps.shape[1] else None
        return g[pick][None], snap


def build_goals(cfg, env, encoder, buffer, learner):
    kind = cfg.get("type", "uniform")
    uniform = UniformGoals(env, encoder)
    if kind == "uniform":
        return uniform
    if kind == "buffer_v":
        return BufferValueGoals(buffer, learner, uniform, cfg.get("band", (0.2, 0.7)), cfg.get("recent_episodes", 50),
                                cfg.get("candidates", 256))
    raise ValueError(f"unknown goal proposer '{kind}'; known: uniform, buffer_v")
