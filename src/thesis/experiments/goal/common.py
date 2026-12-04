"""Driving a model in a batched goal env (envs/goal_env.py): what practice, collection and
the goal-reaching eval share.

GoalDriver keeps each world's recent dataset-keyed frames and lays them out the way the model
reads a batch: per field, the history rows at `model.field_offsets` (offsets <= 0 from the
newest frame), then one row per sampled-row name in `model.goal_fields`, each holding the
goal. It normalizes with the model's `norm_stats`, calls `model.act`, and turns the
normalized chunk back into env actions (unnormalized, clipped to `action_clip`). Datasets
recorded here store those env actions, so a model trained on them closes the loop.

EpisodeRecorder accumulates one world's rows (frame t with the action applied at t, the
episode's last frame with a zero action) for the replay buffer or a LeRobot dataset.
"""

import numpy as np
import torch

from thesis.utils.normalize import Normalizer

ACTION = "action"


def default_stats(env, n=4096, seed=0):
    """Mean/std stats for a model starting from scratch in `env`: observation fields from
    `n` random states, actions from the env's action scale."""
    rng = np.random.default_rng(seed)
    obs = env.observe_states(env.random_states(n, rng))
    stats = {}
    for key, value in obs.items():
        if key == "snap" or not value.is_floating_point():
            continue
        flat = value.float().reshape(-1, value.shape[-1])
        stats[key] = {"mean": flat.mean(0).tolist(),
                      "std": flat.std(0).clamp_min(1e-6).tolist(),
                      "min": flat.min(0).values.tolist(), "max": flat.max(0).values.tolist()}
    scale = float(env.action_clip or env.action_scale)
    stats[ACTION] = {"mean": [0.0] * env.action_dim, "std": [scale] * env.action_dim,
                     "min": [-scale] * env.action_dim, "max": [scale] * env.action_dim}
    return stats


class GoalDriver:
    def __init__(self, model, env):
        self.model, self.env = model, env
        self.offsets = {f: list(v) for f, v in dict(model.field_offsets).items()}
        self.goal_fields = {f: list(v) for f, v in dict(model.goal_fields).items()}
        self.hist_len = int(model.obs_len)
        stats = getattr(model, "norm_stats", None)
        self.norm = (Normalizer(stats, getattr(model, "norm_method", None) or "mean_std")
                     .to(env.device) if stats else None)
        self.hist, self.goal = {}, {}

    def _normalize(self, key, x):
        if self.norm is None or not x.is_floating_point():
            return x
        return self.norm.normalize(key, x.float())

    def reset(self, obs, goal_obs, mask=None):
        """Start (the `mask` rows of) the worlds from env frame `obs` toward goal frame
        `goal_obs`: the history is the first frame repeated, past actions zero."""
        B = next(v for k, v in obs.items() if k != "snap").shape[0]
        mask = torch.ones(B, dtype=torch.bool, device=self.env.device) if mask is None else mask
        for f in self.offsets:
            if f == ACTION:
                fresh = torch.zeros(B, self.hist_len, self.env.action_dim, device=self.env.device)
            else:
                fresh = obs[f].unsqueeze(1).expand(B, self.hist_len, *obs[f].shape[1:])
            if f not in self.hist:
                self.hist[f] = fresh.clone()
            else:
                self.hist[f][mask] = fresh[mask].to(self.hist[f].dtype)
        for f in self.goal_fields:
            if f not in goal_obs:
                raise ValueError(f"the model reads its goal from '{f}', which the env does not emit")
            if f not in self.goal:
                self.goal[f] = goal_obs[f].clone()
            else:
                self.goal[f][mask] = goal_obs[f][mask].to(self.goal[f].dtype)

    def push(self, frames, actions=None):
        """Append a step's frames ({field: (B, T, ...)}) and the raw actions that made them."""
        for f in self.hist:
            if f == ACTION:
                if actions is not None:
                    new = actions.to(self.hist[f].dtype)
                    self.hist[f] = torch.cat([self.hist[f], new], 1)[:, -self.hist_len:]
            else:
                self.hist[f] = torch.cat([self.hist[f], frames[f].to(self.hist[f].dtype)],
                                         1)[:, -self.hist_len:]

    def batch(self):
        """The model's normalized obs dict for every world."""
        out = {}
        for f in set(self.offsets) | set(self.goal_fields):
            parts = []
            if f in self.offsets:
                idx = [self.hist_len - 1 + o for o in self.offsets[f]]
                parts.append(self.hist[f][:, idx])
            for _ in self.goal_fields.get(f, ()):
                parts.append(self.goal[f][:, None])
            out[f] = self._normalize(f, torch.cat(parts, 1) if len(parts) > 1 else parts[0])
        return out

    def to_env(self, chunk):
        """A normalized action chunk (B, T, A) -> env actions, the first `env.chunk` steps."""
        raw = self.norm.unnormalize(ACTION, chunk.float()) if self.norm is not None else chunk
        raw = raw[:, :self.env.chunk]
        if raw.shape[1] < self.env.chunk:
            raise ValueError(f"the model's chunk has {raw.shape[1]} steps, the env takes "
                             f"{self.env.chunk}")
        clip = self.env.action_clip
        return raw.clamp(-clip, clip) if clip is not None else raw

    @torch.no_grad()
    def act(self, explore=False):
        """(env actions (B, chunk, A), value estimate (B,) or None)."""
        chunk = self.model.act(self.batch(), explore=explore)
        value = getattr(self.model, "last_value", None)
        return self.to_env(chunk), value


def reached(env, frames, goal_snaps):
    """(B,) bool: the env's success check passed at any step of a chunk's `frames`."""
    snaps = frames["snap"]
    return torch.stack([env.success(snaps[:, t], goal_snaps) for t in range(snaps.shape[1])], 1).any(1)


class EpisodeRecorder:
    """Rows of one world's episode: every frame with the action applied at it."""

    def __init__(self, fields, action_dim):
        self.fields, self.action_dim = list(fields), int(action_dim)
        self.frames = {f: [] for f in self.fields}
        self.actions = []

    def start(self, obs, i):
        for f in self.fields:
            self.frames[f].append(obs[f][i:i + 1].cpu())

    def step(self, frames, actions, i):
        self.actions.append(actions[i].cpu())
        for f in self.fields:
            self.frames[f].append(frames[f][i].cpu())

    def __len__(self):
        return sum(len(a) for a in self.actions)

    def episode(self):
        """{field: (L, ...)} plus `action` (L, A), the last frame's action zero."""
        out = {f: torch.cat(v) for f, v in self.frames.items()}
        L = len(next(iter(out.values())))
        acts = torch.cat(self.actions) if self.actions else torch.zeros(0, self.action_dim)
        out[ACTION] = torch.cat([acts, torch.zeros(L - len(acts), self.action_dim)]).float()
        return out
