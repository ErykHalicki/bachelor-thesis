"""Pieces shared by the baselines: hyperparameter defaults, hindsight goal batches, the agent
base class, a tanh-Gaussian actor and one optimizer step."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..nets import GoalNet, Normalizer, adamw

DEFAULTS = dict(steps=50000, batch=256, lr=3e-4, gamma=0.95, expectile=0.9, awr_temp=3.0, ema=0.005,
                p_cur=0.2, p_traj=0.5, p_rand=0.3, subgoal=3, flow_steps=10, bc_weight=1.0, crl_dim=64,
                noise=0.5, action_bound=5.0, wm_k=4, imagine=15, lam=0.95, entropy=3e-4, bins=255, min_std=0.1, max_std=1.0,
                return_decay=0.99, slow_rate=0.02, slow_reg=1.0,
                eval_every=10000, ckpt_every=10000, log_every=1000)


class GoalSampler:
    """Batches for value learning: (z, chunk, z_next, goal g, reached) from the replay buffer."""

    def __init__(self, buf, goal_of, gamma, p_cur, p_traj, p_rand):
        self.buf, self.goal_of, self.gamma = buf, goal_of, gamma
        total = p_cur + p_traj + p_rand
        self.p_cur, self.p_traj = p_cur / total, p_traj / total

    def __call__(self, n, gen):
        b, r, dev = self.buf, self.buf.r, self.buf.device
        u = lambda: torch.rand(n, generator=gen, device=dev)
        ep = b._episodes(b._cw_chunk, n, gen)
        L, off, aoff = b._lens[ep], b._roff[ep], b._aoff[ep]
        i = (u() * (L - r + 1)).long()
        geo = 1 + torch.floor(torch.log(u().clamp_min(1e-12)) / np.log(self.gamma)).long()
        j_traj = torch.minimum(i + (geo - 1) * r + 1 + (u() * r).long(), L)
        ep2 = b._episodes(b._cw_any, n, gen)
        rand_row = b._roff[ep2] + (u() * (b._lens[ep2] + 1)).long()
        kind = u()
        cur, traj = kind < self.p_cur, (kind >= self.p_cur) & (kind < self.p_cur + self.p_traj)
        row = torch.where(cur, off + i + r, torch.where(traj, off + j_traj, rand_row))
        reached = cur | (traj & (j_traj <= i + r))
        return dict(z=b.Z[off + i], chunk=b._chunks(aoff + i * b.stride), z_next=b.Z[off + i + r],
                    g=self.goal_of(b.Z[row]), reached=reached.float())

    def subgoal_batch(self, n, gen, k):
        """Actor batches with a subgoal k decisions ahead (clipped to the episode's end)."""
        b, r = self.buf, self.buf.r
        ep = b._episodes(b._cw_chunk, n, gen)
        L, off, aoff = b._lens[ep], b._roff[ep], b._aoff[ep]
        i = (torch.rand(n, generator=gen, device=b.device) * (L - r + 1)).long()
        j = i + r + (torch.rand(n, generator=gen, device=b.device) * (L - i - r + 1)).long()
        sub = torch.minimum(i + k * r, j)
        return dict(z=b.Z[off + i], z_next=b.Z[off + i + r], z_sub=b.Z[off + sub], z_goal=b.Z[off + j],
                    chunk=b._chunks(aoff + i * b.stride))


class Base(nn.Module):
    def __init__(self, z_dim, goal_dims, action_dim, cfg, w=512, d=4):
        super().__init__()
        self.z_dim, self.goal_dims, self.action_dim, self.cfg, self.w, self.d = z_dim, list(goal_dims), action_dim, cfg, w, d
        self.norm = Normalizer(z_dim)

    def zn(self, z):
        return self.norm(z)

    def gn(self, g):
        dims = self.goal_dims
        return (g - self.norm.mean[dims]) / self.norm.std[dims]

    def goal_of(self, z):
        return z[..., self.goal_dims]

    def opt(self, *mods):
        return adamw([p for m in mods for p in m.parameters()], self.cfg["lr"], self.norm.mean.device)

    @torch.no_grad()
    def explore(self, z, g):
        """The action executed during online practice: the policy's plus Gaussian noise."""
        a = self.act(z, g)
        return (a + self.cfg["noise"] * torch.randn_like(a)).clamp(-5, 5)


class TanhGaussian(nn.Module):
    """A goal-conditioned tanh-Gaussian actor over normalized chunks in [-bound, bound]."""

    def __init__(self, z_dim, goal_dims, action_dim, w, d, bound):
        super().__init__()
        self.net, self.A, self.bound = GoalNet(z_dim, goal_dims, 0, 2 * action_dim, w, d), action_dim, bound

    def forward(self, zn, gn, deterministic=False):
        out = self.net(zn, gn)
        mu, log_std = out[..., : self.A], out[..., self.A:].clamp(-5, 2)
        u = mu if deterministic else mu + log_std.exp() * torch.randn_like(mu)
        logp = (-0.5 * ((u - mu) / log_std.exp()) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        logp = logp - (2 * (np.log(2) - u - F.softplus(-2 * u))).sum(-1)
        return self.bound * torch.tanh(u), logp


def step(opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return loss.detach()


def awr_weight(adv, temp):
    return torch.exp(temp * adv).clamp(max=100.0)
