"""DreamerV3's actor-critic learning in a learned model's imagination, goal-conditioned, on features z.

Push-T's features are Markov, so a residual MLP dynamics model (gcsearch's, multi-step loss)
replaces the RSSM, and a continue head p(goal reached | z', g) trained on relabeled goals
replaces the reward and continue heads: in imagination the reward is p - 1 and the
continuation 1 - p. Everything else follows DreamerV3 (Hafner et al. 2023):

    actor    bounded normal (tanh mean, std in [min_std, max_std], actions in [-1, 1] times
             `action_bound`), REINFORCE on (R^lambda - v) / max(1, S), S the EMA (`return_decay`)
             of the 5th-95th percentile range of the returns, entropy bonus `entropy`
    critic   symlog two-hot distribution over `bins` bins, trained on the lambda-returns of
             `imagine`-decision rollouts, regularized towards its EMA (`slow_rate`, `slow_reg`)
    weights  every step of a rollout counts with the product of the continuations before it
"""

import torch
import torch.nn.functional as F
from torch import nn

from ..nets import GoalNet, WorldModel
from .common import Base, step


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs())


class TwoHotCritic(nn.Module):
    def __init__(self, z_dim, goal_dims, w, d, bins):
        super().__init__()
        self.net = GoalNet(z_dim, goal_dims, 0, bins, w, d)
        nn.init.zeros_(self.net.net[-1].weight)
        nn.init.zeros_(self.net.net[-1].bias)
        self.register_buffer("bins", torch.linspace(-20, 20, bins))

    def forward(self, zn, gn):
        return self.net(zn, gn)

    def mean(self, logits):
        return symexp((logits.softmax(-1) * self.bins).sum(-1))

    def loss(self, logits, target):
        x = symlog(target).clamp(self.bins[0], self.bins[-1]).contiguous()
        hi = torch.searchsorted(self.bins, x).clamp(1, len(self.bins) - 1)
        lo_v, hi_v = self.bins[hi - 1], self.bins[hi]
        w_hi = ((x - lo_v) / (hi_v - lo_v))[..., None]
        target = torch.zeros_like(logits).scatter_(-1, (hi - 1)[..., None], 1 - w_hi).scatter_add_(-1, hi[..., None], w_hi)
        return -(target * logits.log_softmax(-1)).sum(-1)


class BoundedNormal(nn.Module):
    def __init__(self, z_dim, goal_dims, action_dim, w, d, min_std, max_std):
        super().__init__()
        self.net, self.A, self.min_std, self.max_std = GoalNet(z_dim, goal_dims, 0, 2 * action_dim, w, d), action_dim, min_std, max_std

    def forward(self, zn, gn):
        out = self.net(zn, gn)
        std = (self.max_std - self.min_std) * torch.sigmoid(out[..., self.A:] + 2.0) + self.min_std
        return torch.distributions.Normal(torch.tanh(out[..., : self.A]), std)


class Dreamer(Base):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        c = self.cfg
        self.wm = WorldModel(self.z_dim, self.action_dim, self.w, self.d)
        self.reach = GoalNet(self.z_dim, self.goal_dims, 0, 1, self.w, self.d)
        self.critic, self.slow = (TwoHotCritic(self.z_dim, self.goal_dims, self.w, self.d, c["bins"]) for _ in range(2))
        self.actor = BoundedNormal(self.z_dim, self.goal_dims, self.action_dim, self.w, self.d, c["min_std"], c["max_std"])
        self.register_buffer("ret_lo", torch.zeros(()))
        self.register_buffer("ret_hi", torch.zeros(()))

    def setup(self):
        self.slow.load_state_dict(self.critic.state_dict())
        self.slow.requires_grad_(False)
        self.ow, self.orr, self.oc, self.oa = self.opt(self.wm), self.opt(self.reach), self.opt(self.critic), self.opt(self.actor)

    def to_env(self, u):
        return self.cfg["action_bound"] * u.clamp(-1, 1)

    def act(self, z, g):
        return self.to_env(self.actor(self.zn(z), self.gn(g)).mean)

    @torch.no_grad()
    def explore(self, z, g):
        return self.to_env(self.actor(self.zn(z), self.gn(g)).sample())

    def world_model_step(self, buf, gen):
        c = self.cfg
        rows, chunks, mask = buf.transition_batch(c["batch"], gen, c["wm_k"])
        z, total = rows[:, 0], 0.0
        for h in range(c["wm_k"]):
            z = self.wm(z, chunks[:, h], self.norm)
            total = total + (((z - rows[:, h + 1]) / self.norm.delta_std).pow(2).mean(-1) * mask[:, h]).sum()
        return step(self.ow, total / mask.sum())

    @torch.no_grad()
    def imagine(self, z, gn):
        c = self.cfg
        states, samples, rewards, conts = [z], [], [], []
        for _ in range(c["imagine"]):
            u = self.actor(self.zn(z), gn).sample()
            z = self.wm(z, self.to_env(u), self.norm)
            p = torch.sigmoid(self.reach(self.zn(z), gn).squeeze(-1))
            states.append(z)
            samples.append(u)
            rewards.append(p - 1)
            conts.append(1 - p)
        S = torch.stack(states, 1)
        values = self.critic.mean(self.critic(self.zn(S), gn[:, None].expand(-1, S.shape[1], -1)))
        ret, returns = values[:, -1], []
        for t in reversed(range(c["imagine"])):
            ret = rewards[t] + c["gamma"] * conts[t] * ((1 - c["lam"]) * values[:, t + 1] + c["lam"] * ret)
            returns.insert(0, ret)
        weight = torch.cumprod(torch.stack([torch.ones_like(conts[0])] + conts[:-1], 1), 1)
        return S[:, :-1], torch.stack(samples, 1), torch.stack(returns, 1), values[:, :-1], weight

    def update(self, buf, sampler, gen):
        c = self.cfg
        lw = self.world_model_step(buf, gen)
        b = sampler(c["batch"], gen)
        gn = self.gn(b["g"])
        lr_ = step(self.orr, F.binary_cross_entropy_with_logits(self.reach(self.zn(b["z_next"]), gn).squeeze(-1), b["reached"]))
        states, samples, R, base, weight = self.imagine(b["z"], gn)
        zn, gn_t = self.zn(states), gn[:, None].expand(-1, states.shape[1], -1)
        with torch.no_grad():
            lo, hi = torch.quantile(R.flatten(), torch.tensor([0.05, 0.95], device=R.device))
            self.ret_lo.lerp_(lo, 1 - c["return_decay"])
            self.ret_hi.lerp_(hi, 1 - c["return_decay"])
            adv = (R - base) / torch.clamp(self.ret_hi - self.ret_lo, min=1.0)
        dist = self.actor(zn, gn_t)
        la = step(self.oa, -(weight * (adv * dist.log_prob(samples).sum(-1) + c["entropy"] * dist.entropy().sum(-1))).mean())
        logits = self.critic(zn, gn_t)
        with torch.no_grad():
            slow = self.slow.mean(self.slow(zn, gn_t))
        lc = step(self.oc, (weight * (self.critic.loss(logits, R) + c["slow_reg"] * self.critic.loss(logits, slow))).mean())
        with torch.no_grad():
            torch._foreach_lerp_(list(self.slow.parameters()), list(self.critic.parameters()), c["slow_rate"])
        return {"loss_wm": lw, "loss_reach": lr_, "loss_actor": la, "loss_critic": lc,
                "return_scale": (self.ret_hi - self.ret_lo).detach(), "imagined_reach": 1 - weight[:, -1].mean()}
