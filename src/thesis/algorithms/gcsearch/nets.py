"""Goal value (TRL with an expectile), heteroscedastic Student-t goal policy (HT), chunk
Q-function, and a residual world model, all MLPs on features z and goals g = z[goal_dims].

V(z, g) is a logit of gamma ** (decisions to reach g). Q(z, a, g) is the same quantity after
executing chunk a first. The world model predicts the next decision's z as z + delta, delta
in units of the per-dimension std of real deltas. Every input is standardized with the
feature statistics `Normalizer.fit` takes from the first data it sees, kept in checkpoints.
"""

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn


def mlp(i, o, width=512, depth=4):
    layers = []
    for d in range(depth):
        layers += [nn.Linear(i if d == 0 else width, width), nn.LayerNorm(width), nn.GELU()]
    return nn.Sequential(*layers, nn.Linear(width, o))


class Normalizer(nn.Module):
    def __init__(self, z_dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(z_dim))
        self.register_buffer("std", torch.ones(z_dim))
        self.register_buffer("delta_std", torch.ones(z_dim))
        self.register_buffer("fitted", torch.zeros((), dtype=torch.bool))

    @torch.no_grad()
    def fit(self, buf, gen, n=16384):
        rows, _, _ = buf.transition_batch(n, gen, 1)
        std, delta = rows[:, 0].std(0), (rows[:, 1] - rows[:, 0]).std(0)
        self.mean.copy_(rows[:, 0].mean(0))
        self.std.copy_(torch.maximum(std, 0.1 * std.median()).clamp_min(1e-3))
        self.delta_std.copy_(torch.maximum(delta, 0.1 * delta.median()).clamp_min(1e-4))
        self.fitted.fill_(True)

    def forward(self, z):
        return (z - self.mean) / self.std


class GoalNet(nn.Module):
    """An MLP on [z, g, g - z[goal_dims]] (all standardized) and an optional extra input."""

    def __init__(self, z_dim, goal_dims, extra, out, width, depth):
        super().__init__()
        self.register_buffer("goal_dims", torch.as_tensor(goal_dims, dtype=torch.long))
        g = len(goal_dims)
        self.net = mlp(z_dim + 2 * g + extra, out, width, depth)

    def forward(self, zn, gn, extra=None):
        x = [zn, gn, gn - zn[..., self.goal_dims]] + ([extra] if extra is not None else [])
        return self.net(torch.cat(x, -1))


class Policy(GoalNet):
    """Heteroscedastic Student-t over a normalized action chunk, one scale per chunk (HT-Policies)."""

    def __init__(self, z_dim, goal_dims, action_dim, width, depth, nu=None, loss="ht", sample_sigma=0.0,
                 sigma_min=1e-3):
        super().__init__(z_dim, goal_dims, 0, action_dim + 1, width, depth)
        assert loss == "ht" or sample_sigma > 0, "an MSE policy has no sigma: set sample_sigma"
        self.action_dim, self.loss, self.sample_sigma, self.sigma_min = action_dim, loss, sample_sigma, sigma_min
        self.nu = float(nu or 4.0 * action_dim)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def dist(self, zn, gn):
        out = super().forward(zn, gn)
        return out[..., : self.action_dim], F.softplus(out[..., self.action_dim:] + math.log(math.e - 1)) + 1e-3

    def nll(self, zn, gn, a):
        mu, sigma = self.dist(zn, gn)
        if self.loss == "mse":
            return F.mse_loss(mu, a)
        sigma = sigma.squeeze(-1)
        r2 = ((a - mu) ** 2).sum(-1) / sigma ** 2
        return (self.action_dim * sigma.log() + 0.5 * (self.nu + self.action_dim) * torch.log1p(r2 / self.nu)).mean()

    def sample(self, zn, gn, mean_mask):
        mu, sigma = self.dist(zn, gn)
        sigma = torch.full_like(sigma, self.sample_sigma) if self.sample_sigma > 0 else sigma.clamp_min(self.sigma_min)
        chi2 = 2 * torch._standard_gamma(torch.full_like(mu[:, :1], self.nu / 2))
        a = mu + sigma * torch.randn_like(mu) * torch.sqrt(self.nu / chi2)
        return torch.where(mean_mask[:, None], mu, a).clamp(-5, 5)


class WorldModel(nn.Module):
    def __init__(self, z_dim, action_dim, width, depth):
        super().__init__()
        self.net = mlp(z_dim + action_dim, z_dim, width, depth)

    def forward(self, z, a, norm):
        return z + norm.delta_std * self.net(torch.cat([norm(z), a], -1))


def adamw(params, lr, device):
    fused = torch.device(device).type == "cuda"
    return torch.optim.AdamW(params, lr=lr, weight_decay=1e-4, fused=fused)


class Learner:
    """The networks, their optimizers and one gradient step of each objective."""

    def __init__(self, z_dim, goal_dims, action_dim, cfg, device, seed=0):
        torch.manual_seed(seed)
        self.device, self.cfg = torch.device(device), cfg
        self.z_dim, self.goal_dims, self.action_dim = z_dim, list(goal_dims), action_dim
        self.gamma, self.kappa, self.lam, self.ema = cfg["gamma"], cfg["kappa"], cfg["lam"], cfg["ema"]
        self.wm_k = cfg.get("wm_k", 4)
        w, d = cfg.get("width", 512), cfg.get("depth", 4)
        self.norm = Normalizer(z_dim).to(device)
        self.V = GoalNet(z_dim, goal_dims, 0, 1, w, d).to(device)
        self.V_bar = copy.deepcopy(self.V).requires_grad_(False)
        self.pi = Policy(z_dim, goal_dims, action_dim, w, d, loss=cfg.get("pi_loss", "ht"),
                         sample_sigma=cfg.get("sample_sigma", 0.0), sigma_min=cfg.get("sigma_min", 1e-3)).to(device)
        self.wm = WorldModel(z_dim, action_dim, w, d).to(device)
        self.Q = GoalNet(z_dim, goal_dims, action_dim, 1, w, d).to(device) if cfg.get("q", False) else None
        lr = cfg.get("lr", 3e-4)
        self.opts = {"V": adamw(self.V.parameters(), lr, device), "pi": adamw(self.pi.parameters(), lr, device),
                     "wm": adamw(self.wm.parameters(), lr, device)}
        if self.Q is not None:
            self.opts["Q"] = adamw(self.Q.parameters(), lr, device)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)

    def modules(self):
        mods = {"norm": self.norm, "V": self.V, "V_bar": self.V_bar, "pi": self.pi, "wm": self.wm}
        return mods if self.Q is None else {**mods, "Q": self.Q}

    def state_dict(self):
        return {k: m.state_dict() for k, m in self.modules().items()}

    def load_state_dict(self, state):
        for k, m in self.modules().items():
            if k in state:
                m.load_state_dict(state[k])
            elif k == "V_bar":
                m.load_state_dict(state["V"])

    def set_lr(self, lr):
        for opt in self.opts.values():
            for group in opt.param_groups:
                group["lr"] = lr

    def _goal(self, g):
        dims = self.V.goal_dims
        return (g - self.norm.mean[dims]) / self.norm.std[dims]

    def goal_of(self, z):
        return z[..., self.goal_dims]

    @torch.no_grad()
    def value(self, z, g):
        return torch.sigmoid(self.V(self.norm(z), self._goal(g)).squeeze(-1))

    @torch.no_grad()
    def q(self, z, a, g):
        return torch.sigmoid(self.Q(self.norm(z), self._goal(g), a).squeeze(-1))

    @torch.no_grad()
    def propose(self, z, g, mean_mask):
        return self.pi.sample(self.norm(z), self._goal(g), mean_mask)

    @torch.no_grad()
    def mean_action(self, z, g):
        return self.pi.dist(self.norm(z), self._goal(g))[0].clamp(-5, 5)

    @torch.no_grad()
    def predict(self, z, a):
        return self.wm(z, a, self.norm)

    def _step(self, name, loss):
        opt = self.opts[name]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss.detach()

    def _value_target(self, zn, gn, gap):
        return torch.where(gap <= 1, self.gamma ** gap.float(), torch.sigmoid(self.V_bar(zn, gn).squeeze(-1)))

    def value_step(self, buf, n):
        zi, zk, zj, d_ik, d_kj = buf.value_batch(n, self.gen)
        ni, nk = self.norm(zi), self.norm(zk)
        gk, gj = self._goal(self.goal_of(zk)), self._goal(self.goal_of(zj))
        with torch.no_grad():
            target = self._value_target(ni, gk, d_ik) * self._value_target(nk, gj, d_kj)
            v_now = torch.sigmoid(self.V_bar(ni, gj).squeeze(-1)).clamp_min(1e-4)
            w = (1 + torch.log(v_now) / math.log(self.gamma)) ** -self.lam
        logit = self.V(ni, gj).squeeze(-1)
        bce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
        weight = torch.where(target > torch.sigmoid(logit).detach(), self.kappa, 1 - self.kappa)
        loss = self._step("V", (w * weight * bce).sum() / w.sum())
        with torch.no_grad():
            torch._foreach_lerp_(list(self.V_bar.parameters()), list(self.V.parameters()), self.ema)
        return loss

    def policy_step(self, buf, n):
        b = buf.policy_batch(n, self.gen)
        return self.distill_step(b["z"], self.goal_of(b["z_goal"]), b["chunk"])

    def distill_step(self, z, g, a):
        return self._step("pi", self.pi.nll(self.norm(z), self._goal(g), a))

    def q_step(self, buf, n):
        b = buf.policy_batch(n, self.gen)
        g = self._goal(self.goal_of(b["z_goal"]))
        with torch.no_grad():
            later = self.gamma * torch.sigmoid(self.V_bar(self.norm(b["z_next"]), g).squeeze(-1))
            target = torch.where(b["gap"] <= 1, torch.full_like(later, self.gamma), later)
        logit = self.Q(self.norm(b["z"]), g, b["chunk"]).squeeze(-1)
        return self._step("Q", F.binary_cross_entropy_with_logits(logit, target))

    def wm_step(self, buf, n):
        """The model is fed its own predictions for up to `wm_k` decisions; the standardized error to
        the real rows is averaged over every decision that fits in its episode."""
        rows, chunks, mask = buf.transition_batch(n, self.gen, self.wm_k)
        z, total = rows[:, 0], 0.0
        for h in range(self.wm_k):
            z = self.wm(z, chunks[:, h], self.norm)
            err = ((z - rows[:, h + 1]) / self.norm.delta_std).pow(2).mean(-1)
            total = total + (err * mask[:, h]).sum()
        return self._step("wm", total / mask.sum())

    def train(self, buf, steps, batch):
        if not bool(self.norm.fitted):
            self.norm.fit(buf, self.gen)
        out = {}
        for _ in range(steps):
            out["loss_v"] = self.value_step(buf, batch)
            out["loss_pi"] = self.policy_step(buf, batch)
            out["loss_wm"] = self.wm_step(buf, batch)
            if self.Q is not None:
                out["loss_q"] = self.q_step(buf, batch)
        return out
