"""Goal-conditioned SAC with hindsight relabeling."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..nets import GoalNet, adamw
from .common import Base, TanhGaussian, step

class SAC(Base):
    """Goal-conditioned SAC with hindsight relabeling (the `GoalSampler` goals), twin critics and
    an automatically tuned entropy temperature (target entropy -action_dim / 2)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        A = self.action_dim
        self.q1, self.q2, self.q1_t, self.q2_t = (GoalNet(self.z_dim, self.goal_dims, A, 1, self.w, self.d) for _ in range(4))
        self.actor = TanhGaussian(self.z_dim, self.goal_dims, A, self.w, self.d, self.cfg["action_bound"])
        self.log_alpha = nn.Parameter(torch.tensor(np.log(0.1), dtype=torch.float32))

    def setup(self):
        for t, s in ((self.q1_t, self.q1), (self.q2_t, self.q2)):
            t.load_state_dict(s.state_dict())
            t.requires_grad_(False)
        self.oq, self.oa = self.opt(self.q1, self.q2), self.opt(self.actor)
        self.oalpha = adamw([self.log_alpha], self.cfg["lr"], self.norm.mean.device)

    def act(self, z, g):
        return self.actor(self.zn(z), self.gn(g), deterministic=True)[0]

    @torch.no_grad()
    def explore(self, z, g):
        return self.actor(self.zn(z), self.gn(g))[0]

    def update(self, buf, sampler, gen):
        c = self.cfg
        b = sampler(c["batch"], gen)
        zn, gn, zn2 = self.zn(b["z"]), self.gn(b["g"]), self.zn(b["z_next"])
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, logp2 = self.actor(zn2, gn)
            q_t = torch.minimum(self.q1_t(zn2, gn, a2), self.q2_t(zn2, gn, a2)).squeeze(-1) - alpha * logp2
            target = (b["reached"] - 1) + c["gamma"] * (1 - b["reached"]) * q_t
        lq = step(self.oq, F.mse_loss(self.q1(zn, gn, b["chunk"]).squeeze(-1), target)
                  + F.mse_loss(self.q2(zn, gn, b["chunk"]).squeeze(-1), target))
        a, logp = self.actor(zn, gn)
        q = torch.minimum(self.q1(zn, gn, a), self.q2(zn, gn, a)).squeeze(-1)
        la = step(self.oa, (alpha * logp - q).mean())
        lalpha = step(self.oalpha, -(self.log_alpha * (logp.detach() - self.action_dim / 2)).mean())
        with torch.no_grad():
            for t, s in ((self.q1_t, self.q1), (self.q2_t, self.q2)):
                torch._foreach_lerp_(list(t.parameters()), list(s.parameters()), c["ema"])
        return {"loss_q": lq, "loss_actor": la, "loss_alpha": lalpha, "alpha": alpha}
