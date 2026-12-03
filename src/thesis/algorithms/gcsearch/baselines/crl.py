"""Contrastive RL: InfoNCE critic phi(z, a) . psi(g), DDPG+BC actor (`bc_weight`)."""

import torch
import torch.nn.functional as F

from ..nets import GoalNet, mlp
from .common import Base, step

class CRL(Base):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        D, G = self.cfg["crl_dim"], len(self.goal_dims)
        self.phi = mlp(self.z_dim + self.action_dim, D, self.w, self.d)
        self.psi = mlp(G, D, self.w, self.d)
        self.pi = GoalNet(self.z_dim, self.goal_dims, 0, self.action_dim, self.w, self.d)

    def setup(self):
        self.oc, self.op = self.opt(self.phi, self.psi), self.opt(self.pi)

    def critic(self, zn, a, gn):
        return self.phi(torch.cat([zn, a], -1)), self.psi(gn)

    def act(self, z, g):
        return self.pi(self.zn(z), self.gn(g)).clamp(-5, 5)

    def update(self, buf, sampler, gen):
        c = self.cfg
        b = sampler.subgoal_batch(c["batch"], gen, 1)
        zn = self.zn(b["z"])
        f = b["z_goal"]
        gn = self.gn(self.goal_of(f))
        sa, g = self.critic(zn, b["chunk"], gn)
        logits = sa @ g.T
        labels = torch.arange(len(logits), device=logits.device)
        lc = step(self.oc, F.cross_entropy(logits, labels))
        a = self.pi(zn, gn)
        sa, g = self.critic(zn, a, gn)
        q = (sa * g.detach()).sum(-1)
        lp = step(self.op, -(q / q.abs().mean().detach()).mean() + c["bc_weight"] * F.mse_loss(a, b["chunk"]))
        return {"loss_critic": lc, "loss_pi": lp}
