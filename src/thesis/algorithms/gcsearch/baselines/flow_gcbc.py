"""Goal-conditioned BC with a flow-matching policy (`flow_steps` Euler steps)."""

import torch
import torch.nn.functional as F

from ..nets import GoalNet
from .common import Base, step

class FlowGCBC(Base):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.v = GoalNet(self.z_dim, self.goal_dims, self.action_dim + 1, self.action_dim, self.w, self.d)
        self.o = None

    def setup(self):
        self.o = self.opt(self.v)

    @torch.no_grad()
    def act(self, z, g):
        zn, gn = self.zn(z), self.gn(g)
        a = torch.randn(len(z), self.action_dim, device=z.device)
        n = self.cfg["flow_steps"]
        for s in range(n):
            t = torch.full((len(z), 1), s / n, device=z.device)
            a = a + self.v(zn, gn, torch.cat([a, t], -1)) / n
        return a.clamp(-5, 5)

    def update(self, buf, sampler, gen):
        b = buf.policy_batch(self.cfg["batch"], gen)
        x1 = b["chunk"]
        x0 = torch.randn_like(x1)
        t = torch.rand(len(x1), 1, device=x1.device)
        xt = (1 - t) * x0 + t * x1
        pred = self.v(self.zn(b["z"]), self.gn(self.goal_of(b["z_goal"])), torch.cat([xt, t], -1))
        return {"loss_pi": step(self.o, F.mse_loss(pred, x1 - x0))}
