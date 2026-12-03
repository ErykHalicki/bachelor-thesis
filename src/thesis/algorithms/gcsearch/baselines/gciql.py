"""IQL in goal space: twin Q, expectile V, AWR actor (`awr_temp`)."""

import torch
import torch.nn.functional as F

from ..nets import GoalNet
from .common import Base, awr_weight, step

class GCIQL(Base):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        A = self.action_dim
        self.q1, self.q2 = (GoalNet(self.z_dim, self.goal_dims, A, 1, self.w, self.d) for _ in range(2))
        self.q1_t, self.q2_t = (GoalNet(self.z_dim, self.goal_dims, A, 1, self.w, self.d) for _ in range(2))
        self.v = GoalNet(self.z_dim, self.goal_dims, 0, 1, self.w, self.d)
        self.pi = GoalNet(self.z_dim, self.goal_dims, 0, A, self.w, self.d)

    def setup(self):
        self.q1_t.load_state_dict(self.q1.state_dict())
        self.q2_t.load_state_dict(self.q2.state_dict())
        self.q1_t.requires_grad_(False)
        self.q2_t.requires_grad_(False)
        self.oq, self.ov, self.op = self.opt(self.q1, self.q2), self.opt(self.v), self.opt(self.pi)

    def act(self, z, g):
        return self.pi(self.zn(z), self.gn(g)).clamp(-5, 5)

    def update(self, buf, sampler, gen):
        c = self.cfg
        b = sampler(c["batch"], gen)
        zn, gn, zn2 = self.zn(b["z"]), self.gn(b["g"]), self.zn(b["z_next"])
        with torch.no_grad():
            q_t = torch.minimum(self.q1_t(zn, gn, b["chunk"]), self.q2_t(zn, gn, b["chunk"])).squeeze(-1)
            target = (b["reached"] - 1) + c["gamma"] * (1 - b["reached"]) * self.v(zn2, gn).squeeze(-1)
        v = self.v(zn, gn).squeeze(-1)
        diff = q_t - v
        lv = step(self.ov, (torch.where(diff > 0, c["expectile"], 1 - c["expectile"]) * diff ** 2).mean())
        lq = step(self.oq, F.mse_loss(self.q1(zn, gn, b["chunk"]).squeeze(-1), target)
                  + F.mse_loss(self.q2(zn, gn, b["chunk"]).squeeze(-1), target))
        with torch.no_grad():
            for t, s in ((self.q1_t, self.q1), (self.q2_t, self.q2)):
                torch._foreach_lerp_(list(t.parameters()), list(s.parameters()), c["ema"])
        a = buf.policy_batch(c["batch"], gen)
        zn, gn = self.zn(a["z"]), self.gn(self.goal_of(a["z_goal"]))
        with torch.no_grad():
            adv = torch.minimum(self.q1_t(zn, gn, a["chunk"]), self.q2_t(zn, gn, a["chunk"])).squeeze(-1) - self.v(zn, gn).squeeze(-1)
        err = (self.pi(zn, gn) - a["chunk"]).pow(2).mean(-1)
        lp = step(self.op, (awr_weight(adv, c["awr_temp"]) * err).mean())
        return {"loss_v": lv, "loss_q": lq, "loss_pi": lp}
