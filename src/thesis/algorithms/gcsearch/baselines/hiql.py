"""HIQL: an action-free expectile V; a high policy picks the subgoal `subgoal` decisions ahead and a
low policy reaches it, both by AWR."""

import torch

from ..nets import GoalNet
from .common import Base, awr_weight, step

class HIQL(Base):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        G = len(self.goal_dims)
        self.v = GoalNet(self.z_dim, self.goal_dims, 0, 1, self.w, self.d)
        self.v_t = GoalNet(self.z_dim, self.goal_dims, 0, 1, self.w, self.d)
        self.high = GoalNet(self.z_dim, self.goal_dims, 0, G, self.w, self.d)
        self.low = GoalNet(self.z_dim, self.goal_dims, 0, self.action_dim, self.w, self.d)

    def setup(self):
        self.v_t.load_state_dict(self.v.state_dict())
        self.v_t.requires_grad_(False)
        self.ov, self.oh, self.ol = self.opt(self.v), self.opt(self.high), self.opt(self.low)

    def act(self, z, g):
        zn = self.zn(z)
        w = self.high(zn, self.gn(g))
        return self.low(zn, w).clamp(-5, 5)

    def update(self, buf, sampler, gen):
        c = self.cfg
        b = sampler(c["batch"], gen)
        zn, gn, zn2 = self.zn(b["z"]), self.gn(b["g"]), self.zn(b["z_next"])
        with torch.no_grad():
            target = (b["reached"] - 1) + c["gamma"] * (1 - b["reached"]) * self.v_t(zn2, gn).squeeze(-1)
        diff = target - self.v(zn, gn).squeeze(-1)
        lv = step(self.ov, (torch.where(diff > 0, c["expectile"], 1 - c["expectile"]) * diff ** 2).mean())
        with torch.no_grad():
            torch._foreach_lerp_(list(self.v_t.parameters()), list(self.v.parameters()), c["ema"])
        a = sampler.subgoal_batch(c["batch"], gen, c["subgoal"])
        zn, zn2 = self.zn(a["z"]), self.zn(a["z_next"])
        gn, wn = self.gn(self.goal_of(a["z_goal"])), self.gn(self.goal_of(a["z_sub"]))
        with torch.no_grad():
            adv_h = self.v(self.zn(a["z_sub"]), gn).squeeze(-1) - self.v(zn, gn).squeeze(-1)
            adv_l = self.v(zn2, wn).squeeze(-1) - self.v(zn, wn).squeeze(-1)
        lh = step(self.oh, (awr_weight(adv_h, c["awr_temp"]) * (self.high(zn, gn) - wn).pow(2).mean(-1)).mean())
        ll = step(self.ol, (awr_weight(adv_l, c["awr_temp"]) * (self.low(zn, wn) - a["chunk"]).pow(2).mean(-1)).mean())
        return {"loss_v": lv, "loss_high": lh, "loss_low": ll}
