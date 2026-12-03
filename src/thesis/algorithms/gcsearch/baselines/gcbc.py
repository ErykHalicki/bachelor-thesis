"""Goal-conditioned BC: MSE on chunks, hindsight goals uniform over the episode's future."""

import torch.nn.functional as F

from ..nets import GoalNet
from .common import Base, step

class GCBC(Base):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.pi = GoalNet(self.z_dim, self.goal_dims, 0, self.action_dim, self.w, self.d)
        self.o = None

    def setup(self):
        self.o = self.opt(self.pi)

    def act(self, z, g):
        return self.pi(self.zn(z), self.gn(g)).clamp(-5, 5)

    def update(self, buf, sampler, gen):
        b = buf.policy_batch(self.cfg["batch"], gen)
        return {"loss_pi": step(self.o, F.mse_loss(self.pi(self.zn(b["z"]), self.gn(self.goal_of(b["z_goal"]))), b["chunk"]))}
