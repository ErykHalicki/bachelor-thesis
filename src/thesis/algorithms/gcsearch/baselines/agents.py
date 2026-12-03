"""The method registry and what turns a method name into a trained-and-scored agent."""

import torch
from torch import nn

from ..build import save_checkpoint
from ..planners import build_planner
from .common import GoalSampler
from .crl import CRL
from .dreamer import Dreamer
from .flow_gcbc import FlowGCBC
from .gcbc import GCBC
from .gciql import GCIQL
from .hiql import HIQL
from .sac import SAC

METHODS = {"gcbc": GCBC, "gcbc_flow": FlowGCBC, "gciql": GCIQL, "hiql": HIQL, "crl": CRL, "sac": SAC,
           "dreamer": Dreamer}


class PolicyOf:
    """A trained baseline as a planner: its policy's action, nothing more."""

    def __init__(self, agent):
        self.agent = agent
        self.last_value = None

    @torch.no_grad()
    def __call__(self, z, g, budgets):
        return self.agent.act(z, g)


def setup_agent(cfg, b, method, env, encoder, learner, buf, dev, seed):
    """The method's agent, its fitted feature statistics, the evaluation planners and one update."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    if method == "gcsearch":
        learner.norm.fit(buf, learner.gen)
        planners = {name: build_planner(name, cfg, learner, encoder) for name in cfg["eval"].get("planners", ["search", "policy"])}
        return learner, planners, lambda: learner.train(buf, 1, b["batch"])
    agent = METHODS[method](encoder.dim, encoder.goal_dims, learner.action_dim, b).to(dev)
    agent.norm.fit(buf, gen)
    agent.setup()
    sampler = GoalSampler(buf, agent.goal_of, b["gamma"], b["p_cur"], b["p_traj"], b["p_rand"])
    return agent, {"policy": PolicyOf(agent)}, lambda: agent.update(buf, sampler, gen)


def save_agent(path, agent, cfg, **extra):
    if isinstance(agent, nn.Module):
        torch.save({"state": agent.state_dict(), "config": cfg, **extra}, path)
    else:
        save_checkpoint(path, agent, cfg, **extra)
