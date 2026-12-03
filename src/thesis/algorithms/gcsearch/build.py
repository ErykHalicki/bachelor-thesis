"""Building the pieces from a config, checkpoints, and the evaluation every entry point shares."""

import time

import torch

from .buffer import Buffer
from .encoders import build_encoder
from .envs import make_env
from .goals import demo_tasks, make_tasks
from .nets import Learner
from .planners import build_planner
from .rollout import evaluate


def build(cfg, num_envs, device, seed=0):
    env = make_env(cfg["env"], num_envs, device, seed)
    encoder = build_encoder(cfg.get("encoder"), env)
    learner = Learner(encoder.dim, encoder.goal_dims, env.chunk * env.action_dim, cfg["nets"], device, seed)
    return env, encoder, learner


def snap_dim(env):
    return int(env.snapshot().shape[1])


def make_buffer(env, encoder, capacity=0):
    return Buffer(encoder.dim, env.action_dim, env.chunk, env.obs_stride, snap_dim(env), capacity, env.device)


def save_checkpoint(path, learner, cfg, **extra):
    torch.save({"learner": learner.state_dict(), "z_dim": learner.z_dim, "goal_dims": learner.goal_dims,
                "action_dim": learner.action_dim, "config": cfg, **extra}, path)


def load_checkpoint(path, learner):
    ck = torch.load(path, map_location=learner.device, weights_only=False)
    assert (ck["z_dim"], list(ck["goal_dims"]), ck["action_dim"]) == (
        learner.z_dim, learner.goal_dims, learner.action_dim), f"{path} was trained on another env/encoder/chunk"
    learner.load_state_dict(ck["learner"])
    return ck


class Evaluator:
    """Fixed held-out task suites in a separate batched env (never practice data), each planner
    scored on each suite. Suites (`eval.suites`): `random`, uniformly random start and goal
    (keys `eval/<planner>/success`), and `demo`, a demonstration state and the one
    `eval.demo_offset` decisions later (keys `eval/demo/<planner>/success`). Planners are the
    ones `eval.planners` names, built with the top-level config, unless `planners` is given.
    The encoder is shared with the practising env."""

    def __init__(self, cfg, encoder, learner, device, planners=None):
        ev = cfg.get("eval", {})
        n, seed = ev.get("tasks", 200), ev.get("seed", 42)
        self.env = make_env(cfg["env"], n, device, seed=seed)
        self.encoder = encoder
        self.suites = {}
        for suite in ev.get("suites", ["random"]):
            if suite == "random":
                self.suites[""] = make_tasks(self.env, encoder, n, ev.get("budget", 25), seed)
            elif suite == "demo":
                self.suites["demo/"] = demo_tasks(cfg, self.env, encoder)
            else:
                raise ValueError(f"unknown eval suite '{suite}'; known: random, demo")
        self.planners = planners if planners is not None else {
            name: build_planner(name, cfg, learner, encoder) for name in ev.get("planners", ["search", "policy"])}

    def __call__(self):
        out, t0 = {}, time.time()
        for prefix, tasks in self.suites.items():
            for name, planner in self.planners.items():
                res = evaluate(self.env, self.encoder, tasks, planner)
                out.update({f"eval/{prefix}{name}/{k}": v for k, v in res.items()})
        out["eval/seconds"] = round(time.time() - t0, 1)
        return out
