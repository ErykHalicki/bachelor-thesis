"""Shared by the gcsearch tasks: seeding, the device, the envs they act in, and logging."""

import json
import random
import time

import numpy as np
import torch

from thesis.envs import make_env


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def practice_env(cfg, device, seed):
    """The one world the agent trains in (`env` in the config)."""
    return make_env(cfg["env"], 1, device, seed)


def eval_env(cfg, device):
    """The batched env the held-out task suites run in: `eval.tasks` worlds seeded by `eval.seed`."""
    ev = cfg.get("eval", {})
    return make_env(cfg["env"], ev.get("tasks", 200), device, seed=ev.get("seed", 42))


class Logger:
    """One JSON line per log call on stdout, mirrored to the wandb run main.py opened (if any)."""

    def __init__(self):
        self.t0 = time.time()
        try:
            import wandb

            self.run = wandb.run
        except ImportError:
            self.run = None

    def log(self, step, metrics):
        row = {"step": step, "time": round(time.time() - self.t0, 1)}
        row.update({k: (float(v) if torch.is_tensor(v) or isinstance(v, np.generic) else v)
                    for k, v in metrics.items()})
        print(json.dumps(row), flush=True)
        if self.run is not None:
            self.run.log(row)

    def finish(self):
        pass
