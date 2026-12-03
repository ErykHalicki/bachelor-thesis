"""Entry-point plumbing: YAML configs with `a.b=value` overrides, seeding, logging."""

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(path, overrides=()):
    """YAML config with `a.b.c=value` overrides (values parsed as YAML)."""
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        node, *parts = cfg, *key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(value)
    return cfg


def cli(description):
    import argparse

    p = argparse.ArgumentParser(description=description)
    p.add_argument("config")
    p.add_argument("overrides", nargs="*", help="key.sub=value")
    a = p.parse_args()
    return load_config(a.config, a.overrides)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Logger:
    """One JSON line per log call on stdout; mirrored to wandb when it is importable and enabled."""

    def __init__(self, cfg, name):
        self.run = None
        self.t0 = time.time()
        wb = cfg.get("wandb") or {}
        if os.environ.get("WANDB_MODE") != "disabled" and wb.get("enabled", True):
            try:
                import wandb

                self.run = wandb.init(project=wb.get("project", "thesis-gcsearch"), name=wb.get("name", name),
                                      config=cfg, dir=os.environ.get("WANDB_DIR"))
            except Exception as e:
                print(json.dumps({"wandb": f"disabled ({type(e).__name__}: {e})"}))

    def log(self, step, metrics):
        row = {"step": step, "time": round(time.time() - self.t0, 1)}
        row.update({k: (float(v) if torch.is_tensor(v) or isinstance(v, np.generic) else v)
                    for k, v in metrics.items()})
        print(json.dumps(row), flush=True)
        if self.run is not None:
            self.run.log(row, step=step)

    def finish(self):
        if self.run is not None:
            self.run.finish()
