"""How one stable-envs environment maps onto a states-only dataset.

A binding is the only environment-specific code path: which state fields a dataset row
fills, which reset options a goal-reaching task needs, which columns are proprioception,
and which appearance shifts exist. Everything else in `thesis.envs` is generic.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs" / "sim"


@dataclass(frozen=True)
class Shift:
    name: str
    variation: dict = field(default_factory=dict)
    corrupt: dict | None = None


@dataclass(frozen=True)
class EnvBinding:
    name: str
    env: str
    kwargs: dict
    frameskip: int
    action_dim: int
    observation_leaf: str
    proprio_columns: tuple
    leaves: dict
    zero: tuple
    reset_options: dict
    shifts: dict

    @classmethod
    def load(cls, name_or_path):
        path = Path(name_or_path)
        if not path.suffix:
            path = CONFIG_DIR / f"{name_or_path}.yaml"
        cfg = yaml.safe_load(path.read_text())
        shifts = {k: Shift(k, dict(v.get("variation") or {}), v.get("corrupt"))
                  for k, v in (cfg.get("shifts") or {"default": {}}).items()}
        return cls(
            name=path.stem, env=cfg["env"], kwargs=dict(cfg.get("kwargs") or {}),
            frameskip=int(cfg.get("frameskip", 1)), action_dim=int(cfg["action_dim"]),
            observation_leaf=cfg["observation_leaf"],
            proprio_columns=tuple(cfg.get("proprio_columns") or ()),
            leaves={k: tuple(v) for k, v in cfg["leaves"].items()},
            zero=tuple(cfg.get("zero") or ()), reset_options=dict(cfg["reset_options"]),
            shifts=shifts,
        )

    @property
    def chunk_dim(self):
        """Width of one model step's action: `frameskip` env actions concatenated."""
        return self.frameskip * self.action_dim

    def shift(self, name):
        if name not in self.shifts:
            raise KeyError(f"{self.name} has no shift '{name}'; known: {sorted(self.shifts)}")
        return self.shifts[name]

    def task_options(self, start_row, goal_row, shift=None):
        """Reset options that put one environment at `start_row` with `goal_row` as goal."""
        rows = {"start": start_row, "goal": goal_row}
        options: dict = {opt: np.asarray(rows[src], np.float64) for opt, src in self.reset_options.items()}
        options.update(self.variation_options(shift) or {})
        return options

    def variation_options(self, shift=None):
        if shift is None or not shift.variation:
            return None
        return {"variation_values": {k: np.asarray(v) for k, v in shift.variation.items()}}
