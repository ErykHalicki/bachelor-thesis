"""PLACEHOLDER data for the draft's figures. Every number here is invented; no experiment has been run."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "projects/paper-figures"))
import figdata

SEED = 0
SEEDS = 3
ROUNDS = np.arange(11)
here = Path(__file__).parent / "data"
rng = np.random.default_rng(SEED)


def reference(level, spread=2.0):
    """A model that is not trained: one evaluation per seed, drawn at every round."""
    return np.repeat(level + rng.normal(0, spread, (SEEDS, 1)), len(ROUNDS), axis=1)


def rise(start, end, rate=3.5, noise=2.5):
    shape = (1 - np.exp(-ROUNDS / rate)) / (1 - np.exp(-ROUNDS[-1] / rate))
    return start + (end - start) * shape + rng.normal(0, noise, (SEEDS, len(ROUNDS)))


figdata.curve(here / "learn_base.csv", ROUNDS, reference(20))
figdata.curve(here / "learn_frontier.csv", ROUNDS, reference(60))
for name, end in {"kl_1": 25, "kl_0p1": 35, "kl_0p01": 45, "kl_0": 50}.items():
    figdata.curve(here / f"{name}.csv", ROUNDS, rise(20, end))

true_s = np.arange(0, 22, 2)
figdata.curve(here / "calib_demos.csv", true_s, true_s + rng.normal(0, 0.8, (SEEDS, len(true_s))))
figdata.curve(here / "calib_agent.csv", true_s, 2 + 0.8 * true_s + rng.normal(0, 1.5, (SEEDS, len(true_s))))

figdata.curve(here / "false_reach_frozen.csv", ROUNDS, 4 + 3 * ROUNDS + rng.normal(0, 2.0, (SEEDS, len(ROUNDS))))
figdata.curve(here / "false_reach_retrained.csv", ROUNDS, 4 + 0.2 * ROUNDS + rng.normal(0, 1.2, (SEEDS, len(ROUNDS))))
