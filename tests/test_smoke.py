import os
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from thesis.experiments import build_experiment, exp_registry
from thesis.experiments.base import BaseExperiment
from thesis.experiments.smoke import SmokeExperiment
from thesis.experiments.training.base import TrainingMixin
from thesis.utils.optim import build_lr_scheduler


@pytest.fixture(autouse=True)
def _wandb_disabled():
    os.environ["WANDB_MODE"] = "disabled"


def _cfg(conditioning=("observation",)):
    dataset = {"backend": "dummy", "n": 128, "obs_dim": 8, "target_dim": 2, "weight_seed": 0}
    return OmegaConf.create(
        {
            "algorithm": {
                "name": "dummy",
                "obs_dim": 8,
                "target_dim": 2,
                "hidden": 16,
                "conditioning": list(conditioning),
                "predict": ["target"],
            },
            "dataset": {**dataset, "seed": 0},
            "eval": {**dataset, "seed": 1000, "n_eval": 64},
            "experiment": {
                "tasks": ["training", "validation"],
                "augment_on": "workers",
                "batch_size": 32,
                "optimizer": {"name": "adamw", "lr": 1e-3},
                "max_steps": 8,
                "log_every": 5,
                "mixed_precision": "no",
            },
        }
    )


def test_smoke(tmp_path):
    exp = SmokeExperiment(_cfg(), tmp_path)
    exp.exec_task("training")
    exp.exec_task("validation")
    assert (tmp_path / "model.pt").exists()


def test_modality_handshake_fails(tmp_path):
    exp = SmokeExperiment(_cfg(conditioning=("observation", "language")), tmp_path)
    with pytest.raises(ValueError, match="lacks modalities"):
        exp.exec_task("training")


def test_exec_task_unknown_raises(tmp_path):
    with pytest.raises(ValueError, match="not defined"):
        SmokeExperiment(_cfg(), tmp_path).exec_task("nonexistent")


@pytest.mark.parametrize("task", ["training", "validation"])
def test_task_loads_checkpoint(tmp_path, task):
    SmokeExperiment(_cfg(), tmp_path).exec_task("training")
    ckpt = tmp_path / "model.pt"
    SmokeExperiment(_cfg(), tmp_path, ckpt_path=ckpt).exec_task(task)
    assert ckpt.exists()


def test_training_only_experiment(tmp_path):
    class TrainOnly(TrainingMixin, BaseExperiment):
        pass

    exp = TrainOnly(_cfg(), tmp_path)
    exp.exec_task("training")
    assert (tmp_path / "model.pt").exists()
    with pytest.raises(ValueError, match="not defined"):
        exp.exec_task("validation")


def test_lr_schedule_advances_past_warmup():
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)
    sched = build_lr_scheduler(opt, warmup_steps=500, total_steps=10000)
    start = sched.get_last_lr()[0]
    for _ in range(5000):
        sched.step()
    assert abs(sched.get_last_lr()[0] - start) > 1e-6


def test_build_experiment_returns_registered_class():
    exp = build_experiment(OmegaConf.create({"experiment": {"_name": "smoke"}}), output_dir="runs")
    assert exp.__class__.__name__ == "SmokeExperiment"


def test_every_experiment_yaml_is_registered():
    # a yaml missing from exp_registry fails only at runtime on the cluster
    yamls = {p.stem for p in (Path(__file__).parent.parent / "configs" / "experiment").glob("*.yaml")}
    missing = yamls - set(exp_registry)
    assert not missing, f"experiment yamls without a registry entry: {sorted(missing)}"
