"""experiment.effective_batch (micro-batch accumulation and fitting) and
experiment.gradient_checkpointing."""

import math
import os

import pytest
import torch
from omegaconf import OmegaConf

from thesis.algorithms import build_algorithm
from thesis.algorithms.dummy import DummyAlgorithm
from thesis.experiments.smoke import SmokeExperiment
from thesis.experiments.training.base import TrainingMixin

from test_generic_vit_predictor import lewm_cfg, make_batch
from test_smoke import _cfg


class FakeAcc:
    def __init__(self, num_processes=1):
        self.num_processes = num_processes
        self.printed = []

    def print(self, *args):
        self.printed.append(" ".join(str(a) for a in args))


def accum(batch_size, effective_batch, num_processes=1):
    return TrainingMixin._accumulation_steps(FakeAcc(num_processes), batch_size, effective_batch)


@pytest.mark.parametrize("batch_size, effective_batch, num_processes, steps", [
    (64, None, 1, 1), (64, 0, 1, 1),
    (64, 256, 1, 4), (48, 256, 1, 6), (256, 256, 1, 1),
    (64, 256, 4, 1), (64, 256, 2, 2),
])
def test_accumulation_steps(batch_size, effective_batch, num_processes, steps):
    assert accum(batch_size, effective_batch, num_processes) == steps


def test_micro_batch_larger_than_target_warns_and_does_not_accumulate():
    acc = FakeAcc()
    assert TrainingMixin._accumulation_steps(acc, 512, 256) == 1
    assert any("warning" in line for line in acc.printed)


fit = TrainingMixin._fit_micro_batch


def test_fit_shrinks_micro_batch_onto_the_target():
    assert fit(120, 256) == 86


def test_fit_never_adds_a_window():
    for safe in range(1, 600, 7):
        for target in (1, 64, 256, 512):
            fitted = fit(safe, target)
            assert fitted <= safe
            assert math.ceil(target / fitted) == math.ceil(target / max(1, min(safe, target)))
            assert fitted * math.ceil(target / fitted) >= target


def test_fit_large_safe_batch_caps_at_target():
    assert fit(539, 512) == 512
    assert fit(256, 256) == 256


def _run(tmp_path, monkeypatch, **experiment):
    os.environ["WANDB_MODE"] = "disabled"
    cfg = _cfg()
    cfg.experiment.update(experiment)

    steps = {"opt": 0, "micro": 0}

    def counted(name, fn):
        def wrapper(self, *args, **kwargs):
            steps[name] += 1
            return fn(self, *args, **kwargs)
        return wrapper

    monkeypatch.setattr(torch.optim.AdamW, "step", counted("opt", torch.optim.AdamW.step))
    monkeypatch.setattr(DummyAlgorithm, "loss", counted("micro", DummyAlgorithm.loss))
    SmokeExperiment(cfg, tmp_path).exec_task("training")
    return steps


@pytest.mark.parametrize("extra, micro", [({"effective_batch": 32}, 24), ({}, 6)])
def test_max_steps_counts_optimizer_steps_not_micro_batches(tmp_path, monkeypatch, extra, micro):
    steps = _run(tmp_path, monkeypatch, batch_size=8, max_steps=6, **extra)
    assert steps == {"opt": 6, "micro": micro}


def test_accumulated_gradient_matches_the_full_batch():
    """Four quarter-batches scaled by 1/accum sum to the whole batch's gradient."""
    torch.manual_seed(0)
    cfg = OmegaConf.create({"name": "dummy", "obs_dim": 8, "target_dim": 2, "hidden": 16,
                            "conditioning": ["observation"], "predict": ["target"]})
    algo = build_algorithm(cfg)
    batch = {"observation": torch.randn(32, 8), "target": torch.randn(32, 2)}

    algo.loss(batch)["loss"].backward()
    full = [p.grad.clone() for p in algo.parameters()]

    algo.zero_grad()
    for i in range(4):
        micro = {k: v[i * 8:(i + 1) * 8] for k, v in batch.items()}
        (algo.loss(micro)["loss"] / 4).backward()

    for expected, got in zip(full, (p.grad for p in algo.parameters())):
        assert torch.allclose(expected, got, atol=1e-6)


def test_gradient_checkpointing_reaches_trunk_and_encoders():
    algo = build_algorithm(lewm_cfg())
    algo.set_gradient_checkpointing(True)
    assert algo.predictor.gradient_checkpointing
    assert algo.encoders["vit"].gradient_checkpointing

    algo.set_gradient_checkpointing(False)
    assert not algo.predictor.gradient_checkpointing
    assert not algo.encoders["vit"].gradient_checkpointing


def test_checkpointed_forward_matches_the_plain_one():
    torch.manual_seed(0)
    algo = build_algorithm(lewm_cfg())
    batch = make_batch(action_rows=3, b=2)
    algo.train()

    torch.manual_seed(1)
    plain = algo.loss(batch)["loss"]
    algo.set_gradient_checkpointing(True)
    torch.manual_seed(1)
    checkpointed = algo.loss(batch)["loss"]

    assert torch.allclose(plain, checkpointed, atol=1e-5)
