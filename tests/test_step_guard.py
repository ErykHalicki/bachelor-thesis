"""The training loop's guard against non-finite steps and runs that have stopped training."""
import os

import pytest
import torch

from thesis.algorithms.dummy import DummyAlgorithm
from thesis.experiments import Experiment
from thesis.utils.step_guard import DeadRunError, StepGuard

from test_smoke import _cfg


def _train(tmp_path, monkeypatch, loss=None, **experiment):
    os.environ["WANDB_MODE"] = "disabled"
    cfg = _cfg()
    cfg.experiment.update(experiment)
    if loss is not None:
        monkeypatch.setattr(DummyAlgorithm, "loss", loss)
    exp = Experiment(cfg, tmp_path)
    exp.exec_task("training")
    return exp


def _every(n, value):
    """A loss that is `value` on every n-th call and the regression loss otherwise."""
    calls = {"n": 0}
    original = DummyAlgorithm.loss

    def loss(self, batch):
        calls["n"] += 1
        out = original(self, batch)
        if calls["n"] % n == 0:
            out["loss"] = out["loss"] * value
        return out
    return loss


def test_a_nonfinite_loss_is_refused_and_training_goes_on(tmp_path, monkeypatch):
    backward = {"n": 0}
    original = torch.Tensor.backward

    def counted(self, *args, **kwargs):
        assert torch.isfinite(self).all(), "a non-finite loss reached backward"
        backward["n"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "backward", counted)
    exp = _train(tmp_path, monkeypatch, loss=_every(3, float("nan")), max_steps=8,
                 step_guard={"window": 100})
    assert all(torch.isfinite(p).all() for p in exp.algo.parameters())
    assert backward["n"] == 8
    kept = sorted((tmp_path / "nonfinite").glob("*.pt"))
    assert kept
    record = torch.load(kept[0], weights_only=False)
    assert record["terms"]["loss"] != record["terms"]["loss"]
    assert "observation" in record["batch"]


def test_too_many_nonfinite_losses_stop_the_run(tmp_path, monkeypatch):
    with pytest.raises(DeadRunError, match="non-finite loss"):
        _train(tmp_path, monkeypatch, loss=_every(2, float("inf")), max_steps=40,
               step_guard={"window": 8, "max_nonfinite_fraction": 0.2})


def test_a_run_whose_gradients_are_zero_stops(tmp_path, monkeypatch):
    def flat(self, batch):
        return {"loss": 0.0 * self(batch["observation"]).sum() + 1.0}

    with pytest.raises(DeadRunError, match="exactly 0"):
        _train(tmp_path, monkeypatch, loss=flat, max_steps=40,
               step_guard={"max_zero_grad_steps": 5})


def _overflowing_step(scaler):
    """One scaler step whose gradients are inf at any scale."""
    p = torch.nn.Parameter(torch.ones(2))
    opt = torch.optim.SGD([p], lr=0.1)
    scaler.scale((p * float("inf")).sum()).backward()
    scaler.step(opt)
    scaler.update()


def test_the_loss_scale_never_falls_below_its_floor():
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
    guard = StepGuard(scaler, min_scale=64, window=1000, max_skips_at_floor=1000)
    for step in range(20):
        _overflowing_step(scaler)
        guard.after_step(step, float("inf"), skipped=True)
        assert guard.scale() >= 64
    assert guard.scale() == 64


def test_skips_at_the_floor_stop_the_run():
    scaler = torch.amp.GradScaler("cpu", init_scale=128.0)
    guard = StepGuard(scaler, min_scale=64, window=1000, max_skips_at_floor=3)
    with pytest.raises(DeadRunError, match="at any scale"):
        for step in range(10):
            _overflowing_step(scaler)
            guard.after_step(step, float("inf"), skipped=True)


def test_a_mostly_skipping_run_stops():
    guard = StepGuard(None, window=10, max_skip_fraction=0.3)
    with pytest.raises(DeadRunError, match="non-finite gradients"):
        for step in range(10):
            guard.after_step(step, 1.0, skipped=step % 2 == 0)


def test_the_scaler_and_counters_round_trip():
    scaler = torch.amp.GradScaler("cpu", init_scale=4096.0)
    guard = StepGuard(scaler, min_scale=64)
    guard.after_step(0, float("inf"), skipped=True)
    guard.refuse_loss(1)
    fresh = StepGuard(torch.amp.GradScaler("cpu", init_scale=65536.0), min_scale=64)
    fresh.load_state_dict(guard.state_dict())
    assert fresh.scale() == guard.scale() == 4096.0
    assert fresh.totals == {"ok": 0, "skip": 1, "nonfinite": 1}


def test_a_restored_scale_below_the_floor_is_raised_to_it():
    low = torch.amp.GradScaler("cpu", init_scale=2.0 ** -40)
    guard = StepGuard(torch.amp.GradScaler("cpu"), min_scale=128)
    guard.load_state_dict({"scaler": low.state_dict()})
    assert guard.scale() == 128



def test_a_run_of_nonfinite_losses_stops_at_once():
    guard = StepGuard(None, window=1000, max_nonfinite_run=4)
    guard.refuse_loss(0)
    guard.after_step(1, 1.0, skipped=False)
    with pytest.raises(DeadRunError, match="in a row"):
        for step in range(2, 10):
            guard.refuse_loss(step)
