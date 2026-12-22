"""A resumed optimizer: moments from the checkpoint, hyperparameters from the run."""
import pytest
import torch

from thesis.utils.checkpoint import config_differences, load_checkpoint, save_checkpoint
from thesis.utils.optim import build_lr_scheduler


def _trained(tmp_path, lr, steps=5):
    model = torch.nn.Linear(3, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = build_lr_scheduler(opt, 2, 100)
    for _ in range(steps):
        model(torch.randn(4, 3)).pow(2).mean().backward()
        opt.step()
        sched.step()
        opt.zero_grad()
    save_checkpoint(model, opt, tmp_path, steps)
    return model, opt


def _resumed(tmp_path, lr, weight_decay=1e-4):
    model = torch.nn.Linear(3, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    step = load_checkpoint(model, opt, tmp_path / "model.pt")
    sched = build_lr_scheduler(opt, 2, 100)
    for _ in range(step):
        sched.step()
    return model, opt, sched


def test_resume_keeps_the_moments_and_the_step(tmp_path):
    model, opt = _trained(tmp_path, lr=3e-4)
    restored, resumed, _ = _resumed(tmp_path, lr=3e-4)
    for a, b in zip(model.parameters(), restored.parameters()):
        assert torch.equal(a, b)
        assert torch.equal(opt.state[a]["exp_avg_sq"], resumed.state[b]["exp_avg_sq"])
        assert opt.state[a]["step"] == resumed.state[b]["step"] == 5


def test_resume_at_the_same_lr_continues_the_schedule(tmp_path):
    _, opt = _trained(tmp_path, lr=3e-4)
    _, resumed, _ = _resumed(tmp_path, lr=3e-4)
    assert resumed.param_groups[0]["lr"] == pytest.approx(opt.param_groups[0]["lr"])


def test_resume_takes_a_new_lr_and_weight_decay(tmp_path):
    _, opt = _trained(tmp_path, lr=3e-4)
    _, resumed, sched = _resumed(tmp_path, lr=1e-4, weight_decay=0.0)
    assert sched.base_lrs == [1e-4]
    assert resumed.param_groups[0]["lr"] == pytest.approx(opt.param_groups[0]["lr"] / 3)
    assert resumed.param_groups[0]["weight_decay"] == 0.0


def _run(out, max_steps, ckpt=None, **experiment):
    import os

    from thesis.experiments import Experiment

    from test_smoke import _cfg

    os.environ["WANDB_MODE"] = "disabled"
    out.mkdir(parents=True, exist_ok=True)
    cfg = _cfg()
    cfg.experiment.update({"max_steps": max_steps, "data_seed": 0, "lr_schedule": "constant",
                           "batch_digest": str(out / "digest.txt"), **experiment})
    torch.manual_seed(0)  # weight init; main.py seeds it in a real run
    exp = Experiment(cfg, out, ckpt)
    exp.exec_task("training")
    digests = {}
    for line in (out / "digest.txt").read_text().splitlines():
        step, _, h = line.split()
        digests.setdefault(int(step), []).append(h)
    return exp, digests


def test_a_resumed_run_draws_the_batches_and_ends_on_the_weights_of_an_unbroken_one(tmp_path):
    # 128 samples in batches of 32: 4 per epoch, so the break falls mid-epoch
    whole, seen = _run(tmp_path / "whole", 10)
    _run(tmp_path / "first", 6)
    resumed, seen_after = _run(tmp_path / "second", 10, ckpt=tmp_path / "first" / "model.pt")
    assert sorted(seen_after) == list(range(6, 10))
    assert all(seen_after[s] == seen[s] for s in range(6, 10))
    for a, b in zip(whole.algo.parameters(), resumed.algo.parameters()):
        assert torch.equal(a, b)


def test_epochs_draw_different_orders(tmp_path):
    _, seen = _run(tmp_path, 8)
    assert [seen[s] for s in range(4)] != [seen[s] for s in range(4, 8)]


def test_a_checkpoint_of_a_dead_run_resumes_with_fresh_moments(tmp_path, capsys):
    _run(tmp_path / "first", 4)
    path = tmp_path / "first" / "model.pt"
    ckpt = torch.load(path, weights_only=False)
    for state in ckpt["optimizer"]["state"].values():
        state["exp_avg"].zero_()
    torch.save(ckpt, path)
    resumed, _ = _run(tmp_path / "second", 6, ckpt=path)
    assert "dropping the optimizer state" in capsys.readouterr().out
    assert all(torch.isfinite(p).all() for p in resumed.algo.parameters())


def test_the_train_state_round_trips(tmp_path):
    model = torch.nn.Linear(3, 2)
    opt = torch.optim.AdamW(model.parameters())
    save_checkpoint(model, opt, tmp_path, 7, train_state={"micro": 14, "guard": {"totals": {"skip": 2}}})
    step, state = load_checkpoint(torch.nn.Linear(3, 2), None, tmp_path / "model.pt", with_state=True)
    assert step == 7 and state["micro"] == 14 and state["guard"]["totals"]["skip"] == 2


def test_a_model_with_nonfinite_weights_is_never_saved(tmp_path):
    model = torch.nn.Linear(3, 2)
    opt = torch.optim.AdamW(model.parameters())
    save_checkpoint(model, opt, tmp_path, 1)
    good = (tmp_path / "model.pt").read_bytes()
    with torch.no_grad():
        model.weight[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite weights"):
        save_checkpoint(model, opt, tmp_path, 2)
    assert (tmp_path / "model.pt").read_bytes() == good
    assert not (tmp_path / "model.prev.pt").exists()


def test_a_resume_under_a_different_algorithm_config_says_so(tmp_path, capsys):
    _run(tmp_path / "first", 2)
    import os

    from thesis.experiments import Experiment

    from test_smoke import _cfg

    os.environ["WANDB_MODE"] = "disabled"
    cfg = _cfg()
    cfg.algorithm.hidden = 16
    cfg.experiment.update({"max_steps": 3})
    Experiment(cfg, tmp_path / "same", tmp_path / "first" / "model.pt").exec_task("training")
    assert "differs from the checkpoint" not in capsys.readouterr().out


def test_config_differences_name_the_changed_keys():
    from omegaconf import OmegaConf

    saved = OmegaConf.to_yaml(OmegaConf.create({"algorithm": {"a": 1, "b": {"c": "x"}}}))
    current = OmegaConf.create({"a": 1, "b": {"c": "y", "d": 2}})
    assert config_differences(saved, "algorithm", current) == [("b.c", "x", "y"), ("b.d", None, 2)]


def test_a_resume_with_a_changed_algorithm_key_warns(tmp_path, capsys):
    _run(tmp_path / "first", 2)
    import os

    from thesis.experiments import Experiment

    from test_smoke import _cfg

    os.environ["WANDB_MODE"] = "disabled"
    cfg = _cfg()
    cfg.algorithm.token_note = "layer"
    cfg.experiment.update({"max_steps": 3})
    Experiment(cfg, tmp_path / "changed", tmp_path / "first" / "model.pt").exec_task("training")
    out = capsys.readouterr().out
    assert "differs from the checkpoint" in out and "token_note" in out
