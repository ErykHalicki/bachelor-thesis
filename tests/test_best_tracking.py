import os
from types import SimpleNamespace

import torch

import thesis.experiments.training.base as training


def test_every_eval_logs_the_best_so_far(tmp_path, monkeypatch):
    from thesis.experiments import Experiment
    from test_smoke import _cfg

    os.environ["WANDB_MODE"] = "disabled"
    scores = iter([0.5, 0.7, 0.6, 0.65, 0.8, 0.1, 0.1, 0.1])
    monkeypatch.setattr(training.TrainingMixin, "_eval_during_training",
                        lambda self, *a: SimpleNamespace(metrics={"score": next(scores)}))
    logged = []
    monkeypatch.setattr(training, "log_metrics", lambda m, step=None: logged.append((step, m)))
    monkeypatch.setattr(training, "update_summary", lambda *a, **k: None)
    monkeypatch.setattr(training, "read_summary", lambda *a, **k: None)
    cfg = _cfg()
    cfg.experiment.update({"max_steps": 5, "eval_every": 1, "data_seed": 0})
    cfg.best_metric, cfg.best_mode = "score", "max"
    torch.manual_seed(0)
    Experiment(cfg, tmp_path, None).exec_task("training")
    best = [(s, m["best/score"], m["best/step"], m["best/steps_since"])
            for s, m in logged if "best/step" in m]
    assert [b[1] for b in best] == [0.5, 0.7, 0.7, 0.7, 0.8]
    assert [b[3] for b in best] == [0, 0, 1, 2, 0]
    assert best[2][2] == best[1][0]
