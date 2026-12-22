import pytest
import torch
from omegaconf import OmegaConf

from thesis.utils.optim import build_optimizer


def _model():
    return torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.LayerNorm(8), torch.nn.Linear(8, 2))


def test_vectors_decay_by_default():
    opt = build_optimizer(_model().parameters(),
                          OmegaConf.create({"name": "adamw", "lr": 1e-3, "weight_decay": 0.05}))
    assert [g["weight_decay"] for g in opt.param_groups] == [0.05]


def test_vectors_skip_decay_when_asked():
    model = _model()
    opt = build_optimizer(model.parameters(), OmegaConf.create(
        {"name": "adamw", "lr": 1e-3, "weight_decay": 0.05, "decay_vectors": False}))
    decayed, plain = opt.param_groups
    assert decayed["weight_decay"] == 0.05 and plain["weight_decay"] == 0.0
    assert {id(p) for p in decayed["params"]} == {id(model[0].weight), id(model[2].weight)}
    assert len(plain["params"]) == 4


def test_vectors_flag_refuses_groups():
    groups = [{"params": list(_model().parameters())}]
    with pytest.raises(ValueError):
        build_optimizer(groups, OmegaConf.create(
            {"name": "adamw", "lr": 1e-3, "decay_vectors": False}))
