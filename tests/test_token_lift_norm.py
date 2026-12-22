"""A token stream's lift into the trunk normalizing its input and output tokens."""
import pytest
import torch

from thesis.algorithms import build_algorithm
from thesis.algorithms.generic_model import _clean_in
from thesis.algorithms.layers import TokenNorm

from test_generic_model import make_batch, next_latent_cfg


def _lift(**token_in):
    torch.manual_seed(0)
    return _clean_in("s", {"dim": 8, "token_in": token_in}, 16)


@pytest.mark.parametrize("kind", ["layer", "rms"])
def test_a_normalized_input_makes_the_lift_blind_to_its_input_scale(kind):
    lift = _lift(norm_in=kind)
    x = torch.randn(2, 5, 8)
    assert torch.allclose(lift(x), lift(1000.0 * x), atol=1e-4)


@pytest.mark.parametrize("kind, mean", [("layer", 0.0), ("rms", None)])
def test_a_normalized_output_has_unit_scale(kind, mean):
    out = _lift(norm_out=kind)(50.0 * torch.randn(2, 5, 8))
    if mean is not None:
        assert torch.allclose(out.mean(-1), torch.zeros(2, 5), atol=1e-4)
    rms = out.pow(2).mean(-1).sqrt() if kind == "rms" else out.std(-1, unbiased=False)
    assert torch.allclose(rms, torch.ones(2, 5), atol=1e-3)


def test_no_norm_keeps_the_plain_lift():
    plain = _lift()
    assert not any(isinstance(m, TokenNorm) for m in plain.modules())


def test_an_unknown_norm_is_refused():
    with pytest.raises(ValueError, match="unknown token norm"):
        _lift(norm_in="batch")


def test_a_model_whose_stream_lift_normalizes_trains():
    cfg = next_latent_cfg()
    cfg.conditioning.video_context.token_in = {"type": "mlp", "norm_in": "layer", "norm_out": "rms"}
    torch.manual_seed(0)
    model = build_algorithm(cfg)
    assert sum(isinstance(m, TokenNorm) for m in model.modules()) >= 2
    loss = model.loss(make_batch(action_rows=3, b=2))["loss"]
    loss.backward()
    assert torch.isfinite(loss)
