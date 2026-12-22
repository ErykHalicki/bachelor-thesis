"""A layer run in fp32 under autocast: finite where fp16 overflows inside it."""
import torch

from thesis.algorithms.layers import make_mlp, run_fp32


def _lift():
    torch.manual_seed(0)
    lift = make_mlp(8, 8, 8)
    with torch.no_grad():
        lift[1].weight.mul_(1e-3)
    return lift


def test_a_swiglu_lift_that_overflows_fp16_stays_finite_in_fp32():
    lift = _lift()
    x = torch.full((2, 8), 1000.0)
    with torch.autocast("cpu", dtype=torch.float16):
        assert not torch.isfinite(lift(x)).all()
        y = run_fp32(lift, x)
    assert y.dtype == torch.float16
    assert torch.isfinite(y).all()
    assert torch.allclose(y.float(), lift(x), rtol=1e-2)


def test_outside_autocast_it_is_the_plain_call():
    lift = _lift()
    x = torch.randn(2, 8)
    assert torch.equal(run_fp32(lift, x), lift(x))
