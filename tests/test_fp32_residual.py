"""The trunk's residual stream carried in fp32 under fp16 autocast."""
import pytest
import torch

from thesis.algorithms.generic_model import TransformerTrunk

from test_trunk import CONDITIONING, DIMS, PREDICT, make_inputs


def _trunk(residual_fp32):
    torch.manual_seed(0)
    return TransformerTrunk(CONDITIONING, PREDICT, residual_fp32=residual_fp32, **DIMS)


def _block_dtypes(model, tokens, sources):
    seen = []
    hooks = [b.register_forward_hook(lambda m, i, o: seen.append(o.dtype)) for b in model.blocks]
    with torch.autocast("cpu", dtype=torch.float16):
        out = model(tokens, t=torch.rand(2), sources=sources)
    for h in hooks:
        h.remove()
    return seen, out


@pytest.mark.parametrize("residual_fp32, dtype", [(True, torch.float32), (False, torch.float16)])
def test_the_blocks_write_into_a_stream_of_the_chosen_dtype(residual_fp32, dtype):
    model = _trunk(residual_fp32)
    seen, _ = _block_dtypes(model, *make_inputs(model))
    assert seen and all(d == dtype for d in seen)


def test_an_fp32_stream_computes_the_same_function():
    fp16, fp32 = _trunk(False), _trunk(True)
    tokens, sources = make_inputs(fp16)
    torch.manual_seed(2)
    t = torch.rand(2)
    with torch.autocast("cpu", dtype=torch.float16):
        a = fp16(tokens, t=t, sources=sources)
        b = fp32(tokens, t=t, sources=sources)
    for name in a:
        assert torch.allclose(a[name].float(), b[name].float(), atol=5e-2), name


def test_without_autocast_nothing_changes():
    fp16, fp32 = _trunk(False), _trunk(True)
    tokens, sources = make_inputs(fp16)
    t = torch.rand(2)
    a, b = fp16(tokens, t=t, sources=sources), fp32(tokens, t=t, sources=sources)
    assert all(torch.equal(a[n], b[n]) for n in a)
