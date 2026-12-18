import pytest
import torch

from thesis.algorithms.generic_model import TransformerTrunk

CONDITIONING = {
    "video_context": {"dim": 16, "index": [-3, -2, -1, 0], "fps": 1.0, "grid": (2, 2)},
    "state": {"dim": 4, "via": "cross", "index": [0]},
}
LANGUAGE = {"language": {"dim": 12, "via": "cross"}}
PREDICT = {
    "future_video": {"dim": 16, "index": [1, 2], "fps": 1.0, "grid": (2, 2)},
    "action": {"dim": 4, "index": [1, 2, 3, 4, 5, 6], "fps": 3.0},
}
ROPE = {"time": {"share": 0.5, "period": "auto"},
        "height": {"share": 0.125, "period": "auto"},
        "width": {"share": 0.125, "period": "auto"},
        "seq": {"share": 0.25, "period": "auto"}}
DIMS = dict(rope=ROPE, model_dim=64, depth=2, num_heads=4)


def stream_len(model, name):
    s = model.stream_slices[name]
    return s.stop - s.start


def make_model(language=False, predict=PREDICT):
    torch.manual_seed(0)
    conditioning = {**CONDITIONING, **(LANGUAGE if language else {})}
    return TransformerTrunk(conditioning, predict, **DIMS)


def make_inputs(model, batch=2):
    torch.manual_seed(1)
    tokens = {
        name: torch.randn(batch, stream_len(model, name), model.stream_dims[name])
        for name in model.stream_order
    }
    sources = {"state": torch.randn(batch, 1, 4)}
    return tokens, sources


def randomize(model):
    for p in model.parameters():
        p.data.normal_(0.0, 0.02)


def test_token_layout_from_spec():
    model = make_model()
    assert model.stream_order == ["video_context", "future_video", "action"]
    assert stream_len(model, "video_context") == 16
    assert stream_len(model, "future_video") == 8
    assert stream_len(model, "action") == 6
    assert model.num_tokens == 30


@pytest.mark.parametrize("stream", ["action", "future_video"])
def test_single_stream_specs(stream):
    model = make_model(predict={stream: PREDICT[stream]})
    tokens, sources = make_inputs(model)
    assert set(model(tokens, torch.rand(2), sources)) == {stream}


def test_language_conditioning_and_kv_cache_isolation():
    model = make_model(language=True)
    randomize(model)
    tokens, sources = make_inputs(model, batch=1)
    t = torch.rand(1)
    lang = [torch.randn(1, 3, 12) for _ in range(2)]

    model.clear_cache()
    v_cond = model(tokens, t, {**sources, "language": lang}, use_kv_cache=True)
    v_uncond = model(tokens, t, sources, use_kv_cache=False)
    assert not torch.allclose(v_cond["action"], v_uncond["action"], atol=1e-6)

    v_again = model(tokens, t, {**sources, "language": lang}, use_kv_cache=True)
    assert torch.allclose(v_cond["action"], v_again["action"])


def language_setup(batch):
    model = make_model(language=True)
    randomize(model)
    tokens, sources = make_inputs(model, batch=batch)
    sources["language"] = [torch.randn(batch, 3, 12) for _ in range(2)]
    return model, {"video_context": tokens["video_context"]}, sources


def test_ode_solve_shapes_and_determinism():
    model, clean, sources = language_setup(2)

    torch.manual_seed(7)
    out = model.ode_solve(clean, sources, num_steps=3)
    assert out["future_video"].shape == (2, 8, 16)
    assert out["action"].shape == (2, 6, 4)

    torch.manual_seed(7)
    out2 = model.ode_solve(clean, sources, num_steps=3)
    assert all(torch.equal(out[k], out2[k]) for k in out)


def test_ode_solve_cfg_differs():
    model, clean, sources = language_setup(1)
    torch.manual_seed(7)
    plain = model.ode_solve(clean, sources, num_steps=2)
    torch.manual_seed(7)
    guided = model.ode_solve(clean, sources, num_steps=2, cfg_scale=3.0, cfg_drop=("language",))
    assert not torch.allclose(plain["action"], guided["action"], atol=1e-6)


def direct_trunk(**other):
    """A direct head on `frames` beside a second conditioning stream `other`."""
    conditioning = {"frames": {"dim": 4, "index": "0..2", "fps": 1.0},
                    "action": {"dim": 2, "index": "0..2", "fps": 1.0, **other}}
    predict = {"frames_next": {"type": "direct", "input": "frames", "dim": 4, "index": "1..3",
                               "fps": 1.0}}
    return TransformerTrunk(conditioning, predict, model_dim=16, depth=2, num_heads=2,
                            causal=True, attn_backend="sdpa",
                            rope={"time": {"share": 1.0, "period": "auto"}})


def test_direct_stream_refuses_a_neighbour_whose_block_spans_its_target():
    """One layer never shows frame i its target, frame i + 1. Two do, once another stream
    has a token whose causal block covers both steps: it reads frame i + 1 and frame i reads
    it back."""
    def reaches_target(trunk):
        hop = trunk._mask().float()
        two = (hop @ hop) > 0
        sl = trunk.stream_slices["frames"]
        return bool(two[sl.start, sl.start + 1])

    assert not reaches_target(direct_trunk())
    for wide in ({"block_size": 2}, {"fps": 0.5}):
        with pytest.raises(AssertionError, match="two layers"):
            direct_trunk(**wide)
    hidden = TransformerTrunk(
        {"frames": {"dim": 4, "index": "0..2", "fps": 1.0, "attends": []},
         "action": {"dim": 2, "index": "0..2", "fps": 1.0, "block_size": 2}},
        {"frames_next": {"type": "direct", "input": "frames", "dim": 4, "index": "1..3",
                         "fps": 1.0}},
        model_dim=16, depth=2, num_heads=2, causal=True, attn_backend="sdpa",
        rope={"time": {"share": 1.0, "period": "auto"}})
    assert not reaches_target(hidden)


def value_trunk(**model):
    return TransformerTrunk(
        {"state": {"dim": 4, "index": "0"}},
        {"value": {"type": "mse", "dim": 1, "index": "0"}},
        model_dim=16, depth=2, num_heads=2, rope={"seq": {"share": 1.0, "period": "auto"}},
        **model)


def test_a_trunk_nothing_conditions_is_plain_and_starts_at_zero():
    """No flow timestep and no `via: cond` stream: no adaLN anywhere, a final norm, and the
    default init leaves the head's zero output projection alone."""
    trunk = value_trunk()
    assert not trunk.modulated and trunk.final_norm is not None
    assert not any("adaLN" in name for name, _ in trunk.named_parameters())
    ref = torch.randn(2, 1, 4)
    out = trunk({"state": ref, **trunk.query_tokens(ref)})["value"]
    assert torch.equal(out, torch.zeros_like(out))
    mlp_in = trunk.blocks[0].mlp[0].w.weight
    assert 0.01 < float(mlp_in.std()) < 0.03, "the blocks take the scaled trunc-normal init"


def test_options_that_would_do_nothing_are_refused():
    with pytest.raises(AssertionError, match="independent_flow_time"):
        value_trunk(independent_flow_time=True)
    with pytest.raises(AssertionError, match="experts"):
        value_trunk(experts={"a": ["context"], "b": ["noisy"]})
