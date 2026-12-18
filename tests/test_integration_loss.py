"""The `integration` loss: the endpoint of a differentiable N-step Euler solve, scored
against the flow target. It only means anything if it scores the trajectory eval runs."""

import pytest
import torch

from thesis.algorithms import build_algorithm
from thesis.algorithms.losses import IntegrationLoss

from test_flow_sources import ae_cfg, make_batch, wam_cfg

INT = {"type": "integration", "stream": "action_chunk", "weight": 1.0, "num_steps": 3}


def int_cfg(**term):
    cfg = ae_cfg()
    cfg.losses = [t for t in cfg.losses if t["type"] == "flow"]
    cfg.losses.append({**INT, **term})
    return cfg


def grad_norm(module):
    return sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None)


def solve(algo, batch, steps):
    clean, sources, cond, hidden = algo._condition(batch)
    seeds = algo.build_flow_seeds(batch, {**clean, **sources, **cond, **hidden}, training=True)
    return algo._forward_integrate(clean, sources, cond, seeds, steps), seeds


def wake_heads(algo):
    """DiT zero-inits each head's output layer, so at init NO loss reaches the blocks."""
    for p in algo.predictor.heads.parameters():
        torch.nn.init.normal_(p, std=0.05)


def test_training_solve_reproduces_the_inference_rollout():
    """The paths differ in no_grad, KV caching and where the decoder is applied -- none of
    which may move the numbers."""
    cfg = int_cfg(num_steps=4)
    cfg.num_flow_steps = 4
    algo = build_algorithm(cfg)
    algo.eval()
    # the seed is deterministic, so no randn is drawn on either path
    batch = make_batch()
    ctx = algo._build_context(batch)
    endpoint = algo.encoders["act_dec"](ctx["integrated"]["action_chunk"])
    assert torch.allclose(endpoint, algo.predict(batch)["action_chunk"], atol=1e-5)


def test_integration_starts_from_the_source_seed():
    """With the field frozen at v = 0 (zeroed heads) the endpoint IS the seed."""
    algo = build_algorithm(int_cfg())
    algo.eval()
    for head in algo.predictor.heads.values():
        for p in head.parameters():
            torch.nn.init.zeros_(p)
    out, seeds = solve(algo, make_batch(), 3)
    assert torch.allclose(out["action_chunk"], seeds["action_chunk"], atol=1e-6)


def test_raw_space_term_trains_predictor_and_decoder():
    algo = build_algorithm(int_cfg(decoder="act_dec", norm="l1"))
    wake_heads(algo)
    out = algo.loss(make_batch())
    assert "loss/int_action_chunk" in out and torch.isfinite(out["loss/int_action_chunk"])
    out["loss"].backward()
    assert grad_norm(algo.predictor.blocks) > 0
    assert grad_norm(algo.encoders["act_dec"]) > 0


def test_latent_term_scores_against_the_encoded_target():
    """No decoder: flow-space against x1; the encoder is pulled via both seed and target."""
    torch.manual_seed(0)
    cfg = int_cfg()
    cfg.losses = [t for t in cfg.losses if t["type"] == "integration"]
    algo = build_algorithm(cfg)
    wake_heads(algo)
    algo.loss(make_batch())["loss"].backward()
    assert grad_norm(algo.predictor.blocks) > 0
    assert grad_norm(algo.encoders["act_enc"]) > 0
    assert grad_norm(algo.encoders["act_dec"]) == 0


def test_backprop_runs_the_whole_euler_chain():
    """Every step's velocity is on the gradient path, not just the last one."""
    algo = build_algorithm(int_cfg(decoder="act_dec"))
    wake_heads(algo)
    batch = make_batch()
    grads = {}
    for steps in (1, 4):
        algo.zero_grad(set_to_none=True)
        out, _ = solve(algo, batch, steps)
        out["action_chunk"].square().mean().backward()
        grads[steps] = grad_norm(algo.predictor.blocks)
    assert grads[1] > 0
    assert grads[4] != grads[1]


def test_a_stream_with_no_source_still_integrates_from_noise():
    cfg = wam_cfg()
    cfg.predict.action_chunk.source = None
    cfg.losses.append({**INT, "weight": 0.5})
    algo = build_algorithm(cfg)
    wake_heads(algo)
    out = algo.loss(make_batch())
    assert torch.isfinite(out["loss/int_action_chunk"])
    out["loss"].backward()
    assert grad_norm(algo.predictor.blocks) > 0


def test_num_steps_defaults_to_the_eval_solve():
    cfg = int_cfg()
    del cfg.losses[-1]["num_steps"]
    algo = build_algorithm(cfg)
    assert algo._integration["num_steps"] == 2


def test_integration_validation():
    with pytest.raises(ValueError, match="not predict streams"):
        build_algorithm(int_cfg(stream="nope"))
    with pytest.raises(ValueError, match="not an `encoders:` entry"):
        build_algorithm(int_cfg(decoder="nope"))
    cfg = int_cfg()
    cfg.losses.append({**INT, "num_steps": 5})
    with pytest.raises(ValueError, match="disagree on the solve"):
        build_algorithm(cfg)
    cfg = wam_cfg()
    cfg.predict.action_chunk.source = None
    cfg.predict.action_chunk.type = "direct"
    cfg.predict.action_chunk.input = "prev_action"
    cfg.predict.action_chunk.index = "0"
    cfg.losses = [{"type": "flow", "stream": "future_video", "weight": 1.0}, dict(INT)]
    with pytest.raises(ValueError, match="not flow streams"):
        build_algorithm(cfg)


def test_no_integration_term_means_no_extra_solve(monkeypatch):
    algo = build_algorithm(ae_cfg())
    assert algo._integration is None
    monkeypatch.setattr(type(algo), "_forward_integrate",
                        lambda *a, **k: pytest.fail("integrated without an integration term"))
    ctx = algo._build_context(make_batch())
    assert "integrated" not in ctx


def test_raw_units_rescale_by_the_normalizer_span():
    """`units: raw` survives a change of normalization stats; normalized metrics do not."""
    pred, target = torch.zeros(2, 4, 3), torch.zeros(2, 4, 3)
    pred[..., 0] = 0.1
    ctx = {"integrated": {"a": pred}, "latent": {"a": target}}

    norm = IntegrationLoss("a", weight=1.0, norm="mse")
    assert norm.label == "int_a"
    base = float(norm(ctx))

    # dim0 half-span 100: a 0.1 normalized error is 10 raw units
    ctx["unit_scale"] = {"a": torch.tensor([100.0, 1.0, 1.0])}
    raw = IntegrationLoss("a", weight=1.0, norm="mse", units="raw")
    assert raw.label == "int_a_raw"
    assert float(raw(ctx)) == pytest.approx(base * 100.0 ** 2)


def test_raw_units_validation():
    ctx = {"integrated": {"a": torch.zeros(2, 2, 2)}, "latent": {"a": torch.zeros(2, 2, 2)}}
    with pytest.raises(ValueError, match="no scale to convert by|carries no norm_stats"):
        IntegrationLoss("a", weight=1.0, units="raw")(ctx)
    with pytest.raises(AssertionError, match="unknown integration units"):
        IntegrationLoss("a", weight=1.0, units="physical")
