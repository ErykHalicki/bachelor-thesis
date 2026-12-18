"""The goal-conditioned value (TRL, rl_losses.TRLLoss) and the actors that plan over a
model, checked on a world small enough to know the answer: a point moving along a line."""

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from thesis.algorithms import build_algorithm
from thesis.datasets.samples import OTHER, draw
from thesis.utils.spec import is_sampled

SMALL = {"type": "mlp", "width": 64, "depth": 2}
CHUNK = 10


def line_value(state=None):
    """A TRL value on the line world: V(s, g) from hindsight goals and waypoints between the
    state and the goal. The 8-d position is the state (or `state`, a composite one), its
    first 6 coordinates the goal, and the value net a small MLP."""
    return OmegaConf.create({
        "name": "generic_model",
        "action_dim": 2, "chunk": CHUNK, "chunk_last": CHUNK - 1, "fps": 10,
        "model": dict(SMALL),
        "encoders": {"goal_dims": {"type": "select", "dims": "0..5"}},
        "samples": {
            "goal": {"type": "hindsight", "future": 1.0, "unit": CHUNK},
            "waypoint": {"type": "between", "start": 0, "end": "goal", "unit": CHUNK}},
        "conditioning": {
            "state": state or {"from": "observation.state", "dim": 8, "index": "0", "fps": 10},
            "goal": {"from": "observation.state", "encoder": "goal_dims", "dim": 6,
                     "index": "@goal", "fps": 10},
            "waypoint_state": {"like": "state", "index": "@waypoint", "via": None},
            "waypoint_goal": {"like": "goal", "index": "@waypoint", "via": None}},
        "predict": {"value": {"type": "value", "link": "sigmoid"}},
        "nets": {"value": {"streams": ["value"], "inputs": ["state", "goal"]}},
        "targets": {"value": 0.005},
        "losses": [{"type": "trl", "stream": "value", "goal": "goal", "waypoint": "waypoint",
                    "via": {"state": "waypoint_state", "goal": "waypoint_goal"},
                    "unit": CHUNK, "gamma": 0.99, "expectile": 0.7, "lam": 0.5}],
    })


class LineWorld:
    """Episodes of a point moving at a constant +-`speed` per row from a random start.
    observation.state is its position in every coordinate; an action row is the velocity
    (scaled to ~1) in its first coordinate."""

    def __init__(self, episodes=64, length=60, state_dim=8, action_dim=2, speed=0.02, seed=0):
        rng = np.random.default_rng(seed)
        self.length = length
        start = rng.uniform(-1, 1, episodes)
        vel = rng.choice([-1.0, 1.0], episodes) * speed
        t = np.arange(length)
        self.pos = (start[:, None] + vel[:, None] * t[None]).astype(np.float32)
        self.state = np.repeat(self.pos[..., None], state_dim, -1)
        act = np.zeros((episodes, length, action_dim), np.float32)
        act[..., 0] = (vel / speed)[:, None]
        self.action = act
        self.rng = rng

    def batch(self, model, B):
        rows = {}
        fields = {"observation.state": self.state, "action": self.action}
        ep = self.rng.integers(len(self.pos), size=B)
        t = self.rng.integers(self.length, size=B)
        offs = [draw(model.samples, int(ti), self.length, self.rng) for ti in t]
        out = {}
        for field, union in model.field_rows.items():
            data = fields[field]
            vals = []
            for b in range(B):
                seq = []
                for r in union:
                    if is_sampled(r):
                        off = offs[b][r[1:]]
                        if off == OTHER:
                            e2, t2 = self.rng.integers(len(self.pos)), self.rng.integers(self.length)
                            seq.append(data[e2, t2])
                        else:
                            seq.append(data[ep[b], t[b] + off])
                    else:
                        seq.append(data[ep[b], int(np.clip(t[b] + r, 0, self.length - 1))])
                vals.append(np.stack(seq))
            rows[field] = torch.from_numpy(np.stack(vals))
        out.update(rows)
        for name in model.samples:
            out[f"sample.{name}"] = torch.tensor([o[name] for o in offs])
        return out


def train(model, world, steps, B=128, lr=1e-3):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    for _ in range(steps):
        out = model.loss(world.batch(model, B))
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
        model.after_step()
    model.eval()
    return out


class _LineModel:
    """A stand-in GenericModel for the actors: exact line dynamics, a value that is
    exp(-|state - goal|), and a policy whose mean pushes toward the goal."""

    action_stream = "action"

    def __init__(self, policy_gain=0.0):
        self.gain = policy_gain
        self.conditioning = {"state": {"index": "0"}, "goal": {"index": "@goal"},
                             "chunk": {"index": "0", "dim": 1}}
        self.predict_spec = {"action": {"type": "mse"}, "next": {"type": "mse"},
                             "value": {"type": "value"}, "q": {"type": "value"}}
        self.encoder_specs = {}
        self.last_value = None

    def required_inputs(self, streams):
        return ["state", "goal"]

    def encode(self, obs, streams):
        return {k: obs[k] for k in streams}

    def encode_input(self, name, raw):
        return raw

    def policy_action(self, stream, raw, deterministic=False):
        return raw, None

    def linked(self, stream, raw):
        return raw.reshape(raw.shape[0], -1)[:, 0]

    def evaluate(self, streams, latent, inputs=None, params="live"):
        latent = {**latent, **(inputs or {})}
        s, g = latent["state"], latent["goal"]
        out = {}
        for name in streams:
            if name == "action":
                out[name] = self.gain * (g - s)
            elif name == "next":
                out[name] = s + latent["chunk"]
            elif name == "value":
                out[name] = torch.exp(-(s - g).abs().sum((1, 2)))[:, None, None]
            elif name == "q":
                out[name] = torch.exp(-(s + latent["chunk"] - g).abs().sum((1, 2)))[:, None, None]
        return out


def _line_obs(B=8):
    s = torch.zeros(B, 1, 1)
    mag = torch.linspace(0.3, 0.6, B // 2)
    g = torch.cat([-mag, mag]).view(B, 1, 1)
    return {"state": s, "goal": g}, g


def test_mpc_steps_toward_the_goal():
    from thesis.planning.actors import build_actor
    torch.manual_seed(0)
    model = _LineModel()
    actor = build_actor({"type": "mpc", "cost": "value", "value": "value", "model": "next",
                         "state": "state", "action_input": "chunk", "action_shape": [1, 1],
                         "horizon": 2, "samples": 128, "iterations": 6, "topk": 16,
                         "init_std": 0.5}, model)
    obs, g = _line_obs()
    a = actor(obs)
    assert (torch.sign(a.view(-1)) == torch.sign(g.view(-1))).float().mean() >= 0.875


def test_mcts_improves_on_a_random_policy():
    from thesis.planning.actors import build_actor
    torch.manual_seed(0)
    model = _LineModel(policy_gain=0.0)
    actor = build_actor({"type": "mcts", "policy": "action", "model": "next", "value": "value",
                         "state": "state", "action_input": "chunk", "noise": {"sigma": 0.4},
                         "search": {"sims": 48, "gamma": 0.95, "stop_value": None,
                                    "mean_first": False, "compile": False}}, model)
    obs, g = _line_obs(16)
    a = actor(obs)
    assert a.shape == (16, 1, 1)
    closer = ((g.view(-1) - a.view(-1)).abs() < g.view(-1).abs()).float().mean()
    assert closer >= 0.75
    assert model.last_value is not None and model.last_value.shape == (16,)


def test_rerank_takes_the_best_q():
    from thesis.planning.actors import build_actor
    torch.manual_seed(0)
    model = _LineModel(policy_gain=0.0)
    actor = build_actor({"type": "rerank", "policy": "action", "q": "q", "samples": 64,
                         "action_input": "chunk", "noise": {"sigma": 0.5}}, model)
    obs, g = _line_obs()
    a = actor(obs)
    assert (torch.sign(a.view(-1)) == torch.sign(g.view(-1))).float().mean() >= 0.875
    assert torch.allclose(model.last_value, torch.exp(-(a - g).abs().view(-1)), atol=1e-5)


def test_like_inherits_and_overrides():
    from thesis.utils.spec import expand_spec
    out = expand_spec({"a": {"from": "x", "dim": 3, "index": "0", "type": "flow"},
                       "b": {"like": "a", "index": "5", "via": None}})
    assert out["b"] == {"from": "x", "dim": 3, "index": "5", "via": None}
    with pytest.raises(ValueError, match="cycle"):
        expand_spec({"a": {"like": "b"}, "b": {"like": "a"}})


def test_composite_positions_keep_each_parts_grid():
    from thesis.algorithms.generic_model import stream_pos_ids
    spec = {"index": "-1..0", "parts": {"a": {"grid": [2, 3]}, "b": {}}}
    ids = stream_pos_ids(spec, torch.tensor([-1.0, 0.0]))
    assert ids["time"].tolist() == [-1.0] * 7 + [0.0] * 7
    assert ids["width"].tolist() == [0, 1, 2, 0, 1, 2, 0] * 2
    assert ids["height"].tolist() == [0, 0, 0, 1, 1, 1, 0] * 2


def test_the_value_builds_and_trains():
    torch.manual_seed(0)
    model = build_algorithm(line_value())
    assert set(model.goal_fields) == {"observation.state"}
    out = train(model, LineWorld(), 2, B=16)
    assert torch.isfinite(out["loss"])


def test_value_falls_with_distance_to_the_goal():
    torch.manual_seed(0)
    model = build_algorithm(line_value())
    train(model, LineWorld(seed=1), 600, B=256)
    p = torch.linspace(-0.8, 0.8, 9)
    gaps = torch.tensor([0.0, 0.2, 0.6, 1.0])
    s = p.repeat_interleave(len(gaps))
    g = s + gaps.repeat(len(p))
    latent = {"state": s.view(-1, 1, 1).expand(-1, 1, 8).contiguous(),
              "goal": g.view(-1, 1, 1).expand(-1, 1, 6).contiguous()}
    with torch.no_grad():
        v = model.linked("value", model.evaluate(["value"], latent)["value"])
    v = v.view(len(p), len(gaps))
    assert (v[:, 0] > v[:, -1]).float().mean() >= 0.8
    assert float(v[:, 0].mean()) > float(v[:, 1].mean()) > float(v[:, -1].mean())


def test_target_network_follows_by_ema():
    model = build_algorithm(line_value())
    live, target = model.trunks()["value"], model.target_nets["value"]
    for p, t in zip(live.parameters(), target.parameters()):
        assert torch.equal(p, t)
    with torch.no_grad():
        for p in live.parameters():
            p.add_(1.0)
    before = [t.clone() for t in target.parameters()]
    model.after_step()
    rate = model.target_rates["value"]
    for b, t in zip(before, target.parameters()):
        assert torch.allclose(t, b + rate, atol=1e-6)


def test_sampled_rows_must_be_defined():
    cfg = line_value()
    cfg.conditioning.goal.index = "@nowhere"
    with pytest.raises(ValueError, match="nowhere"):
        build_algorithm(cfg)


def composite():
    """The line world with a composite state: the 8-d position and a 6-d selection of it as
    a second part (the B601's camera tokens + joints, in miniature)."""
    return line_value(state={
        "index": "0", "fps": 10,
        "parts": {"scene": {"from": "observation.state", "dim": 8},
                  "proprio": {"from": "observation.state", "encoder": "goal_dims", "dim": 6}}})


def test_composite_state_expands_into_parts_at_each_streams_rows():
    from thesis.utils.spec import expand_spec, spec_fields, tokens_per_step
    out = expand_spec(composite().conditioning)
    assert out["state.proprio"]["index"] == "0" and out["state.proprio"]["part_of"] == "state"
    assert out["waypoint_state.proprio"]["index"] == "@waypoint"
    assert out["waypoint_state.scene"]["via"] is None
    assert spec_fields("state", out["state"]) == []
    assert out["state"]["dim"] == 8 and tokens_per_step(out["state"]) == 2


def test_composite_state_is_one_stream_of_padded_parts():
    torch.manual_seed(0)
    model = build_algorithm(composite())
    assert "state.scene" not in model.conditioning and "state" in model.conditioning
    batch = LineWorld().batch(model, 4)
    z = model._encode("state", model.conditioning["state"], batch)
    row = model.field_rows["observation.state"].index(0)
    assert z.shape == (4, 2, 8)
    assert torch.equal(z[:, 0], batch["observation.state"][:, row])
    assert torch.equal(z[:, 1, :6], batch["observation.state"][:, row, :6])
    assert (z[:, 1, 6:] == 0).all()
    assert torch.isfinite(model.loss(batch)["loss"])
