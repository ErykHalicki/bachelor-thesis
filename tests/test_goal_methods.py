"""Every goal-reaching method is a GenericModel config (configs/algorithm/gc_*, lewm_*,
hjepa_*). These tests compose and build each one, then check what the pieces are supposed
to do on a world small enough to know the answer: a point moving along a line."""

import pathlib

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from thesis.algorithms import build_algorithm
from thesis.algorithms.nets import MLPTrunk, NetGroup
from thesis.datasets.samples import OTHER, draw
from thesis.utils.spec import is_sampled

CONFIG_DIR = pathlib.Path(__file__).resolve().parents[1] / "configs"
GC = ["gc_gcbc", "gc_flow_gcbc", "gc_gciql", "gc_hiql", "gc_crl", "gc_sac", "gc_dreamer",
      "gc_gcsearch"]
STATE_ENVS = ["pusht", "ocbench_state"]
SMALL = {"type": "mlp", "width": 64, "depth": 2}


def algorithm(name, env=None, **over):
    overrides = [f"algorithm={name}"]
    if env:
        overrides.append(f"algorithm/gc_env@algorithm={env}")
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(config_name="base", overrides=overrides)
    cfg = OmegaConf.to_container(cfg.algorithm, resolve=True)
    for k, v in over.items():
        cfg[k] = v
    return OmegaConf.create(cfg)


def small(name, env="pusht", **over):
    cfg = algorithm(name, env, **over)
    cfg.model = dict(SMALL)
    for net in (cfg.get("nets") or {}).values():
        net.pop("model", None)
    return build_algorithm(cfg)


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


def act_obs(model, state, goal):
    """An act-time batch: one history row per field offset, then the goal as every sampled
    row (the goal_fields contract)."""
    B = state.shape[0]
    hist = state[:, None].expand(B, len(model.field_offsets["observation.state"]), -1)
    rows = [hist] + [goal[:, None]] * len(model.goal_fields["observation.state"])
    return {"observation.state": torch.cat(rows, 1)}


@pytest.mark.parametrize("env", STATE_ENVS)
@pytest.mark.parametrize("name", GC)
def test_every_method_builds_trains_and_acts(name, env):
    torch.manual_seed(0)
    model = small(name, env)
    dims = {"pusht": (8, 2), "ocbench_state": (28, 7)}[env]
    world = LineWorld(state_dim=dims[0], action_dim=dims[1])
    out = train(model, world, 2, B=16)
    assert torch.isfinite(out["loss"])
    assert set(model.goal_fields) == {"observation.state"}
    assert all(o <= 0 for o in model.field_offsets["observation.state"])
    s = torch.zeros(3, dims[0])
    a = model.act(act_obs(model, s, s + 0.5))
    assert a.shape == (3, {"pusht": 10, "ocbench_state": 5}[env], dims[1])
    assert torch.isfinite(a).all()


@pytest.mark.parametrize("name", ["lewm_pusht", "hjepa_pusht", "hjepa_ocbench", "lewm_b601",
                                  "hjepa_b601"])
def test_jepa_configs_compose(name):
    cfg = algorithm(name)
    assert cfg.name == "generic_model"
    assert cfg.actor.type in ("mpc", "hierarchical")


@pytest.mark.parametrize("env", ["ocbench_pixels", "pusht_pixels", "b601"])
def test_pixel_envs_compose(env):
    cfg = algorithm("gc_gcsearch", env)
    assert cfg.conditioning.goal.index == "@goal"


def test_nets_share_nothing_and_read_only_their_inputs():
    model = small("gc_gciql")
    assert isinstance(model.predictor, NetGroup)
    assert all(isinstance(n, MLPTrunk) for n in model.predictor.nets.values())
    latent = {"state": torch.randn(4, 1, 8), "goal": torch.randn(4, 1, 6),
              "chunk": torch.randn(4, 10, 2)}
    a1 = model.evaluate(["action"], latent)["action"]
    a2 = model.evaluate(["action"], {**latent, "chunk": torch.randn(4, 10, 2)})["action"]
    assert torch.equal(a1, a2), "the policy read the action chunk"
    q1 = model.evaluate(["q"], latent)["q"]
    q2 = model.evaluate(["q"], {**latent, "chunk": torch.randn(4, 10, 2)})["q"]
    assert not torch.equal(q1, q2), "the critic ignored the action chunk"
    critic = list(model.predictor.nets["critic"].parameters())
    policy = list(model.predictor.nets["policy"].parameters())
    assert not {id(p) for p in critic} & {id(p) for p in policy}


def test_frozen_evaluation_moves_inputs_not_weights():
    model = small("gc_gciql")
    chunk = torch.randn(4, 10, 2, requires_grad=True)
    latent = {"state": torch.randn(4, 1, 8), "goal": torch.randn(4, 1, 6), "chunk": chunk}
    model.evaluate(["q"], latent, params="frozen")["q"].sum().backward()
    assert chunk.grad is not None and chunk.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.predictor.nets["critic"].parameters())


def test_target_network_follows_by_ema():
    model = small("gc_gciql")
    live, target = model.trunks()["critic"], model.target_nets["critic"]
    for p, t in zip(live.parameters(), target.parameters()):
        assert torch.equal(p, t)
    with torch.no_grad():
        for p in live.parameters():
            p.add_(1.0)
    before = [t.clone() for t in target.parameters()]
    model.after_step()
    rate = model.target_rates["critic"]
    for b, t in zip(before, target.parameters()):
        assert torch.allclose(t, b + rate, atol=1e-6)


def test_residual_world_model_predicts_states_and_trains_on_standardized_deltas():
    torch.manual_seed(0)
    model = small("gc_gcsearch")
    world = LineWorld()
    train(model, world, 300, B=128)
    std = model.delta_std_next_state_pred
    # one decision moves the point 10 rows * 0.02 = 0.2: the fitted delta std sees it
    assert 0.05 < float(std.mean()) < 0.5
    s = torch.zeros(64, 1, 8)
    chunk = torch.zeros(64, 10, 2)
    chunk[:32, :, 0] = 1.0
    chunk[32:, :, 0] = -1.0
    latent = {"state": s, "chunk": chunk, "goal": torch.zeros(64, 1, 6)}
    nxt = model.evaluate(["next_state_pred"], latent)["next_state_pred"][:, 0, 0]
    assert nxt[:32].mean() > 0.1 and nxt[32:].mean() < -0.1


def test_gcsearch_value_falls_with_distance_to_the_goal():
    torch.manual_seed(0)
    model = small("gc_gcsearch")
    world = LineWorld(seed=1)
    train(model, world, 600, B=256)
    p = torch.linspace(-0.8, 0.8, 9)
    gaps = torch.tensor([0.0, 0.2, 0.6, 1.0])
    s = p.repeat_interleave(len(gaps))
    g = s + gaps.repeat(len(p))
    latent = {"state": s.view(-1, 1, 1).expand(-1, 1, 8).contiguous(),
              "goal": g.view(-1, 1, 1).expand(-1, 1, 6).contiguous()}
    v = model.linked("value", model.evaluate(["value"], latent)["value"]).view(len(p), len(gaps))
    assert (v[:, 0] > v[:, -1]).float().mean() >= 0.8
    assert float(v[:, 0].mean()) > float(v[:, 1].mean()) > float(v[:, -1].mean())


def test_gcbc_heads_toward_the_goal():
    torch.manual_seed(0)
    model = small("gc_gcbc")
    world = LineWorld(seed=2)
    train(model, world, 300, B=128)
    s = torch.zeros(32, 8)
    g = torch.zeros(32, 8)
    g[:16] += 0.5
    g[16:] -= 0.5
    a = model.act(act_obs(model, s, g))[:, :, 0].mean(1)
    assert (a[:16] > 0).all() and (a[16:] < 0).all()


def test_iql_v_is_an_upper_expectile_of_q():
    torch.manual_seed(0)
    model = small("gc_gciql")
    world = LineWorld(seed=3)
    train(model, world, 300, B=128)
    batch = world.batch(model, 256)
    with torch.no_grad():
        ctx = model._build_context(batch)
        v = model.evaluate(["v"], ctx["latent"])["v"].view(-1)
        q = model.evaluate(["q"], ctx["latent"], params="target")["q"].min(-1).values.view(-1)
    assert float((q > v).float().mean()) < 0.5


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


def test_sampled_rows_must_be_defined():
    cfg = algorithm("gc_gcbc")
    cfg.conditioning.goal.index = "@nowhere"
    with pytest.raises(ValueError, match="nowhere"):
        build_algorithm(cfg)


def test_like_inherits_and_overrides():
    from thesis.utils.spec import expand_spec
    out = expand_spec({"a": {"from": "x", "dim": 3, "index": "0", "type": "flow"},
                       "b": {"like": "a", "index": "5", "via": None}})
    assert out["b"] == {"from": "x", "dim": 3, "index": "5", "via": None}
    with pytest.raises(ValueError, match="cycle"):
        expand_spec({"a": {"like": "b"}, "b": {"like": "a"}})


def composite(name="gc_gcsearch"):
    """`name` on Push-T with a composite state: the 8-d position and a 6-d selection of it
    as a second part (the B601's camera tokens + joints, in miniature)."""
    cfg = algorithm(name, "pusht")
    cfg.model = dict(SMALL)
    cfg.conditioning.state = {
        "index": "0", "fps": cfg.fps,
        "parts": {"scene": {"from": "observation.state", "dim": 8},
                  "proprio": {"from": "observation.state", "encoder": "goal_dims", "dim": 6}}}
    return cfg


def test_composite_state_expands_into_parts_at_each_streams_rows():
    from thesis.utils.spec import expand_spec, spec_fields, tokens_per_step
    cfg = composite()
    out = expand_spec(cfg.conditioning)
    assert out["state.proprio"]["index"] == "0" and out["state.proprio"]["part_of"] == "state"
    assert out["next_state.proprio"]["index"] == cfg.chunk
    assert out["next_state.scene"]["via"] is None
    assert spec_fields("state", out["state"]) == []
    assert out["state"]["dim"] == 8 and tokens_per_step(out["state"]) == 2


def test_composite_state_is_one_stream_of_padded_parts():
    torch.manual_seed(0)
    model = build_algorithm(composite())
    assert "state.scene" not in model.conditioning and "state" in model.conditioning
    assert model.field_offsets["observation.state"] == [0]
    world = LineWorld()
    batch = world.batch(model, 4)
    z = model._encode("state", model.conditioning["state"], batch)
    assert z.shape == (4, 2, 8)
    assert torch.equal(z[:, 0], batch["observation.state"][:, 0])
    assert torch.equal(z[:, 1, :6], batch["observation.state"][:, 0, :6])
    assert (z[:, 1, 6:] == 0).all()
    assert model.delta_std_next_state_pred.shape == (2, 8)


def test_world_model_advances_every_part_of_a_composite_state():
    torch.manual_seed(0)
    model = build_algorithm(composite())
    world = LineWorld()
    train(model, world, 300, B=128)
    s = torch.zeros(64, 2, 8)
    chunk = torch.zeros(64, 10, 2)
    chunk[:32, :, 0], chunk[32:, :, 0] = 1.0, -1.0
    latent = {"state": s, "chunk": chunk, "goal": torch.zeros(64, 1, 6)}
    nxt = model.evaluate(["next_state_pred"], latent)["next_state_pred"]
    for part in (0, 1):
        moved = nxt[:, part, 0]
        assert moved[:32].mean() > 0.1 and moved[32:].mean() < -0.1, part
    obs = {"observation.state": torch.cat([torch.zeros(3, 1, 8), torch.full((3, 2, 8), 0.5)], 1)}
    a = model.act(obs)
    assert a.shape == (3, 10, 2) and torch.isfinite(a).all()


def test_composite_positions_keep_each_parts_grid():
    from thesis.algorithms.generic_model import stream_pos_ids
    spec = {"index": "-1..0", "parts": {"a": {"grid": [2, 3]}, "b": {}}}
    ids = stream_pos_ids(spec, torch.tensor([-1.0, 0.0]))
    assert ids["time"].tolist() == [-1.0] * 7 + [0.0] * 7
    assert ids["width"].tolist() == [0, 1, 2, 0, 1, 2, 0] * 2
    assert ids["height"].tolist() == [0, 0, 0, 1, 1, 1, 0] * 2


def _tiny_jepa(name):
    cfg = algorithm(name)
    cfg.encoders.vit.depth = 2
    if cfg.actor.type == "mpc":
        cfg.actor.update(samples=16, iterations=2, topk=4, horizon=2)
    else:
        for level in ("high", "low"):
            cfg.actor[level].update(samples=16, iterations=2, topk=4)
    return build_algorithm(cfg), cfg


def _pixel_batch(model, cfg, B=2):
    batch = {f: (torch.randint(0, 255, (B, len(rows), 3, 224, 224), dtype=torch.uint8)
                 if "image" in f else torch.randn(B, len(rows), cfg.action_dim))
             for f, rows in model.field_rows.items()}
    batch.update({f"sample.{s}": torch.full((B,), 30) for s in model.samples})
    return batch


def _act_rows(model, batch):
    obs = {}
    for f, rows in model.field_rows.items():
        keep = [i for i, r in enumerate(rows) if r in model.field_offsets.get(f, [])]
        keep += [i for i, r in enumerate(rows) if is_sampled(r)]
        if keep:
            obs[f] = batch[f][:, keep]
    return obs


@pytest.mark.parametrize("name", ["lewm_pusht", "hjepa_pusht"])
def test_jepa_trains_and_plans_toward_an_image_goal(name):
    torch.manual_seed(0)
    model, cfg = _tiny_jepa(name)
    batch = _pixel_batch(model, cfg)
    out = model.loss(batch)
    assert torch.isfinite(out["loss"]) and any(k.startswith("loss/sigreg") for k in out)
    out["loss"].backward()
    model.eval()
    a = model.act(_act_rows(model, batch))
    assert a.shape == (2, cfg.frameskip, cfg.action_dim) and torch.isfinite(a).all()


def test_planner_conditions_on_the_executed_action_blocks():
    torch.manual_seed(0)
    model, cfg = _tiny_jepa("lewm_pusht")
    model.eval()
    obs = _act_rows(model, _pixel_batch(model, cfg))
    from thesis.planning.actors import build_actor
    actor = build_actor(cfg.actor, model)
    latent = actor.encode(obs)
    offsets = model.field_offsets["action"]
    past = obs["action"][:, [offsets.index(r) for r in range(-10, 0)]]
    assert torch.equal(latent["actions"], model.encode_input("actions", past))
    assert "goal" in latent and latent["goal"].shape == latent["frames"][:, -1:].shape
