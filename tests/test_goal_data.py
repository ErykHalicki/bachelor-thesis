"""Sampled rows (datasets/samples.py) and the on-device replay buffer (datasets/replay.py):
the goals, waypoints and windows a training batch carries."""

import numpy as np
import pytest
import torch

from thesis.datasets.replay import ReplaySource, field_layout
from thesis.datasets.samples import OTHER, check, draw, draw_batch


def batch_draw(samples, t, length, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return draw_batch(check(samples), torch.as_tensor(t), torch.as_tensor(length), gen)


def many(samples, t, length, n=20000):
    return batch_draw(samples, [t] * n, [length] * n)


def test_final_is_the_episode_end():
    t = torch.arange(50)
    off = batch_draw({"g": {"type": "final"}}, t, torch.full((50,), 50))["g"]
    assert (t + off == 49).all()
    rng = np.random.default_rng(0)
    assert all(ti + draw(check({"g": {"type": "final"}}), ti, 50, rng)["g"] == 49 for ti in range(50))


def test_hindsight_current_is_one_decision_ahead_or_the_end():
    off = many({"g": {"type": "hindsight", "current": 1.0, "unit": 5}}, 10, 100)["g"]
    assert (off == 5).all()
    assert (many({"g": {"type": "hindsight", "current": 1.0, "unit": 5}}, 97, 100)["g"] == 2).all()


def test_hindsight_future_stays_in_the_rest_of_the_episode():
    off = many({"g": {"type": "hindsight", "future": 1.0}}, 30, 100)["g"]
    assert off.min() >= 1 and off.max() <= 69
    assert abs(off.float().mean().item() - 35.0) < 1.0


def test_hindsight_random_is_another_episode():
    off = many({"g": {"type": "hindsight", "random": 1.0}}, 30, 100)["g"]
    assert (off == OTHER).all()


def test_hindsight_mixture_weights():
    off = many({"g": {"type": "hindsight", "current": 0.2, "future": 0.5, "random": 0.3, "unit": 1}},
               0, 1000)["g"]
    assert abs((off == OTHER).float().mean().item() - 0.3) < 0.02
    assert abs((off == 1).float().mean().item() - 0.2 - 0.5 / 999) < 0.02


def test_geometric_future_decisions_average_one_over_one_minus_gamma():
    gamma, unit = 0.9, 10
    off = many({"g": {"type": "hindsight", "future": 1.0, "gamma": gamma, "unit": unit}}, 0, 10 ** 6)["g"]
    decisions = (off - 1) // unit + 1
    assert abs(decisions.float().mean().item() - 1 / (1 - gamma)) < 0.3


def test_waypoint_lies_between_anchor_and_goal_on_decision_boundaries():
    s = {"g": {"type": "hindsight", "future": 1.0, "unit": 5},
         "w": {"type": "between", "start": 0, "end": "g", "unit": 5}}
    out = many(s, 0, 200)
    g, w = out["g"], out["w"]
    assert (w >= 0).all() and (w % 5 == 0).all()
    assert ((w < g) | ((g == 0) & (w == 0))).all()


def test_ahead_is_capped_by_its_end():
    s = {"g": {"type": "final"}, "a": {"type": "ahead", "steps": 3, "unit": 10, "end": "g"}}
    out = batch_draw(s, torch.tensor([0, 80, 95]), torch.full((3,), 100))
    assert out["a"].tolist() == [30, 19, 4]


def test_per_sample_and_batched_draws_are_one_distribution():
    s = check({"g": {"type": "hindsight", "current": 0.3, "future": 0.5, "random": 0.2,
                     "gamma": 0.8, "unit": 4},
               "w": {"type": "between", "start": 0, "end": "g", "unit": 4}})
    rng = np.random.default_rng(0)
    one = [draw(s, 7, 120, rng) for _ in range(20000)]
    bat = many(dict(s), 7, 120)
    for name in s:
        a = np.array([o[name] for o in one])
        b = bat[name].numpy()
        assert abs((a == OTHER).mean() - (b == OTHER).mean()) < 0.02
        assert abs(a[a >= 0].mean() - b[b >= 0].mean()) < 0.6


def test_samplers_are_ordered_by_dependency_and_cycles_refused():
    assert list(check({"w": {"type": "between", "end": "g"}, "g": {"type": "final"}})) == ["g", "w"]
    with pytest.raises(ValueError, match="cycle"):
        check({"a": {"type": "between", "end": "b"}, "b": {"type": "between", "end": "a"}})
    with pytest.raises(ValueError, match="unknown type"):
        check({"a": {"type": "nope"}})


SPEC = {
    "conditioning": {
        "state": {"from": "observation.state", "dim": 2, "index": "-1..0"},
        "goal": {"like": "state", "index": "@goal"},
        "next_state": {"like": "state", "index": "3"},
    },
    "predict": {
        "action": {"from": "action", "type": "mse", "dim": 1, "index": "0..2"},
        "value": {"type": "value"},
    },
    "samples": {"goal": {"type": "final"}},
}


def episode(k, length):
    t = torch.arange(length, dtype=torch.float32)
    return {"observation.state": torch.stack([torch.full_like(t, k), t], -1),
            "action": (100 * k + t)[:, None]}


def test_layout_expands_like_and_skips_targetless_heads():
    windows, sampled = field_layout(SPEC["conditioning"], SPEC["predict"])
    assert windows == {"observation.state": [-1, 0, 3], "action": [0, 1, 2]}
    assert sampled == {"observation.state": ["goal"]}


def test_replay_windows_stay_in_their_episode_and_goals_are_its_end():
    buf = ReplaySource(SPEC, seed=0)
    for k, L in enumerate([5, 40, 12]):
        buf.add_episode(episode(k, L))
    assert len(buf) == 57 and buf.num_episodes == 3
    b = buf.sample_batch(4096)
    s = b["observation.state"]
    assert s.shape == (4096, 4, 2)
    ep, t = s[:, 1, 0], s[:, 1, 1]
    lengths = torch.tensor([5.0, 40.0, 12.0])[ep.long()]
    assert (s[:, :, 0] == ep[:, None]).all()
    assert torch.equal(s[:, 0, 1], (t - 1).clamp(min=0))
    assert torch.equal(s[:, 2, 1], torch.minimum(t + 3, lengths - 1))
    assert torch.equal(s[:, 3, 1], lengths - 1)
    assert torch.equal(b["sample.goal"].float(), lengths - 1 - t)
    a = b["action"][..., 0]
    assert torch.equal(a[:, 0], 100 * ep + t)
    assert torch.equal(a[:, 2], 100 * ep + torch.minimum(t + 2, lengths - 1))


def test_replay_other_episode_goals_are_stored_frames():
    spec = dict(SPEC, samples={"goal": {"type": "hindsight", "random": 1.0}})
    buf = ReplaySource(spec, seed=0)
    for k in range(4):
        buf.add_episode(episode(k, 10))
    b = buf.sample_batch(2048)
    assert (b["sample.goal"] == OTHER).all()
    goal = b["observation.state"][:, 3]
    assert (goal[:, 1] < 10).all()
    assert len(set(goal[:, 0].tolist())) == 4


def test_replay_normalizes_on_the_way_in():
    stats = {"observation.state": {"mean": [1.0, 0.0], "std": [2.0, 1.0], "min": [0, 0], "max": [1, 1]},
             "action": {"mean": [0.0], "std": [10.0], "min": [0], "max": [1]}}
    buf = ReplaySource(SPEC, norm_stats=stats, seed=0)
    buf.add_episode(episode(3, 6))
    assert torch.allclose(buf.data("observation.state")[:, 0], torch.full((6,), 1.0))
    assert torch.allclose(buf.data("action")[:, 0], (300 + torch.arange(6.0)) / 10)


def test_replay_evicts_whole_oldest_episodes():
    buf = ReplaySource(SPEC, capacity=25, seed=0)
    for k in range(5):
        buf.add_episode(episode(k, 10))
    assert len(buf) == 20 and buf.num_episodes == 2
    assert set(buf.data("observation.state")[:, 0].tolist()) == {3.0, 4.0}
    b = buf.sample_batch(512)
    assert set(b["observation.state"][:, 1, 0].tolist()) == {3.0, 4.0}


def test_replay_round_trips_its_state():
    buf = ReplaySource(SPEC, seed=0)
    buf.add_episode(episode(0, 7))
    buf.add_episode(episode(1, 3))
    other = ReplaySource(SPEC, seed=0)
    other.load_state_dict(buf.state_dict())
    assert len(other) == 10 and other.num_episodes == 2
    assert torch.equal(other.data("action"), buf.data("action"))


def test_replay_refuses_ragged_or_incomplete_episodes():
    buf = ReplaySource(SPEC)
    ep = episode(0, 5)
    with pytest.raises(ValueError, match="lacks"):
        buf.add_episode({"observation.state": ep["observation.state"]})
    with pytest.raises(ValueError, match="differ"):
        buf.add_episode({**ep, "action": ep["action"][:3]})


def test_replay_refuses_undefined_sampled_rows():
    with pytest.raises(ValueError, match="does not define"):
        ReplaySource(dict(SPEC, samples={}))


def test_held_camera_frames_are_stored_once_per_render():
    spec = {"conditioning": {"img": {"from": "observation.images.front", "index": "-1..0"},
                             "goal": {"from": "observation.images.front", "index": "@goal"}},
            "samples": {"goal": {"type": "final"}}}
    buf = ReplaySource(spec, capacity=40, seed=0)
    for k in range(3):
        frames = torch.arange(20, dtype=torch.uint8).div(5, rounding_mode="floor") + 10 * k
        buf.add_episode({"observation.images.front": frames[:, None, None, None].expand(20, 3, 2, 2)})
    assert len(buf) == 40 and buf.stored("observation.images.front") == 8
    held = buf.data("observation.images.front")[:, 0, 0, 0]
    assert held.tolist() == [10 + t // 5 for t in range(20)] + [20 + t // 5 for t in range(20)]
    b = buf.sample_batch(512)["observation.images.front"][:, :, 0, 0, 0].long()
    assert ((b[:, 1] - b[:, 0]).abs() <= 1).all()
    assert ((b[:, 2] % 10) == 3).all()
    restored = ReplaySource(spec, seed=0)
    restored.load_state_dict(buf.state_dict())
    assert torch.equal(restored.data("observation.images.front"), buf.data("observation.images.front"))
