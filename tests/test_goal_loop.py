"""Driving models toward goals: the goal driver and recorder (experiments/goal/common.py),
the goal-reaching eval, the replay buffer's layout against the goal-conditioned value, and
goal rows on the robot path (ChunkDriver)."""

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from thesis.datasets.replay import ReplaySource, field_layout
from thesis.envs import make_env
from thesis.experiments.eval.chunking import ChunkDriver
from thesis.experiments.eval.goal_reaching import GoalReachingEval
from thesis.experiments.goal.common import EpisodeRecorder, GoalDriver, default_stats

PUSHT = {"name": "pusht", "chunk": 10, "control_hz": 10.0}


@pytest.fixture(autouse=True)
def no_wandb(monkeypatch):
    """Practice and training log through utils.wandb, which only reads WANDB_MODE; the
    `wandb.mode` config key reaches it through init_wandb, which these tests never call."""
    monkeypatch.setenv("WANDB_MODE", "disabled")


def pusht(n=4, seed=0):
    return make_env(PUSHT, n, "cpu", seed)


class Scripted(torch.nn.Module):
    """A model that acts a fixed normalized chunk and reports a fixed value, recording what
    it was shown."""

    def __init__(self, offsets, goals, chunk=10, action_dim=2, value=None, action=0.0):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.field_offsets, self.goal_fields = offsets, goals
        self.obs_len = 1 - min(o for v in offsets.values() for o in v)
        self.norm_stats, self.norm_method = None, "mean_std"
        self.chunk, self.action_dim, self.value, self.action = chunk, action_dim, value, action
        self.seen, self.last_value, self.actor_cfg = [], None, None

    def act(self, obs, explore=False):
        self.seen.append({k: v.clone() for k, v in obs.items()})
        B = next(iter(obs.values())).shape[0]
        self.last_value = None if self.value is None else torch.full((B,), float(self.value))
        return torch.full((B, self.chunk, self.action_dim), float(self.action))

    def set_actor(self, cfg):
        self.actor_cfg = cfg


def test_goal_driver_lays_out_history_then_goal_rows():
    env = pusht()
    model = Scripted({"observation.state": [-2, 0], "action": [-1]},
                     {"observation.state": ["goal", "waypoint"]}, action=1.0)
    driver = GoalDriver(model, env)
    obs = env.observe()
    goal = env.observe_states(env.random_states(4, np.random.default_rng(1)))
    driver.reset(obs, goal)
    b = driver.batch()
    s = b["observation.state"]
    assert s.shape == (4, 4, 8)
    assert torch.equal(s[:, 0], obs["observation.state"]) and torch.equal(s[:, 1], obs["observation.state"])
    assert torch.equal(s[:, 2], goal["observation.state"]) and torch.equal(s[:, 3], goal["observation.state"])
    assert (b["action"] == 0).all()
    actions, value = driver.act()
    assert actions.shape == (4, 10, 2) and value is None
    frames, _ = env.step(actions)
    driver.push(frames, actions)
    s = driver.batch()["observation.state"]
    assert torch.equal(s[:, 1], frames["observation.state"][:, -1])
    assert torch.equal(s[:, 0], frames["observation.state"][:, -3])
    assert (driver.batch()["action"] == 1).all()


def test_goal_driver_resets_only_masked_worlds():
    env = pusht()
    model = Scripted({"observation.state": [0]}, {"observation.state": ["goal"]})
    driver = GoalDriver(model, env)
    rng = np.random.default_rng(0)
    g1 = env.observe_states(env.random_states(4, rng))
    g2 = env.observe_states(env.random_states(4, rng))
    driver.reset(env.observe(), g1)
    driver.reset(env.observe(), g2, mask=torch.tensor([True, False, True, False]))
    goal = driver.batch()["observation.state"][:, 1]
    assert torch.equal(goal[[0, 2]], g2["observation.state"][[0, 2]])
    assert torch.equal(goal[[1, 3]], g1["observation.state"][[1, 3]])


def test_goal_driver_unnormalizes_and_clips_actions():
    env = pusht()
    model = Scripted({"observation.state": [0]}, {"observation.state": ["goal"]}, action=2.0,
                     chunk=16)
    model.norm_stats = default_stats(env)
    driver = GoalDriver(model, env)
    driver.reset(env.observe(), env.observe())
    actions, _ = driver.act()
    assert actions.shape == (4, 10, 2)
    assert torch.allclose(actions, torch.full_like(actions, 2.0 * env.action_scale))
    env.action_clip = 0.1
    assert torch.allclose(driver.act()[0], torch.full_like(actions, 0.1))


def test_recorder_pairs_each_frame_with_the_action_applied_at_it():
    env = pusht(2)
    rec = EpisodeRecorder(["observation.state"], 2)
    obs = env.observe()
    rec.start(obs, 1)
    applied = []
    for _ in range(3):
        a = torch.randn(2, 10, 2) * 0.2
        frames, _ = env.step(a)
        rec.step(frames, a, 1)
        applied.append(a[1])
    ep = rec.episode()
    assert ep["observation.state"].shape == (31, 8) and ep["action"].shape == (31, 2)
    assert torch.equal(ep["observation.state"][0], obs["observation.state"][1])
    assert torch.equal(ep["action"][:30], torch.cat(applied))
    assert (ep["action"][30] == 0).all()


def test_goal_reaching_counts_a_goal_already_reached():
    model = Scripted({"observation.state": [0]}, {"observation.state": ["goal"]})
    cfg = OmegaConf.create({"env": PUSHT, "tasks": 16, "budget": 3, "seed": 0})
    ev = GoalReachingEval(cfg)
    env = ev.env(torch.device("cpu"))
    starts = env.random_states(16, np.random.default_rng(0))
    res = ev.suite(model, env, starts, starts.clone())
    assert res["success"] == 1.0 and res["decisions_to_success"] == 1.0
    res = ev.run(model).metrics
    assert res["success"] < 0.5 and res["false_claims"] == 0.0


def test_goal_reaching_scores_each_actor_and_restores_the_model_s_own():
    model = Scripted({"observation.state": [0]}, {"observation.state": ["goal"]}, value=1.0)
    model.actor_cfg = {"type": "mcts"}
    cfg = OmegaConf.create({"env": PUSHT, "tasks": 8, "budget": 2, "seed": 0,
                            "actors": {"policy": {"type": "policy"}, "q": {"type": "rerank"}}})
    res = GoalReachingEval(cfg).run(model).metrics
    assert {"policy/success", "q/success", "policy/false_claims"} <= set(res)
    assert res["policy/false_claims"] > 0.5
    assert model.actor_cfg == {"type": "mcts"}


def test_replay_serves_the_rows_the_value_reads():
    from thesis.algorithms import build_algorithm

    from test_goal_methods import line_value

    algo = OmegaConf.to_container(line_value(), resolve=True)
    model = build_algorithm(OmegaConf.create(algo))
    windows, sampled = field_layout(algo["conditioning"], algo.get("predict"))
    rows = {f: [*windows.get(f, []), *[f"@{n}" for n in sampled.get(f, [])]]
            for f in set(windows) | set(sampled)}
    assert rows == {f: list(v) for f, v in model.field_rows.items()}
    buf = ReplaySource(algo, seed=0)
    for _ in range(3):
        buf.add_episode({"observation.state": torch.randn(60, 8), "action": torch.randn(60, 2)})
    out = model.loss(buf.sample_batch(16))
    assert torch.isfinite(out["loss"])


class GoalImageModel(Scripted):
    action_stream, action_field, chunk_len, execute_len = "action", "action", 4, 4
    conditioning = {"img": {"from": "observation.images.front", "index": "0"},
                    "goal": {"from": "observation.images.front", "index": "@goal"},
                    "state": {"from": "observation.state", "index": "0"}}

    def __init__(self):
        super().__init__({"observation.images.front": [0], "observation.state": [0]},
                         {"observation.images.front": ["goal"]}, chunk=4, action_dim=3)


FEATURES = {"observation.images.front": {"dtype": "image", "shape": (8, 8, 3), "names": None},
            "observation.state": {"dtype": "float32", "shape": (3,), "names": None}}


def frame(value, goal=None):
    f = {"observation.images.front": np.full((8, 8, 3), value, np.uint8),
         "observation.state": np.zeros(3, np.float32)}
    if goal is not None:
        f["privileged.goal_image.front"] = np.full((8, 8, 3), goal, np.uint8)
    return f


def test_chunk_driver_reads_the_goal_the_rig_renders():
    model = GoalImageModel()
    driver = ChunkDriver(model, OmegaConf.create({}), FEATURES)
    assert "privileged.goal_image.front" in driver.requires
    assert "privileged.goal_image.front" not in driver.columns
    driver.step(frame(10, goal=200))
    img = model.seen[-1]["observation.images.front"]
    assert img.shape == (1, 2, 3, 8, 8)
    assert (img[0, 0] == 10).all() and (img[0, 1] == 200).all()


def test_chunk_driver_prefers_a_configured_goal_image(tmp_path):
    import cv2

    path = tmp_path / "goal.png"
    cv2.imwrite(str(path), np.full((8, 8, 3), 77, np.uint8))
    model = GoalImageModel()
    driver = ChunkDriver(model, OmegaConf.create({"goal_images": {"observation.images.front": str(path)}}),
                         FEATURES)
    assert "privileged.goal_image.front" not in driver.requires
    driver.step(frame(10, goal=200))
    assert (model.seen[-1]["observation.images.front"][0, 1] == 77).all()


def test_chunk_driver_names_a_missing_goal():
    driver = ChunkDriver(GoalImageModel(), OmegaConf.create({}), FEATURES)
    with pytest.raises(ValueError, match="goal_images"):
        driver.step(frame(10))
