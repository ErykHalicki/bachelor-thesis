"""Driving models toward goals: the goal driver and recorder (experiments/goal/common.py),
the goal-reaching eval, practice and collection on state Push-T, the replay buffer's layout
against every goal-conditioned method, and goal rows on the robot path (ChunkDriver)."""

import pathlib

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from thesis.datasets.replay import ReplaySource, field_layout
from thesis.envs import make_env
from thesis.experiments.eval.chunking import ChunkDriver
from thesis.experiments.eval.goal_reaching import GoalReachingEval
from thesis.experiments.goal.common import EpisodeRecorder, GoalDriver, default_stats

CONFIG_DIR = pathlib.Path(__file__).resolve().parents[1] / "configs"
GC = ["gc_gcbc", "gc_flow_gcbc", "gc_gciql", "gc_hiql", "gc_crl", "gc_sac", "gc_dreamer",
      "gc_gcsearch"]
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


def compose_run(run, *overrides):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(config_name="base", overrides=[f"run={run}", *overrides])
    return cfg


def small_overrides():
    return ["algorithm.model.width=64", "algorithm.model.depth=2", "wandb.mode=disabled"]


@pytest.mark.parametrize("name", GC)
@pytest.mark.parametrize("env", ["pusht", "ocbench_state"])
def test_replay_serves_the_rows_every_method_reads(name, env):
    from thesis.algorithms import build_algorithm

    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(config_name="base", overrides=[f"algorithm={name}",
                                                     f"algorithm/gc_env@algorithm={env}"])
    algo = OmegaConf.to_container(cfg.algorithm, resolve=True)
    model = build_algorithm(OmegaConf.create(algo))
    windows, sampled = field_layout(algo["conditioning"], algo.get("predict"))
    rows = {f: [*windows.get(f, []), *[f"@{n}" for n in sampled.get(f, [])]]
            for f in set(windows) | set(sampled)}
    assert rows == {f: list(v) for f, v in model.field_rows.items()}
    buf = ReplaySource(algo, seed=0)
    L, dims = 60, (int(algo["state_dim"]), int(algo["action_dim"]))
    for _ in range(3):
        buf.add_episode({"observation.state": torch.randn(L, dims[0]),
                         "action": torch.randn(L, dims[1])})
    out = model.loss(buf.sample_batch(16))
    assert torch.isfinite(out["loss"])


def test_practice_acts_records_and_trains(tmp_path):
    from thesis.experiments import Experiment
    from thesis.experiments.goal.practice import Practice

    cfg = compose_run("goal_pusht_practice", "algorithm=gc_gcbc", *small_overrides(),
                      "experiment.practice.demos=null", "experiment.practice.success=env",
                      "experiment.practice.decisions=6", "experiment.practice.budget=3",
                      "experiment.practice.num_envs=2", "experiment.practice.steps_between_episodes=2",
                      "experiment.practice.batch=8", "experiment.practice.eval_every=100",
                      "eval.tasks=4", "eval.budget=2")
    p = Practice(Experiment(cfg, tmp_path))
    assert p.model.norm_stats is not None
    before = [x.detach().clone() for x in p.model.parameters()]
    p.loop()
    assert p.decisions >= 6 and p.episodes >= 2
    assert p.replay.num_episodes == p.episodes
    assert len(p.replay) == p.decisions * 10 + p.episodes
    assert p.grad_steps >= 2
    assert any(not torch.equal(a, b) for a, b in zip(before, p.model.parameters()))
    assert (tmp_path / "model.pt").exists() or any(tmp_path.rglob("*.pt"))


def test_practice_continues_each_world_where_it_stopped(tmp_path):
    from thesis.experiments import Experiment
    from thesis.experiments.goal.practice import Practice

    cfg = compose_run("goal_pusht_practice", "algorithm=gc_gcbc", *small_overrides(),
                      "experiment.practice.demos=null", "experiment.practice.success=env",
                      "experiment.practice.budget=2", "~eval")
    p = Practice(Experiment(cfg, tmp_path))
    p.episode()
    last = p.replay.data("observation.state")[-1].clone()
    p.episode()
    assert p.replay.num_episodes == 2
    assert torch.equal(p.replay.data("observation.state")[p.replay.starts[-1]], last)


def test_collect_writes_a_dataset_the_replay_buffer_reads(tmp_path):
    pytest.importorskip("lerobot")
    from thesis.datasets.replay import load_lerobot_episodes
    from thesis.experiments import Experiment
    from thesis.experiments.goal.collect import run as collect
    from thesis.utils.checkpoint import save_checkpoint

    root = tmp_path / "data"
    cfg = compose_run("goal_pusht", "algorithm=gc_gcbc", *small_overrides())
    exp = Experiment(cfg, tmp_path)
    model = exp._build_algo()
    model.norm_stats, model.norm_method = default_stats(pusht()), "mean_std"
    save_checkpoint(model, torch.optim.SGD(model.parameters(), lr=0.0), tmp_path / "ck", 0, config=cfg)
    ck = next((tmp_path / "ck").rglob("*.pt"))
    cfg = compose_run("collect_pusht_expert", "algorithm=gc_gcbc", *small_overrides(),
                      f"experiment.collect.root={root}", "experiment.collect.episodes=3",
                      "experiment.collect.batch=2", "experiment.collect.budget=2",
                      "experiment.collect.keep_failures=true", "experiment.collect.actor={type: model}")
    collect(Experiment(cfg, tmp_path, ckpt_path=ck))
    eps = load_lerobot_episodes("local/data", ["observation.state", "action"], root=root)
    assert len(eps) == 3
    for ep in eps:
        L = len(ep["action"])
        assert 11 <= L <= 21 and ep["observation.state"].shape == (L, 8)
        assert (ep["action"][-1] == 0).all()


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


def _goal_dataset(root):
    from lerobot.datasets import LeRobotDataset

    features = {"observation.state": {"dtype": "float32", "shape": (8,), "names": None},
                "action": {"dtype": "float32", "shape": (2,), "names": None}}
    ds = LeRobotDataset.create("local/goal_tiny", fps=10, features=features, root=root,
                               use_videos=False)
    rng = np.random.default_rng(0)
    for _ in range(3):
        for _ in range(40):
            ds.add_frame({"observation.state": rng.normal(size=8).astype(np.float32),
                          "action": rng.normal(size=2).astype(np.float32) * 0.2, "task": "reach"})
        ds.save_episode()
    ds.finalize()


def test_training_scores_the_model_in_the_simulator_every_eval_every_steps(tmp_path, monkeypatch):
    pytest.importorskip("lerobot")
    import thesis.experiments.training.base as training
    from thesis.experiments import Experiment

    _goal_dataset(tmp_path / "data")
    logged = []
    monkeypatch.setattr(training, "log_eval", lambda result, step=None: logged.append((step, result.metrics)))
    cfg = compose_run("goal_pusht", "algorithm=gc_gcbc", *small_overrides(),
                      "dataset.repo_id=local/goal_tiny", f"dataset.root={tmp_path / 'data'}",
                      "dataset.device=cpu", "experiment.tasks=[training]",
                      "experiment.max_steps=4", "experiment.eval_every=2", "experiment.save_every=0",
                      "experiment.batch_size=8", "experiment.num_workers=0",
                      "experiment.mixed_precision=no", "experiment.lr_warmup_steps=1",
                      "eval.tasks=4", "eval.budget=2")
    exp = Experiment(cfg, tmp_path / "out")
    exp.training()
    steps = [s for s, _ in logged]
    assert steps[:2] == [2, 4]
    assert all({"success", "decisions_to_success", "unhealthy"} <= set(m) for _, m in logged)
    backend = exp.eval_backend()
    assert backend._env is not None and backend._env.num_envs == 4
