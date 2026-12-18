"""Camera frames in the goal envs: Push-T drawn as LeWM's dataset draws it, OCBench frames held
between renders, pixel goals in the goal-reaching eval, and LeWM's dataset task draw."""

import math
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from thesis.envs import make_env
from thesis.envs.goal_env import env_provides
from thesis.envs.pusht_render import AGENT, GOAL, PushTRenderer, light

FRESH_PROCESS = "THESIS_TEST_FRESH_PROCESS"

PUSHT_VAL = pathlib.Path("/mnt/hdd/pusht/pusht_expert_val.h5")


def canvas(rows):
    """Render at the full 512 px canvas, where one pixel is one world unit."""
    return PushTRenderer(512)(torch.as_tensor(rows, dtype=torch.float32)).permute(0, 2, 3, 1).numpy()


def test_agent_block_and_goal_land_where_the_state_puts_them():
    row = [100.0, 400.0, 380.0, 120.0, 0.0, 0.0, 0.0]
    img = canvas([row])[0]
    assert img[400, 100].tolist() == list(light(AGENT))
    assert img[400, 100 + 13].tolist() == list(AGENT)
    assert img[120 + 15, 380].tolist() == [142, 163, 183]
    assert img[120 + 100, 380].tolist() == [142, 163, 183]
    assert img[120 + 100, 380 + 40].tolist() == [255, 255, 255]
    c, s = math.cos(math.pi / 4), math.sin(math.pi / 4)
    gx, gy = 256 + c * 0 - s * 60, 256 + s * 0 + c * 60
    assert img[round(gy), round(gx)].tolist() == list(GOAL)
    assert img[2, 250].tolist() == [255, 255, 255] and img[5, 250].tolist() == [211, 211, 211]


def test_the_block_turns_with_its_angle():
    up = canvas([[60.0, 60.0, 300.0, 300.0, 0.0, 0.0, 0.0]])[0]
    turned = canvas([[60.0, 60.0, 300.0, 300.0, math.pi / 2, 0.0, 0.0]])[0]
    assert up[300 + 100, 300].tolist() == [142, 163, 183]
    assert turned[300, 300 - 100].tolist() == [142, 163, 183]
    assert turned[300 + 100, 300].tolist() != [142, 163, 183]


def test_batched_frames_match_one_at_a_time():
    rows = torch.tensor([[100.0, 400.0, 380.0, 120.0, 0.3, 0.0, 0.0],
                         [300.0, 100.0, 200.0, 300.0, 2.0, 0.0, 0.0]])
    r = PushTRenderer(224, chunk=1)
    both = r(rows)
    assert both.shape == (2, 3, 224, 224) and both.dtype == torch.uint8
    assert torch.equal(both[1], r(rows[1:])[0])


@pytest.mark.skipif(not PUSHT_VAL.exists(), reason="the LeWM Push-T val file is on eryk-pc")
def test_pusht_frames_match_the_recorded_dataset():
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    with h5py.File(PUSHT_VAL) as f:
        pixels, state = f["pixels"][:64].astype(int), f["state"][:64]
    ours = PushTRenderer(224)(torch.as_tensor(state)).permute(0, 2, 3, 1).numpy().astype(int)
    diff = np.abs(pixels - ours)
    assert diff.mean() < 1.0
    assert (diff.max(-1) > 30).mean() < 0.01


def test_pusht_frames_are_opt_in_and_declared():
    assert "observation.image" not in env_provides({"name": "pusht"})
    assert "observation.image" in env_provides({"name": "pusht", "image": True})
    env = make_env({"name": "pusht", "chunk": 3, "image": True}, 2, "cpu", 0)
    assert "observation.image" in env.provides
    obs = env.observe()
    assert obs["observation.image"].shape == (2, 3, 224, 224)
    frames, _ = env.step(torch.full((2, 3, 2), 0.3))
    assert frames["observation.image"].shape == (2, 3, 3, 224, 224)
    assert torch.equal(frames["observation.image"][:, -1], env.observe()["observation.image"])
    assert not torch.equal(frames["observation.image"][:, 0], obs["observation.image"])
    goal = env.random_states(2, np.random.default_rng(1))
    assert torch.equal(env.observe_states(goal)["observation.image"], PushTRenderer(224)(goal))


class ImageGoalModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.field_offsets = {"observation.image": [-2, 0]}
        self.goal_fields = {"observation.image": ["goal"]}
        self.obs_len, self.norm_stats, self.last_value, self.seen = 3, None, None, []

    def act(self, obs, explore=False):
        self.seen.append(obs["observation.image"].clone())
        return torch.zeros(obs["observation.image"].shape[0], 5, 2)


def test_goal_reaching_hands_a_pixel_model_the_goal_frame():
    from thesis.experiments.eval.goal_reaching import GoalReachingEval

    model = ImageGoalModel()
    cfg = OmegaConf.create({"env": {"name": "pusht", "chunk": 5, "image": True}, "tasks": 3,
                            "budget": 2, "seed": 0})
    ev = GoalReachingEval(cfg)
    env = ev.env(torch.device("cpu"))
    starts, goals = ev.tasks(env)
    res = ev.run(model).metrics
    first = model.seen[0]
    assert first.shape == (3, 3, 3, 224, 224) and first.dtype == torch.uint8
    assert torch.equal(first[:, 2], env.observe_states(goals)["observation.image"])
    assert torch.equal(first[:, 0], env.observe_states(starts)["observation.image"])
    assert 0.0 <= res["success"] <= 1.0


def _state_dataset(root):
    from lerobot.datasets import LeRobotDataset

    features = {"state": {"dtype": "float32", "shape": (7,), "names": None},
                "action": {"dtype": "float32", "shape": (2,), "names": None}}
    ds = LeRobotDataset.create("test/pusht_states", fps=10, features=features, root=root,
                               use_videos=False)
    for episode, length in enumerate([40, 30]):
        for t in range(length):
            ds.add_frame({"state": np.full(7, 1000 * episode + t, np.float32),
                          "action": np.zeros(2, np.float32), "task": "push"})
        ds.save_episode()
    ds.finalize()


def test_dataset_tasks_pair_a_row_with_the_row_goal_offset_later(tmp_path):
    pytest.importorskip("lerobot")
    from thesis.experiments.eval.goal_reaching import dataset_tasks

    _state_dataset(tmp_path / "d")
    spec = {"repo_id": "test/pusht_states", "root": str(tmp_path / "d"), "column": "state",
            "goal_offset": 25}
    starts, goals = dataset_tasks(spec, 12, 42)
    assert starts.shape == (12, 7)
    assert np.array_equal(goals[:, 0] - starts[:, 0], np.full(12, 25.0))
    t = starts[:, 0] % 1000
    episode = starts[:, 0] // 1000
    assert ((episode == 0) & (t <= 14) | (episode == 1) & (t <= 4)).all()
    again, _ = dataset_tasks(spec, 12, 42)
    assert np.array_equal(again, starts)


def test_ocbench_pixel_rows_hold_each_render():
    pytest.importorskip("ocbench")
    if os.environ.get(FRESH_PROCESS) != "1":
        # dm_control's EGL renderer cannot open a headless display once a Genesis scene has
        # rendered in the same process (they share PyOpenGL's EGL state), so in a full suite
        # this runs in a fresh interpreter; nothing outside tests mixes the two renderers
        child = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                                f"{__file__}::test_ocbench_pixel_rows_hold_each_render"],
                               env={**os.environ, FRESH_PROCESS: "1"}, capture_output=True, text=True)
        assert child.returncode == 0, child.stdout[-4000:] + child.stderr[-2000:]
        return
    env = make_env({"name": "ocbench", "env_name": "block-lite-single-task1-v0",
                    "observation": "pixels", "cameras": ["front"], "image_size": 64, "chunk": 4,
                    "render_every": 2}, 2, "cuda" if torch.cuda.is_available() else "cpu", 0)
    first = env.observe()["observation.images.front"]
    frames, _ = env.step(torch.full((2, 4, env.action_dim), 0.5, device=env.device))
    img = frames["observation.images.front"]
    assert img.shape == (2, 4, 3, 64, 64)
    # renders after steps 2 and 4; the rows in between hold the last one
    assert torch.equal(img[:, 0], first)
    assert torch.equal(img[:, 2], img[:, 1])
    assert not torch.equal(img[:, 1], img[:, 0])
    assert torch.equal(img[:, 3], env.observe()["observation.images.front"])
    assert frames["observation.state"].shape == (2, 4, env.proprio_dim)
    assert not torch.equal(frames["observation.state"][:, 0], frames["observation.state"][:, 1])
