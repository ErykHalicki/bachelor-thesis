"""thesis.datasets.states and thesis.envs bindings: the states-only Push-T data gcsearch reads."""

import numpy as np

from thesis.datasets.states import Trajectories, WindowDataset, sample_tasks
from thesis.envs.binding import EnvBinding


def toy_trajectories():
    rng = np.random.default_rng(0)
    lengths = np.array([40, 60])
    n = lengths.sum()
    state = np.zeros((n, 7), np.float32)
    state[:, :4] = rng.uniform(150, 350, (n, 4))
    state[:, 4] = rng.uniform(0, 6, n)
    episode = np.repeat(np.arange(2), lengths)
    step = np.concatenate([np.arange(k) for k in lengths])
    offset = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    return Trajectories(state, rng.normal(size=(n, 2)).astype(np.float32), episode, step, offset, lengths)


def test_binding_loads_pusht():
    b = EnvBinding.load("pusht")
    assert b.chunk_dim == 10
    assert set(b.shifts) >= {"default", "blur", "snp", "dark", "red_agent", "red_block", "red_anchor"}
    opts = b.task_options(np.zeros(7), np.ones(7), b.shift("red_agent"))
    assert opts["state"].shape == (7,) and "variation_values" in opts


def test_windows_stay_inside_episodes():
    traj = toy_trajectories()
    ds = WindowDataset(traj, [0, 1], num_steps=4, frameskip=5)
    assert len(ds) == (40 - 20 + 1) + (60 - 20 + 1)
    item = ds[len(ds) - 1]
    assert item["state"].shape == (4, 7) and item["action"].shape == (4, 10)
    starts = ds.starts
    assert np.all(traj.episode[starts] == traj.episode[starts + 19])


def test_sample_tasks_respects_offset():
    traj = toy_trajectories()
    tasks = sample_tasks(traj, 5, goal_offset=25, seed=0)
    assert np.all(traj.episode[tasks["row"]] == traj.episode[tasks["row"] + 25])
    np.testing.assert_array_equal(tasks["goal"], traj.state[tasks["row"] + 25])
