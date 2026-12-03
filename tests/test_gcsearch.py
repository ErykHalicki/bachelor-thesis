"""thesis.algorithms.gcsearch: buffer windows, learner steps, search and planners on toy data (CPU),
plus the GPU Push-T physics against dataset transitions when CUDA and the data are there."""

from pathlib import Path

import numpy as np
import pytest
import torch

from thesis.algorithms.gcsearch.buffer import Buffer
from thesis.algorithms.gcsearch.nets import Learner
from thesis.algorithms.gcsearch.planners import PolicyPlanner, QRerankPlanner, SearchPlanner
from thesis.algorithms.gcsearch.search import SearchConfig

NETS = dict(width=64, depth=2, gamma=0.9, kappa=0.7, lam=0.5, ema=0.01, lr=1e-3, sample_sigma=0.3, wm_k=2, q=True)
STATES = Path("/mnt/hdd/pusht/pusht_states.npz")


def toy_buffer(stride=1, chunk=2, episodes=(9, 13, 6), z_dim=3, a_dim=1, capacity=0):
    buf = Buffer(z_dim, a_dim, chunk, stride, snap_dim=2, capacity=capacity, device="cpu")
    for e, n in enumerate(episodes):
        rows = n // stride
        z = torch.zeros(rows + 1, z_dim)
        z[:, 0] = e
        z[:, 1] = torch.arange(rows + 1).float()
        a = torch.full((rows * stride, a_dim), float(e))
        buf.add(z, a, torch.zeros(rows + 1, 2))
    return buf


@pytest.mark.parametrize("stride", [1, 2])
def test_windows_stay_inside_episodes(stride):
    buf = toy_buffer(stride=stride, chunk=4, episodes=(12, 20, 8))
    gen = torch.Generator().manual_seed(0)
    zi, zk, zj, d_ik, d_kj = buf.value_batch(4096, gen)
    assert (zi[:, 0] == zj[:, 0]).all() and (zi[:, 0] == zk[:, 0]).all()
    assert (zi[:, 1] < zj[:, 1]).all() and (zk[:, 1] < zj[:, 1]).all()
    r = buf.r
    assert (d_ik + d_kj == torch.ceil((zj[:, 1] - zi[:, 1]) / r)).all()
    b = buf.policy_batch(4096, gen)
    assert (b["z_next"][:, 1] - b["z"][:, 1] == r).all()
    assert (b["z_goal"][:, 1] - b["z"][:, 1] >= r).all()
    assert (b["chunk"] == b["z"][:, :1]).all()
    rows, chunks, mask = buf.transition_batch(4096, gen, 3)
    assert (rows[:, :, 0] == rows[:, :1, 0]).all() and (mask[:, 0] == 1).all()
    step = rows[:, 1:, 1] - rows[:, :-1, 1]
    assert ((step == r) | (mask == 0)).all()


def test_capacity_evicts_and_compacts():
    buf = toy_buffer(episodes=(10,) * 40, capacity=50)
    assert buf.transitions <= 60 and len(buf) <= 6
    z, _ = buf.recent_rows(2)
    assert len(z) == 22 and (z[:, 0] >= 38).all()
    gen = torch.Generator().manual_seed(0)
    assert (buf.value_batch(512, gen)[0][:, 0] >= 34).all()


def test_save_load_roundtrip(tmp_path):
    buf = toy_buffer(stride=2, chunk=4, episodes=(12, 20, 8))
    buf.save(tmp_path / "b.pt")
    other = Buffer(3, 1, 4, 2, snap_dim=2, device="cpu")
    other.load(tmp_path / "b.pt")
    assert other.lens == buf.lens and torch.equal(other.Z[: other.rows_used], buf.Z[: buf.rows_used])


def point_buffer(n_episodes=60, length=20, seed=0):
    """A 1-d point that moves by the action each decision (chunk 1): z = [x], goal = x."""
    rng = np.random.default_rng(seed)
    buf = Buffer(1, 1, 1, 1, device="cpu")
    for _ in range(n_episodes):
        a = rng.uniform(-1, 1, (length, 1)).astype(np.float32)
        x = np.concatenate([[0.0], np.cumsum(a[:, 0])]).astype(np.float32)[:, None]
        buf.add(torch.as_tensor(x), torch.as_tensor(a))
    return buf


def test_learner_trains_and_planners_run():
    buf = point_buffer()
    learner = Learner(1, [0], 1, NETS, "cpu", seed=0)
    first = {k: float(v) for k, v in learner.train(buf, 1, 256).items()}
    last = {k: float(v) for k, v in learner.train(buf, 300, 256).items()}
    assert all(np.isfinite(v) for v in last.values())
    assert last["loss_wm"] < first["loss_wm"]
    z, g = torch.zeros(4, 1), torch.tensor([[0.5], [-0.5], [2.0], [-2.0]])
    budgets = torch.full((4,), 5)
    near = learner.value(z, torch.full((4, 1), 0.3))
    far = learner.value(z, torch.full((4, 1), 6.0))
    assert (near > far).all()
    for planner in (SearchPlanner(learner, SearchConfig(sims=16, gamma=0.9, compile=False)),
                    SearchPlanner(learner, SearchConfig(sims=8, max_depth=1, compile=False, stop_value=None)),
                    QRerankPlanner(learner, 8), PolicyPlanner(learner)):
        a = planner(z, g, budgets)
        assert a.shape == (4, 1) and torch.isfinite(a).all()
        assert planner.last_value.shape == (4,)
    a = SearchPlanner(learner, SearchConfig(sims=32, gamma=0.9, compile=False, stop_value=None))(z, g, budgets)
    assert (torch.sign(a[:, 0]) == torch.sign(g[:, 0])).float().mean() >= 0.75


def test_oracle_terminal_needs_feature_success():
    learner = Learner(1, [0], 1, NETS, "cpu")
    planner = SearchPlanner(learner, SearchConfig(sims=4, terminal="oracle", compile=False))
    with pytest.raises(AssertionError):
        planner(torch.zeros(1, 1), torch.zeros(1, 1), torch.ones(1, dtype=torch.long))


@pytest.mark.skipif(not (torch.cuda.is_available() and STATES.exists()), reason="needs CUDA and Push-T data")
def test_pusht_physics_matches_dataset():
    from thesis.algorithms.gcsearch.envs.pusht import Physics, success
    from thesis.sim.states import Trajectories

    tr = Trajectories.load(STATES)
    rng = np.random.default_rng(0)
    chunk, rows = 5, []
    while len(rows) < 256:
        e = rng.integers(tr.num_episodes)
        if tr.ep_len[e] > 2 * chunk:
            rows.append(tr.ep_offset[e] + rng.integers(tr.ep_len[e] - chunk))
    rows = np.array(rows)
    t = lambda x: torch.as_tensor(x, dtype=torch.float32, device="cuda")
    start, end = t(tr.state[rows]), t(tr.state[rows + chunk])
    actions = t(tr.action[rows[:, None] + np.arange(chunk)])
    out = Physics(chunk, 256, "cuda")(start, actions)[:, -1]
    assert float((out[:, :2] - end[:, :2]).norm(dim=1).median()) < 1.0
    assert float((out[:, 2:4] - end[:, 2:4]).norm(dim=1).median()) < 1.0
    assert success(end, end).all()
