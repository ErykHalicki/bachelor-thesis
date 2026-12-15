"""The harness finalizes and resumes its dataset after each saved episode: every saved episode is
readable on disk while it keeps recording, and appending after a resume loses nothing."""

import glob
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest

pytest.importorskip("lerobot")

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

from thesis.experiments.agent.server import Harness  # noqa: E402

FEATURES = {"observation.state": {"dtype": "float32", "shape": (2,), "names": ["a", "b"]},
            "action": {"dtype": "float32", "shape": (2,), "names": ["a", "b"]}}


def record(recorder, n, value):
    for _ in range(n):
        recorder.add_frame({"observation.state": np.full(2, value, np.float32),
                            "action": np.full(2, value, np.float32), "task": "t"})
    recorder.save_episode()


def readable_episodes(root):
    eps = set()
    for f in glob.glob(str(root / "data" / "**" / "*.parquet"), recursive=True):
        eps |= set(pq.read_table(f, columns=["episode_index"]).column(0).to_pylist())
    return eps


def test_each_saved_episode_is_on_disk_while_recording_goes_on(tmp_path, monkeypatch):
    root = tmp_path / "ds"
    recorder = LeRobotDataset.create("local/ds", 10, root=root, robot_type="fake", features=FEATURES, use_videos=False)
    sets = []
    harness = SimpleNamespace(recorder=recorder, record_root=root, repo_id="local/ds", opts={}, judge=None,
                              eval_cfg=None, robot=None, episode_index=0,
                              controller=SimpleNamespace(set_recorder=lambda r, o: sets.append(r)))
    monkeypatch.setattr("thesis.experiments.agent.server._writer_kwargs", lambda cfg, robot: {})
    for name in ("_reopen_dataset", "_close_dataset"):
        setattr(harness, name, getattr(Harness, name).__get__(harness))
    for ep in range(3):
        record(harness.recorder, 5, ep)
        harness._reopen_dataset()
        assert readable_episodes(root) == set(range(ep + 1)), "every saved episode is readable now"
        assert harness.episode_index == ep + 1 and sets[-1] is harness.recorder
    harness.recorder.finalize()
    states = np.concatenate([np.asarray(pq.read_table(f).column("observation.state").to_pylist())
                             for f in sorted(glob.glob(str(root / "data" / "**" / "*.parquet"), recursive=True))])
    assert sorted(set(states[:, 0].tolist())) == [0.0, 1.0, 2.0] and len(states) == 15
