"""Saving an episode reports its progress: LeRobot embeds every frame's images in a datasets Map
when it saves an episode, and the harness passes that Map's progress on to watchers."""

import numpy as np
import pytest

pytest.importorskip("lerobot")

import datasets.arrow_dataset as arrow  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

from thesis.experiments.agent.server import datasets_progress  # noqa: E402

FEATURES = {"observation.state": {"dtype": "float32", "shape": (2,), "names": ["a", "b"]},
            "observation.images.cam": {"dtype": "image", "shape": (8, 8, 3), "names": ["height", "width", "channels"]}}


def test_saving_an_episode_with_images_reports_the_map_over_its_frames(tmp_path):
    recorder = LeRobotDataset.create("local/ds", 10, root=tmp_path / "ds", robot_type="fake", features=FEATURES,
                                     use_videos=False)
    for i in range(40):
        recorder.add_frame({"observation.state": np.full(2, i, np.float32),
                            "observation.images.cam": np.full((8, 8, 3), i, np.uint8), "task": "t"})
    seen = []
    base = arrow.hf_tqdm
    with datasets_progress(lambda desc, n, total: seen.append((desc, n, total))):
        recorder.save_episode()
    assert arrow.hf_tqdm is base
    assert ("Map", 40, 40) in seen and seen[0][1] == 0
    recorder.finalize()


def test_the_progress_hook_is_removed_when_the_save_fails():
    base = arrow.hf_tqdm
    with pytest.raises(RuntimeError), datasets_progress(lambda *a: None):
        raise RuntimeError("disk full")
    assert arrow.hf_tqdm is base
