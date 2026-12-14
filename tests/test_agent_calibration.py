"""Camera calibration by clicking (experiments/agent/calibration.py): the solve recovers a known
camera from its own projections, the pose is written into a run config without disturbing it,
and the harness serves a matching sample. The GUI's card is in test_agent_gui.py."""

import types

import numpy as np
import pytest
import yaml

from thesis.experiments.agent.calibration import (
    Calibration,
    project,
    solve,
    write_camera_pose,
)
from thesis.experiments.agent.server import Harness

K = np.array([[350.0, 0, 336.0], [0, 350.0, 188.0], [0, 0, 1]])
D = np.array([-0.17, 0.03, 0.0005, -0.0003, 0.0])


def camera_pose():
    """A ZED-like camera above, behind and right of the base, looking forward and 45 degrees down."""
    forward = np.array([np.cos(np.radians(45)), 0.0, -np.sin(np.radians(45))])
    right = np.array([0.0, -1.0, 0.0])
    down = np.cross(forward, right)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, down, forward], axis=1)
    pose[:3, 3] = [-0.15, -0.12, 0.45]
    return pose


def points(n=8, seed=0):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(0.15, 0.4, n), rng.uniform(-0.2, 0.2, n), rng.uniform(0.03, 0.22, n)])


def test_solve_recovers_the_camera_from_noisy_clicks():
    truth, xyz = camera_pose(), points()
    rng = np.random.default_rng(1)
    uv = np.array([project(truth, p, K, D) for p in xyz]) + rng.normal(0, 0.7, (len(xyz), 2))
    out = solve(xyz, uv, K, D)
    assert np.linalg.norm(out["pose"][:3, 3] - truth[:3, 3]) < 0.01
    angle = np.degrees(np.arccos(np.clip((np.trace(out["pose"][:3, :3].T @ truth[:3, :3]) - 1) / 2, -1, 1)))
    assert angle < 1.0
    assert out["rms_px"] < 1.5 and out["rms_mm"] < 3 and len(out["errors_px"]) == len(xyz)


def test_solve_needs_six_points():
    xyz = points(5)
    with pytest.raises(ValueError, match="at least 6"):
        solve(xyz, [project(camera_pose(), p, K, D) for p in xyz], K, D)


CONFIG_TEXT = """\
# @package _global_
# a header comment
defaults:
  - agent_base
  - _self_
agent:
  cameras: [zed_left, wrist_cam]
  camera_notes:                # in words
    zed_left: above the arm

eval:
  fps: 30
"""


def test_the_pose_is_written_into_the_agent_section_and_replaced_in_place(tmp_path):
    path = tmp_path / "agent_real.yaml"
    path.write_text(CONFIG_TEXT)
    first = camera_pose()
    write_camera_pose("zed_left", first, "2026-12-13, 8 points, 1.0 px rms (1.4 mm)", path)
    write_camera_pose("wrist_cam", np.eye(4), "2026-12-13, 6 points", path)
    second = first.copy()
    second[0, 3] += 0.01
    write_camera_pose("zed_left", second, "again", path)
    text = path.read_text()
    data = yaml.safe_load(text)
    assert "# a header comment" in text and "# in words" in text
    assert data["agent"]["camera_notes"] == {"zed_left": "above the arm"} and data["eval"] == {"fps": 30}
    poses = data["agent"]["camera_poses"]
    assert sorted(poses) == ["wrist_cam", "zed_left"] and poses["zed_left"]["calibrated"] == "again"
    assert np.allclose(poses["zed_left"]["pose"], second, atol=1e-6)
    assert text.count("camera_poses:") == 1


class FakeLink:
    """calibration_sample from a fake arm whose end effector walks through `xyz`."""

    def __init__(self, xyz, truth):
        self.xyz, self.truth, self.i = list(xyz), truth, -1

    def call(self, method, *args):
        assert method == "calibration_sample"
        self.i += 1
        return {"image": np.full((376, 672, 3), 200, np.uint8), "xyz": list(self.xyz[self.i % len(self.xyz)]),
                "K": K.tolist(), "D": D.tolist()}


def test_a_session_clicks_undoes_solves_and_saves(tmp_path):
    truth, xyz = camera_pose(), points(7)
    cal = Calibration(FakeLink(xyz, truth), "zed_left")
    with pytest.raises(RuntimeError):
        cal.click(1, 2)
    for p in xyz:
        cal.take()
        cal.click(10, 10)
        cal.click(*project(truth, p, K, D))
    assert len(cal.points) == 7, "a second click on the same frame moves its point"
    cal.undo()
    assert len(cal.points) == 6
    cal.take()
    cal.click(*project(truth, cal.frame["xyz"], K, D))
    assert cal.solve()["rms_px"] < 0.5
    assert cal.view().shape == (376, 672, 3)
    assert "7 points" in cal.status()
    path = tmp_path / "agent_real.yaml"
    path.write_text(CONFIG_TEXT)
    cal.save(path)
    assert np.allclose(yaml.safe_load(path.read_text())["agent"]["camera_poses"]["zed_left"]["pose"], truth, atol=1e-3)


def test_the_harness_sample_pairs_a_frame_with_its_end_effector():
    obs = {"zed_left": np.zeros((376, 672, 3), np.uint8), "j": 0.0}
    fake = types.SimpleNamespace(
        lenses={"zed_left": (K, D)}, active=False,
        controller=types.SimpleNamespace(latest_observation=lambda: (obs, None)),
        arm=types.SimpleNamespace(_joints=lambda o: np.array([1.0, 2.0])),
        chain=types.SimpleNamespace(forward=lambda q: np.block([[np.eye(3), np.array([[0.1], [0.2], [0.3]])], [np.zeros((1, 3)), 1]])))
    out = Harness.calibration_sample(fake, "zed_left")
    assert out["xyz"] == [0.1, 0.2, 0.3] and out["image"].shape == (376, 672, 3)
    assert np.allclose(out["K"], K) and np.allclose(out["D"], D)
    with pytest.raises(ValueError, match="intrinsics are unknown"):
        Harness.calibration_sample(fake, "wrist_cam")
    fake.active = True
    with pytest.raises(RuntimeError, match="during an episode"):
        Harness.calibration_sample(fake, "zed_left")
