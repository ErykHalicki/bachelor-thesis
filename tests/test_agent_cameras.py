"""The camera geometry the agent harness hands the model: the simulated stereo pair, camera-frame
points and intrinsics only. Where a camera sits relative to the arm is never given."""

from types import SimpleNamespace

import numpy as np
import pytest

from thesis.experiments.agent.api import SYSTEM_PROMPT
from thesis.experiments.agent.arm import Arm, to_rgb
from thesis.experiments.agent.server import Harness
from thesis.utils.stereo import Stereo

W, H, FOV, BASELINE = 672, 376, 54.2, 0.063


class FakeChain:
    keys = ["a.pos"]

    def limits(self):
        return np.array([[-180.0, 180.0]])


class FakeController:
    fps = 30.0

    def __init__(self, obs):
        self.obs = obs

    def latest_observation(self):
        return self.obs, 0


class FakeStereo:
    def __init__(self, points):
        self.points = points

    def compute(self, left, right):
        return self.points[..., 2], self.points


def intrinsics():
    f = (H / 2) / np.tan(np.radians(FOV) / 2)
    return np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1]])


def make_arm(known, stereo=None):
    image = np.zeros((H, W, 3), np.uint8)
    obs = {"a.pos": 0.0, "zed_left": image, "zed_right": image, "wrist_cam": image}
    return Arm(FakeController(obs), FakeChain(), {}, ["zed_left", "wrist_cam"], {}, stereo=stereo, intrinsics=known)


def test_pinhole_pair_matches_the_rendered_cameras():
    stereo = Stereo.from_pinhole(W, H, FOV, BASELINE, matcher="sgbm")
    assert stereo.baseline == pytest.approx(BASELINE)
    assert stereo.fx == pytest.approx((H / 2) / np.tan(np.radians(FOV) / 2))
    depth = 0.7
    stereo.matcher = lambda left, right: np.full((H, W), stereo.fx * BASELINE / depth, np.float32)
    z, points = stereo.compute(np.zeros((H, W, 3), np.uint8), np.zeros((H, W, 3), np.uint8))
    assert np.nanmax(np.abs(z - depth)) < 1e-4
    centre = points[H // 2, W // 2]
    assert abs(centre[0]) < 2e-3 and abs(centre[1]) < 2e-3


def test_points_stay_in_the_camera_frame():
    cam = np.array([[[0.1, -0.05, 0.7], [0.0, 0.02, 0.65]]], np.float32)
    arm = make_arm({}, stereo={"zed_left": ("zed_right", FakeStereo(cam))})
    assert arm.depth_cameras() == ["zed_left"]
    assert np.allclose(arm.points("zed_left"), cam)
    with pytest.raises(TypeError):
        arm.points("zed_left", frame="base")


def test_only_intrinsics_are_known():
    arm = make_arm({"zed_left": intrinsics()})
    assert np.allclose(arm.camera_matrix("zed_left"), intrinsics(), atol=1e-4)
    with pytest.raises(ValueError, match="unknown"):
        arm.camera_matrix("wrist_cam")
    handlers = set(arm.handlers())
    for gone in ("camera_pose", "project", "pixel_to_plane", "calibrated_cameras"):
        assert f"arm.{gone}" not in handlers


def test_the_harness_passes_intrinsics_from_stereo_and_sim_but_never_poses():
    robot = SimpleNamespace(camera_calibration=lambda: {
        "wrist_cam": {"K": np.eye(3), "pose": np.eye(4), "link": "end_link"},
        "zed_left": {"K": np.eye(3) * 2, "pose": np.eye(4), "link": None},
        "top": {"K": np.eye(3), "pose": np.eye(4), "link": None}})
    harness = SimpleNamespace(robot=robot, cameras=["zed_left", "wrist_cam"])
    stereo = SimpleNamespace(K=np.eye(3) * 3)
    out = Harness._intrinsics(harness, {"zed_left": ("zed_right", stereo)})
    assert set(out) == {"zed_left", "wrist_cam"}
    assert np.allclose(out["zed_left"], np.eye(3) * 3) and np.allclose(out["wrist_cam"], np.eye(3))


def test_the_prompt_gives_no_task_scene_or_camera_placement():
    for word in ("camera_pose", "pixel_to_plane", "arm.project", 'points(name, frame', "table", "cube", "task notes",
                 "zed", "wrist_cam", "seen from"):
        assert word not in SYSTEM_PROMPT


def test_velocity_and_torque_come_from_the_motors():
    arm = make_arm({})
    with pytest.raises(ValueError, match="does not report joint velocity"):
        arm.velocity()
    arm.controller.obs |= {"a.vel": 1.23456, "a.torq": -0.5}
    assert arm.velocity() == {"a": 1.235}
    assert arm.torque() == {"a": -0.5}


def test_limits_list_the_joints_the_workspace_and_the_speed():
    arm = make_arm({})
    assert arm.limits() == {"joints": {"a": [-180.0, 180.0]}, "workspace": {}, "speed_deg_s": 45.0}


def test_show_takes_any_image_array():
    arm = make_arm({})
    depth = np.array([[0.5, 1.0], [np.nan, 1.5]], np.float32)
    assert arm.show(depth, label="depth") == "shown depth"
    assert arm.show(np.zeros((4, 6, 3), np.uint8), crop=[0, 0, 3, 2]) == "shown image [0, 0, 3, 2]"
    assert arm.show("zed_left") == "shown zed_left"
    shown, _ = arm.end_call()
    grey = shown[0]["image"]
    assert grey.shape == (2, 2, 3) and grey.dtype == np.uint8
    assert grey[0, 0, 0] == 0 and grey[1, 1, 0] == 255 and grey[1, 0, 0] == 0 and grey[0, 1, 0] == 128
    assert shown[1]["image"].shape == (2, 3, 3)
    assert [s["label"] for s in shown] == ["depth", "image [0, 0, 3, 2]", "zed_left"]
    assert np.array_equal(to_rgb(np.ones((2, 2), bool)), np.full((2, 2, 3), 255, np.uint8))
    assert to_rgb(np.zeros((2, 2, 4), np.uint8)).shape == (2, 2, 3)
    for bad in ("not a camera", np.zeros((2, 2, 2)), np.zeros(5), np.array([["a"]]), None):
        with pytest.raises(ValueError):
            arm.show(bad)
