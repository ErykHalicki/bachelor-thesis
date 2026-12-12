"""The camera geometry the agent harness hands the model: the simulated stereo pair's
calibration, and arm.camera_pose / project / pixel_to_plane / points(frame="base")."""

import numpy as np
import pytest

from thesis.envs.b601_genesis import _look_at
from thesis.experiments.agent.arm import Arm
from thesis.utils.stereo import Stereo

W, H, FOV, BASELINE = 672, 376, 54.2, 0.063
POS, LOOKAT = (0.8, -0.0315, 0.5), (0.2, -0.0315, 0.15)


class FakeChain:
    keys = ["a.pos"]

    def __init__(self, tool):
        self.tool = tool

    def limits(self):
        return np.array([[-180.0, 180.0]])

    def forward(self, q):
        return self.tool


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


def calibration(link=None, pose=None):
    f = (H / 2) / np.tan(np.radians(FOV) / 2)
    K = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1]])
    pose = _look_at(POS, LOOKAT, (0, 0, 1)) @ np.diag([1.0, -1.0, -1.0, 1.0]) if pose is None else pose
    return {"K": K, "pose": pose, "link": link}


def make_arm(calibrations, stereo=None, tool=np.eye(4)):
    image = np.zeros((H, W, 3), np.uint8)
    obs = {"a.pos": 0.0, "zed_left": image, "zed_right": image, "wrist_cam": image}
    return Arm(FakeController(obs), FakeChain(tool), {}, ["zed_left", "wrist_cam"], {}, stereo=stereo,
               calibration=calibrations)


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


def test_the_camera_looks_at_its_target_and_projection_inverts():
    arm = make_arm({"zed_left": calibration()})
    assert arm.calibrated_cameras() == ["zed_left"]
    u, v = arm.project("zed_left", LOOKAT)
    assert (u, v) == pytest.approx(((W - 1) / 2, (H - 1) / 2), abs=0.01)
    table = [0.3, 0.1, 0.0]
    u, v = arm.project("zed_left", table)
    assert arm.pixel_to_plane("zed_left", u, v) == pytest.approx(table, abs=1e-3)
    assert arm.pixel_to_plane("zed_left", *arm.project("zed_left", [0.3, 0.1, 0.04]), z=0.04) == pytest.approx(
        [0.3, 0.1, 0.04], abs=1e-3)
    assert arm.project("zed_left", [0.3, 0.2, 0.0])[0] > u, "+y is the image's right, where the right eye sits"
    with pytest.raises(ValueError, match="behind"):
        arm.project("zed_left", [2.0, 0.0, 1.0])


def test_points_in_the_base_frame():
    cal = calibration()
    T = cal["pose"]
    base = np.array([[[0.3, 0.1, 0.0], [0.25, -0.05, 0.04]]])
    cam = (base - T[:3, 3]) @ T[:3, :3]
    arm = make_arm({"zed_left": cal}, stereo={"zed_left": ("zed_right", FakeStereo(cam.astype(np.float32)))})
    assert arm.depth_cameras() == ["zed_left"]
    assert np.allclose(arm.points("zed_left"), cam, atol=1e-6)
    assert np.allclose(arm.points("zed_left", frame="base"), base, atol=1e-5)
    with pytest.raises(ValueError, match="frame"):
        arm.points("zed_left", frame="world")


def test_a_gripper_camera_moves_with_the_tool_and_an_uncalibrated_one_is_refused():
    tool = np.eye(4)
    tool[:3, 3] = [0.3, 0.0, 0.2]
    mount = _look_at((-0.1, 0.0, 0.07), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)) @ np.diag([1.0, -1.0, -1.0, 1.0])
    arm = make_arm({"wrist_cam": calibration(link="end_link", pose=mount)}, tool=tool)
    pose = np.array(arm.camera_pose("wrist_cam"))
    assert pose[:3, 3] == pytest.approx([0.2, 0.0, 0.27])
    assert arm.project("wrist_cam", [0.3, 0.0, 0.2]) == pytest.approx(((W - 1) / 2, (H - 1) / 2), abs=0.01)
    with pytest.raises(ValueError, match="not calibrated"):
        arm.camera_pose("zed_left")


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
