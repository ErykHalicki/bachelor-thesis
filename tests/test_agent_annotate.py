"""arm.annotate: points, lines, boxes, masks and arm.segment() results drawn on a camera's frame,
and the effector overlay built from them out of the embodiment config."""

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

from thesis.experiments.agent.arm import Arm
from thesis.utils.kinematics import Chain, rpy_matrix

EFFECTOR = yaml.safe_load((Path(__file__).parents[1] / "configs/embodiment/b601.yaml").read_text())["effectors"]["arm"]
W, H, FOV = 672, 376, 54.2
D = np.array([-0.05, 0.01, 0.0, 0.0, 0.0])
GREY = 40


class Controller:
    fps = 30.0

    def __init__(self, obs):
        self.obs = obs

    def latest_observation(self):
        return self.obs, 0


def camera_pose():
    """Above and behind the base, looking forward and 45 degrees down."""
    forward = np.array([np.cos(np.radians(45)), 0.0, -np.sin(np.radians(45))])
    right = np.array([0.0, -1.0, 0.0])
    T = np.eye(4)
    T[:3, :3] = np.stack([right, np.cross(forward, right), forward], axis=1)
    T[:3, 3] = [-0.15, -0.12, 0.45]
    return T


def make_arm(effector=EFFECTOR, show_per_call=3):
    chain = Chain.from_config(effector)
    q = chain.inverse([0.3, 0.0, 0.15], rpy_matrix(0, np.pi / 2, 0), np.array([0, -60, -60, 30, 0, 0.0]))
    obs = {**dict(zip(chain.keys, map(float, q))), "gripper.pos": effector["gripper"]["open"],
           "zed_left": np.full((H, W, 3), GREY, np.uint8), "wrist_cam": np.full((H, W, 3), GREY, np.uint8)}
    f = (H / 2) / np.tan(np.radians(FOV) / 2)
    K = np.array([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1]])
    return Arm(Controller(obs), chain, effector, ["zed_left", "wrist_cam"],
               {"camera_poses": {"zed_left": camera_pose()}, "show_per_call": show_per_call},
               intrinsics={"zed_left": K, "wrist_cam": K}, distortion={"zed_left": D})


@pytest.fixture
def arm():
    return make_arm()


def at(image, uv):
    u, v = (int(round(c)) for c in uv)
    return tuple(int(c) for c in image[v, u])


def disc(cx, cy, r):
    v, u = np.mgrid[:H, :W]
    return (u - cx) ** 2 + (v - cy) ** 2 <= r * r


def test_points_lines_and_the_effector_land_where_project_puts_them(arm):
    T = arm.chain.forward(arm._joints())
    ee, along, across = T[:3, 3], T[:3, 0], T[:3, 1]
    cup, path = [0.32, 0.05, 0.03], [[0.25, -0.05, 0.05], [0.35, 0.05, 0.05]]
    out = arm.annotate("zed_left", points={"cup": cup}, lines={"path": path})
    assert set(out) == {"ee", "approach", "fingertips", "cup", "path"}
    proj = lambda xyz: arm.project("zed_left", np.asarray(xyz).tolist())
    np.testing.assert_allclose(out["cup"], proj(cup), atol=0.11)
    np.testing.assert_allclose(out["path"], proj(path), atol=0.11)
    np.testing.assert_allclose(out["ee"], proj(ee), atol=0.11)
    np.testing.assert_allclose(out["approach"], proj([ee, ee + 0.04 * along]), atol=0.11)
    np.testing.assert_allclose(out["fingertips"], proj([ee + 0.05 * across, ee - 0.05 * across]), atol=0.11)
    image, title = arm.shown[-1]["image"], arm.shown[-1]["label"]
    assert at(image, out["ee"]) == (255, 0, 255)
    assert at(image, out["cup"]) == (255, 140, 0)
    assert "ee magenta" in title and "cup" in title and "path" in title


def test_boxes_masks_and_segments_are_drawn_on_the_pixels(arm):
    box, mask = [100, 80, 200, 160], disc(400, 250, 30)
    seg = {"score": 0.91, "box": [500, 40, 600, 120], "mask": disc(550, 80, 25)}
    out = arm.annotate("zed_left", boxes={"bin": box}, masks={"cup": mask}, segments=[seg], effector=False)
    assert out == {}
    image, title = arm.shown[-1]["image"], arm.shown[-1]["label"]
    assert at(image, (400, 250)) != (GREY,) * 3
    assert at(image, (100, 120)) != (GREY,) * 3
    assert at(image, (150, 120)) == (GREY,) * 3
    assert at(image, (550, 80)) != (GREY,) * 3 and at(image, (500, 80)) != (GREY,) * 3
    assert "bin" in title and "cup" in title and "#0" in title


def test_a_mask_off_the_full_frame_is_refused(arm):
    with pytest.raises(ValueError, match="full frame, 672x376"):
        arm.annotate("zed_left", masks=[np.zeros((10, 10), bool)])
    with pytest.raises(ValueError, match="used twice"):
        arm.annotate("zed_left", points={"ee": [0.3, 0, 0.05]})


def test_pixel_items_work_on_an_uncalibrated_camera_and_3d_ones_do_not(arm):
    out = arm.annotate("wrist_cam", boxes=[[10, 10, 50, 50]], masks=[disc(300, 200, 20)], effector=False)
    assert out == {}
    for kw in ({}, {"points": [[0.3, 0.0, 0.05]], "effector": False}):
        with pytest.raises(ValueError, match="not calibrated"):
            arm.annotate("wrist_cam", **kw)


def test_behind_the_camera_or_off_the_image_comes_back_as_none(arm):
    out = arm.annotate("zed_left", points=[[0.3, 0.0, 0.05], [-1.0, 0.0, 0.45], [0.3, 3.0, 0.05]], effector=False)
    assert out["p0"] is not None and out["p1"] is None and out["p2"] is None
    assert arm.shown[-1]["label"].endswith("out of view: p1, p2")


def test_the_effector_overlay_comes_from_the_config():
    bare = copy.deepcopy(EFFECTOR)
    del bare["gripper"]["width_m"]
    bare["approach_axis"] = "-x"
    arm = make_arm(bare)
    out = arm.annotate("zed_left")
    assert set(out) == {"ee", "approach"}
    T = arm.chain.forward(arm._joints())
    back = arm.project("zed_left", (T[:3, 3] - 0.04 * T[:3, 0]).tolist())
    np.testing.assert_allclose(out["approach"][1], back, atol=0.11)
    bad = copy.deepcopy(EFFECTOR)
    bad["approach_axis"] = "w"
    with pytest.raises(ValueError, match="approach_axis"):
        make_arm(bad)


def test_it_counts_as_a_show(arm):
    arm.show("wrist_cam")
    arm.annotate("zed_left", label="check")
    assert arm.shown[-1]["label"] == "check"
    arm.annotate("zed_left")
    with pytest.raises(ValueError, match="show\\(\\) calls per execute_code call"):
        arm.annotate("zed_left")
