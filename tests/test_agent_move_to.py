"""arm.move_to on the B601's own chain: one motion through lift, transit, descent and approach legs."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from thesis.experiments.agent.arm import Arm
from thesis.utils.kinematics import Chain, rpy_matrix

EFFECTOR = yaml.safe_load((Path(__file__).parents[1] / "configs/embodiment/b601.yaml").read_text())["effectors"]["arm"]
DOWN = [0, 90, 0]


class Controller:
    fps = 30.0

    def __init__(self, keys, q):
        self.keys, self.q, self.played, self.calls = keys, dict(zip(keys, map(float, q))), [], 0

    def commanded(self):
        return dict(self.q)

    def execute(self, ticks):
        self.calls += 1
        self.played += ticks
        self.q = {k: ticks[-1][k] for k in self.keys}

    def latest_observation(self):
        return dict(self.q), 0


@pytest.fixture
def arm():
    chain = Chain.from_config(EFFECTOR)
    q0 = chain.inverse([0.3, 0.0, 0.15], rpy_matrix(0, np.pi / 2, 0), np.array([0, -60, -60, 30, 0, 0.0]))
    return Arm(Controller(chain.keys, q0), chain, EFFECTOR, [], {})


def pose(arm):
    T = arm.chain.forward(arm._joints())
    return T[:3, 3], T[:3, :3]


def path(arm):
    return np.array([arm.chain.forward([t[k] for k in arm.keys])[:3, 3] for t in arm.controller.played])


def test_it_reaches_the_pose_in_one_straight_motion(arm):
    p0, _ = pose(arm)
    arm.move_to({"xyz": [0.24, 0.06, 0.12], "rpy": DOWN})
    p1, r1 = pose(arm)
    np.testing.assert_allclose(p1, [0.24, 0.06, 0.12], atol=2e-3)
    np.testing.assert_allclose(r1, rpy_matrix(*np.radians(DOWN)), atol=1e-2)
    assert arm.controller.calls == 1
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    rel = path(arm) - p0
    off_line = rel - np.outer(rel @ d, d)
    assert np.linalg.norm(off_line, axis=1).max() < 3e-3


def test_leaving_out_rpy_keeps_the_orientation(arm):
    _, r0 = pose(arm)
    arm.move_to({"xyz": [0.28, -0.05, 0.13]})
    p1, r1 = pose(arm)
    np.testing.assert_allclose(p1, [0.28, -0.05, 0.13], atol=2e-3)
    np.testing.assert_allclose(r1, r0, atol=1e-2)


def test_the_approach_arrives_along_the_fingers(arm):
    goal = np.array([0.26, 0.04, 0.08])
    arm.move_to({"xyz": goal.tolist(), "rpy": DOWN}, approach=0.05)
    np.testing.assert_allclose(pose(arm)[0], goal, atol=2e-3)
    fingers = rpy_matrix(*np.radians(DOWN))[:, 0]
    p = path(arm)
    last = p[np.linalg.norm(p - goal, axis=1) < 0.05 - 2e-3]
    assert len(last) > 3
    rel = last - goal
    off_axis = rel - np.outer(rel @ fingers, fingers)
    assert np.linalg.norm(off_axis, axis=1).max() < 2e-3
    assert (rel @ fingers <= 1e-3).all(), "the approach comes from behind the fingertips"


def test_clearance_lifts_first_and_crosses_at_that_height(arm):
    p0, _ = pose(arm)
    arm.move_to({"xyz": [0.24, 0.1, 0.10], "rpy": DOWN}, clearance=0.18)
    p = path(arm)
    np.testing.assert_allclose(p[-1], [0.24, 0.1, 0.10], atol=2e-3)
    top = int(np.argmax(p[:, 2] > 0.18 - 2e-3))
    assert top > 0 and np.abs(p[:top, :2] - p0[:2]).max() < 2e-3, "the lift is straight up"
    crossing = p[np.abs(p[:, 2] - 0.18) < 2e-3]
    assert np.ptp(crossing[:, 1]) > 0.09, "the transit happens at the clearance height"
    after = p[np.flatnonzero(p[:, 2] > 0.18 - 2e-3)[-1]:]
    assert np.abs(after[:, :2] - [0.24, 0.1]).max() < 2e-3, "the descent is straight down"


def test_a_joint_transit_ends_at_the_pose_and_keeps_the_approach_straight(arm):
    goal = np.array([0.22, -0.08, 0.09])
    arm.move_to({"xyz": goal.tolist(), "rpy": DOWN}, path="joint", approach=0.04)
    np.testing.assert_allclose(pose(arm)[0], goal, atol=2e-3)
    assert arm.controller.calls == 1
    p = path(arm)
    last = p[np.linalg.norm(p - goal, axis=1) < 0.04 - 2e-3]
    assert np.abs(last[:, :2] - goal[:2]).max() < 2e-3


def test_an_unreachable_pose_raises_and_nothing_moves(arm):
    with pytest.raises(ValueError, match=r"the transit leg: point .* out of reach"):
        arm.move_to({"xyz": [0.26, 0.0, 0.32], "rpy": DOWN})
    with pytest.raises(ValueError, match=r"the transit's end is out of reach"):
        arm.move_to({"xyz": [0.26, 0.0, 0.32], "rpy": DOWN}, path="joint")
    with pytest.raises(ValueError, match=r"the lift leg: point .* out of reach"):
        arm.move_to({"xyz": [0.26, 0.0, 0.10], "rpy": DOWN}, clearance=0.6)
    with pytest.raises(ValueError, match="workspace"):
        arm.move_to({"xyz": [0.26, 0.0, -0.02], "rpy": DOWN})
    assert arm.controller.played == []


def test_bad_arguments_raise(arm):
    for kwargs, match in [({"path": "curve"}, "path"), ({"approach": -0.01}, "approach"),
                          ({"clearance": "high"}, "clearance")]:
        with pytest.raises(ValueError, match=match):
            arm.move_to({"xyz": [0.26, 0.0, 0.12]}, **kwargs)
    with pytest.raises(ValueError, match="pose"):
        arm.move_to([0.26, 0.0, 0.12])
    assert arm.controller.played == []


def test_a_lift_that_keeps_the_orientation_is_out_of_reach_and_free_rpy_makes_it(arm):
    arm.move_to({"xyz": [0.3, -0.2, 0.12], "rpy": DOWN})
    p, _ = pose(arm)
    target = {"xyz": [0.39, -0.28, 0.12], "rpy": [0, 77, -32]}
    if not arm.ik(target)["reached"]:
        pytest.skip("the B601 chain does not reach the far pose pointing down")
    arm.move_to(target)
    p, r = pose(arm)
    with pytest.raises(ValueError, match="out of reach"):
        arm.move_ee([0, 0, 0.25], frame="base")
    arm.move_ee([0, 0, 0.25], frame="base", free="rpy")
    p1, r1 = pose(arm)
    np.testing.assert_allclose(p1, p + [0, 0, 0.25], atol=3e-3)
    assert np.degrees(np.arccos(np.clip((np.trace(r.T @ r1) - 1) / 2, -1, 1))) > 3


def test_free_dimensions_are_left_out_and_the_rest_are_kept(arm):
    arm.move_to({"xyz": [0.25, 0.05, 0.2], "rpy": [0, 60, 0]}, free="yaw")
    p, r = pose(arm)
    np.testing.assert_allclose(p, [0.25, 0.05, 0.2], atol=2e-3)
    from thesis.utils.kinematics import matrix_rpy
    roll, pitch, _ = np.degrees(matrix_rpy(r))
    assert abs(roll) < 1.5 and abs(pitch - 60) < 1.5
    arm.move_to({"xyz": [0.0, 0.0, 0.15]}, free=["x", "y"])
    p2, r2 = pose(arm)
    assert abs(p2[2] - 0.15) < 2e-3
    np.testing.assert_allclose(r2, r, atol=2e-2)
    assert arm.ik({"xyz": [0.25, 0.0, 0.2]}, free="rpy")["reached"]


def test_free_names_are_checked(arm):
    for bad in ("height", ["x", "spin"], 3, ["xyz", "rpy"]):
        with pytest.raises(ValueError):
            arm.move_to({"xyz": [0.25, 0.0, 0.15]}, free=bad)


def test_a_pose_with_an_unknown_key_is_refused_even_with_free(arm):
    with pytest.raises(ValueError, match="pitch"):
        arm.ik({"xyz": [0.25, 0.0, 0.2], "pitch": 90}, free=["roll", "yaw"])
    with pytest.raises(ValueError, match="pitch"):
        arm.move_to({"xyz": [0.25, 0.0, 0.2], "pitch": 90}, free=["roll", "yaw"])
    assert arm.controller.calls == 0


def test_pitch_plus_90_points_the_fingers_down(arm):
    arm.move_to({"xyz": [0.25, 0.0, 0.15], "rpy": [0, 90, 0]}, free=["roll", "yaw"])
    np.testing.assert_allclose(arm.fk()["approach"], [0, 0, -1], atol=0.02)


def keepout_arm(boxes):
    chain = Chain.from_config(EFFECTOR)
    q0 = chain.inverse([0.3, 0.0, 0.15], rpy_matrix(0, np.pi / 2, 0), np.array([0, -60, -60, 30, 0, 0.0]))
    return Arm(Controller(chain.keys, q0), chain, EFFECTOR, [], {"keepout": boxes})


MOUNT = {"name": "camera mount", "x": [0.20, 0.30], "y": [-0.25, -0.15], "z": [-0.05, 0.60]}


def test_ik_into_a_no_go_box_raises_naming_it_and_nothing_moves():
    arm = keepout_arm([MOUNT])
    with pytest.raises(ValueError, match="no-go zone 'camera mount'"):
        arm.ik({"xyz": [0.25, -0.2, 0.1], "rpy": DOWN})
    with pytest.raises(ValueError, match="camera mount"):
        arm.move_to({"xyz": [0.25, -0.2, 0.1], "rpy": DOWN})
    assert arm.controller.calls == 0
    assert arm.ik({"xyz": [0.25, 0.1, 0.1], "rpy": DOWN})["reached"]
    assert "keepout" not in arm.limits()


def test_a_path_through_a_no_go_box_is_refused_before_moving():
    arm = keepout_arm([{"name": "post", "x": [0.24, 0.30], "y": [-0.12, -0.06], "z": [-0.05, 0.60]}])
    arm.move_to({"xyz": [0.2, 0.15, 0.15], "rpy": DOWN})
    calls = arm.controller.calls
    with pytest.raises(ValueError, match="'post'"):
        arm.move_to({"xyz": [0.35, -0.25, 0.15], "rpy": DOWN})
    assert arm.controller.calls == calls


def test_the_arm_body_counts_not_only_the_fingertips():
    arm = keepout_arm([])
    q = arm.ik({"xyz": [0.3, 0.0, 0.05], "rpy": DOWN})["q"]
    elbow = arm.chain.frame_points(q)[len(arm.chain.frame_points(q)) // 2]
    box = {"name": "around the elbow", "x": [elbow[0] - 0.01, elbow[0] + 0.01],
           "y": [elbow[1] - 0.01, elbow[1] + 0.01], "z": [elbow[2] - 0.01, elbow[2] + 0.01]}
    arm = keepout_arm([box])
    with pytest.raises(ValueError, match="the arm would enter"):
        arm.ik({"xyz": [0.3, 0.0, 0.05], "rpy": DOWN}, seed=q)


def test_keepout_boxes_are_checked_when_read():
    with pytest.raises(ValueError, match="min must be below"):
        keepout_arm([{"name": "bad", "x": [0.3, 0.2], "y": [0, 1], "z": [0, 1]}])


def test_an_unreachable_grasp_is_reached_turned_about_the_fingers(arm):
    goal, asked = [0.298, -0.101, 0.12], rpy_matrix(*np.radians([0, 90, 161.3]))
    arm.move_to({"xyz": goal, "rpy": [0, 90, 161.3]})
    p1, r1 = pose(arm)
    np.testing.assert_allclose(p1, goal, atol=2e-3)
    np.testing.assert_allclose(r1[:, 0], asked[:, 0], atol=2e-2)
    np.testing.assert_allclose(r1[:, 1], -asked[:, 1], atol=2e-2)
    assert abs(arm._joints()[5]) <= 90.0 + 1e-6


def test_ik_says_when_it_flipped(arm):
    turned = arm.ik({"xyz": [0.298, -0.101, 0.12], "rpy": [0, 90, 161.3]})
    plain = arm.ik({"xyz": [0.298, -0.101, 0.12], "rpy": [0, 90, -18.7]})
    assert turned["reached"] and turned["flipped"]
    assert plain["reached"] and not plain["flipped"]


def test_rounding_never_pushes_a_joint_past_its_limit(arm):
    lo, hi = arm.limits_deg.T
    q = arm._round(np.array([lo[0], hi[1], lo[2], lo[3] - 1e-9, hi[4], lo[5]]))
    assert np.all(q >= lo) and np.all(q <= hi)
    arm._check_limits(q, 0)


def wrist_arm():
    from thesis.experiments.agent.arm import mount_pose
    spec = yaml.safe_load((Path(__file__).parents[1] / "configs/embodiment/b601_zed_and_wrist.yaml").read_text())
    cam = spec["effectors"]["arm"]["cameras"]["wrist_cam"]
    chain = Chain.from_config(EFFECTOR)
    q0 = chain.inverse([0.3, 0.0, 0.15], rpy_matrix(0, np.pi / 2, 0), np.array([0, -60, -60, 30, 0, 0.0]))
    f = 180 / np.tan(np.radians(cam["fov"]) / 2)
    K = np.array([[f, 0, 319.5], [0, f, 179.5], [0, 0, 1.0]])
    return Arm(Controller(chain.keys, q0), chain, EFFECTOR, ["wrist_cam"], {}, intrinsics={"wrist_cam": K},
               mounts={"wrist_cam": mount_pose(cam["pos"], cam["lookat"], cam["up"])})


def test_a_gripper_camera_maps_pixels_to_the_base_frame_as_the_gripper_moves():
    arm = wrist_arm()
    assert arm.calibrated_cameras() == ["wrist_cam"]
    for target in ({"xyz": [0.3, 0.0, 0.15], "rpy": DOWN}, {"xyz": [0.25, -0.1, 0.12], "rpy": [0, 90, 40]}):
        arm.move_to(target)
        T = np.array(arm.camera_pose("wrist_cam"))
        ahead = T[:3, 3] + 0.12 * T[:3, 2]
        np.testing.assert_allclose(arm.project("wrist_cam", ahead.tolist()), [319.5, 179.5], atol=0.5)
        on_table = arm.pixel_to_plane("wrist_cam", 400, 250, 0.0)
        np.testing.assert_allclose(arm.project("wrist_cam", on_table), [400, 250], atol=0.5)
        ee = arm.state()["end_effector"]
        closing, approach = np.array(ee["closing"]), np.array(ee["approach"])
        right = arm.project("wrist_cam", (ahead - 0.02 * closing).tolist())
        up = arm.project("wrist_cam", (ahead + 0.02 * np.cross(approach, closing)).tolist())
        assert right[0] > 330 and abs(right[1] - 179.5) < 3, "image right is minus closing"
        assert up[1] < 170 and abs(up[0] - 319.5) < 3, "image up is approach x closing"
