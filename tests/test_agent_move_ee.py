"""arm.move_ee on the B601's own chain: a straight step in the gripper's frame or the base frame."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from thesis.experiments.agent.arm import Arm
from thesis.utils.kinematics import Chain, rpy_matrix

EFFECTOR = yaml.safe_load((Path(__file__).parents[1] / "configs/embodiment/b601.yaml").read_text())["effectors"]["arm"]


class Controller:
    fps = 30.0

    def __init__(self, keys, q):
        self.keys, self.q, self.played = keys, dict(zip(keys, map(float, q))), []

    def commanded(self):
        return dict(self.q)

    def execute(self, ticks):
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


def test_a_gripper_frame_step_follows_the_fingers(arm):
    p0, r0 = pose(arm)
    arm.move_ee([0.03, 0, 0])
    p1, r1 = pose(arm)
    np.testing.assert_allclose(p1 - p0, [0, 0, -0.03], atol=1e-3)
    np.testing.assert_allclose(r1, r0, atol=1e-3)
    arm.move_ee([0, 0, 0.02])
    np.testing.assert_allclose(pose(arm)[0] - p1, [0.02, 0, 0], atol=1e-3)


def test_a_base_frame_step_and_turn(arm):
    p0, r0 = pose(arm)
    arm.move_ee([0, 0.02, 0], drpy=[0, 0, 10], frame="base")
    p1, r1 = pose(arm)
    np.testing.assert_allclose(p1 - p0, [0, 0.02, 0], atol=1e-3)
    np.testing.assert_allclose(r1, rpy_matrix(0, 0, np.radians(10)) @ r0, atol=1e-3)


def test_the_step_is_a_straight_line(arm):
    p0, _ = pose(arm)
    arm.move_ee([0, 0.04, 0], frame="base")
    path = np.array([arm.chain.forward([t[k] for k in arm.keys])[:3, 3] for t in arm.controller.played])
    assert np.abs(path[:, [0, 2]] - p0[[0, 2]]).max() < 2e-3


def test_a_step_out_of_the_workspace_raises_and_nothing_moves(arm):
    with pytest.raises(ValueError, match="workspace"):
        arm.move_ee([0.2, 0, 0])
    assert arm.controller.played == []
    with pytest.raises(ValueError, match="frame"):
        arm.move_ee([0, 0, 0.01], frame="camera")


def test_ik_gives_the_closest_pose_and_what_stops_it(arm):
    down = [0, 90, 0]
    near = arm.ik({"xyz": [0.26, 0.0, 0.15], "rpy": down})
    assert near["reached"] and near["residual_m"] < 1e-3 and near["at_limit"] == []
    high = arm.ik({"xyz": [0.26, 0.0, 0.32], "rpy": down})
    assert not high["reached"] and high["residual_deg"] > arm.ik_tol_deg and "wrist_flex" in high["at_limit"]


def test_a_pose_within_the_tolerance_counts_as_reached(arm):
    edge = arm.ik({"xyz": [0.26, 0.0, 0.27], "rpy": [0, 90, 0]})
    assert edge["reached"] and 0.01 < edge["residual_m"] <= arm.ik_tol_m, "off at the wrist's limit but within tolerance still counts"
    assert not arm.ik({"xyz": [0.26, 0.0, 0.29], "rpy": [0, 90, 0]}, seed=edge["q"])["reached"]


def test_tol_overrides_the_default_for_one_call(arm):
    pose = {"xyz": [0.26, 0.0, 0.24], "rpy": [0, 90, 0]}
    assert arm.ik(pose)["reached"]
    tight = arm.ik(pose, tol=[0.005, 1])
    assert not tight["reached"]
    # the solver trades position for orientation at the tolerances' ratio: a loose angle buys position
    loose_angle = arm.ik({"xyz": [0.26, 0.0, 0.27], "rpy": [0, 90, 0]}, tol=[None, 20])
    assert loose_angle["reached"] and loose_angle["residual_m"] < 0.01 and loose_angle["residual_deg"] > 5
    with pytest.raises(ValueError, match=r"tolerance 0\.5 cm and 1\.0 deg; tol="):
        arm.move_to(pose, tol=[0.005, 1])
    assert arm.controller.played == []
    arm.move_to(pose)
    assert arm.controller.played


@pytest.mark.parametrize("tol", [[0.01], "x", [0, 5], [0.01, -1]])
def test_a_bad_tol_is_refused(arm, tol):
    with pytest.raises(ValueError, match="tol must be"):
        arm.ik({"xyz": [0.26, 0.0, 0.15], "rpy": [0, 90, 0]}, tol=tol)


@pytest.mark.parametrize("free", [None, "yaw"])
def test_a_far_miss_from_a_bad_seed_reports_the_true_closest_pose(arm, free):
    """Fingers down over a cup 0.49 m out, seeded from the arm stretched forward: the target is
    just out of reach (wrist_flex at its limit), not 30 cm away with the base turned round."""
    forward = arm.chain.closest([0.2586, -0.0012, 0.2128], rpy_matrix(0, 0, 0), np.zeros(6))[0]
    far = arm.ik({"xyz": [0.4373, -0.2304, 0.1184], "rpy": [0, 90, 0]}, seed=forward.tolist(), free=free,
                 tol=[0.005, 1])
    assert not far["reached"] and far["residual_m"] < 0.02 and far["residual_deg"] < 10
    assert "wrist_flex" in far["at_limit"]


def test_an_out_of_reach_step_names_the_joint_at_its_limit_and_does_not_move(arm):
    with pytest.raises(ValueError, match=r"out of reach: .* cm and .* deg off, with wrist_flex at its limit"):
        arm.move_ee([0, 0, 0.13], frame="base")
    assert arm.controller.played == []


def test_a_reported_pose_says_where_the_fingers_point(arm):
    ee = arm.state()["end_effector"]
    np.testing.assert_allclose(ee["approach"], [0, 0, -1], atol=1e-3)
    assert set(ee) == {"xyz", "rpy", "approach", "closing"}
    assert abs(np.dot(ee["approach"], ee["closing"])) < 1e-2 and abs(np.linalg.norm(ee["closing"]) - 1) < 1e-2

