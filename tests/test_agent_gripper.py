"""arm.set_gripper's force and arm.state()'s holding, against a fake control thread and robot."""

from types import SimpleNamespace

import numpy as np
import pytest

from thesis.experiments.agent.arm import Arm

EFFECTOR = {"gripper": {"key": "gripper.pos", "closed": 0.0, "open": -270.0}}


class Robot:
    def __init__(self, ratio=0.07):
        self.ratio = ratio

    def gripper_torque_ratio(self):
        return self.ratio

    def set_gripper_torque_ratio(self, ratio):
        self.ratio = ratio


class Controller:
    """Commands land at once; `measured` is where the gripper stops instead, if set."""
    fps = 30.0

    def __init__(self, robot):
        self.robot, self.target, self.measured, self.vel = robot, {"a.pos": 0.0, "gripper.pos": 0.0}, None, 0.0

    def commanded(self):
        return dict(self.target)

    def execute(self, ticks):
        self.target = dict(ticks[-1])

    def latest_observation(self):
        gripper = self.target["gripper.pos"] if self.measured is None else self.measured
        return {"a.pos": 0.0, "gripper.pos": gripper, "gripper.vel": self.vel}, 0

    def call(self, fn):
        return fn(self.robot)


def make_arm(robot=None, **opts):
    chain = SimpleNamespace(keys=["a.pos"], limits=lambda: np.array([[-180.0, 180.0]]),
                            forward=lambda q: np.eye(4))
    return Arm(Controller(robot if robot is not None else Robot()), chain, EFFECTOR, [], opts)


def test_force_is_a_share_of_the_max_ratio_and_none_keeps_it():
    arm = make_arm(gripper_max_torque_ratio=0.14)
    robot = arm.controller.robot
    arm.set_gripper(0.0, force=1.0)
    assert robot.ratio == pytest.approx(0.14)
    arm.set_gripper(1.0, force=0.25)
    assert robot.ratio == pytest.approx(0.035)
    arm.set_gripper(0.5)
    assert robot.ratio == pytest.approx(0.035)
    for bad in (1.5, -0.1, True, "hard"):
        with pytest.raises(ValueError, match="force"):
            arm.set_gripper(0.5, force=bad)


def test_each_episode_starts_at_the_robots_own_force():
    arm = make_arm()
    robot = arm.controller.robot
    arm.begin_episode()
    assert robot.ratio == pytest.approx(0.07)
    arm.set_gripper(0.0, force=1.0)
    arm.set_gripper(0.0, force=0.1)
    arm.begin_episode()
    assert robot.ratio == pytest.approx(0.07)


def test_a_robot_without_a_force_setting_refuses_force_but_still_grips():
    arm = make_arm(robot=SimpleNamespace())
    with pytest.raises(ValueError, match="no force setting"):
        arm.set_gripper(0.0, force=0.5)
    assert arm.set_gripper(0.0)["gripper"] == 0.0
    arm.begin_episode()


def test_holding_when_the_fingers_stop_short_of_where_they_were_told():
    arm = make_arm()
    assert arm.set_gripper(1.0)["holding"] is False
    assert arm.set_gripper(0.0)["holding"] is False
    arm.controller.measured = -0.4 * 270.0
    state = arm.set_gripper(0.0)
    assert state["holding"] is True and state["gripper"] == pytest.approx(0.4)
    arm.controller.measured = -0.02 * 270.0
    assert arm.state()["holding"] is False


def test_a_gripper_still_closing_is_not_yet_holding():
    arm = make_arm()
    arm.set_gripper(0.0)
    arm.controller.measured, arm.controller.vel = -0.4 * 270.0, 90.0
    assert arm.state()["holding"] is False


def test_an_arm_without_a_gripper_reports_no_holding():
    chain = SimpleNamespace(keys=["a.pos"], limits=lambda: np.array([[-180.0, 180.0]]), forward=lambda q: np.eye(4))
    arm = Arm(Controller(Robot()), chain, {}, [], {})
    assert arm.state()["holding"] is None


def test_the_max_ratio_must_be_a_share():
    with pytest.raises(ValueError, match="gripper_max_torque_ratio"):
        make_arm(gripper_max_torque_ratio=0.0)


class Slowing(Controller):
    """The gripper keeps moving for `moving` ticks after its ramp, then stops."""

    def __init__(self, robot, moving):
        super().__init__(robot)
        self.moving, self.ticks = moving, 0

    def execute(self, ticks):
        super().execute(ticks)
        self.ticks += 1
        self.vel = 40.0 if self.ticks <= self.moving else 0.0


def test_set_gripper_waits_for_the_gripper_to_stop_and_no_longer_than_its_cap():
    arm = make_arm(gripper_wait_s=1.0)
    arm.controller = Slowing(Robot(), moving=5)
    arm.set_gripper(0.0)
    assert arm.controller.ticks == 5 + 3
    arm.controller = Slowing(Robot(), moving=1000)
    arm.set_gripper(1.0)
    assert arm.controller.ticks == 1 + 30
