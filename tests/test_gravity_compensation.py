"""The gravity compensation session, driven against a stand-in follower.

The follower carries the arm's weight itself and owns the compliant gains
(set_compliant), so this script only decides when the arm floats. What is left to get
wrong is ordering: the arm has to hold again before anything ramps it home, because a
kp=0 joint ignores its goal entirely. The fake follower asserts that from the inside. The
torque is tested in test_b601_follower.py and test_gravity_model.py, set_compliant's
gains there too.
"""

import math
import threading

import numpy as np
import pytest
from omegaconf import OmegaConf

pytest.importorskip("lerobot")
pytest.importorskip("motorbridge")
gc = pytest.importorskip("thesis.scripts.b601.gravity_compensation")
gm = pytest.importorskip("lerobot.robots.rebot_b601_follower.gravity_model")

MOTOR_NAMES = list(gm.JOINT_NAMES) + ["gripper"]
# reaching out, so the shoulder and elbow torques are large enough that a sign
# or scaling error cannot hide in the noise
POSE_DEG = {"shoulder_lift": -40.0, "elbow_flex": -70.0}


class FakeFollower:
    """Stands in for RebotB601Follower, recording what the session asked of it
    and refusing the moves that would drop a real arm."""

    def __init__(self, config):
        self.config = config
        self.motor_names = MOTOR_NAMES
        self.is_connected = False
        self.pos_deg = {name: POSE_DEG.get(name, 0.0) for name in MOTOR_NAMES}
        self.compliant = False
        self.compliance: list[bool] = []
        self.goals: list[dict] = []
        self.homed = 0
        self.disconnects = 0
        self.actions = 0

    def connect(self):
        self.is_connected = True

    def get_observation(self):
        obs = {f"{name}.{field}": 0.0 for name in MOTOR_NAMES for field in ("vel", "torq")}
        return obs | {f"{name}.pos": self.pos_deg[name] for name in MOTOR_NAMES}

    def gravity_torques(self):
        q = np.radians([self.pos_deg[name] for name in gm.JOINT_NAMES])
        tau = dict(zip(gm.JOINT_NAMES, gm.gravity_torque(q), strict=True))
        return {name: tau.get(name, 0.0) for name in MOTOR_NAMES}

    def send_action(self, action):
        self.actions += 1
        self.goals.append(dict(action))
        return action

    def set_compliant(self, on):
        if on and not self.compliant:
            assert self.goals and self.goals[-1].keys() == {f"{n}.pos" for n in MOTOR_NAMES}, \
                "float only once a goal at the arm (gripper too) is being sent"
        if bool(on) != self.compliant:
            self.compliance.append(bool(on))
        self.compliant = bool(on)

    def go_home(self):
        assert not self.compliant, "homing a kp=0 joint does nothing"
        self.homed += 1

    def disconnect(self):
        assert not self.compliant, "disconnect homes; hold the arm again first"
        self.disconnects += 1
        self.is_connected = False


@pytest.fixture
def session(monkeypatch):
    """Run the undecorated gc.main() against a FakeFollower and return it, so the
    config is built here instead of through Hydra's CLI."""
    built: list[FakeFollower] = []

    def make(config):
        follower = FakeFollower(config)
        built.append(follower)
        return follower

    monkeypatch.setattr(gc, "RebotB601Follower", make)

    def run(
        stop_after: float = 0.4,
        lock_at: float | None = None,
        unlock_at: float | None = None,
        **overrides,
    ):
        """`lock_at`/`unlock_at` press those keys that many seconds in, as a user would."""
        timers = []

        def fake_listener(events):
            presses = [(lock_at, {"locked": True}), (unlock_at, {"locked": False}),
                       (stop_after or None, {"stop_recording": True})]
            for at, update in presses:
                if at is not None:
                    timers.append(threading.Timer(at, events.update, kwargs=update))
            for timer in timers:
                timer.start()
            return None

        monkeypatch.setattr(gc, "make_key_listener", fake_listener)
        cfg = OmegaConf.structured(gc.GravityCompConfig)
        cfg.follower_port = "/dev/fake"
        cfg.log_every = 0
        for key, value in overrides.items():
            setattr(cfg, key, value)
        try:
            gc.main.__wrapped__(cfg)
        finally:
            for timer in timers:
                timer.cancel()
        return built[-1]

    return run


def test_the_follower_compensates_with_its_own_trim_unless_overridden(session):
    """Unset knobs must not shadow the follower's own defaults, or the arm would
    behave differently here than it does while recording."""
    from lerobot.robots.rebot_b601_follower import RebotB601FollowerRobotConfig

    stock = RebotB601FollowerRobotConfig(port="/dev/null", id="x")
    follower = session(stop_after=0, dry_run=True)
    assert follower.config.gravity_compensation is True
    assert follower.config.control_mode == "mit", "feedforward exists only in MIT mode"
    for field in ("gravity_gain", "gravity_scale", "gravity_payload_kg", "gravity_max_torque",
                  "compliant_kp", "compliant_kd"):
        assert getattr(follower.config, field) == getattr(stock, field)


@pytest.mark.parametrize(
    "override, field, expected",
    [
        ({"gain": 0.9}, "gravity_gain", 0.9),
        ({"scale": {"elbow_flex": 1.2}}, "gravity_scale", {"elbow_flex": 1.2}),
        ({"payload_kg": 1.5}, "gravity_payload_kg", 1.5),
        ({"max_torque": 12.0}, "gravity_max_torque", 12.0),
        ({"kd": 0.5}, "compliant_kd", 0.5),
        ({"hold": True}, "compliant_kp", gc.GravityCompConfig.hold_kp),
        ({"hold": True}, "compliant_kd", gc.GravityCompConfig.hold_kd),
    ],
)
def test_overrides_reach_the_follower_config(session, override, field, expected):
    follower = session(stop_after=0, dry_run=True, **override)
    assert getattr(follower.config, field) == expected


def test_dry_run_never_touches_the_arm(session):
    follower = session(stop_after=0, dry_run=True)
    assert follower.homed == 0
    assert follower.compliance == [] and follower.actions == 0
    assert follower.config.return_home_on_disconnect is False
    assert follower.disconnects == 1


def test_it_floats_through_the_followers_compliant_mode_and_holds_on_the_way_out(session):
    follower = session()
    assert follower.compliance == [True, False] and follower.disconnects == 1


@pytest.mark.parametrize("kwargs, homed", [({}, 1), ({"home_on_start": False}, 0)])
def test_it_homes_before_floating_unless_told_not_to(session, kwargs, homed):
    assert session(**kwargs).homed == homed


def test_floating_goals_track_the_arm_gripper_included(session):
    # a kp=0 joint ignores the goal, but a stale goal is a lurch on locking or homing, and
    # a FORCE_POS gripper only follows the hand through its goal
    follower = session()
    assert follower.actions > 1
    assert follower.goals[-1] == {f"{n}.pos": follower.pos_deg[n] for n in MOTOR_NAMES}


@pytest.mark.parametrize(
    "kwargs, compliance",
    [
        ({"stop_after": 0.6, "lock_at": 0.3}, [True, False]),
        ({"stop_after": 0.9, "lock_at": 0.3, "unlock_at": 0.6}, [True, False, True, False]),
        ({"stop_after": 0.4, "start_locked": True}, []),
    ],
    ids=["lock", "lock_then_float", "start_locked_never_floats"],
)
def test_lock_and_float_switch_compliance_once_per_transition(session, kwargs, compliance):
    assert session(**kwargs).compliance == compliance


def test_runaway_velocity_stops_the_session(session, monkeypatch):
    real = gc.read_arm_state

    def fast(obs):
        pos, vel, torq = real(obs)
        vel[gm.JOINT_NAMES.index("elbow_flex")] = 1e4
        return pos, vel, torq

    monkeypatch.setattr(gc, "read_arm_state", fast)
    follower = session(stop_after=0, rate=50)
    assert follower.actions == 0 and not follower.compliant


SOFT_LIMITS = {
    "shoulder_pan": (-150.0, 150.0),
    "shoulder_lift": (-200.0, 1.0),
    "elbow_flex": (-200.0, 1.0),
    "wrist_flex": (-80.0, 90.0),
    "wrist_yaw": (-90.0, 90.0),
    "wrist_roll": (-90.0, 90.0),
}


def test_the_zero_pose_is_flagged_as_resting_on_its_stops():
    # shoulder_lift and elbow_flex both have zero at the top of their range and
    # gravity pushes both that way, so the stops carry them
    q = np.radians([1.169, -0.055, -0.339, -0.142, -0.863, -2.131])
    resting = gc.resting_on_stops(SOFT_LIMITS, q, gm.gravity_torque(q))
    assert resting == ["shoulder_lift", "elbow_flex"]


def test_a_mid_range_pose_is_not_flagged_even_with_gravity_reversed():
    q = np.radians([0.0, -45.0, -60.0, 0.0, 0.0, 0.0])
    assert gc.resting_on_stops(SOFT_LIMITS, q, gm.gravity_torque(q)) == []
    assert "elbow_flex" not in gc.resting_on_stops(SOFT_LIMITS, q, -gm.gravity_torque(q))


def test_unloaded_joints_are_never_called_stopped():
    q = np.radians([0.0, -45.0, -60.0, 0.0, 0.0, 90.0])
    assert "wrist_roll" not in gc.resting_on_stops(SOFT_LIMITS, q, gm.gravity_torque(q))


def test_read_arm_state_converts_degrees_to_radians():
    pos, vel, torq = gc.read_arm_state(FakeFollower(config=None).get_observation())
    expected = [math.radians(POSE_DEG.get(name, 0.0)) for name in gm.JOINT_NAMES]
    np.testing.assert_allclose(pos, expected)
    assert pos.shape == vel.shape == torq.shape == (gm.NUM_JOINTS,)
