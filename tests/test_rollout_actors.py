"""The rollout session's actors and the environment contract, without hardware: a fake
follower, a fake simulated robot with privileged state, and a fake leader arm."""

import types

import numpy as np
import pytest
from omegaconf import OmegaConf

pytest.importorskip("lerobot")

from thesis.experiments.eval import build_eval  # noqa: E402
from thesis.utils.spec import check_requirements  # noqa: E402


class FakeFollower:
    """A real robot's surface: sensors, no privileged state, homes on request."""

    name = "fake_follower"
    id = "fake"
    observation_features = {"j1.pos": float, "j2.pos": float, "cam": (64, 64, 3)}
    action_features = {"j1.pos": float, "j2.pos": float}

    def __init__(self):
        self.config = types.SimpleNamespace(control_mode="mit", cameras={})
        self.sent, self.connected, self.homed = [], False, 0

    @property
    def is_connected(self):
        return self.connected

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.connected = False

    def go_home(self):
        self.homed += 1

    def get_observation(self):
        return {"j1.pos": 1.0, "j2.pos": 2.0, "cam": np.zeros((64, 64, 3), dtype=np.uint8)}

    def send_action(self, action):
        self.sent.append(action)
        return action


class FakeSim(FakeFollower):
    """A simulator's surface: privileged state, its own resets, its own success check."""

    name = "fake_sim"
    privileged_features = {"privileged.cube_pose": {"dtype": "float32", "shape": (7,), "names": None}}
    privileged_capabilities = {"privileged.reset_scene", "privileged.task_success"}

    def privileged_observation(self):
        return {"privileged.cube_pose": np.arange(7, dtype=np.float32)}

    def task_success(self):
        return True


class FakeExpert:
    """A scripted expert reading privileged state, done after `steps` steps."""

    requires = {"observation.state", "privileged.cube_pose"}

    def __init__(self, obs_features, action_names, fps, steps=3):
        self.action_names, self.steps, self.seen = list(action_names), steps, []

    def reset(self, hold_action=None):
        self.t, self.done = 0, False

    def step(self, frame):
        self.seen.append(frame["privileged.cube_pose"])
        self.t += 1
        self.done = self.t >= self.steps
        return np.zeros(len(self.action_names), dtype=np.float32)

    def close(self):
        pass


class FakeLeader:
    """The leader arm: always at home."""

    name = "fake_leader"
    id = "leader"
    action_features = {"j1.pos": float, "j2.pos": float}

    def __init__(self):
        self.config = types.SimpleNamespace(port="/dev/null")
        self.connected, self.reads = False, 0

    @property
    def is_connected(self):
        return self.connected

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.connected = False

    def get_action(self):
        self.reads += 1
        return {"j1.pos": 0.5, "j2.pos": -0.5}


def _cfg(**over):
    return OmegaConf.create({
        "backend": "lerobot", "robot": {"type": "fake"}, "episodes": 2, "fps": 200,
        "max_episode_steps": 6, "record_dataset": False,
        "stream_cameras": False, "stream_metrics": False, "stream_latency": False, **over,
    })


def _events():
    return {"exit_early": False, "rerecord_episode": False, "stop_recording": False}


def run_session(cfg, robot, monkeypatch, answers=(), events=None, leader=None):
    """The session with the robot, keyboard and prompts replaced; `prompt` fails the test
    if the session asks more than `answers` holds."""
    events = events if events is not None else _events()
    ev = build_eval(cfg)
    monkeypatch.setattr(ev, "_make_robot", lambda: robot)
    monkeypatch.setattr("lerobot.utils.keyboard_input.init_keyboard_listener", lambda: (None, events))
    answers = iter(answers)

    def prompt(text):
        try:
            return next(answers)
        except StopIteration:
            raise AssertionError(f"unexpected prompt: {text}") from None

    monkeypatch.setattr("thesis.experiments.eval.lerobot.prompt", prompt)
    monkeypatch.setattr("thesis.utils.session.prompt", prompt)
    if leader is not None:
        from thesis.envs import teleop

        real_init = teleop.TeleopActor.__init__
        monkeypatch.setattr(teleop.TeleopActor, "__init__",
                            lambda self, spec, names, teleop=None: real_init(self, spec, names, teleop=leader))
    return ev, ev.run(None)


def test_check_requirements_names_what_is_missing_and_why():
    check_requirements({"observation.state"}, {"observation.state", "privileged.x"})
    with pytest.raises(ValueError, match=r"privileged\.cube_pose.*privileged simulator state"):
        check_requirements({"observation.state", "privileged.cube_pose"}, {"observation.state"},
                           actor="the expert", env="the real arm")


@pytest.fixture
def fake_expert(monkeypatch):
    from thesis.envs import scripted

    monkeypatch.setitem(scripted.SCRIPTED, "fake_expert", FakeExpert)


def test_a_privileged_expert_is_refused_on_a_real_robot(monkeypatch, fake_expert):
    robot = FakeFollower()
    with pytest.raises(ValueError, match="privileged.cube_pose"):
        run_session(_cfg(actor={"type": "scripted", "name": "fake_expert"}), robot, monkeypatch)
    assert robot.sent == []


def test_env_success_is_refused_on_a_robot_that_cannot_judge_it(monkeypatch):
    with pytest.raises(ValueError, match="privileged.task_success"):
        run_session(_cfg(actor={"type": "teleop", "teleop": {}}, success="env"), FakeFollower(), monkeypatch,
                    leader=FakeLeader())


def test_a_privileged_expert_runs_unattended_in_a_simulator(monkeypatch, fake_expert):
    robot = FakeSim()
    _, result = run_session(_cfg(actor={"type": "scripted", "name": "fake_expert", "steps": 3}, success="env"),
                            robot, monkeypatch)
    # no prompt was answered: the sim reset itself and judged success, the expert ended each episode
    assert result.metrics == {"success_rate": 100.0, "episodes": 2, "mean_episode_steps": 3.0}
    assert len(robot.sent) == 6


def test_a_simulator_records_its_verdicts_in_lerobots_own_columns(tmp_path, monkeypatch, fake_expert):
    """next.success on each episode's last frame (next.done), the sim's per-frame judgement
    in next.reward, failures kept: what agent_transcripts.episode_outcomes reads back."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from thesis.datasets.agent_transcripts import episode_outcomes

    class Judged(FakeSim):
        """Solved only from the second episode's third action on."""

        def task_success(self):
            return len(self.sent) >= 6

    root = tmp_path / "me" / "sim"
    cfg = _cfg(actor={"type": "scripted", "name": "fake_expert", "steps": 3}, success="env",
               record_dataset=True, record_failures=True, repo_id="me/sim", record_root=str(root),
               push_to_hub="never", record_vcodec="h264")
    run_session(cfg, Judged(), monkeypatch)
    ds = LeRobotDataset("me/sim", root=root)
    assert ds.num_episodes == 2
    assert episode_outcomes(root) == {0: False, 1: True}
    t = ds.hf_dataset.with_format(None)
    assert [float(np.ravel(r)[0]) for r in t["next.reward"]] == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert [bool(np.ravel(d)[0]) for d in t["next.done"]] == [False, False, True, False, False, True]


def test_the_real_follower_provides_no_privileged_state():
    pytest.importorskip("motorbridge")
    from lerobot.robots.rebot_b601_follower import RebotB601Follower, RebotB601FollowerRobotConfig

    from thesis.envs.robots import provides
    from thesis.envs.scripted import B601PickPlace

    robot = RebotB601Follower(RebotB601FollowerRobotConfig(port="/dev/null", id="follower"))
    assert not any(k.startswith("privileged.") for k in provides(robot))
    with pytest.raises(ValueError, match="privileged"):
        check_requirements(B601PickPlace.requires, provides(robot))


def test_teleop_records_a_named_dataset_across_sessions(tmp_path, monkeypatch):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = tmp_path / "me" / "demos"
    cfg = _cfg(actor={"type": "teleop", "teleop": {}}, success="none", record_dataset=True,
               repo_id="me/demos", record_root=str(root), episodes=2, control_fps=400,
               task_picker=True, push_to_hub="never", record_vcodec="h264")
    leader = FakeLeader()
    events = _events()
    robot = FakeFollower()

    # the operator's reset phase runs until [n]: end it after a few leader reads
    real_step = None

    def reset_ender(self, frame=None):
        if frame is None:
            events["exit_early"] = True
        return real_step(self, frame)

    from thesis.envs import teleop

    real_step = teleop.TeleopActor.step
    monkeypatch.setattr(teleop.TeleopActor, "step", reset_ender)
    # first session: a task typed for episode 1, kept for episode 2
    run_session(cfg, robot, monkeypatch, answers=["stack the red cube", ""], events=events, leader=leader)
    ds = LeRobotDataset("me/demos", root=root)
    assert ds.num_episodes == 2 and ds.num_frames == 12
    # control at twice the recording rate: two commands per recorded frame
    assert len(robot.sent) >= 24
    assert robot.homed >= 2 and not leader.connected

    # a later session resumes it to 3 episodes with a second task
    cfg.episodes = 3
    run_session(cfg, FakeFollower(), monkeypatch, answers=["sort the blocks"], events=_events(),
                leader=FakeLeader())
    ds = LeRobotDataset("me/demos", root=root)
    assert ds.num_episodes == 3
    assert set(ds.meta.tasks.index) == {"stack the red cube", "sort the blocks"}
    assert ds.meta.robot_config["robot"]["type"] == "fake_follower"


def test_a_safe_push_takes_a_plain_yes(monkeypatch):
    from thesis.datasets import hub

    ev = build_eval(_cfg(push_to_hub="ask"))
    pushed = []
    recorder = types.SimpleNamespace(num_episodes=3, root="/tmp/x", push_to_hub=lambda private: pushed.append(private))
    monkeypatch.setattr(hub, "compare_with_hub", lambda ds, repo: hub.HubComparison(hub.HUB_BEHIND, 3, remote_episodes=2))
    monkeypatch.setattr("thesis.experiments.eval.lerobot.confirm", lambda text: True)
    monkeypatch.setattr("thesis.experiments.eval.lerobot.confirm_phrase",
                        lambda *a: (_ for _ in ()).throw(AssertionError("asked for the typed confirmation")))
    ev._pending_push = (recorder, "me/demos", 1)
    ev.offer_push()
    assert pushed == [False]


def test_an_unsafe_push_takes_the_typed_confirmation(monkeypatch):
    from thesis.datasets import hub

    ev = build_eval(_cfg(push_to_hub="ask"))
    pushed = []
    recorder = types.SimpleNamespace(num_episodes=3, root="/tmp/x", push_to_hub=lambda private: pushed.append(private))
    monkeypatch.setattr(hub, "compare_with_hub", lambda ds, repo: hub.HubComparison(hub.HUB_AHEAD, 3, remote_episodes=5))
    monkeypatch.setattr("thesis.experiments.eval.lerobot.confirm",
                        lambda text: (_ for _ in ()).throw(AssertionError("a plain yes for an unsafe push")))
    monkeypatch.setattr("thesis.experiments.eval.lerobot.confirm_phrase", lambda *a: False)
    ev._pending_push = (recorder, "me/demos", 1)
    ev.offer_push()
    assert pushed == []


def test_control_above_the_recording_rate_is_for_teleoperation_only(monkeypatch, fake_expert):
    with pytest.raises(ValueError, match="teleoperation"):
        run_session(_cfg(actor={"type": "scripted", "name": "fake_expert"}, control_fps=400), FakeSim(), monkeypatch)


def test_the_shipped_record_config_runs_end_to_end(tmp_path, monkeypatch):
    """run=b601_record as shipped (untimed episodes, 60 Hz control over 30 fps frames, a
    task picker, operator resets) against a fake follower and leader, with the operator's
    [n] pressed after a fixed number of leader reads."""
    from hydra import compose, initialize_config_dir

    from thesis.envs import teleop

    config_dir = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "configs")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(config_name="base", overrides=[
            "run=b601_record", "eval.repo_id=me/shipped", f"eval.record_root={tmp_path / 'ds'}",
            "eval.episodes=2", "eval.push_to_hub=never",
            "eval.stream_cameras=false", "eval.stream_metrics=false",
        ])
    ev_cfg = cfg.eval
    assert ev_cfg.actor.type == "teleop" and ev_cfg.max_episode_steps is None
    assert ev_cfg.control_fps == 2 * ev_cfg.fps

    events = _events()
    reads = {"n": 0}
    real_step = teleop.TeleopActor.step

    def operator(self, frame=None):
        reads["n"] += 1
        if reads["n"] % 20 == 0:
            events["exit_early"] = True
        return real_step(self, frame)

    monkeypatch.setattr(teleop.TeleopActor, "step", operator)
    robot = FakeFollower()
    ev, result = run_session(ev_cfg, robot, monkeypatch, answers=["pour the water", ""], events=events,
                             leader=FakeLeader())
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("me/shipped", root=tmp_path / "ds")
    assert ds.num_episodes == 2 and ds.fps == 30
    # 20 leader reads per episode at twice the recording rate: 10 recorded frames each
    assert ds.num_frames == 20
    assert list(ds.meta.tasks.index) == ["pour the water"]
    assert result.metrics["episodes"] == 2
