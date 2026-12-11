"""Remote teleoperators and robots and the digital twin over loopback, without hardware."""

import json
import socket
import threading
import time
import types

import numpy as np
import pytest

pytest.importorskip("lerobot")

from thesis.envs import twin as twin_mod  # noqa: E402
from thesis.envs.remote import RemoteRobot, RemoteRobotConfig  # noqa: E402
from thesis.envs.robots import provides  # noqa: E402
from thesis.envs.teleop import TeleopActor, decode_teleop_config  # noqa: E402
from thesis.utils import wire  # noqa: E402

KINDS = {"robot": "thesis.envs.remote:RobotSession", "teleop": "thesis.envs.remote:TeleopSession"}


class Leader:
    name = "fake_leader"
    action_features = {"j1.pos": float, "j2.pos": float}
    feedback_features = {}

    def __init__(self):
        self.is_connected, self.frozen, self.x = False, False, 0.0

    def connect(self):
        self.is_connected = True

    def disconnect(self):
        self.is_connected = False

    def get_action(self):
        if self.frozen:
            raise TimeoutError("bus read timed out")
        self.x += 1.0
        return {"j1.pos": self.x, "j2.pos": -0.5}


class Arm:
    name = "fake_arm"
    observation_features = {"j1.pos": float, "j2.pos": float, "cam": (8, 8, 3)}
    action_features = {"j1.pos": float, "j2.pos": float}
    privileged_features = {"privileged.cube_pose": {"dtype": "float32", "shape": (7,), "names": None}}
    privileged_capabilities = {"privileged.task_success"}

    def __init__(self):
        self.is_connected, self.q, self.homed, self.broken = False, {"j1.pos": 0.0, "j2.pos": 0.0}, 0, False

    def connect(self, calibrate=True):
        self.is_connected = True

    def disconnect(self):
        self.is_connected = False

    def go_home(self):
        self.homed += 1

    def get_observation(self):
        return dict(self.q) | {"cam": np.full((8, 8, 3), 7, dtype=np.uint8)}

    def send_action(self, action):
        if self.broken:
            raise RuntimeError("sim crashed")
        self.q = {k: float(v) for k, v in action.items()}
        return action


class Sim(Arm):
    name = "fake_sim"

    def task_success(self):
        return True


class Real(Arm):
    name = "fake_real"
    privileged_features = {}
    privileged_capabilities = set()

    def disable_torque(self):
        pass


@pytest.fixture
def server(monkeypatch):
    """A generic remote server on loopback whose robots and teleoperators are the fakes in
    `devices`, built by name as the client's config asks."""
    import lerobot.teleoperators.utils as teleop_utils

    from thesis.envs import robots

    devices = {}
    monkeypatch.setattr(robots, "make_robot", lambda raw: devices[raw["type"]])
    monkeypatch.setattr(teleop_utils, "make_teleoperator_from_config", lambda cfg: devices[cfg])
    monkeypatch.setattr("thesis.envs.teleop.decode_teleop_config", lambda raw: raw["type"])
    ready, stop = threading.Event(), threading.Event()
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    threading.Thread(target=wire.serve, args=(wire.Server(KINDS), "127.0.0.1", port),
                     kwargs={"ready": ready, "stop": stop}, daemon=True).start()
    assert ready.wait(5)
    yield types.SimpleNamespace(address=f"127.0.0.1:{port}", devices=devices, stop=stop)
    stop.set()


def _remote_teleop(server, **kw):
    from lerobot.teleoperators.utils import make_teleoperator_from_config

    from thesis.envs.remote import RemoteTeleoperator, RemoteTeleoperatorConfig

    server.devices.setdefault("leader", Leader())
    return RemoteTeleoperator(RemoteTeleoperatorConfig(server=server.address, teleop={"type": "leader"}, **kw))


def _remote_robot(server, name, **kw):
    return RemoteRobot(RemoteRobotConfig(server=server.address, robot={"type": name}, **kw))


def test_remote_teleop_config_decodes_and_builds_from_data():
    from thesis.envs.remote import RemoteTeleoperatorConfig

    cfg = decode_teleop_config({"type": "remote", "server": "zima:8080", "teleop": {"type": "rebot_102_leader"}})
    assert isinstance(cfg, RemoteTeleoperatorConfig) and cfg.teleop == {"type": "rebot_102_leader"}


def test_remote_teleop_round_trip_drives_the_teleop_actor(server):
    teleop = _remote_teleop(server)
    actor = TeleopActor({}, ["j1.pos", "j2.pos"], teleop=teleop)
    actor.connect()
    time.sleep(0.05)
    a = actor.step()
    assert a.shape == (2,) and a[0] >= 1.0 and a[1] == -0.5
    assert teleop.latency_summary()["n"] == 1
    actor.close()


def test_a_stale_leader_holds_the_last_action(server):
    teleop = _remote_teleop(server, stale_ms=50)
    leader = server.devices["leader"]
    time.sleep(0.05)
    first = teleop.get_action()
    leader.frozen = True
    time.sleep(0.15)
    assert teleop.get_action() == first
    assert teleop.stale_steps == 1


def test_a_dropped_link_holds_then_reconnects(server):
    teleop = _remote_teleop(server, stale_ms=50)
    time.sleep(0.05)
    first = teleop.get_action()
    teleop.session.link.sock.close()
    assert teleop.get_action() == first and teleop.stale_steps == 1
    time.sleep(1.1)
    assert teleop.get_action()["j1.pos"] > first["j1.pos"] and teleop.is_connected
    teleop.disconnect()


def test_a_teleop_with_no_sample_yet_fails_loudly(server):
    server.devices["leader"] = leader = Leader()
    leader.frozen = True
    teleop = _remote_teleop(server, stale_ms=50)
    with pytest.raises(ConnectionError, match="no sample"):
        teleop.get_action()


def test_a_second_client_for_a_busy_kind_is_refused(server):
    teleop = _remote_teleop(server)
    with pytest.raises(wire.ProtocolError, match="another client"):
        _remote_teleop(server)
    assert wire.status(server.address)["sessions"] == {"teleop": "fake_leader"}
    teleop.disconnect()
    time.sleep(0.1)
    _remote_teleop(server).disconnect()


def test_remote_robot_mirrors_the_served_robot_and_sends_frames_as_jpeg(server):
    server.devices["sim"] = sim = Sim()
    robot = _remote_robot(server, "sim")
    assert robot.name == "fake_sim" and robot.observation_features["cam"] == (8, 8, 3)
    assert robot.action_features["j1.pos"] is float
    assert "privileged.cube_pose" in provides(robot) and "privileged.task_success" in provides(robot)
    assert hasattr(robot, "go_home") and not hasattr(robot, "disable_torque")
    robot.connect()
    assert robot.is_connected and sim.is_connected
    robot.send_action({"j1.pos": 3.0, "j2.pos": 4.0})
    obs = robot.get_observation()
    assert obs["j1.pos"] == 3.0 and obs["cam"].dtype == np.uint8 and abs(int(obs["cam"].mean()) - 7) <= 2
    assert robot.task_success()
    robot.go_home()
    assert sim.homed == 1
    robot.disconnect()
    assert not sim.is_connected


def test_a_state_only_remote_robot_sends_no_frames(server):
    server.devices["sim"] = Sim()
    lean = _remote_robot(server, "sim", state_only=True)
    lean.connect()
    assert "cam" not in lean.get_observation() and "cam" not in lean.observation_features
    lean.disconnect()


def test_a_dropped_robot_client_disconnects_the_robot(server):
    server.devices["sim"] = sim = Sim()
    robot = _remote_robot(server, "sim")
    robot.connect()
    robot.session.link.sock.close()
    time.sleep(0.2)
    assert not sim.is_connected


@pytest.mark.parametrize("pacing", ["lockstep", "async"])
def test_twin_drives_both_and_logs_them_side_by_side(server, monkeypatch, tmp_path, pacing):
    real, sim = Real(), Sim()
    server.devices["sim"] = sim
    monkeypatch.setattr(twin_mod, "make_robot", lambda raw: real if raw["type"] == "real" else
                        _remote_robot(server, "sim", state_only=True))
    log = tmp_path / "twin.jsonl"
    twin = twin_mod.TwinRobot(twin_mod.TwinRobotConfig(
        primary={"type": "real"}, shadow={"type": "remote"}, pacing=pacing, log_path=str(log)))
    assert provides(twin) == {"observation.state", "observation.images.cam"}
    assert twin.name == "fake_real" and hasattr(twin, "disable_torque") and not hasattr(twin, "task_success")
    twin.connect()
    for i in range(5):
        twin.get_observation()
        twin.send_action({"j1.pos": float(i), "j2.pos": 0.0})
    twin.go_home()
    assert real.homed == 1 and sim.homed == 1
    twin.disconnect()
    assert real.q == sim.q == {"j1.pos": 4.0, "j2.pos": 0.0}
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert [x["step"] for x in lines] == [1, 2, 3, 4, 5]
    assert lines[-1]["sim"] == {"j1.pos": 4.0, "j2.pos": 0.0} and lines[-1]["real"]["j1.pos"] == 3.0
    obs = twin.get_observation() if twin.is_connected else real.get_observation()
    assert "cam" in obs


def test_a_failing_shadow_never_stops_the_real_arm(server, monkeypatch):
    real, sim = Real(), Sim()
    server.devices["sim"] = sim
    monkeypatch.setattr(twin_mod, "make_robot", lambda raw: real if raw["type"] == "real" else
                        _remote_robot(server, "sim"))
    twin = twin_mod.TwinRobot(twin_mod.TwinRobotConfig(primary={"type": "real"}, shadow={"type": "remote"}))
    twin.connect()
    twin.send_action({"j1.pos": 1.0, "j2.pos": 0.0})
    assert twin.get_observation()["twin.j1.pos"] == 1.0
    sim.broken = True
    twin.send_action({"j1.pos": 2.0, "j2.pos": 0.0})
    twin.send_action({"j1.pos": 3.0, "j2.pos": 0.0})
    assert not twin.shadow_ok and real.q["j1.pos"] == 3.0
    twin.disconnect()


def test_twin_config_decodes_from_data():
    from thesis.envs.robots import decode_robot_config

    cfg = decode_robot_config({"type": "twin", "primary": {"type": "a", "port": "x"},
                               "shadow": {"type": "remote", "host": "h"}, "pacing": "async"})
    assert cfg.primary == {"type": "a", "port": "x"} and cfg.shadow["host"] == "h" and cfg.pacing == "async"


def test_a_twin_key_wraps_any_robot_config_as_the_primary():
    from thesis.envs.robots import decode_robot_config

    cfg = decode_robot_config({"type": "a", "port": "x", "twin": {"shadow": {"type": "remote"}, "pacing": "async"}})
    assert cfg.type == "twin" and cfg.primary == {"type": "a", "port": "x"} and cfg.pacing == "async"


def test_the_twin_shows_its_primarys_cameras_so_the_session_filters_their_stderr(monkeypatch):
    real, sim = Real(), Sim()
    real.config = types.SimpleNamespace(cameras={"wrist_cam": types.SimpleNamespace(fps=30)})
    monkeypatch.setattr(twin_mod, "make_robot", lambda raw: real if raw["type"] == "real" else sim)
    twin = twin_mod.TwinRobot(twin_mod.TwinRobotConfig(primary={"type": "real"}, shadow={"type": "sim"}))
    assert set(twin.config.cameras) == {"wrist_cam"}


def test_the_stderr_filter_installs_once_and_drops_corrupt_jpeg_lines():
    import subprocess
    import sys

    code = """
import os, time
from thesis.utils.stderr_filter import CORRUPT_JPEG, SVT_INFO, suppress_stderr_lines
suppress_stderr_lines([CORRUPT_JPEG])
suppress_stderr_lines([CORRUPT_JPEG, SVT_INFO])
os.write(2, b"Corrupt JPEG data: 3 extraneous bytes before marker 0xd5\\nSvt[info] banner\\nkeep me\\n")
time.sleep(0.2)
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=30)
    assert out.stderr.decode().strip().splitlines() == ["keep me"]


def test_a_served_robot_with_cameras_streams_them_from_its_own_machine(server):
    import urllib.request

    class View:
        def read_latest(self):
            return np.full((8, 8, 3), 100, dtype=np.uint8)

    sim = Sim()
    sim.cameras = {"zed_left": View()}
    server.devices["sim"] = sim
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    robot = _remote_robot(server, "sim", stream_port=port)
    robot.connect()
    page = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).read()
    assert page
    robot.disconnect()
    time.sleep(0.2)
    with pytest.raises(OSError):
        urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2)


def test_an_async_shadow_behind_skips_reads_but_applies_every_action(monkeypatch, tmp_path):
    real, sim = Real(), Sim()
    sim.reads, sim.applied = 0, []
    slow_send = sim.send_action

    def send(action):
        time.sleep(0.01)
        sim.applied.append(action["j1.pos"])
        return slow_send(action)

    def observe():
        sim.reads += 1
        return Sim.get_observation(sim)

    sim.send_action, sim.get_observation = send, observe
    monkeypatch.setattr(twin_mod, "make_robot", lambda raw: real if raw["type"] == "real" else sim)
    log = tmp_path / "twin.jsonl"
    twin = twin_mod.TwinRobot(twin_mod.TwinRobotConfig(primary={"type": "real"}, shadow={"type": "sim"},
                                                       pacing="async", log_path=str(log)))
    twin.connect()
    for i in range(30):
        twin.send_action({"j1.pos": float(i), "j2.pos": 0.0})
    twin.disconnect()
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert sim.applied == [float(i) for i in range(30)]
    assert sim.reads < 30 and lines[-1]["sim_step"] == 30 and lines[-1]["sim"]["j1.pos"] == 29.0
    assert all(x["sim_step"] <= x["step"] for x in lines)


def test_a_served_stereo_matcher_gives_the_local_depth():
    from thesis.utils.stereo import MatcherSession, Stereo

    server_kinds = {"stereo": MatcherSession}
    stop, ready = threading.Event(), threading.Event()
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    threading.Thread(target=wire.serve, args=(wire.Server(server_kinds), "127.0.0.1", port),
                     kwargs={"ready": ready, "stop": stop}, daemon=True).start()
    assert ready.wait(5)
    try:
        K = np.array([[100.0, 0, 64], [0, 100.0, 48], [0, 0, 1]])
        args = (K, np.zeros(5), K, np.zeros(5), np.eye(3), np.array([-0.06, 0, 0]), (128, 96))
        rng = np.random.default_rng(0)
        right = rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)
        left = np.roll(right, 8, axis=1)
        local = Stereo(*args, matcher="sgbm", num_disparities=16)
        remote = Stereo(*args, matcher="sgbm", num_disparities=16, server=f"127.0.0.1:{port}",
                        jpeg_quality=None)
        remote.warmup()
        d_local, p_local = local.compute(left, right)
        d_remote, p_remote = remote.compute(left, right)
        np.testing.assert_array_equal(d_local, d_remote)
        np.testing.assert_array_equal(p_local, p_remote)
        assert np.isfinite(d_remote).mean() > 0.5
        remote.matcher.session._drop()
        np.testing.assert_array_equal(remote.compute(left, right)[0], d_local)
        remote.matcher.close()
        lossy = Stereo(*args, matcher="sgbm", num_disparities=16, server=f"127.0.0.1:{port}")
        assert np.isfinite(lossy.compute(left, right)[0]).mean() > 0.3
        lossy.matcher.close()
    finally:
        stop.set()
