"""A lerobot robot or teleoperator on another machine, as if it were local.

Run `scripts/serve.py` on the machine with the device. The client's config names the
server and carries the device's own config, which the server builds per session (the
`robot` and `teleop` session kinds below), so the server takes no config of its own:

    eval.robot='{type: remote, server: eryk-pc:8080, robot: {type: b601_genesis}}'
    actor: {type: teleop, teleop: {type: remote, server: zima:8080,
            teleop: {type: rebot_102_leader, port: auto, id: b601_leader}}}
    (configs/eval/b601_genesis_remote_teleop.yaml)

Camera frames cross as JPEG (`jpeg_quality`, null for raw). A remote robot shows the served
robot's features, privileged declarations and extra methods (go_home, task_success,
disable_torque, ...), so the session's `hasattr` checks see what it can do.

A remote teleoperator's server polls the device on a thread and keeps only the newest
sample, timestamped. The client holds the last action and warns when that sample is older
than `stale_ms` or the link drops, and reopens the link once a second until it is back. It
also measures each sample's end-to-end latency (its age at the server plus half the round
trip) and prints a summary on disconnect.
"""

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from lerobot.robots.config import RobotConfig
from lerobot.robots.robot import Robot
from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.utils.robot_utils import precise_sleep

from thesis.utils.session import YELLOW, announce
from thesis.utils.wire import ObjectSession, Session

_TYPES = {"float": float, "int": int, "bool": bool, "str": str}


def features_to_wire(features):
    """Feature dicts hold `float` markers and shape tuples; msgpack takes neither."""
    return {k: v.__name__ if isinstance(v, type) else list(v) if isinstance(v, tuple) else v
            for k, v in features.items()}


def features_from_wire(features):
    return {k: _TYPES[v] if isinstance(v, str) else tuple(v) if isinstance(v, list) else v
            for k, v in features.items()}


class RobotSession(ObjectSession):
    """Server side: builds the client's robot config. Connecting is the client's call, so
    a real arm homes only when its session starts; a client that drops disconnects it."""

    def __init__(self, body, options):
        from thesis.envs.robots import make_robot

        self.robot = make_robot(body["robot"])
        super().__init__(self.robot, body.get("jpeg_quality"))
        if getattr(getattr(self.robot, "config", None), "cameras", None):
            from thesis.utils.stderr_filter import CORRUPT_JPEG, suppress_stderr_lines

            suppress_stderr_lines([CORRUPT_JPEG])
        self.state_only = bool(body.get("state_only"))
        self.stream_port = body.get("stream_port")
        self.stream = None
        self.label = self.robot.name
        self.accepted = {
            "name": self.robot.name,
            "observation_features": features_to_wire(self.robot.observation_features),
            "action_features": features_to_wire(self.robot.action_features),
            "privileged_features": dict(getattr(self.robot, "privileged_features", None) or {}),
            "privileged_capabilities": sorted(getattr(self.robot, "privileged_capabilities", None) or ()),
            "methods": [n for n in dir(type(self.robot))
                        if not n.startswith("_") and callable(getattr(type(self.robot), n))],
        }

    def call(self, method, args):
        if method == "get_observation" and self.state_only:
            return {k: v for k, v in self.robot.get_observation().items() if np.ndim(v) < 2}
        result = super().call(method, args)
        if method == "connect":
            self._start_stream()
        return result

    def _start_stream(self):
        """The served robot's cameras on a page of its own, on the machine it runs on, so a
        shadow sim can be watched without its frames crossing the network."""
        cameras = getattr(self.robot, "cameras", None) or {}
        if self.stream is not None or not cameras or not self.stream_port:
            return
        from thesis.utils.stream import CameraPanel, start_stream

        self.stream = start_stream([CameraPanel(cameras, height=360, fps=15, quality=85)], port=int(self.stream_port))
        if self.stream is not None:
            print(f"watch {self.robot.name}: {self.stream.url}", flush=True)

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        if self.robot.is_connected:
            self.robot.disconnect()


class TeleopSession(ObjectSession):
    """Server side: builds and connects the client's teleoperator config, and polls it on a
    thread so `get_action` answers at once with the newest sample and its age."""

    def __init__(self, body, options):
        from lerobot.teleoperators.utils import make_teleoperator_from_config

        from thesis.envs.teleop import decode_teleop_config

        self.teleop = make_teleoperator_from_config(decode_teleop_config(body["teleop"]))
        super().__init__(self.teleop)
        self.teleop.connect()
        self.label = self.teleop.name
        self.accepted = {"name": self.teleop.name,
                         "action_features": features_to_wire(self.teleop.action_features),
                         "feedback_features": features_to_wire(self.teleop.feedback_features)}
        self.value, self.stamp, self.error = None, None, None
        self.period = 1.0 / float(body.get("poll_hz") or 500.0)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._poll, daemon=True, name="teleop-poll")
        self.thread.start()

    def _poll(self):
        while not self.stop.is_set():
            start = time.monotonic()
            try:
                self.value, self.stamp, self.error = self.teleop.get_action(), time.monotonic(), None
            except Exception as err:  # noqa: BLE001 - reported to the client, which holds
                self.error = repr(err)
            precise_sleep(max(0.0, self.period - (time.monotonic() - start)))

    def call(self, method, args):
        if method == "get_action":
            age = None if self.stamp is None else time.monotonic() - self.stamp
            return {"value": self.value, "age": age, "error": self.error}
        return super().call(method, args)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1.0)
        if self.teleop.is_connected:
            self.teleop.disconnect()


@TeleoperatorConfig.register_subclass("remote")
@dataclass
class RemoteTeleoperatorConfig(TeleoperatorConfig):
    server: str = "localhost:8080"
    teleop: dict[str, Any] = field(default_factory=dict)
    stale_ms: float = 100.0
    poll_hz: float = 500.0
    timeout_s: float = 10.0


class RemoteTeleoperator(Teleoperator):
    config_class = RemoteTeleoperatorConfig
    name = "remote"

    def __init__(self, config: RemoteTeleoperatorConfig):
        super().__init__(config)
        self.config = config
        self.session = self._open()
        self.info = self.session.info
        self.last = None
        self.latency_ms = deque(maxlen=100_000)
        self.stale_steps = 0
        self._warned = self._retried = 0.0

    def _open(self):
        return Session(self.config.server, "teleop", {"teleop": self.config.teleop, "poll_hz": self.config.poll_hz},
                       timeout=self.config.timeout_s)

    @property
    def action_features(self) -> dict:
        return features_from_wire(self.info["action_features"])

    @property
    def feedback_features(self) -> dict:
        return features_from_wire(self.info["feedback_features"])

    @property
    def is_connected(self) -> bool:
        return self.session is not None and self.session.alive

    @property
    def is_calibrated(self) -> bool:
        return True

    def connect(self, calibrate: bool = True) -> None:
        if not self.is_connected:
            self.session = self._open()

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def get_action(self) -> dict:
        stale_s = self.config.stale_ms / 1000.0
        try:
            if not self.is_connected:
                now = time.monotonic()
                if now - self._retried < 1.0:
                    raise ConnectionError("link down, retrying")
                self._retried = now
                self.session = self._open()
            sent = time.monotonic()
            reply = self.session.call("get_action", timeout=max(stale_s, 0.05))
            latency = reply["age"] + (time.monotonic() - sent) / 2 if reply["value"] is not None else None
            if latency is None:
                reason = f"leader has no sample yet ({reply['error']})"
            elif latency > stale_s:
                reason = f"leader sample is {1000 * latency:.0f} ms old" + (f" ({reply['error']})" if reply["error"] else "")
            else:
                self.latency_ms.append(1000.0 * latency)
                self.last = reply["value"]
                return self.last
        except Exception as err:  # noqa: BLE001 - any link failure holds the last action
            reason = f"link to {self.config.server} failed ({err})"
        if self.last is None:
            raise ConnectionError(f"remote teleoperator: {reason}")
        self.stale_steps += 1
        now = time.monotonic()
        if now - self._warned > 1.0:
            announce(f"remote teleop stale, holding the last action: {reason}", YELLOW)
            self._warned = now
        return self.last

    def send_feedback(self, feedback: dict) -> None:
        self.session.call("send_feedback", feedback)

    def latency_summary(self) -> dict:
        x = np.asarray(self.latency_ms)
        if not len(x):
            return {}
        return {"n": len(x), "mean_ms": float(x.mean()), "p50_ms": float(np.median(x)),
                "p95_ms": float(np.percentile(x, 95)), "jitter_ms": float(x.std()),
                "stale_steps": self.stale_steps}

    def disconnect(self) -> None:
        s = self.latency_summary()
        if s:
            print(f"[remote teleop] end-to-end latency over {s['n']} samples: mean {s['mean_ms']:.1f} ms, "
                  f"p50 {s['p50_ms']:.1f}, p95 {s['p95_ms']:.1f}, jitter (std) {s['jitter_ms']:.1f}; "
                  f"{s['stale_steps']} stale steps held", flush=True)
        self.session.close()


@RobotConfig.register_subclass("remote")
@dataclass
class RemoteRobotConfig(RobotConfig):
    server: str = "localhost:8080"
    robot: dict[str, Any] = field(default_factory=dict)
    jpeg_quality: int | None = 90
    # drop camera frames from observations: for a shadow sim whose images nobody reads
    state_only: bool = False
    # the served robot's cameras on a page served from its own machine (null: none)
    stream_port: int | None = 8091
    timeout_s: float = 10.0
    # connecting may build a sim scene or home an arm
    connect_timeout_s: float = 600.0


class RemoteRobot(Robot):
    config_class = RemoteRobotConfig
    name = "remote"

    def __init__(self, config: RemoteRobotConfig):
        super().__init__(config)
        self.config = config
        self.session = Session(config.server, "robot", {"robot": config.robot, "jpeg_quality": config.jpeg_quality,
                                                        "state_only": config.state_only, "stream_port": config.stream_port},
                               timeout=config.timeout_s)
        self.info = self.session.info
        self.name = self.info["name"]
        features = features_from_wire(self.info["observation_features"])
        self._observation_features = {k: v for k, v in features.items()
                                      if not (config.state_only and isinstance(v, tuple))}

    def __getattr__(self, name):
        info = self.__dict__.get("info")
        if info is None or name not in info["methods"]:
            raise AttributeError(name)
        return lambda *args: self.session.call(name, *args, timeout=self.config.connect_timeout_s)

    @property
    def observation_features(self) -> dict:
        return self._observation_features

    @property
    def action_features(self) -> dict:
        return features_from_wire(self.info["action_features"])

    @property
    def privileged_features(self) -> dict:
        return self.info["privileged_features"]

    @property
    def privileged_capabilities(self) -> set:
        return set(self.info["privileged_capabilities"])

    @property
    def is_connected(self) -> bool:
        try:
            return bool(self.session.call("is_connected"))
        except Exception:  # noqa: BLE001 - a lost link is a disconnected robot
            return False

    @property
    def is_calibrated(self) -> bool:
        return True

    def connect(self, calibrate: bool = True) -> None:
        self.session.call("connect", calibrate, timeout=self.config.connect_timeout_s)

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def get_observation(self) -> dict:
        return self.session.call("get_observation")

    def send_action(self, action: dict) -> dict:
        return self.session.call("send_action", action)

    def disconnect(self) -> None:
        try:
            self.session.call("disconnect", timeout=self.config.connect_timeout_s)
        finally:
            self.session.close()
