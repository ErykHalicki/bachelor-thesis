"""A digital twin: one action stream drives a primary robot (the real arm) and a shadow (a
simulator), and the two are logged side by side step by step. Either may be `remote`.

    +eval.robot.twin='{shadow: {type: remote, server: eryk-pc:8080, robot: {type: b601_genesis},
                       state_only: true}, pacing: lockstep, log_path: outputs/twin/run.jsonl}'

(a `twin:` key on any robot config makes that robot the primary: envs/robots.py)

To every session the twin is the primary: its features, its methods (homing, torque), and
no privileged declarations, so the spec check still treats the rig as real hardware. The
shadow's state comes back under `twin.*` keys, which are not features, so nothing records
them. A shadow that fails is reported and dropped; it never stops the real arm.

`pacing`:
- lockstep: each step waits for the shadow to take the action and report its state.
- async: actions queue for a shadow thread that drains them in order; each log line records
  how many steps the shadow is behind.
"""

import json
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from lerobot.robots.config import RobotConfig
from lerobot.robots.robot import Robot

from thesis.envs.robots import make_robot
from thesis.utils.session import YELLOW, announce


@RobotConfig.register_subclass("twin")
@dataclass
class TwinRobotConfig(RobotConfig):
    primary: dict[str, Any] = field(default_factory=dict)
    shadow: dict[str, Any] = field(default_factory=dict)
    pacing: str = "lockstep"
    log_path: str | None = None


def _scalars(obs):
    return {k: float(v) for k, v in obs.items() if np.ndim(v) == 0}


class TwinRobot(Robot):
    config_class = TwinRobotConfig
    name = "twin"
    privileged_features = {}
    privileged_capabilities = set()

    def __init__(self, config: TwinRobotConfig):
        if config.pacing not in ("lockstep", "async"):
            raise ValueError(f"twin pacing {config.pacing!r}: lockstep or async")
        super().__init__(config)
        self.config = config
        self.primary = make_robot(config.primary)
        self.shadow = make_robot(config.shadow)
        self.name = self.primary.name
        # the session reads robot.config.cameras (fps check, the libjpeg stderr filter)
        self.config.cameras = getattr(getattr(self.primary, "config", None), "cameras", None) or {}
        self.shadow_ok = True
        self.shadow_state = {}
        self.shadow_step = 0
        self.real_state = {}
        self.queue = queue.Queue()
        self.worker = None
        self.log = None
        self.step = 0

    def __getattr__(self, name):
        primary = self.__dict__.get("primary")
        if primary is None or name.startswith("_"):
            raise AttributeError(name)
        attr = getattr(primary, name)
        if name == "go_home":
            def go_home():
                self._shadow_call(lambda: getattr(self.shadow, "go_home", lambda: None)())
                attr()
            return go_home
        return attr

    @property
    def observation_features(self) -> dict:
        return self.primary.observation_features

    @property
    def action_features(self) -> dict:
        return self.primary.action_features

    @property
    def is_connected(self) -> bool:
        return self.primary.is_connected

    @property
    def is_calibrated(self) -> bool:
        return self.primary.is_calibrated

    def calibrate(self) -> None:
        self.primary.calibrate()

    def configure(self) -> None:
        self.primary.configure()

    def connect(self, calibrate: bool = True) -> None:
        self._shadow_call(lambda: self.shadow.connect())
        self.primary.connect(calibrate)
        if self.config.log_path:
            path = Path(self.config.log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.log = path.open("a")
        if self.config.pacing == "async":
            self.worker = threading.Thread(target=self._drain, daemon=True, name="twin-shadow")
            self.worker.start()

    def _shadow_call(self, fn):
        if not self.shadow_ok:
            return None
        try:
            return fn()
        except Exception as err:  # noqa: BLE001 - the shadow must never stop the real arm
            self.shadow_ok = False
            announce(f"twin: shadow failed and is dropped for this session: {err!r}", YELLOW)
            return None

    def _shadow_step(self, step, action, observe=True):
        def run():
            self.shadow.send_action(action)
            return _scalars(self.shadow.get_observation()) if observe else None
        state = self._shadow_call(run)
        if state is not None:
            self.shadow_state, self.shadow_step = state, step

    def _drain(self):
        """Every action reaches the shadow in order; its state is read only once it has
        caught up, so a link slower than the control rate can't make the backlog grow."""
        while True:
            item = self.queue.get()
            if item is None:
                return
            step, action, real = item
            # caught up: nothing left but, at most, the stop marker disconnect() queued
            caught_up = all(item is None for item in list(self.queue.queue))
            self._shadow_step(step, action, observe=caught_up)
            self._write(step, action, real, self.queue.qsize())

    def _write(self, step, action, real, lag):
        """`sim` is the shadow's state as of step `sim_step` (behind `step` while it catches up)."""
        if self.log is None:
            return
        line = {"t": time.time(), "step": step, "action": action, "real": real,
                "sim": self.shadow_state if self.shadow_ok else None, "sim_step": self.shadow_step,
                "lag_steps": lag}
        self.log.write(json.dumps(line) + "\n")

    def get_observation(self) -> dict:
        obs = self.primary.get_observation()
        self.real_state = _scalars(obs)
        return obs | {f"twin.{k}": v for k, v in self.shadow_state.items()}

    def send_action(self, action: dict) -> dict:
        sent = self.primary.send_action(action)
        action = {k: float(v) for k, v in action.items()}
        self.step += 1
        if self.config.pacing == "async":
            self.queue.put((self.step, action, self.real_state))
        else:
            self._shadow_step(self.step, action)
            self._write(self.step, action, self.real_state, 0)
        return sent

    def disconnect(self) -> None:
        if self.worker is not None:
            self.queue.put(None)
            self.worker.join(timeout=5.0)
            self.worker = None
        try:
            self.primary.disconnect()
        finally:
            self._shadow_call(lambda: self.shadow.disconnect())
            if self.log is not None:
                self.log.close()
                self.log = None
