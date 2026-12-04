"""A person as the actor: a lerobot teleoperator (a leader arm, a gamepad) commands the
robot, real or simulated, through the same rollout session a model or scripted expert
runs in. `eval.actor: {type: teleop, teleop: {type: rebot_102_leader, port: auto, id: ...}}`.

A teleoperator reads nothing from the environment, so it requires nothing, and it drives
the robot between episodes too: the operator resets the scene with it (`drives_resets`).
A leader arm must be brought back to the follower's home pose before each episode, or the
follower would snap across the workspace to meet it (wait_ready).
"""

import importlib
import time

import numpy as np

from thesis.utils.session import GREEN, MAGENTA, announce


def decode_teleop_config(raw):
    """dict -> lerobot TeleoperatorConfig, importing the module that registers `type`."""
    import draccus
    from lerobot.teleoperators.config import TeleoperatorConfig

    from thesis.utils.ports import resolve_leader_port

    raw = dict(raw)
    kind = raw["type"]
    # ours (thesis.envs.remote) register the same way as lerobot's own
    for module in (f"lerobot.teleoperators.{kind}", f"thesis.envs.{kind}"):
        try:
            importlib.import_module(module)
            break
        except ModuleNotFoundError as err:
            if err.name != module:
                raise
    if "port" in raw:
        raw["port"] = resolve_leader_port(raw["port"])
    return draccus.decode(TeleoperatorConfig, raw)


class TeleopActor:
    requires = set()
    drives_resets = True

    def __init__(self, spec, action_names, teleop=None):
        spec = dict(spec)
        self.home_tolerance_deg = float(spec.get("home_tolerance_deg", 10.0))
        self.action_names = list(action_names)
        if teleop is None:
            from lerobot.teleoperators.utils import make_teleoperator_from_config

            teleop = make_teleoperator_from_config(decode_teleop_config(spec["teleop"]))
        self.teleop = teleop
        missing = set(self.action_names) - set(teleop.action_features)
        if missing:
            raise ValueError(f"teleoperator {teleop.name} commands {sorted(teleop.action_features)}, "
                             f"which lacks the robot's {sorted(missing)}")

    def connect(self):
        if not self.teleop.is_connected:
            self.teleop.connect()

    def reset(self, hold_action=None):
        pass

    def step(self, frame=None):
        action = self.teleop.get_action()
        return np.array([action[n] for n in self.action_names], dtype=np.float32)

    def wait_ready(self, events, play_sounds=True):
        """Block until every leader joint sits within `home_tolerance_deg` of the zero pose
        the follower was just homed to. False if the session was stopped meanwhile."""
        announce(
            f"Move the leader arm back to its home (zero) pose, within {self.home_tolerance_deg:.0f}deg on every joint.",
            MAGENTA, speak="Return the leader to home", play_sounds=play_sounds,
        )
        status_width = 0
        while not events["stop_recording"]:
            offsets = {k.removesuffix(".pos"): abs(v) for k, v in self.teleop.get_action().items() if k.endswith(".pos")}
            if not offsets:
                return True
            worst_joint, worst = max(offsets.items(), key=lambda item: item[1])
            if worst <= self.home_tolerance_deg:
                print("\r" + " " * status_width + "\r", end="")
                announce("Leader is home.", GREEN)
                return True
            off = sum(1 for v in offsets.values() if v > self.home_tolerance_deg)
            status = f"  {off} joint(s) out: worst {worst_joint} at {worst:.1f}deg"
            status_width = max(status_width, len(status))
            print(f"\r{status.ljust(status_width)}", end="", flush=True)
            time.sleep(0.1)
        print()
        return False

    def close(self):
        if self.teleop.is_connected:
            self.teleop.disconnect()
