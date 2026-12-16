"""LeRobot robots, real or simulated, built from their config in data form, and what each
provides under the environment contract (thesis.utils.spec).

The embodiment is pure config: `type` picks the robot class (lerobot's own, or one of
ours such as `b601_genesis`), camera entries pick camera classes the same way (see
configs/embodiment/). A real robot and its simulated stand-in share observation and
action keys, so the same policy, teleoperator or recording session runs on either.
"""

import importlib


def decode_robot_config(raw):
    """dict -> lerobot RobotConfig.

    A robot class registers with draccus at import time and lerobot keeps those imports
    lazy, so the module named after `type` must be imported first -- sweeping the robots
    package for types whose module is named differently (so101_follower in so_follower).
    """
    import draccus
    from lerobot.robots.config import RobotConfig

    from thesis.utils.cameras import build_cameras
    from thesis.utils.ports import resolve_arm_port

    def registered(kind):
        try:
            RobotConfig.get_choice_class(kind)
            return True
        except Exception:  # noqa: BLE001 - draccus raises plain KeyError subclasses
            return False

    raw = dict(raw)
    # the kinematic chains an embodiment declares are read by whoever steers them, not by lerobot
    raw.pop("effectors", None)
    raw.pop("hardware_notes", None)  # words for the agent harness's model (experiments/agent/server.py)
    raw.pop("stereo", None)
    if raw.get("twin"):
        # `twin: {shadow, pacing, log_path}` on any robot config makes it a twin's primary
        twin = dict(raw.pop("twin"))
        raw = {"type": "twin", "primary": raw, **twin}
    cameras = build_cameras(raw.pop("cameras", None))
    kind = raw["type"]
    if "port" in raw:
        raw["port"] = resolve_arm_port(kind, raw["port"])
    # simulated robots (thesis.envs) register the same way as lerobot's own
    for module in (f"lerobot.robots.{kind}", f"thesis.envs.{kind}"):
        if not registered(kind):
            try:
                importlib.import_module(module)
            except ModuleNotFoundError as err:
                if err.name != module:
                    raise
    if not registered(kind):
        import pkgutil

        import lerobot.robots as robots_pkg
        for mod in pkgutil.iter_modules(robots_pkg.__path__):
            if not mod.ispkg:
                continue
            try:
                importlib.import_module(f"lerobot.robots.{mod.name}")
            except Exception:  # noqa: BLE001 - optional hardware deps may be absent
                continue
            if registered(kind):
                break
    cfg = draccus.decode(RobotConfig, raw)
    cfg.cameras = cameras
    return cfg


def make_robot(raw):
    from lerobot.robots.utils import make_robot_from_config

    from thesis.utils.stderr_filter import quiet_camera_noise

    quiet_camera_noise()
    return make_robot_from_config(decode_robot_config(raw))


def sensor_features(robot) -> dict:
    """Dataset features of what the robot's sensors report: `observation.state` and one
    `observation.images.<camera>` per camera, as a recording stores them."""
    from lerobot.utils.feature_utils import hw_to_dataset_features

    return hw_to_dataset_features(robot.observation_features, "observation")


def observation_features(robot) -> dict:
    """Sensor features plus the privileged ones a simulator declares (none on a real robot)."""
    return sensor_features(robot) | dict(getattr(robot, "privileged_features", None) or {})


def provides(robot) -> set:
    """Every key the robot provides: its observation features, privileged capabilities, and
    `control.compliant` when it can go limp to be moved by hand (`set_compliant`)."""
    out = set(observation_features(robot)) | set(getattr(robot, "privileged_capabilities", None) or ())
    if callable(getattr(robot, "set_compliant", None)):
        out.add("control.compliant")
    return out


def privileged_frame(robot, keys) -> dict:
    """The privileged values among `keys`, read now; empty when none are asked for."""
    keys = {k for k in keys if k in (getattr(robot, "privileged_features", None) or {})}
    if not keys:
        return {}
    return {k: v for k, v in robot.privileged_observation().items() if k in keys}
