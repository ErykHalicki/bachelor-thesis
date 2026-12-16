"""Bookkeeping for a dataset recorded over many sessions: the robot settings each session
recorded under (so appending under different control settings is caught), how much
footage it holds, and moving a folder aside instead of deleting it."""

import dataclasses
import time
import types
from pathlib import Path
from typing import Any


# LeRobot's own per-frame outcome columns (lerobot.utils.constants DONE, SUCCESS): False on
# every frame but the episode's last, which carries the verdict (none: no done frame)
OUTCOME_FEATURES = {"next.done": {"dtype": "bool", "shape": (1,), "names": None},
                    "next.success": {"dtype": "bool", "shape": (1,), "names": None}}
# LeRobot's per-frame reward (lerobot.utils.constants REWARD): from a simulator, 1.0 on every
# frame after whose action its own check calls the task solved, else 0.0
REWARD_FEATURE = {"next.reward": {"dtype": "float32", "shape": (1,), "names": None}}


def jsonable(value: Any) -> Any:
    """Best-effort conversion of a config value to something json can write.

    Configs hold dataclasses, Paths and tuples; anything else unexpected is
    stringified rather than raising, since failing to record the settings must
    never be what ends a recording session.
    """
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, types.SimpleNamespace):
        value = vars(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def recording_settings(robot, teleop=None) -> dict:
    """The arm settings this session records under, for meta/info.json.

    Gains, control mode and gravity compensation decide what state a given
    action actually produces, so episodes recorded under different settings are
    not interchangeable however alike their frames look. Recording it makes that
    checkable after the fact.
    """
    def describe(device):
        config = jsonable(getattr(device, "config", None))
        return {"type": device.name, "id": getattr(device, "id", None),
                **(config if isinstance(config, dict) else {"config": config})}

    out = {"robot": describe(robot)}
    if teleop is not None:
        out["teleop"] = describe(teleop)
    return out


# settings that change what a recorded action MEANS, so a resumed dataset
# differing on one of these is mixing regimes
CONTROL_KEYS = (
    "control_mode",
    "gripper_control_mode",
    "mit_kp",
    "mit_kd",
    "gripper_mit_kp",
    "gripper_mit_kd",
    "pos_vel_velocity",
    "gripper_torque_ratio",
    "gravity_compensation",
    "gravity_gain",
    "gravity_scale",
    "gravity_payload_kg",
    "gravity_payload_com",
    "gravity_max_torque",
    "enable_trajectory_smoothing",
    "smoothing_time_constant_s",
    "max_relative_target",
    "joint_limits",
    "send_rate_hz",
    "friction_torque",
    "friction_travel_deg",
    "bias_torque",
)

# keys added after datasets were already recorded: one that lacks them recorded under these
# values (the feature did not exist), so they are compared as if stored
ADDED_DEFAULTS = {"friction_torque": {}, "friction_travel_deg": 1.0, "bias_torque": {}}


def control_differences(stored: dict, current: dict) -> list[str]:
    """Which control-relevant settings a resumed dataset disagrees with."""
    was = (stored or {}).get("robot", {})
    now = (current or {}).get("robot", {})
    if was:
        was = {**ADDED_DEFAULTS, **was}
    return [key for key in CONTROL_KEYS if key in was and was[key] != now.get(key, ADDED_DEFAULTS.get(key))]


def format_duration(seconds: float) -> str:
    """Seconds as hh:mm:ss. Hours are not wrapped or capped, so a dataset that
    passes 99 hours reads 123:01:05 rather than starting over."""
    total = int(seconds)
    return f"{total // 3600:02d}:{total // 60 % 60:02d}:{total % 60:02d}"


def recorded_duration(dataset) -> str:
    """How much footage the whole dataset holds, hh:mm:ss.

    Frames over fps, so this is the duration of what was recorded rather than
    how long the session took -- scene resets and task prompts are not in it.
    """
    return format_duration(dataset.num_frames / dataset.fps)


def pending_frames(dataset) -> int:
    """How many frames the current episode has buffered but not yet saved. Used
    to size the control-rate report; any failure to read it just means no
    report, so it is never worth raising over."""
    try:
        return int(dataset.writer.episode_buffer["size"])
    except (AttributeError, KeyError, TypeError):
        return 0


def archive_dataset_root(dataset_root: Path) -> Path:
    """Move a recording folder aside rather than deleting it, returning where it went.
    Episodes that were never uploaded exist nowhere else, so "start fresh" has to stay
    recoverable; deleting the archive once the data is known to be junk is a manual step."""
    archived = dataset_root.with_name(
        f"{dataset_root.name}.superseded-{time.strftime('%Y%m%d-%H%M%S')}"
    )
    dataset_root.rename(archived)
    print(f"Moved the existing dataset aside to {archived}")
    return archived
