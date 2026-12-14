#!/usr/bin/env python
"""Hold the reBot B601-DM follower against its own weight so it can be moved by
hand. Invoked by src/thesis/scripts/b601/gravity_compensation.sh, which resolves
the arm port and resets the follower's control mode first.

Floating is the follower's own compliant mode, RebotB601Follower.set_compliant: the
same call the agent harness's pose_by_hand makes (control.compliant). The follower
carries the arm's weight on every session (RebotB601FollowerConfig.gravity_compensation
adds tau = g(q) to every MIT command); set_compliant(True) takes the position gains away
(kp `compliant_kp`, 0 unless `hold=true` gives it `hold_kp`; kd `compliant_kd`, here
`kd` or `hold_kd`), so the arm holds itself up on that torque plus damping and can be
pushed anywhere, and set_compliant(False) puts the gains back. The
gripper does what set_compliant gives it: a MIT gripper goes limp with the arm, the
default FORCE_POS one follows the hand through its goal at its low force cap. This loop
keeps sending the measured pose as the goal while floating, so nothing springs back and
locking holds the arm where it was let go.

Everything hardware-side goes through lerobot's RebotB601Follower, the same
driver the rollout session teleoperates: its follower process keeps commanding the motors
at a fixed rate whatever this loop does, so a stall here holds the arm rather
than dropping it, and homing / Ctrl-C handling / disconnect are the shared
helpers in b601/common.py rather than a second implementation. The leader is not needed.

Joint angles are raw motor angles, so the model assumes the motor zeros were set
at the URDF zero pose -- the pose lerobot-calibrate homes to. Check with
`dry_run=true` before letting the arm take its own weight: if the printed
torques don't match the direction the arm actually wants to fall, the zeros are
wrong and nothing below will behave.

A live page (thesis.utils.stream, on by default: `stream=false` turns it off) shows the
rig's cameras and charts of every joint's position, velocity and torque. The cameras are
the `cameras` block of an embodiment config (`embodiment=`, default b601_zed_and_wrist, the
rig the rollouts record), opened apart from the arm: one that fails to open is reported
and skipped, and the arm floats regardless.

Controls (same keyboard backend as the rollout session -- arrow keys, or the letters over
a laggy SSH link, where escape sequences get split):
  Up / Right / l  -> lock: hold the angles the arm is at right now
  Down / Left / f -> unlock: float again
  Esc / q         -> stop and ramp the arm home

Because the follower feeds the weight forward at every gain setting, a locked joint holds
where it actually is: a position loop with no feedforward would sit g(q)/kp below its
target, 8deg at this arm's elbow and 10deg at the wrist.
"""

import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import hydra
import numpy as np
from hydra.core.config_store import ConfigStore
from lerobot.robots.rebot_b601_follower import (
    JOINT_NAMES,
    RebotB601Follower,
    RebotB601FollowerRobotConfig,
)
from lerobot.robots.rebot_b601_follower.gravity_model import NUM_JOINTS
from lerobot.utils.keyboard_input import create_key_listener
from lerobot.utils.utils import log_say
from thesis.scripts.b601.common import (
    CYAN,
    GREEN,
    YELLOW,
    announce,
    format_row,
    install_graceful_sigint_handler,
    print_temperature_table,
    quiet_console_logging,
    start_homing,
)
from omegaconf import MISSING

logger = logging.getLogger(__name__)


@dataclass
class GravityCompConfig:
    """Schema + defaults for gravity_compensation.py, registered with Hydra as
    `gravity_schema`. follower_port is filled in by gravity_compensation.sh."""

    # the damping a floating joint keeps (the follower's compliant_kd); unset defers to it
    kd: float | None = None
    # float on a weak spring instead of none (the follower's compliant_kp/compliant_kd)
    hold: bool = False
    hold_kp: float = 2.0
    hold_kd: float = 1.0

    # overrides for the follower's own gravity_* trim, for this run only; unset
    # they defer to RebotB601FollowerConfig
    gain: float | None = None
    scale: dict[str, float] | None = None
    payload_kg: float | None = None
    payload_com: tuple[float, float, float] | None = None
    max_torque: float | None = None

    dry_run: bool = False  # print the torques the model asks for, then stop

    max_vel_deg_s: float = 180.0  # runaway cutoff
    start_locked: bool = False  # begin holding position; unlock with the down/left key
    rate: int = 100  # how often this loop recomputes g(q), Hz
    log_every: int = 50  # print the torque row every N ticks; 0 to silence

    # costs about an eighth of a core in the follower process, since the estimate
    # is refitted there
    debug_temp: bool = False

    stream: bool = True
    stream_port: int = 8080
    embodiment: str = "b601_zed_and_wrist"  # configs/embodiment/<name>.yaml, for its cameras

    speak: bool = False  # say announcements aloud (text to speech)
    home_on_start: bool = True
    home_duration_s: float = 1.5

    follower_port: str = MISSING
    follower_id: str = "b601_follower"


ConfigStore.instance().store(name="gravity_schema", node=GravityCompConfig)


REPO_ROOT = Path(__file__).resolve().parents[4]


def embodiment_cameras(name: str) -> dict:
    """The `cameras` block of configs/embodiment/<name>.yaml, following its defaults."""
    from omegaconf import OmegaConf

    raw = OmegaConf.to_container(OmegaConf.load(REPO_ROOT / "configs/embodiment" / f"{name}.yaml"))
    cameras = {}
    for base in raw.get("defaults") or []:
        if isinstance(base, str) and base != "_self_":
            cameras.update(embodiment_cameras(base))
    cameras.update(raw.get("cameras") or {})
    return cameras


def start_live_page(cfg: GravityCompConfig):
    """Open the embodiment's cameras and serve them with joint charts. Returns
    (stream or None, observation panel or None, open cameras)."""
    from lerobot.cameras.utils import make_cameras_from_configs
    from thesis.utils.cameras import build_cameras
    from thesis.utils.stream import CameraPanel, LeRobotObservationPanel, start_stream

    specs = embodiment_cameras(cfg.embodiment)
    # every device is resolved before any is opened: finding a ZED or a free webcam scans
    # the video nodes, and a node already opened here reads as busy (both ZED eyes share
    # one capture, so the right eye would find no ZED once the left one is open)
    try:
        configs = build_cameras(specs)
    except (Exception, SystemExit) as err:  # noqa: BLE001 - the page is optional; the arm is not
        announce(f"cameras not resolved together ({err}); trying each alone", YELLOW)
        configs = {}
        for name, spec in specs.items():
            try:
                configs.update(build_cameras({name: spec}))
            except (Exception, SystemExit) as err:  # noqa: BLE001
                announce(f"camera {name} skipped ({err})", YELLOW)
    cameras = {}
    for name, config in configs.items():
        try:
            camera = make_cameras_from_configs({name: config})[name]
            camera.connect()
            cameras[name] = camera
        except (Exception, SystemExit) as err:  # noqa: BLE001
            announce(f"camera {name} did not open ({err}); skipping it", YELLOW)
    observations = LeRobotObservationPanel(window=300)
    stream = start_stream([CameraPanel(cameras, height=360, fps=15, quality=85) if cameras else None,
                           observations], port=cfg.stream_port)
    if stream is None:
        return None, None, cameras
    announce(f"Live page: {stream.url}", CYAN)
    return stream, observations, cameras


def read_arm_state(obs: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Arm joint positions (radians), velocities (deg/s) and measured torques
    (N.m), in JOINT_NAMES order, from one follower observation.

    The follower reports raw motor angles in degrees; the gravity model wants
    the same angles in radians, which is what makes the URDF zero pose and the
    motor zero pose the same thing."""
    pos = np.array([math.radians(obs[f"{name}.pos"]) for name in JOINT_NAMES])
    vel = np.array([obs[f"{name}.vel"] for name in JOINT_NAMES])
    torq = np.array([obs[f"{name}.torq"] for name in JOINT_NAMES])
    return pos, vel, torq


def make_key_listener(events: dict):
    """Start the shared keyboard listener wired to this script's controls.

    Arrow keys and letter equivalents both, for the same reason the rollout session takes
    n/r/q: over a laggy SSH or VNC link an arrow's escape sequence can arrive
    split or be swallowed by the terminal, while a single byte cannot."""

    def on_key(name: str) -> None:
        key = name.lower()
        if key in ("up", "right", "l"):
            events["locked"] = True
        elif key in ("down", "left", "f"):
            events["locked"] = False
        elif key in ("esc", "q"):
            events["stop_recording"] = True

    return create_key_listener(
        on_key, controls_help="Up/Right=lock, Down/Left=float, Esc=stop; or l / f / q"
    )


def resting_on_stops(
    joint_limits: dict[str, tuple[float, float]],
    pos: np.ndarray,
    tau: np.ndarray,
    slack_deg: float = 2.0,
) -> list[str]:
    """Joints sitting against the soft limit that gravity is pushing them into.

    The mechanical stop is carrying those joints, not the motor, so their
    measured torque reads near zero however much the pose actually needs. The
    calibration zero pose is one of these -- shoulder_lift and elbow_flex both
    have zero at the top of their range, and gravity pushes both that way -- so
    it is the one pose where measured-vs-model proves nothing.

    tau is what the motor must exert, so gravity pushes the joint the other way:
    tau < 0 means gravity drives q up, toward the upper limit.
    """
    resting = []
    for i, name in enumerate(JOINT_NAMES):
        if name not in joint_limits or abs(tau[i]) < 1e-3:
            continue
        lower, upper = joint_limits[name]
        degrees = math.degrees(pos[i])
        if tau[i] < 0 and degrees > upper - slack_deg:
            resting.append(name)
        elif tau[i] > 0 and degrees < lower + slack_deg:
            resting.append(name)
    return resting


def print_torque_table(pos: np.ndarray, tau: np.ndarray, measured: np.ndarray) -> None:
    """What the follower is applying next to what the motors report, so a bad
    zero or a mis-set payload is visible before the arm carries itself."""
    print(format_row("joint", np.arange(1, NUM_JOINTS + 1)))
    print(format_row("q (deg)", np.degrees(pos)))
    print(format_row("tau (N.m)", tau))
    print(format_row("measured", measured))


@hydra.main(
    version_base=None, config_path="configs", config_name="gravity_compensation"
)
def main(cfg: GravityCompConfig) -> None:
    quiet_console_logging()
    play_sounds = cfg.speak

    gravity_overrides = {
        key: value
        for key, value in (
            ("gravity_gain", cfg.gain),
            ("gravity_scale", dict(cfg.scale) if cfg.scale is not None else None),
            ("gravity_payload_kg", cfg.payload_kg),
            ("gravity_payload_com", tuple(cfg.payload_com) if cfg.payload_com else None),
            ("gravity_max_torque", cfg.max_torque),
            ("compliant_kp", cfg.hold_kp if cfg.hold else None),
            ("compliant_kd", cfg.hold_kd if cfg.hold else cfg.kd),
        )
        if value is not None
    }

    robot = RebotB601Follower(
        RebotB601FollowerRobotConfig(
            port=cfg.follower_port,
            id=cfg.follower_id,
            can_adapter="damiao",
            control_mode="mit",
            home_duration_s=cfg.home_duration_s,
            # the goal position is meaningless once kp is 0, and smoothing it would make
            # the commanded velocity chase the arm instead of sitting at zero
            enable_trajectory_smoothing=False,
            # a dry run reports what the model asks for and must not move the arm
            return_home_on_disconnect=not cfg.dry_run,
            gravity_compensation=True,
            temp_debug=cfg.debug_temp,
            **gravity_overrides,
        )
    )

    listener = None
    stream, observations, cameras = None, None, {}
    try:
        robot.connect()
        if cfg.stream and not cfg.dry_run:
            stream, observations, cameras = start_live_page(cfg)
        events = {
            "locked": cfg.start_locked,
            "exit_early": False,
            "stop_recording": False,
        }
        listener = make_key_listener(events)
        install_graceful_sigint_handler(events)
        pos, _, measured = read_arm_state(robot.get_observation())
        # straight from the follower, so this is what it is actually applying
        applied = robot.gravity_torques()
        tau = np.array([applied[name] for name in JOINT_NAMES])
        print()
        print_torque_table(pos, tau, measured)

        if cfg.dry_run:
            # nothing has called send_action yet, so the follower has no goal to dispatch
            announce(
                "\ndry_run: the arm was never floated, and nothing is commanding the motors "
                "yet, so `measured` reads near zero whatever the pose needs.",
                YELLOW,
            )
            resting = resting_on_stops(robot.config.joint_limits, pos, tau)
            if resting:
                announce(
                    f"{', '.join(resting)} are against the soft limit gravity pushes them into, "
                    "so the stops are carrying them here -- this pose cannot confirm the model. "
                    "Hold the arm somewhere mid-range and re-run to see torques it must earn.",
                    YELLOW,
                )
            return

        # the follower keeps carrying the arm through the ramp, so homing does not
        # have to be waited out before it can float
        homing = start_homing(robot, play_sounds) if cfg.home_on_start else None

        announce(
            f"Gravity compensation on (floating: kp={robot.config.compliant_kp}, kd={robot.config.compliant_kd}).",
            CYAN,
            speak="Gravity compensation on",
            play_sounds=play_sounds,
            bell=True,
        )
        announce(
            "  [up / right / l] lock   [down / left / f] float   [q / esc] stop", CYAN
        )
        if cfg.debug_temp:
            announce(
                "  temp columns: "
                + "  ".join(f"{i + 1}={n}" for i, n in enumerate(robot.motor_names)),
                CYAN,
            )

        interval = 1.0 / cfg.rate
        next_tick = time.perf_counter()
        started = time.perf_counter()
        next_temp_print = started
        ticks = 0
        lock_goal = None
        was_locked = None

        pushed = 0.0
        while not events["stop_recording"]:
            obs = robot.get_observation()
            pos, vel, measured = read_arm_state(obs)
            here = {f"{n}.pos": float(obs[f"{n}.pos"]) for n in robot.motor_names}
            if observations is not None and time.perf_counter() - pushed >= 1 / 30:
                pushed = time.perf_counter()
                observations.push_raw(
                    {f"{name}.{kind}": float(values[i])
                     for kind, values in (("pos", np.degrees(pos)), ("vel", vel), ("torq", measured))
                     for i, name in enumerate(JOINT_NAMES)},
                    {},
                )
            if np.abs(vel).max(initial=0.0) > cfg.max_vel_deg_s:
                announce(
                    f"\nJoint velocity exceeded {cfg.max_vel_deg_s:.0f} deg/s; stopping.",
                    YELLOW,
                )
                break

            if homing is not None and not homing.done:
                # the home ramp owns the goal and needs the position gains it started with
                pass
            else:
                if homing is not None:
                    homing()
                    homing = None

                locked = events["locked"]
                if locked and (locked != was_locked or lock_goal is None):
                    lock_goal = here
                # floating, the goal tracks the arm, so nothing springs back and locking
                # (or disconnect's home ramp) starts from where the arm is
                goal = lock_goal if locked else here
                robot.send_action(goal)

                if locked != was_locked:
                    # after the goal, never before: a spring that engages first pulls toward
                    # whatever the last goal happened to be
                    robot.set_compliant(not locked)
                    was_locked = locked
                    announce(
                        f"\n{'Locked' if locked else 'Floating'} at "
                        + ", ".join(f"{goal[f'{n}.pos']:.1f}" for n in JOINT_NAMES)
                        + " deg",
                        YELLOW if locked else GREEN,
                    )

                ticks += 1
                if cfg.log_every and ticks % cfg.log_every == 0:
                    # a joint that consistently reads heavier than it was told to pull needs
                    # its `scale` raised
                    applied = robot.gravity_torques()
                    tau = np.array([applied[name] for name in JOINT_NAMES])
                    state = "LOCK" if locked else "float"
                    print(
                        f"{format_row(f'{state} tau', tau)}\n"
                        f"{format_row('measured', measured)}",
                        # rewritten in place, except under debug_temp, where a cursor jumping back
                        # would clip the temperature block scrolling past
                        end="\n" if cfg.debug_temp else "\033[1A\r",
                        flush=True,
                    )

            if cfg.debug_temp and time.perf_counter() >= next_temp_print:
                next_temp_print += 1.0
                print_temperature_table(robot, time.perf_counter() - started)

            # clear it so it cannot be mistaken for a stop later
            events["exit_early"] = False

            next_tick += interval
            sleep = next_tick - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_tick = time.perf_counter()
    finally:
        print()
        announce("Stopping.", YELLOW)
        log_say("Stopping gravity compensation", play_sounds, blocking=True)
        if robot.is_connected:
            # a kp=0 joint ignores its goal, so disconnect()'s home ramp would do nothing
            # to it: hold the arm again before handing it over (a no-op if it never floated)
            robot.set_compliant(False)
            robot.disconnect()
        if stream is not None:
            stream.close()
        for camera in cameras.values():
            try:
                camera.disconnect()
            except Exception:  # noqa: BLE001 - shutting down
                pass
        if listener is not None:
            listener.stop()
        print("Done.")


if __name__ == "__main__":
    main()
