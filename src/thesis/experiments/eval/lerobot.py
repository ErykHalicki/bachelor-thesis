"""Rollouts on a LeRobot robot (`backend: lerobot`), real or simulated: deploying a model,
running a scripted expert, or teleoperating, each episode optionally recorded as a
LeRobotDataset.

The embodiment is pure config: `robot:` is a lerobot `RobotConfig` in data form, built by
thesis.envs.robots (configs/embodiment/). Observations and actions are mapped through
lerobot's feature helpers, so frames carry the dataset-column names training saw
(`observation.state`, `observation.images.<cam>`, `action`) on any embodiment.

What acts is `actor:` -- `{type: model}` (the default: the loaded checkpoint, in-process or
on `server:`), `{type: scripted, name: ..., ...}` (thesis.envs.scripted), `{type: teleop,
...}` (thesis.envs.teleop). A model's own `actor:` (how it picks a chunk: its policy, MPC,
tree search) is overridden by `{type: model, act: {...}}`. Every actor declares the keys it
reads (`requires`), and the
session refuses to start unless the robot provides them all (thesis.utils.spec): a scripted
expert reading privileged simulator state cannot be pointed at the real arm. Privileged
values reach the actor's frames only; nothing privileged is recorded.

`success:` is `human` (tagged from the terminal after each episode), `env` (the
simulator's own check, which only a simulator provides) or `none` (a demonstration session:
every kept episode counts). A robot that resets its own scene (a simulator) is not waited on
between episodes. With `success: env`, `end_on_success` ends an episode the moment the
simulator calls it solved, and `record_failures: false` discards a failed episode and redoes
it, so a demonstration dataset holds successes only.

Offline-first: main.py attaches the returned EvalResult afterwards, and the only wandb this
module touches is the active run's id, parked in the rollout dir so `eval.resume` can
reattach (None when wandb is off). Success is human-tagged from the terminal after each
episode.

Inference runs in-process by default; `server:` points it at scripts/serve.py instead, and
only the driver differs (see chunking.py).

Every eval key, and the session controls: docs/.agents/lerobot-eval-knobs.md
"""

import contextlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from ...utils.session import (
    CYAN,
    GREEN,
    YELLOW,
    announce,
    confirm,
    confirm_phrase,
    flush_pending_stdin,
    install_graceful_sigint_handler,
    prompt,
    quiet_console_logging,
)
from thesis.datasets.recording import OUTCOME_FEATURES, REWARD_FEATURE
from thesis.envs.robots import make_robot, observation_features, privileged_frame, provides, sensor_features
from thesis.utils.spec import check_requirements

from .base import EvalResult
from .chunking import RemoteDriver, make_driver

SLOW_TICK_WARN_FRACTION = 0.30


SESSION_LOG = "eval_session.json"


def read_session_log(record_root):
    """What an earlier session of this rollout dir recorded: its scored `episodes`, and the
    `wandb_run_id` a resume reattaches to so both halves score one run.

    Rewritten after every kept episode, so a session killed mid-episode still resumes with
    everything scored before it. A malformed log stops the resume rather than silently
    restarting the count and reporting a success rate over the wrong denominator.
    """
    if record_root is None:
        return {}
    path = Path(record_root) / SESSION_LOG
    if not path.exists():
        return {}
    log = json.loads(path.read_text())
    if not isinstance(log, dict) or not isinstance(log.get("episodes", []), list):
        raise ValueError(f"{path} is not a rollout session log")
    return log


def _save_session_log(record_root, rows, wandb_run_id):
    if record_root is None:
        return
    Path(record_root, SESSION_LOG).write_text(
        json.dumps({"wandb_run_id": wandb_run_id, "episodes": rows}, indent=2)
    )


def _concat_episode_videos(dataset_root, camera):
    """One real-time mp4 of every recorded episode of `camera`, concatenated in order.

    The dataset writer already encoded the episodes as h264 chunk files under
    videos/<camera>/; those share one encoder configuration, so ffmpeg's concat demuxer
    joins them by stream copy -- no re-encode, a few seconds for any length. A single
    chunk file is returned as-is. Returns the mp4 path, or None (no files, or ffmpeg
    missing for a multi-file join -- the dataset still holds every episode either way).
    """
    import subprocess
    import tempfile

    cam_dir = Path(dataset_root) / "videos" / camera
    files = sorted(cam_dir.rglob("*.mp4"))
    files = [f for f in files if "all_episodes" not in f.name]
    if not files:
        return None
    out = Path(dataset_root) / f"{camera.rsplit('.', 1)[-1]}_all_episodes.mp4"
    if len(files) == 1:
        return files[0]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as listing:
        for f in files:
            listing.write(f"file '{f.resolve()}'\n")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
             "-i", listing.name, "-c", "copy", str(out)],
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as err:
        print(f"could not concatenate {camera} episode videos ({err}); "
              f"the per-episode files remain under {cam_dir}")
        return files[0]
    finally:
        Path(listing.name).unlink(missing_ok=True)
    return out


class LeRobotEval:
    def __init__(self, cfg):
        self.cfg = cfg
        self.checkpoint_step = None

    def _make_driver(self, model, obs_features):
        """Local inference, or the remote server named by `server:` (see chunking.py)."""
        if not self.cfg.get("server"):
            return make_driver(model, self.cfg, obs_features)
        run = self.cfg.get("run")
        driver = RemoteDriver(self.cfg, obs_features, run)
        self.checkpoint_step = driver.checkpoint_step
        announce(
            f"Remote inference: {self.cfg.server} serving {run}"
            + (f" @ step {driver.checkpoint_step}" if driver.checkpoint_step else ""),
            CYAN,
        )
        announce(
            f"  execute_len={driver.execute_len}",
            CYAN,
        )
        return driver

    def _make_robot(self):
        return make_robot(OmegaConf.to_container(self.cfg.robot, resolve=True))

    def _make_actor(self, model, robot, action_names):
        """The actor `actor:` names, checked against what the robot provides."""
        spec = OmegaConf.to_container(self.cfg.actor, resolve=True) if self.cfg.get("actor") else {}
        kind = spec.pop("type", "model")
        features = observation_features(robot)
        if kind == "model":
            act = spec.pop("act", None)
            if act is not None:
                if not hasattr(model, "set_actor"):
                    raise ValueError(f"{type(model).__name__} has one way to act; it takes no "
                                     f"eval.actor.act")
                model.set_actor(act)
            actor = self._make_driver(model, features)
        elif kind == "scripted":
            from thesis.envs.scripted import make_scripted

            actor = make_scripted(spec.pop("name"), features, action_names, float(self.cfg.get("fps", 30)), **spec)
        elif kind == "teleop":
            from thesis.envs.teleop import TeleopActor

            actor = TeleopActor(spec, action_names)
        else:
            raise ValueError(f"unknown eval.actor type {kind!r}: model, scripted or teleop")
        env = f"robot '{getattr(robot, 'name', type(robot).__name__)}'"
        check_requirements(actor.requires, provides(robot), actor=f"the {kind} actor", env=env)
        if self._success_mode() == "env":
            check_requirements({"privileged.task_success"}, provides(robot), actor="eval.success=env", env=env)
        return actor

    def _success_mode(self):
        mode = str(self.cfg.get("success") or "human")
        if mode not in ("human", "env", "none"):
            raise ValueError(f"eval.success={mode!r}: human, env or none")
        return mode

    def _connected_robot(self):
        """The robot for this run, connected. A simulator kept from the previous run (see
        `run`) is reseeded, so every run scores the same scenes."""
        kept, self._kept = getattr(self, "_kept", None), None
        if kept is not None:
            if "privileged.reseed" in provides(kept):
                kept.reseed()
            return kept
        robot = self._make_robot()
        robot.connect()
        return robot

    def close(self):
        """Disconnect a simulator kept between runs."""
        kept, self._kept = getattr(self, "_kept", None), None
        if kept is not None:
            kept.disconnect()

    def run(self, model):
        """One rollout session. A simulator (a robot that resets its own scene) stays
        connected afterwards, so an eval repeated during training builds its scene once;
        `keep_sim: false` disconnects it, and a real robot is always disconnected."""
        robot = self._connected_robot()
        # a camera slower than the control loop can't feed every step; caught here
        # rather than as duplicated frames mid-episode
        cameras = getattr(getattr(robot, "config", None), "cameras", None) or {}
        fps = float(self.cfg.get("fps", 30))
        too_slow = {n: c.fps for n, c in cameras.items() if c.fps is not None and c.fps < fps}
        if too_slow:
            raise ValueError(
                f"cameras {too_slow} run below the control fps={fps}. "
                "Raise their fps in the embodiment config, or lower fps."
            )

        # imported here so this module stays importable without lerobot installed
        from ...utils.stream import (
            CameraPanel,
            LeRobotObservationPanel,
            TimeSeriesPanel,
            start_stream,
        )

        panels = []
        live_cameras = getattr(robot, "cameras", None) or {}
        if live_cameras and self.cfg.get("stream_cameras", True):
            panels.append(
                CameraPanel(
                    live_cameras,
                    height=int(self.cfg.get("stream_height", 360)),
                    fps=int(self.cfg.get("stream_fps", 15)),
                    quality=int(self.cfg.get("stream_quality", 95)),
                )
            )
        window = int(self.cfg.get("stream_metrics_window", 300))
        observations = None
        if self.cfg.get("stream_metrics", True):
            observations = LeRobotObservationPanel(window=window)
            panels.append(observations)
        latency = None
        if self.cfg.get("stream_latency", True):
            latency = TimeSeriesPanel(name="latency", window=window)
            panels.append(latency)
        stream = start_stream(panels, port=int(self.cfg.get("stream_port", 8090)))
        if stream is not None:
            announce(f"Watch the rollout: {stream.url}", CYAN)
        self._actor = None
        try:
            result = self._rollout(model, robot, observations, latency)
        finally:
            # before disconnect(): read_latest() raises once the cameras are gone
            if stream is not None:
                stream.close()
            # disconnect() drops torque and clears any latched motor fault; an impatient
            # repeat Ctrl-C interrupting it is how such a fault gets left stuck
            import signal

            previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
            try:
                if self._actor is not None:
                    try:
                        self._actor.close()
                    except Exception as err:  # noqa: BLE001 - never mask what ended the rollout
                        announce(f"actor did not close cleanly: {err}", YELLOW)
                try:
                    if (self.cfg.get("keep_sim", True)
                            and "privileged.reset_scene" in provides(robot)):
                        self._kept = robot
                    else:
                        robot.disconnect()
                except Exception as err:  # noqa: BLE001 - never mask what ended the rollout
                    announce(f"robot did not disconnect cleanly: {err}", YELLOW)
            finally:
                signal.signal(signal.SIGINT, previous)
        self.offer_push()
        return result

    def _pause_listener(self, listener):
        """TerminalKeyListener holds stdin in no-echo cbreak mode; pause it around
        prompts so typed characters show up."""
        from lerobot.utils.keyboard_input import TerminalKeyListener

        if isinstance(listener, TerminalKeyListener):
            listener.stop()
            return lambda: listener.start()
        return lambda: None

    def _ask(self, listener, robot, text, drop_torque=False):
        """Prompt with the listener paused and stale keys flushed. `drop_torque` is for
        open-ended prompts on an idle arm (an enabled-but-uncommanded motor faults on
        its own comm-timeout); it must stay False while a homing ramp is commanding."""
        resume = self._pause_listener(listener)
        # is_connected, here and again after the prompt: a robot that dropped out is
        # handled by the rollout loop, and must not turn a prompt into a traceback.
        can_torque = (
            drop_torque
            and robot.is_connected
            and hasattr(robot, "disable_torque")
            and hasattr(robot, "enable_torque")
        )
        if can_torque:
            robot.disable_torque()
        flush_pending_stdin()
        answer = prompt(text).strip().lower()
        if can_torque and robot.is_connected:
            robot.enable_torque()
        resume()
        return answer

    def _recover_robot(self, robot, err, play_sounds):
        """Bring the robot back after it dropped out mid-episode, returning whether it
        came back.

        `eval.robot_recovery_attempts` bounds the tries; 0 ends the session on the first
        drop. A robot that can rebuild its motor link alone -- b601's follower process,
        whose cameras never went down with it -- does that, since a full reconnect costs
        seconds of camera startup it does not need.
        """
        attempts = int(self.cfg.get("robot_recovery_attempts", 3) or 0)
        delay = float(self.cfg.get("robot_recovery_delay_s", 2.0))
        reason = robot.follower_error() if hasattr(robot, "follower_error") else None
        announce(f"Robot dropped out mid-episode: {reason or err}", YELLOW,
                 speak="Robot fault", play_sounds=play_sounds)
        for attempt in range(1, attempts + 1):
            time.sleep(delay)
            announce(f"  reconnecting ({attempt}/{attempts})...", YELLOW)
            try:
                if hasattr(robot, "restart_follower_process"):
                    robot.restart_follower_process()
                else:
                    with contextlib.suppress(Exception):
                        robot.disconnect()
                    robot.connect()
            except Exception as e:  # noqa: BLE001 - whatever it is, it gets another try
                err = e
                continue
            if robot.is_connected:
                announce("  robot is back; redoing the episode.", CYAN,
                         speak="Robot back", play_sounds=play_sounds)
                return True
        announce(f"  robot did not come back ({err}); stopping here. Everything scored so "
                 "far is saved, and eval.resume picks the session up.", YELLOW,
                 speak="Robot lost", play_sounds=play_sounds)
        return False

    @staticmethod
    def _hold_action(frame, action_names, obs_features):
        """The raw action that holds this arm where it stands.

        These followers command absolute joint targets, so holding means re-commanding the
        pose already measured, matched by feature name. A dimension the observation does
        not report -- a velocity action on a mobile base, say -- is relative and holds at
        zero instead.
        """
        names = list(obs_features["observation.state"]["names"])
        state = np.asarray(frame["observation.state"], dtype=np.float32)
        at = {name: i for i, name in enumerate(names)}
        return np.array([state[at[n]] if n in at else 0.0 for n in action_names],
                        dtype=np.float32)

    def _writer_kwargs(self, robot):
        from lerobot.configs.video import RGBEncoderConfig

        cfg = self.cfg
        vcodec = cfg.get("record_vcodec")
        preset = cfg.get("record_preset")
        writer_threads = cfg.get("record_image_writer_threads")
        if writer_threads is None:
            writer_threads = len(getattr(getattr(robot, "config", None), "cameras", None) or {})
        return dict(
            image_writer_threads=int(writer_threads),
            image_writer_processes=int(cfg.get("record_image_writer_processes") or 0),
            encoder_threads=cfg.get("record_encoder_threads"),
            streaming_encoding=bool(cfg.get("record_streaming_encoding", True)),
            encoder_queue_maxsize=int(cfg.get("record_encoder_queue_maxsize") or 30),
            # a full queue drops the whole row, every camera and the state (the fork never drops one
            # camera's frame alone, which would shift its video): waiting would stall the control loop
            encoder_drop_on_full=True,
            rgb_encoder=RGBEncoderConfig(vcodec=vcodec, preset=preset) if vcodec else None,
            image_suffix=f".{cfg.get('record_image_format', 'jpg')}",
            jpeg_quality=int(cfg.get("record_jpeg_quality", 90)),
        )

    def _open_recorder(self, robot, actor, features, fps):
        """(recorder, root) for this session, (None, None) when nothing is recorded.

        With `repo_id` the dataset is a named one that grows over many sessions: kept under
        the lerobot home (or `record_root`), resumed in place, checked against the robot
        settings it was recorded under, and offered to the Hub at the end. Without, each
        session writes its own rollout folder, which `resume` can continue.
        """
        import os

        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        cfg = self.cfg
        resume_from = cfg.get("resume")
        if not cfg.get("record_dataset", True):
            if resume_from:
                raise ValueError(
                    "eval.resume needs eval.record_dataset=true: an interrupted session is "
                    "resumed from the rollout dataset it left on disk."
                )
            return None, None
        # errors-only for the SVT codecs, whose per-encode config banner goes out over
        # their own fprintf and so escapes quiet_console_logging
        os.environ.setdefault("SVT_LOG", "1")
        # resuming reaches the Hub client, which re-enables progress bars unless this is set
        os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
        try:
            # save_episode's parquet write runs a datasets.Map with a progress bar
            import datasets

            datasets.disable_progress_bars()
        except Exception:  # noqa: BLE001 - cosmetic only
            pass
        writer = self._writer_kwargs(robot)
        repo_id = cfg.get("repo_id")
        if repo_id:
            from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
            from lerobot.utils.constants import HF_LEROBOT_HOME

            from thesis.datasets.recording import archive_dataset_root, control_differences, recording_settings

            root = Path(cfg.get("record_root") or HF_LEROBOT_HOME / repo_id)

            def create():
                return LeRobotDataset.create(repo_id, int(round(fps)), root=root, robot_type=robot.name,
                                             features=features, use_videos=True, **writer)

            if not root.exists():
                recorder = create()
            else:
                # an incomplete folder fails metadata loading the same way a corrupt one does
                try:
                    LeRobotDatasetMetadata(repo_id, root=root)
                except Exception as err:  # noqa: BLE001
                    print(f"\nFound an existing folder at {root}, but couldn't read its metadata: {err}")
                    print("That folder is either an incomplete leftover or a real dataset whose metadata "
                          "is temporarily unreadable, and the two look identical from here.")
                    if not confirm("Move it aside and start a fresh recording?"):
                        raise SystemExit("Leaving the existing folder in place.") from err
                    archive_dataset_root(root)
                    recorder = create()
                else:
                    recorder = LeRobotDataset.resume(repo_id, root=str(root), **writer)
            settings = recording_settings(robot, getattr(actor, "teleop", None))
            differences = control_differences(recorder.meta.robot_config, settings)
            if differences:
                announce(
                    f"This dataset's episodes were recorded with different {', '.join(differences)}. "
                    "Appending mixes control regimes: the same action produces a different state "
                    "under each, which no policy trained on the mix can tell apart.", YELLOW,
                )
                if not confirm("Append anyway?"):
                    raise SystemExit("Not appending. Start a separate dataset, or restore the settings.")
            elif recorder.meta.robot_config is None:
                recorder.meta.robot_config = settings
            announce(f"Recording {repo_id} at {root} ({recorder.num_episodes} episodes so far)", CYAN)
            return recorder, root
        if resume_from:
            root = Path(resume_from)
            if not (root / "meta").is_dir():
                raise ValueError(f"eval.resume={root} holds no rollout dataset to resume.")
            recorder = LeRobotDataset.resume("local/eval_rollouts", root=root, **writer)
        else:
            root = Path(cfg.get("record_root") or Path("outputs/rollouts") / time.strftime("%Y%m%d_%H%M%S"))
            recorder = LeRobotDataset.create("local/eval_rollouts", fps=int(round(fps)), features=features,
                                             root=root, **writer)
        announce(f"Recording rollouts to {root}", CYAN)
        return recorder, root

    def offer_push(self):
        """After a named recording session: compare with the Hub copy and push if approved.
        A push that only adds episodes takes a plain yes; anything that could destroy
        episodes existing only on the Hub takes the typed confirmation."""
        pending, self._pending_push = getattr(self, "_pending_push", None), None
        if pending is None:
            return
        recorder, repo_id, recorded = pending
        if str(self.cfg.get("push_to_hub", "ask")) == "never" or recorder.num_episodes == 0:
            return
        from thesis.datasets.hub import compare_with_hub, describe_hub_comparison

        comparison = compare_with_hub(recorder, repo_id)
        print()
        for line in describe_hub_comparison(comparison, repo_id, recorded):
            print(line)
        if comparison.safe_to_push:
            approved = confirm("Upload to the Hub now?")
        else:
            approved = confirm_phrase("Uploading anyway can destroy data that exists only on the Hub.", "overwrite")
        if approved:
            recorder.push_to_hub(private=bool(self.cfg.get("private", False)))
        else:
            print(f"Skipping upload. The local dataset is untouched at {recorder.root}.")

    def _rollout(self, model, robot, observations=None, latency=None):
        from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features
        from lerobot.utils.keyboard_input import init_keyboard_listener
        from lerobot.utils.robot_utils import precise_sleep

        cfg = self.cfg
        obs_features = sensor_features(robot)
        action_features = hw_to_dataset_features(robot.action_features, "action")
        action_names = action_features["action"]["names"]
        actor = self._make_actor(model, robot, action_names)
        if hasattr(actor, "connect"):
            actor.connect()
        self._actor = actor
        success_mode = self._success_mode()
        self_resetting = "privileged.reset_scene" in provides(robot)
        operator_resets = getattr(actor, "drives_resets", False) and not self_resetting
        visual = getattr(actor, "visual", None)
        if visual is None:
            visual = {k for k, f in obs_features.items() if f["dtype"] in ("video", "image")}

        fps = float(cfg.get("fps", 30))
        control_fps = float(cfg.get("control_fps") or fps)
        every = round(control_fps / fps)
        if every < 1 or abs(every * fps - control_fps) > 1e-6:
            raise ValueError(f"eval.control_fps={control_fps:g} must be a whole multiple of fps={fps:g}")
        if every > 1 and not getattr(actor, "drives_resets", False):
            raise ValueError("eval.control_fps above fps is for teleoperation: a policy acts once per recorded frame")
        episodes = int(cfg.get("episodes", 10))
        max_steps = cfg.get("max_episode_steps", 600)
        max_steps = None if max_steps is None else int(max_steps)
        play_sounds = bool(cfg.get("speak", False))
        # a simulator advances by exactly one control period per action, whatever the wall
        # clock did, so pacing it to real time only waits; `realtime` forces either way
        # TODO: mirror experiments/agent/controller.py: tick and record every frame at fps on a
        # control thread while the policy infers, so a sim keeps stepping (arm holding) and a
        # real arm's frames don't skip what happened during a slow prediction. Also read success
        # rates back from the dataset's next.success instead of the SESSION_LOG sidecar.
        realtime = cfg.get("realtime")
        if realtime is None:
            realtime = not any(k.startswith("privileged.") for k in provides(robot))
        can_home = bool(cfg.get("home_between_episodes", True)) and hasattr(robot, "go_home")
        profile = open(cfg.profile_log, "w") if cfg.get("profile_log") else None

        if observations is not None:
            observations.track_features(obs_features, action_names)
        metric_stride = max(1, round(fps / float(cfg.get("stream_metrics_fps", 10))))

        # recorded as a real LeRobotDataset; the writer's per-episode h264 becomes the
        # wandb video and nothing buffers in RAM. Privileged values are never recorded
        # an episode's verdict in LeRobot's own next.done / next.success on its last frame, and a
        # simulator's per-frame judgement in next.reward; a dataset begun without them stays so
        outcome_features = {} if success_mode == "none" else dict(OUTCOME_FEATURES)
        if success_mode == "env":
            outcome_features |= REWARD_FEATURE
        recorder, record_root = self._open_recorder(robot, actor, {**obs_features, **action_features,
                                                                   **outcome_features}, fps)
        outcome_cols = set(outcome_features) & set(recorder.features) if recorder is not None else set()
        named = bool(cfg.get("repo_id")) and recorder is not None
        task = str(cfg.get("record_task") or ("" if cfg.get("task_picker") else "eval rollout")) or None
        tasks_seen = [task] if task else []

        quiet_console_logging()
        listener, events = init_keyboard_listener()
        install_graceful_sigint_handler(events)

        def home():
            from ...utils.homing import start_homing
            return start_homing(robot, play_sounds)

        def ready():
            """Wait for the actor to be ready for the next episode (a leader arm brought home)."""
            if hasattr(actor, "wait_ready") and not actor.wait_ready(events, play_sounds):
                events["stop_recording"] = True
            events["exit_early"] = False

        def tick(frame):
            """One control tick: the actor's action sent to the robot; returns it."""
            action = actor.step(frame)
            robot.send_action({name: float(a) for name, a in zip(action_names, action, strict=True)})
            return action

        from ...utils.wandb import active_run_id

        run_id = active_run_id()
        log_root = None if named else record_root
        rows = read_session_log(record_root).get("episodes", []) if cfg.get("resume") and not named else []
        _save_session_log(log_root, rows, run_id)
        videos = {}
        if rows:
            done = sum(bool(r["success"]) for r in rows)
            announce(f"Resuming at episode {len(rows) + 1}/{episodes} "
                     f"({done}/{len(rows)} successful so far)", CYAN)
        if model is not None:
            model.eval()
        ep = recorder.num_episodes if named else len(rows)
        recorded = 0
        if named and ep >= episodes:
            announce(f"{cfg.repo_id} already has {ep} of {episodes} episodes, so there is nothing to "
                     "record. Raise eval.episodes to collect more.", YELLOW)
            events["stop_recording"] = True
        try:
            if can_home and not events["stop_recording"]:
                # the first episode starts from the zero pose too, not wherever the arm powered up
                home()()
                ready()
            first = True
            while ep < episodes and not events["stop_recording"]:
                if cfg.get("task_picker") and not (cfg.get("repeat_task") and task):
                    from ...utils.session import pick_task

                    resume_listener = self._pause_listener(listener)
                    flush_pending_stdin()
                    torque = robot.is_connected and hasattr(robot, "disable_torque")
                    if torque:
                        robot.disable_torque()
                    task = pick_task(tasks_seen, task)
                    if torque:
                        robot.enable_torque()
                    resume_listener()
                    if task not in tasks_seen:
                        tasks_seen.append(task)
                if not (self_resetting or operator_resets):
                    self._ask(listener, robot,
                              f"[episode {ep + 1}/{episodes}] reset the scene, then press ENTER ",
                              drop_torque=True)
                announce(
                    f"Episode {ep + 1}/{episodes}" + (f": {task}" if task and named else ""), CYAN,
                    speak=f"Episode {ep + 1}", play_sounds=play_sounds, bell=True,
                )
                if first:
                    announce("  [n / right] end episode   [r / left] discard & redo"
                             "   [q / esc] stop", CYAN)
                    first = False
                actor.reset(lambda frame: self._hold_action(frame, action_names, obs_features))
                events["exit_early"] = False
                steps, slow, ticks, t_start = 0, 0, 0, time.perf_counter()
                fault, frame = None, None
                end_on_success = success_mode == "env" and bool(cfg.get("end_on_success", False))
                while not (events["exit_early"] or events["rerecord_episode"] or events["stop_recording"]):
                    if getattr(actor, "done", False):
                        break
                    if end_on_success and steps and robot.task_success():
                        break
                    records = ticks % every == 0
                    if records and max_steps is not None and steps >= max_steps:
                        break
                    t0 = t_obs = time.perf_counter()
                    try:
                        if records:
                            frame = build_dataset_frame(obs_features, robot.get_observation(), "observation")
                            t_obs = time.perf_counter()
                        action = tick(frame | privileged_frame(robot, actor.requires))
                        t_pred = time.perf_counter()
                    except Exception as err:  # noqa: BLE001 - only a dropped robot is ours
                        # Anything raised while the robot is still up is a real failure
                        # (a driver/server error, a bad action); what this catches is the
                        # hardware going away mid-episode, handled below.
                        if robot.is_connected:
                            raise
                        fault = err
                        break
                    ticks += 1
                    if records:
                        steps += 1
                        if recorder is not None:
                            outcome = {k: np.array([False]) for k in outcome_cols if k != "next.reward"}
                            if "next.reward" in outcome_cols:
                                outcome["next.reward"] = np.array([float(robot.task_success())], dtype=np.float32)
                            recorder.add_frame({**frame, "action": np.asarray(action, dtype=np.float32),
                                                "task": task or "eval rollout"} | outcome)
                        if observations is not None and steps % metric_stride == 0:
                            observations.push_step(frame, action)
                    if latency is not None and hasattr(actor, "take_latency"):
                        spans = actor.take_latency()
                        if spans:
                            latency.push({f"replan.ms/{k}": v * 1e3 for k, v in spans.items()})
                    elapsed = time.perf_counter() - t0
                    if profile:
                        profile.write(
                            f"step={steps} obs={t_obs - t0:.4f} "
                            f"predict={t_pred - t_obs:.4f} tick={elapsed:.4f}\n"
                        )
                    slow += realtime and elapsed > 1 / control_fps
                    if realtime:
                        precise_sleep(max(0.0, 1 / control_fps - elapsed))
                events["exit_early"] = False
                if fault is not None:
                    # The arm stopped being commanded part-way through, so the episode is
                    # not a rollout of anything; drop it and redo it on a robot that is
                    # back, or end the session cleanly on one that is not.
                    if recorder is not None and recorder.has_pending_frames():
                        recorder.clear_episode_buffer()
                    if self._recover_robot(robot, fault, play_sounds):
                        # The stopped arm fell where it stood; walk it back to zero before
                        # the operator resets the scene around it.
                        if can_home:
                            try:
                                home()()
                            except Exception as err:  # noqa: BLE001 - as in the step loop
                                if robot.is_connected:
                                    raise
                                announce(f"homing after the fault failed: {err}", YELLOW)
                            ready()
                        continue
                    events["stop_recording"] = True
                    break
                if ticks and slow / ticks > SLOW_TICK_WARN_FRACTION:
                    announce(
                        f"Control rate: {slow}/{ticks} ticks ran slower than {control_fps:g} Hz; "
                        f"the actor saw a slower world than the recording's.", YELLOW,
                    )

                # judged before homing: a simulator puts its scene back on the next observation
                succeeded = robot.task_success() if success_mode == "env" else None
                report = robot.episode_report() if hasattr(robot, "episode_report") else None
                if (operator_resets and recorder is not None and not events["stop_recording"]
                        and (ep + 1 < episodes or events["rerecord_episode"])):
                    # the operator puts the scene back with the arm itself; nothing is recorded
                    announce("Reset the scene, then press [n / right] when it is ready.", YELLOW,
                             speak="Reset the scene", play_sounds=play_sounds)
                    while not (events["exit_early"] or events["stop_recording"]):
                        t0 = time.perf_counter()
                        tick(None)
                        precise_sleep(max(0.0, 1 / control_fps - (time.perf_counter() - t0)))
                    events["exit_early"] = False
                finish_homing = home() if can_home and not events["stop_recording"] else None
                discard = events["rerecord_episode"]
                events["rerecord_episode"] = False
                if succeeded is False and not cfg.get("record_failures", True) and not discard:
                    announce(f"  episode {ep + 1} failed; redoing it (record_failures is off)", YELLOW)
                    discard = True
                tag = ""
                if not discard and success_mode == "human":
                    tag = self._ask(listener, robot,
                                    "success? [y/N] (r = discard & redo, q = tag failure and stop): ")
                    discard = tag == "r"
                    succeeded = tag == "y"
                if discard:
                    announce("Discarding episode.", YELLOW, speak="Discarding",
                             play_sounds=play_sounds)
                    if recorder is not None and recorder.has_pending_frames():
                        recorder.clear_episode_buffer()
                else:
                    rows.append({
                        "episode": ep,
                        "success": succeeded,
                        "steps": steps,
                        "seconds": round(time.perf_counter() - t_start, 1),
                    } | ({"report": report} if report else {}))
                    if recorder is not None and recorder.has_pending_frames():
                        # encoding runs now, while the arm homes and the operator resets the scene
                        if "next.done" in outcome_cols and succeeded is not None:
                            buffer = recorder.writer.episode_buffer
                            buffer["next.done"][-1] = np.array([True])
                            buffer["next.success"][-1] = np.array([bool(succeeded)])
                        recorder.save_episode()
                        recorded += 1
                    _save_session_log(log_root, rows, run_id)
                    if named:
                        from thesis.datasets.recording import recorded_duration

                        announce(f"Saved episode {recorder.num_episodes}/{episodes} (task: \"{task}\") -- "
                                 f"{recorded_duration(recorder)} recorded", GREEN)
                    elif success_mode != "human":
                        announce(f"  episode {ep + 1}: "
                                 + ("success" if succeeded else "failure" if succeeded is not None else "kept")
                                 + (f"  {report}" if report else ""), CYAN)
                    if tag == "q":
                        events["stop_recording"] = True
                    ep += 1
                if finish_homing is not None:
                    try:
                        finish_homing()
                    except Exception as err:  # noqa: BLE001 - as in the step loop above
                        if robot.is_connected:
                            raise
                        if not self._recover_robot(robot, err, play_sounds):
                            events["stop_recording"] = True
                    if ep < episodes and not events["stop_recording"]:
                        ready()
        finally:
            finalized = False
            if recorder is not None:
                try:
                    if recorder.has_pending_frames():
                        recorder.clear_episode_buffer()
                    recorder.finalize()
                    finalized = True
                except Exception as err:  # noqa: BLE001 - never lose the eval over the recording
                    announce(f"dataset finalize failed: {err}", YELLOW)
            if listener is not None:
                listener.stop()
            if profile is not None:
                profile.close()
            if named:
                if finalized:
                    self._pending_push = (recorder, str(cfg.repo_id), recorded)
                else:
                    print(f"\nSkipping upload: the local dataset at {record_root} did not finalize "
                          "cleanly, so what is on disk may be incomplete. Check it before pushing.")

        if recorder is not None and rows:
            announce(f"Dataset: {record_root} ({len(rows)} episodes this session)", CYAN)
            if not named:
                for col in sorted(visual):
                    out = _concat_episode_videos(record_root, col)
                    if out is not None:
                        videos[col.rsplit(".", 1)[-1]] = str(out)
        if tasks_seen and named:
            print("Tasks recorded:\n" + "\n".join(f"  - {t}" for t in tasks_seen))

        succ = [r["success"] for r in rows if r["success"] is not None]
        metrics = {
            "success_rate": 100.0 * sum(succ) / max(1, len(succ)),
            "episodes": len(rows),
            "mean_episode_steps": float(np.mean([r["steps"] for r in rows])) if rows else 0.0,
        }
        return EvalResult(metrics=metrics, videos=videos, episodes=rows)
