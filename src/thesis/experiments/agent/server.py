"""The robot agent harness: one long-lived server per robot that clients drive episode by
episode through the `agent` session kind (api.py is the contract).

    python main.py run=agent_genesis                      # Genesis, served on :8765
    python main.py run=agent_genesis eval=b601_genesis_small

It is a server rather than a library because three things must outlive any one client: the
robot connection (the real follower homes whenever it connects), the code namespace (it
persists across calls within an episode), and the recorder (every client's episodes are
recorded the same way). A client that drops loses nothing: its motion stops, and the next
client to connect resumes the same episode and namespace.

The pieces:
    Controller (controller.py)  the control thread, sole owner of the robot, holding still
                                 whenever nothing is queued, recording every tick
    Arm (arm.py)                 the `arm` API, show() and done(), as sandbox handlers
    Sandbox (utils/sandbox.py)   the subprocess the model's code runs in
    Harness (here)               the episode lifecycle and the transcript

Episodes are recorded as a LeRobotDataset at `agent.record_root`, in robot time: only the
ticks that execute a motion become frames, so the model's thinking never does (a sim is
frozen meanwhile; a real arm holds). The transcript rides in the `language_events` column,
each row on the next recorded frame after it fired: the system prompt (SYSTEM_PROMPT) and
the task first, then each call and its result; rows after the last motion land on one
final held frame. Robot time is implicit: frames / fps, and a call's share is the frame gap
between its assistant and tool rows. What the frames cannot show, wall-clock time, is logged
per call: `elapsed_s` (its run time) and `think_s` (the gap since the previous result). A show() is stored as a reference
(frame, camera, crop), since its pixels are already in the video. The tool schema goes in
meta/info.json, the goal image once per episode under goals/, and each episode's outcome
in agent_episodes.jsonl beside the dataset.

Watching: a second session kind, `watch`, serves `watch(generation, cursor)` without taking
the episode lock, so it answers while a call runs: the latest frames of the model's cameras
and the episode's live log since `cursor` (the task and first views, the reply as the
runner streams it in through `live()`, each call's code, result and show()n views, the
outcome). Nothing in the live log is recorded; debug/agent_live.py draws it.

Resets: a simulator that resets its own scene (`privileged.reset_scene`) does so on
go_home(); a real arm homes and the operator resets the scene, confirming with ENTER at
the server's console (`agent.operator_reset`, by default on for robots without a reset).
"""

import json
import threading
import time
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from thesis.envs.robots import make_robot, provides, sensor_features
from thesis.utils import wire
from thesis.utils.kinematics import REPO_ROOT

from .api import CALL_LIMITS, EXECUTE_CODE_SCHEMA, NAMESPACE_DOC, SYSTEM_PROMPT
from .arm import Arm, downscale
from .controller import EVENTS_FEATURE, Controller

DEFAULTS = {
    "host": "0.0.0.0",
    "port": 8765,
    "effector": "arm",
    "cameras": None,
    "record": True,
    "record_root": None,
    "repo_id": "local/agent_sessions",
    "max_joint_speed_deg_s": 45.0,
    "min_move_s": 0.3,
    "settle_s": 0.2,
    "gripper_s": 1.2,
    "max_wait_s": 30.0,
    "show_max_side": 672,
    "goal_camera": "zed_left",
    "operator_reset": None,
    "save_aborted": True,
    "task_notes": None,
    **CALL_LIMITS,
}

EPISODE_LOG = "agent_episodes.jsonl"
THINK_OPEN, THINK_CLOSE = "<think>\n", "\n</think>\n\n"


def _row(role, content=None, tool_calls=None):
    """One language_events row. The fork's row has no `reasoning` field, so log_message folds
    a turn's reasoning into its content as a leading <think>...</think> block (THINK_OPEN)."""
    return {"role": role, "content": content, "style": None, "camera": None, "tool_calls": tool_calls}


def _joined(text):
    """A string, or one sent in pieces (the wire caps one string at 16 KB)."""
    if text is None or isinstance(text, str):
        return text
    return "".join(str(t) for t in text)


def _capped(text, limit):
    """`text` cut to `limit` characters, saying how much was cut (the wire caps one string at 16 KB)."""
    if text is None or len(text) <= limit:
        return text
    return text[:limit] + f"\n[harness] output truncated: {len(text) - limit} more characters"


def _writer_kwargs(eval_cfg, robot):
    """The recorder settings the rollout backend uses (experiments/eval/lerobot.py)."""
    from lerobot.configs.video import RGBEncoderConfig

    vcodec = eval_cfg.get("record_vcodec")
    threads = eval_cfg.get("record_image_writer_threads")
    if threads is None:
        threads = len(getattr(getattr(robot, "config", None), "cameras", None) or {})
    return dict(
        image_writer_threads=int(threads),
        image_writer_processes=int(eval_cfg.get("record_image_writer_processes") or 0),
        encoder_threads=eval_cfg.get("record_encoder_threads"),
        streaming_encoding=bool(eval_cfg.get("record_streaming_encoding", True)),
        rgb_encoder=RGBEncoderConfig(vcodec=vcodec) if vcodec else None,
        image_suffix=f".{eval_cfg.get('record_image_format', 'jpg')}",
        jpeg_quality=int(eval_cfg.get("record_jpeg_quality", 90)),
    )


class Harness:
    """The robot, its control thread, the sandbox and the recorder, and the episode they
    share. Its public methods are what the `agent` session serves (api.py)."""

    def __init__(self, root_cfg):
        from thesis.utils.kinematics import Chain
        from thesis.utils.sandbox import Sandbox

        opts = dict(DEFAULTS)
        opts.update(OmegaConf.to_container(root_cfg.get("agent") or {}, resolve=True) or {})
        self.opts = opts
        eval_cfg = root_cfg.eval
        robot_raw = OmegaConf.to_container(eval_cfg.robot, resolve=True)
        effectors = robot_raw.get("effectors") or {}
        if opts["effector"] not in effectors:
            raise ValueError(f"agent.effector={opts['effector']!r} is not among the robot config's "
                             f"effectors {sorted(effectors)}")
        effector = effectors[opts["effector"]]
        self.chain = Chain.from_config(effector)
        self.fps = float(eval_cfg.get("fps", 30))

        self.robot = make_robot(robot_raw)
        self.robot.connect()
        try:
            self._build(root_cfg, effector, robot_raw, Sandbox)
        except BaseException:
            self.robot.disconnect()
            raise

    def _build(self, root_cfg, effector, robot_raw, Sandbox):
        from lerobot.utils.feature_utils import hw_to_dataset_features

        opts, robot = self.opts, self.robot
        self.provides = provides(robot)
        self.self_resetting = "privileged.reset_scene" in self.provides
        operator = opts.get("operator_reset")
        self.operator_reset = (not self.self_resetting) if operator is None else bool(operator)
        obs_features = sensor_features(robot)
        all_cameras = [k.removeprefix("observation.images.") for k in obs_features
                       if k.startswith("observation.images.")]
        cameras = opts.get("cameras")
        if cameras:
            missing = sorted(set(cameras) - set(all_cameras))
            if missing:
                raise ValueError(f"agent.cameras {missing} are not on the robot (it has {all_cameras})")
        self.cameras = list(cameras) if cameras else all_cameras
        action_features = hw_to_dataset_features(robot.action_features, "action")
        action_names = list(action_features["action"]["names"])
        missing = [k for k in [*self.chain.keys, (effector.get("gripper") or {}).get("key")]
                   if k is not None and k not in action_names]
        if missing:
            raise ValueError(f"effector keys {missing} are not actions of robot {robot.name} ({action_names})")

        self.record_root = None
        self.recorder = None
        if opts.get("record", True):
            self.recorder, self.record_root = self._open_recorder(
                root_cfg.eval, {**obs_features, **action_features, "language_events": EVENTS_FEATURE})

        self.controller = Controller(robot, self.fps, obs_features, action_names, self.recorder,
                                     sim=self.self_resetting)
        shapes = {k.removeprefix("observation.images."): v["shape"] for k, v in obs_features.items()
                  if k.startswith("observation.images.")}
        self.arm = Arm(self.controller, self.chain, effector, self.cameras, opts,
                       stereo=self._stereo(robot_raw, shapes), calibration=self._calibration(effector))
        self.sandbox = Sandbox(self.arm.handlers(), preamble="import numpy as np",
                               timeout_s=float(opts.get("exec_timeout_s", 120.0)))
        self.lock = threading.RLock()
        self.active = False
        self.task = None
        self.episode_index = self.recorder.num_episodes if self.recorder is not None else 0
        self.goal_path = None
        self.started_at = None
        self.last_return = None
        self.calls = 0
        self.seed = None
        self.live_lock = threading.Lock()
        self.live_log, self.live_generation = [], 0

    def _calibration(self, effector):
        """{camera: {K, pose, link}} for the cameras whose intrinsics and pose the robot knows
        (robot.camera_calibration(): a sim does, a real rig once they are measured), fixed in
        the base frame or mounted on the effector's tool link. For arm.camera_pose() and the
        functions built on it."""
        get = getattr(self.robot, "camera_calibration", None)
        if get is None:
            return {}
        return {name: cal for name, cal in get().items()
                if name in self.cameras and cal.get("link") in (None, effector.get("tool_link"))}

    def _stereo(self, robot_raw, shapes):
        """The robot config's `stereo:` block ({left camera: {right, calibration or pinhole,
        matcher options}}) as {left: (right, Stereo)}, for arm.depth(). `calibration` is a ZED
        .conf file; `pinhole: {fov, baseline}` is a simulated pair. Depth is computed on request
        in the model's code; it is never shown to the model or recorded. With `server:` the
        matcher runs on that machine's `scripts/serve.py`. It is loaded and run once here
        unless `warmup: false`, so the first arm.depth() is fast."""
        from thesis.utils.stereo import Stereo

        def resolve(p):
            p = Path(p)
            return p if p.is_absolute() else REPO_ROOT / p

        out = {}
        for left, spec in (robot_raw.get("stereo") or {}).items():
            spec = dict(spec)
            right = spec.pop("right")
            calibration, pinhole = spec.pop("calibration", None), spec.pop("pinhole", None)
            warmup = spec.pop("warmup", True)
            if left not in self.cameras or right not in shapes:
                continue
            height, width = (int(n) for n in shapes[left][:2])
            if pinhole:
                stereo = Stereo.from_pinhole(width, height, **pinhole, **spec)
            else:
                stereo = Stereo.from_zed_conf(resolve(calibration), width, height, **spec)
            if warmup:
                stereo.warmup()
            out[left] = (right, stereo)
        return out

    def _open_recorder(self, eval_cfg, features):
        import os

        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        os.environ.setdefault("SVT_LOG", "1")
        os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
        repo_id = str(self.opts.get("repo_id") or "local/agent_sessions")
        root = Path(self.opts.get("record_root") or Path("outputs/agent") / time.strftime("%Y%m%d_%H%M%S"))
        writer = _writer_kwargs(eval_cfg, self.robot)
        if (root / "meta").is_dir():
            recorder = LeRobotDataset.resume(repo_id, root=str(root), **writer)
        else:
            recorder = LeRobotDataset.create(repo_id, int(round(self.fps)), root=root, robot_type=self.robot.name,
                                             features=features, use_videos=True, **writer)
        recorder.meta.tools = [EXECUTE_CODE_SCHEMA]
        return recorder, root

    # helpers

    def _status_line(self):
        try:
            s = self.arm.state()
        except Exception as err:  # noqa: BLE001 - a status line must always come back
            return f"status unavailable: {err}"
        episode = f"episode {self.episode_index}" if self.active else "no active episode"
        gripper = "n/a" if s["gripper"] is None else f"{s['gripper']:.2f}"
        return (f"{episode} | gripper {gripper} (1 open) | fingertip xyz "
                f"{s['tcp']['xyz']} m rpy {s['tcp']['rpy']} deg")

    def _views(self):
        obs, _ = self.controller.latest_observation()
        max_side = int(self.opts["show_max_side"])
        return [{"label": cam, "image": downscale(np.asarray(obs[cam], dtype=np.uint8), max_side)}
                for cam in self.cameras]

    def _sim_goal(self):
        camera = self.opts.get("goal_camera")
        key = f"privileged.goal_image.{camera}"
        if not camera or key not in self.provides:
            return None
        return self.controller.call(lambda robot: np.array(robot.privileged_observation()[key], copy=True))

    def _save_goal(self, goal):
        if goal is None or self.record_root is None:
            return None
        from PIL import Image

        rel = f"goals/episode_{self.episode_index:06d}.png"
        path = Path(self.record_root) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(goal).save(path)
        return rel

    def _surface_control_error(self):
        err = self.controller.take_error()
        return None if err is None else f"[harness] the control thread hit an error and stopped the arm: {err!r}"

    def _privileged_outcome(self):
        """The sim's own verdict and progress numbers, for evaluation only (never shown to the model)."""
        out = {}
        if "privileged.task_success" in self.provides:
            try:
                out["task_success"] = bool(self.controller.call(lambda robot: robot.task_success(), timeout=30))
                report = getattr(self.robot, "episode_report", None)
                if report is not None:
                    out["report"] = self.controller.call(lambda robot: robot.episode_report(), timeout=30)
            except Exception as err:  # noqa: BLE001 - the episode still has to be saved
                out["task_success_error"] = repr(err)
        return out

    def _end(self, success, summary, save):
        self.controller.stop()
        privileged = self._privileged_outcome()
        index, frames = self.controller.end_recording(save)
        if self.recorder is None and save:
            index = self.episode_index
        record = {"episode_index": index, "task": self.task, "success": success, "summary": summary,
                  "saved": bool(save and index is not None), "frames": frames, "calls": self.calls,
                  "wall_seconds": round(time.monotonic() - self.started_at, 2), "goal": self.goal_path,
                  "seed": self.seed, **privileged}
        if self.record_root is not None:
            with open(Path(self.record_root) / EPISODE_LOG, "a") as f:
                f.write(json.dumps(record) + "\n")
        print(f"episode {self.episode_index} ended: success={success} task_success={privileged.get('task_success')} "
              f"saved={record['saved']} "
              f"frames={frames} ({summary or 'no summary'})", flush=True)
        self._live({"kind": "end", "success": success, "task_success": privileged.get("task_success"),
                    "summary": summary})
        self.active = False
        self.episode_index = self.recorder.num_episodes if self.recorder is not None else self.episode_index + 1
        return {"episode_index": index, "root": None if self.record_root is None else str(self.record_root),
                "frames": frames, **privileged}

    def _live(self, entry, new=False):
        with self.live_lock:
            if new:
                self.live_log, self.live_generation = [], self.live_generation + 1
            self.live_log.append(entry)

    def watch(self, generation=None, cursor=0, max_side=672):
        """The live log since `cursor` (all of it when `generation` is not the current
        episode's), and the latest frames of the model's first two cameras."""
        with self.live_lock:
            fresh = generation != self.live_generation
            entries = self.live_log if fresh else self.live_log[int(cursor):]
            out = {"generation": self.live_generation, "cursor": len(self.live_log), "reset": fresh,
                   "entries": list(entries)}
        try:
            obs, _ = self.controller.latest_observation()
            out["frames"] = {cam: downscale(np.asarray(obs[cam], dtype=np.uint8), int(max_side))
                             for cam in self.cameras[:2]}
        except Exception as err:  # noqa: BLE001 - a watcher must not take the harness down
            out["frames"], out["frames_error"] = {}, repr(err)
        out["active"], out["episode_index"] = self.active, self.episode_index
        return out

    def live(self, entries):
        """Add the client's streamed pieces to the live log: {"kind": "turn"}, {"kind": "delta",
        "style": reasoning|content|code, "text"}, {"kind": "restart"}. Never recorded."""
        for entry in entries or []:
            self._live(dict(entry))

    # the session API (api.py)

    def start_episode(self, task=None, goal_image=None, seed=None):
        """Reset the scene, start recording, and return the first observation. A sim that
        draws its scene (`reseed`) draws it from `seed`; with no `task`, a sim's own
        instruction for the drawn scene (`task_instruction`) is used."""
        with self.lock:
            if self.active:
                self._end(None, "aborted by a new start_episode", bool(self.opts.get("save_aborted", True)))
            note = self._surface_control_error()
            if note:
                print(note, flush=True)
            self.controller.stop()
            self.sandbox.reset()
            if seed is not None and self.self_resetting:
                self.controller.call(lambda robot: robot.reseed(int(seed)))
            self.seed = None if seed is None else int(seed)
            self.controller.reset_scene(self.self_resetting)
            if task is None:
                instruction = getattr(self.robot, "task_instruction", None)
                if instruction is None:
                    raise ValueError("start_episode needs a task: this robot has no instruction of its own")
                task = self.controller.call(lambda robot: robot.task_instruction())
            task = str(task)
            if self.opts.get("task_notes"):
                task = f"{task}\n\n{str(self.opts['task_notes']).strip()}"
            if self.operator_reset:
                input("reset the scene, then press ENTER ")
            if goal_image is not None:
                goal = np.asarray(goal_image)
                if goal.dtype != np.uint8 or goal.ndim != 3 or goal.shape[-1] != 3:
                    raise ValueError(f"goal_image must be uint8 HxWx3, got {goal.dtype} {goal.shape}")
            else:
                goal = self._sim_goal()
            self.goal_path = self._save_goal(goal)
            self.task, self.calls = task, 0
            user = task + (f"\ngoal image: {self.goal_path}" if self.goal_path else "")
            self.controller.begin_recording(task, [_row("system", SYSTEM_PROMPT), _row("user", user)])
            self.arm.begin_episode()
            self.started_at = self.last_return = time.monotonic()
            self.active = True
            print(f"episode {self.episode_index} started: {task}", flush=True)
            images = ([{"label": "goal", "image": downscale(goal, int(self.opts["show_max_side"]))}]
                      if goal is not None else [])
            self._live({"kind": "start", "task": task, "seed": self.seed, "episode_index": int(self.episode_index),
                        "images": images + self._views()}, new=True)
            text = (f"{task}\n{self._status_line()}\n"
                    + ("The first image is the goal; the others are the cameras now.\n" if goal is not None else "")
                    + "Act by calling execute_code; call done(success, summary) in your code when finished.")
            return {"text": text, "images": images + self._views(), "episode_index": int(self.episode_index)}

    def execute_code(self, code):
        """Run `code` in the episode's namespace and return what it printed, its error, a
        status line and the views it showed. A call that ran done() ends the episode."""
        with self.lock:
            if not self.active:
                raise RuntimeError("no active episode: call start_episode first")
            code = str(_joined(code))
            self.calls += 1
            note = self._surface_control_error()
            call = {"type": "function", "function": {"name": "execute_code", "arguments": json.dumps({"code": code})}}
            self.controller.enqueue_events([_row("assistant", None, [call])])
            self.arm.begin_call()
            self._live({"kind": "code", "code": code})
            t0 = time.monotonic()
            think = t0 - (self.last_return or t0)
            try:
                result = self.sandbox.run(code)
                output, error, timed_out = result.output, result.error, result.timed_out
            finally:
                elapsed = time.monotonic() - t0
                shown, refs, finished = self.arm.end_call()
                self.last_return = time.monotonic()
            later = self._surface_control_error()
            notes = [n for n in (note, later) if n]
            if timed_out:
                self.controller.stop()
                notes.append(f"[harness] the call timed out after {self.opts['exec_timeout_s']:g} s; the arm was stopped")
            limit = int(self.opts.get("max_output_chars") or 4000)
            output, error = _capped(output, limit), _capped(error, limit)
            if notes:
                output = "\n".join([output, *notes]) if output else "\n".join(notes)
            status = self._status_line()
            self.controller.enqueue_events([_row("tool", json.dumps({
                "output": output, "error": error, "status": status, "shown": refs, "elapsed_s": round(elapsed, 3),
                "think_s": round(think, 3)}))])
            self._live({"kind": "result", "output": output, "error": error, "images": shown})
            out = {"output": output, "error": error, "status": status, "elapsed_s": round(elapsed, 3),
                   "think_s": round(think, 3),
                   "images": shown, "done": False, "success": None, "summary": None, "episode_active": True}
            if finished is not None:
                success, summary = finished
                ended = self._end(success, summary, save=True)
                out.update(done=True, success=success, summary=summary, episode_active=False,
                           ended={k: v for k, v in ended.items() if k != "root"})
            return out

    def log_message(self, role, content, reasoning=None):
        """Add a transcript row the server cannot see itself (the model's text and reasoning,
        a nudge). Reasoning is stored in the content as a leading <think> block."""
        with self.lock:
            if not self.active:
                print(f"log_message with no active episode ignored ({role})", flush=True)
                return None
            content, reasoning = _joined(content), _joined(reasoning)
            self._live({"kind": "message", "role": str(role), "content": content, "reasoning": reasoning})
            if reasoning:
                content = f"{THINK_OPEN}{reasoning}{THINK_CLOSE}{content or ''}"
            self.controller.enqueue_events([_row(str(role), content)])
            return None

    def end_episode(self, success=None, summary=None):
        """Save the active episode without done() (an operator abort); a no-op without one."""
        with self.lock:
            if not self.active:
                return {"episode_index": None, "root": None if self.record_root is None else str(self.record_root),
                        "frames": 0}
            return self._end(None if success is None else bool(success), summary, save=True)

    def stop(self):
        """Halt motion now: queued waypoints are dropped and the arm holds where it is.
        Takes no lock, so it works while a call is running."""
        self.controller.stop()
        return "stopped: " + self._status_line()

    def status(self):
        """One line: episode, gripper, fingertip pose."""
        return self._status_line()

    def shutdown(self):
        """Stop motion, save an active episode, finalize the dataset, disconnect the robot."""
        self.controller.stop()
        self.sandbox.close()
        if self.lock.acquire(timeout=10):
            try:
                if self.active:
                    self._end(None, "server shut down", save=bool(self.opts.get("save_aborted", True)))
            except Exception as err:  # noqa: BLE001 - keep shutting down
                print(f"could not save the active episode: {err!r}", flush=True)
            finally:
                self.lock.release()
        else:
            print("a call is still running; the active episode is not saved", flush=True)
        if self.recorder is not None:
            try:
                if self.recorder.has_pending_frames():
                    self.recorder.clear_episode_buffer()
                self.recorder.finalize()
            except Exception as err:  # noqa: BLE001 - keep shutting down
                print(f"dataset finalize failed: {err!r}", flush=True)
        self.controller.close()
        try:
            self.robot.disconnect()
        except Exception as err:  # noqa: BLE001 - nothing left to protect
            print(f"robot did not disconnect cleanly: {err!r}", flush=True)


class AgentSession:
    """The `agent` session kind: serves the harness's public methods, images as JPEG.
    Closing it (or the client dropping) stops motion but keeps the episode, so a client
    that reconnects carries on where it was."""

    METHODS = ("start_episode", "execute_code", "log_message", "live", "end_episode", "stop", "status")

    def __init__(self, harness, body):
        self.harness = harness
        self.quality = body.get("jpeg_quality", 90)
        self.label = str(body.get("client") or "agent")
        self.accepted = {"robot": harness.robot.name, "cameras": list(harness.cameras), "fps": harness.fps,
                         "namespace": NAMESPACE_DOC, "tool": EXECUTE_CODE_SCHEMA,
                         "episode_active": harness.active}

    def call(self, method, args):
        if method not in self.METHODS:
            raise wire.ProtocolError(wire.ErrorCode.UNSUPPORTED,
                                     f"{method!r} is not served; methods: {list(self.METHODS)}")
        return wire.jpeg(getattr(self.harness, method)(*args), self.quality)

    def close(self):
        self.harness.controller.stop()


class WatchSession:
    """The `watch` session kind: the live log and camera frames (Harness.watch), as JPEG."""

    label = "watch"

    def __init__(self, harness, body):
        self.harness = harness
        self.quality = body.get("jpeg_quality", 85)
        self.accepted = {"robot": harness.robot.name, "cameras": list(harness.cameras[:2]), "fps": harness.fps}

    def call(self, method, args):
        if method != "watch":
            raise wire.ProtocolError(wire.ErrorCode.UNSUPPORTED, f"{method!r} is not served; methods: ['watch']")
        return wire.jpeg(self.harness.watch(*args), self.quality)

    def close(self):
        pass


def run(experiment):
    """Serve the harness until Ctrl-C or SIGTERM, then finalize the dataset."""
    import signal

    def interrupt(*_):
        raise KeyboardInterrupt

    # a shell's background job starts with SIGINT ignored; take both back so a job script can stop it cleanly
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, interrupt)
    harness = Harness(experiment.root_cfg)
    opts = harness.opts
    host, port = str(opts["host"]), int(opts["port"])
    print(f"agent harness serving on {host}:{port}\n"
          f"  robot    {harness.robot.name} at {harness.fps:g} fps "
          f"({'resets itself' if harness.self_resetting else 'homes; operator resets the scene'})\n"
          f"  cameras  {', '.join(harness.cameras) or 'none'}\n"
          f"  records  {harness.record_root or 'nothing (agent.record=false)'}", flush=True)
    server = wire.Server({"agent": lambda body, options: AgentSession(harness, body),
                          "watch": lambda body, options: WatchSession(harness, body)})
    try:
        wire.serve(server, host=host, port=port)
    except KeyboardInterrupt:
        print("\nshutting down", flush=True)
    finally:
        harness.shutdown()
