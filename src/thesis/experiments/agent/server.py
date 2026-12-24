"""The robot agent harness: one long-lived server per robot that clients drive episode by
episode through the `agent` session kind (api.py is the contract).

    python main.py run=agent_real       # the real arm, served on :8765
    python main.py run=agent_genesis    # Genesis

It is a server rather than a library because three things must outlive any one client: the
robot connection (the real follower homes whenever it connects), the code namespace (it
persists across calls within an episode), and the recorder (every client's episodes are
recorded the same way). A client that drops loses nothing: its motion stops, and the next
client to connect resumes the same episode and namespace. It never asks anything at its own
console: the client picks the dataset, resets the scene, and gives each episode its verdict.

The pieces:
    Controller (controller.py)  the control thread, sole owner of the robot, holding still
                                 whenever nothing is queued, recording every tick
    Arm (arm.py)                 the `arm` API, show() and done(), as sandbox handlers
    Sandbox (utils/sandbox.py)   the subprocess the model's code runs in
    Harness (here)               the episode lifecycle and the transcript

Datasets: the harness starts with none open. A client opens one by repo id
(`open_dataset`), at `HF_LEROBOT_HOME/<repo_id>`: an existing one is appended to once its
features and control settings match this robot's, a new one is created. With
`agent.record_thinking` (by default on, and off for a robot that can pause:
`privileged.pause`), every control tick is a frame, the model's thinking included: the arm
holds meanwhile and the scene goes on (a sim steps too). Without it only the ticks that
execute a motion are frames, a robot that can pause is frozen while the model thinks, and
the dataset is robot time. The
transcript rides in the `language_events` column, each row on the next recorded frame after
it fired: the system prompt (SYSTEM_PROMPT) and the first observation's text first, then
each call and its result (the call that ran done() also records the model's `done:
{success, summary}`). So a call's frames run from its assistant row to its tool row, and
the frames from one tool row to the next assistant row are the model thinking (none without
record_thinking). Each tool row also logs wall-clock `elapsed_s` (the call's run time) and
`think_s` (the gap since the previous result). Every image the model is sent (the goals and
first camera views, each show()) is JPEG-encoded once and those exact bytes go both to the
client and to views/<hash>.jpg beside the dataset, and the transcript refers to them by
path: the first user row is {"text", "images": [{label, path}], "player"} (the goals first),
and a tool row lists its show()s the same way. A repeated image is stored once. The tool
schema goes in meta/info.json.

Ending: an episode ends when the model calls done(), or the client ends it (a limit, an
abort). Recording stops, the arm homes (a robot that resets its own scene does so at the next
start instead), and the episode waits, unsaved, for the client: `finish_episode(verdict)`
saves it, `discard_episode()` drops it. A robot that judges itself
(`privileged.task_success`) reports its own verdict when the episode ends, for the client to
pass on. With `agent.judge` (auto: on), the dataset has LeRobot's own `next.done` and
`next.success` columns, False on every frame but a judged episode's last, which is done and
carries the verdict; an episode saved without a verdict has no done frame. What the model
acting as judge says (judge.py) is kept apart from it, in a `judge` row on the last frame. `judge: none`
(autonomous practice) records no outcome columns. The model never sees a verdict.

Watching: a second session kind, `watch`, serves `watch(generation, cursor)` without taking
the episode lock, so it answers while a call runs: the latest frames of every camera, the
latest state, and the episode's live log since `cursor` (the goals and first views, the reply
as the runner streams it in through `live()`, each call's code, result and show()n views, the
end and the verdict). Nothing in the live log is recorded; the runner's GUI draws it.

What differs between robots comes from what the robot declares, never from whether it is a
simulator: a robot that resets its own scene (`privileged.reset_scene`) does so at each
start; `privileged.task_success` judges episodes; `privileged.reseed` redraws the scene from
start_episode's seed (a seed is refused without it); `privileged.pause` lets time stand still
while the model thinks (see record_thinking); `privileged.goal_image.<cam>` renders goals;
`control.compliant` lets the arm be posed by hand between episodes (`pose_by_hand`).
"""

import contextlib
import hashlib
import io
import json
import threading
import time
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from thesis.envs.robots import make_robot, provides, sensor_features
from thesis.utils import wire
from thesis.utils.kinematics import REPO_ROOT

LENS_DIR = REPO_ROOT / "configs" / "calibration"

from .api import CALL_LIMITS, EXECUTE_CODE_SCHEMA, INTENT_PARTS, NAMESPACE_DOC, SYSTEM_PROMPT
from .arm import Arm, downscale
from .controller import EVENTS_FEATURE, OUTCOME_FEATURES, Controller

DEFAULTS = {
    "host": "0.0.0.0",
    "port": 8765,
    "effector": "arm",
    "cameras": None,
    "record": True,
    "max_joint_speed_deg_s": 45.0,
    "min_move_s": 0.3,
    "settle_s": 0.2,
    "gripper_s": 1.2,
    "gripper_wait_s": 1.5,
    "gripper_max_torque_ratio": 0.07,
    "max_wait_s": 30.0,
    "ik_tol_m": 0.03,
    "ik_tol_deg": 15.0,
    "show_max_side": 672,
    "record_max_side": None,
    "keepout": [],
    "call_views": "moved",
    "max_still_calls": 2,
    "reopen_after_episode": True,
    "jpeg_quality": 90,
    "judge": "auto",
    "camera_poses": {},
    "record_thinking": None,
    "segment": None,
    **CALL_LIMITS,
}

# every image the model is sent, as the JPEG bytes it got, named by their hash
VIEWS_DIR = "views"
THINK_OPEN, THINK_CLOSE = "<think>\n", "\n</think>\n\n"
# LeRobot's own columns, which every dataset has whatever its robot
LEROBOT_COLUMNS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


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
    preset = eval_cfg.get("record_preset")
    threads = eval_cfg.get("record_image_writer_threads")
    if threads is None:
        threads = len(getattr(getattr(robot, "config", None), "cameras", None) or {})
    return dict(
        image_writer_threads=int(threads),
        image_writer_processes=int(eval_cfg.get("record_image_writer_processes") or 0),
        encoder_threads=eval_cfg.get("record_encoder_threads"),
        streaming_encoding=bool(eval_cfg.get("record_streaming_encoding", True)),
        encoder_queue_maxsize=int(eval_cfg.get("record_encoder_queue_maxsize") or 30),
        # a full queue drops the whole row, every camera and the state (the fork never drops one
        # camera's frame alone, which would shift its video): waiting would stall the control loop
        encoder_drop_on_full=True,
        rgb_encoder=RGBEncoderConfig(vcodec=vcodec, preset=preset) if vcodec else None,
        image_suffix=f".{eval_cfg.get('record_image_format', 'jpg')}",
        jpeg_quality=int(eval_cfg.get("record_jpeg_quality", 90)),
    )


def feature_differences(stored, wanted):
    """How a dataset's features differ from the ones this robot records, one line each
    (LeRobot's own columns aside); empty when they match."""
    def shape(f):
        return [int(n) for n in (f.get("shape") or [])]

    stored = {k: v for k, v in stored.items() if k not in LEROBOT_COLUMNS}
    out = [f"{k}: in the dataset, not recorded by this robot" for k in sorted(set(stored) - set(wanted))]
    out += [f"{k}: recorded by this robot, not in the dataset" for k in sorted(set(wanted) - set(stored))]
    for k in sorted(set(stored) & set(wanted)):
        a, b = stored[k], wanted[k]
        if a.get("dtype") != b.get("dtype") or shape(a) != shape(b):
            out.append(f"{k}: dataset {a.get('dtype')} {shape(a)}, robot {b.get('dtype')} {shape(b)}")
        elif a.get("names") is not None and b.get("names") is not None and list(a["names"]) != list(b["names"]):
            out.append(f"{k}: dataset names {list(a['names'])}, robot names {list(b['names'])}")
    return out


def lerobot_home():
    from lerobot.utils.constants import HF_LEROBOT_HOME

    return Path(HF_LEROBOT_HOME)


def local_datasets(home):
    """The repo ids of the LeRobot datasets under `home` (folders holding meta/info.json)."""
    home = Path(home)
    if not home.is_dir():
        return []
    return sorted(str(p.parent.parent.relative_to(home)) for p in home.glob("*/*/meta/info.json")) + \
        sorted(str(p.parent.parent.relative_to(home)) for p in home.glob("*/meta/info.json"))



def record_downscale(obs_features, max_side):
    """{image feature: (w, h)} for the camera images whose longest side is over `max_side`,
    scaled to it (aspect kept, rounded to even pixels); {} when max_side is None."""
    if max_side is None:
        return {}
    out = {}
    for key, feature in obs_features.items():
        if key.startswith("observation.images."):
            h, w = (int(n) for n in feature["shape"][:2])
            if max(h, w) > int(max_side):
                scale = int(max_side) / max(h, w)
                out[key] = (2 * round(w * scale / 2), 2 * round(h * scale / 2))
    return out

@contextlib.contextmanager
def datasets_progress(report):
    """While inside, every progress bar the `datasets` library opens also calls
    report(desc, n, total) as it advances: LeRobot's save_episode runs a datasets Map over the
    episode's frames to embed its images, which takes a while on a long episode. Patches
    datasets' own tqdm class for the duration; one save runs at a time (finish_episode holds
    the harness lock)."""
    import datasets.arrow_dataset as arrow

    base = arrow.hf_tqdm

    class Reporting(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # a disabled tqdm keeps no desc and never advances n: count here
            self._desc, self._total = str(kwargs.get("desc") or "saving"), kwargs.get("total")
            self._count = int(kwargs.get("initial") or 0)
            report(self._desc, self._count, self._total)

        def update(self, n=1):
            out = super().update(n)
            self._count += int(n or 0)
            report(self._desc, self._count, self._total)
            return out

    arrow.hf_tqdm = Reporting
    try:
        yield
    finally:
        arrow.hf_tqdm = base


class Harness:
    """The robot, its control thread, the sandbox and the recorder, and the episode they
    share. Its public methods are what the `agent` session serves (api.py)."""

    def __init__(self, root_cfg):
        from thesis.utils.kinematics import Chain
        from thesis.utils.sandbox import Sandbox

        opts = dict(DEFAULTS)
        opts.update(OmegaConf.to_container(root_cfg.get("agent") or {}, resolve=True) or {})
        self.opts = opts
        self.eval_cfg = root_cfg.eval
        robot_raw = OmegaConf.to_container(self.eval_cfg.robot, resolve=True)
        effectors = robot_raw.get("effectors") or {}
        if opts["effector"] not in effectors:
            raise ValueError(f"agent.effector={opts['effector']!r} is not among the robot config's "
                             f"effectors {sorted(effectors)}")
        effector = effectors[opts["effector"]]
        self.chain = Chain.from_config(effector)
        self.hardware_notes = str(robot_raw.get("hardware_notes") or "").strip()
        self.fps = float(self.eval_cfg.get("fps", 30))

        self.robot = make_robot(robot_raw)
        self.robot.connect()
        try:
            self._build(effector, robot_raw, Sandbox)
        except BaseException:
            self.robot.disconnect()
            raise

    def _build(self, effector, robot_raw, Sandbox):
        from lerobot.utils.feature_utils import hw_to_dataset_features

        opts, robot = self.opts, self.robot
        self.provides = provides(robot)
        self.self_resetting = "privileged.reset_scene" in self.provides
        self.pausable = "privileged.pause" in self.provides
        self.can_pose = "control.compliant" in self.provides
        judge = opts.get("judge", "auto")
        if judge == "auto":
            judge = "robot" if "privileged.task_success" in self.provides else "client"
        if judge not in ("robot", "client", "none", None):
            raise ValueError(f"agent.judge must be auto, robot, client or none, got {judge!r}")
        if judge == "robot" and "privileged.task_success" not in self.provides:
            raise ValueError("agent.judge=robot needs a robot that provides privileged.task_success")
        self.judge = None if judge in ("none", None) else judge
        thinking = opts.get("record_thinking")
        self.record_thinking = (not self.pausable) if thinking is None else bool(thinking)
        obs_features = sensor_features(robot)
        all_cameras = [k.removeprefix("observation.images.") for k in obs_features
                       if k.startswith("observation.images.")]
        cameras = opts.get("cameras")
        if cameras:
            missing = sorted(set(cameras) - set(all_cameras))
            if missing:
                raise ValueError(f"agent.cameras {missing} are not on the robot (it has {all_cameras})")
        self.cameras = list(cameras) if cameras else all_cameras
        self.state_names = list((obs_features.get("observation.state") or {}).get("names") or [])
        action_features = hw_to_dataset_features(robot.action_features, "action")
        action_names = list(action_features["action"]["names"])
        missing = [k for k in [*self.chain.keys, (effector.get("gripper") or {}).get("key")]
                   if k is not None and k not in action_names]
        if missing:
            raise ValueError(f"effector keys {missing} are not actions of robot {robot.name} ({action_names})")
        record_sizes = record_downscale(obs_features, opts.get("record_max_side"))
        recorded = {k: {**v, "shape": (record_sizes[k][1], record_sizes[k][0], *v["shape"][2:])} if k in record_sizes else v
                    for k, v in obs_features.items()}
        self.features = {**recorded, **action_features, "language_events": EVENTS_FEATURE,
                         **(OUTCOME_FEATURES if self.judge else {})}

        self.recorder = self.record_root = self.repo_id = None
        self.dataset_episodes = []
        self.controller = Controller(robot, self.fps, obs_features, action_names, None,
                                     outcome=bool(self.judge), record_idle=self.record_thinking,
                                     pausable=self.pausable, record_sizes=record_sizes)
        shapes = {k.removeprefix("observation.images."): v["shape"] for k, v in obs_features.items()
                  if k.startswith("observation.images.")}
        stereo = self._stereo(robot_raw, shapes)
        self.shapes = shapes
        intrinsics = self._intrinsics(stereo)
        sim = getattr(self.robot, "camera_calibration", None)
        # single cameras the lens card can fit: not a stereo eye, not one a simulator draws exactly
        self.mono_lens = [n for n in self.cameras if n not in stereo and n in shapes and not sim]
        mono = self._mono_lenses()
        intrinsics.update({name: K for name, (K, _) in mono.items()})
        mounts = self._mounts(effector, shapes, intrinsics)
        self.lenses = {name: (np.asarray(K, dtype=float),
                              stereo[name][1].D if name in stereo else mono[name][1] if name in mono else np.zeros(5))
                       for name, K in intrinsics.items()}
        self.arm = Arm(self.controller, self.chain, effector, self.cameras, opts, stereo=stereo,
                       intrinsics=intrinsics, distortion={name: D for name, (_, D) in self.lenses.items()},
                       segmenter=self._segmenter(opts.get("segment"), shapes), mounts=mounts)
        self.sandbox = Sandbox(self.arm.handlers(), preamble="import numpy as np\nimport cv2\nimport scipy",
                               timeout_s=float(opts.get("exec_timeout_s", 120.0)))
        self.lock = threading.RLock()
        self.active = False
        self.pending = None
        self.compliant = False
        self.captures = {}
        self.lens = None
        self.episode_index = 0
        self.directive = self.player = None
        self.started_at = None
        self.last_return = None
        self.calls = 0
        self.still_calls = 0
        self.seed = None
        self.live_lock = threading.Lock()
        self.live_log, self.live_generation = [], 0
        self.saving = None

    def _intrinsics(self, stereo):
        """{camera: 3x3 K} for arm.camera_matrix(): a depth camera's from its stereo
        calibration (a ZED's factory file), others from robot.camera_calibration() where the
        robot has one. Where a camera sits is agent.camera_poses (calibration.py), separately."""
        get = getattr(self.robot, "camera_calibration", None)
        out = {name: cal["K"] for name, cal in (get() if get else {}).items() if name in self.cameras}
        return {**out, **{name: s.K for name, (_, s) in stereo.items()}}

    def _mono_lenses(self):
        """{camera: (K, D)} from this machine's configs/calibration/<camera>_lens.yaml (the lens
        card's fit of a single camera), for each camera that has one at its running size."""
        from thesis.utils.charuco import read_lens_yaml

        out = {}
        for name in self.mono_lens:
            path = LENS_DIR / f"{name}_lens.yaml"
            if not path.exists():
                continue
            h, w = (int(n) for n in self.shapes[name][:2])
            try:
                out[name] = read_lens_yaml(path, (w, h))
                print(f"{name}: lens calibration from {path}", flush=True)
            except (KeyError, ValueError) as err:
                print(f"{name}: {path} not used ({err})", flush=True)
        return out

    def _mounts(self, effector, shapes, intrinsics):
        """{camera: 4x4 camera-to-tool} for the cameras on the gripper, so arm.project and
        arm.pixel_to_plane work for them as the gripper moves: a simulated robot's own
        (camera_calibration() poses in the effector's tool link), else the effector config's
        `cameras` ({camera: {pos, lookat, up} in the tool link, fov: vertical deg}). A camera
        whose intrinsics are unknown gets a pinhole K from that fov (`intrinsics` is filled in)."""
        from thesis.experiments.agent.arm import mount_pose

        get = getattr(self.robot, "camera_calibration", None)
        out = {name: np.asarray(cal["pose"], dtype=float) for name, cal in (get() if get else {}).items()
               if name in self.cameras and cal.get("link") == effector.get("tool_link")}
        for name, spec in (effector.get("cameras") or {}).items():
            if name not in self.cameras or name in out:
                continue
            out[name] = mount_pose(spec["pos"], spec["lookat"], spec["up"])
            if name not in intrinsics and spec.get("fov") and name in shapes:
                h, w = (int(n) for n in shapes[name][:2])
                f = (h / 2) / np.tan(np.radians(float(spec["fov"])) / 2)
                intrinsics[name] = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
        return out

    def _segmenter(self, spec, shapes):
        """agent.segment ({server: host:port or null, threshold, model, warmup}) as a segmenter for
        arm.segment/arm.locate, warmed up on the first camera's size unless `warmup: false`; None
        when off. A warmup that fails (a server without the model) is reported and the harness
        runs on: the calls then raise to the model's code."""
        from thesis.utils.segment import make_segmenter

        if not spec:
            return None
        segmenter = make_segmenter(spec)
        if spec.get("warmup", True):
            h, w = (int(n) for n in shapes[self.cameras[0]][:2])
            try:
                print(f"segmenter ready: {segmenter.warmup((w, h))}", flush=True)
            except Exception as err:  # noqa: BLE001 - segmentation is optional; the arm is not
                print(f"segmenter warmup failed, arm.segment/locate will raise: {err!r}", flush=True)
        return segmenter

    def _stereo(self, robot_raw, shapes):
        """The robot config's `stereo:` block ({left camera: {right, calibration or pinhole,
        matcher options}}) as {left: (right, Stereo)}, for arm.depth(). `calibration` is a ZED
        .conf file; `pinhole: {fov, baseline}` is a simulated pair. Depth is computed on request
        in the model's code; it is never shown to the model or recorded. With `server:` the
        matcher runs on that machine's `scripts/serve.py`. It is loaded and run once here
        unless `warmup: false`, so the first arm.depth() is fast."""
        from thesis.utils import zed_mini
        from thesis.utils.stereo import Stereo

        def resolve(p):
            p = Path(p)
            return p if p.is_absolute() else REPO_ROOT / p

        out = {}
        self.stereo_specs = {}
        for left, spec in (robot_raw.get("stereo") or {}).items():
            spec = dict(spec)
            right = spec.pop("right")
            calibration, pinhole = spec.pop("calibration", None), spec.pop("pinhole", None)
            warmup = spec.pop("warmup", True)
            if left not in self.cameras or right not in shapes:
                continue
            height, width = (int(n) for n in shapes[left][:2])
            own = LENS_DIR / f"{left}_stereo.conf"
            if pinhole:
                stereo = Stereo.from_pinhole(width, height, **pinhole, **spec)
            else:
                self.stereo_specs[left] = spec
                stereo = None
                if own.exists():
                    try:
                        stereo = zed_mini.stereo(own, width, height, **spec)
                        print(f"{left}: lens calibration from {own}", flush=True)
                    except (KeyError, ValueError) as err:
                        print(f"{left}: {own} has no {width}x{height} calibration ({err!r}); using {calibration}", flush=True)
                if stereo is None:
                    stereo = zed_mini.stereo(resolve(calibration), width, height, **spec)
            if warmup:
                stereo.warmup()
            out[left] = (right, stereo)
        return out

    # datasets

    def datasets(self):
        """The repo ids of the datasets in this machine's LeRobot cache."""
        return local_datasets(lerobot_home())

    def open_dataset(self, repo_id):
        """Record into `repo_id` (at HF_LEROBOT_HOME/<repo_id>) from the next episode on. An
        existing dataset is appended to only if its features and control settings match this
        robot's; otherwise this raises, naming the differences, and the open one stays open. A
        new repo id creates the dataset. Only between episodes. Returns dataset_info()."""
        import os

        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        from thesis.datasets.recording import control_differences, recording_settings

        repo_id = str(repo_id or "").strip()
        if not repo_id or repo_id.startswith("/") or ".." in repo_id.split("/") or repo_id.count("/") > 1:
            raise ValueError(f"a repo id is 'name' or 'owner/name', got {repo_id!r}")
        if not self.opts.get("record", True):
            raise RuntimeError("this harness records nothing (agent.record=false)")
        with self.lock:
            if self.active or self.pending is not None:
                raise RuntimeError("finish the current episode before switching datasets")
            if repo_id == self.repo_id:
                return self.dataset_info()
            os.environ.setdefault("SVT_LOG", "1")
            os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
            root = lerobot_home() / repo_id
            writer = _writer_kwargs(self.eval_cfg, self.robot)
            settings = recording_settings(self.robot)
            existing = (root / "meta" / "info.json").is_file()
            if existing:
                info = json.loads((root / "meta" / "info.json").read_text())
                problems = feature_differences(info.get("features") or {}, self.features)
                if round(float(info.get("fps", self.fps))) != round(self.fps):
                    problems.append(f"fps: dataset {info.get('fps')}, robot {self.fps:g}")
                if problems:
                    raise ValueError(f"{repo_id} was recorded with different features; not appending:\n  "
                                     + "\n  ".join(problems))
                recorder = LeRobotDataset.resume(repo_id, root=str(root), **writer)
                differences = control_differences(recorder.meta.robot_config, settings)
                if differences:
                    recorder.finalize()
                    raise ValueError(f"{repo_id} was recorded with different {', '.join(differences)}: appending "
                                     "would mix control regimes. Use another repo id.")
            elif root.exists() and any(root.iterdir()):
                raise ValueError(f"{root} exists but holds no LeRobot dataset; move it aside or use another repo id")
            else:
                recorder = LeRobotDataset.create(repo_id, int(round(self.fps)), root=root,
                                                 robot_type=self.robot.name, features=self.features,
                                                 use_videos=True, **writer)
            if recorder.meta.robot_config is None:
                recorder.meta.robot_config = settings
            recorder.meta.tools = [EXECUTE_CODE_SCHEMA]
            self._close_dataset()
            self.recorder, self.record_root, self.repo_id = recorder, root, repo_id
            self.controller.set_recorder(recorder, bool(self.judge))
            self.episode_index = recorder.num_episodes
            self.dataset_episodes = self._stored_episodes(root) if existing else []
            print(f"recording {repo_id} at {root} ({recorder.num_episodes} episodes so far)", flush=True)
            return self.dataset_info()

    def _reopen_dataset(self):
        """Finalize the open dataset and resume it, so every episode saved so far is complete on
        disk and readable while the harness runs: LeRobot writes a data file's parquet footer only
        when the dataset is finalized. agent.reopen_after_episode turns it off. If resuming fails
        the dataset stays closed (start_episode then asks for open_dataset) rather than
        recording into a half-open one."""
        if self.recorder is None or not self.opts.get("reopen_after_episode", True):
            return
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        repo_id, root = self.repo_id, self.record_root
        self._close_dataset()
        try:
            recorder = LeRobotDataset.resume(repo_id, root=str(root), **_writer_kwargs(self.eval_cfg, self.robot))
        except Exception as err:  # noqa: BLE001 - reported; the operator reopens it
            print(f"reopening {repo_id} failed, the dataset is closed: {err!r}", flush=True)
            return
        recorder.meta.tools = [EXECUTE_CODE_SCHEMA]
        self.recorder, self.record_root, self.repo_id = recorder, root, repo_id
        self.controller.set_recorder(recorder, bool(self.judge))
        self.episode_index = recorder.num_episodes

    def _close_dataset(self):
        if self.recorder is None:
            return
        try:
            self.recorder.finalize()
        except Exception as err:  # noqa: BLE001 - the next dataset must still open
            print(f"dataset finalize failed: {err!r}", flush=True)
        self.controller.set_recorder(None, bool(self.judge))
        self.recorder = self.record_root = self.repo_id = None

    def _stored_episodes(self, root):
        """[{index, frames, task, verdict, player, session}] of a dataset's saved episodes, read
        from disk; whatever cannot be read is left out."""
        from thesis.datasets.agent_transcripts import episode_outcomes

        try:
            import pyarrow.dataset as pads

            columns = ["episode_index", "frame_index", "task_index"] + (
                ["language_events"] if "language_events" in self.features else [])
            table = pads.dataset(str(root / "data"), format="parquet").to_table(columns=columns).to_pydict()
            tasks = {}
            try:
                import pandas as pd

                frame = pd.read_parquet(root / "meta" / "tasks.parquet")
                tasks = {int(i): str(t) for t, i in zip(frame.index, frame["task_index"])}
            except Exception:  # noqa: BLE001 - tasks are a nicety
                pass
            outcomes = episode_outcomes(root) or {}
        except Exception as err:  # noqa: BLE001 - an unreadable history must not block recording
            print(f"could not read {root}'s episodes: {err!r}", flush=True)
            return []
        out = {}
        for i, ep in enumerate(table["episode_index"]):
            row = out.setdefault(int(ep), {"index": int(ep), "frames": 0, "task": tasks.get(int(table["task_index"][i])),
                                           "verdict": outcomes.get(int(ep)), "player": None, "session": False})
            row["frames"] += 1
            if int(table["frame_index"][i]) == 0 and "language_events" in table:
                for event in table["language_events"][i] or []:
                    if event and event.get("role") == "user":
                        try:
                            row["player"] = json.loads(event.get("content") or "{}").get("player")
                        except (TypeError, ValueError):
                            pass
        return [out[k] for k in sorted(out)]

    def dataset_info(self):
        """The open dataset: repo id, where it is, its fps, features and every episode in it
        (index, frames, task, verdict, player, and whether this harness session recorded it).
        None when none is open."""
        if self.recorder is None:
            return None
        return {"repo_id": self.repo_id, "root": str(self.record_root), "fps": self.fps,
                "episodes": len(self.dataset_episodes),
                "frames": sum(e["frames"] for e in self.dataset_episodes),
                "features": {k: {"dtype": v.get("dtype"), "shape": list(v.get("shape") or [])}
                             for k, v in self.features.items()},
                "episode_list": list(self.dataset_episodes)}

    # helpers

    def _status_line(self):
        """Gripper and end effector pose. Every client gets this same line and any client may be a
        model (the runner, Claude Code over MCP), so it never says which episode this is."""
        try:
            s = self.arm.state()
        except Exception as err:  # noqa: BLE001 - a status line must always come back
            return f"status unavailable: {err}"
        gripper = "n/a" if s["gripper"] is None else f"{s['gripper']:.2f}"
        ee = s["end_effector"]
        line = (f"gripper {gripper} (0 closed, 1 open) | end effector xyz {ee['xyz']} m rpy {ee['rpy']} deg, "
                f"approach {ee['approach']}, closing {ee['closing']}")
        return line

    def _frame(self, camera):
        obs, _ = self.controller.latest_observation()
        return downscale(np.asarray(obs[camera], dtype=np.uint8), int(self.opts["show_max_side"]))

    def _views(self, tag=""):
        out = []
        obs, _ = self.controller.latest_observation()
        for cam in self.cameras:
            h, w = np.asarray(obs[cam]).shape[:2]
            image = self._frame(cam)
            scaled = image.shape[:2] != (h, w)
            out.append({"label": f"{cam}{tag}, scaled from {w}x{h}" if scaled else f"{cam}{tag}", "image": image})
        return out

    def _jpeg(self, image):
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(image, dtype=np.uint8)).save(
            buf, format="JPEG", quality=int(self.opts.get("jpeg_quality", 90)))
        return buf.getvalue()

    def _encode(self, items):
        """[{label, image or jpeg}] as the model gets them: [{label, jpeg}], each image encoded
        once at `jpeg_quality` (an item that is already JPEG is kept as it is) and its label
        ending in its size, e.g. "zed_left (672x376)", and the same
        bytes saved under views/ beside the dataset, named by their hash. Returns (the items to
        send, [{label, path}] for the transcript)."""
        from PIL import Image

        sent, refs = [], []
        for item in items:
            data = bytes(item["jpeg"]) if "jpeg" in item else self._jpeg(item["image"])
            with Image.open(io.BytesIO(data)) as im:
                width, height = im.size
            label = f"{item['label']} ({width}x{height})"
            ref = {"label": label}
            if self.record_root is not None:
                rel = f"{VIEWS_DIR}/{hashlib.sha256(data).hexdigest()[:32]}.jpg"
                path = Path(self.record_root) / rel
                if not path.is_file():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                ref["path"] = rel
            sent.append({"label": label, "jpeg": data})
            refs.append(ref)
        return sent, refs

    def _goal(self, i, goal):
        """One start_episode goal as {label, image or jpeg}: a capture, an uploaded JPEG (kept as
        sent unless larger than show_max_side), or a robot's own render."""
        from PIL import Image

        if not isinstance(goal, dict) or not str(goal.get("tag") or "").strip():
            raise ValueError(f"goal {i} must be a dict with a 'tag' (what it shows), got {goal!r}")
        label = f"goal {i}: {str(goal['tag']).strip()}"
        sources = [k for k in ("capture", "jpeg", "render") if goal.get(k) is not None]
        if len(sources) != 1:
            raise ValueError(f"goal {i} needs exactly one of 'capture', 'jpeg' or 'render', got {sorted(goal)}")
        if "capture" in sources:
            data = self.captures.get(str(goal["capture"]))
            if data is None:
                raise ValueError(f"goal {i}: no capture {goal['capture']!r} on this harness (capture() first)")
            return {"label": label, "jpeg": data}
        if "render" in sources:
            key = f"privileged.goal_image.{goal['render']}"
            if key not in self.provides:
                raise ValueError(f"goal {i}: this robot does not provide {key}")
            image = self.controller.call(lambda robot: np.array(robot.privileged_observation()[key], copy=True))
            return {"label": label, "image": downscale(image, int(self.opts["show_max_side"]))}
        data = bytes(goal["jpeg"])
        try:
            with Image.open(io.BytesIO(data)) as img:
                img.load()
                fmt, size, rgb = img.format, img.size, np.asarray(img.convert("RGB"))
        except Exception as err:  # noqa: BLE001 - a bad upload is the caller's error
            raise ValueError(f"goal {i}: not an image ({err})") from None
        if fmt != "JPEG" or max(size) > int(self.opts["show_max_side"]):
            return {"label": label, "image": downscale(rgb, int(self.opts["show_max_side"]))}
        return {"label": label, "jpeg": data}

    def _surface_control_error(self):
        err = self.controller.take_error()
        return None if err is None else f"[harness] the control thread hit an error and stopped the arm: {err!r}"

    def _robot_verdict(self):
        """The robot's own check (`privileged.task_success`), None when it has none. Never
        shown to the model."""
        if self.judge != "robot":
            return None
        try:
            return bool(self.controller.call(lambda robot: robot.task_success(), timeout=30))
        except Exception as err:  # noqa: BLE001 - the episode still has to end
            print(f"the robot's success check failed: {err!r}", flush=True)
            return None

    def _end(self, claimed, summary, home=True):
        """Stop the episode: recording stops, the robot's verdict is taken, the arm homes, and
        the episode waits for finish_episode / discard_episode."""
        self.controller.stop()
        frames = self.controller.end_recording()
        try:
            views = [{"label": v["label"], "jpeg": self._jpeg(v["image"])} for v in self._views()]
        except Exception as err:  # noqa: BLE001 - the episode still has to end
            print(f"the final camera views failed: {err!r}", flush=True)
            views = []
        robot_verdict = self._robot_verdict()
        self.active = False
        self.pending = {"claimed": claimed, "summary": summary, "frames": frames, "robot_verdict": robot_verdict,
                        "directive": self.directive, "player": self.player, "calls": self.calls}
        print(f"episode {self.episode_index} ended: claimed={claimed} robot_verdict={robot_verdict} "
              f"frames={frames} calls={self.calls} ({summary or 'no summary'}); waiting for its verdict", flush=True)
        self._live({"kind": "end", "success": claimed, "summary": summary, "robot_verdict": robot_verdict})
        if home and not self.self_resetting:
            try:
                self.controller.reset_scene(False)
            except Exception as err:  # noqa: BLE001 - the episode is over either way
                print(f"homing after the episode failed: {err!r}", flush=True)
        return {"pending": True, "frames": frames, "robot_verdict": robot_verdict, "views": views}

    def _live(self, entry, new=False):
        with self.live_lock:
            if new:
                self.live_log, self.live_generation = [], self.live_generation + 1
            self.live_log.append(entry)

    def watch(self, generation=None, cursor=0, max_side=672):
        """The live log since `cursor` (all of it when `generation` is not the current
        episode's), the latest frame of every camera, the latest state and the harness's
        state (episode active or waiting for a verdict, posing by hand, the open dataset, and
        while finish_episode saves, `saving`: {"desc", "n", "total", "elapsed_s"})."""
        with self.live_lock:
            fresh = generation != self.live_generation
            entries = self.live_log if fresh else self.live_log[int(cursor):]
            out = {"generation": self.live_generation, "cursor": len(self.live_log), "reset": fresh,
                   "entries": list(entries)}
        try:
            obs, _ = self.controller.latest_observation()
            out["frames"] = {cam: downscale(np.asarray(obs[cam], dtype=np.uint8), int(max_side))
                             for cam in self.cameras}
            out["state"] = {name: float(obs[name]) for name in self.state_names if name in obs}
        except Exception as err:  # noqa: BLE001 - a watcher must not take the harness down
            out["frames"], out["state"], out["frames_error"] = {}, {}, repr(err)
        out.update(active=self.active, pending=self.pending is not None, compliant=self.compliant,
                   repo_id=self.repo_id, episode_index=self.episode_index, saving=self.saving)
        return out

    def live(self, entries):
        """Add the client's streamed pieces to the live log: {"kind": "turn"}, {"kind": "delta",
        "style": reasoning|content|intent|code, "text"}, {"kind": "restart"}. Never recorded."""
        for entry in entries or []:
            self._live(dict(entry))

    # the session API (api.py)

    def capture(self, camera):
        """The latest frame of `camera`, kept here for a goal: {"id", "camera", "jpeg"}, the
        JPEG being the exact bytes the model will get."""
        if camera not in self.cameras:
            raise ValueError(f"no camera {camera!r}; cameras: {self.cameras}")
        data = self._jpeg(self._frame(camera))
        key = hashlib.sha256(data).hexdigest()[:16]
        self.captures[key] = data
        return {"id": key, "camera": camera, "jpeg": data}

    def calibration_sample(self, camera):
        """For calibrating where `camera` sits (calibration.py): its latest frame at full size
        with the end effector's base-frame xyz from the same observation, and the camera's
        intrinsics K and distortion D (OpenCV's five-coefficient model) that frame was taken
        with. Only between episodes, for a camera whose intrinsics are known."""
        if camera not in self.lenses:
            raise ValueError(f"camera {camera!r} cannot be calibrated: its intrinsics are unknown; "
                             f"known for: {sorted(self.lenses)}")
        if self.active:
            raise RuntimeError("cameras cannot be calibrated during an episode")
        obs, _ = self.controller.latest_observation()
        xyz = self.chain.forward(self.arm._joints(obs))[:3, 3]
        K, D = self.lenses[camera]
        return {"image": np.ascontiguousarray(obs[camera], dtype=np.uint8), "xyz": [float(v) for v in xyz],
                "K": K.tolist(), "D": [float(v) for v in D]}

    def save_camera_pose(self, camera, pose, calibrated=""):
        """Keep `camera`'s calibrated camera-to-base `pose` (4x4): written to this machine's
        calibration file (calibration.CALIBRATION_FILE, included as agent.camera_poses) and
        given to the model from the next call on. Only between episodes. Returns {"path",
        "calibrated_cameras"}."""
        from .calibration import write_camera_pose

        if camera not in self.lenses:
            raise ValueError(f"camera {camera!r} cannot be calibrated; can: {sorted(self.lenses)}")
        with self.lock:
            if self.active:
                raise RuntimeError("cameras cannot be calibrated during an episode")
            entry = {"calibrated": str(calibrated), "pose": np.asarray(pose, dtype=float).tolist()}
            self.arm.poses.update(self.arm._camera_poses({camera: entry}))
            path = write_camera_pose(camera, entry["pose"], entry["calibrated"])
            print(f"camera pose of {camera} saved to {path}", flush=True)
            return {"path": str(path), "calibrated_cameras": self.arm.calibrated_cameras()}

    def lens_calibration(self, op, camera=None, square_mm=None):
        """Calibrate a depth camera pair's lenses, or a single camera's lens (agent.mono_lens),
        with a ChArUco board shown on a screen (thesis.utils.charuco; the GUI's lens card). "start" (camera, square_mm: the board's
        square) looks at this harness's own frames several times a second until it has enough
        pairs, or until "stop", "fit" or an episode starts; "status"; "fit" solves, starting
        from the current calibration; "save" writes the fit to this machine's
        configs/calibration/<camera>_stereo.conf (a single camera's <camera>_lens.yaml; ignored
        by git), which depth and pixel maths use at once and on every later start; "stop" drops it all. Only between episodes. Returns the status."""
        from thesis.utils.charuco import Capture, fit, fit_mono
        from thesis.utils.zed_mini import conf_text

        if self.active and op != "status":
            raise RuntimeError("lenses cannot be calibrated during an episode")
        if op == "start":
            if camera not in self.stereo_specs and camera not in self.mono_lens:
                raise ValueError(f"no lens calibration for {camera!r}; can: {self._lens_calibratable()}")
            if not square_mm or float(square_mm) <= 0:
                raise ValueError("give the board's square size in mm")
            self._stop_lens()
            if camera in self.stereo_specs:
                right, stereo = self.arm.stereo[camera]
                size, eyes = stereo.size, 2
            else:
                h, w = (int(n) for n in self.shapes[camera][:2])
                right, size, eyes = None, (w, h), 1
            lens = {"camera": camera, "right": right, "square_m": float(square_mm) / 1000.0, "size": size,
                    "capture": Capture(size, eyes=eyes), "result": None, "saved": None, "stop": threading.Event()}
            lens["thread"] = threading.Thread(target=self._lens_loop, args=(lens,), name="lens", daemon=True)
            self.lens = lens
            lens["thread"].start()
        elif op in ("fit", "save"):
            lens = self.lens
            if lens is None:
                raise RuntimeError("start a lens calibration first")
            if op == "fit":
                self._stop_lens(keep=True)
                if lens["right"] is None:
                    lens["result"] = fit_mono(lens["capture"].pairs, lens["square_m"], lens["size"],
                                              start=self.lenses.get(lens["camera"]))
                else:
                    stereo = self.arm.stereo[lens["camera"]][1]
                    lens["result"] = fit(lens["capture"].pairs, lens["square_m"], lens["size"], start=stereo.calibration)
            else:
                if lens["result"] is None:
                    raise RuntimeError("fit first")
                path = self._save_lens(lens, conf_text) if lens["right"] is not None else self._save_mono_lens(lens)
                lens["saved"] = str(path)
        elif op == "stop":
            self._stop_lens()
        elif op != "status":
            raise ValueError(f"unknown lens calibration step {op!r}")
        return self._lens_status()

    def _lens_loop(self, lens):
        capture = lens["capture"]
        while not lens["stop"].is_set() and not capture.done and not self.active:
            obs, _ = self.controller.latest_observation()
            capture.step(obs[lens["camera"]], obs[lens["right"]] if lens["right"] else None)
            lens["stop"].wait(0.1)

    def _stop_lens(self, keep=False):
        lens = self.lens
        if lens is not None:
            lens["stop"].set()
            lens["thread"].join(timeout=5)
            if not keep:
                self.lens = None

    def _save_lens(self, lens, conf_text):
        from thesis.utils import zed_mini

        camera, result = lens["camera"], lens["result"]
        path = LENS_DIR / f"{camera}_stereo.conf"
        path.parent.mkdir(parents=True, exist_ok=True)
        note = (f"lens calibration of {camera}, written by the agent harness (Harness.lens_calibration) "
                f"{time.strftime('%Y-%m-%d %H:%M')}\n{result['pairs']} ChArUco pairs, stereo rms {result['rms']} px, "
                f"rectified row error {result['row_error']['fit']} px (median, p90); this machine's own file, ignored by git")
        path.write_text(conf_text(result["calib"], lens["size"], note))
        right, old = self.arm.stereo[camera]
        stereo = zed_mini.stereo(path, *lens["size"], **self.stereo_specs[camera])
        stereo.matcher = old.matcher
        with self.lock:
            self.arm.stereo[camera] = (right, stereo)
            self.arm.intrinsics[camera] = np.asarray(stereo.K, dtype=float)
            self.arm.distortion[camera] = np.asarray(stereo.D, dtype=float)
            self.lenses[camera] = (self.arm.intrinsics[camera], self.arm.distortion[camera])
        print(f"lens calibration of {camera} saved to {path}", flush=True)
        return path

    def _save_mono_lens(self, lens):
        from thesis.utils.charuco import lens_yaml

        camera, result = lens["camera"], lens["result"]
        path = LENS_DIR / f"{camera}_lens.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        note = (f"lens calibration of {camera}, written by the agent harness (Harness.lens_calibration) "
                f"{time.strftime('%Y-%m-%d %H:%M')}\n{result['views']} ChArUco views, rms {result['rms']} px, "
                f"fov {result['fov_deg'][0]} x {result['fov_deg'][1]} deg; this machine's own file, ignored by git")
        path.write_text(lens_yaml(result["K"], result["D"], lens["size"], note))
        with self.lock:
            self.arm.intrinsics[camera] = np.asarray(result["K"], dtype=float)
            self.arm.distortion[camera] = np.asarray(result["D"], dtype=float)
            self.lenses[camera] = (self.arm.intrinsics[camera], self.arm.distortion[camera])
        print(f"lens calibration of {camera} saved to {path}", flush=True)
        return path

    def _lens_calibratable(self):
        return sorted({*self.stereo_specs, *self.mono_lens})

    def _lens_status(self):
        lens = self.lens
        if lens is None:
            return {"camera": None, "running": False}
        result = lens["result"]
        summary = None if result is None else {k: v for k, v in result.items() if k not in ("calib", "K", "D")}
        return {"camera": lens["camera"], "running": lens["thread"].is_alive(), "square_mm": round(lens["square_m"] * 1000, 3),
                **lens["capture"].status(), "fit": summary, "saved": lens["saved"]}

    def pose_by_hand(self, on):
        """On: the arm goes limp (gravity still carried) so it can be moved by hand, the gripper
        too; off: it holds where it was let go. Only between episodes, on a robot that provides
        control.compliant."""
        if not self.can_pose:
            raise RuntimeError(f"{self.robot.name} cannot be posed by hand (it does not provide control.compliant)")
        with self.lock:
            if self.active:
                raise RuntimeError("the arm cannot be posed by hand during an episode")
            on = bool(on)
            if on == self.compliant:
                return {"compliant": on}
            if on:
                self.controller.follow(True)
                self.controller.call(lambda robot: robot.set_compliant(True))
            else:
                self.controller.follow(False)
                self.controller.call(lambda robot: robot.set_compliant(False))
            self.compliant = on
            print(f"pose by hand {'on: the arm is limp' if on else 'off: holding'}", flush=True)
            return {"compliant": on}

    def home(self):
        """Ramp the arm home and hold it there, between episodes. A limp arm (pose_by_hand) is
        held first. Returns {"compliant": False}."""
        with self.lock:
            if self.active:
                raise RuntimeError("the arm cannot be homed during an episode")
            if self.compliant:
                self.controller.follow(False)
                self.controller.call(lambda robot: robot.set_compliant(False))
                self.compliant = False
            self.controller.reset_scene(False)
            print("homed", flush=True)
            return {"compliant": False}

    def start_episode(self, directive, goals=None, seed=None, hardware_notes=None, player=None):
        """Reset the scene, start recording, and return the first observation, with the system
        prompt and tool schema the client must send (exactly what is recorded). Everything
        about the task, the scene and the rig goes in that first user message, never in the
        system prompt: the `directive` (required: what to do, and what the goals show and what
        to do with them), stored as the episode's LeRobot task; the `goals`, an ordered list of
        {"tag", and one of "capture": id | "jpeg": bytes | "render": camera}, shown first,
        labelled "goal <n>: <tag>"; and `hardware_notes` (words, by default the embodiment's
        `hardware_notes`), what the rig is like: where the cameras sit, what the arm can't reach,
        what it does differently from what it's told. `seed` redraws the
        scene from it, on a robot that provides privileged.reseed (refused on any other).
        `player` ({"backend", "model"}) is recorded with the transcript, never shown."""
        if not isinstance(directive, str) or not directive.strip():
            raise ValueError("start_episode needs a directive: the task in words (with goals, what they "
                             "show and what to do with them)")
        directive = directive.strip()
        goals = list(goals or [])
        self._stop_lens()
        notes = self.hardware_notes if hardware_notes is None else str(hardware_notes).strip()
        if seed is not None and "privileged.reseed" not in self.provides:
            raise ValueError(f"{self.robot.name} cannot redraw its scene from a seed (it does not provide "
                             "privileged.reseed); start the episode without one")
        with self.lock:
            if self.active:
                raise RuntimeError("an episode is running: end it first (end_episode)")
            if self.pending is not None:
                raise RuntimeError("the last episode is waiting for its verdict: finish_episode or discard_episode")
            if self.opts.get("record", True) and self.recorder is None:
                raise RuntimeError("no dataset is open: open_dataset(repo_id) first")
            if self.compliant:
                self.pose_by_hand(False)
            note = self._surface_control_error()
            if note:
                print(note, flush=True)
            self.controller.stop()
            self.sandbox.reset()
            if seed is not None:
                self.controller.call(lambda robot: robot.reseed(int(seed)))
            self.seed = None if seed is None else int(seed)
            self.controller.reset_scene(self.self_resetting)
            goal_items = [self._goal(i + 1, g) for i, g in enumerate(goals)]
            self.calls = 0
            self.still_calls = 0
            text = f"Directive: {directive}\n{self._status_line()}"
            if notes:
                text += "\nHardware notes:\n" + notes
            sent, refs = self._encode([*goal_items, *self._views()])
            first = {"text": text, "images": refs, **({"player": dict(player)} if player else {})}
            self.controller.begin_recording(directive, [_row("system", SYSTEM_PROMPT), _row("user", json.dumps(first))])
            self.arm.begin_episode()
            self.started_at = self.last_return = time.monotonic()
            self.active, self.directive, self.player = True, directive, dict(player) if player else None
            print(f"episode {self.episode_index} started", flush=True)
            self._live({"kind": "start", "seed": self.seed, "episode_index": int(self.episode_index),
                        "directive": directive, "player": player,
                        "images": [{"label": s["label"], "jpeg": s["jpeg"]} for s in sent]}, new=True)
            return {"system": SYSTEM_PROMPT, "tools": [EXECUTE_CODE_SCHEMA], "text": text, "images": sent,
                    "episode_index": int(self.episode_index)}

    def execute_code(self, code, budget=None, intent=None):
        """Run `code` in the episode's namespace and return what it printed, its error, a
        status line and the views it showed. `budget` (the client's turn and context use
        against their limits, one line) is appended to the status line, so the model sees it
        and the transcript records it. `intent` is the call's stated reasoning (the tool's
        first argument), recorded with the code; a model's call without one still runs, with a
        note asking for it (`intent=""`), while None (a person at a REPL) asks for nothing.
        A call that ran done() ends the episode."""
        with self.lock:
            if not self.active:
                raise RuntimeError("no active episode: call start_episode first")
            code = str(_joined(code))
            self.calls += 1
            note = self._surface_control_error()
            intent = None if intent is None else str(intent).strip()
            arguments = {"code": code} if intent is None else {"intent": intent, "code": code}
            call = {"type": "function", "function": {"name": "execute_code", "arguments": json.dumps(arguments)}}
            self.controller.enqueue_events([_row("assistant", None, [call])])
            self.arm.begin_call()
            limit = int(self.opts.get("max_still_calls") or 0)
            still = getattr(self, "still_calls", 0)
            if intent is not None and limit and still >= limit:
                self.arm.must_move = still
            self._live({"kind": "code", "code": code, **({"intent": intent} if intent else {})})
            t0 = time.monotonic()
            think = t0 - (self.last_return or t0)
            try:
                result = self.sandbox.run(code)
                output, error, timed_out = result.output, result.error, result.timed_out
            finally:
                elapsed = time.monotonic() - t0
                moved = getattr(self.arm, "moved", True)
                shown, finished = self.arm.end_call()
                self.last_return = time.monotonic()
            views = self.opts.get("call_views", "moved")
            if finished is None and (views is True or (views == "moved" and moved)):
                shown = [*shown, *self._views(" after the call")]
            sent, refs = self._encode(shown)
            later = self._surface_control_error()
            notes = [n for n in (note, later) if n]
            if intent is not None and finished is None:
                self.still_calls = 0 if moved else still + 1
                if limit and self.still_calls == limit:
                    notes.append(f"[harness] the last {limit} calls left the arm still: the next one must move it "
                                 "before it reads a camera.")
            if intent == "":
                notes.append('[harness] the call ran, but execute_code takes an "intent" before the code: '
                             f"{INTENT_PARTS}")
            if timed_out:
                self.controller.stop()
                notes.append(f"[harness] the call timed out after {self.opts['exec_timeout_s']:g} s; the arm was stopped")
            limit = int(self.opts.get("max_output_chars") or 4000)
            output, error = _capped(output, limit), _capped(error, limit)
            if notes:
                output = "\n".join([output, *notes]) if output else "\n".join(notes)
            status = self._status_line()
            if budget:
                status = f"{status}\n{str(budget).strip()}"
            self.controller.enqueue_events([_row("tool", json.dumps({
                "output": output, "error": error, "status": status, "shown": refs, "elapsed_s": round(elapsed, 3),
                "think_s": round(think, 3),
                **({} if finished is None else {"done": {"success": finished[0], "summary": finished[1]}})}))])
            self._live({"kind": "result", "output": output, "error": error, "status": status, "images": shown})
            out = {"output": output, "error": error, "status": status, "elapsed_s": round(elapsed, 3),
                   "think_s": round(think, 3),
                   "images": sent, "done": False, "success": None, "summary": None, "episode_active": True}
            if finished is not None:
                success, summary = finished
                ended = self._end(success, summary)
                out.update(done=True, success=success, summary=summary, episode_active=False, ended=ended)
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
        """End the active episode without done() (a limit, an abort): it then waits for
        finish_episode or discard_episode. `success` is a claim, not a verdict. Returns
        {"pending", "frames", "robot_verdict"}, or {"pending": False} with none active."""
        with self.lock:
            if not self.active:
                return {"pending": self.pending is not None, "frames": 0, "robot_verdict": None}
            return self._end(None if success is None else bool(success), summary)

    def finish_episode(self, verdict=None, judgement=None):
        """Save the ended episode with its verdict (True, False, or None: no verdict), and the
        judge's `judgement` (judge.py, as JSON text) in a `judge` row on its last frame. Returns
        {"episode_index", "frames", "verdict"}."""
        with self.lock:
            if self.active:
                raise RuntimeError("the episode is still running: end it first (end_episode)")
            if self.pending is None:
                raise RuntimeError("no ended episode is waiting for a verdict")
            verdict = None if verdict is None else bool(verdict)
            judgement = _joined(judgement)
            t0 = time.monotonic()
            self.saving = {"desc": "saving", "n": 0, "total": self.pending["frames"], "elapsed_s": 0.0}

            def report(desc, n, total):
                self.saving = {"desc": desc, "n": n, "total": total, "elapsed_s": round(time.monotonic() - t0, 1)}

            try:
                with datasets_progress(report):
                    index = self.controller.save_recording(verdict, [_row("judge", judgement)] if judgement else [])
                    ended, self.pending = self.pending, None
                    if index is not None:
                        self.dataset_episodes.append({"index": int(index), "frames": ended["frames"],
                                                      "task": ended["directive"], "verdict": verdict if self.judge else None,
                                                      "player": ended["player"], "session": True})
                    if self.recorder is not None:
                        self.episode_index = self.recorder.num_episodes
                    print(f"episode {index} saved: verdict={verdict}", flush=True)
                    if index is not None:
                        report("reopening the dataset", None, None)
                        self._reopen_dataset()
            finally:
                self.saving = None
            if judgement:
                self._live({"kind": "judgement", **json.loads(judgement)})
            self._live({"kind": "saved", "episode_index": index, "verdict": verdict})
            return {"episode_index": index, "frames": ended["frames"], "verdict": verdict}

    def discard_episode(self):
        """Drop the running or ended episode without saving it."""
        with self.lock:
            if self.active:
                self._end(None, "discarded")
            if self.pending is None:
                return {"discarded": False}
            self.controller.discard_recording()
            self.pending = None
            print(f"episode {self.episode_index} discarded", flush=True)
            self._live({"kind": "discarded"})
            return {"discarded": True}

    def stop(self):
        """Halt motion now: queued waypoints are dropped and the arm holds where it is.
        Takes no lock, so it works while a call is running."""
        self.controller.stop()
        return "stopped: " + self.status()

    def interrupt(self):
        """Abort the running call: its motion stops, its code is killed (the namespace is
        reset) and it returns at once. Takes no lock; the episode stays active."""
        self.sandbox.interrupt()
        self.controller.stop()
        return "interrupted"

    def status(self):
        """One line: gripper and end effector pose."""
        return self._status_line() if self.active else "no active episode | " + self._status_line()

    def shutdown(self):
        """Stop motion, save an active or ended episode without a verdict, finalize the dataset,
        home and disconnect the robot. Every wait is bounded and each step is printed; the robot
        is disconnected (which homes a real arm) whatever an earlier step did."""
        try:
            print("stopping the arm and the running call...", flush=True)
            self.controller.halt()
            self.sandbox.close()
            if self.lock.acquire(timeout=10):
                try:
                    if self.active:
                        self._end(None, "server shut down", home=False)
                    if self.pending is not None:
                        print("saving the last episode without a verdict...", flush=True)
                        self.finish_episode(None)
                except Exception as err:  # noqa: BLE001 - keep shutting down
                    print(f"could not save the last episode: {err!r}", flush=True)
                finally:
                    self.lock.release()
            else:
                print("a call did not stop within 10 s; the active episode is not saved", flush=True)
            self.controller.close()
            if self.recorder is not None:
                print("finalizing the dataset...", flush=True)
                try:
                    if self.recorder.has_pending_frames():
                        self.recorder.clear_episode_buffer()
                    self.recorder.finalize()
                except Exception as err:  # noqa: BLE001 - keep shutting down
                    print(f"dataset finalize failed: {err!r}", flush=True)
        finally:
            print("disconnecting the robot (a real arm homes)...", flush=True)
            try:
                self.robot.disconnect()
            except Exception as err:  # noqa: BLE001 - nothing left to protect
                print(f"robot did not disconnect cleanly: {err!r}", flush=True)
            print("harness stopped", flush=True)

    def describe(self):
        """What a client needs to build itself: the robot, its cameras, state names and
        what it provides, who judges, and the harness's state."""
        return {"robot": self.robot.name, "cameras": list(self.cameras), "fps": self.fps,
                "state_names": list(self.state_names), "provides": sorted(self.provides),
                "judge": self.judge, "record": bool(self.opts.get("record", True)),
                "repo_id": self.repo_id, "episode_active": self.active, "pending": self.pending is not None,
                "robot_verdict": self.pending["robot_verdict"] if self.pending else None,
                "pending_frames": self.pending["frames"] if self.pending else None, "compliant": self.compliant,
                "calibratable": sorted(self.lenses), "lens_calibratable": self._lens_calibratable()}


class AgentSession:
    """The `agent` session kind: serves the harness's public methods, images as JPEG.
    Closing it (or the client dropping) stops motion but keeps the episode, so a client
    that reconnects carries on where it was."""

    METHODS = ("start_episode", "execute_code", "log_message", "live", "end_episode", "finish_episode",
               "discard_episode", "stop", "interrupt", "status", "describe", "datasets", "open_dataset", "dataset_info",
               "capture", "pose_by_hand", "home", "calibration_sample", "save_camera_pose", "lens_calibration")

    def __init__(self, harness, body):
        self.harness = harness
        self.quality = body.get("jpeg_quality", 90)
        self.label = str(body.get("client") or "agent")
        self.accepted = {**harness.describe(), "namespace": NAMESPACE_DOC, "tool": EXECUTE_CODE_SCHEMA}

    def call(self, method, args):
        if method not in self.METHODS:
            raise wire.ProtocolError(wire.ErrorCode.UNSUPPORTED,
                                     f"{method!r} is not served; methods: {list(self.METHODS)}")
        return wire.jpeg(getattr(self.harness, method)(*args), self.quality)

    def close(self):
        self.harness.controller.stop()


class ControlSession(AgentSession):
    """The `control` session kind: every `agent` method but start_episode and execute_code,
    for a client that must act while another holds the episode (the GUI interrupting a call,
    capturing, posing, judging, or logging a Claude Code player's turns). Closing it does not
    stop the arm."""

    METHODS = tuple(m for m in AgentSession.METHODS if m not in ("start_episode", "execute_code"))

    def close(self):
        pass


class WatchSession:
    """The `watch` session kind: the live log, camera frames and state (Harness.watch), as JPEG."""

    label = "watch"

    def __init__(self, harness, body):
        self.harness = harness
        self.quality = body.get("jpeg_quality", 85)
        self.accepted = harness.describe()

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
          f"({'resets itself' if harness.self_resetting else 'homes after each episode; the operator resets the scene'})\n"
          f"  cameras  {', '.join(harness.cameras) or 'none'}\n"
          f"  judge    {harness.judge or 'none'}\n"
          f"  records  {'the dataset a client opens' if opts.get('record', True) else 'nothing (agent.record=false)'}",
          flush=True)
    server = wire.Server({"agent": lambda body, options: AgentSession(harness, body),
                          "control": lambda body, options: ControlSession(harness, body),
                          "watch": lambda body, options: WatchSession(harness, body)})
    try:
        wire.serve(server, host=host, port=port)
    except KeyboardInterrupt:
        print("\nshutting down", flush=True)
    finally:
        # a second Ctrl-C would land inside shutdown and skip the rest of it, disconnect
        # included; every step is bounded, so let it finish
        def busy(*_):
            print("\nstill shutting down; wait for 'harness stopped'", flush=True)

        signal.signal(signal.SIGINT, busy)
        signal.signal(signal.SIGTERM, busy)
        harness.shutdown()
