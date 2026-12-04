"""Chunked action drivers for real-robot rollouts: dataset-keyed observation frames in,
one raw action vector per control tick out.

`ChunkDriver` runs the model in-process, `RemoteDriver` on scripts/serve.py; the eval
config's `server:` knob picks between them.

Must stay free of lerobot's hardware stack: the inference server imports ChunkDriver on a
GPU box with none of it installed. The wire's only lerobot import is the transport
protocol (MessagePack, NumPy and PIL).
"""

import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ...datasets.lerobot import resolve_slice
from ...utils.normalize import Normalizer
from ...utils.smoothing import smooth_actions
from ...utils.spec import action_entry, raw_index, spec_fields, split_index
from ...utils.wire import MessageType, Session, rgb


def _filter_kwargs(cfg):
    """eval `action_filter:` -> smooth_actions kwargs, or None when disabled."""
    opts = dict(cfg.get("action_filter") or {})
    return opts if opts.pop("enabled", False) else None


def _plain(cfg):
    """A config node as plain containers, safe to pickle across the wire."""
    if cfg is None:
        return {}
    try:
        from omegaconf import OmegaConf
        if OmegaConf.is_config(cfg):
            return OmegaConf.to_container(cfg, resolve=True)
    except ImportError:
        pass
    return dict(cfg)


def load_goal_image(path):
    """Goal image file -> (H, W, 3) uint8 RGB."""
    import cv2

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"goal image not readable: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def make_driver(model, cfg, obs_features):
    """The in-process driver: every model acts through ChunkDriver, a goal-conditioned one
    with its goal filled in (see ChunkDriver)."""
    return ChunkDriver(model, cfg, obs_features)


def _warm_history(hold, acts, action_len, frame):
    """Fill a still-empty executed-action history with this episode's hold action.

    `hold` is a raw action, or a callable deriving one from the episode's first frame.
    """
    if hold is None or not action_len or acts:
        return
    row = hold(frame) if callable(hold) else hold
    if row is not None:
        acts.extend([np.asarray(row, dtype=np.float32)] * action_len)


INFERENCE_DEFAULTS = {
    "mode": "sync",
    "merge": "aligned",
    "refill_s": 0.0,
    "blend_steps": 0,
    "blend_weight": 1.0,
    "blend_dims": None,
}


def inference_settings(cfg):
    """eval `inference:` merged over its defaults (see AsyncChunks for the keys)."""
    out = {**INFERENCE_DEFAULTS, **_plain((cfg or {}).get("inference"))}
    unknown = sorted(set(out) - set(INFERENCE_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown eval.inference keys {unknown}; known: {sorted(INFERENCE_DEFAULTS)}")
    if out["mode"] not in ("sync", "async"):
        raise ValueError(f"eval.inference.mode={out['mode']!r}: expected sync or async")
    if out["merge"] not in ("aligned", "append"):
        raise ValueError(f"eval.inference.merge={out['merge']!r}: expected aligned or append")
    if not 0.0 <= float(out["blend_weight"]) <= 1.0:
        raise ValueError("eval.inference.blend_weight must be in [0, 1]")
    return out


class AsyncChunks:
    """Plans the next chunk on a worker thread while the current one plays, after
    LeRobot's remote `ChunkRuntime` (lerobot/inference/execution.py), minus its policy and
    RTC coupling.

    Each tick, a request starts once the buffered playback falls to the refill threshold,
    `max(refill_s, recent worst turnaround + one tick)`, so a reply normally lands before
    the buffer runs dry. One request is in flight at a time. A chunk predicted from the
    observation at tick `c` and arriving at tick `t` has its first `t - c` actions already
    in the past:

    - `merge: aligned` drops those and replaces the buffered future with the rest,
      blending the first `blend_steps` overlapping slots as
      `old + blend_weight * (new - old)` over `blend_dims` (all dims when null; leave a
      gripper out). A reply with nothing left after the trim is discarded.
    - `merge: append` keeps the whole chunk and queues it after the current one.

    Progress is counted in control ticks, not wall time, so the two machines' clocks never
    need to agree. When the buffer does run dry the tick blocks on the reply, which the
    latency panel reports as `starve`.
    """

    WINDOW = 100

    def __init__(self, settings, dt):
        self.dt = float(dt)
        self.merge = settings["merge"]
        self.refill_s = float(settings["refill_s"])
        self.blend_steps = int(settings["blend_steps"])
        self.blend_weight = float(settings["blend_weight"])
        dims = settings["blend_dims"]
        self.blend_dims = None if dims is None else [int(d) for d in dims]
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chunk-planner")
        self._future = None
        self._generation = 0
        self._first_turnaround = None
        self._turnarounds = deque(maxlen=self.WINDOW)
        self.stats = {"requests": 0, "trimmed": 0, "discarded": 0, "starved": 0}

    def reset(self):
        """A new episode: a reply still in flight belongs to the old one and is dropped."""
        self._generation += 1

    def threshold(self):
        recent = max(self._turnarounds) if self._turnarounds else self._first_turnaround
        return max(self.refill_s, (recent or 0.0) + self.dt)

    def tick(self, driver):
        self._collect(driver, block=False)
        if self._future is None and len(driver._buffer) * self.dt <= self.threshold():
            self._submit(driver)
        started = time.perf_counter()
        while not driver._buffer:
            if self._future is None:
                self._submit(driver)
            self._collect(driver, block=True)
        # an episode's first chunk is always waited for; only a dry buffer mid-episode starves
        if driver._t and (waited := time.perf_counter() - started) > 1e-3:
            self.stats["starved"] += 1
            driver._latency = {**(driver._latency or {}), "starve": waited}

    def _submit(self, driver):
        window, actions, cursor = driver._window(), driver._executed(), driver._t
        driver.steps_taken = cursor
        self.stats["requests"] += 1
        self._future = (self._pool.submit(driver.predict_window, window, actions),
                        cursor, self._generation, time.perf_counter())

    def _collect(self, driver, block):
        if self._future is None or not (block or self._future[0].done()):
            return
        future, cursor, generation, submitted = self._future
        self._future = None
        chunk = [np.asarray(a, dtype=np.float32) for a in future.result()]
        turnaround = time.perf_counter() - submitted
        if self._first_turnaround is None:
            self._first_turnaround = turnaround
        else:
            self._turnarounds.append(turnaround)
        driver._latency = {**(driver._latency or {}), "turnaround": turnaround}
        if generation != self._generation:
            return
        if self.merge == "append":
            driver._buffer.extend(chunk)
            return
        trim = driver._t - cursor
        self.stats["trimmed"] += min(trim, len(chunk))
        future_actions = chunk[trim:]
        if not future_actions:
            self.stats["discarded"] += 1
            return
        old = list(driver._buffer)
        for i in range(min(self.blend_steps, len(old), len(future_actions))):
            dims = slice(None) if self.blend_dims is None else self.blend_dims
            blended = future_actions[i].copy()
            blended[dims] = old[i][dims] + self.blend_weight * (future_actions[i][dims] - old[i][dims])
            future_actions[i] = blended
        driver._buffer.clear()
        driver._buffer.extend(future_actions)

    def close(self):
        self._pool.shutdown(wait=True, cancel_futures=True)


class BaseDriver:
    """Chunk bookkeeping shared by both implementations: keep a dense history of the
    observation columns the model reads, replan when the executed chunk runs out, and
    hand each replan only the frames at the model's conditioning offsets.

    The offsets may be sparse (e.g. `[-11, -5, 0]` out of a 12-frame history): the dense
    buffer is what the control loop fills, the offset window is what inference sees.

    No rig reports the actions already executed -- an observation frame does not carry the
    action that produced it -- so this driver is their only source of truth, remembering
    what it commanded and replaying that as a second window.
    """

    @property
    def requires(self):
        """The observation columns the model reads (the environment contract)."""
        return set(self.columns)

    def _configure(self, columns, offsets, execute_len, action_offsets=(), cfg=None):
        """`cfg` is the eval config on the robot side, whose `inference:` may make
        replanning asynchronous (AsyncChunks); without one, replanning blocks."""
        self.columns = list(columns)
        self.offsets = list(offsets)
        self.obs_len = 1 - self.offsets[0]
        self.execute_len = int(execute_len)
        self.action_offsets = list(action_offsets)
        self.action_len = -self.action_offsets[0] if self.action_offsets else 0
        settings = inference_settings(cfg)
        self._async = (AsyncChunks(settings, 1.0 / float(cfg.get("fps", 30)))
                       if settings["mode"] == "async" else None)
        self.reset()

    def reset(self, hold_action=None):
        """`hold_action` is the raw action that leaves the robot where it stands, or a
        callable deriving one from the episode's first frame. It warms the executed-action
        history to match training, which clamps that window onto the episode's first row.
        """
        self._hist = deque(maxlen=self.obs_len)
        self._acts = deque(maxlen=self.action_len)
        self._buffer = deque()
        self._latency = None
        self._hold = hold_action
        self._t = 0
        self.steps_taken = None
        if getattr(self, "_async", None) is not None:
            self._async.reset()


    def _record_latency(self, **spans) -> None:
        """Seconds spent on each part of the replan that just ran, held for the caller
        to collect."""
        self._latency = spans

    def take_latency(self) -> dict | None:
        """The last replan's timings, once, or None if none has happened since."""
        latency, self._latency = self._latency, None
        return latency

    def step(self, frame):
        """One dataset-keyed observation frame in, one raw action vector out."""
        self._hist.append({col: frame[col] for col in self.columns})
        _warm_history(self._hold, self._acts, self.action_len, frame)
        if self._async is not None:
            self._async.tick(self)
        elif not self._buffer:
            self.steps_taken = self._t
            self._buffer.extend(self.predict_window(self._window(), self._executed()))
        action = self._buffer.popleft()
        self._t += 1
        if self.action_len:
            # recorded after the pop, so a replan at tick t sees actions from ticks < t
            self._acts.append(np.asarray(action, dtype=np.float32))
        return action

    def _window(self):
        """The buffered frames at the model's conditioning offsets, the oldest repeated
        until the episode is long enough."""
        hist = list(self._hist)
        hist = [hist[0]] * (self.obs_len - len(hist)) + hist
        return [hist[self.obs_len - 1 + o] for o in self.offsets]

    def _executed(self):
        """One already-commanded action per `action_offsets` entry, `None` where the
        episode is not yet old enough to have one.
        """
        acts = list(self._acts)
        return [acts[len(acts) + o] if len(acts) + o >= 0 else None
                for o in self.action_offsets]

    def predict_window(self, window, actions=()):
        """Frames at `self.offsets` plus the actions at `self.action_offsets` -> the next
        `execute_len` raw action vectors.
        """
        raise NotImplementedError

    def close(self):
        if getattr(self, "_async", None) is not None:
            self._async.close()


class ChunkDriver(BaseDriver):
    """In-process inference: map columns onto the model's conditioning fields, normalize
    observations, run the model, and unnormalize actions with the stats restored from its
    checkpoint.

    Also the server half of the remote path: scripts/serve.py builds one of these from the
    observation schema the client sent and replays received windows through it.

    A model with an `act` method (GenericModel) acts through it, so its `actor:` decides how
    a chunk is chosen (its policy head, MPC through a world model, tree search); any other
    model's `predict` output for its action stream is executed. A goal-conditioned model
    reads a goal row per sampled-row name of each field in `model.goal_fields`, after the
    history rows. Each goal field's goal is, in order of precedence:
      eval.goal_images: {field: path}   an RGB image file (camera fields)
      eval.goal_state: [...]            raw units, for the `observation.state` field
      privileged.goal_image.<cam>       the frame's own goal view, when the rig renders one
                                        (Genesis does, per episode)
    """

    def __init__(self, model, cfg, obs_features):
        self.model = model
        self.device = next(model.parameters()).device
        stats = getattr(model, "norm_stats", None)
        method = getattr(model, "norm_method", "mean_std")
        self.normalizer = Normalizer(stats, method=method).to(self.device) if stats else None
        size = cfg.get("image_size")
        self.image_size = tuple(int(v) for v in size) if size else None
        self.action_filter = _filter_kwargs(cfg)

        self.action_stream = model.action_stream
        self.action_field = model.action_field
        self._check_model(model)

        self.goal_fields = {f: list(v) for f, v in
                            dict(getattr(model, "goal_fields", None) or {}).items()}
        declared = dict(getattr(model, "field_offsets", None) or {})
        fields = set(declared) if hasattr(model, "act") else {
            f for name, spec in model.conditioning.items() for f in spec_fields(name, spec)}
        fields |= set(getattr(model, "source_fields", ()) or ())
        fields -= set(self.goal_fields) - set(declared)
        if hasattr(model, "act"):
            # actions are never observed: past ones come from the executed history below,
            # planned ones from the model's own actor
            fields.discard(self.action_field)
        self._static_goals = self._load_static_goals(cfg)
        self._frame_goals = {}
        self.window_goals = None

        self.action_context, self.action_context_field = (
            action_entry(model.conditioning) or (None, None)
        )
        action_offsets = ()
        if self.action_context is not None and hasattr(model, "act"):
            # an acting model lists in field_offsets only the rows it must be handed; the
            # actions it plans itself (a world model's candidate chunk) are not among them
            history = declared.get(self.action_context_field) or []
            if any(o >= 0 for o in history):
                raise ValueError(
                    f"the model reads actions at offsets {history}, but a rollout only knows "
                    f"actions it has already executed: every offset must be negative.")
            if not history:
                self.action_context = self.action_context_field = None
        if self.action_context is not None:
            spec = model.conditioning[self.action_context]
            action_offsets = (self._history_offsets(spec) if not hasattr(model, "act") else
                              list(declared[self.action_context_field]))
            # an A2A source reading the action field widens the window the
            # executed-action history must fill, so union in its declared offsets
            declared_action = (dict(getattr(model, "field_offsets", None) or {})
                               .get(self.action_context_field) or [])
            action_offsets = sorted(set(action_offsets) | {o for o in declared_action if o < 0})
            # a codec stream's `dim` is its latent width; the rows handed to the model are
            # raw actions, which the stream's encoder turns into that latent
            enc = spec.get("encoder")
            enc_spec = (getattr(model, "encoder_specs", None) or {}).get(enc) or {}
            self.action_context_dim = int(enc_spec.get("in_dim") or spec["dim"])
            predicted_dim = int(getattr(model, "action_dim", 0)
                                or model.predict_spec[self.action_stream]["dim"])
            if self.action_context_dim != predicted_dim:
                raise ValueError(
                    f"stream '{self.action_context}' reads {self.action_context_dim}-dim "
                    f"actions but '{self.action_stream}' predicts {predicted_dim}-dim ones; "
                    f"the executed chunk is what feeds the history, so they must match."
                )
            fields.discard(self.action_context_field)

        self.task = cfg.get("task") or None
        columns = dict(cfg.get("columns") or {})
        self.field_to_col = {field: columns.get(field, field) for field in sorted(fields)}
        missing = [c for c in self.field_to_col.values() if c not in obs_features]
        if missing:
            raise ValueError(
                f"model fields read columns {missing} which this robot does not produce; "
                f"available: {sorted(obs_features)}. Remap with eval `columns:`."
            )
        self._visual_fields = {
            f for f, c in self.field_to_col.items()
            if obs_features[c]["dtype"] in ("video", "image")
        }
        self.visual = {self.field_to_col[f] for f in self._visual_fields}
        self.slices = {
            field: np.asarray(
                resolve_slice(patterns, obs_features[self.field_to_col[field]]["names"], field),
                dtype=np.int64,
            )
            for field, patterns in dict(cfg.get("slices") or {}).items()
        }

        dense = list(range(1 - int(getattr(model, "obs_len", 1)), 1))
        declared = dict(getattr(model, "field_offsets", None) or {})
        self.field_offsets = {f: list(declared.get(f) or dense) for f in self.field_to_col}
        union = sorted({o for offs in self.field_offsets.values() for o in offs})
        override = cfg.get("execute_len")
        if getattr(model, "chunk_len", None) is None and override is None:
            raise ValueError(f"{type(model).__name__} declares no action chunk length: set "
                             f"eval.execute_len")
        chunk_len = self._chunk_len(model) if getattr(model, "chunk_len", None) else int(override)
        execute_len = (
            getattr(model, "execute_len", chunk_len) if override is None else int(override)
        )
        execute_len = min(execute_len, chunk_len) if override is None else execute_len
        if not 1 <= execute_len <= chunk_len:
            raise ValueError(
                f"eval execute_len={execute_len} is outside the model's chunk of "
                f"{chunk_len} steps."
            )
        self._configure(self.field_to_col.values(), union, execute_len, action_offsets, cfg)

    @property
    def requires(self):
        """The columns read, plus the rig's goal view for every goal no config supplies."""
        return set(self.columns) | {self._goal_column(f) for f in self.goal_fields
                                    if f not in self._static_goals}

    def _load_static_goals(self, cfg):
        goals = {}
        for field, image in dict(cfg.get("goal_images") or {}).items():
            goals[str(field)] = (load_goal_image(image) if isinstance(image, (str, Path))
                                 else np.asarray(image, dtype=np.uint8))
        if cfg.get("goal_state") is not None:
            goals["observation.state"] = np.asarray(cfg.goal_state, dtype=np.float32)
        unknown = sorted(set(goals) - set(self.goal_fields))
        if unknown:
            raise ValueError(f"eval goals for {unknown}, which the model reads no goal from "
                             f"(goal fields: {sorted(self.goal_fields)})")
        return goals

    @staticmethod
    def _goal_column(field):
        return "privileged.goal_image." + field.rsplit(".", 1)[-1]

    def step(self, frame):
        self._frame_goals.update(self.frame_goals(frame))
        return super().step(frame)

    def frame_goals(self, frame):
        """The goal views a frame carries, {field: raw goal}, for fields no config fixes."""
        return {f: frame[self._goal_column(f)] for f in self.goal_fields
                if f not in self._static_goals and self._goal_column(f) in frame}

    def _goal_rows(self, field, batch):
        """(B, n, ...) goal rows of `field` for the model: n = its sampled-row names. A
        BatchDriver sets `window_goals` to one goal per window; otherwise one goal is shared."""
        n = len(self.goal_fields[field])
        per_window = (self.window_goals or {}).get(field)
        if per_window is not None:
            rows = torch.cat([self._goal_row(field, g) for g in per_window])
            return rows[:, None].expand(batch, n, *rows.shape[1:])
        goal = self._static_goals.get(field)
        if goal is None:
            goal = self._frame_goals.get(field)
        row = self._goal_row(field, goal)
        return row[:, None].expand(batch, n, *row.shape[1:])

    def _goal_row(self, field, goal):
        """One raw goal -> its (1, ...) model row: an image resized like the frames, or a
        normalized vector."""
        if goal is None:
            raise ValueError(
                f"the model reads a goal from '{field}': set eval.goal_images={{{field}: path}}"
                f" (or eval.goal_state for observation.state), or drive a rig that renders "
                f"'{self._goal_column(field)}'")
        goal = torch.as_tensor(np.asarray(goal))
        if goal.dtype == torch.uint8:
            image = goal.permute(2, 0, 1)[None]
            if self.image_size and image.shape[-2:] != self.image_size:
                flat = F.interpolate(image.float(), size=self.image_size, mode="area")
                image = flat.round().clamp(0, 255).to(torch.uint8)
            row = image.to(self.device)
        else:
            row = goal.to(self.device).float().view(1, -1)
            if self.normalizer is not None:
                row = self.normalizer.normalize(field, row)
        return row

    def _executed_window(self, actions):
        """Already-commanded actions -> the (1, T, dim) conditioning block, normalized.

        Slots older than the episode are front-clamped onto the oldest action there is,
        matching the dataset reader. Clamping must happen after normalization, so that
        with nothing executed yet the rows stay at normalized zero, the dataset's centre.
        """
        rows = torch.zeros(
            1, len(self.action_offsets), self.action_context_dim, device=self.device
        )
        present = [i for i, action in enumerate(actions) if action is not None]
        if present:
            raw = torch.as_tensor(
                np.stack([np.asarray(actions[i], dtype=np.float32) for i in present]),
                device=self.device,
            ).unsqueeze(0)
            if self.normalizer is not None:
                raw = self.normalizer.normalize(self.action_context_field, raw)
            rows[0, present] = raw[0]
            # `_executed` drops the OLDEST offsets first, so the gap is a leading run
            rows[0, :present[0]] = raw[0, 0]
        return rows

    def predict_window(self, window, actions=()):
        return self.predict_windows([window], [actions])[0]

    def _chunk_len(self, model):
        return model.chunk_len

    def _check_model(self, model):
        if self.action_stream is None and not hasattr(model, "act"):
            raise ValueError(
                "chunked eval executes a predicted action chunk, but no stream of this "
                "model's `predict:` carries actions. Mark one with `role: action`."
            )
        self.action_field = self.action_field or "action"

    def _history_offsets(self, spec):
        """The executed-action offsets the action-conditioning stream reads."""
        action_offsets, sampled = split_index(raw_index(spec))
        if sampled or (action_offsets and action_offsets[-1] >= 0):
            raise ValueError(
                f"stream '{self.action_context}' conditions on actions at "
                f"'{spec['index']}', but a rollout only knows actions it has already "
                f"executed: every offset must be negative."
            )
        return action_offsets

    def _prepare(self, windows, actions_per_env=None):
        """`B` conditioning windows (+ executed actions) -> the model's `obs` dict: visual
        fields as (B, T, C, H, W) uint8 at `image_size`, the rest normalized floats."""
        batch = len(windows)
        actions_per_env = list(actions_per_env or [()] * batch)
        rows = [dict(zip(self.offsets, window, strict=True)) for window in windows]
        obs = {}
        for field, col in self.field_to_col.items():
            sel = self.slices.get(field)
            stack = [
                np.stack([row[o][col] if sel is None else row[o][col][sel]
                          for o in self.field_offsets[field]])
                for row in rows
            ]
            raw = torch.as_tensor(np.stack(stack))   # (B, T, ...), on the CPU
            if field in self._visual_fields:
                raw = raw.permute(0, 1, 4, 2, 3)                # (B, T, C, H, W) uint8
                if self.image_size and raw.shape[-2:] != self.image_size:
                    # MPS rejects an area pool whose input is not divisible by its output, so
                    # that backend resizes on the CPU like the dataset does
                    if self.device.type != "mps":
                        raw = raw.to(self.device)
                    steps = raw.shape[1]
                    flat = F.interpolate(raw.flatten(0, 1).float(), size=self.image_size,
                                         mode="area")
                    raw = (flat.round().clamp(0, 255).to(torch.uint8)
                           .view(batch, steps, *flat.shape[1:]))
                raw = raw.to(self.device)
            else:
                raw = raw.to(self.device).float()
                if self.normalizer is not None:
                    raw = self.normalizer.normalize(field, raw)
            if field in self.goal_fields:
                raw = torch.cat([raw, self._goal_rows(field, batch).to(raw.dtype)], dim=1)
            obs[field] = raw
        for field in self.goal_fields:
            if field not in obs:
                obs[field] = self._goal_rows(field, batch)
        if self.action_context is not None:
            obs[self.action_context_field] = torch.cat(
                [self._executed_window(actions) for actions in actions_per_env], dim=0
            )
        if self.task is not None:
            obs["task"] = [self.task] * batch
        return obs

    def predict_windows(self, windows, actions_per_env=None):
        """`B` conditioning windows -> `B` chunks, in ONE forward pass."""
        started = time.perf_counter()
        obs = self._prepare(windows, actions_per_env)
        if hasattr(self.model, "act"):
            chunk = self.model.act(obs)
        else:
            chunk = self.model.predict(obs)[self.action_stream]
        if self.action_filter is not None:
            # must run on the whole chunk, before the cut to execute_len: the filter's
            # window reaches past the executed prefix, so cutting first changes its edges
            chunk = smooth_actions(chunk, **self.action_filter)
        if self.normalizer is not None:
            chunk = self.normalizer.unnormalize(self.action_field, chunk)
        out = chunk[:, : self.execute_len].cpu().numpy()
        self._record_latency(compute=time.perf_counter() - started)
        return list(out)


class BatchDriver:
    """`num_envs` independent chunk buffers over one shared, batched model call.

    Owns only the per-env bookkeeping; every tensor decision happens in the wrapped
    ChunkDriver.predict_windows.
    """

    def __init__(self, driver, num_envs):
        if not hasattr(driver, "predict_windows"):
            raise TypeError(
                f"{type(driver).__name__} cannot drive a vectorized rollout: batching "
                f"needs predict_windows(). Set eval num_envs=1 to roll out serially "
                f"(the remote/server driver is one connection, so it is serial by nature)."
            )
        self.driver = driver
        self.num_envs = int(num_envs)
        self.reset()

    def reset(self, hold_action=None):
        """`hold_action` as on BaseDriver; each env warms its own history from its own
        first frame."""
        driver = self.driver
        self._hold = hold_action
        self._hist = [deque(maxlen=driver.obs_len) for _ in range(self.num_envs)]
        self._acts = [deque(maxlen=driver.action_len) for _ in range(self.num_envs)]
        self._buffer = [deque() for _ in range(self.num_envs)]
        self._goals = [{} for _ in range(self.num_envs)]

    def _executed(self, env):
        acts = list(self._acts[env])
        return [acts[len(acts) + o] if len(acts) + o >= 0 else None
                for o in self.driver.action_offsets]

    def step(self, frames):
        """One frame per env in, one action per env out -- `(num_envs, action_dim)`."""
        driver = self.driver
        for env, frame in enumerate(frames):
            self._hist[env].append({col: frame[col] for col in driver.columns})
            _warm_history(self._hold, self._acts[env], driver.action_len, frame)
            if hasattr(driver, "frame_goals"):
                self._goals[env].update(driver.frame_goals(frame))

        replan = [env for env in range(self.num_envs) if not self._buffer[env]]
        if replan:
            windows, executed = [], []
            for env in replan:
                hist = list(self._hist[env])
                hist = [hist[0]] * (driver.obs_len - len(hist)) + hist
                windows.append([hist[driver.obs_len - 1 + o] for o in driver.offsets])
                executed.append(self._executed(env))
            goals = {f: [self._goals[env][f] for env in replan]
                     for f in self._goals[replan[0]]}
            if hasattr(driver, "window_goals"):
                driver.window_goals = goals or None
            chunks = driver.predict_windows(windows, executed)
            for env, chunk in zip(replan, chunks, strict=True):
                self._buffer[env].extend(chunk)

        actions = []
        for env in range(self.num_envs):
            action = self._buffer[env].popleft()
            if driver.action_len:
                # after the pop: a replan at tick t sees only actions from ticks < t
                self._acts[env].append(np.asarray(action, dtype=np.float32))
            actions.append(action)
        return np.asarray(actions, dtype=np.float32)


class RemoteDriver(BaseDriver):
    """Inference in a `policy` session on scripts/serve.py (utils/wire.py `Session`).

    The server owns the model and every field/column decision: this side opens a session
    naming the run to serve and describing the columns its robot produces, and is told
    back which of them to buffer and at what offsets.

    With `inference.mode: sync` the arm holds its last commanded pose for the round trip;
    with `async` the next chunk is requested while the current one plays (AsyncChunks).
    Either way one request is in flight at a time. Each episode is a new envelope
    generation, so a reply that outlives its episode can never be mistaken for a current
    one.
    """

    @staticmethod
    def _model_overrides(cfg):
        """Config overrides forwarded to the server's model build: the eval config's
        explicit `model_overrides` list plus any `algorithm.*` override on this
        process's own hydra command line -- so `+algorithm.inference_streams=[action]`
        typed on the CLIENT reaches the server, keeping the server config-free."""
        out = [str(o) for o in (cfg.get("model_overrides") or [])]
        try:
            from hydra.core.hydra_config import HydraConfig
            if HydraConfig.initialized():
                out += [str(o) for o in HydraConfig.get().overrides.task
                        if str(o).lstrip("+").startswith("algorithm.")]
        except Exception:
            pass
        return out

    def __init__(self, cfg, obs_features, run):
        self.address = str(cfg.get("server"))
        self.quality = int(cfg.get("jpeg_quality", 95))
        self.timeout = float(cfg.get("server_timeout", 120))
        if not run:
            raise ValueError(
                "remote eval needs the wandb run to serve: pass load=<run_id> "
                "(or set eval.run=<entity>/<project>/<run_id> directly)."
            )
        self.generation = 0
        body = {
            "run": run,
            "obs_features": _plain(obs_features),
            "image_size": list(cfg.image_size) if cfg.get("image_size") else None,
            "columns": dict(cfg.get("columns") or {}),
            "slices": {k: list(v) if not isinstance(v, str) else v
                       for k, v in dict(cfg.get("slices") or {}).items()},
            "action_filter": _plain(cfg.get("action_filter")),
            "execute_len": cfg.get("execute_len"),
            "task": cfg.get("task"),
            "goal_images": {str(f): rgb(load_goal_image(p), self.quality)
                            for f, p in dict(cfg.get("goal_images") or {}).items()},
            "goal_state": list(cfg.goal_state) if cfg.get("goal_state") is not None else None,
            "act": _plain(cfg.get("actor") or {}).get("act"),
            "model_overrides": self._model_overrides(cfg),
        }
        try:
            self.session = Session(self.address, "policy", body, timeout=self.timeout)
        except Exception as err:
            raise RuntimeError(f"inference server {self.address}: {err}") from err
        ack = self.session.info
        self.checkpoint_step = ack.get("step")
        self.visual = {
            c for c in ack["columns"] if obs_features[c]["dtype"] in ("video", "image")
        }
        self._configure(ack["columns"], ack["offsets"], ack["execute_len"],
                        ack.get("action_offsets") or (), cfg)

    def reset(self, hold_action=None):
        self.generation = getattr(self, "generation", -1) + 1
        super().reset(hold_action)

    def _request(self, kind, expected, body):
        self.session.generation = self.generation
        try:
            return self.session.request(kind, expected, body, self.timeout)
        except Exception as err:
            raise RuntimeError(f"inference server {self.address}: {err}") from err

    def predict_window(self, window, actions=()):
        started = time.perf_counter()
        frames = [
            {col: rgb(v, self.quality) if col in self.visual else np.asarray(v)
             for col, v in frame.items()}
            for frame in window
        ]
        encoded = time.perf_counter()
        reply = self._request(MessageType.OBSERVATION, MessageType.ACTION, {
            "frames": frames,
            "actions": [None if a is None else np.asarray(a, dtype=np.float32) for a in actions],
            "t": self.steps_taken,
        })
        # both durations are measured on their own machine's clock, so subtracting
        # them needs no clock agreement between the two
        round_trip = time.perf_counter() - encoded
        compute = float(reply.get("compute_s") or 0.0)
        self._record_latency(
            encode=encoded - started,
            compute=compute,
            network=max(0.0, round_trip - compute),
        )
        return list(reply["actions"])

    def close(self):
        super().close()
        self.session.close()
