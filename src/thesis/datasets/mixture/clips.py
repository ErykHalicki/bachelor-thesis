"""Training samples over a mixture of LeRobot v3.0 datasets (`backend: mixture`).

Every member is a dataset with an embodiment file (embodiment.py) saying what its columns
mean. The members can differ in robot, cameras, frame rate and action convention: the
mixture serves them all on one step clock, at `fps` steps a second, and in the batch
layout the algorithm's spec asks for, as LeRobotSource serves one dataset. A sample is
drawn in three steps:

  * a member, by weight: hours ** `temperature` times its `weights` entry. When the spec
    reads the camera stack (below), a view group is drawn first, with probability
    `view_groups[V]`, and the member among those with V cameras in the group's pool.
  * an episode, uniformly among the split's, and an anchor in it (`anchors`).
  * the spec's rows around the anchor. Each entry's `index` is in steps: row k sits at
    native frame anchor + reach(k) on the member's clock (`clock`), so a 30 fps and a
    5 fps member both serve rows 1/fps s apart. An `"@name"` row is the row the sampler
    `samples.<name>` draws (datasets/samples.py: a hindsight goal, a waypoint), counted in
    steps from the anchor; the draw itself is served as `sample.<name>`, a long, -1 for a
    row of another episode (of the same member). As in LeRobotSource, a field carries the
    sorted union of its readers' relative rows, then its sampled rows in name order.

Fields, by each spec entry's `from`:

    observation.images         uint8 (R, V, 3, H, W)  the camera stack: V slots filled
                                                      from the view group's camera pool
                                                      (`camera_roles`), RoboJEPA's
                                                      multi-view clip; one slot drops V
    observation.images.<cam>   uint8 (R, 3, H, W)     one camera: each member's camera
                                                      named <cam>, else its first with
                                                      role <cam>. A member without one is
                                                      refused at build
    observation.state          float (R, pad_size)    `state: proprio | recorded`
    action                     float (R, pad_size)    the step from row k to k + 1:
                                                      `actions: proprio_delta | commanded`

and alongside them

    step_valid      bool (U,)    whether each row of U, the union of every field's
                                 relative rows, lies inside the episode
    action_valid    bool (pad_size,)  True on the dims the member's action fills
    embodiment_id   long ()      index in `members`
    view_valid, view_id, camera_uid   (V,), only when the stack is read: the filled
                                 slots, the semantic camera id (embodiment.VIEW_IDS), one
                                 id per (member, camera) from 0 in member order
                                 (`num_cameras`); plus every `view_masks` field

Only the fields some spec entry reads are loaded, and only their columns need to exist:
a value function over one camera never computes action statistics.

Anchors and episode ends:

  anchors: window   (default, RoboJEPA's clip) the window U, plus one step, fits the
                    episode: its first row lands uniformly in
                    [0, max(L - reach(span + 1), stride)). Episodes shorter than that
                    start at their first frame and run out early.
  anchors: every    every native frame is an anchor, with equal weight.
  boundary: pad     (default) a row outside the episode is zeros, `step_valid` False.
  boundary: clamp   it repeats the episode's first or last frame instead.

A row's action reaches the next row's frame; at the episode's last frame that is the
frame itself (a zero state delta, or that frame's own command).

Options:

  normalize_per_embodiment  (default true) each member's actions and states are mapped
        to [-1, 1] by its own 1st/99th percentiles, per dim, and clipped to +-5. Their
        units differ by orders of magnitude across Open-X. State percentiles are over
        every frame, state-delta ones over every pair of frames one step apart,
        commanded-action ones are the manifest's. A dim with no spread is only centred.
        The scales are `stats["mixture"]`, which the trainer stores as the model's
        `norm_stats`, so a resumed run, a held-out eval or a deployed policy passes them
        back (`build_dataset(norm_stats_override=...)`) instead of recomputing them.
  clock: stride | time  (default stride) stride: ceil(native fps / fps) frames a step;
        time: the frame nearest each step's time, round(k * native fps / fps).
  actions: proprio_delta | commanded  (default proprio_delta) proprio_delta: the state's
        finite difference over the step (embodiment `proprio:` layout, rotations
        composed); commanded: every native command over the step, K = round(native fps
        / fps) of them (an uneven gap resampled by each group's `kind`, clock.resample),
        flattened to K * D.
  state: proprio | recorded  (default proprio) the `proprio:` layout, or the embodiment's
        `state:` groups concatenated.
  pad_size          the width actions and states are zero-padded to; null pads to the
                    widest member.
  image_size        [H, W] every camera is resized to.
  random_resized_crop  {scale, ratio}: one Inception-style crop per camera per sample,
                    shared by all its rows (sampled ones too); null turns it off.
                    Held-out samples are never cropped.
  camera_draw: groups | all  (default groups) how the camera stack is filled. groups:
                    RoboJEPA's view groups above. all: every camera of the member whose
                    role is in `camera_roles.default` (every camera when absent), in a
                    random order, up to `max_views` slots (a random subset of a larger
                    pool); the rest of the slots are empty.
  view_masks        {name: spec}: (V,) bool fields over the stack's slots, for streams
                    to name as `valid: {views: <name>}`. `view_valid` (the filled slots)
                    is always served and can be redefined here, as camera dropout for the
                    state; a second mask lets a goal see fewer cameras than the state.
                    A spec's keys, all optional:
                      roles     the cameras it may keep, by role (null: any)
                      always    roles never dropped (a scene camera, say)
                      drop      each other camera dropped with this probability
                      count     drop (default) | uniform: keep a uniformly drawn number
                                of cameras in [min, max] instead, so one camera is as
                                common as all of them
                      min, max  bounds on the cameras kept (min 1 by default)
                      held_out  drop in held-out samples too (default false: they keep
                                every eligible camera)
  episode_reuse     (default 1) each DataLoader worker draws this many training samples
                    (fresh anchors, goals and camera orders) from one episode before
                    picking the next. Opening a video file costs more than decoding a
                    frame, and random episodes across a large mixture almost never find
                    their files open; reuse K cuts the opens K-fold, at the price of K
                    samples a batch sharing an episode. Held-out samples never reuse.
  manifests: build | strict  (default build) build a missing or stale manifest at load,
                    or refuse it.
  embodiments_dir   one directory of embodiment files or a list, searched in order.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

from ...utils.spec import expand_spec, flow_source_entries, raw_index, spec_fields, split_index
from ..base import BaseSource
from ..replay import TARGETLESS
from ..samples import OTHER
from ..samples import check as check_samples
from ..samples import draw as draw_samples
from .clock import resample
from .embodiment import find_embodiment, load_embodiment
from .manifest import load_manifest
from .source import LeRobotV3Source

STACK = "observation.images"
CAMERA = "observation.images."
STATE = "observation.state"
ACTION = "action"
CLIP = 5.0
STATS_PAIRS = 500_000
DEFAULT_CROP = {"scale": (0.5, 1.0), "ratio": (1.333, 1.777)}


def pair_delta(before, after, proprio):
    """(n, S) states in `proprio` order before and after a step -> (n, S) RoboJEPA
    state-delta actions."""
    out = after - before
    if proprio.rotation:
        from scipy.spatial.transform import Rotation

        lo = len(proprio.position)
        r0 = Rotation.from_euler("xyz", before[:, lo:lo + 3].astype(np.float64))
        r1 = Rotation.from_euler("xyz", after[:, lo:lo + 3].astype(np.float64))
        out[:, lo:lo + 3] = (r1 * r0.inv()).as_euler("xyz")
    return out.astype(np.float32)


def state_delta(states, proprio):
    """(n, S) states in `proprio` order -> (n - 1, S) RoboJEPA state-delta actions."""
    return pair_delta(states[:-1], states[1:], proprio)


def quantile_scale(q01, q99):
    """Per-dim (mid, half) mapping [q01, q99] onto [-1, 1]; a dim without spread keeps
    unit scale and is only centred."""
    q01, q99 = np.asarray(q01, np.float32), np.asarray(q99, np.float32)
    half = (q99 - q01) / 2
    return (q99 + q01) / 2, np.where(half > 1e-6, half, 1.0).astype(np.float32)


def apply_scale(x, scale):
    mid, half = scale
    return np.clip((x - mid) / half, -CLIP, CLIP).astype(np.float32)


def resized_crop_box(rng, height, width, scale, ratio):
    """torchvision's RandomResizedCrop.get_params on a numpy Generator: (top, left, h, w)."""
    area = height * width
    log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
    for _ in range(10):
        target = area * rng.uniform(*scale)
        aspect = math.exp(rng.uniform(*log_ratio))
        w = int(round(math.sqrt(target * aspect)))
        h = int(round(math.sqrt(target / aspect)))
        if 0 < w <= width and 0 < h <= height:
            return int(rng.integers(0, height - h + 1)), int(rng.integers(0, width - w + 1)), h, w
    in_ratio = width / height
    if in_ratio < min(ratio):
        w, h = width, int(round(width / min(ratio)))
    elif in_ratio > max(ratio):
        h, w = height, int(round(height * max(ratio)))
    else:
        w, h = width, height
    return (height - h) // 2, (width - w) // 2, h, w


class Member:
    """One dataset of the mixture: its source, split episodes, clock, the arrays its
    state and action fields read, and the per-dim scales they are normalized with.
    `needs` is the set of fields the spec reads; nothing else is loaded or checked."""

    def __init__(self, data_root, embodiment, emb_id, fps, min_frames, split, needs,
                 clock="stride", actions="proprio_delta", normalize=True, scales=None,
                 state="proprio", manifests="build"):
        if state not in ("proprio", "recorded"):
            raise ValueError(f"unknown state '{state}'; use proprio or recorded")
        if clock not in ("stride", "time"):
            raise ValueError(f"unknown clock '{clock}'; use stride or time")
        if actions not in ("proprio_delta", "commanded"):
            raise ValueError(f"unknown actions '{actions}'; use proprio_delta or commanded")
        if manifests not in ("build", "strict"):
            raise ValueError(f"unknown manifests '{manifests}'; use build or strict")
        name = embodiment.name
        self.embodiment = embodiment
        self.emb_id = emb_id
        self.source = LeRobotV3Source(embodiment.root(data_root))
        self.fps = self.source.fps
        self.step_fps = float(embodiment.wm_fps or fps)
        if self.fps < self.step_fps:
            raise ValueError(f"{name}: {self.fps} fps cannot fill {self.step_fps} Hz")
        self.ratio = self.fps / self.step_fps
        self.stride = int(math.ceil(self.ratio - 1e-9))
        self.clock = clock
        self.actions = actions
        self.substeps = max(1, int(round(self.ratio)))
        self.cameras = list(embodiment.cameras)

        manifest = load_manifest(data_root, embodiment, self.source, build=manifests == "build")
        val = np.zeros(self.source.num_episodes, bool)
        val[manifest["val_episodes"]] = True
        side = np.ones_like(val) if split is None else (val if split == "val" else ~val)
        long_enough = self.source.lengths >= self.reach(min_frames + 1)
        self.episodes = np.flatnonzero(side & long_enough)
        if not len(self.episodes):
            raise ValueError(f"{name}: no {split or 'all'} episode is long enough")
        self.hours = manifest["hours"]

        need_state, need_action = STATE in needs, ACTION in needs
        need_proprio = ((need_state and state == "proprio")
                        or (need_action and actions == "proprio_delta"))
        if need_proprio and embodiment.proprio is None:
            raise ValueError(f"{name}: `state: proprio` and `actions: proprio_delta` need a "
                             f"`proprio:` layout in the embodiment file")
        if need_state and state == "recorded" and not embodiment.state:
            raise ValueError(f"{name}: `state: recorded` needs `state:` groups")
        # `proprio` is the per-frame state a proprio delta differences
        self.proprio = None
        if need_proprio:
            pr = embodiment.proprio
            self.proprio = np.ascontiguousarray(self.source.column(pr.column)[:, list(pr.dims)])
        self.states = None
        if need_state:
            self.states = (embodiment.assemble(self.source, embodiment.state)[0]
                           if state == "recorded" else self.proprio)
        self.commanded = None
        self.action_width = 0
        if need_action and actions == "commanded":
            self.commanded, self.action_kinds = embodiment.assemble(self.source, embodiment.action)
            self.action_width = self.substeps * self.commanded.shape[1]
        elif need_action:
            self.action_width = self.proprio.shape[1]
        self.state_width = 0 if self.states is None else self.states.shape[1]

        self.scales = None
        widths = {}
        if need_state:
            widths["state"] = self.state_width
        if need_action:
            widths["action"] = self.action_width // self.substeps if actions == "commanded" \
                else self.action_width
        if normalize and scales is not None:
            missing = sorted(set(widths) - set(scales))
            if missing:
                raise ValueError(f"{name}: stored mixture stats have no {missing} scales")
            self.scales = {k: (np.asarray(scales[k]["mid"], np.float32),
                               np.asarray(scales[k]["half"], np.float32)) for k in widths}
            for k, (mid, _) in self.scales.items():
                if len(mid) != widths[k]:
                    raise ValueError(f"{name}: stored {k} stats have {len(mid)} dims, "
                                     f"the data has {widths[k]}")
        elif normalize:
            self.scales = {}
            if need_state:
                if state == "recorded":
                    st = manifest["stats"]["state"]
                    self.scales["state"] = quantile_scale(st["q01"], st["q99"])
                else:
                    self.scales["state"] = quantile_scale(
                        *np.quantile(self.states, [0.01, 0.99], axis=0))
            if need_action:
                if actions == "commanded":
                    st = manifest["stats"]["action"]
                    self.scales["action"] = quantile_scale(st["q01"], st["q99"])
                else:
                    self.scales["action"] = quantile_scale(
                        *np.quantile(self._delta_sample(), [0.01, 0.99], axis=0))

    def _delta_sample(self):
        """State deltas over pairs of frames one step apart within an episode, at most
        STATS_PAIRS of them (a fixed draw), for the action percentiles."""
        gap = self.stride if self.clock == "stride" else self.substeps
        ep = np.full(len(self.proprio), -1)
        for i, (first, length) in enumerate(zip(self.source.first_row, self.source.lengths)):
            ep[first:first + length] = i
        rows = (np.flatnonzero((ep[:-gap] == ep[gap:]) & (ep[:-gap] >= 0))
                if len(ep) > gap else np.zeros(0, np.int64))
        if not len(rows):
            raise ValueError(f"{self.embodiment.name}: no episode spans one step")
        if len(rows) > STATS_PAIRS:
            rows = np.sort(np.random.default_rng(0).choice(rows, STATS_PAIRS, replace=False))
        return pair_delta(self.proprio[rows], self.proprio[rows + gap], self.embodiment.proprio)

    def reach(self, n):
        """Native-frame offset of step n (an int or an array, any sign)."""
        if self.clock == "stride":
            return np.asarray(n) * self.stride
        return np.round(np.asarray(n) * self.ratio).astype(np.int64)

    def last_step(self, room):
        """The largest step n with reach(n) <= room (negative when room is)."""
        if room < 0:
            return -1
        n = int(room // self.stride) if self.clock == "stride" else int((room + 0.5) / self.ratio) + 1
        while n > 0 and int(self.reach(n)) > room:
            n -= 1
        return n

    def pool(self, roles):
        """Camera indices whose role is in `roles` (None: every camera)."""
        return [i for i, c in enumerate(self.cameras) if roles is None or c.role in roles]

    def other_episode(self, episode, rng):
        """A uniform episode of this split other than `episode`, when there is one."""
        if len(self.episodes) == 1:
            return int(self.episodes[0])
        while True:
            e = int(self.episodes[int(rng.integers(len(self.episodes)))])
            if e != episode:
                return e

    def state_rows(self, episode, frames):
        row = int(self.source.first_row[episode])
        return self.states[row + frames]

    def action_rows(self, episode, frames, nexts):
        """(n, action_width) actions from each frame to its next one, normalized when the
        member is. A next frame at or before its frame (the episode's end) gives a zero
        delta, or that frame's own command."""
        row = int(self.source.first_row[episode])
        if self.actions == "proprio_delta":
            actions = pair_delta(self.proprio[row + frames], self.proprio[row + nexts],
                                 self.embodiment.proprio)
        else:
            K, kinds = self.substeps, self.action_kinds
            chunks = [self.commanded[row + a:row + max(b, a + 1)] for a, b in zip(frames, nexts)]
            actions = np.stack([c if len(c) == K else resample(c, kinds, K) for c in chunks])
        if self.scales is not None:
            actions = apply_scale(actions, self.scales["action"])
        return actions.reshape(len(actions), -1)


class MixtureSource(BaseSource):
    def __init__(self, cfg, split=None, stats=None):
        self.cfg = cfg
        self.split = split
        self.size = tuple(int(v) for v in cfg.get("image_size", (240, 320)))
        crop = cfg.get("random_resized_crop") if "random_resized_crop" in cfg else DEFAULT_CROP
        self.crop = None if crop is None else (
            tuple(float(v) for v in crop.get("scale", DEFAULT_CROP["scale"])),
            tuple(float(v) for v in crop.get("ratio", DEFAULT_CROP["ratio"])))
        self.anchors = str(cfg.get("anchors", "window"))
        if self.anchors not in ("window", "every"):
            raise ValueError(f"unknown anchors '{self.anchors}'; use window or every")
        self.boundary = str(cfg.get("boundary", "pad"))
        if self.boundary not in ("pad", "clamp"):
            raise ValueError(f"unknown boundary '{self.boundary}'; use pad or clamp")
        self.seed = int(cfg.get("seed", 0))
        self.train = split != "val"
        self.episode_reuse = int(cfg.get("episode_reuse", 1))
        if self.episode_reuse < 1:
            raise ValueError("episode_reuse must be >= 1")
        self._reuse, self._reuse_left = None, 0
        self.samples = check_samples(cfg.get("samples"))
        self._parse_spec(cfg)

        clock = str(cfg.get("clock", "stride"))
        actions = str(cfg.get("actions", "proprio_delta"))
        state = str(cfg.get("state", "proprio"))
        normalize = bool(cfg.get("normalize_per_embodiment", True))
        stored = self._stored_scales(stats, clock, actions, normalize, list(cfg.members))
        needs = set(self.fields)
        dirs = cfg.get("embodiments_dir")
        dirs = [dirs] if isinstance(dirs, str) else list(dirs)
        self.members = [
            Member(cfg.data_root, load_embodiment(find_embodiment(dirs, name)), i,
                   float(cfg.get("fps", 5)), int(cfg.get("min_frames", 4)), split, needs,
                   clock=clock, actions=actions, normalize=normalize,
                   scales=stored.get(name) if stored else None, state=state,
                   manifests=str(cfg.get("manifests", "build")))
            for i, name in enumerate(cfg.members)
        ]
        self.cam_of = {}
        for field in self.fields:
            if field.startswith(CAMERA):
                key = field[len(CAMERA):]
                found = [m.embodiment.camera(key) for m in self.members]
                lacking = [m.embodiment.name for m, c in zip(self.members, found) if c is None]
                if lacking:
                    raise ValueError(f"'{field}': members {lacking} have no camera named or "
                                     f"with role '{key}'")
                self.cam_of[field] = found
        widest = max([max(m.action_width, m.state_width) for m in self.members] + [1])
        pad = cfg.get("pad_size", 64)
        self.pad = widest if pad is None else int(pad)
        if widest > self.pad:
            raise ValueError(f"{widest}-dim actions or states exceed pad_size {self.pad}")
        self.camera_offset = np.cumsum([0] + [len(m.cameras) for m in self.members])
        self.num_cameras = int(self.camera_offset[-1])
        if normalize:
            self.stats = {"mixture": {"clock": clock, "actions": actions, "state": state,
                                      "embodiments": {
                m.embodiment.name: {k: {"mid": v[0].tolist(), "half": v[1].tolist()}
                                    for k, v in m.scales.items()}
                for m in self.members}}}
        self._weigh(cfg)
        self.provided_modalities = set(self.fields) | {"step_valid", "action_valid",
                                                       "embodiment_id"}
        if self.stack:
            self.provided_modalities |= {"view_id", "camera_uid", *self.view_masks}
        self.provided_modalities |= {f"sample.{n}" for n in self.samples}

        if not self.train:
            per = int(cfg.get("val_windows_per_member", 64))
            rng = np.random.default_rng([self.seed, 0xFACE])
            self.items = [(m, int(rng.integers(1 << 62)))
                          for m in range(len(self.members)) for _ in range(per)]
        self.epoch_size = int(cfg.get("epoch_size", 100_000))

    def _parse_spec(self, cfg):
        """Each field's relative rows and sampled names, from the spec the dataset config
        interpolates (conditioning, predict and flow sources, as LeRobotSource reads it)."""
        predict = expand_spec(cfg.get("predict"), cfg.get("conditioning"))
        entries = {**expand_spec(cfg.get("conditioning")), **predict,
                   **flow_source_entries(predict)}
        relative, sampled = {}, {}
        for name, spec in entries.items():
            if spec.get("type") in TARGETLESS or "index" not in spec:
                continue
            rel, names = split_index(raw_index(spec))
            for field in spec_fields(name, spec):
                if field not in (STACK, STATE, ACTION) and not field.startswith(CAMERA):
                    raise ValueError(f"the mixture backend serves no field '{field}'; it serves "
                                     f"{STACK}, {CAMERA}<camera>, {STATE} and {ACTION}")
                relative.setdefault(field, set()).update(rel)
                sampled.setdefault(field, set()).update(names)
        if not relative:
            raise ValueError("the spec reads no field the mixture serves")
        unknown = sorted(set().union(*sampled.values()) - set(self.samples))
        if unknown:
            raise ValueError(f"the spec reads sampled rows {unknown}, which `samples:` does not define")
        self.union = sorted(set().union(*relative.values()))
        if not self.union:
            self.union = [0]
        self.lo = self.union[0]
        self.span = self.union[-1] - self.lo + 1
        pos = {k: i for i, k in enumerate(self.union)}
        self.fields = {f: ([pos[k] for k in sorted(relative[f])], sorted(sampled[f]))
                       for f in relative}
        self.stack = STACK in self.fields
        self.camera_draw = str(cfg.get("camera_draw", "groups"))
        if self.camera_draw not in ("groups", "all"):
            raise ValueError(f"unknown camera_draw '{self.camera_draw}'; use groups or all")
        self.view_masks = {}
        if self.stack:
            roles = cfg.get("camera_roles")
            if self.camera_draw == "all":
                default_roles = (dict(roles).get("default") if roles is not None else None)
                self.view_slots = int(cfg.get("max_views", 4))
                self.view_groups = {self.view_slots: 1.0}
                self.camera_roles = {self.view_slots: (None if default_roles is None
                                                       else [str(x) for x in default_roles])}
            else:
                groups = {int(k): float(v) for k, v in
                          dict(cfg.get("view_groups") or {1: 1.0}).items()}
                roles = {1: ["exterior"]} if roles is None else dict(roles)
                default_roles = roles.pop("default", None)
                roles = {int(k): v for k, v in roles.items()}
                self.view_groups = groups
                self.view_slots = max(groups)
                self.camera_roles = {
                    v: (None if r is None else [str(x) for x in r])
                    for v, r in ((v, roles.get(v, default_roles)) for v in groups)}
            masks = {"view_valid": {}}
            masks.update({str(k): dict(v or {}) for k, v in
                          dict(cfg.get("view_masks") or {}).items()})
            for name, spec in masks.items():
                self.view_masks[name] = self._mask_spec(name, spec)

    MASK_KEYS = ("roles", "always", "drop", "count", "min", "max", "held_out")

    @classmethod
    def _mask_spec(cls, name, spec):
        unknown = set(spec) - set(cls.MASK_KEYS)
        if unknown:
            raise ValueError(f"view_masks.{name}: unknown keys {sorted(unknown)}; "
                             f"use {', '.join(cls.MASK_KEYS)}")
        roles, always = spec.get("roles"), spec.get("always") or []
        out = {"roles": None if roles is None else [str(x) for x in roles],
               "always": [str(x) for x in always],
               "drop": float(spec.get("drop", 0.0)),
               "count": str(spec.get("count", "drop")),
               "min": int(spec.get("min", 1)),
               "max": None if spec.get("max") is None else int(spec["max"]),
               "held_out": bool(spec.get("held_out", False))}
        if not 0.0 <= out["drop"] < 1.0:
            raise ValueError(f"view_masks.{name}.drop must be in [0, 1)")
        if out["count"] not in ("drop", "uniform"):
            raise ValueError(f"view_masks.{name}.count must be drop or uniform")
        if out["min"] < 1 or (out["max"] is not None and out["max"] < out["min"]):
            raise ValueError(f"view_masks.{name}: need 1 <= min <= max")
        return out

    def _weigh(self, cfg):
        overrides = dict(cfg.get("weights") or {})
        unknown = set(overrides) - set(cfg.members)
        if unknown:
            raise ValueError(f"weights for unknown members {sorted(unknown)}")
        temperature = float(cfg.get("temperature", 1.0))
        base = np.array([m.hours ** temperature * float(overrides.get(m.embodiment.name, 1.0))
                         for m in self.members])
        if not self.stack:
            self.groups = [(0, 1.0, base / base.sum())]
            self.group_probs = np.ones(1)
            return
        if self.camera_draw == "all":
            V = self.view_slots
            empty = [m.embodiment.name for m in self.members if not m.pool(self.camera_roles[V])]
            if empty:
                raise ValueError(f"members {empty} have no camera with roles "
                                 f"{self.camera_roles[V]}")
            self.groups = [(V, 1.0, base / base.sum())]
            self.group_probs = np.ones(1)
            return
        self.groups = []
        for views, prob in sorted(self.view_groups.items()):
            eligible = np.array([len(m.pool(self.camera_roles[views])) >= views
                                 for m in self.members])
            if not eligible.any():
                raise ValueError(f"no member has {views} cameras with roles "
                                 f"{self.camera_roles[views]} for view group {views}")
            w = np.where(eligible, base, 0.0)
            self.groups.append((views, prob, w / w.sum()))
        self.group_probs = np.array([g[1] for g in self.groups]) / sum(g[1] for g in self.groups)

    @staticmethod
    def _stored_scales(stats, clock, actions, normalize, members):
        """Per-member scales from a checkpoint's `norm_stats`, or None to compute them.
        Stats made under another action convention or clock would silently mis-scale, so
        they are refused, as is a member the checkpoint never saw."""
        entry = (stats or {}).get("mixture")
        if not entry or not normalize:
            return None
        if (entry["clock"], entry["actions"]) != (clock, actions):
            raise ValueError(f"stored mixture stats are for clock={entry['clock']}, "
                             f"actions={entry['actions']}; this config has clock={clock}, "
                             f"actions={actions}")
        missing = [m for m in members if m not in entry["embodiments"]]
        if missing:
            raise ValueError(f"stored mixture stats have no entry for members {missing}")
        return entry["embodiments"]

    def __len__(self):
        return self.epoch_size if self.train else len(self.items)

    def _draw(self, rng, member=None):
        """(member, episode, start, cams): `start` is the native frame of the window's
        first row (negative when `anchors: every` puts the anchor near the start)."""
        return self._place(rng, *self._pick(rng, member))

    def episode_frames(self, max_episodes, stride):
        """(keys, episode_of): a key for every `stride`-th step along `max_episodes` of this
        split's episodes, spread evenly over the members and over each member's episodes,
        and the episode each one is in. A key indexes this dataset as an int does and gives
        the item anchored on that step."""
        keys, episode_of = [], []
        count = len(self.members)
        for m, member in enumerate(self.members):
            share = int(max_episodes) // count + (m < int(max_episodes) % count)
            n = len(member.episodes)
            for o in sorted({int(o) for o in np.linspace(0, n - 1, min(share, n))}):
                episode = int(member.episodes[o])
                last = member.last_step(int(member.source.lengths[episode]) - 1)
                for step in range(0, last + 1, int(stride)):
                    keys.append((m, episode, step))
                    episode_of.append((m, episode))
        return keys, episode_of

    def _pick(self, rng, member=None, episode=None):
        """(member, episode, views): which dataset, episode and view group a sample reads."""
        views = 0
        if member is None:
            g = int(rng.choice(len(self.groups), p=self.group_probs))
            views, _, weights = self.groups[g]
            member = self.members[int(rng.choice(len(self.members), p=weights))]
        elif self.stack and self.camera_draw == "all":
            views = self.view_slots
        elif self.stack:
            fits = [v for v, _, _ in self.groups
                    if len(member.pool(self.camera_roles[v])) >= v]
            views = fits[int(rng.integers(len(fits)))]
        if episode is None:
            episode = int(member.episodes[int(rng.integers(len(member.episodes)))])
        return member, episode, views

    def _place(self, rng, member, episode, views, step=None):
        """(member, episode, start, cams): an anchor in the episode (the given `step`, or a
        drawn one) and the cameras."""
        length = int(member.source.lengths[episode])
        if step is not None:
            start = int(member.reach(step)) - int(member.reach(-self.lo))
        elif self.anchors == "window":
            start = int(rng.integers(0, max(length - int(member.reach(self.span + 1)),
                                            member.stride)))
        else:
            start = int(rng.integers(length)) - int(member.reach(-self.lo))
        cams = []
        if self.stack:
            pool = member.pool(self.camera_roles[views])
            # `all`: every camera of the pool that fits the slots, in a random order
            size = min(len(pool), views) if self.camera_draw == "all" else views
            cams = [int(c) for c in rng.choice(pool, size=size, replace=False)]
        return member, episode, start, cams

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            # a key of `episode_frames`. The draw is seeded by the episode alone, so every
            # frame along it shows the same cameras under the same masks
            m, episode, step = idx
            rng = np.random.default_rng([self.seed, int(m), int(episode)])
            picked = self._pick(rng, self.members[m], episode)
            return self._item(*self._place(rng, *picked, step=step), rng)
        if self.train:
            rng = np.random.default_rng([torch.initial_seed() % (1 << 63), int(idx)])
            # each DataLoader worker holds its own copy of this state, so it reads
            # `episode_reuse` samples from one episode (one set of open video files)
            if self._reuse_left <= 0:
                self._reuse = self._pick(rng)
                self._reuse_left = self.episode_reuse
            self._reuse_left -= 1
            member, episode, start, cams = self._place(rng, *self._reuse)
        else:
            m, seed = self.items[idx]
            rng = np.random.default_rng([self.seed, seed])
            member, episode, start, cams = self._draw(rng, self.members[m])
        return self._item(member, episode, start, cams, rng, augment=self.train)

    def _rows(self, member, episode, start, rng):
        """The window's rows and the sampled ones: for the union U, (frames, nexts, inside)
        native-frame arrays; for each sampler, (episode, frame, next) and its offset."""
        length = int(member.source.lengths[episode])
        steps = np.asarray(self.union) - self.lo
        frames = start + member.reach(steps)
        nexts = start + member.reach(steps + 1)
        inside = (frames >= 0) & (frames < length)
        window = (np.clip(frames, 0, length - 1), np.clip(nexts, 0, length - 1), inside)
        sampled, offsets = {}, {}
        if self.samples:
            # steps after the anchor (row 0) still inside the episode
            anchor = start + int(member.reach(-self.lo))
            left = max(member.last_step(length - 1 - anchor), 0)
            offsets = draw_samples(self.samples, 0, left + 1, rng)
            for name, off in offsets.items():
                if off == OTHER:
                    ep = member.other_episode(episode, rng)
                    n = int(member.source.lengths[ep])
                    f = int(rng.integers(n))
                    sampled[name] = (ep, f, min(f + int(member.reach(1)), n - 1))
                else:
                    f = anchor + int(member.reach(off))
                    nf = anchor + int(member.reach(off + 1))
                    sampled[name] = (episode, int(np.clip(f, 0, length - 1)),
                                     int(np.clip(nf, 0, length - 1)))
        return window, sampled, offsets

    def _gather(self, field, window, sampled, episode):
        """[(episode, frames, nexts, valid)] runs of one field's rows, in its row order:
        the relative rows (one run), then one run per sampled row."""
        rel, names = self.fields[field]
        frames, nexts, inside = window
        runs = []
        if rel:
            idx = np.asarray(rel)
            runs.append((episode, frames[idx], nexts[idx], inside[idx]))
        for name in names:
            ep, f, nf = sampled[name]
            runs.append((ep, np.array([f]), np.array([nf]), np.array([True])))
        return runs

    def _numeric(self, member, field, runs):
        parts = []
        for ep, frames, nexts, valid in runs:
            if field == STATE:
                x = member.state_rows(ep, frames)
                if member.scales is not None:
                    x = apply_scale(x, member.scales["state"])
            else:
                x = member.action_rows(ep, frames, nexts)
            x = np.asarray(x, np.float32).copy()
            if self.boundary == "pad":
                x[~valid] = 0
            parts.append(x)
        x = np.concatenate(parts)
        out = np.zeros((len(x), self.pad), np.float32)
        out[:, :x.shape[1]] = x
        return torch.from_numpy(out)

    def _pixels(self, member, cam, runs, box_rng):
        """uint8 (rows, 3, H, W) of camera `cam` over the runs, one crop for all rows. Each
        episode's frames are decoded in one call, each distinct frame once (the anchor
        window and the sampled rows usually share an episode and a video file)."""
        column = member.cameras[cam].column
        n = sum(len(r[1]) for r in runs)
        out = torch.zeros(n, 3, *self.size, dtype=torch.uint8)
        wanted = {}
        at = 0
        for ep, frames, _, valid in runs:
            show = valid if self.boundary == "pad" else np.ones_like(valid)
            for slot in np.flatnonzero(show):
                wanted.setdefault(ep, []).append((at + int(slot), int(frames[slot])))
            at += len(frames)
        box = None
        for ep, rows in wanted.items():
            distinct = sorted({f for _, f in rows})
            raw = member.source.frames(column, ep, distinct)
            if box is None and box_rng is not None and self.crop is not None:
                box = resized_crop_box(box_rng, raw.shape[-2], raw.shape[-1], *self.crop)
            shown = self._transform(raw, box)
            pos = {f: i for i, f in enumerate(distinct)}
            out[torch.tensor([r for r, _ in rows])] = shown[torch.tensor([pos[f] for _, f in rows])]
        return out

    def _item(self, member, episode, start, cams, rng, augment=False):
        window, sampled, offsets = self._rows(member, episode, start, rng)
        box_rng = rng if augment else None
        item = {}
        for field in self.fields:
            runs = self._gather(field, window, sampled, episode)
            if field in (STATE, ACTION):
                item[field] = self._numeric(member, field, runs)
            elif field == STACK:
                V = self.view_slots
                n = sum(len(r[1]) for r in runs)
                images = torch.zeros(n, V, 3, *self.size, dtype=torch.uint8)
                for slot, c in enumerate(cams):
                    images[:, slot] = self._pixels(member, c, runs, box_rng)
                item[field] = images[:, 0] if V == 1 else images
            else:
                item[field] = self._pixels(member, self.cam_of[field][member.emb_id], runs, box_rng)
        item["step_valid"] = torch.from_numpy(window[2].copy())
        item["action_valid"] = torch.arange(self.pad) < member.action_width
        item["embodiment_id"] = torch.tensor(member.emb_id, dtype=torch.long)
        if self.stack:
            V = self.view_slots
            view_id = np.zeros(V, np.int64)
            view_id[:len(cams)] = [member.cameras[c].view_id for c in cams]
            camera_uid = np.zeros(V, np.int64)
            camera_uid[:len(cams)] = [self.camera_offset[member.emb_id] + c for c in cams]
            for name, mask in self._view_masks(member, cams, rng, augment).items():
                item[name] = torch.from_numpy(mask)
            item["view_id"] = torch.from_numpy(view_id)
            item["camera_uid"] = torch.from_numpy(camera_uid)
        for name, off in offsets.items():
            item[f"sample.{name}"] = torch.tensor(off, dtype=torch.long)
        return item

    def _view_masks(self, member, cams, rng, augment):
        """{name: (V,) bool} over the filled slots, each mask by its `view_masks` spec:
        the eligible cameras (role in `roles`), less the ones dropped in training (or
        held out too, with `held_out`), never one whose role is in `always`, between
        `min` and `max` of them kept."""
        out = {}
        for name, m in self.view_masks.items():
            mask = np.zeros(self.view_slots, bool)
            eligible = [i for i, c in enumerate(cams)
                        if m["roles"] is None or member.cameras[c].role in m["roles"]]
            if not eligible:
                raise ValueError(f"view_masks.{name}: {member.embodiment.name}'s cameras "
                                 f"{[member.cameras[c].name for c in cams]} have no role in "
                                 f"{m['roles']}")
            kept = list(eligible)
            if augment or m["held_out"]:
                kept = self._drop_views(member, cams, eligible, m, rng)
            mask[kept] = True
            out[name] = mask
        return out

    @staticmethod
    def _drop_views(member, cams, eligible, m, rng):
        """The slots of `eligible` a mask keeps this sample."""
        forced = [i for i in eligible if member.cameras[cams[i]].role in m["always"]]
        free = [i for i in eligible if i not in forced]
        hi = len(eligible) if m["max"] is None else min(m["max"], len(eligible))
        lo = min(m["min"], hi)
        if m["count"] == "uniform":
            # a uniform number of cameras in [min, max], then which ones
            k = int(rng.integers(max(lo, len(forced)), max(hi, len(forced)) + 1))
            pick = rng.permutation(free)[:max(k - len(forced), 0)]
            kept = forced + [int(i) for i in pick]
        else:
            kept = forced + [i for i in free if rng.random() >= m["drop"]]
        spare = [int(i) for i in rng.permutation([i for i in free if i not in kept])]
        while len(kept) < lo and spare:
            kept.append(spare.pop())
        extra = [i for i in kept if i not in forced]
        while len(kept) > max(hi, len(forced)) and extra:
            kept.remove(extra.pop(int(rng.integers(len(extra)))))
        return sorted(kept)

    def _transform(self, frames, box):
        """uint8 (n, 3, h, w) -> uint8 (n, 3, *image_size), cropped to `box` first."""
        x = frames.float()
        if box is not None:
            top, left, h, w = box
            x = x[..., top:top + h, left:left + w]
        x = F.interpolate(x, size=self.size, mode="bilinear", antialias=True,
                          align_corners=False)
        return x.round().clamp(0, 255).to(torch.uint8)
