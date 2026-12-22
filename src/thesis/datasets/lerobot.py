import fnmatch
import os
from pathlib import Path

import numpy as np
import torch

from ..utils.spec import expand_spec, flow_source_entries, raw_index, spec_fields, split_index
from .base import BaseSource
from .replay import TARGETLESS
from .samples import OTHER as SAMPLE_OTHER
from .samples import check as check_samples
from .samples import draw as draw_samples


def split_episodes(episodes, fraction, split, seed=0):
    """Partition episode indices into a training set and a held-out validation set.

    `split` is "train" or "val"; `fraction` is the share of episodes held out. The draw is
    a seeded shuffle rather than a tail slice, because episodes are recorded in session
    order: the last N of a session share lighting, wear and object placements that the
    earlier ones never see, which flatters or wrecks a held-out score for reasons that have
    nothing to do with the policy. The same seed on both sides is what keeps the two halves
    disjoint.

    A non-zero fraction always holds out at least one episode, and never the last one left.
    """
    episodes = list(episodes)
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', got {split!r}")
    fraction = float(fraction or 0.0)
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"validation_split must be in [0, 1), got {fraction}")
    if not episodes:
        return []
    held = int(round(len(episodes) * fraction))
    if fraction > 0.0:
        held = max(1, held)
    held = min(held, len(episodes) - 1)
    if split == "val" and held == 0:
        raise ValueError(
            f"validation_split={fraction} holds out no episodes of {len(episodes)}: "
            f"raise it, or add episodes, to run a held-out eval"
        )
    order = np.random.default_rng(seed).permutation(len(episodes))
    picked = order[:held] if split == "val" else order[held:]
    return sorted(int(episodes[i]) for i in picked)


def episodes_for_tasks(meta, tasks):
    """Instruction strings -> the indices of the episodes demonstrating them.

    A task is named by its instruction text rather than by an index, because the index a
    dataset assigns a task is an artifact of how the dataset was packed and does not line
    up with the index the eval environment uses for the same task. The text is the one
    identifier both sides agree on, so a single list of instructions can drive training
    and evaluation without either drifting.
    """
    wanted = [str(task) for task in tasks]
    known = list(meta.tasks.index) if meta.tasks is not None else []
    missing = [task for task in wanted if task not in known]
    if missing:
        raise ValueError(
            f"tasks {missing} are not in this dataset. its {len(known)} tasks: {known}"
        )
    wanted = set(wanted)
    picked = [
        index
        for index, episode_tasks in enumerate(meta.episodes["tasks"])
        if wanted & set(episode_tasks)
    ]
    if not picked:
        raise ValueError(f"tasks {sorted(wanted)} are named by no episode")
    return picked


def resolve_slice(patterns, names, field):
    """Feature-name globs -> dimension indices into a flat column. Shared with the
    lerobot eval backend, which slices live robot observations the same way.

    `patterns` is a list, or a comma-separated string, of fnmatch globs over the column's
    per-dimension names (`"*.pos"`, `"wrist_flex.torq"`, `"gripper.*"`). Indices come out in
    pattern order, dataset order within a pattern, deduplicated, so overlapping patterns are
    fine and the caller controls the layout of the sliced vector.
    """
    if isinstance(patterns, str):
        patterns = patterns.split(",")
    selected = []
    for pattern in patterns:
        pattern = str(pattern).strip()
        matched = [i for i, name in enumerate(names) if fnmatch.fnmatchcase(name, pattern)]
        if not matched:
            raise ValueError(
                f"slice pattern '{pattern}' for field '{field}' matches no dimension. "
                f"available: {list(names)}"
            )
        selected.extend(i for i in matched if i not in selected)
    return selected


def _arrow_column(hf, col):
    """One numeric column of a Hugging Face dataset as an (N, dim) array, straight off its
    Arrow table. `with_format("numpy")[col]` formats it row by row, which costs minutes on a
    few million rows; this is one contiguous conversion. Honors a `select`ed index map."""
    import pyarrow as pa

    arr = hf.data.column(col)
    if hf._indices is not None:
        arr = arr.take(hf._indices.column(0))
    arr = arr.combine_chunks()
    if pa.types.is_fixed_size_list(arr.type) or pa.types.is_list(arr.type):
        flat = arr.flatten().to_numpy(zero_copy_only=False)
        return flat.reshape(len(arr), -1)
    return arr.to_numpy(zero_copy_only=False).reshape(len(arr), -1)


class LeRobotSource(BaseSource):
    """Expert demonstrations via a LeRobot v3.0 dataset, windowed by the temporal
    index spec (`cfg.conditioning` / `cfg.predict`, see utils/spec.py). Each spec entry
    reads the batch field named by its `from` key (default: the entry name), a window of
    relative step offsets around a sampled decision point t=0. A field read by several
    entries carries the sorted union of their windows, and each entry slices its own
    window back out (see algorithms/predictive_model.py).

    Backed by `lerobot.datasets.LeRobotDataset`, whose `delta_timestamps` returns each
    requested column as an ascending `(T, ...)` window, so step offsets map to seconds
    via the dataset fps. An `"@name"` entry in a spec index is not an offset: it reads the
    row the `samples.<name>` sampler draws for this sample (datasets/samples.py: the
    episode's final frame, a hindsight goal, a waypoint), appended after the relative rows
    of that field in sampler-name order, and the draw itself is served as `sample.<name>`.
    Loads from `cfg.root` if given, otherwise the HF cache, downloading `cfg.repo_id` on
    first use.

    Config knobs:
      repo_id        HF dataset id (e.g. `lerobot/pusht`). Required.
      root           local dataset dir; overrides the HF cache/download path.
      revision       dataset revision/tag (default: the codebase version).
      episodes       list of episode indices to keep; null uses all.
      tasks          list of instruction strings to keep the episodes of; null uses all.
                     Composes with `episodes` (intersection) and with the split.
      validation_split
                     fraction of episodes held out of training for offline validation.
                     Applied within `episodes` when that is also set.
      validation_split_seed
                     the draw for that split. Training and validation must agree on it
                     or the two halves overlap.
      columns        `{from_key: lerobot_column}` remap; default identity.
      slices         `{from_key: patterns}` keeping only some dimensions of a flat column,
                     named by the dataset's per-dimension feature names (e.g. `"*.pos"`,
                     `"gripper.pos, *.vel"`).
      image_size     `[H, W]` the visual streams must be stored at; null keeps native size.
                     A dataset stored at another resolution is refused: re-encode it to
                     image_size first (thesis.scripts.data.reencode_dataset), since resizing
                     every frame in the loader starves the GPU.
      allow_resize   resize on the fly instead of refusing, with a warning (default false).
      return_uint8   uint8 [0,255] images (default); false gives float [0,1].
      drop_boundary  drop decision points whose window would run past the end of its
                     episode (default true). The start of an episode is never dropped:
                     offsets before it clamp onto its first frame.
      frame_keys     visual fields served as `frame/<field>` (R,) int64 frame indices (the
                     dataset's `index` column) in place of their pixels, rows laid out as
                     the pixels' would be, so a frozen frame-local encoder reads them from a
                     frame cache (utils/frame_cache.py) and the videos never decode.
    """

    def __init__(self, cfg, split=None, subsample=None, cache_fields=None, cache_draws=1,
                 keep_pixels=None):
        from lerobot.datasets import LeRobotDatasetMetadata

        self._repo_id = cfg.repo_id
        self._root = cfg.get("root")
        self._revision = cfg.get("revision")
        episodes = cfg.get("episodes")
        requested = [int(e) for e in episodes] if episodes is not None else None
        self._columns = dict(cfg.get("columns") or {})
        slices = dict(cfg.get("slices") or {})
        self._return_uint8 = cfg.get("return_uint8", True)
        self._video_backend = cfg.get("video_backend")  # None -> lerobot's default
        # re-encoded videos re-quantize frame pts by ~1e-4 s, right at lerobot's default
        # tolerance, so a run dies on pts jitter unless this is raised
        self._tolerance_s = cfg.get("tolerance_s")
        size = cfg.get("image_size")
        self._image_size = tuple(int(v) for v in size) if size else None
        drop_boundary = cfg.get("drop_boundary", True)

        meta = LeRobotDatasetMetadata(self._repo_id, root=self._root, revision=self._revision)
        self._meta = meta
        features = meta.features
        fps = meta.fps
        self._meta_stats = getattr(meta, "stats", None) or {}

        from ..utils.enc_cache import resolve_stride
        self._anchor_stride = resolve_stride(subsample, fps)
        self._cache_fields = frozenset(cache_fields or ())
        self._cache_draws = int(cache_draws)
        # cached fields that must ALSO serve pixels. Their pixel windows take the SAME
        # augmentation draw as the emitted key, or pixels and latents disagree.
        self._keep_pixels = frozenset(keep_pixels or ())
        if not self._keep_pixels <= self._cache_fields:
            raise ValueError(
                f"keep_pixels {sorted(self._keep_pixels - self._cache_fields)} are not "
                f"cache fields"
            )
        aug_streams = dict((cfg.get("augment") or {}).get("streams") or {})
        self._draw_aug_cfg = {
            p: ops for p, ops in aug_streams.items()
            if any(fnmatch.fnmatchcase(f, p) for f in self._keep_pixels)
        } if self._keep_pixels else {}
        self._draw_augmenter = None

        tasks = cfg.get("tasks")
        if tasks:
            by_task = episodes_for_tasks(meta, tasks)
            requested = (
                sorted(set(by_task) & set(requested)) if requested is not None else by_task
            )
            if not requested:
                raise ValueError(
                    f"`tasks:` and `episodes:` select no episodes in common of "
                    f"'{self._repo_id}'"
                )

        # `split=None` is every episode, for a caller asking only what modalities exist
        if split is None:
            self._episodes = requested
        else:
            self._episodes = split_episodes(
                requested if requested is not None else range(len(meta.episodes["length"])),
                cfg.get("validation_split", 0.0),
                split,
                seed=int(cfg.get("validation_split_seed", 0)),
            )

        # sampled rows are tracked apart from the window: they are not relative offsets
        windows, sampled, field_to_col, visual = {}, {}, {}, set()
        predict = expand_spec(cfg.predict, cfg.conditioning)
        entries = {**expand_spec(cfg.conditioning), **predict, **flow_source_entries(predict)}
        for key, spec in entries.items():
            if spec.get("type") in TARGETLESS:
                continue
            for field in spec_fields(key, spec):
                col = self._columns.get(field, field)
                if col in features and "index" in spec:
                    relative, names = split_index(raw_index(spec))
                    windows.setdefault(field, set()).update(relative)
                    sampled.setdefault(field, set()).update(names)
                    field_to_col[field] = col
                    if features[col].get("dtype") in ("video", "image"):
                        visual.add(field)
        if not windows:
            raise ValueError(
                f"none of the requested modalities are columns of '{self._repo_id}'. "
                f"available: {sorted(features)}"
            )
        self._windows = {field: sorted(steps) for field, steps in windows.items()}
        self._sampled = {field: sorted(names) for field, names in sampled.items() if names}
        self._samples = check_samples(cfg.get("samples"))
        unknown = sorted({n for names in self._sampled.values() for n in names} - set(self._samples))
        if unknown:
            raise ValueError(f"the spec reads sampled rows {unknown}, which `samples:` does not define")
        self._field_to_col = field_to_col
        self._visual = visual
        self.provided_modalities = set(field_to_col) | set(field_to_col.values())
        self._check_stored_resolution(features, bool(cfg.get("allow_resize", False)))

        self._slices = {}
        for field, patterns in slices.items():
            if field not in field_to_col:
                raise ValueError(
                    f"slice given for field '{field}', which no spec entry reads. "
                    f"sliceable fields: {sorted(field_to_col)}"
                )
            col = field_to_col[field]
            names = features[col].get("names")
            if field in visual or not isinstance(names, list) or len(features[col]["shape"]) != 1:
                raise ValueError(
                    f"field '{field}' reads column '{col}', which is not a flat vector with "
                    f"per-dimension names and so cannot be sliced by name"
                )
            indices = resolve_slice(patterns, names, field)
            self._slices[field] = torch.tensor(indices, dtype=torch.long)

        self._frame_keys = frozenset(cfg.get("frame_keys") or ())
        for field in self._frame_keys:
            if field not in visual:
                raise ValueError(f"frame key '{field}' is not a visual field a spec entry reads; "
                                 f"visual fields: {sorted(visual)}")
        for field in self._cache_fields:
            if field not in field_to_col:
                raise ValueError(
                    f"cache field '{field}' is read by no spec entry; "
                    f"readable fields: {sorted(field_to_col)}"
                )
            if field not in visual:
                raise ValueError(f"cache field '{field}' is not a visual stream")
            if field in self._sampled:
                raise ValueError(
                    f"cache field '{field}' reads a sampled row, which the "
                    f"anchor-keyed encoding cache cannot represent"
                )

        # one entry per lerobot COLUMN, covering the union its fields ask for; a column
        # whose every field is cached is dropped, so its videos never decode
        col_offsets = {}
        for field, steps in self._windows.items():
            col_offsets.setdefault(field_to_col[field], set()).update(steps)
        col_offsets = {col: sorted(steps) for col, steps in col_offsets.items()}
        uncached_cols = {
            col for field, col in field_to_col.items()
            if (field not in self._cache_fields or field in self._keep_pixels)
            and field not in self._frame_keys
        }
        # a sampled row's columns, read one frame at a time; frame-key videos are left out
        self._sampled_cols = sorted({field_to_col[f] for f in self._sampled if f not in self._frame_keys})
        self._delta_timestamps = {
            col: [s / fps for s in steps] for col, steps in col_offsets.items()
            if steps and col in uncached_cols
        }
        self._rows = {
            field: torch.tensor(
                [col_offsets[field_to_col[field]].index(s) for s in steps], dtype=torch.long
            )
            for field, steps in self._windows.items()
        }

        # offsets before an episode clamp onto its first frame, so only the `ahead` side
        # can drop; clamping there would repeat the final action as a hold never commanded
        offsets = [s for steps in self._windows.values() for s in steps]
        ahead = max(0, max(offsets, default=0))
        lengths_all = np.asarray(meta.episodes["length"])
        selected = self._episodes if self._episodes is not None else range(len(lengths_all))
        # (global frame, episode-final global frame, episode ordinal, local frame); the
        # ordinal+local pair is the encoding-cache key space, stable because `selected` is sorted
        self._index = []
        self._ep_starts = []
        self._lengths = []
        # each selected episode's first frame in the dataset's own `index`: frame keys' space
        self._abs_starts = []
        abs_from = np.asarray(meta.episodes["dataset_from_index"])
        start = 0
        for ep in selected:
            length = int(lengths_all[ep])
            self._abs_starts.append(int(abs_from[ep]))
            self._ep_starts.append(start)
            self._lengths.append(length)
            bound = length - ahead if drop_boundary else length
            last = start + length - 1
            ordinal = len(self._ep_starts) - 1
            self._index.extend(
                (start + t, last, ordinal, t) for t in range(0, bound, self._anchor_stride)
            )
            start += length

        self._ds = None
        self._goal_ds = None
        self._plain_ds = None
        self._ds_pid = None

    def _check_stored_resolution(self, features, allow_resize):
        """Refuse a dataset whose videos are not stored at `image_size`.

        Every sample would otherwise decode full-size frames and resize them on the CPU in
        the loader workers, which is what starved the GPU on the b601 ZED data (54% data
        wait). Re-encoding once at the target resolution removes that from every step.
        `allow_resize: true` accepts the cost and warns instead.
        """
        if not self._image_size:
            return
        mismatched = {}
        for field in sorted(self._visual):
            col = self._field_to_col[field]
            shape = tuple(int(v) for v in features[col].get("shape", ())[:2])
            if shape and shape != self._image_size:
                mismatched[col] = shape
        if not mismatched:
            return
        target = f"{self._image_size[0]}x{self._image_size[1]}"
        stored = ", ".join(f"{col} is {h}x{w}" for col, (h, w) in mismatched.items())
        advice = (
            f"'{self._repo_id}' stores {stored}, but image_size is {target}, so every training "
            f"frame would be decoded at full size and resized on the CPU, which bottlenecks "
            f"dataloading. Re-encode the dataset to {target} first for fast dataloading "
            f"(python -m thesis.scripts.data.reencode_dataset {self._repo_id} --scale "
            f"{max(self._image_size)}), or point image_size at the stored resolution."
        )
        if not allow_resize:
            raise ValueError(advice + " Set dataset.allow_resize=true to resize on the fly anyway.")
        import warnings

        warnings.warn(f"resizing on the fly (allow_resize=true): {advice}", stacklevel=2)

    def stats_columns(self, keys):
        """`keys` as flat per-frame arrays over this split's episodes, sliced exactly like
        the served data. None when any key is not a plain parquet column.

        Per-frame, not per-window: a window overlaps its neighbours, so window statistics
        weight each frame by how many windows contain it. Reading the columns also avoids
        the video decode `__getitem__` cannot, since it decodes every key in
        `delta_timestamps` and the cameras are there whenever the algorithm uses them.
        """
        ds, _ = self._datasets()
        hf = getattr(ds.reader, "hf_dataset", None)
        if hf is None:
            return None
        out = {}
        for key in keys:
            col = self._field_to_col.get(key, self._columns.get(key, key))
            if col in self._visual or col not in hf.column_names:
                return None
            values = _arrow_column(hf, col)
            dims = self._slices.get(key)
            if dims is not None:
                values = values[:, dims.numpy()]
            out[key] = values
        return out or None

    def _datasets(self):
        from lerobot.datasets import LeRobotDataset

        # re-open per process: video decoder handles are not fork-safe
        pid = os.getpid()
        if self._ds is None or self._ds_pid != pid:
            # lerobot's module-global torchcodec cache survives the fork, and its handles
            # share file offsets with the parent, so concurrent reads corrupt each other's
            # packets ("Invalid data found"). Drop the inherited entries.
            from lerobot.datasets import video_utils
            video_utils._default_decoder_cache.clear()
            def open_dataset(delta_timestamps):
                return LeRobotDataset(
                    self._repo_id,
                    root=self._root,
                    revision=self._revision,
                    episodes=self._episodes,
                    delta_timestamps=delta_timestamps,
                    return_uint8=self._return_uint8,
                    video_backend=self._video_backend,
                    **({"tolerance_s": self._tolerance_s}
                       if self._tolerance_s is not None else {}),
                    decode_unrequested_videos=False,
                )

            self._ds = open_dataset(self._delta_timestamps or None)
            self._prune_hf_columns(self._ds)
            # a second handle with no delta_timestamps decodes a sampled row as ONE frame;
            # with frame keys it asks for its columns at offset 0 instead, so the frame-key
            # videos (unrequested) never decode
            if not self._sampled:
                self._goal_ds = None
            elif self._frame_keys:
                self._goal_ds = open_dataset({c: [0.0] for c in self._sampled_cols} or None)
            else:
                self._goal_ds = open_dataset(None)
            self._ds_pid = pid
        return self._ds, self._goal_ds

    def _prune_hf_columns(self, ds):
        """Restrict the reader's hf_dataset to the columns train-time fetches read.

        On a repo whose cameras are inline parquet Image columns rather than video files,
        every lerobot row fetch decodes EVERY stored column of the touched rows, so an
        unread camera is JPEG-decoded once per row of every delta window.
        """
        reader = ds.reader
        hf = reader.hf_dataset
        if hf is None:
            return
        needed = set(self._delta_timestamps or ()) | {
            "episode_index", "frame_index", "index", "timestamp", "task_index",
        }
        keep = [c for c in hf.column_names if c in needed]
        if len(keep) == len(hf.column_names):
            return
        from lerobot.datasets.io_utils import hf_transform_to_torch

        pruned = hf.select_columns(keep)
        pruned.set_transform(hf_transform_to_torch)
        reader.hf_dataset = pruned

    def __getstate__(self):
        return {**self.__dict__, "_ds": None, "_goal_ds": None, "_ds_pid": None,
                "_plain_ds": None, "_draw_augmenter": None}

    def __len__(self):
        return len(self._index)

    def episode_frames(self, max_episodes, stride):
        """(keys, episode_of): the index of every `stride`-th frame along `max_episodes` of
        this split's episodes, spread evenly over them, and the episode each one is in."""
        n = len(self._lengths)
        keep = {int(o) for o in np.linspace(0, n - 1, min(int(max_episodes), n))}
        picked = [(i, o) for i, (_, _, o, t) in enumerate(self._index)
                  if o in keep and t % stride == 0]
        return [i for i, _ in picked], [o for _, o in picked]

    def __getitem__(self, idx):
        frame, last_frame, ep_ord, local_t = self._index[idx]
        ds, goal_ds = self._datasets()
        item = ds[frame]
        batch, rows = {}, {}
        if self._samples:
            length = last_frame - (frame - local_t) + 1
            offsets = draw_samples(self._samples, local_t, length, np.random.default_rng())
            total = self._ep_starts[-1] + int(self._lengths[-1])
            for name, off in offsets.items():
                batch[f"sample.{name}"] = torch.tensor(off, dtype=torch.long)
                rows[name] = (int(np.random.randint(total)) if off == SAMPLE_OTHER
                              else frame + off)
        sampled_items = {}
        for field in self._frame_keys:
            batch[f"frame/{field}"] = self._frame_rows(field, ep_ord, local_t, rows)
        for field, col in self._field_to_col.items():
            if field in self._frame_keys:
                continue
            draw = None
            if field in self._cache_fields:
                # one draw per field per sample, so two cameras augment independently
                draw = int(torch.randint(self._cache_draws, ()))
                batch[f"enc_cache/{field}"] = torch.tensor(
                    [ep_ord, local_t, draw], dtype=torch.long
                )
                if field not in self._keep_pixels:
                    continue
            value = item[col]
            # lerobot squeezes a single-timestamp video query to (C, H, W); without
            # this the row select below eats the channel axis
            if field in self._visual and value.dim() == 3:
                value = value.unsqueeze(0)
            parts = [value.index_select(0, self._rows[field])] if len(self._rows[field]) else []
            for name in self._sampled.get(field, ()):
                # after every relative offset, in name order: predictive_model.py addresses
                # them from the end
                if rows[name] not in sampled_items:
                    sampled_items[rows[name]] = goal_ds[rows[name]]
                value = sampled_items[rows[name]][col]
                # a windowed handle (frame keys) already gives the row its own axis
                parts.append(value if self._frame_keys and field not in self._visual else value.unsqueeze(0))
            tensor = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
            if field in self._visual and self._image_size:
                tensor = self._resize(tensor)
            if field in self._slices:
                tensor = tensor.index_select(-1, self._slices[field])
            if draw is not None and self._draw_aug_cfg:
                # the AugmentedSource wrapper skips cached fields, so this is the only
                # augmentation these pixels get: it must match the emitted draw exactly
                if self._draw_augmenter is None:
                    from ..utils.augment import Augmenter
                    self._draw_augmenter = Augmenter(self._draw_aug_cfg)
                from ..utils.enc_cache import augment_like_draw
                tensor = augment_like_draw(
                    self._draw_augmenter, field, tensor, ep_ord, local_t, draw
                )
            batch[field] = tensor
        # a plain string survives default_collate (it becomes a list per batch)
        if "task" in item:
            batch["task"] = item["task"]
        return batch

    def _frame_rows(self, field, ep_ord, local_t, rows):
        """A frame-key field's rows as dataset frame indices: its relative offsets clamped
        into the episode, as the decoder clamps them, then its sampled rows in name order."""
        start, length = self._abs_starts[ep_ord], self._lengths[ep_ord]
        out = [start + min(max(local_t + s, 0), length - 1) for s in self._windows[field]]
        for name in self._sampled.get(field, ()):
            g = rows[name]
            ep = int(np.searchsorted(self._ep_starts, g, side="right")) - 1
            out.append(self._abs_starts[ep] + g - self._ep_starts[ep])
        return torch.tensor(out, dtype=torch.long)

    def frame_count(self):
        """Frames in the whole dataset: the size of a frame cache over it."""
        return int(self._meta.total_frames)

    def iter_frames(self, field):
        """Every frame of visual `field` across the whole dataset, as (frame index, (H, W, 3)
        uint8), decoding each video file once from start to end: the frame cache's build."""
        import av

        meta, col = self._meta, self._field_to_col[field]
        eps = meta.episodes
        fps = float(meta.fps)
        key = f"videos/{col}"
        files = {}
        for i in range(len(eps["episode_index"])):
            f = (int(eps[f"{key}/chunk_index"][i]), int(eps[f"{key}/file_index"][i]))
            files.setdefault(f, []).append((float(eps[f"{key}/from_timestamp"][i]), int(eps["length"][i]),
                                            int(eps["dataset_from_index"][i])))
        root = Path(meta.root)
        for (chunk, file), spans in sorted(files.items()):
            spans.sort()
            path = root / meta.video_path.format(video_key=col, chunk_index=chunk, file_index=file)
            starts = np.array([s[0] for s in spans])
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                for frame in container.decode(stream):
                    t = float(frame.pts * stream.time_base)
                    j = int(np.searchsorted(starts, t + 0.5 / fps, side="right")) - 1
                    if j < 0:
                        continue
                    t0, length, first = spans[j]
                    local = int(round((t - t0) * fps))
                    if 0 <= local < length:
                        yield first + local, frame.to_ndarray(format="rgb24")

    def _resize(self, tensor):
        if tuple(tensor.shape[-2:]) == self._image_size:
            return tensor
        resized = torch.nn.functional.interpolate(
            tensor.float(), size=self._image_size, mode="area"
        )
        if tensor.dtype == torch.uint8:
            resized = resized.round().clamp(0, 255).to(torch.uint8)
        return resized

    def cache_anchor_space(self):
        """Every (episode ordinal, [anchors]) this split can sample, in key-sort order --
        exactly the decision points `__getitem__` draws from, so the cache the build
        produces covers precisely what training will request and nothing else.
        """
        by_ep = {}
        for _, _, ep_ord, local_t in self._index:
            by_ep.setdefault(ep_ord, []).append(local_t)
        return sorted(by_ep.items())

    def read_frame(self, ep_ord, local_t):
        """One frame of every visual field, resized like training frames -- the build
        driver's decode primitive. Uses a windowless dataset handle so each call decodes
        one frame per video, not a whole delta window. Safe inside DataLoader workers:
        each process builds its own handle (and drops inherited decoder-cache entries,
        whose file offsets are shared with the parent -- see _datasets).
        """
        from lerobot.datasets import LeRobotDataset

        if self._plain_ds is None or getattr(self, "_plain_pid", None) != os.getpid():
            from lerobot.datasets import video_utils
            video_utils._default_decoder_cache.clear()
            self._plain_pid = os.getpid()
            self._plain_ds = None
        if self._plain_ds is None:
            self._plain_ds = LeRobotDataset(
                self._repo_id, root=self._root, revision=self._revision,
                episodes=self._episodes, return_uint8=self._return_uint8,
                video_backend=self._video_backend,
                **({"tolerance_s": self._tolerance_s}
                   if self._tolerance_s is not None else {}),
                decode_unrequested_videos=False,
            )
        item = self._plain_ds[self._ep_starts[ep_ord] + int(local_t)]
        out = {}
        for field in self._visual:
            tensor = item[self._field_to_col[field]]
            if self._image_size:
                tensor = self._resize(tensor.unsqueeze(0)).squeeze(0)
            out[field] = tensor
        return out
