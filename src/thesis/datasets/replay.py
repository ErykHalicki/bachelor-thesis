"""An in-memory episodic replay buffer that serves training batches on the device.

ReplaySource holds whole episodes of dataset-keyed frames (`observation.state`, `action`,
`observation.images.<cam>`, ...), already normalized with the model's `norm_stats`, and
draws a batch with one gather per field. A batch has the layout a collated LeRobotSource
batch has, so `model.loss(batch)` cannot tell them apart:

    <field>         (B, rows, ...): the field's relative window around each anchor, clamped
                    into the anchor's episode, then one row per sampled-row name the spec
                    reads (`"@goal"`), in name order
    sample.<name>   (B,) long: the sampler's offset from the anchor, -1 = another episode

The windows and sampled rows come from the algorithm's `conditioning`/`predict`/`samples`,
exactly as LeRobotSource reads them; the samplers are datasets/samples.py's `draw_batch`.
Every stored frame is an anchor.

It is what an online loop (experiments/practice.py) appends to and trains on, and the
trainer uses `sample_batch` instead of a DataLoader for any source that has one. It can be
filled from a recorded LeRobot dataset (`load_lerobot_episodes`), for practice starting
from demonstrations.
"""

import torch

from ..utils.normalize import Normalizer
from ..utils.spec import expand_spec, flow_source_entries, raw_index, spec_fields, split_index
from .samples import OTHER, draw_batch
from .samples import check as check_samples

TARGETLESS = ("value", "gaussian")


def _plain(cfg):
    try:
        from omegaconf import OmegaConf
        if OmegaConf.is_config(cfg):
            return OmegaConf.to_container(cfg, resolve=True)
    except ImportError:
        pass
    return dict(cfg or {})


def field_layout(conditioning, predict):
    """({field: sorted relative offsets}, {field: sorted sampled-row names}) the spec reads."""
    conditioning, predict = expand_spec(conditioning), expand_spec(predict, conditioning)
    windows, sampled = {}, {}
    entries = {**conditioning, **predict, **flow_source_entries(predict)}
    for name, spec in entries.items():
        if "index" not in spec or spec.get("type") in TARGETLESS:
            continue
        rel, names = split_index(raw_index(spec))
        for field in spec_fields(name, spec):
            windows.setdefault(field, set()).update(rel)
            sampled.setdefault(field, set()).update(names)
    return ({f: sorted(v) for f, v in windows.items()},
            {f: sorted(v) for f, v in sampled.items() if v})


class ReplaySource:
    """`spec` carries `conditioning`, `predict` and `samples` (an algorithm config).

    `fields` restricts storage to these batch fields (default: every field the spec reads);
    an entry reading a field outside it is simply not served. `capacity` caps the stored
    rows, evicting whole episodes oldest first (None: unbounded). `norm_stats` and
    `norm_method` are the model's: rows are normalized once, on the way in.

    Camera frames (uint8 fields) are stored once per change: a camera that renders every
    few steps and holds its frame in between, as OCBench's does, costs one frame per render,
    and each row keeps an index into them.
    """

    def __init__(self, spec, device="cpu", norm_stats=None, norm_method="mean_std",
                 capacity=None, fields=None, seed=0):
        self.device = torch.device(device)
        windows, sampled = field_layout(spec.get("conditioning"), spec.get("predict"))
        keep = set(fields) if fields is not None else set(windows) | set(sampled)
        self.windows = {f: torch.tensor(w, dtype=torch.long, device=self.device)
                        for f, w in windows.items() if f in keep}
        self.sampled = {f: v for f, v in sampled.items() if f in keep}
        self.samples = check_samples(spec.get("samples"))
        unknown = sorted({n for v in self.sampled.values() for n in v} - set(self.samples))
        if unknown:
            raise ValueError(f"the spec reads sampled rows {unknown}, which `samples:` does not define")
        self.fields = sorted(set(self.windows) | set(self.sampled))
        self.provided_modalities = set(self.fields)
        self.stats = norm_stats
        self.normalizer = (Normalizer(norm_stats, norm_method).to(self.device)
                           if norm_stats else None)
        self.capacity = None if capacity is None else int(capacity)
        self.size = 0
        self._store, self._used, self._rows = {}, {}, {}
        self.starts = torch.zeros(0, dtype=torch.long, device=self.device)
        self.lengths = torch.zeros(0, dtype=torch.long, device=self.device)
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))

    def __len__(self):
        return self.size

    @property
    def num_episodes(self):
        return len(self.starts)

    def stored(self, field):
        """How many distinct values of `field` are held (frames, for a camera)."""
        return self._used.get(field, 0)

    def _take(self, field, rows):
        index = self._rows.get(field)
        return self._store[field][rows if index is None else index[rows]]

    def data(self, field):
        """Every stored row of `field`, normalized, (size, ...)."""
        return self._take(field, torch.arange(self.size, device=self.device))

    @staticmethod
    def _grow(buf, used, need, like, device):
        if buf is not None and len(buf) >= need:
            return buf
        cap = max(need, 2 * (len(buf) if buf is not None else 0), 1024)
        new = torch.empty((cap, *like.shape[1:]), dtype=like.dtype, device=device)
        if buf is not None:
            new[:used] = buf[:used]
        return new

    def _append(self, field, x):
        used = self._used.get(field, 0)
        self._store[field] = self._grow(self._store.get(field), used, used + len(x), x, self.device)
        self._store[field][used:used + len(x)] = x.to(self._store[field].dtype)
        self._used[field] = used + len(x)
        return used

    def add_episode(self, frames):
        """Append one episode: {field: (L, ...)} in raw units, every field this buffer serves
        present with the same L. Extra fields are ignored."""
        missing = [f for f in self.fields if f not in frames]
        if missing:
            raise ValueError(f"episode lacks fields {missing}")
        lengths = {f: len(frames[f]) for f in self.fields}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"episode fields differ in length: {lengths}")
        L = next(iter(lengths.values()))
        if L == 0:
            return
        for f in self.fields:
            x = torch.as_tensor(frames[f]).to(self.device)
            if x.dtype == torch.uint8 and x.ndim >= 3:
                fresh = torch.ones(L, dtype=torch.bool, device=self.device)
                fresh[1:] = (x[1:] != x[:-1]).flatten(1).any(1)
                first = self._append(f, x[fresh])
                index = first + fresh.long().cumsum(0) - 1
                rows = self._grow(self._rows.get(f), self.size, self.size + L, index, self.device)
                rows[self.size:self.size + L] = index
                self._rows[f] = rows
                continue
            if self.normalizer is not None and x.is_floating_point():
                x = self.normalizer.normalize(f, x.float())
            self._append(f, x)
        one = lambda v: torch.tensor([v], dtype=torch.long, device=self.device)
        self.starts = torch.cat([self.starts, one(self.size)])
        self.lengths = torch.cat([self.lengths, one(L)])
        self.size += L
        if self.capacity is not None:
            self._evict()

    def _evict(self):
        drop_eps = 0
        dropped = 0
        while self.size - dropped > self.capacity and drop_eps < len(self.lengths) - 1:
            dropped += int(self.lengths[drop_eps])
            drop_eps += 1
        if not drop_eps:
            return
        for f, buf in self._store.items():
            index = self._rows.get(f)
            if index is None:
                buf[:self.size - dropped] = buf[dropped:self.size].clone()
                self._used[f] = self.size - dropped
                continue
            first = int(index[dropped])
            used = self._used[f]
            buf[:used - first] = buf[first:used].clone()
            self._used[f] = used - first
            index[:self.size - dropped] = index[dropped:self.size] - first
        self.starts = self.starts[drop_eps:] - dropped
        self.lengths = self.lengths[drop_eps:]
        self.size -= dropped

    def sample_batch(self, n):
        if self.size == 0:
            raise ValueError("the replay buffer is empty")
        dev = self.device
        i = torch.randint(self.size, (n,), generator=self.gen, device=dev)
        ep = torch.searchsorted(self.starts, i, right=True) - 1
        start, length = self.starts[ep], self.lengths[ep]
        t = i - start
        offsets = draw_batch(self.samples, t, length, self.gen) if self.samples else {}
        rows = {}
        for name, off in offsets.items():
            other = torch.randint(self.size, (n,), generator=self.gen, device=dev)
            rows[name] = torch.where(off == OTHER, other, i + off.clamp(min=0))
        batch = {}
        for f in self.fields:
            parts = []
            w = self.windows.get(f)
            if w is not None and len(w):
                local = (t[:, None] + w[None]).clamp(min=0)
                local = torch.minimum(local, length[:, None] - 1)
                parts.append(self._take(f, start[:, None] + local))
            for name in self.sampled.get(f, ()):
                parts.append(self._take(f, rows[name])[:, None])
            batch[f] = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        for name, off in offsets.items():
            batch[f"sample.{name}"] = off
        return batch

    def state_dict(self):
        return {"store": {f: self._store[f][:self._used[f]].cpu() for f in self.fields},
                "rows": {f: r[:self.size].cpu() for f, r in self._rows.items()},
                "starts": self.starts.cpu(), "lengths": self.lengths.cpu()}

    def load_state_dict(self, state):
        self._store = {f: state["store"][f].to(self.device).clone() for f in self.fields}
        self._used = {f: len(v) for f, v in self._store.items()}
        self._rows = {f: r.to(self.device).clone() for f, r in state.get("rows", {}).items()}
        self.starts = state["starts"].to(self.device)
        self.lengths = state["lengths"].to(self.device)
        self.size = int(self.lengths.sum())


def load_lerobot_episodes(repo_id, fields, root=None, revision=None, episodes=None):
    """Every frame of a recorded LeRobot dataset as a list of {field: (L, ...)} episodes in
    raw units. Tabular columns are read straight from the parquet; video and image columns
    are decoded frame by frame, so prefer state datasets for large replays."""
    from lerobot.datasets import LeRobotDataset

    ds = LeRobotDataset(repo_id, root=root, revision=revision, episodes=episodes,
                        return_uint8=True)
    visual = [f for f in fields if ds.meta.features.get(f, {}).get("dtype") in ("video", "image")]
    tabular = [f for f in fields if f not in visual]
    missing = [f for f in fields if f not in ds.meta.features]
    if missing:
        raise ValueError(f"'{repo_id}' has no columns {missing}")
    table = ds.hf_dataset.with_format("torch", columns=[*tabular, "episode_index"])[:]
    cols = {f: torch.as_tensor(table[f]) for f in tabular}
    ep_index = torch.as_tensor(table["episode_index"])
    if visual:
        frames = [ds[k] for k in range(len(ds))]
        for f in visual:
            cols[f] = torch.stack([fr[f] for fr in frames])
    bounds = torch.nonzero(ep_index[1:] != ep_index[:-1]).flatten() + 1
    edges = [0, *bounds.tolist(), len(ep_index)]
    return [{f: v[a:b] for f, v in cols.items()} for a, b in zip(edges[:-1], edges[1:])]


class _Columns:
    """compute_stats' column interface over loaded episodes."""

    def __init__(self, episodes):
        self.episodes = episodes

    def stats_columns(self, keys):
        return {k: torch.cat([ep[k] for ep in self.episodes]).float().numpy()
                for k in keys if k in self.episodes[0]}


def build_replay(cfg, norm_stats_override=None):
    """`dataset.backend: replay`: a recorded LeRobot dataset (`repo_id`, `root`, `revision`,
    `episodes`) loaded whole into a ReplaySource on `device` (default cuda when available),
    normalized by `normalize:` as the lerobot backend would be. The trainer draws batches from
    it with `sample_batch`, on the device, with no DataLoader."""
    from ..utils.normalize import compute_stats

    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    spec = {"conditioning": cfg.conditioning, "predict": cfg.predict,
            "samples": cfg.get("samples")}
    windows, sampled = field_layout(spec["conditioning"], spec["predict"])
    fields = sorted(set(windows) | set(sampled))
    episodes = load_lerobot_episodes(cfg.repo_id, fields, root=cfg.get("root"),
                                     revision=cfg.get("revision"),
                                     episodes=cfg.get("episodes"))
    norm = cfg.get("normalize") or {}
    method = norm.get("method", "mean_std")
    stats = norm_stats_override
    if stats is None and norm:
        pct = norm.get("percentiles") if method == "percentile" else None
        stats = compute_stats(_Columns(episodes), list(norm["keys"]), percentiles=pct)
        if norm.get("clip") is not None:
            for key in norm["keys"]:
                stats[key]["clip"] = float(norm["clip"])
    source = ReplaySource(spec, device=device, norm_stats=stats, norm_method=method,
                          capacity=cfg.get("capacity"), fields=fields,
                          seed=int(cfg.get("seed") or 0))
    for ep in episodes:
        source.add_episode(ep)
    source.method = method
    return source
