"""Precomputed per-frame tokens of a frozen, frame-local image encoder (DINOv3), so
training never decodes video or runs the backbone.

utils/enc_cache.py caches whole windows, keyed by (episode, anchor), because a video
backbone attends across its window; it cannot serve a row a sampler draws (a hindsight goal,
a waypoint). An encoder that sees one frame at a time has no such limit: a frame's tokens
are the same whichever window or sampled row asks for it, so the cache here is one array
per camera field, `[frames, tokens, dim]` fp16, indexed by the dataset's own frame
`index`. A dataset in `frame_keys:` mode serves `frame/<field>` (R,) frame indices where the
pixels would be (datasets/lerobot.py), and the encoder looks them up (encoders.DINOv3Encoder).

Layout: `<root>/<fingerprint>/<field>.npy` (np.lib.format, memory-mapped on load) and a
`manifest.json` naming the fields and the fingerprint's inputs. The fingerprint covers the
dataset (repo id, root, frame count) and the encoder spec, so a changed backbone or pooling
builds a new cache rather than reading a stale one. Arrays are read through the page cache:
on a fast disk a step's few hundred random frames cost well under a millisecond each.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

DEFAULT_ROOT = Path.home() / ".cache/thesis/frame_cache"


def fingerprint(dataset, encoder_spec, fields):
    """A short hash of what the cached tokens depend on."""
    blob = json.dumps({"dataset": dataset, "encoder": encoder_spec, "fields": sorted(fields)},
                      sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


class FrameCache:
    """Memory-mapped per-field token arrays: lookup(field, (B, R) indices) -> (B, R, k, dim)."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        self.arrays = {f: np.load(self.directory / f"{f}.npy", mmap_mode="r") for f in self.manifest["fields"]}

    @staticmethod
    def exists(directory):
        return (Path(directory) / "manifest.json").exists()

    @property
    def fields(self):
        return list(self.arrays)

    def lookup(self, field, index, device):
        if field not in self.arrays:
            raise KeyError(f"frame cache {self.directory} has no '{field}'; it has {self.fields}")
        idx = index.detach().cpu().numpy().astype(np.int64)
        flat = idx.reshape(-1)
        # sorted, unique reads touch each page once
        order, inverse = np.unique(flat, return_inverse=True)
        rows = np.asarray(self.arrays[field][order])
        out = torch.from_numpy(rows[inverse]).to(device, non_blocking=True)
        return out.reshape(*idx.shape, *rows.shape[1:])


def build(directory, fields, total_frames, frames_of, encode, meta, batch=256, log=print):
    """Write a cache: for each field, every frame `frames_of(field)` yields, as
    (frame index, (H, W, 3) or (3, H, W) uint8 array) in any order, encoded `batch` at a
    time by `encode((N, 3, H, W) uint8 tensor) -> (N, k, dim)`. Writes to a temporary
    directory and renames it into place, so an interrupted build leaves no half cache."""
    import time

    directory = Path(directory)
    tmp = directory.with_name(directory.name + ".partial")
    tmp.mkdir(parents=True, exist_ok=True)
    for field in fields:
        arr, seen, pending, t0 = None, np.zeros(total_frames, bool), [], time.time()

        def flush():
            nonlocal arr
            idx = np.array([i for i, _ in pending])
            x = torch.from_numpy(np.stack([f if f.shape[0] == 3 else f.transpose(2, 0, 1) for _, f in pending]))
            z = encode(x).float().cpu().numpy().astype(np.float16)
            if arr is None:
                arr = np.lib.format.open_memmap(tmp / f"{field}.npy", mode="w+", dtype=np.float16,
                                                shape=(total_frames, *z.shape[1:]))
            arr[idx] = z
            seen[idx] = True
            pending.clear()

        for i, frame in frames_of(field):
            pending.append((int(i), frame))
            if len(pending) >= batch:
                flush()
                n = int(seen.sum())
                if n % (batch * 40) < batch:
                    rate = n / max(time.time() - t0, 1e-6)
                    log(f"frame cache: {field} {n}/{total_frames} frames ({rate:.0f}/s)")
        if pending:
            flush()
        if arr is None or not seen.all():
            missing = np.flatnonzero(~seen)
            raise RuntimeError(f"frame cache: {field} got {int(seen.sum())} of {total_frames} frames; "
                               f"first missing {int(missing[0]) if len(missing) else None}")
        arr.flush()
        log(f"frame cache: {field} done, {arr.shape} in {time.time() - t0:.0f} s")
    (tmp / "manifest.json").write_text(json.dumps({**meta, "fields": list(fields)}, indent=2, default=str))
    tmp.rename(directory)
    return FrameCache(directory)
