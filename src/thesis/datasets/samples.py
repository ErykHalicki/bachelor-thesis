"""Sampled rows: the `samples:` block of an algorithm config, drawn per training sample.

An index step `"@name"` reads the row the sampler `name` picks for each sample, instead of a
fixed offset from the anchor. Every sampler gives an offset in rows from the anchor t, inside
its episode of rows 0..L-1, or OTHER when it picked a row of another episode:

    final      the episode's last row                                 L - 1 - t
    hindsight  a goal relabelled in hindsight, a mixture of
                 current  the next decision's row                     unit
                 future   a later row: uniform over the rest of the episode, or with
                          `gamma`, `geo - 1` decisions ahead plus 1..unit rows,
                          geo ~ Geometric(1 - gamma) (OGBench's trajectory goals)
                 random   any row of any episode                      OTHER
    between    a waypoint `m` decisions after `start`, m uniform below the decisions
               from `start` to `end` (a sampler named earlier, or an offset)
    ahead      `steps` decisions ahead, never past `end`

Every offset is clamped to the episode (an anchor on the last row draws 0). `unit` is rows per
decision (the action chunk), default 1. The batch carries each draw as `sample.<name>`, a (B,)
long, so a loss can turn it into a distance; OTHER is -1.

`draw` is the per-sample form a dataset's __getitem__ calls; `draw_batch` the vectorized form
the replay buffer calls on the device. They implement one distribution.
"""

import math

import numpy as np
import torch

OTHER = -1
KINDS = ("final", "hindsight", "between", "ahead")


def check(samples):
    """Validate a `samples:` block; returns it as {name: dict} in dependency order."""
    out = {}
    pending = {str(k): dict(v) for k, v in dict(samples or {}).items()}
    while pending:
        progressed = False
        for name, spec in list(pending.items()):
            kind = spec.get("type")
            if kind not in KINDS:
                raise ValueError(f"samples.{name}: unknown type '{kind}'; use {KINDS}")
            refs = [spec.get(k) for k in ("start", "end") if isinstance(spec.get(k), str)]
            if any(r not in out and r not in pending for r in refs):
                raise ValueError(f"samples.{name} refers to {refs}, not all of which are samplers")
            if all(r in out for r in refs):
                if kind == "hindsight":
                    w = [float(spec.get(k, 0.0)) for k in ("current", "future", "random")]
                    if min(w) < 0 or sum(w) <= 0:
                        raise ValueError(f"samples.{name}: current/future/random must be >= 0, not all 0")
                out[name] = spec
                del pending[name]
                progressed = True
        if not progressed:
            raise ValueError(f"samples {sorted(pending)} refer to each other in a cycle")
    return out


def _ref(value, drawn):
    if value is None:
        return 0
    return drawn[value] if isinstance(value, str) else int(value)


def draw(samples, t, length, rng):
    """{name: offset} for one anchor `t` of an episode of `length` rows."""
    left = length - 1 - t
    out = {}
    for name, spec in samples.items():
        unit = int(spec.get("unit", 1))
        kind = spec["type"]
        if kind == "final":
            off = left
        elif kind == "hindsight":
            w = np.array([float(spec.get(k, 0.0)) for k in ("current", "future", "random")])
            pick = rng.choice(3, p=w / w.sum())
            if pick == 2:
                off = OTHER
            elif left == 0:
                off = 0
            elif pick == 0:
                off = min(unit, left)
            elif spec.get("gamma") is None:
                off = int(rng.integers(1, left + 1))
            else:
                geo = int(rng.geometric(1.0 - float(spec["gamma"])))
                off = min(left, (geo - 1) * unit + 1 + int(rng.integers(unit)))
        elif kind == "between":
            start, end = _ref(spec.get("start"), out), _ref(spec.get("end"), out)
            if end == OTHER or end <= start:
                off = max(start, 0)
            else:
                decisions = math.ceil((end - start) / unit)
                off = start + int(rng.integers(decisions)) * unit
        else:
            end = _ref(spec.get("end"), out) if spec.get("end") is not None else left
            end = left if end == OTHER else end
            off = min(int(spec.get("steps", 1)) * unit, end)
        out[name] = int(min(off, left)) if off != OTHER else OTHER
    return out


def draw_batch(samples, t, length, gen=None):
    """Vectorized `draw`: anchors `t` and episode lengths `length`, (B,) long on one device,
    -> {name: (B,) long offsets}."""
    dev = t.device
    left = length - 1 - t
    B = t.shape[0]
    u = lambda: torch.rand(B, generator=gen, device=dev)
    out = {}
    for name, spec in samples.items():
        unit = int(spec.get("unit", 1))
        kind = spec["type"]
        if kind == "final":
            off = left.clone()
        elif kind == "hindsight":
            w = torch.tensor([float(spec.get(k, 0.0)) for k in ("current", "future", "random")])
            w = (w / w.sum()).tolist()
            pick = u()
            if spec.get("gamma") is None:
                fut = 1 + (u() * left.clamp(min=1)).long()
            else:
                g = float(spec["gamma"])
                geo = 1 + torch.floor(torch.log(u().clamp_min(1e-12)) / math.log(g)).long()
                fut = (geo - 1) * unit + 1 + (u() * unit).long()
            off = torch.where(pick < w[0], torch.full_like(left, unit), fut)
            off = torch.minimum(off, left)
            off = torch.where(pick >= w[0] + w[1], torch.full_like(left, OTHER), off)
        elif kind == "between":
            start = _ref_batch(spec.get("start"), out, left)
            end = _ref_batch(spec.get("end"), out, left)
            span = (end - start).clamp(min=0)
            decisions = (span + unit - 1) // unit
            m = (u() * decisions).long()
            off = torch.where((end == OTHER) | (span == 0), start.clamp(min=0), start + m * unit)
        else:
            end = _ref_batch(spec.get("end"), out, left) if spec.get("end") is not None else left
            end = torch.where(end == OTHER, left, end)
            off = torch.minimum(torch.full_like(left, int(spec.get("steps", 1)) * unit), end)
        out[name] = torch.where(off == OTHER, off, torch.minimum(off, left))
    return out


def _ref_batch(value, drawn, like):
    if value is None:
        return torch.zeros_like(like)
    if isinstance(value, str):
        return drawn[value]
    return torch.full_like(like, int(value))
