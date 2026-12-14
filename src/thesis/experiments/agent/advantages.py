"""Advantage estimators: one advantage per assistant turn of every episode in a round.

Values are robot seconds to the goal, V(s, g), so lower is better. A turn starts at s, the
frame its call fired on, and ends at s', the frame the next turn's call fires on (the
episode's last frame for the last turn): its call and then the thinking after it, so what
the scene does while the model thinks (a slipping grasp) counts against the turn before,
and the deltas of consecutive turns chain. It costs c = time_cost * k + compute_cost * cost,
with k its call's robot seconds (the frames from its call to its result, / fps) and `cost`
per `cost_kind` (constant: 1, tokens: the turn's generated tokens, think_s: the wall-clock
thinking before it). Its TD error is

    delta = V(s) - c - V(s')         V(s') of the last turn is 0 when `terminal` is false

and the estimators credit across a turn's successors within the episode:

    one_step   A = delta
    n_step     A = the sum of the next `n` deltas (n = 1 is one_step)
    gae        A = sum_l lam^l delta_{t+l}       (lam = 0 is one_step)

The sources:

    critic     values from `values(episode, frames) -> seconds`, a callable the caller
               supplies (the round's critic)
    success    +1 for every turn of an episode the judge marked successful (next.success), -1
               otherwise: an oracle baseline, which needs judged episodes
    uniform    1 everywhere (SFT)
    random     standard normal draws (seeded), for exercising update rules

Then `normalize: batch` standardizes over the round and `clip` bounds |A|.
"""

import numpy as np


def _get(cfg, key, default=None):
    value = cfg.get(key, default)
    return default if value is None else value


def turn_costs(episode, cfg, turn_tokens=None):
    turns = episode["turns"]
    fps = float(episode.get("fps") or 30.0)
    k = np.array([(t["frame_after"] - t["frame_before"]) / fps for t in turns], dtype=np.float64)
    kind = _get(cfg, "cost_kind", "tokens")
    if kind == "constant":
        cost = np.ones(len(turns))
    elif kind == "tokens":
        cost = (np.zeros(len(turns)) if turn_tokens is None
                else np.asarray(turn_tokens, dtype=np.float64)[:len(turns)])
    elif kind == "think_s":
        cost = np.array([float(t.get("think_s") or 0.0) for t in turns])
    else:
        raise ValueError(f"unknown advantages.cost_kind '{kind}' (constant | tokens | think_s)")
    return float(_get(cfg, "time_cost", 1.0)) * k + float(_get(cfg, "compute_cost", 0.0)) * cost


def td_errors(v_before, v_after, costs, terminal=True):
    v_before = np.asarray(v_before, dtype=np.float64)
    v_after = np.asarray(v_after, dtype=np.float64).copy()
    if len(v_after) and not terminal:
        v_after[-1] = 0.0
    return v_before - np.asarray(costs, dtype=np.float64) - v_after


def estimate(deltas, cfg):
    deltas = np.asarray(deltas, dtype=np.float64)
    name = _get(cfg, "estimator", "one_step")
    if name == "one_step":
        return deltas.copy()
    if name == "n_step":
        n = int(_get(cfg, "n", 3))
        if n < 1:
            raise ValueError("advantages.n must be >= 1")
        return np.array([deltas[t:t + n].sum() for t in range(len(deltas))])
    if name == "gae":
        lam = float(_get(cfg, "lam", 0.9))
        out = np.zeros_like(deltas)
        acc = 0.0
        for t in range(len(deltas) - 1, -1, -1):
            acc = deltas[t] + lam * acc
            out[t] = acc
        return out
    raise ValueError(f"unknown advantages.estimator '{name}' (one_step | n_step | gae)")


def compute_advantages(episodes, cfg, values=None, turn_tokens=None, seed=0):
    """Per-turn advantages [np.ndarray per episode] for a round's `episodes` (samples from
    the transcript dataset). `values(episode, frames) -> seconds` is needed for `critic`;
    `turn_tokens[i]` are episode i's generated tokens per turn (for cost_kind tokens)."""
    source = _get(cfg, "source", "critic")
    rng = np.random.default_rng(seed)
    out = []
    for i, ep in enumerate(episodes):
        n = len(ep["turns"])
        if source == "critic":
            if values is None:
                raise ValueError("advantages.source=critic needs a critic (values), and none was given; "
                                 "use source: success | uniform | random until the critic exists")
            starts = [t["frame_before"] for t in ep["turns"]]
            last = ep["frames"] - 1 if ep.get("frames") else ep["turns"][-1]["frame_after"] if n else 0
            before = np.asarray(values(ep, starts), dtype=np.float64)
            after = np.asarray(values(ep, starts[1:] + [last]), dtype=np.float64) if n else np.zeros(0)
            costs = turn_costs(ep, cfg, None if turn_tokens is None else turn_tokens[i])
            adv = estimate(td_errors(before, after, costs, bool(_get(cfg, "terminal", True))), cfg)
        elif source == "success":
            if ep.get("success") is None:
                raise ValueError(f"advantages.source=success needs a judged outcome, and {ep.get('episode')} "
                                 "has none (recorded without a judge)")
            adv = np.full(n, 1.0 if ep["success"] else -1.0)
        elif source == "uniform":
            adv = np.ones(n)
        elif source == "random":
            adv = rng.standard_normal(n)
        else:
            raise ValueError(f"unknown advantages.source '{source}' (critic | success | uniform | random)")
        out.append(adv)
    return finalize(out, cfg)


def finalize(advs, cfg):
    norm = _get(cfg, "normalize", "none")
    flat = np.concatenate(advs) if advs else np.zeros(0)
    if norm == "batch" and flat.size > 1 and flat.std() > 1e-8:
        mean, std = flat.mean(), flat.std()
        advs = [(a - mean) / (std + 1e-8) for a in advs]
    elif norm not in ("batch", "none"):
        raise ValueError(f"unknown advantages.normalize '{norm}' (batch | none)")
    clip = cfg.get("clip")
    if clip is not None:
        advs = [np.clip(a, -float(clip), float(clip)) for a in advs]
    return advs
