"""Update rules for the VLM agent: per-token log-probs and per-turn advantages to a loss.

Every tensor is one episode laid out [turns, tokens]: row t holds assistant turn t's
generated tokens (reasoning, text and call), padded to the longest turn, with `mask`
marking the real ones. `adv` is each turn's advantage broadcast over its tokens.

    loss(logp, logp_old, logp_ref, adv, mask, cfg, entropy=None) -> (loss, metrics)

`cfg` is the `algorithm.objective` block. A rule declares whether it needs the log-probs
of the policy that collected the data (`needs_old`); the reference log-probs (adapter off)
are needed by every rule exactly when the KL penalty is on (`needs_ref`). Shared by all of
them: the KL to the reference (k1, k2 or k3 estimator), the entropy bonus and the loss
aggregation (`loss_agg`: token_mean, turn_mean or episode_mean). A rule may also reshape
the round's advantages before training (`prepare`), as filtered SFT does.

Adding a rule is one function and one entry in OBJECTIVES.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch


def _get(cfg, key, default=None):
    value = cfg.get(key, default) if hasattr(cfg, "get") else getattr(cfg, key, default)
    return default if value is None else value


def aggregate(per_token, mask, how):
    """One episode's loss from per-token terms: the mean over its tokens, or over its
    turns of each turn's token mean."""
    m = mask.to(per_token.dtype)
    if how == "turn_mean":
        turn = (per_token * m).sum(1) / m.sum(1).clamp(min=1)
        return turn[mask.any(1)].mean() if mask.any() else per_token.sum() * 0
    if how in ("token_mean", "episode_mean"):
        return (per_token * m).sum() / m.sum().clamp(min=1)
    raise ValueError(f"unknown loss_agg '{how}' (token_mean | turn_mean | episode_mean)")


def agg_units(how, n_tokens, n_turns):
    """How much one episode weighs in a minibatch's mean under `loss_agg`."""
    return {"token_mean": n_tokens, "turn_mean": n_turns, "episode_mean": 1}[how]


def kl_estimate(logp, logp_ref, estimator="k3"):
    d = logp_ref - logp
    if estimator == "k1":
        return -d
    if estimator == "k2":
        return 0.5 * d ** 2
    if estimator == "k3":
        return torch.exp(d) - d - 1
    raise ValueError(f"unknown KL estimator '{estimator}' (k1 | k2 | k3)")


def _masked_mean(x, mask):
    m = mask.to(x.dtype)
    return ((x * m).sum() / m.sum().clamp(min=1)).detach()


def _clipped_ratio_loss(logp, logp_old, adv, mask, cfg, turn_level):
    logr = (logp - logp_old) * mask
    if turn_level:
        logr = (logr.sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp(min=1)).expand_as(logp)
    ratio = torch.exp(logr)
    eps = float(_get(cfg, "clip_eps", 0.2))
    eps_high = float(_get(cfg, "clip_eps_high", eps))
    lo, hi = 1.0 - eps, 1.0 + eps_high
    per_token = -torch.min(ratio * adv, ratio.clamp(lo, hi) * adv)
    clipped = ((ratio < lo) & (adv < 0)) | ((ratio > hi) & (adv > 0))
    with torch.no_grad():
        tok_logr = (logp - logp_old)[mask]
        approx_kl = ((torch.exp(tok_logr) - 1) - tok_logr).mean() if tok_logr.numel() else logp.new_zeros(())
        abs_logr = tok_logr.abs().mean() if tok_logr.numel() else logp.new_zeros(())
        r = ratio[mask]
    metrics = {"clip_frac": _masked_mean(clipped.float(), mask), "approx_kl_old": approx_kl,
               "abs_log_ratio": abs_logr,
               "ratio_mean": r.mean() if r.numel() else logp.new_ones(()),
               "ratio_min": r.min() if r.numel() else logp.new_ones(()),
               "ratio_max": r.max() if r.numel() else logp.new_ones(())}
    return per_token, metrics


def ppo(logp, logp_old, logp_ref, adv, mask, cfg):
    turn_level = _get(cfg, "ratio_level", "token") == "turn"
    return _clipped_ratio_loss(logp, logp_old, adv, mask, cfg, turn_level)


def gspo(logp, logp_old, logp_ref, adv, mask, cfg):
    return _clipped_ratio_loss(logp, logp_old, adv, mask, cfg, turn_level=True)


def reinforce(logp, logp_old, logp_ref, adv, mask, cfg):
    return -adv * logp, {}


def awr(logp, logp_old, logp_ref, adv, mask, cfg):
    beta = float(_get(cfg, "beta", 1.0))
    weight = torch.exp(adv / beta).clamp(max=float(_get(cfg, "max_weight", 20.0))).detach()
    w = weight[mask]
    return -weight * logp, {"awr_weight_mean": w.mean() if w.numel() else logp.new_zeros(()),
                            "awr_weight_max": w.max() if w.numel() else logp.new_zeros(()),
                            "awr_capped_frac": _masked_mean((weight >= float(_get(cfg, "max_weight", 20.0))).float(), mask)}


def filtered_sft(logp, logp_old, logp_ref, adv, mask, cfg):
    return -adv * logp, {"kept_frac": _masked_mean((adv > 0).float(), mask)}


def sft(logp, logp_old, logp_ref, adv, mask, cfg):
    return -logp, {}


def keep_filter(adv, cfg):
    """Filtered SFT's advantages: 1 for the calls it trains on, 0 for the rest, chosen over
    the whole round (the top `frac` by A, or every call with A > 0)."""
    adv = np.asarray(adv, dtype=np.float64)
    if adv.size == 0:
        return adv
    keep = _get(cfg, "keep", "top_frac")
    if keep == "positive":
        return (adv > 0).astype(np.float64)
    if keep == "top_frac":
        frac = float(_get(cfg, "frac", 0.3))
        n = max(1, int(round(frac * adv.size)))
        order = np.argsort(-adv, kind="stable")
        out = np.zeros_like(adv)
        out[order[:n]] = 1.0
        return out
    raise ValueError(f"unknown filtered_sft keep '{keep}' (top_frac | positive)")


@dataclass(frozen=True)
class Objective:
    fn: Callable
    needs_old: bool
    prepare: Callable | None = None


OBJECTIVES = {
    "ppo": Objective(ppo, needs_old=True),
    "gspo": Objective(gspo, needs_old=True),
    "reinforce": Objective(reinforce, needs_old=False),
    "awr": Objective(awr, needs_old=False),
    "filtered_sft": Objective(filtered_sft, needs_old=False, prepare=keep_filter),
    "sft": Objective(sft, needs_old=False),
}


def get_objective(cfg):
    name = _get(cfg, "name")
    if name not in OBJECTIVES:
        raise ValueError(f"unknown objective '{name}', one of {sorted(OBJECTIVES)}")
    return OBJECTIVES[name]


def needs_old(cfg):
    return get_objective(cfg).needs_old


def needs_ref(cfg):
    return float(_get(_get(cfg, "kl", {}), "coef", 0.0)) > 0


def objective_loss(logp, logp_old, logp_ref, adv, mask, cfg, entropy=None):
    """The configured rule plus the shared KL and entropy terms, aggregated per `loss_agg`."""
    objective = get_objective(cfg)
    if _get(cfg, "tis_clip") is not None:
        raise NotImplementedError("tis_clip needs the sampler's log-probs, which the runner records (not built yet)")
    if objective.needs_old and logp_old is None:
        raise ValueError(f"objective '{_get(cfg, 'name')}' needs logp_old from the preparation pass")
    mask = mask.bool()
    per_token, metrics = objective.fn(logp, logp_old, logp_ref, adv, mask, cfg)
    kl_cfg = _get(cfg, "kl", {})
    coef = float(_get(kl_cfg, "coef", 0.0))
    if logp_ref is not None:
        kl = kl_estimate(logp, logp_ref, _get(kl_cfg, "estimator", "k3"))
        metrics["kl_ref"] = _masked_mean(kl, mask)
        if coef > 0:
            per_token = per_token + coef * kl
    elif coef > 0:
        raise ValueError("kl.coef > 0 needs logp_ref from the preparation pass")
    ent_coef = float(_get(cfg, "entropy_coef", 0.0))
    if entropy is not None:
        metrics["entropy"] = _masked_mean(entropy, mask)
        if ent_coef:
            per_token = per_token - ent_coef * entropy
    elif ent_coef:
        raise ValueError("entropy_coef needs per-token entropies from token_logprobs")
    metrics["nll"] = _masked_mean(-logp, mask)
    loss = aggregate(per_token, mask, _get(cfg, "loss_agg", "token_mean"))
    return loss, {k: float(v) for k, v in metrics.items()}
