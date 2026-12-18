"""Does a goal-conditioned value track an episode's progress? (`backend: value_progress`)

For held-out episodes, every `stride`-th frame t is scored against the episode's own final
frame as the goal: V(s_t, g = s_T). A value V = gamma ** decisions says how far the goal is,
so it should rise as the episode runs and its decisions, read back as seconds
(log_gamma V * unit / fps), should match the seconds actually left. Per episode:

  progress/voc         value-order correlation (GVL, Ma et al. 2024): Spearman's rho between
                       V and the frame's time. 1 is a value that only ever rises.
  progress/pearson     Pearson's r between predicted and true seconds to the goal
  progress/mae_s       their mean absolute difference, in seconds

each the mean over episodes, and again over the episodes that succeeded (`.../success`) and
failed (`.../failed`) by the dataset's own `next.success`. A failed episode's last frame is
still where it went, so its value should track progress there as well. The held-out loss of
`backend: offline` comes with it, so one eval serves both.

    eval=value_progress eval.progress_episodes=40 eval.progress_stride=5
"""

import numpy as np

from .base import EvalResult
from .offline import OfflineEval


def _spearman(a, b):
    """Spearman's rho with tied values sharing their mean rank, so a flat value scores 0."""
    from scipy.stats import rankdata

    return _pearson(rankdata(a), rankdata(b))


def _pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def episode_success(source, ordinals):
    """{episode ordinal: bool}: the `next.success` of each selected episode's last frame."""
    import pandas as pd

    root = source._meta.root
    files = sorted(root.glob("data/*/*.parquet"))
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "next.success"]) for f in files])
    last = df.sort_values("frame_index").groupby("episode_index")["next.success"].last()
    episodes = source._episodes if source._episodes is not None else range(len(source._lengths))
    return {o: bool(np.asarray(last[int(list(episodes)[o])]).reshape(-1)[0]) for o in ordinals}


def progress_metrics(per_episode, success, gamma, unit, fps):
    """per_episode {ordinal: (t frames, frames to goal, V)} -> the metrics above."""
    rows = []
    for o, (t, left, v) in per_episode.items():
        v = np.clip(v, 1e-6, 1.0)
        pred_s = np.log(v) / np.log(gamma) * unit / fps
        true_s = left / fps
        rows.append({"success": success[o], "voc": _spearman(v, t), "pearson": _pearson(pred_s, true_s),
                     "mae_s": float(np.abs(pred_s - true_s).mean())})
    out = {}
    for tag, keep in (("", lambda r: True), ("/success", lambda r: r["success"]), ("/failed", lambda r: not r["success"])):
        sel = [r for r in rows if keep(r)]
        if not sel:
            continue
        for k in ("voc", "pearson", "mae_s"):
            out[f"progress/{k}{tag}"] = float(np.mean([r[k] for r in sel]))
        out[f"progress/episodes{tag}"] = len(sel)
    return out


class ValueProgressEval:
    """Held-out loss plus the progress metrics of a model's `value` stream."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.holdout = OfflineEval(cfg)
        self.stream = cfg.get("stream", "value")
        self.episodes = int(cfg.get("progress_episodes", 40))
        self.stride = int(cfg.get("progress_stride", 5))
        self.gamma, self.unit, self.fps = float(cfg.gamma), int(cfg.unit), float(cfg.fps)
        self._source = None

    def _build(self, model):
        if self._source is None:
            from omegaconf import OmegaConf

            from ...datasets import build_dataset

            # every sample's goal is its episode's final frame
            dcfg = OmegaConf.merge(self.cfg.dataset, {"samples": {"goal": {"type": "final"}}})
            source = build_dataset(dcfg, norm_stats_override=getattr(model, "norm_stats", None),
                                   augment=False, split="val")
            inner = source
            while hasattr(inner, "dataset"):
                inner = inner.dataset
            n = len(inner._lengths)
            ordinals = sorted({int(o) for o in np.linspace(0, n - 1, min(self.episodes, n))})
            keep = set(ordinals)
            self._indices = [i for i, (_, _, o, t) in enumerate(inner._index) if o in keep and t % self.stride == 0]
            self._ordinals_of = [inner._index[i][2] for i in self._indices]
            self._times = [inner._index[i][3] for i in self._indices]
            self._success = episode_success(inner, ordinals)
            self._source = source
        return self._source

    def values(self, model, batch):
        latent = model.encode(batch, model.required_inputs([self.stream]))
        return model.linked(self.stream, model.evaluate(self.stream, latent)[self.stream])

    def run(self, model):
        import torch
        from torch.utils.data import DataLoader, Subset

        metrics = dict(self.holdout.run(model).metrics)
        source = self._build(model)
        loader = DataLoader(Subset(source, self._indices), batch_size=int(self.cfg.get("batch_size", 32)),
                            shuffle=False, num_workers=int(self.cfg.get("num_workers", 0)))
        device = next(model.parameters()).device
        was_training = model.training
        model.eval()
        values, left = [], []
        try:
            with torch.no_grad():
                for batch in loader:
                    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
                    values.append(self.values(model, batch).float().cpu().numpy().reshape(-1))
                    left.append(batch["sample.goal"].cpu().numpy())
        finally:
            model.train(was_training)
        values, left = np.concatenate(values), np.concatenate(left)
        per_episode = {}
        for o, t, l, v in zip(self._ordinals_of, self._times, left, values):
            per_episode.setdefault(o, ([], [], []))
            for col, x in zip(per_episode[o], (t, l, v)):
                col.append(x)
        per_episode = {o: tuple(np.asarray(c) for c in cols) for o, cols in per_episode.items()}
        metrics |= progress_metrics(per_episode, self._success, self.gamma, self.unit, self.fps)
        return EvalResult(metrics=metrics)
