"""Does a goal-conditioned value track an episode's progress? (`backend: value_progress`)

For held-out episodes, every `stride`-th frame t is scored against the episode's own final
frame as the goal: V(s_t, g = s_T). A value V = gamma ** decisions says how far the goal is,
so it should rise as the episode runs and its decisions, read back as seconds
(log_gamma V * unit / fps), should match the seconds actually left. Per episode:

  progress/voc         value-order correlation (GVL, Ma et al. 2024): Spearman's rho between
                       V and the frame's time. 1 is a value that only ever rises.
  progress/pearson     Pearson's r between predicted and true seconds to the goal
  progress/mae_s       their mean absolute difference, in seconds

each the mean over the scored episodes (`progress/episodes` of them), whatever their
outcome: an episode's last frame is where it went, so the value should track progress toward
it whether or not the task succeeded. An episode with fewer than MIN_FRAMES scored frames is
left out, since a rank correlation over two points is +-1 by chance.

The dataset lists the frames (`episode_frames` on its source), so this runs on any backend
that has one. The held-out loss of `backend: offline` comes with it, so one eval serves both.

    eval=value_progress eval.progress_episodes=40 eval.progress_stride=5
"""

import numpy as np

from .base import EvalResult
from .offline import OfflineEval

MIN_FRAMES = 3


def _spearman(a, b):
    """Spearman's rho with tied values sharing their mean rank, so a flat value scores 0."""
    from scipy.stats import rankdata

    return _pearson(rankdata(a), rankdata(b))


def _pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def progress_metrics(per_episode, gamma, unit, fps):
    """per_episode {episode: (rows to the goal, V)} -> the metrics above."""
    rows = []
    for left, v in per_episode.values():
        if len(v) < MIN_FRAMES:
            continue
        v = np.clip(v, 1e-6, 1.0)
        pred_s = np.log(v) / np.log(gamma) * unit / fps
        true_s = left / fps
        rows.append({"voc": _spearman(v, -left), "pearson": _pearson(pred_s, true_s),
                     "mae_s": float(np.abs(pred_s - true_s).mean())})
    out = {f"progress/{k}": float(np.mean([r[k] for r in rows]))
           for k in ("voc", "pearson", "mae_s") if rows}
    out["progress/episodes"] = len(rows)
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
            if not hasattr(inner, "episode_frames"):
                raise ValueError(
                    f"the '{self.cfg.dataset.get('backend')}' dataset backend cannot list the "
                    f"frames along an episode (its source has no episode_frames)")
            self._keys, self._episode_of = inner.episode_frames(self.episodes, self.stride)
            self._source = source
        return self._source

    def values(self, model, batch):
        return model.linked(self.stream, model.evaluate_batch(self.stream, batch)[self.stream])

    def run(self, model):
        import torch
        from torch.utils.data import DataLoader, Subset

        metrics = dict(self.holdout.run(model).metrics)
        source = self._build(model)
        loader = DataLoader(Subset(source, self._keys), batch_size=int(self.cfg.get("batch_size", 32)),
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
        for episode, l, v in zip(self._episode_of, left, values):
            cols = per_episode.setdefault(episode, ([], []))
            cols[0].append(l)
            cols[1].append(v)
        per_episode = {e: (np.asarray(l), np.asarray(v)) for e, (l, v) in per_episode.items()}
        metrics |= progress_metrics(per_episode, self.gamma, self.unit, self.fps)
        return EvalResult(metrics=metrics)
