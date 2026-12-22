import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from thesis.experiments.eval.value_progress import ValueProgressEval, progress_metrics

GAMMA = 0.9


def test_an_exact_value_scores_perfectly_and_a_flat_one_scores_zero():
    left = np.arange(9, -1, -1)
    exact = progress_metrics({"a": (left, GAMMA ** (left / 2))}, GAMMA, unit=2, fps=4)
    assert exact["progress/voc"] == pytest.approx(1.0)
    assert exact["progress/pearson"] == pytest.approx(1.0)
    assert exact["progress/mae_s"] == pytest.approx(0.0, abs=1e-9)
    flat = progress_metrics({"a": (left, np.full(10, 0.5))}, GAMMA, unit=2, fps=4)
    assert flat["progress/voc"] == 0.0
    falling = progress_metrics({"a": (left, GAMMA ** (left[::-1] / 2))}, GAMMA, unit=2, fps=4)
    assert falling["progress/voc"] == pytest.approx(-1.0)


def test_metrics_are_the_mean_over_episodes_long_enough_to_rank():
    left = np.arange(5, -1, -1)
    good, bad = GAMMA ** left, GAMMA ** left[::-1]
    out = progress_metrics({"a": (left, good), "b": (left, bad), "short": (left[:2], good[:2])},
                           GAMMA, unit=1, fps=1)
    assert out["progress/episodes"] == 2
    assert out["progress/voc"] == pytest.approx(0.0)
    assert progress_metrics({"short": (left[:2], good[:2])}, GAMMA, 1, 1) == {"progress/episodes": 0}


class _EpisodeSource:
    """Two episodes of 6 and 4 frames; an item is its rows to the episode's last frame.
    It has no outcome column of any kind."""

    lengths = [6, 4]

    def __init__(self):
        self.frames = [(e, t) for e, n in enumerate(self.lengths) for t in range(n)]

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        episode, t = self.frames[idx]
        return {"sample.goal": torch.tensor(self.lengths[episode] - 1 - t)}

    def episode_frames(self, max_episodes, stride):
        keys = [i for i, (e, t) in enumerate(self.frames) if e < max_episodes and t % stride == 0]
        return keys, [self.frames[i][0] for i in keys]


class _Wrapped:
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]


class _DistanceModel(torch.nn.Module):
    """A value that is exactly gamma ** rows to the goal."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def loss(self, batch):
        return {"loss": torch.tensor(0.5) + self.weight.sum()}

    def evaluate_batch(self, stream, batch):
        return {stream: GAMMA ** batch["sample.goal"].float()}

    def linked(self, stream, value):
        return value


def _eval_cfg(**over):
    return OmegaConf.create({"backend": "value_progress", "dataset": {"backend": "fake"},
                             "gamma": GAMMA, "unit": 1, "fps": 2, "batch_size": 3,
                             "progress_episodes": 2, "progress_stride": 1, **over})


def _patch_build(monkeypatch, make):
    import thesis.datasets as datasets_mod

    seen = []

    def fake_build(cfg, norm_stats_override=None, augment=True, split=None):
        seen.append({"samples": OmegaConf.to_container(cfg).get("samples"), "split": split,
                     "augment": augment})
        return make()

    monkeypatch.setattr(datasets_mod, "build_dataset", fake_build)
    return seen


def test_progress_is_scored_on_episodes_that_record_no_outcome(monkeypatch):
    seen = _patch_build(monkeypatch, lambda: _Wrapped(_EpisodeSource()))
    metrics = ValueProgressEval(_eval_cfg()).run(_DistanceModel()).metrics
    assert metrics["loss"] == pytest.approx(0.5)
    assert metrics["progress/episodes"] == 2
    assert metrics["progress/voc"] == pytest.approx(1.0)
    assert metrics["progress/pearson"] == pytest.approx(1.0)
    assert metrics["progress/mae_s"] == pytest.approx(0.0, abs=1e-5)
    assert set(metrics) == {"loss", "holdout_samples", "progress/voc", "progress/pearson",
                            "progress/mae_s", "progress/episodes"}
    assert seen[-1] == {"samples": {"goal": {"type": "final"}}, "split": "val", "augment": False}


def test_the_stride_and_episode_count_choose_the_scored_frames(monkeypatch):
    _patch_build(monkeypatch, _EpisodeSource)
    one = ValueProgressEval(_eval_cfg(progress_episodes=1, progress_stride=2)).run(_DistanceModel())
    assert one.metrics["progress/episodes"] == 1
    # at stride 2 the 4-frame episode has 2 scored frames, too few to rank
    both = ValueProgressEval(_eval_cfg(progress_stride=2)).run(_DistanceModel())
    assert both.metrics["progress/episodes"] == 1


def test_a_backend_that_cannot_list_an_episodes_frames_is_refused(monkeypatch):
    class Plain:
        def __len__(self):
            return 4

        def __getitem__(self, idx):
            return {"sample.goal": torch.tensor(0)}

    _patch_build(monkeypatch, Plain)
    with pytest.raises(ValueError, match="frames along an episode"):
        ValueProgressEval(_eval_cfg()).run(_DistanceModel())
