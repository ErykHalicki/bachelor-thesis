"""The largest module output on armed forward passes, the fp16 overflow early warning."""
import torch

from thesis.utils.activation_peaks import ActivationPeaks


def _model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU(), torch.nn.Linear(4, 1))


def test_only_armed_passes_are_recorded():
    model = _model()
    peaks = ActivationPeaks(model)
    model(torch.full((2, 4), 1e3))
    assert peaks.take() == []
    peaks.arm()
    model(torch.ones(2, 4))
    peaks.disarm()
    model(torch.full((2, 4), 1e3))
    top = peaks.take(top=10)
    assert {name for name, _ in top} == {"0", "1", "2"}
    first = model[0](torch.ones(2, 4)).abs().max().item()
    assert dict(top)["0"] == first


def test_the_largest_comes_first_and_take_resets():
    model = _model()
    peaks = ActivationPeaks(model)
    peaks.arm()
    model(torch.ones(2, 4))
    model(torch.full((2, 4), 10.0))
    peaks.disarm()
    top = peaks.take(top=3)
    assert [v for _, v in top] == sorted((v for _, v in top), reverse=True)
    assert top[0][1] >= model[0](torch.full((2, 4), 10.0)).abs().max().item()
    assert peaks.take() == []


def test_an_inf_does_not_hide_the_finite_peak():
    model = torch.nn.Identity()
    wrapper = torch.nn.Sequential(model)
    peaks = ActivationPeaks(wrapper)
    peaks.arm()
    wrapper(torch.tensor([3.0, float("inf"), float("nan"), -7.0]))
    assert peaks.take() == [("0", 7.0)]


def test_a_dtype_filter_keeps_only_those_outputs():
    model = torch.nn.Sequential(torch.nn.Identity())
    peaks = ActivationPeaks(model, dtypes=(torch.float16,))
    peaks.arm()
    model(torch.tensor([1e6]))
    assert peaks.take() == []
    model(torch.tensor([3.0], dtype=torch.float16))
    assert peaks.take() == [("0", 3.0)]
