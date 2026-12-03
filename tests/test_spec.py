import pytest
import torch
from omegaconf import OmegaConf

from thesis.algorithms import build_algorithm
from thesis.algorithms.encoders import ViTEncoder
from thesis.utils.spec import action_entry, parse_index, window_lengths

GRID_ROPE = {"time": {"share": 0.5, "min_period": 4.0, "max_period": 256.0},
             "height": {"share": 0.25, "period": "auto"},
             "width": {"share": 0.25, "period": "auto"}}
ROPE = {"time": {"share": 0.4, "period": "auto"},
        "seq": {"share": 0.2, "period": "auto"},
        "height": {"share": 0.2, "min_period": 4.0, "max_period": 64.0},
        "width": {"share": 0.2, "min_period": 4.0, "max_period": 64.0}}


@pytest.mark.parametrize("index, expected", [
    ([0, 1, 2], [0, 1, 2]),
    ("0..3", [0, 1, 2, 3]),
    ("-12..-10", [-12, -11, -10]),
    ("-8..-6, 0, 2..3", [-8, -7, -6, 0, 2, 3]),
    (["-2..-1", 4], [-2, -1, 4]),
])
def test_parse_index(index, expected):
    assert parse_index(index) == expected


def test_window_lengths_parses_ranges():
    spec = {"action": {"index": "0..47"}, "state": {"index": [0]}}
    assert window_lengths(spec) == {"action": 48, "state": 1}


@pytest.mark.parametrize("spec, expected", [
    # every config predates the role key, so the old convention still has to resolve
    ({"action": {"index": "0..47"}}, ("action", "action")),
    ({"chunk": {"from": "action", "index": "0..47"}}, ("chunk", "action")),
    ({"arm_cmd": {"from": "observation.joint_target", "role": "action", "index": "0..7"}},
     ("arm_cmd", "observation.joint_target")),
    ({"action": {"index": "0..47"}, "arm_cmd": {"from": "cmd", "role": "action", "index": "0..7"}},
     ("arm_cmd", "cmd")),
    # a world model predicts state; its callers decide what to do about that
    ({"state": {"index": "0..3"}}, None),
], ids=["field-name", "from-field", "role", "role-outranks-name", "none"])
def test_action_entry(spec, expected):
    assert action_entry(spec) == expected


@pytest.mark.parametrize("spec, match", [
    ({"left": {"from": "cmd_l", "role": "action", "index": [0]},
      "right": {"from": "cmd_r", "role": "action", "index": [0]}}, "exactly one"),
    # silently ignoring it would leave the stream unclaimed and break eval later
    ({"arm_cmd": {"role": "actions", "index": [0]}}, "unknown role"),
], ids=["two-claimants", "misspelled-role"])
def test_action_entry_rejects(spec, match):
    with pytest.raises(ValueError, match=match):
        action_entry(spec)


RAW_INDEX = "-54, -48, -42, -36, -30, -24, -18, -12, -6, 0"


@pytest.fixture
def tubelet_encoder(monkeypatch):
    """A from-scratch ViT standing in for V-JEPA's contract (two raw frames per index step,
    collapsed to one latent step), so the tubelet path runs without the vjepa2 submodule."""
    forward = ViTEncoder.forward
    monkeypatch.setattr(ViTEncoder, "raw_steps_per_index", 2)
    monkeypatch.setattr(ViTEncoder, "forward", lambda self, frames: forward(self, frames[:, 0::2]))


def _algo(**overrides):
    cfg = OmegaConf.create({
        "name": "generic_vit_predictor",
        "model": {"rope": ROPE, "model_dim": 64, "depth": 2, "num_heads": 4, "mlp_ratio": 2.0, "dropout": 0.0},
        "num_flow_steps": 2,
        "encoders": {"vid": {"type": "vit", "rope": GRID_ROPE, "img_size": 32, "frames": 10, "patch_size": 16,
                             "dim": 64, "depth": 1, "num_heads": 4}},
        "conditioning": {"video": {"from": "observation.images.cam", "encoder": "vid",
                                   "dim": 64, "index": "-4..0", "fps": 2.5, "grid": [2, 2],
                                   **overrides}},
        "predict": {"action": {"from": "action", "type": "flow", "dim": 7, "index": "0..39",
                               "fps": 30}},
    })
    return build_algorithm(cfg)


@pytest.mark.parametrize("overrides, match", [
    ({}, "consumes 2 raw rows per index step"),
    ({"raw_index": "-6, 0"}, "naming the 10 rows"),
], ids=["missing", "wrong-count"])
def test_tubelet_raw_index_validation(tubelet_encoder, overrides, match):
    with pytest.raises(ValueError, match=match):
        _algo(**overrides)


def test_raw_index_drives_the_selector_geometry_and_training(tubelet_encoder):
    algo = _algo(raw_index=RAW_INDEX)
    assert algo._selectors["video"] == slice(0, 10)
    offsets = [-54, -48, -42, -36, -30, -24, -18, -12, -6, 0]
    assert algo.field_offsets["observation.images.cam"] == offsets
    assert algo.obs_len == 55
    assert algo.chunk_len == 40
    batch = {
        "observation.images.cam": torch.randint(0, 256, (2, 10, 3, 32, 32), dtype=torch.uint8),
        "action": torch.randn(2, 40, 7),
    }
    assert algo.loss(batch)["loss"].isfinite()
    assert algo.predictor.num_tokens == 5 * 4 + 40


def test_a_raw_index_equal_to_index_changes_nothing():
    plain = _algo()
    explicit = _algo(raw_index="-4..0")
    assert plain._selectors == explicit._selectors
    assert plain.field_offsets == explicit.field_offsets
    assert plain.obs_len == explicit.obs_len


def test_grid_fanout_still_expands_rows_without_a_raw_index():
    # grid-area rows per step are a SPATIAL fan-out, not extra time steps
    cfg = OmegaConf.create({
        "name": "generic_vit_predictor",
        "model": {"rope": ROPE, "model_dim": 64, "depth": 1, "num_heads": 2, "mlp_ratio": 2.0, "dropout": 0.0},
        "num_flow_steps": 2,
        "conditioning": {"latents": {"from": "observation.latents", "dim": 8,
                                     "index": "-2..-1", "fps": 10, "grid": [2, 2]}},
        "predict": {"action": {"from": "action", "type": "flow", "dim": 4, "index": "0..3",
                               "fps": 10}},
    })
    assert build_algorithm(cfg)._selectors["latents"] == slice(0, 8)
