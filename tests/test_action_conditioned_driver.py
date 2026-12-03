import numpy as np
import pytest
from omegaconf import OmegaConf

from thesis.algorithms import build_algorithm
from thesis.experiments.eval.chunking import BaseDriver, BatchDriver, ChunkDriver

ROPE = {"time": {"share": 0.75, "period": "auto"},
        "seq": {"share": 0.25, "period": "auto"}}

OBS_FEATURES = {"observation.state": {"dtype": "float32", "shape": (6,),
                                      "names": [f"s{i}" for i in range(6)]}}

STATE_CONTEXT = {"from": "observation.state", "dim": 6, "index": "-2..0", "fps": 30}
FLOW_ACTION = {"from": "action", "type": "flow", "dim": 4, "index": "0..7", "fps": 30}


def _vit(conditioning, predict, norm=True, **extra):
    model = build_algorithm(OmegaConf.create({
        "name": "generic_vit_predictor",
        "model": {"rope": ROPE, "model_dim": 64, "depth": 2, "num_heads": 4, "mlp_ratio": 2.0,
                  "dropout": 0.0},
        "num_flow_steps": 2,
        "conditioning": {"state_context": STATE_CONTEXT, **conditioning},
        "predict": {"action": predict},
        **extra,
    })).eval()
    if norm:
        model.norm_stats = {
            "action": {"mean": [10.0] * 4, "std": [2.0] * 4, "min": [-1.0] * 4,
                       "max": [1.0] * 4},
            "observation.state": {"mean": [0.0] * 6, "std": [1.0] * 6, "min": [-1.0] * 6,
                                  "max": [1.0] * 6},
        }
        model.norm_method = "mean_std"
    return model


def _model(action_index="-5..-1", action_dim=4):
    return _vit({"action_context": {"from": "action", "via": "cross", "dim": action_dim,
                                    "index": action_index, "fps": 30}},
                FLOW_ACTION, execute_len=3)


def _driver(model=None):
    return ChunkDriver(model or _model(), OmegaConf.create({}), OBS_FEATURES)


def _run(driver, ticks):
    """Drive `ticks` control steps, returning (emitted actions, past-action window per replan)."""
    seen = []
    original = ChunkDriver._executed_window

    def spy(self, actions):
        seen.append([None if a is None else float(a[0]) for a in actions])
        return original(self, actions)

    ChunkDriver._executed_window = spy
    try:
        emitted = [float(driver.step({"observation.state": np.full(6, t, np.float32)})[0])
                   for t in range(ticks)]
    finally:
        ChunkDriver._executed_window = original
    return emitted, seen


def test_the_action_field_is_not_demanded_of_the_robot():
    driver = _driver()
    # no rig reports the action that produced a frame, so it must not be a buffered column
    assert driver.columns == ["observation.state"]
    assert "action" not in driver.field_to_col
    assert driver.action_offsets == [-5, -4, -3, -2, -1]
    assert driver.action_len == 5


def test_each_replan_sees_the_actions_this_driver_commanded():
    driver = _driver()
    emitted, seen = _run(driver, 10)
    assert seen[0] == [None] * 5
    assert seen[1] == [None, None] + emitted[0:3]
    assert seen[2] == emitted[1:6]
    assert seen[3] == emitted[4:9]


def test_missing_history_front_clamps_onto_the_oldest_action():
    """Training clamps a window running off the start of an episode onto its first row,
    so a rollout must not hand the model a constant-zero history instead."""
    driver = _driver()
    block = driver._executed_window(
        [None] * 3 + [np.full(4, 14.0, np.float32), np.full(4, 16.0, np.float32)]
    )
    assert block.shape == (1, 5, 4)
    oldest = pytest.approx((14.0 - 10.0) / 2.0)
    assert all(block[0, i, 0] == oldest for i in range(4))
    assert block[0, -1, 0] == pytest.approx((16.0 - 10.0) / 2.0)


def test_history_with_nothing_to_clamp_to_pads_with_normalized_zero_not_raw_zero():
    """Before the first action is commanded there is no oldest action, so the rows fall
    back to the dataset's centre -- which is zero AFTER normalization, not raw zero."""
    driver = _driver()
    block = driver._executed_window([None] * 5)
    assert block.shape == (1, 5, 4)
    assert (block[0] == 0).all()


def test_reset_warms_the_history_so_an_episode_never_opens_on_a_gap():
    driver = _driver()
    hold = np.arange(4, dtype=np.float32)
    driver.reset(hold)
    _, seen = _run(driver, 1)
    assert seen[0] == [pytest.approx(float(hold[0]))] * 5


def test_hold_action_copies_absolute_dims_and_zeroes_relative_ones():
    """An action named by the observation is absolute, so holding re-commands the measured
    value; one the observation cannot report is relative and holds at zero."""
    from thesis.experiments.eval.lerobot import LeRobotEval

    obs_features = {"observation.state": {"names": ["j0.pos", "j1.pos", "j0.torq"]}}
    frame = {"observation.state": np.array([11.0, 22.0, 99.0], np.float32)}
    assert LeRobotEval._hold_action(frame, ["j0.pos", "j1.pos"], obs_features).tolist() == [11.0, 22.0]
    assert LeRobotEval._hold_action(frame, ["j0.pos", "x.vel"], obs_features).tolist() == [11.0, 0.0]


def test_reset_drops_the_previous_episodes_actions():
    driver = _driver()
    _run(driver, 4)
    assert len(driver._acts) > 0
    driver.reset()
    assert len(driver._acts) == 0
    _, seen = _run(driver, 1)
    assert seen[0] == [None] * 5


def test_a_model_without_action_conditioning_is_unaffected():
    driver = _driver(_vit({}, FLOW_ACTION, norm=False))
    assert driver.action_context is None
    assert driver.action_offsets == [] and driver.action_len == 0
    assert driver.step({"observation.state": np.zeros(6, np.float32)}).shape == (4,)


def _codec_model(enc_dim=4):
    """A latent-action arm: the history is encoded into one token and the chunk decoded back
    out of one, so both streams carry a 64-dim latent over 4-dim actions."""
    return _vit(
        {"action_context": {"from": "action", "role": "action", "encoder": "act_enc",
                            "dim": 64, "index": "-1", "raw_index": "-8..-1", "fps": 30,
                            "grid": [1, 1], "block_size": 1}},
        {"from": "action", "type": "flow", "dim": 64, "index": "0", "raw_index": "0..7",
         "chunk_len": 8, "encoder": "act_enc", "decoder": "act_dec", "fps": 30,
         "block_size": 1},
        encoders={
            "act_enc": {"type": "chunk_mlp", "in_dim": enc_dim, "in_steps": 8, "out_dim": 64,
                        "out_steps": 1, "hidden_dim": 32, "depth": 2, "norm": "layer"},
            "act_dec": {"type": "chunk_mlp", "in_dim": 64, "in_steps": 1, "out_dim": 4,
                        "out_steps": 8, "hidden_dim": 32, "depth": 2, "norm": "layer"},
        },
    )


def test_a_codec_history_is_buffered_in_raw_actions_not_latents():
    driver = _driver(_codec_model())
    assert driver.action_offsets == [-8, -7, -6, -5, -4, -3, -2, -1]
    # the encoder eats raw actions, so the rows are 4-dim even though the stream is 64-dim
    assert driver.action_context_dim == 4
    assert driver._executed_window([None] * 8).shape == (1, 8, 4)
    assert driver.step({"observation.state": np.zeros(6, np.float32)}).shape == (4,)


@pytest.mark.parametrize("make,match", [
    (lambda: _model(action_index="-2..0"), "every offset must be negative"),
    (lambda: _model(action_dim=6), "they must match"),
    (lambda: _codec_model(enc_dim=6), "they must match"),
], ids=["non_past_action", "history_dim_mismatch", "codec_enc_dim_mismatch"])
def test_an_action_history_the_chunk_cannot_fill_is_rejected(make, match):
    with pytest.raises(ValueError, match=match):
        _driver(make())


# BatchDriver must drive N envs exactly as N serial BaseDrivers would, or a vectorized
# success rate stops being comparable to serial ones. The fake predict path encodes its
# inputs into its output, so any divergence in history padding, replan timing, or the
# executed-action window shows up as a number.
COLUMNS = ["observation.state"]
OFFSETS = [-2, 0]
EXECUTE = 3
ACTION_OFFSETS = [-2, -1]
ACTION_DIM = 4


def _chunk_from(window, executed):
    seed = float(np.sum([frame["observation.state"] for frame in window]))
    past = float(np.sum([a for a in executed if a is not None])) if executed else 0.0
    return np.stack([np.full(ACTION_DIM, seed + past + i, dtype=np.float32)
                     for i in range(EXECUTE)])


class _FakeSerial(BaseDriver):
    def __init__(self):
        self._configure(COLUMNS, OFFSETS, EXECUTE, ACTION_OFFSETS)

    def predict_window(self, window, actions=()):
        return _chunk_from(window, actions)


class _FakeBatchable:
    """The attribute surface BatchDriver reads off a ChunkDriver."""

    columns, offsets, obs_len = COLUMNS, OFFSETS, 1 - OFFSETS[0]
    execute_len, action_offsets, action_len = EXECUTE, ACTION_OFFSETS, -ACTION_OFFSETS[0]

    def predict_windows(self, windows, actions_per_env=None):
        actions_per_env = list(actions_per_env or [()] * len(windows))
        return [_chunk_from(w, a) for w, a in zip(windows, actions_per_env, strict=True)]


def _streams(num_envs, ticks, seed=0):
    rng = np.random.default_rng(seed)
    return [[{"observation.state": rng.normal(size=3).astype(np.float32)}
             for _ in range(ticks)] for _ in range(num_envs)]


def test_every_env_matches_a_serial_driver():
    num_envs, ticks = 4, 11
    streams = _streams(num_envs, ticks)
    drivers = [_FakeSerial() for _ in range(num_envs)]
    serial = np.stack(
        [[d.step(f) for f in stream] for d, stream in zip(drivers, streams, strict=True)],
        axis=1,
    )
    batch = BatchDriver(_FakeBatchable(), num_envs)
    batched = np.stack(
        [batch.step([streams[e][t] for e in range(num_envs)]) for t in range(ticks)]
    )
    assert np.array_equal(serial, batched)


def test_a_replan_covers_every_env_in_one_call():
    batch = BatchDriver(_FakeBatchable(), 2)
    streams = _streams(2, 7)
    calls = []
    inner = batch.driver.predict_windows
    batch.driver.predict_windows = lambda w, a=None: (calls.append(len(w)), inner(w, a))[1]
    for tick in range(7):
        batch.step([streams[e][tick] for e in range(2)])
    assert calls == [2, 2, 2]


def test_a_serial_only_driver_is_refused():
    class Remote:
        columns, offsets, obs_len = COLUMNS, OFFSETS, 3
        execute_len, action_offsets, action_len = EXECUTE, ACTION_OFFSETS, 2

    with pytest.raises(TypeError, match="predict_windows"):
        BatchDriver(Remote(), 2)
