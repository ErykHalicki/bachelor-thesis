"""RoboJEPA's world model in the generic trunk (configs/algorithm/robojepa_levjepa_cls.yaml)
and the mixture backend that feeds it, on synthetic LeRobot v3.0 datasets."""

import json
import math
import pathlib
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from omegaconf import OmegaConf

from thesis.algorithms.encoders import build_encoder
from thesis.algorithms.generic_model import GenericModel, TransformerTrunk
from thesis.algorithms.losses import SIGRegLoss
from thesis.algorithms.masking import block_causal_mask, block_intervals
from thesis.algorithms.rope import make_pos_ids
from thesis.datasets import build_dataset
from thesis.datasets.mixture.clips import MixtureSource, state_delta
from thesis.datasets.mixture.clock import resample
from thesis.datasets.mixture.embodiment import load_embodiment
from thesis.datasets.mixture.manifest import build_manifest
from thesis.datasets.samples import OTHER
from thesis.utils.checkpoint import load_checkpoint, save_checkpoint
from thesis.utils.normalize import Normalizer

FPS = 5.0
T_IN = 6


def test_window_keeps_the_last_w_steps():
    idx = torch.arange(10)
    start, end = block_intervals(idx, FPS)
    mask = block_causal_mask(start, end, window=3 / FPS)
    for q in range(10):
        assert mask[q].nonzero().squeeze(1).tolist() == list(range(max(0, q - 2), q + 1))


def test_pos_ids_carry_the_view_slot():
    pos = make_pos_ids(torch.tensor([0.0, 0.5]), (1, 1), views=2)
    assert pos["time"].tolist() == [0.0, 0.0, 0.5, 0.5]
    assert pos["view"].tolist() == [0.0, 1.0, 0.0, 1.0]
    assert "view" not in make_pos_ids(torch.tensor([0.0]), (2, 2))


def spec(window=None, views=2):
    dim = 8
    conditioning = {
        "frames": {"dim": dim, "views": views, "index": f"-{T_IN - 1}..0", "fps": FPS,
                   "token_in": {"type": "linear"}},
        "action": {"dim": 16, "index": f"-{T_IN - 1}..0", "fps": FPS,
                   "token_in": {"type": "identity"}},
    }
    predict = {
        "frames_next": {"type": "direct", "input": "frames", "dim": dim, "views": views,
                        "index": f"-{T_IN - 2}..1", "fps": FPS,
                        "token_out": {"type": "linear", "norm": "layernorm"}},
    }
    model = dict(model_dim=16, depth=2, num_heads=2, block="prenorm", qk_norm="rmsnorm",
                 final_norm="rmsnorm", init="scaled_trunc_normal", causal=True, attn_backend="sdpa",
                 attention_window=window,
                 embodiment={"field": "embodiment_id", "num": 4, "streams": ["frames"]},
                 camera={"field": "view_id", "num": 7, "streams": ["frames"],
                         "input_embedding": True, "attention_bias": True},
                 rope={"time": {"share": 0.5, "period": "auto"},
                       "view": {"share": 0.5, "min_period": 6.0, "max_period": 60.0}})
    return conditioning, predict, model


def trunk_inputs(B=3, views=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    tokens = {"frames": torch.randn(B, T_IN * views, 8, generator=g),
              "action": torch.randn(B, T_IN, 16, generator=g)}
    meta = {"embodiment_id": torch.tensor([0, 1, 2])[:B],
            "view_id": torch.tensor([[4, 2], [4, 2], [4, 0]])[:B]}
    return tokens, meta


def make_trunk(**kw):
    conditioning, predict, model = spec(**kw)
    trunk = TransformerTrunk(conditioning, predict, **model)
    # the zero-init identity tables would hide every effect the tests look for
    with torch.no_grad():
        trunk.embodiment_embed.weight.normal_()
        trunk.camera_embed.weight.normal_()
        for blk in trunk.blocks:
            blk.view_bias.weight.normal_()
    return trunk.eval()


def test_prenorm_trunk_is_step_causal():
    trunk = make_trunk()
    tokens, meta = trunk_inputs()
    out = trunk(tokens, meta=meta)["frames_next"]
    assert out.shape == (3, T_IN * 2, 8)
    changed = {**tokens, "frames": tokens["frames"].clone()}
    changed["frames"][:, -2:] += 5.0                   # the last step's two views
    out2 = trunk(changed, meta=meta)["frames_next"]
    torch.testing.assert_close(out[:, :-2], out2[:, :-2])
    assert not torch.allclose(out[:, -2:], out2[:, -2:])


def test_attention_window_forgets_old_steps():
    trunk = make_trunk(window=2 / FPS)
    tokens, meta = trunk_inputs()
    out = trunk(tokens, meta=meta)["frames_next"]
    changed = {**tokens, "frames": tokens["frames"].clone()}
    changed["frames"][:, :2] += 5.0                    # step 0
    out2 = trunk(changed, meta=meta)["frames_next"]
    # depth 2 x window 2: step 0 reaches steps 0..2, never step 3 or later
    torch.testing.assert_close(out[:, 3 * 2:], out2[:, 3 * 2:])
    assert not torch.allclose(out[:, :2], out2[:, :2])


def test_padded_view_slot_is_nobodys_key():
    trunk = make_trunk()
    tokens, meta = trunk_inputs()
    valid = torch.ones(3, T_IN, 2, dtype=torch.bool)
    valid[2, :, 1] = False                             # sample 2 has one camera
    v = {"frames": valid.flatten(1)}
    out = trunk(tokens, meta=meta, valid=v)["frames_next"]
    changed = {**tokens, "frames": tokens["frames"].clone()}
    changed["frames"][2, 1::2] = 100.0                 # sample 2's empty slot
    out2 = trunk(changed, meta=meta, valid=v)["frames_next"]
    torch.testing.assert_close(out[2, 0::2], out2[2, 0::2])
    torch.testing.assert_close(out[:2], out2[:2])


def test_embodiment_and_camera_ids_condition_the_prediction():
    trunk = make_trunk()
    tokens, meta = trunk_inputs()
    out = trunk(tokens, meta=meta)["frames_next"]
    swapped = {**meta, "embodiment_id": torch.tensor([3, 1, 2])}
    assert not torch.allclose(trunk(tokens, meta=swapped)["frames_next"][0], out[0])
    cams = {**meta, "view_id": torch.tensor([[1, 2], [4, 2], [4, 0]])}
    assert not torch.allclose(trunk(tokens, meta=cams)["frames_next"][0], out[0])


def test_robojepa_init_rescales_residual_outputs():
    trunk = TransformerTrunk(*spec()[:2], **spec()[2])
    std = [blk.mlp[-1].weight.std().item() for blk in trunk.blocks]
    assert std[1] < std[0]
    assert torch.all(trunk.embodiment_embed.weight == 0)


def test_embodiment_linear_picks_per_sample_weights():
    enc = build_encoder({"type": "embodiment_linear", "in_dim": 4, "out_dim": 3, "num": 2})
    x = torch.randn(2, 5, 4)
    out = enc(x, embodiment_id=torch.tensor([0, 1]))
    torch.testing.assert_close(out[0], x[0] @ enc.weight[0] + enc.bias[0])
    torch.testing.assert_close(out[1], x[1] @ enc.weight[1] + enc.bias[1])
    with pytest.raises(ValueError, match="out of range"):
        enc(x, embodiment_id=torch.tensor([0, 2]))


def algorithm_cfg(steps_eval=4):
    conditioning, predict, model = spec()
    cfg = {
        "name": "generic_model",
        "encoders": {
            "pix": {"type": "vit", "in_channels": 3, "dim": 8, "patch_size": 8, "depth": 1,
                    "num_heads": 2, "img_size": 16, "pooling": "cls"},
            "vision": {"type": "norm", "input": "pix"},
            "act": {"type": "embodiment_linear", "in_dim": 4, "out_dim": 16, "num": 4},
        },
        "conditioning": {
            "frames": {**conditioning["frames"], "from": "observation.images",
                       "encoder": "vision", "valid": {"steps": "step_valid", "views": "view_valid"}},
            "action": {**conditioning["action"], "from": "action", "encoder": "act"},
        },
        "predict": {
            "frames_next": {**predict["frames_next"], "from": "observation.images",
                            "encoder": "vision",
                            "valid": {"steps": "step_valid", "views": "view_valid"}},
        },
        "model": model,
        "optim_groups": {"no_decay": ["encoders.act.*"]},
        "losses": [
            {"type": "prediction", "stream": "frames_next", "weight": 0.5, "norm": "l1",
             "reduce": "step"},
            {"type": "rollout", "stream": "frames_next", "steps": 2, "prefix": "random",
             "weight": 0.5, "label": "rollout"},
            {"type": "rollout", "stream": "frames_next", "steps": steps_eval, "prefix": "all",
             "weight": 0.0, "label": "rollout_eval"},
        ],
    }
    return OmegaConf.create(cfg)


def batch(B=3, short=None):
    T = T_IN + 1
    images = torch.randint(0, 255, (B, T, 2, 3, 16, 16), dtype=torch.uint8)
    step_valid = torch.ones(B, T, dtype=torch.bool)
    if short is not None:
        step_valid[0, short:] = False
    view_valid = torch.tensor([[True, True], [True, False], [True, True]])[:B]
    return {"observation.images": images, "action": torch.randn(B, T_IN, 4),
            "step_valid": step_valid, "view_valid": view_valid,
            "view_id": torch.tensor([[4, 2], [4, 0], [3, 2]])[:B],
            "embodiment_id": torch.tensor([0, 1, 3])[:B]}


def test_model_trains_and_reports_rollout_steps():
    model = GenericModel(algorithm_cfg())
    groups = model.optim_params()
    names = {id(p): n for n, p in model.named_parameters()}
    assert all(not names[id(p)].startswith("encoders.act") for p in groups[0]["params"])
    model.train()
    out = model.loss(batch())
    assert set(out) >= {"loss", "loss/frames_next", "loss/rollout", "loss/rollout/step2",
                        "var/frames/temporal"}
    assert "loss/rollout_eval" not in out             # observed terms skip training
    out["loss"].backward()
    assert model.encoders["act"].weight.grad is not None

    model.eval()
    with torch.no_grad():
        out = model.loss(batch(short=4))
    assert {f"loss/rollout_eval/step{k}" for k in range(1, 5)} <= set(out)
    assert all(math.isfinite(v.item()) for v in out.values())


def test_rollout_feeds_back_its_own_predictions():
    """The eval rollout's first autoregressive pass reads the teacher-forced prediction of
    step 1 in input position 1, where the true latent was."""
    model = GenericModel(algorithm_cfg())
    model.eval()
    b = batch()
    calls = []
    real = model.predictor.forward

    def spy(tokens, *a, **k):
        calls.append(tokens["frames"].clone())
        return real(tokens, *a, **k)

    model.predictor.forward = spy
    with torch.no_grad():
        ctx = model._build_context(b)
    tf = ctx["pred"]["frames_next"].view(3, T_IN, 2, -1)
    # the 4-step eval rollout over prefix 0 writes tf[:, 0] into input step 1
    fed = calls[2].view(3, T_IN, 2, -1)
    torch.testing.assert_close(fed[:, 1], tf[:, 0])


def test_each_real_frame_is_encoded_once():
    """The context window and its shift-by-one target share one encoder pass, which skips
    padded steps and empty camera slots."""
    model = GenericModel(algorithm_cfg())
    model.train()
    seen = []
    model.encoders["pix"].register_forward_hook(lambda m, i, o: seen.append(i[0].shape))
    model.loss(batch(short=4))
    # 4 steps x 2 cams + 7 steps x 1 cam + 7 steps x 2 cams, one frame per clip
    assert seen == [torch.Size([4 * 2 + 7 + 7 * 2, 1, 3, 16, 16])]


def test_shared_encoding_matches_encoding_each_stream():
    model = GenericModel(algorithm_cfg())
    model.eval()
    b = batch(short=4)
    with torch.no_grad():
        shared = model._build_context(b)
        model._frame_local = lambda enc: False
        apart = model._build_context(b)
    for name in ("frames", "frames_next"):
        keep = shared["latent_valid"][name]
        torch.testing.assert_close(shared["latent"][name][keep], apart["latent"][name][keep])
        assert not shared["latent"][name][~keep].any()


def test_sigreg_fork_trains_without_touching_the_targets():
    cfg = algorithm_cfg()
    cfg.losses.append({"type": "sigreg", "streams": ["frames", "frames_next"],
                       "concat": "temporal", "statistic": "per_timestep", "head": "mlp",
                       "proj_hidden": 32, "weight": 0.09})
    model = GenericModel(cfg)
    term = model.loss_terms[-1]
    assert isinstance(term.head[1], torch.nn.BatchNorm1d)
    model.train()
    out = model.loss(batch(short=4))
    assert "loss/sigreg_frames_frames_next_per_timestep_temporal" in out
    out["loss"].backward()
    assert term.head[0].weight.grad is not None
    assert model.encoders["pix"].cls_token.grad is not None


def test_sigreg_never_sees_padded_tokens():
    term = SIGRegLoss(["a"], 1.0, stream_dims={"a": 8}, stream_frames={"a": 5},
                      statistic="per_timestep", head="mlp", proj_hidden=16)
    term.train()
    z = torch.randn(6, 5 * 2, 8)
    valid = torch.ones(6, 5, 2, dtype=torch.bool)
    valid[0, 3:] = False
    valid[2, :, 1] = False
    valid = valid.flatten(1)
    junk = z.clone()
    junk[~valid] = 1e3

    def score(latent):
        torch.manual_seed(0)
        return term({"latent": {"a": latent}, "latent_valid": {"a": valid}})

    torch.testing.assert_close(score(z), score(junk))


# ---- the mixture backend ----------------------------------------------------------------

SIZE = 24


@pytest.mark.parametrize("n,K", [(1, 4), (3, 2), (5, 3), (2, 7)])
def test_delta_resampling_preserves_total_motion(n, K):
    chunk = np.random.default_rng(n * 10 + K).normal(size=(n, 3))
    out = resample(chunk, ["delta"] * 3, K)
    assert out.shape == (K, 3)
    np.testing.assert_allclose(out.sum(0), chunk.sum(0), atol=1e-9)


def test_absolute_resampling_matches_source_at_native_times():
    chunk = np.random.default_rng(1).normal(size=(3, 2))
    out = resample(chunk, ["absolute"] * 2, 6)
    np.testing.assert_allclose(out[::2], chunk)
    np.testing.assert_allclose(out[1], (chunk[0] + chunk[1]) / 2)


def test_discrete_resampling_holds_values():
    chunk = np.array([[0.0], [1.0]])
    assert resample(chunk, ["discrete"], 4)[:, 0].tolist() == [0, 0, 1, 1]
    assert resample(chunk, ["discrete"], 1)[:, 0].tolist() == [0]


def write_dataset(root, fps, lengths, state, cameras):
    """A LeRobot v3.0 dataset with a given (total, S) state array and constant-color video
    whose brightness encodes the global frame index."""
    total = sum(lengths)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    rows = np.arange(total)
    pq.write_table(pa.table({
        # commands: the global row index and its parity, so a chunk names its own rows
        "action": pa.array(np.stack([rows, rows % 2], 1).astype(np.float32).tolist(),
                           pa.list_(pa.float32())),
        "observation.state": pa.array(state.astype(np.float32).tolist(), pa.list_(pa.float32())),
        "index": rows,
    }), root / "data" / "chunk-000" / "file-000.parquet")
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    episodes = {"episode_index": np.arange(len(lengths)), "length": np.array(lengths),
                "dataset_from_index": starts, "dataset_to_index": starts + np.array(lengths)}
    features = {"action": {"dtype": "float32", "shape": [2]},
                "observation.state": {"dtype": "float32", "shape": [state.shape[1]]}}
    for cam in cameras:
        key = f"observation.images.{cam}"
        features[key] = {"dtype": "video", "shape": [SIZE, SIZE, 3]}
        episodes[f"videos/{key}/chunk_index"] = np.zeros(len(lengths), np.int64)
        episodes[f"videos/{key}/file_index"] = np.zeros(len(lengths), np.int64)
        episodes[f"videos/{key}/from_timestamp"] = starts / fps
        episodes[f"videos/{key}/to_timestamp"] = (starts + np.array(lengths)) / fps
        path = root / "videos" / key / "chunk-000" / "file-000.mp4"
        path.parent.mkdir(parents=True)
        frames = np.stack([np.full((SIZE, SIZE, 3), 20 + (7 * i) % 210, np.uint8)
                           for i in range(total)])
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{SIZE}x{SIZE}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-g", "2",
             "-bf", "0", "-crf", "10", "-pix_fmt", "yuv420p", str(path)],
            input=frames.tobytes(), check=True)
    pq.write_table(pa.table(episodes), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    (root / "meta" / "info.json").write_text(json.dumps({
        "codebase_version": "v3.0", "fps": fps, "total_frames": total,
        "total_episodes": len(lengths), "features": features,
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"}))


@pytest.fixture(scope="module")
def mixture(tmp_path_factory):
    pytest.importorskip("torchcodec")
    root = tmp_path_factory.mktemp("mixture")
    lengths = [60, 80, 12, 70]
    t = np.arange(sum(lengths)) / 10.0
    pose = np.stack([t, 2 * t, 0 * t, 0.3 * t, 0 * t, 0 * t, np.sin(t)], 1)  # xyz, euler, grip
    write_dataset(root / "data" / "arm", 10, lengths, pose, ["front", "wrist"])
    joints = np.stack([t * (d + 1) for d in range(4)], 1)
    write_dataset(root / "data" / "slow", 5, [40, 50], joints[:90], ["front"])
    emb = root / "embodiments"
    emb.mkdir()
    (emb / "arm.yaml").write_text(
        "name: arm\nsource: arm\naction:\n  - {from: action}\n"
        "cameras:\n  - {name: front, from: observation.images.front, role: exterior}\n"
        "  - {name: wrist, from: observation.images.wrist, role: wrist, view: wrist}\n"
        "proprio:\n  from: observation.state\n  position: [0, 1, 2]\n  rotation: [3, 4, 5]\n"
        "  gripper: [6]\n")
    (emb / "slow.yaml").write_text(
        "name: slow\nsource: slow\naction:\n  - {from: action}\n"
        "cameras:\n  - {name: front, from: observation.images.front, role: exterior, view: front}\n"
        "proprio:\n  from: observation.state\n  other: [0, 1, 2, 3]\n")
    for name in ("arm", "slow"):
        build_manifest(root / "data", load_embodiment(emb / f"{name}.yaml"), val_fraction=0.25)
    return root, emb


def source_cfg(root, emb, **kw):
    return OmegaConf.create({
        "backend": "mixture", "data_root": str(root / "data"), "embodiments_dir": str(emb),
        "members": ["arm", "slow"], "fps": 5, "pad_size": 16,
        "view_groups": {1: 0.5, 2: 0.5}, "image_size": [12, 16], "seed": 0,
        "val_windows_per_member": 4, "epoch_size": 50,
        "conditioning": {"frames": {"from": "observation.images", "index": "-6..0"},
                         "action": {"from": "action", "index": "-6..0"},
                         "state": {"from": "observation.state", "index": "-6..0"}},
        "predict": {"frames_next": {"from": "observation.images", "index": "-5..1"}},
        **kw})


def RNG():
    return np.random.default_rng(0)


def mixture_source(mixture, split="train", **kw):
    return MixtureSource(source_cfg(*mixture, **kw), split=split)


def test_clips_have_the_contract_shapes(mixture):
    src = build_dataset(source_cfg(*mixture), split="train")
    for i in range(20):
        item = src[i]
        assert item["observation.images"].shape == (8, 2, 3, 12, 16)
        assert item["action"].shape == (7, 16) and item["observation.state"].shape == (7, 16)
        n = int(item["step_valid"].sum())
        assert n >= 4
        assert torch.all(item["observation.images"][n:] == 0)
        if not item["view_valid"][1]:
            assert torch.all(item["observation.images"][:, 1] == 0)
        if int(item["embodiment_id"]) == 1:          # one camera: never two views
            assert not item["view_valid"][1]


def test_state_delta_composes_rotations(mixture):
    proprio = load_embodiment(mixture[1] / "arm.yaml").proprio
    s = np.array([[0, 0, 0, 3.1, 0, 0, 0.0], [1, 2, 3, -3.1, 0, 0, 0.5]], np.float32)
    a = state_delta(s, proprio)
    np.testing.assert_allclose(a[0, :3], [1, 2, 3])
    # 3.1 -> -3.1 about x is a 0.083 rad turn through pi, not -6.2
    np.testing.assert_allclose(a[0, 3], 2 * math.pi - 6.2, atol=1e-5)
    np.testing.assert_allclose(a[0, 6], 0.5)


def test_actions_and_frames_follow_the_stride(mixture):
    src = mixture_source(mixture, normalize_per_embodiment=False)
    arm = src.members[0]
    assert arm.stride == 2
    (frame_idx, _, _), _, _ = src._rows(arm, 1, 3, RNG())
    np.testing.assert_array_equal(frame_idx, 3 + 2 * np.arange(8))
    item = src._item(arm, 1, 3, [0, 1], RNG())
    row = int(arm.source.first_row[1])
    shown = item["observation.images"][:, 0].float().mean((1, 2, 3)).numpy()
    np.testing.assert_allclose(shown, 20 + (7 * (row + frame_idx)) % 210, atol=3)
    # x moves 0.1 per native frame, so 0.2 per step; the delta of step t ends at state t + 1
    np.testing.assert_allclose(item["action"][:, 0].numpy(), 0.2, atol=1e-5)
    np.testing.assert_allclose(item["observation.state"][1, 0] - item["observation.state"][0, 0],
                               item["action"][0, 0], atol=1e-5)
    assert item["view_id"].tolist() == [4, 2]
    assert item["camera_uid"].tolist() == [0, 1]


def test_held_out_clips_are_fixed_and_disjoint(mixture):
    val = mixture_source(mixture, split="val")
    train = mixture_source(mixture)
    assert len(val) == 8
    a, b = val[3], val[3]
    torch.testing.assert_close(a["observation.images"], b["observation.images"])
    for tm, vm in zip(train.members, val.members):
        assert not set(tm.episodes) & set(vm.episodes)


def test_fields_need_no_shared_origin_and_unknown_ones_are_refused(mixture):
    cfg = source_cfg(*mixture, normalize_per_embodiment=False)
    cfg.conditioning.action.index = "-5,-2,0"
    src = MixtureSource(cfg, split="train")
    item = src._item(src.members[0], 1, 3, [0], RNG())
    assert item["action"].shape == (3, 16) and item["step_valid"].shape == (8,)
    # rows -5, -2, 0 of a window starting at row -6: 2 frames a step apart from frame 3
    np.testing.assert_allclose(item["action"][:, 0].numpy(), 0.2, atol=1e-5)
    cfg.conditioning.action["from"] = "observation.depth"
    with pytest.raises(ValueError, match="serves no field"):
        MixtureSource(cfg, split="train")


@pytest.mark.skipif(not (pathlib.Path(__file__).resolve().parents[1] / "external/levjepa/module.py").exists(),
                    reason="external/levjepa submodule not initialised")
def test_unfrozen_levjepa_checkpoints_its_blocks():
    enc = build_encoder({"type": "levjepa", "arch": "vit_tiny", "crop_size": [32, 48],
                         "repeat": 1, "attn_mode": "full", "frozen": False})
    frames = torch.randint(0, 255, (2, 3, 3, 32, 48), dtype=torch.uint8)
    enc.train()
    ref = enc(frames)
    ref.sum().backward()
    grads = [p.grad.clone() for p in enc.parameters() if p.grad is not None]
    enc.zero_grad()
    enc.gradient_checkpointing = True
    out = enc(frames)
    out.sum().backward()
    assert out.shape == (2, 3, 192)
    torch.testing.assert_close(out, ref)
    for g, p in zip(grads, [p for p in enc.parameters() if p.grad is not None]):
        torch.testing.assert_close(p.grad, g, rtol=1e-4, atol=1e-5)


def test_actions_and_states_are_normalized_per_embodiment(mixture):
    raw = mixture_source(mixture, normalize_per_embodiment=False)
    src = mixture_source(mixture)
    for m_raw, m in zip(raw.members, src.members):
        a = raw._item(m_raw, 1, 0, [0], RNG())
        b = src._item(m, 1, 0, [0], RNG())
        stats = src.stats["mixture"]["embodiments"][m.embodiment.name]
        n = int(b["step_valid"].sum())
        for field, key in (("action", "action"), ("observation.state", "state")):
            mid = torch.tensor(stats[key]["mid"])
            half = torch.tensor(stats[key]["half"])
            S = len(mid)
            want = ((a[field][:n, :S] - mid) / half).clamp(-5, 5)
            torch.testing.assert_close(b[field][:n, :S], want, atol=1e-5, rtol=1e-5)
            assert torch.all(b[field][:, S:] == 0)
    # arm: x moves 0.1 a frame, so every 2-frame delta is 0.2 -- no spread, only centred
    arm = src.stats["mixture"]["embodiments"]["arm"]
    assert arm["action"]["half"][0] == 1.0 and abs(arm["action"]["mid"][0] - 0.2) < 1e-5


def test_time_clock_shows_the_nearest_frame(mixture):
    stride = mixture_source(mixture, fps=4, normalize_per_embodiment=False)
    time = mixture_source(mixture, fps=4, clock="time", normalize_per_embodiment=False)
    assert stride.members[0].stride == 3                       # 10 fps at 4 Hz
    (frame_idx, _, _), _, _ = stride._rows(stride.members[0], 1, 0, RNG())
    np.testing.assert_array_equal(frame_idx, 3 * np.arange(8))
    (frame_idx, nexts, _), _, _ = time._rows(time.members[0], 1, 0, RNG())
    np.testing.assert_array_equal(frame_idx, np.round(np.arange(8) * 2.5))
    np.testing.assert_array_equal(nexts, np.round(np.arange(1, 9) * 2.5))


def test_commanded_actions_are_native_chunks(mixture):
    src = mixture_source(mixture, actions="commanded", normalize_per_embodiment=False)
    arm = src.members[0]
    assert arm.substeps == 2 and arm.action_width == 4         # K = 10 / 5, D = 2
    item = src._item(arm, 1, 3, [0], RNG())
    row = int(arm.source.first_row[1])
    frames = 3 + 2 * np.arange(7)
    a = item["action"][:, :4].view(7, 2, 2).numpy()
    np.testing.assert_allclose(a[:, 0, 0], row + frames)       # the shown frame's command
    np.testing.assert_allclose(a[:, 1, 0], row + frames + 1)   # and the one after it
    np.testing.assert_allclose(a[:, :, 1], (row + frames[:, None] + [0, 1]) % 2)
    assert torch.all(item["action"][:, 4:] == 0)

    timed = mixture_source(mixture, fps=4, clock="time", actions="commanded",
                           normalize_per_embodiment=False)
    arm = timed.members[0]
    assert arm.substeps == 2                                   # round(2.5)
    item = timed._item(arm, 1, 0, [0], RNG())
    row = int(arm.source.first_row[1])
    # step 0 spans frames 0..1 (2 commands, kept), step 1 frames 2..4 (3, resampled to 2)
    a = item["action"][:, :4].view(7, 2, 2).numpy()
    np.testing.assert_allclose(a[0, :, 0], [row, row + 1])
    np.testing.assert_allclose(a[1, :, 0], [row + 2, row + 3.5])


def test_camera_roles_choose_each_groups_pool(mixture):
    src = mixture_source(mixture, camera_roles={1: ["wrist"]})
    assert src.num_cameras == 3
    for i in range(30):
        item = src[i]
        if not item["view_valid"][1]:                          # one-view clip: arm's wrist
            assert int(item["embodiment_id"]) == 0 and item["view_id"].tolist()[0] == 2
            assert item["camera_uid"].tolist()[0] == 1
        if int(item["embodiment_id"]) == 1:
            assert item["camera_uid"].tolist()[0] == 2
    with pytest.raises(ValueError, match="no member has 2 cameras"):
        mixture_source(mixture, camera_roles={"default": ["exterior"]})


def test_camera_instance_separates_cameras_sharing_a_view():
    conditioning, predict, model = spec()
    model["camera"] = {**model["camera"], "instance": {"field": "camera_uid", "num": 8}}
    trunk = TransformerTrunk(conditioning, predict, **model).eval()
    assert torch.all(trunk.camera_instance_embed.weight == 0)
    with torch.no_grad():
        trunk.camera_instance_embed.weight.normal_()
    tokens, meta = trunk_inputs()
    meta = {**meta, "camera_uid": torch.tensor([[0, 1], [0, 1], [2, 3]])}
    out = trunk(tokens, meta=meta)["frames_next"]
    other = {**meta, "camera_uid": torch.tensor([[4, 1], [0, 1], [2, 3]])}  # same view id
    out2 = trunk(tokens, meta=other)["frames_next"]
    assert not torch.allclose(out[0], out2[0])
    torch.testing.assert_close(out[1:], out2[1:])


def test_copy_baseline_is_logged_beside_the_losses():
    model = GenericModel(algorithm_cfg()).eval()
    b = batch()
    with torch.no_grad():
        out = model.loss(b)
    assert {"loss/frames_next/copy", "loss/rollout_eval/copy",
            "loss/rollout_eval/copy/step1", "loss/rollout_eval/copy/step4"} <= set(out)
    # the baseline reads only the encoder: a different predictor moves the loss, not it
    with torch.no_grad():
        for p in model.predictor.parameters():
            p.add_(torch.randn_like(p))
        again = model.loss(b)
    assert not torch.isclose(again["loss/frames_next"], out["loss/frames_next"])
    for key in ("loss/frames_next/copy", "loss/rollout_eval/copy/step3"):
        torch.testing.assert_close(again[key], out[key])


def test_lr_scale_gives_matching_parameters_their_own_group():
    cfg = algorithm_cfg()
    cfg.optim_groups.lr_scale = {"encoders.pix.*": 0.1}
    model = GenericModel(cfg)
    groups = model.optim_params(lr=1e-3)
    names = {id(p): n for n, p in model.named_parameters()}
    for g in groups:
        pix = {names[id(p)].startswith("encoders.pix.") for p in g["params"]}
        assert len(pix) == 1
        assert g.get("lr", 1e-3) == pytest.approx(1e-4 if pix == {True} else 1e-3)
    assert sum(len(g["params"]) for g in groups) == sum(
        1 for p in model.parameters() if p.requires_grad)
    cfg.optim_groups.lr_scale = {"encoders.nope.*": 0.1}
    with pytest.raises(ValueError, match="match no parameter"):
        GenericModel(cfg).optim_params(lr=1e-3)


def test_mixture_scales_travel_with_the_checkpoint(mixture, tmp_path):
    src = build_dataset(source_cfg(*mixture), split="train")
    stats = src.stats
    model = torch.nn.Linear(2, 2)
    model.norm_stats = stats
    opt = torch.optim.AdamW(model.parameters())
    save_checkpoint(model, opt, tmp_path, 1)
    restored = torch.nn.Linear(2, 2)
    load_checkpoint(restored, torch.optim.AdamW(restored.parameters()), tmp_path / "model.pt")
    assert restored.norm_stats == stats
    assert Normalizer(restored.norm_stats).stats == {}          # not a batch key

    # handed back, the stored scales win over what the data on disk would give
    doctored = json.loads(json.dumps(stats))
    doctored["mixture"]["embodiments"]["arm"]["state"]["half"] = [
        2 * h for h in doctored["mixture"]["embodiments"]["arm"]["state"]["half"]]
    val = build_dataset(source_cfg(*mixture), split="val", norm_stats_override=doctored)
    fresh = build_dataset(source_cfg(*mixture), split="val")
    a = val._item(val.members[0], 1, 0, [0], RNG())
    b = fresh._item(fresh.members[0], 1, 0, [0], RNG())
    n = int(a["step_valid"].sum())
    torch.testing.assert_close(a["observation.state"][:n, :7] * 2, b["observation.state"][:n, :7],
                               atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError, match="actions=proprio_delta"):
        build_dataset(source_cfg(*mixture, actions="commanded"), split="val",
                      norm_stats_override=stats)
    with pytest.raises(ValueError, match="no entry for members"):
        cfg = source_cfg(*mixture)
        build_dataset(cfg, split="val", norm_stats_override={"mixture": {
            **stats["mixture"], "embodiments": {"arm": stats["mixture"]["embodiments"]["arm"]}}})


# ---- the mixture as goal-conditioned data ------------------------------------------------

def brightness(images):
    return images.float().mean(tuple(range(1, images.dim()))).numpy()


def shown(member, episode, frame):
    """The brightness write_dataset gives a member's episode frame."""
    return 20 + (7 * (int(member.source.first_row[episode]) + int(frame))) % 210


def goal_cfg(root, emb, **kw):
    return OmegaConf.create({
        "backend": "mixture", "data_root": str(root / "data"), "embodiments_dir": str(emb),
        "members": ["arm", "slow"], "fps": 5, "pad_size": None, "image_size": [12, 16],
        "random_resized_crop": None, "anchors": "every", "boundary": "clamp", "seed": 0,
        "val_windows_per_member": 4, "epoch_size": 50,
        "samples": {"goal": {"type": "hindsight", "current": 0.2, "future": 0.5, "random": 0.3},
                    "waypoint": {"type": "between", "start": 0, "end": "goal"}},
        "conditioning": {
            "state": {"from": "observation.images.front", "index": "0"},
            "proprio": {"from": "observation.state", "index": "0"},
            "goal": {"from": "observation.images.front", "index": "@goal"},
            "waypoint": {"from": "observation.images.front", "index": "@waypoint"}},
        **kw})


def test_hindsight_goals_and_waypoints_are_rows_of_the_step_clock(mixture):
    src = MixtureSource(goal_cfg(*mixture), split="train")
    assert set(src.fields) == {"observation.images.front", "observation.state"}
    assert all(m.action_width == 0 and m.commanded is None for m in src.members)
    assert "view_id" not in src.provided_modalities
    kinds = set()
    for i in range(60):
        rng = np.random.default_rng(i)
        member, episode, start, cams = src._draw(rng)
        item = src._item(member, episode, start, cams, rng)
        img = item["observation.images.front"]
        assert img.shape == (3, 3, 12, 16)                      # row 0, @goal, @waypoint
        assert item["observation.state"].shape == (1, 7)        # padded to the widest member
        assert item["step_valid"].tolist() == [True]
        length = int(member.source.lengths[episode])
        assert 0 <= start < length                              # every frame is an anchor
        b = brightness(img)
        np.testing.assert_allclose(b[0], shown(member, episode, start), atol=3)
        g, w = int(item["sample.goal"]), int(item["sample.waypoint"])
        if g == OTHER:
            kinds.add("other")
            assert w == 0
            continue
        kinds.add("same")
        goal = start + int(member.reach(g))
        assert goal <= length - 1 and 0 <= w <= g
        np.testing.assert_allclose(b[1], shown(member, episode, goal), atol=3)
        np.testing.assert_allclose(b[2], shown(member, episode, start + int(member.reach(w))),
                                   atol=3)
    assert kinds == {"same", "other"}


def test_clamped_rows_repeat_the_last_frame(mixture):
    cfg = goal_cfg(*mixture, samples=None)
    cfg.conditioning = {"later": {"from": "observation.images.front", "index": "0..2"}}
    src = MixtureSource(cfg, split="train")
    arm = src.members[0]
    item = src._item(arm, 1, 77, [], RNG())                     # 3 frames before the end
    assert item["step_valid"].tolist() == [True, True, False]
    np.testing.assert_allclose(brightness(item["observation.images.front"]),
                               [shown(arm, 1, 77), shown(arm, 1, 79), shown(arm, 1, 79)], atol=3)
    padded = MixtureSource(goal_cfg(*mixture, samples=None, boundary="pad",
                                    conditioning=cfg.conditioning), split="train")
    item = padded._item(padded.members[0], 1, 77, [], RNG())
    assert torch.all(item["observation.images.front"][2] == 0)


def test_a_camera_field_needs_that_camera_in_every_member(mixture):
    cfg = goal_cfg(*mixture)
    cfg.conditioning.state["from"] = "observation.images.wrist"
    with pytest.raises(ValueError, match=r"\['slow'\] have no camera"):
        MixtureSource(cfg, split="train")
    cfg.members = ["arm"]
    cfg.conditioning.goal["from"] = "observation.images.wrist"
    cfg.conditioning.waypoint["from"] = "observation.images.wrist"
    assert MixtureSource(cfg, split="train").cam_of["observation.images.wrist"] == [1]


def test_a_member_anywhere_on_disk_gets_its_manifest_built(mixture, tmp_path):
    root, emb = mixture
    t = np.arange(90) / 10.0
    write_dataset(tmp_path / "far", 10, [30, 30, 30],
                  np.stack([t, t, t, t, t, t, t], 1), ["top"])
    own = tmp_path / "emb"
    own.mkdir()
    (own / "far.yaml").write_text(
        f"name: far\nsource: {tmp_path / 'far'}\naction:\n  - {{from: action}}\n"
        "cameras:\n  - {name: top, from: observation.images.top, role: front}\n"
        "proprio:\n  from: observation.state\n  other: [0, 1, 2, 3, 4, 5, 6]\n")
    cfg = goal_cfg(root, emb, embodiments_dir=[str(own), str(emb)], members=["far", "arm"],
                   manifests="strict")
    for entry in cfg.conditioning.values():
        entry["from"] = entry["from"].replace("images.front", "images.cam")
    cfg.conditioning.proprio["from"] = "observation.state"
    with pytest.raises(FileNotFoundError, match="is missing"):
        MixtureSource(cfg, split="train")
    cfg.manifests = "build"
    with pytest.raises(ValueError, match=r"\['far', 'arm'\] have no camera"):
        MixtureSource(cfg, split="train")
    assert (tmp_path / "far" / "manifests" / "far.json").exists()
    (own / "far.yaml").write_text((own / "far.yaml").read_text().replace("role: front",
                                                                          "role: exterior"))
    for entry in cfg.conditioning.values():
        entry["from"] = entry["from"].replace("images.cam", "images.exterior")
    src = MixtureSource(cfg, split="train")                     # stale: rebuilt
    assert src.cam_of["observation.images.exterior"] == [0, 0]
    item = src[0]
    assert item["observation.images.exterior"].shape == (3, 3, 12, 16)


def test_all_cameras_fill_the_stack_under_their_masks(mixture):
    cfg = goal_cfg(*mixture, camera_draw="all", max_views=3,
                   view_masks={"view_valid": {"drop": 0.5},
                               "goal_view_valid": {"roles": ["exterior"]}})
    cfg.conditioning = {"scene": {"from": "observation.images", "index": "0"},
                        "goal": {"from": "observation.images", "index": "@goal"}}
    src = MixtureSource(cfg, split="train")
    assert {"view_valid", "goal_view_valid", "view_id"} <= src.provided_modalities
    orders = set()
    for i in range(40):
        rng = np.random.default_rng(i)
        member, episode, start, cams = src._draw(rng)
        item = src._item(member, episode, start, cams, rng, augment=True)
        n = len(member.cameras)
        assert sorted(cams) == list(range(n))                   # every camera, some order
        orders.add((member.emb_id, tuple(cams)))
        img = item["observation.images"]
        assert img.shape == (2, 3, 3, 12, 16)                  # anchor, @goal; 3 slots
        assert torch.all(img[:, n:] == 0)
        view = item["view_valid"]
        assert 1 <= int(view.sum()) <= n and not view[n:].any()
        roles = [member.cameras[c].role for c in cams]
        assert item["goal_view_valid"].tolist() == [r == "exterior" for r in roles] + [False] * (3 - n)
        assert item["view_id"][:n].tolist() == [member.cameras[c].view_id for c in cams]
    assert {(0, (0, 1)), (0, (1, 0))} <= orders
    held = MixtureSource(cfg, split="val")
    for i in range(len(held)):
        item = held[i]
        n = len(held.members[int(item["embodiment_id"])].cameras)
        assert int(item["view_valid"].sum()) == n               # no dropout when held out


def test_episode_reuse_draws_k_samples_from_each_episode(mixture):
    cfg = goal_cfg(*mixture, episode_reuse=4)
    src = MixtureSource(cfg, split="train")
    picks = []
    for i in range(12):
        src[i]
        member, episode, _ = src._reuse
        picks.append((member.emb_id, episode))
    for k in range(0, 12, 4):
        assert len(set(picks[k:k + 4])) == 1
    held = MixtureSource(goal_cfg(*mixture, episode_reuse=4), split="val")
    held[0]
    assert held._reuse is None                                  # held out: never reused
    with pytest.raises(ValueError, match="episode_reuse"):
        MixtureSource(goal_cfg(*mixture, episode_reuse=0), split="train")


def four_cameras():
    from types import SimpleNamespace

    from thesis.datasets.mixture.embodiment import Camera
    cams = [Camera("left", "a", "primary", "left"), Camera("right", "b", "exterior", "right"),
            Camera("top", "c", "exterior", "top"), Camera("wrist", "d", "wrist", "wrist")]
    return SimpleNamespace(cameras=cams, embodiment=SimpleNamespace(name="four"))


def kept_counts(spec, n=2000, always=None):
    member = four_cameras()
    m = MixtureSource._mask_spec("m", spec)
    rng = np.random.default_rng(0)
    counts = np.zeros(5, int)
    for _ in range(n):
        kept = MixtureSource._drop_views(member, [0, 1, 2, 3], [0, 1, 2, 3], m, rng)
        counts[len(kept)] += 1
        if always is not None:
            assert always in kept
    return counts / n


def test_camera_dropout_is_configurable():
    uniform = kept_counts({"count": "uniform"})
    assert uniform[0] == 0 and np.all(np.abs(uniform[1:] - 0.25) < 0.04)   # 1..4 equally
    bernoulli = kept_counts({"drop": 0.5})
    assert bernoulli[0] == 0 and bernoulli[4] < 0.1 and bernoulli[1] > 0.25
    bounded = kept_counts({"count": "uniform", "min": 2, "max": 3})
    assert bounded[[0, 1, 4]].sum() == 0 and abs(bounded[2] - 0.5) < 0.05
    kept_counts({"drop": 0.9, "always": ["primary"]}, always=0)  # the primary camera stays
    with pytest.raises(ValueError, match="unknown keys"):
        MixtureSource._mask_spec("m", {"p": 0.5})
    with pytest.raises(ValueError, match="min <= max"):
        MixtureSource._mask_spec("m", {"min": 3, "max": 2})


def test_held_out_masks_drop_only_when_asked(mixture):
    cfg = goal_cfg(*mixture, camera_draw="all", max_views=3, members=["arm"],
                   view_masks={"view_valid": {"count": "uniform", "max": 1},
                               "goal_view_valid": {"count": "uniform", "max": 1,
                                                   "held_out": True}})
    cfg.conditioning = {"scene": {"from": "observation.images", "index": "0"}}
    held = MixtureSource(cfg, split="val")
    for i in range(len(held)):
        item = held[i]
        assert int(item["view_valid"].sum()) == 2 and int(item["goal_view_valid"].sum()) == 1
