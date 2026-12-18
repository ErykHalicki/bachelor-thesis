"""A causal trunk over direct multi-camera streams: step-causal attention and its window,
empty camera slots, embodiment and camera ids, and a model on top of it whose context
window and shifted target share one encoder pass and whose rollout feeds itself."""

import math

import pytest
import torch
from omegaconf import OmegaConf

from thesis.algorithms.generic_model import GenericModel, TransformerTrunk

FPS = 5.0
T_IN = 6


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
    model = dict(model_dim=16, depth=2, num_heads=2, qk_norm="rmsnorm",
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


def test_plain_trunk_is_step_causal():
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


def test_scaled_init_rescales_residual_outputs():
    trunk = TransformerTrunk(*spec()[:2], **spec()[2])
    std = [blk.mlp[-1].weight.std().item() for blk in trunk.blocks]
    assert std[1] < std[0]
    assert torch.all(trunk.embodiment_embed.weight == 0)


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
