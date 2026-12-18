import pathlib

import pytest
import torch
from omegaconf import OmegaConf

from thesis.algorithms import build_algorithm
from thesis.algorithms.encoders import build_encoder, resolve_chains

ROPE = {"time": {"share": 0.4, "period": "auto"},
        "seq": {"share": 0.2, "period": "auto"},
        "height": {"share": 0.2, "min_period": 4.0, "max_period": 64.0},
        "width": {"share": 0.2, "min_period": 4.0, "max_period": 64.0}}


def test_resolve_chains_orders_root_first():
    chains = resolve_chains({"a": {}, "b": {"input": "a"}, "c": {"input": "b"}})
    assert chains == {"a": ["a"], "b": ["a", "b"], "c": ["a", "b", "c"]}


@pytest.mark.parametrize("specs,match", [
    ({"a": {"input": "b"}, "b": {"input": "a"}}, "no raw input"),
    ({"a": {"input": "a"}}, "no raw input"),
    ({"a": {"input": "ghost"}}, "unknown encoder"),
])
def test_resolve_chains_rejects_bad_graphs(specs, match):
    with pytest.raises(ValueError, match=match):
        resolve_chains(specs)


@pytest.mark.parametrize("frozen", [True, False])
def test_frozen_flag_sets_grads_and_train_mode(frozen):
    spec = {"type": "mlp", "depth": 0, "in_dim": 8, "out_dim": 4, **({"frozen": True} if frozen else {})}
    enc = build_encoder(spec)
    assert all(p.requires_grad != frozen for p in enc.parameters())
    enc.train(True)
    assert enc.training != frozen


def make_pool(**overrides):
    return build_encoder({"type": "attentive_pool", "in_dim": 8, "out_dim": 16,
                          "tokens_per_step": 9, "num_heads": 4, **overrides})


@pytest.mark.parametrize("overrides,steps", [({}, 4), ({"num_queries": 4}, 16)])
def test_pool_emits_num_queries_tokens_per_step(overrides, steps):
    assert make_pool(**overrides)(torch.randn(2, 4 * 9, 8)).shape == (2, steps, 16)


def test_pool_rejects_token_count_that_is_not_whole_steps():
    with pytest.raises(ValueError, match="tokens_per_step"):
        make_pool()(torch.randn(2, 20, 8))


def test_pool_keeps_steps_independent():
    """A query pools one step, so scrambling one step must leave the others bit-identical:
    this is what lets a per_timestep sigreg term treat each step as its own sample bag.
    """
    enc = make_pool().eval()
    x = torch.randn(2, 4 * 9, 8)
    with torch.no_grad():
        base = enc(x)
        x[:, 9:18] = torch.randn(2, 9, 8)
        after = enc(x)
    assert not torch.allclose(base[:, 1], after[:, 1])
    assert torch.equal(base[:, [0, 2, 3]], after[:, [0, 2, 3]])


def test_pool_projects_into_the_trunk_width_without_a_linear_head():
    enc = build_encoder({"type": "attentive_pool", "in_dim": 1024, "out_dim": 256,
                         "tokens_per_step": 4})
    assert enc(torch.randn(2, 8, 1024)).shape == (2, 2, 256)


def test_pool_defaults_trainable_and_consumes_one_raw_row_per_step():
    enc = make_pool()
    assert not enc.frozen and all(p.requires_grad for p in enc.parameters())
    assert enc.raw_steps_per_index == 1


def make_resnet(**overrides):
    spec = {"type": "resnet", "variant": "resnet18", **overrides}
    try:
        return build_encoder(spec)
    except ImportError as err:
        pytest.skip(str(err))


@pytest.mark.parametrize("overrides,tokens", [({}, 27), ({"pooling": "avg", "img_size": 64}, 3)])
def test_resnet_tokens_per_clip(overrides, tokens):
    frames = (torch.rand(2, 3, 3, 96, 96) * 255).to(torch.uint8)
    assert make_resnet(**overrides)(frames).shape == (2, tokens, 512)


def test_resnet_defaults_trainable_and_chains():
    enc = make_resnet()
    assert not enc.frozen and all(p.requires_grad for p in enc.parameters())
    chains = resolve_chains({"cnn": {"input": None}, "head": {"input": "cnn"}})
    assert chains["head"] == ["cnn", "head"]


def assert_same_backbone(src, dst):
    for (ka, va), (kb, vb) in zip(
        src.backbone.state_dict().items(), dst.backbone.state_dict().items(), strict=True
    ):
        assert ka == kb and torch.equal(va, vb)


def make_vjepa(**overrides):
    spec = {"type": "vjepa2", "arch": "vit_tiny", "crop_size": 32, **overrides}
    try:
        return build_encoder(spec)
    except ImportError as err:
        pytest.skip(str(err))


def test_vjepa_image_mode_one_latent_step_per_frame():
    enc = make_vjepa()
    assert enc.frozen and enc.raw_steps_per_index == 1
    frames = (torch.rand(2, 2, 3, 48, 64) * 255).to(torch.uint8)
    assert enc(frames).shape == (2, 8, 192)


def test_vjepa_tubelet_mode_pairs_raw_frames():
    enc = make_vjepa(frames_per_step=2)
    assert enc.raw_steps_per_index == 2
    frames = (torch.rand(2, 4, 3, 32, 32) * 255).to(torch.uint8)
    assert enc(frames).shape == (2, 8, 192)


def test_vjepa_checkpoint_roundtrip(tmp_path):
    src = make_vjepa()
    path = tmp_path / "vjepa21.pt"
    state = {f"module.{k}": v for k, v in src.backbone.state_dict().items()}
    torch.save({"ema_encoder": state}, path)
    assert_same_backbone(src, make_vjepa(checkpoint=str(path)))


def make_levjepa(**overrides):
    spec = {"type": "levjepa", "arch": "vit_tiny", "crop_size": 32, "repeat": 2, **overrides}
    try:
        return build_encoder(spec)
    except ImportError as err:
        pytest.skip(str(err))


def test_levjepa_cls_one_vector_per_frame():
    enc = make_levjepa()
    assert enc.frozen and enc.raw_steps_per_index == 1
    frames = (torch.rand(2, 3, 3, 48, 64) * 255).to(torch.uint8)
    assert enc(frames).shape == (2, 3, 192)


def test_levjepa_cls_needs_per_frame():
    make_levjepa()
    with pytest.raises(ValueError, match="per_frame"):
        build_encoder({"type": "levjepa", "arch": "vit_tiny", "crop_size": 32,
                       "per_frame": False})


def test_levjepa_grid_per_frame_and_clip_shapes():
    frames = (torch.rand(2, 3, 3, 32, 48) * 255).to(torch.uint8)
    for per_frame in (True, False):
        enc = make_levjepa(pooling="grid", per_frame=per_frame, crop_size=[32, 48])
        assert enc(frames).shape == (2, 3 * 2 * 3, 192)


def test_levjepa_per_frame_matches_encoding_each_frame_alone():
    enc = make_levjepa()
    frames = (torch.rand(2, 3, 3, 32, 32) * 255).to(torch.uint8)
    with torch.no_grad():
        out = enc(frames)
        alone = torch.cat([enc(frames[:, t:t + 1]) for t in range(3)], dim=1)
    assert torch.allclose(out, alone, atol=1e-5)


def test_levjepa_clip_grid_is_causal_across_steps():
    """Under block-causal attention a step's tokens must not see later steps."""
    enc = make_levjepa(pooling="grid", per_frame=False)
    frames = (torch.rand(1, 3, 3, 32, 32) * 255).to(torch.uint8)
    with torch.no_grad():
        base = enc(frames)
        frames[:, 2] = (torch.rand(1, 3, 32, 32) * 255).to(torch.uint8)
        after = enc(frames)
    assert torch.allclose(base[:, :8], after[:, :8], atol=1e-5)
    assert not torch.allclose(base[:, 8:], after[:, 8:])


def test_levjepa_checkpoint_roundtrip_hf_and_training_formats(tmp_path):
    from safetensors.torch import save_file

    src = make_levjepa()
    encoder_state = {f"encoder.{k}": v.contiguous() for k, v in src.backbone.state_dict().items()}
    save_file(encoder_state, str(tmp_path / "hf.safetensors"))
    projector = {"projector.0.weight": torch.zeros(1)}
    torch.save({"state_dict": projector, "state_dict_ema": {**encoder_state, **projector}},
               tmp_path / "train.ckpt")
    for name in ("hf.safetensors", "train.ckpt"):
        assert_same_backbone(src, make_levjepa(checkpoint=str(tmp_path / name)))


VJEPA_FAMILY = pytest.mark.parametrize(
    "make,kind,shape",
    [(make_vjepa, "vjepa2", (2, 4, 192)), (make_levjepa, "levjepa", (2, 1, 192))],
    ids=["vjepa2", "levjepa"],
)


@VJEPA_FAMILY
def test_rejects_unknown_arch(make, kind, shape):
    make()
    with pytest.raises(ValueError, match=f"unknown {kind} arch"):
        build_encoder({"type": kind, "arch": "vit_bogus", "crop_size": 32})


@VJEPA_FAMILY
def test_accepts_single_image(make, kind, shape):
    assert make()((torch.rand(2, 3, 32, 32) * 255).to(torch.uint8)).shape == shape


@VJEPA_FAMILY
def test_pretrained_alias_needs_published_weights(make, kind, shape):
    enc = make()
    # tiny has no published 2.1 release; the error must name the archs that do
    with pytest.raises(ValueError, match="vit_large"):
        enc._resolve_checkpoint("pretrained", "vit_tiny")
    assert enc._resolve_checkpoint("/some/local.pt", "vit_tiny") == "/some/local.pt"


def test_mlp_gelu_is_the_levjepa_projector():
    try:
        from thesis.algorithms.encoders import _levjepa_module

        Projector = _levjepa_module().Projector
    except ImportError as err:
        pytest.skip(str(err))
    ref = Projector(input_dim=32, hidden_dim=64, output_dim=16)
    enc = build_encoder({"type": "mlp", "in_dim": 32, "hidden_dim": 64, "out_dim": 16,
                         "norm": "batch", "activation": "gelu"})
    enc.net.load_state_dict(ref.net.state_dict(), strict=True)
    x = torch.randn(8, 3, 32)
    for mode in (True, False):
        ref.train(mode)
        enc.train(mode)
        assert torch.allclose(enc(x), ref(x), atol=1e-6)


def test_mlp_rejects_unknown_activation():
    with pytest.raises(ValueError, match="activation"):
        build_encoder({"type": "mlp", "in_dim": 4, "out_dim": 4, "activation": "relu6"})


def chain_cfg():
    return OmegaConf.create({
        "name": "generic_model",
        "model": {"rope": ROPE, "model_dim": 64, "depth": 1, "num_heads": 4, "mlp_ratio": 2.0},
        "num_flow_steps": 2,
        "encoders": {
            "vjepa": {"type": "vjepa2", "arch": "vit_tiny", "crop_size": 32, "frozen": True},
            "head": {"type": "mlp", "depth": 0, "input": "vjepa", "in_dim": 192, "out_dim": 32},
        },
        "conditioning": {
            "pixel_context": {
                "from": "observation.images.pixels", "encoder": "head",
                "dim": 32, "index": "-1..0", "fps": 10, "grid": [2, 2],
            },
        },
        "predict": {
            "action": {"from": "action", "type": "flow", "dim": 2, "index": "0..3", "fps": 10},
        },
        "losses": [
            {"type": "flow", "stream": "action", "weight": 1.0},
            {"type": "sigreg", "streams": ["pixel_context"], "weight": 0.1, "proj_dim": 8},
        ],
    })


def chain_algo(cfg=None):
    try:
        return build_algorithm(cfg if cfg is not None else chain_cfg())
    except ImportError as err:
        pytest.skip(str(err))


def make_chain_batch(b=4):
    torch.manual_seed(0)
    return {
        "observation.images.pixels": (torch.rand(b, 2, 3, 32, 32) * 255).to(torch.uint8),
        "action": torch.randn(b, 4, 2),
    }


def test_chain_trains_head_but_not_backbone():
    algo = chain_algo()
    out = algo.loss(make_chain_batch())
    assert any(k.startswith("loss/sigreg") for k in out)
    out["loss"].backward()

    head = algo.encoders["head"]
    assert head.net[-1].weight.grad is not None and head.net[-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in algo.encoders["vjepa"].parameters())

    summary = algo.summary()
    assert summary["params/trainable"] < summary["params/total"]


def test_chain_predict_returns_action_chunk():
    algo = chain_algo()
    obs = {"observation.images.pixels": (torch.rand(3, 2, 3, 32, 32) * 255).to(torch.uint8)}
    out = algo.predict(obs)
    assert out["action"].shape == (3, 4, 2)


def test_chain_cycle_in_config_raises():
    cfg = chain_cfg()
    cfg.encoders.vjepa["input"] = "head"
    with pytest.raises(ValueError, match="no raw input"):
        chain_algo(cfg)


def test_batch_norm_encoder_pins_unit_scale_over_every_axis():
    enc = build_encoder(OmegaConf.create({"type": "norm", "kind": "batch", "dim": 6}))
    assert not any(p.requires_grad for p in enc.parameters())
    x = 0.2 * torch.randn(16, 3, 6) + 5.0
    y = enc(x)
    assert y.shape == x.shape
    flat = y.reshape(-1, 6)
    assert torch.allclose(flat.mean(0), torch.zeros(6), atol=1e-4)
    assert torch.allclose(flat.std(0, unbiased=False), torch.ones(6), atol=1e-3)
    enc.eval()
    assert not torch.allclose(enc(x), y)   # eval reads the running statistics instead


def test_batch_norm_encoder_affine_is_opt_in():
    enc = build_encoder(OmegaConf.create({"type": "norm", "kind": "batch", "dim": 4, "affine": True}))
    assert sum(p.numel() for p in enc.parameters() if p.requires_grad) == 8


def test_batch_norm_encoder_takes_a_single_row_in_training():
    """The auto-batch probe runs batch 1, and a future stream is one latent per sample."""
    enc = build_encoder(OmegaConf.create({"type": "norm", "kind": "batch", "dim": 5}))
    enc.train()
    before = enc.norm.running_mean.clone()
    y = enc(torch.randn(1, 1, 5))
    assert y.shape == (1, 1, 5) and torch.isfinite(y).all()
    assert torch.equal(enc.norm.running_mean, before)


def make_unshuffle(**overrides):
    return build_encoder({"type": "pixel_unshuffle", "in_dim": 2, "grid": [6, 8],
                          "block": [3, 4], **overrides})


def test_pixel_unshuffle_concatenates_each_block_row_major():
    enc = make_unshuffle()
    steps, (h, w), d = 3, (6, 8), 2
    x = torch.arange(5 * steps * h * w * d, dtype=torch.float32).reshape(5, steps * h * w, d)
    out = enc(x)
    assert out.shape == (5, steps * 2 * 2, 3 * 4 * d)
    grid = x.reshape(5, steps, h, w, d)
    blocks = out.reshape(5, steps, 2, 2, 3 * 4 * d)
    for row, col in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        want = grid[:, :, 3 * row:3 * row + 3, 4 * col:4 * col + 4].reshape(5, steps, -1)
        assert torch.equal(blocks[:, :, row, col], want)


def test_pixel_unshuffle_is_exact_and_frame_local_without_a_projection():
    enc = make_unshuffle()
    assert enc.frame_local and not list(enc.parameters())
    assert enc.dim == 24 and enc.out_grid == (2, 2)
    x = torch.randn(4, 48, 2)
    assert torch.equal(enc(x).flatten(1).sort(1).values, x.flatten(1).sort(1).values)


def test_pixel_unshuffle_projects_to_out_dim():
    enc = make_unshuffle(out_dim=16)
    assert enc.dim == 16 and enc.proj.in_features == 24
    assert enc(torch.randn(4, 96, 2)).shape == (4, 8, 16)
    assert all(p.requires_grad for p in enc.parameters())


@pytest.mark.parametrize("overrides", [{"block": [4, 4]}, {"block": [3, 3]}, {"grid": [6]},
                                       {"block": [0, 4]}])
def test_pixel_unshuffle_rejects_a_block_that_does_not_divide_the_grid(overrides):
    with pytest.raises(ValueError):
        make_unshuffle(**overrides)


def test_pixel_unshuffle_rejects_a_token_count_off_its_grid():
    with pytest.raises(ValueError):
        make_unshuffle()(torch.randn(2, 50, 2))


def test_embodiment_linear_picks_per_sample_weights():
    enc = build_encoder({"type": "embodiment_linear", "in_dim": 4, "out_dim": 3, "num": 2})
    x = torch.randn(2, 5, 4)
    out = enc(x, embodiment_id=torch.tensor([0, 1]))
    torch.testing.assert_close(out[0], x[0] @ enc.weight[0] + enc.bias[0])
    torch.testing.assert_close(out[1], x[1] @ enc.weight[1] + enc.bias[1])
    with pytest.raises(ValueError, match="out of range"):
        enc(x, embodiment_id=torch.tensor([0, 2]))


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
