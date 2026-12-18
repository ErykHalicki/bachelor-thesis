import numpy as np
import pytest
import torch

from thesis.utils import frame_cache as fc


def test_a_built_cache_looks_up_what_the_encoder_made(tmp_path):
    frames = {i: np.full((4, 6, 3), i, dtype=np.uint8) for i in range(10)}

    def encode(x):
        return x.float().mean((1, 2, 3)).view(-1, 1, 1).expand(-1, 2, 3)

    cache = fc.build(tmp_path / "c", ["cam"], 10, lambda f: reversed(list(frames.items())), encode,
                     {"dataset": "t"}, batch=3, log=lambda *a: None)
    got = cache.lookup("cam", torch.tensor([[3, 3], [9, 0]]), "cpu")
    assert got.shape == (2, 2, 2, 3)
    assert got[..., 0, 0].tolist() == [[3, 3], [9, 0]]
    assert fc.FrameCache.exists(tmp_path / "c") and not (tmp_path / "c.partial").exists()


def test_a_missing_frame_fails_the_build(tmp_path):
    with pytest.raises(RuntimeError, match="missing"):
        fc.build(tmp_path / "c", ["cam"], 3, lambda f: [(0, np.zeros((2, 2, 3), np.uint8))],
                 lambda x: x.float().reshape(len(x), 1, -1), {}, log=lambda *a: None)


def test_dinov3_encoder_pools_each_frame_to_its_grid():
    pytest.importorskip("timm")
    from thesis.algorithms.encoders import build_encoder

    enc = build_encoder({"type": "dinov3", "arch": "vit_small_patch16_dinov3", "weights": None,
                         "pool_grid": [2, 3]})
    assert enc.frozen
    out = enc(torch.randint(0, 255, (2, 1, 3, 40, 70), dtype=torch.uint8))
    assert out.shape == (2, 6, 384)
