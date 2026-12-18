"""Observation encoders feeding the predictor, frozen or jointly trained.

An encoder maps one raw batch field to what its spec entry's `via` demands:
a (B, N, dim) token tensor for token streams (N = len(index) * grid area),
a (B, S, dim) tensor for a shared cross source, or a list of `depth` tensors
for a per-layer cross source.

Two spec keys compose encoders without new code:

  frozen  no grads, permanent eval mode. Pretrained types (vjepa2, levjepa, smolvlm)
          default frozen; from-scratch types (vit) and heads default trainable.
  input   names another `encoders:` entry whose output this one consumes. The
          stream's raw batch field feeds the chain's root (the encoder with no
          `input`); `resolve_chains` orders the chain and rejects cycles, so a
          chain always bottoms out at real data.

`raw_steps_per_index` declares how many raw time steps one index step of the
encoded stream consumes (2 frames per VJEPA2 tubelet), so the algorithm can
slice each spec entry's window out of a shared raw field before encoding.
"""

import functools
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import CrossAttention
from .layers import SwiGLULinear, make_mlp
from .pixel_decoder import PixelDecoder
from .vit import ViT, ViTBlock

__all__ = [
    "Encoder",
    "ViTEncoder",
    "VJEPA2Encoder",
    "LeVJEPAEncoder",
    "ResNetEncoder",
    "DINOv3Encoder",
    "AttentivePoolEncoder",
    "PixelUnshuffleEncoder",
    "EmbodimentLinearEncoder",
    "NormEncoder",
    "MLPEncoder",
    "ReshapeEncoder",
    "SelectEncoder",
    "PixelDecoderEncoder",
    "SmolVLMEncoder",
    "build_encoder",
    "resolve_chains",
]


def build_encoder(spec):
    """One `encoders:` section entry -> module, keyed by its `type` field."""
    kind = spec["type"]
    if kind not in _ENCODER_TYPES:
        raise ValueError(f"unknown encoder type '{kind}'. available: {sorted(_ENCODER_TYPES)}")
    encoder = _ENCODER_TYPES[kind](spec)
    if encoder.frozen:
        encoder.requires_grad_(False)
        encoder.eval()
    return encoder


def resolve_chains(encoder_cfgs):
    """`encoders:` section -> {name: [root, ..., name]} execution order per encoder.

    Follows each entry's `input` link back to a root that consumes the raw batch
    field. Unknown names and cycles are build-time errors: a cyclic chain would
    have no raw input at all.
    """
    chains = {}

    def resolve(name, visiting):
        if name in chains:
            return chains[name]
        if name in visiting:
            cycle = " -> ".join([*visiting, name])
            raise ValueError(f"encoder chain feeds back into itself ({cycle}): no raw input")
        parent = encoder_cfgs[name].get("input")
        if parent is None:
            chain = [name]
        elif parent not in encoder_cfgs:
            raise ValueError(f"encoder '{name}' takes input from unknown encoder '{parent}'")
        else:
            chain = resolve(parent, [*visiting, name]) + [name]
        chains[name] = chain
        return chain

    for name in encoder_cfgs:
        resolve(name, [])
    return chains


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class Encoder(nn.Module):
    """Shared contract: forward(raw) returns the tensor(s) the trunk expects for
    every spec entry that names this encoder. `frozen` (spec key, per-type
    default) is applied by build_encoder and pins the module in eval mode.

    `supports_encoding_cache` marks the pixel backbones whose frozen output the
    encoding cache (utils/enc_cache.py) may precompute. It is a property of the
    TYPE, not of `frozen`: a probe run freezes every encoder (`trainable:`),
    which must not turn a cheap non-visual codec (an mlp on action chunks) into a
    "cacheable" stream -- the cache stores visual windows, and the dataset rejects
    a non-visual cache field.

    `frame_local` marks an encoder whose output for one frame (or token) depends on that
    frame alone, so a multi-camera window may be encoded as a bag of single frames: the
    algorithm then encodes each real frame of a field once, skipping padding, and every
    stream slices its rows out of that (PredictiveModel._frame_encoded). A chain
    qualifies only when all of its stages do.
    """

    raw_steps_per_index = 1
    default_frozen = False
    supports_encoding_cache = False
    frame_local = False

    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.frozen = bool(spec.get("frozen", self.default_frozen))

    def train(self, mode=True):
        # the owning algorithm flips train/eval globally; a frozen encoder must keep
        # eval-mode dropout/BN statistics regardless
        return super().train(mode and not self.frozen)

    def forward(self, raw):
        raise NotImplementedError


class ViTEncoder(Encoder):
    """From-scratch ViT over (B, T, C, H, W) uint8 frames, trained end-to-end with the rest of
    the model. `pooling` picks what a frame becomes:

      grid (default)  -> (B, T*Hp*Wp, dim) patch tokens. By default RoPE spans all three axes
                         (frame, row, col) so attention crosses frames; set
                         `attend_across_time: false` to fold frames into the batch dim
                         instead, so attention stays within each frame's own patches (2D
                         RoPE over row/col only -- see `ViT`). The patch grid
                         (H/patch_size, W/patch_size) must equal the consuming stream's
                         `grid` either way.
      cls             -> (B, T, dim), one vector per frame: a learnable CLS token is prepended,
                         learnable positional embeddings replace RoPE, and the final-LayerNorm'd
                         CLS output is returned. This is the LeWorldModel representation; an
                         anti-collapse objective (sigreg) should not read this LayerNorm'd
                         output directly -- chain a `type: mlp` projector encoder (`input:` this
                         one) and point the stream at it, so training, rollout, and the eval
                         goal encoding all share the projected space. The consuming stream's
                         `grid` is [1, 1].

    Pixels are normalized here (kept uint8 through the data pipeline): `float/255` then, when
    `center`, mapped to [-1, 1].

    Spec: `dim`, `patch_size`, `depth`, `num_heads`, `mlp_ratio` (ViT geometry), optional
    `in_channels` (default 3), `center` (default true), `pooling` (default grid). `cls` pooling
    also reads `img_size` (frames are resized to it); `grid` pooling reads `rope`, `img_size`,
    and, when `attend_across_time` (default true) is true, `frames` -- together they bound the
    geometry its RoPE ladder is built for. `attend_across_time: false` folds frames into the
    batch dim so attention stays within each frame's own patches; see `ViT`.
    """

    supports_encoding_cache = True

    def __init__(self, spec):
        super().__init__(spec)
        self.frame_local = spec.get("pooling", "grid") == "cls"
        self.center = spec.get("center", True)
        self.pixel_norm = spec.get("pixel_norm")
        assert self.pixel_norm in (None, "imagenet"), f"unknown pixel_norm '{self.pixel_norm}'"
        if self.pixel_norm == "imagenet":
            self.register_buffer(
                "px_mean", torch.tensor(_IMAGENET_MEAN).view(1, 1, 3, 1, 1), persistent=False)
            self.register_buffer(
                "px_std", torch.tensor(_IMAGENET_STD).view(1, 1, 3, 1, 1), persistent=False)
        self.gradient_checkpointing = False
        self.pooling = spec.get("pooling", "grid")
        assert self.pooling in ("grid", "cls"), f"unknown pooling '{self.pooling}'"
        dim = int(spec["dim"])

        if self.pooling == "grid":
            self.vit = ViT(
                in_channels=int(spec.get("in_channels", 3)),
                dim=dim,
                patch_size=int(spec["patch_size"]),
                depth=int(spec["depth"]),
                num_heads=int(spec["num_heads"]),
                mlp_ratio=float(spec.get("mlp_ratio", 4.0)),
                rope=spec.get("rope"),
                img_size=spec.get("img_size"),
                frames=spec.get("frames"),
                attend_across_time=spec.get("attend_across_time", True),
            )
            return

        self.img_size = int(spec["img_size"])
        patch_size = int(spec["patch_size"])
        num_patches = (self.img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(
            int(spec.get("in_channels", 3)), dim, kernel_size=patch_size, stride=patch_size
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.blocks = nn.ModuleList([
            ViTBlock(dim, int(spec["num_heads"]), float(spec.get("mlp_ratio", 4.0)))
            for _ in range(int(spec["depth"]))
        ])
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, frames):
        x = frames.float() / 255.0
        if self.pixel_norm == "imagenet":
            x = (x - self.px_mean) / self.px_std
        elif self.center:
            x = (x - 0.5) / 0.5
        if self.pooling == "grid":
            return self.vit(x)

        B, T = frames.shape[:2]
        x = x.flatten(0, 1)                                       # (B*T, C, H, W)
        if x.shape[-1] != self.img_size or x.shape[-2] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear",
                              align_corners=False)
        patches = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B*T, num_patches, dim)
        cls = self.cls_token.expand(patches.shape[0], -1, -1)
        tokens = torch.cat([cls, patches], dim=1) + self.pos_embedding
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                tokens = torch.utils.checkpoint.checkpoint(block, tokens, None, use_reentrant=False)
            else:
                tokens = block(tokens, freqs=None)                # learned pos-emb, no RoPE
        cls_out = self.norm(tokens)[:, 0]                         # (B*T, dim)
        return cls_out.reshape(B, T, -1)


def vjepa_module(name):
    """Import module `name` (e.g. "app.vjepa_2_1.models.vision_transformer") from the
    external/vjepa2 submodule.

    The vjepa2 repo is not a package: its files import each other as top-level
    `src.*` / `app.*`, assuming the repo root is on sys.path. Append (not prepend)
    the submodule root so those names resolve without shadowing real packages.

    Installing it instead is not an option: its setup.py declares no packages, so
    discovery flattens `src/` to top-level `datasets`/`models`/`utils` (colliding with
    real ones) and drops `app/` altogether -- the half this actually imports.
    """
    import importlib

    root = Path(__file__).resolve().parents[3] / "external" / "vjepa2"
    if not (root / "app").is_dir():
        raise ImportError(
            f"vjepa2 submodule not found at {root}; "
            f"run `git submodule update --init external/vjepa2`"
        )
    if str(root) not in sys.path:
        sys.path.append(str(root))
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as err:
        # the submodule is source on sys.path, not an installed distribution, so its
        # own requirements never get resolved
        raise ImportError(
            f"the vjepa2 submodule needs '{err.name}', which is not installed. "
            f"try: uv pip install 'bachelor-thesis[vjepa]'"
        ) from err


def _vjepa_vision_transformer():
    return vjepa_module("app.vjepa_2_1.models.vision_transformer")


def _download_cached(url, filename=None):
    """URL -> local path under `$TORCH_HOME/hub/checkpoints`, downloaded once."""
    dest = Path(torch.hub.get_dir()) / "checkpoints" / (filename or url.rsplit("/", 1)[-1])
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        # download_url_to_file writes a temp file and renames, so concurrent ranks
        # at worst download twice, never read a torn file
        torch.hub.download_url_to_file(url, str(dest), progress=True)
    return str(dest)


def _levjepa_module():
    """The external/levjepa submodule's `module.py` (ViT factories, block-causal attention).

    It imports only torch and numpy, so it is loaded straight from its file under a
    private name rather than through sys.path, where a top-level `module` would shadow
    nothing useful but collide with anything else called that.
    """
    import importlib.util

    name = "_levjepa_module"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[3] / "external" / "levjepa" / "module.py"
    if not path.is_file():
        raise ImportError(
            f"levjepa submodule not found at {path.parent}; "
            f"run `git submodule update --init external/levjepa`"
        )
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class VJEPA2Encoder(Encoder):
    """Pretrained V-JEPA 2.1 video backbone over (B, T, C, H, W) uint8 frames.

    Frames are resized to `crop_size` (an int for a square, or [H, W] to keep a wide
    input such as two stitched camera views at its own aspect), ImageNet-normalized, and
    grouped into 2-frame tubelets; output is (B, steps * H/16 * W/16, dim) patch latents.
    `frames_per_step` sets how a tubelet is filled from the raw window:

      1 (default)  each raw frame is duplicated into its own tubelet, so one index
                   step = one frame = one latent step (works with every dataset
                   backend; temporal attention still spans the whole window)
      2            consecutive raw frame pairs form true tubelets; the batch field
                   must carry 2 raw rows per index step

    Spec: `arch` (any vjepa2 factory: vit_tiny 192 / vit_small 384 / vit_base 768 /
    vit_large 1024 / vit_huge 1280 / vit_giant 1408 / vit_gigantic 1664),
    `checkpoint` (see below; null keeps random weights, for smoke tests only),
    `crop_size`, `frames_per_step`, `backbone` (extra kwargs forwarded to the
    factory), `frozen` (default true).

    `checkpoint` accepts a local .pt path, an URL, or the alias `pretrained`, which
    resolves to the official V-JEPA 2.1 release for the arch (vit_base 80M /
    vit_large 300M / vit_giant 1B / vit_gigantic 2B). URLs are downloaded once into
    `$TORCH_HOME/hub/checkpoints` (default ~/.cache/torch; set TORCH_HOME to move
    the cache off a small home disk).
    """

    default_frozen = True
    supports_encoding_cache = True
    TUBELET_SIZE = 2

    PRETRAINED_URLS = {
        "vit_base": "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt",
        "vit_large": "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt",
        "vit_giant": "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitg_384.pt",
        "vit_gigantic": "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitG_384.pt",
    }

    def __init__(self, spec):
        super().__init__(spec)
        # an int is a square crop; [H, W] keeps a wide input at its own aspect, and
        # the stream's `grid` becomes [H/16, W/16]
        crop = spec.get("crop_size", 256)
        self.crop_size = ((int(crop), int(crop)) if isinstance(crop, (int, float))
                          else tuple(int(v) for v in crop))
        self.raw_steps_per_index = int(spec.get("frames_per_step", 1))
        assert self.raw_steps_per_index in (1, self.TUBELET_SIZE), (
            f"frames_per_step must be 1 or {self.TUBELET_SIZE}"
        )
        # `per_frame: true` encodes every index step as its own SINGLE-FRAME clip in the
        # batch dimension (the backbone's `img_temporal_dim_size: 1` image path), so
        # encoder attention never crosses time; every step sits at temporal RoPE position 0
        self.per_frame = bool(spec.get("per_frame", False))
        assert not (self.per_frame and self.raw_steps_per_index != 1), (
            "per_frame feeds one raw frame per index step; set frames_per_step: 1 "
            "and un-tubeleted raw_index strings in the arm config"
        )

        vt = _vjepa_vision_transformer()
        arch = spec.get("arch", "vit_large")
        if not arch.startswith("vit_") or not hasattr(vt, arch):
            available = sorted(n for n in dir(vt) if n.startswith("vit_"))
            raise ValueError(f"unknown vjepa2 arch '{arch}'. available: {available}")
        kwargs = {
            "img_size": self.crop_size,
            "num_frames": 16,
            "tubelet_size": self.TUBELET_SIZE,
            "use_sdpa": True,
            "use_silu": False,
            "wide_silu": True,
            "uniform_power": True,
            "use_rope": True,
            "img_temporal_dim_size": 1,
            "interpolate_rope": True,
            **(spec.get("backbone") or {}),
        }
        self.backbone = getattr(vt, arch)(**kwargs)
        if spec.get("checkpoint"):
            self._load_checkpoint(self._resolve_checkpoint(spec["checkpoint"], arch))

        self.register_buffer("mean", torch.tensor(_IMAGENET_MEAN).view(3, 1, 1))
        self.register_buffer("std", torch.tensor(_IMAGENET_STD).view(3, 1, 1))

    def _resolve_checkpoint(self, ref, arch):
        """`pretrained` -> official URL for the arch; URLs -> cached local download."""
        ref = str(ref)
        if ref == "pretrained":
            if arch not in self.PRETRAINED_URLS:
                raise ValueError(
                    f"no published V-JEPA 2.1 weights for '{arch}'; "
                    f"available: {sorted(self.PRETRAINED_URLS)}"
                )
            ref = self.PRETRAINED_URLS[arch]
        if ref.startswith(("http://", "https://")):
            ref = _download_cached(ref)
        return ref

    def _load_checkpoint(self, path):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        # a V-JEPA 2.1 training checkpoint nests the weights (EMA preferred)
        state = next((ckpt[k] for k in ("ema_encoder", "target_encoder", "encoder")
                      if isinstance(ckpt, dict) and k in ckpt), ckpt)
        state = {
            k.removeprefix("module.").removeprefix("backbone."): v for k, v in state.items()
        }
        self.backbone.load_state_dict(state, strict=True)

    @property
    def gradient_checkpointing(self):
        return self.backbone.use_activation_checkpointing

    @gradient_checkpointing.setter
    def gradient_checkpointing(self, value):
        self.backbone.use_activation_checkpointing = bool(value)

    def forward(self, frames):
        if frames.ndim == 4:
            frames = frames.unsqueeze(1)
        if self.raw_steps_per_index == 1 and not self.per_frame:
            frames = frames.repeat_interleave(self.TUBELET_SIZE, dim=1)
        B, T = frames.shape[:2]
        if not self.per_frame:
            assert T % self.TUBELET_SIZE == 0, f"window of {T} frames does not fill tubelets"

        x = frames.float()
        if frames.dtype == torch.uint8:
            x = x / 255.0
        x = x.flatten(0, 1)                                       # (B*T, C, H, W)
        if x.shape[-2:] != self.crop_size:
            x = F.interpolate(x, size=self.crop_size, mode="bilinear", antialias=True)
        x = (x - self.mean) / self.std
        dtype = next(self.backbone.parameters()).dtype
        if self.per_frame:
            # each step its own T=1 clip; output stays time-major (B, T*P, D), the
            # same layout the clip path produces
            out = self.backbone(x.unsqueeze(2).to(dtype))         # (B*T, C, 1, H, W)
            return out.unflatten(0, (B, T)).flatten(1, 2)
        x = x.unflatten(0, (B, T)).permute(0, 2, 1, 3, 4)         # (B, C, T, H, W)
        return self.backbone(x.to(dtype))


class LeVJEPAEncoder(Encoder):
    """Pretrained LeVJEPA video backbone over (B, T, C, H, W) uint8 frames.

    A ViT with per-frame tokens (tubelet 1), 3D RoPE and block-causal attention: patch
    tokens see their own frame and earlier ones, and the [cls] token reads everything
    but is read by nothing. Frames are resized to `crop_size`, ImageNet-normalized, and
    each raw frame is repeated `repeat` times along time before encoding. `pooling`
    picks what an index step becomes:

      cls   -> (B, T, dim), the final-LayerNorm'd [cls] token: the only output the
               LeVJEPA objective trains. Requires `per_frame: true`, since one clip has
               one [cls]. The consuming stream's `grid` is [1, 1].
      grid  -> (B, T * H/16 * W/16, dim) patch tokens, each step read off the last of
               its `repeat` temporal slots (where it has attended to all of its copies).

    `per_frame: true` encodes every index step as its own clip in the batch dimension,
    so attention never crosses steps; `per_frame: false` (grid only) encodes the whole
    window as one clip, so step t's tokens are a function of steps <= t.

    `per_frame: true, repeat: 16, crop_size: 224` reproduces the published still-image
    protocol (feature_visualization.ipynb, the ImageNet probe): its `pooler_output` for
    `cls` and its last-slot patch tokens for `grid`. `repeat: 1` gives the single-frame
    representation, which under block-causal attention is markedly weaker.

    Spec: `arch` (vit_tiny 192 / vit_small 384 / vit_base 768 / vit_large 1024 /
    vit_huge 1280 / vit_giant 1408), `checkpoint` (local .safetensors/.ckpt/.pt path,
    URL, or `pretrained`, which resolves to the published VideoMix ViT-L; null keeps
    random weights, for smoke tests only), `crop_size` (int or [H, W], default 224),
    `pooling` (default cls), `per_frame` (default true), `repeat` (default 16),
    `attn_mode` (block_causal / full, default block_causal: the released weights were
    trained causal), `backbone` (extra factory kwargs), `frozen` (default true).
    Checkpoints may be the Hugging Face export (`encoder.*` keys) or a LeVJEPA training
    checkpoint, whose `state_dict_ema` is preferred over `state_dict`.
    """

    default_frozen = True
    supports_encoding_cache = True

    PRETRAINED = {
        "vit_large": (
            "https://huggingface.co/galilai-group/LeVJEPA-VideoMix-Large/resolve/"
            "e831a0347737fcaa660b39c57d41c109de399845/model.safetensors",
            "levjepa_videomix_large_e831a03.safetensors",
        ),
    }

    def __init__(self, spec):
        super().__init__(spec)
        crop = spec.get("crop_size", 224)
        self.crop_size = ((int(crop), int(crop)) if isinstance(crop, (int, float))
                          else tuple(int(v) for v in crop))
        self.pooling = spec.get("pooling", "cls")
        assert self.pooling in ("cls", "grid"), f"unknown pooling '{self.pooling}'"
        self.per_frame = bool(spec.get("per_frame", True))
        self.frame_local = self.per_frame
        self.repeat = int(spec.get("repeat", 16))
        assert self.repeat >= 1, "repeat must be >= 1"
        if self.pooling == "cls" and not self.per_frame:
            raise ValueError(
                "levjepa cls pooling yields one [cls] per clip, not per step; "
                "set per_frame: true, or pooling: grid to encode the window as one clip"
            )

        vt = _levjepa_module()
        arch = spec.get("arch", "vit_large")
        if not arch.startswith("vit_") or not hasattr(vt, arch):
            available = sorted(n for n in dir(vt) if n.startswith("vit_"))
            raise ValueError(f"unknown levjepa arch '{arch}'. available: {available}")
        kwargs = {
            "img_size": self.crop_size[0],
            "num_frames": 16,
            "tubelet_size": 1,
            "use_rope": True,
            "attn_mode": spec.get("attn_mode", "block_causal"),
            **(spec.get("backbone") or {}),
        }
        self.backbone = getattr(vt, arch)(**kwargs)
        if spec.get("checkpoint"):
            self._load_checkpoint(self._resolve_checkpoint(spec["checkpoint"], arch))

        self.register_buffer("mean", torch.tensor(_IMAGENET_MEAN).view(3, 1, 1))
        self.register_buffer("std", torch.tensor(_IMAGENET_STD).view(3, 1, 1))
        # recompute each block's activations in the backward pass when the training loop
        # asks (`experiment.gradient_checkpointing`): an unfrozen ViT-L does not fit otherwise
        self.gradient_checkpointing = False
        for block in self.backbone.blocks:
            block.forward = functools.partial(self._block_forward, block.forward)

    def _block_forward(self, forward, x, **kwargs):
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(
                functools.partial(forward, **kwargs), x, use_reentrant=False)
        return forward(x, **kwargs)

    def _resolve_checkpoint(self, ref, arch):
        ref = str(ref)
        if ref == "pretrained":
            if arch not in self.PRETRAINED:
                raise ValueError(
                    f"no published LeVJEPA weights for '{arch}'; "
                    f"available: {sorted(self.PRETRAINED)}"
                )
            return _download_cached(*self.PRETRAINED[arch])
        if ref.startswith(("http://", "https://")):
            return _download_cached(ref)
        return ref

    def _load_checkpoint(self, path):
        if str(path).endswith(".safetensors"):
            from safetensors.torch import load_file

            state = load_file(path)
        else:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            state = next((ckpt[k] for k in ("state_dict_ema", "state_dict")
                          if isinstance(ckpt, dict) and k in ckpt), ckpt)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        if any(k.startswith("encoder.") for k in state):
            state = {k.removeprefix("encoder."): v for k, v in state.items()
                     if k.startswith("encoder.")}
        if self.backbone.pos_embed is None:
            state.pop("pos_embed", None)
        self.backbone.load_state_dict(state, strict=True)

    def forward(self, frames):
        if frames.ndim == 4:
            frames = frames.unsqueeze(1)
        B, T = frames.shape[:2]
        R = self.repeat

        x = frames.float()
        if frames.dtype == torch.uint8:
            x = x / 255.0
        x = x.flatten(0, 1)                                       # (B*T, C, H, W)
        if x.shape[-2:] != self.crop_size:
            x = F.interpolate(x, size=self.crop_size, mode="bilinear", antialias=True)
        x = (x - self.mean) / self.std
        dtype = next(self.backbone.parameters()).dtype
        if self.per_frame:
            x = x.unsqueeze(2).expand(-1, -1, R, -1, -1)          # (B*T, C, R, H, W)
        else:
            x = x.unflatten(0, (B, T)).repeat_interleave(R, dim=1).transpose(1, 2)
        out = self.backbone(x.to(dtype))                          # (N, 1 + slots*P, D)

        if self.pooling == "cls":
            return out[:, 0].unflatten(0, (B, T))
        ps = self.backbone.patch_size
        per_slot = (self.crop_size[0] // ps) * (self.crop_size[1] // ps)
        patches = out[:, 1:].unflatten(1, (-1, per_slot))[:, R - 1::R]
        return patches.reshape(B, -1, patches.shape[-1])


class ResNetEncoder(Encoder):
    """torchvision ResNet over (B, T, C, H, W) uint8 frames, ImageNet-normalized.
    `pooling` picks what a frame becomes, mirroring ViTEncoder's vocabulary:

      grid (default)  -> (B, T * h * w, dim) tokens from the final conv map, where
                         (h, w) = (H/32, W/32) must equal the consuming stream's `grid`
      avg             -> (B, T, dim), one pooled vector per frame; stream `grid` [1, 1]

    With `pool_grid: [gh, gw]` the grid is average-pooled to that size first, for a few
    coarse cells that still say where things are (a small object in a wide view).

    `dim` is fixed by the variant (512 for resnet18/34, 2048 for resnet50+). Spec:
    `variant` (default resnet18), `weights` ("pretrained" for the torchvision ImageNet
    weights, null for random init), `img_size` (resize input frames; null keeps native
    size), `frozen` (default false: like the from-scratch ViT, a ResNet is commonly
    trained jointly even from ImageNet weights — freeze it explicitly when chaining).
    """

    supports_encoding_cache = True

    def __init__(self, spec):
        super().__init__(spec)
        try:
            from torchvision import models
        except ImportError as err:
            raise ImportError("ResNetEncoder needs torchvision (installed with lerobot)") from err

        variant = spec.get("variant", "resnet18")
        if not variant.startswith("resnet"):
            raise ValueError(f"unknown resnet variant '{variant}'")
        weights = "DEFAULT" if spec.get("weights") == "pretrained" else None
        model = models.get_model(variant, weights=weights)

        self.pooling = spec.get("pooling", "grid")
        assert self.pooling in ("grid", "avg"), f"unknown pooling '{self.pooling}'"
        self.dim = model.fc.in_features
        grid = spec.get("pool_grid")
        self.pool_grid = tuple(int(g) for g in grid) if grid else None
        size = spec.get("img_size")
        self.img_size = int(size) if size else None
        self.backbone = nn.Sequential(
            model.conv1, model.bn1, model.relu, model.maxpool,
            model.layer1, model.layer2, model.layer3, model.layer4,
        )

        self.register_buffer("mean", torch.tensor(_IMAGENET_MEAN).view(3, 1, 1))
        self.register_buffer("std", torch.tensor(_IMAGENET_STD).view(3, 1, 1))

    def forward(self, frames):
        if frames.ndim == 4:
            frames = frames.unsqueeze(1)
        B, T = frames.shape[:2]
        x = frames.float()
        if frames.dtype == torch.uint8:
            x = x / 255.0
        x = x.flatten(0, 1)                                       # (B*T, C, H, W)
        if self.img_size and x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear",
                              antialias=True)
        x = (x - self.mean) / self.std
        feat = self.backbone(x)                                   # (B*T, dim, h, w)
        if self.pooling == "avg":
            return feat.mean(dim=(-2, -1)).reshape(B, T, self.dim)
        if self.pool_grid:
            feat = F.adaptive_avg_pool2d(feat, self.pool_grid)
        tokens = feat.flatten(2).transpose(1, 2)                  # (B*T, h*w, dim)
        return tokens.reshape(B, -1, self.dim)


class AttentivePoolEncoder(Encoder):
    """Learned-query attention pooling over another encoder's patch tokens:
    (B, steps * tokens_per_step, in_dim) -> (B, steps * num_queries, out_dim).

    Chained after a patch-token encoder (`input: <name>`), this gives a backbone the CLS
    token it never had: `num_queries` learned summary tokens per step. The queries are
    parameters, not derived from the input, so they select what to keep by content
    instead of averaging with fixed weights, and they train while a frozen backbone
    stays frozen.

    Steps are pooled INDEPENDENTLY by a shared query: the input is reshaped to
    (B * steps, tokens_per_step, in_dim), so no query ever mixes two timesteps. That is
    what keeps one summary token per index step, which in turn is what lets a
    `statistic: per_timestep` sigreg term give each step its own sample bag, and what
    shrinks the trunk's stream from a full patch grid to `steps * num_queries` tokens.

    The consuming stream declares `dim: out_dim` and `grid: [1, num_queries]`.

    Attention is the trunk's own CrossAttention (QK-norm, per-source K/V projections), so
    `in_dim` may differ from `out_dim`: pooling and the projection into the trunk width
    happen in one step, with no separate `linear` head after it. Keys carry no positional
    encoding, because the tokens being pooled are a backbone's contextualized outputs
    whose content already reflects where they came from.

    Spec: `in_dim` (the source encoder's dim), `out_dim`, `tokens_per_step` (source tokens
    per index step, i.e. the source's grid area -- 36 for a vjepa2 6x6 grid),
    `num_queries` (default 1), `num_heads` (default 8), `mlp_ratio` (default 4.0),
    `frozen` (default false).
    """

    def __init__(self, spec):
        super().__init__(spec)
        in_dim, out_dim = int(spec["in_dim"]), int(spec["out_dim"])
        self.tokens_per_step = int(spec["tokens_per_step"])
        self.num_queries = int(spec.get("num_queries", 1))
        num_heads = int(spec.get("num_heads", 8))
        assert out_dim % num_heads == 0, (
            f"attentive pool out_dim {out_dim} must divide into {num_heads} heads"
        )

        self.query = nn.Parameter(torch.randn(1, self.num_queries, out_dim) * 0.02)
        self.norm_src = nn.LayerNorm(in_dim, eps=1e-6)
        self.attn = CrossAttention(out_dim, num_heads, [in_dim])
        # the query enters attention unnormalized: it is a free parameter, so a norm
        # in front of it only reparametrizes what the parameter already learns
        self.norm_q = nn.LayerNorm(out_dim, eps=1e-6)
        self.mlp = make_mlp(out_dim, int(out_dim * float(spec.get("mlp_ratio", 4.0))), out_dim)

    def forward(self, x):
        b, n, _ = x.shape
        span = self.tokens_per_step
        if n % span:
            raise ValueError(
                f"attentive pool got {n} tokens, not a multiple of tokens_per_step="
                f"{span}; tokens_per_step must be the source encoder's grid area"
            )
        src = self.norm_src(x.reshape(b * (n // span), span, -1))
        q = self.query.expand(src.shape[0], -1, -1)
        q = q + self.attn(q, [src])
        q = q + self.mlp(self.norm_q(q))
        return q.reshape(b, -1, q.shape[-1])


class PixelUnshuffleEncoder(Encoder):
    """Space-to-depth over another encoder's patch grid: each `block` [bh, bw] of neighbouring
    tokens becomes one token holding their features side by side,
    (B, steps * H * W, in_dim) -> (B, steps * (H / bh) * (W / bw), bh * bw * in_dim).

    Chained after a patch-token encoder (`input: <name>`), it cuts a backbone's token count
    without averaging anything away. The regrouping is exact, so what a block keeps of its
    patches is decided by the projection after it, not by a fixed mean, and the output is
    still a spatial grid: a token is a fixed image region, so the trunk's height and width
    positions keep their meaning (an attentive pool's queries have none).

    `out_dim` adds that projection here, one Linear from the concatenated block to
    `out_dim`; left null the tokens stay `bh * bw * in_dim` wide, for a chained `mlp` or the
    stream's own `token_in` to project. A block's tokens are concatenated row-major.

    The consuming stream declares `grid: [H / bh, W / bw]` and `dim: out_dim`.

    Spec: `in_dim` (the source encoder's dim), `grid` [H, W] (the source's tokens per step),
    `block` [bh, bw] (each must divide its side of the grid), `out_dim` (default null),
    `frozen` (default false).
    """

    frame_local = True

    def __init__(self, spec):
        super().__init__(spec)
        self.in_dim = int(spec["in_dim"])
        self.grid = tuple(int(g) for g in spec["grid"])
        self.block = tuple(int(b) for b in spec["block"])
        if len(self.grid) != 2 or len(self.block) != 2:
            raise ValueError(f"pixel_unshuffle needs grid [H, W] and block [bh, bw], got "
                             f"{list(self.grid)} and {list(self.block)}")
        if any(b < 1 or g % b for g, b in zip(self.grid, self.block)):
            raise ValueError(f"pixel_unshuffle block {list(self.block)} does not divide grid "
                             f"{list(self.grid)}")
        self.out_grid = (self.grid[0] // self.block[0], self.grid[1] // self.block[1])
        width = self.block[0] * self.block[1] * self.in_dim
        out_dim = spec.get("out_dim")
        self.proj = nn.Linear(width, int(out_dim)) if out_dim else None
        self.dim = int(out_dim) if out_dim else width

    def forward(self, x):
        b, n, d = x.shape
        (h, w), (bh, bw) = self.grid, self.block
        if d != self.in_dim:
            raise ValueError(f"pixel_unshuffle got {d}-dim tokens, not in_dim={self.in_dim}")
        if n % (h * w):
            raise ValueError(f"pixel_unshuffle got {n} tokens, not a multiple of its "
                             f"{h} x {w} grid")
        x = x.reshape(b, n // (h * w), h // bh, bh, w // bw, bw, d)
        x = x.permute(0, 1, 2, 4, 3, 5, 6).reshape(b, -1, bh * bw * d)
        return x if self.proj is None else self.proj(x.to(self.proj.weight.dtype))


class EmbodimentLinearEncoder(Encoder):
    """One linear projection per embodiment: (B, T, in_dim) -> (B, T, out_dim), the weights
    picked per sample by its embodiment id (RoboJEPA's MultiEmbodimentLinear). Every
    embodiment's action or state vector is zero-padded to one `in_dim`; its own projection
    learns which slots carry what, so embodiments share nothing but the output space.

    Spec: `in_dim`, `out_dim`, `num` (table size: embodiment ids must be below it),
    `field` (the (B,) long batch field holding the id, default `embodiment_id`).

    Init is RoboJEPA's to the letter: kaiming-uniform over their (in_dim, out_dim, num)
    weight tensor, so the fan-in torch derives is out_dim * num, not in_dim -- weights
    of about 1/sqrt(out_dim * num), far smaller than an nn.Linear's -- and zero bias.
    """

    def __init__(self, spec):
        super().__init__(spec)
        self.in_dim, self.out_dim = int(spec["in_dim"]), int(spec["out_dim"])
        self.num = int(spec["num"])
        self.meta_fields = (str(spec.get("field", "embodiment_id")),)
        w = torch.empty(self.in_dim, self.out_dim, self.num)
        nn.init.kaiming_uniform_(w, a=5 ** 0.5)
        self.weight = nn.Parameter(w.permute(2, 0, 1).contiguous())
        self.bias = nn.Parameter(torch.zeros(self.num, self.out_dim))

    def forward(self, x, **meta):
        ids = meta[self.meta_fields[0]].long().view(-1)
        if int(ids.max()) >= self.num or int(ids.min()) < 0:
            raise ValueError(f"embodiment id out of range [0, {self.num}): {ids.tolist()}")
        if x.shape[-1] != self.in_dim:
            raise ValueError(f"embodiment_linear got {x.shape[-1]}-dim input, in_dim={self.in_dim}")
        w, b = self.weight[ids], self.bias[ids]
        return torch.einsum("btd,bde->bte", x.to(w.dtype), w) + b[:, None]


class NormEncoder(Encoder):
    """A normalization over the last dim, (..., dim) -> (..., dim).

      kind: layer  parameter-free LayerNorm. Chained after a frozen backbone it is V-JEPA
                   2-AC's `encoder_layernorm`: predictor inputs and regression targets are
                   both layer-normed features, and gradients pass straight through.
      kind: batch  BatchNorm, statistics over every other axis. Chained after a trainable
                   pool it pins a flow target to zero mean and unit variance per dim (the
                   scale of the flow's noise), which an end-to-end encoder is otherwise free
                   to shrink toward. `dim`, `affine` (default false: a learned scale could
                   shrink the latent again), `momentum` (0.1), `eps` (1e-5).
    """

    frame_local = True

    def __init__(self, spec):
        super().__init__(spec)
        self.kind = spec.get("kind", "layer")
        if self.kind not in ("layer", "batch"):
            raise ValueError(f"unknown norm kind '{self.kind}'; use layer or batch")
        self.norm = None
        if self.kind == "batch":
            self.norm = nn.BatchNorm1d(int(spec["dim"]), affine=bool(spec.get("affine", False)),
                                       momentum=float(spec.get("momentum", 0.1)),
                                       eps=float(spec.get("eps", 1e-5)))

    def forward(self, x):
        if self.kind == "layer":
            return F.layer_norm(x.float(), (x.shape[-1],)).to(x.dtype)
        flat = x.reshape(-1, x.shape[-1])
        if self.training and flat.shape[0] < 2:
            # one row has no batch statistics (BatchNorm1d raises); the auto-batch probe
            # starts at batch 1 and a future stream is one latent per sample. Normalize with
            # the running statistics, as eval does, and leave them untouched
            n = self.norm
            return F.batch_norm(flat, n.running_mean, n.running_var, n.weight, n.bias,
                                training=False, eps=n.eps).reshape(x.shape)
        return self.norm(flat).reshape(x.shape)


class MLPEncoder(Encoder):
    """An MLP over the last dim, optionally over chunks of rows:
    (B, k * in_steps, in_dim) -> (B, k * out_steps, out_dim), each in_steps-row chunk
    flattened and mapped as one vector, chunks independently.

    `depth` hidden layers (default 1) of width `hidden_dim` (default 4 * out_dim), then a
    Linear; `depth: 0` is a single Linear (`bias`, default true), the cheapest adapter after
    a pretrained encoder. `activation: swiglu` (default) is the trunk's gated layer with an
    optional `norm` on its value path; `gelu` is Linear -> norm -> GELU, which with `norm:
    batch` is the LeJEPA projector. `norm`: batch | layer | null.

    With `in_steps`/`out_steps` (default 1) it is a chunk codec: `in_steps: 36, out_steps: 1`
    compresses an action chunk into one latent token, its mirror maps it back. Named as a
    predict stream's `encoder:` the stream flows in that latent space; as its `decoder:` it
    maps the ODE endpoint back to raw rows; named by an `ae_recon` term it closes the
    reconstruction loop. `in_steps` becomes `raw_steps_per_index`.
    """

    def __init__(self, spec):
        super().__init__(spec)
        self.in_dim, self.out_dim = int(spec["in_dim"]), int(spec["out_dim"])
        self.in_steps = int(spec.get("in_steps", 1))
        self.out_steps = int(spec.get("out_steps", 1))
        self.raw_steps_per_index = self.in_steps
        self.frame_local = self.in_steps == self.out_steps == 1
        hidden = int(spec.get("hidden_dim", 4 * self.out_dim))
        depth = int(spec.get("depth", 1))
        norm = spec.get("norm")
        norms = {"batch": nn.BatchNorm1d, "layer": nn.LayerNorm}
        if norm is not None and norm not in norms:
            raise ValueError(f"unknown mlp norm '{norm}'; use batch, layer or null")
        activation = spec.get("activation", "swiglu")
        if activation not in ("swiglu", "gelu"):
            raise ValueError(f"unknown mlp activation '{activation}'; use swiglu or gelu")
        layers, width = [], self.in_steps * self.in_dim
        for _ in range(depth):
            norm_layer = norms[norm](hidden) if norm else None
            if activation == "swiglu":
                layers.append(SwiGLULinear(width, hidden, norm=norm_layer))
            else:
                layers += [nn.Linear(width, hidden), norm_layer or nn.Identity(), nn.GELU()]
            width = hidden
        layers.append(nn.Linear(width, self.out_steps * self.out_dim,
                                bias=bool(spec.get("bias", True))))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = x.float()
        if self.frame_local:
            lead, d = x.shape[:-1], x.shape[-1]
            return self.net(x.reshape(-1, d)).reshape(*lead, -1)
        b, n, d = x.shape
        if n % self.in_steps:
            raise ValueError(f"mlp got {n} rows, not a multiple of in_steps={self.in_steps}")
        k = n // self.in_steps
        z = self.net(x.reshape(b * k, self.in_steps * d))
        return z.reshape(b, k * self.out_steps, self.out_dim)


class ReshapeEncoder(Encoder):
    """The mlp codec's rows/features regrouping with no network in it: (B, k * in_steps, in_dim)
    -> (B, k * out_steps, out_dim), each in_steps-row chunk read as one flat vector and
    re-split, chunks independently. `in_steps * in_dim` must equal `out_steps * out_dim`, so
    nothing is learned, lost or mixed -- only where the row/feature boundary falls moves.

    What a predicted stream wants when the whole chunk should be ONE token but the flow must
    stay in raw units: `in_steps: 8, out_steps: 1` makes the flow space the concatenated
    chunk itself, the trunk's own token_in/token_out become the only projection in or out,
    and the mirror (`in_steps: 1, in_dim: 16, out_steps: 8, out_dim: 2`) is the `decoder:`.
    Unlike an mlp codec this needs no `ae_recon`/`sigreg` to hold it up: an exact
    bijection has nothing to collapse.

    Spec: `in_dim`, `out_dim`, `in_steps` (default 1; becomes `raw_steps_per_index`),
    `out_steps` (default 1).
    """

    def __init__(self, spec):
        super().__init__(spec)
        self.in_dim, self.out_dim = int(spec["in_dim"]), int(spec["out_dim"])
        self.in_steps = int(spec.get("in_steps", 1))
        self.out_steps = int(spec.get("out_steps", 1))
        self.raw_steps_per_index = self.in_steps
        if self.in_steps * self.in_dim != self.out_steps * self.out_dim:
            raise ValueError(
                f"reshape moves rows into features and back, so it cannot change the value "
                f"count: {self.in_steps} x {self.in_dim} != {self.out_steps} x {self.out_dim}"
            )

    def forward(self, x):
        x = x.float()
        b, n, d = x.shape
        if d != self.in_dim:
            raise ValueError(f"reshape got {d}-dim rows, not in_dim={self.in_dim}")
        if n % self.in_steps:
            raise ValueError(
                f"reshape got {n} rows, not a multiple of in_steps={self.in_steps}"
            )
        k = n // self.in_steps
        return x.reshape(b, k * self.out_steps, self.out_dim)


class PixelDecoderEncoder(Encoder):
    """Latent tokens back to pixels: (B, steps * tokens_per_step, in_dim) ->
    (B, steps, 3, H, W) images in [0, 1] units (see pixel_decoder.PixelDecoder).

    Chained after the encoder whose representation is being probed (`input: <name>`), or
    named as a `decoder:` by a predict stream, this is the visualization end of the repo:
    it answers what a latent still knows about the frame it came from. Steps are decoded
    INDEPENDENTLY (folded into the batch, as AttentivePoolEncoder pools them), so one index
    step of the source stream becomes one image and the query set never mixes two frames.

    Spec: `in_dim` (the source encoder's dim), `tokens_per_step` (source tokens per index
    step -- 1 for a pooled summary token, the grid area for a patch grid), `img_size` (int
    or [H, W], default 224), `patch_size` (default 16), `hidden_dim` (default 512), `depth`
    (default 4), `num_heads` (default 8), `mlp_ratio` (default 4.0), `frozen` (default
    false).
    """

    def __init__(self, spec):
        super().__init__(spec)
        self.tokens_per_step = int(spec.get("tokens_per_step", 1))
        self.in_dim = int(spec["in_dim"])
        self.decoder = PixelDecoder(
            in_dim=self.in_dim,
            img_size=spec.get("img_size", 224),
            patch_size=int(spec.get("patch_size", 16)),
            hidden_dim=int(spec.get("hidden_dim", 512)),
            depth=int(spec.get("depth", 4)),
            num_heads=int(spec.get("num_heads", 8)),
            mlp_ratio=float(spec.get("mlp_ratio", 4.0)),
        )

    @property
    def img_size(self):
        return self.decoder.img_size

    def forward(self, x):
        b, n, _ = x.shape
        span = self.tokens_per_step
        if n % span:
            raise ValueError(
                f"pixel decoder got {n} tokens, not a multiple of tokens_per_step={span}; "
                f"tokens_per_step must be the source stream's tokens per index step"
            )
        img = self.decoder(x.reshape(b * (n // span), span, -1))
        return img.unflatten(0, (b, n // span))


class SmolVLMEncoder(Encoder):
    """Frozen SmolVLM2 LM prefix: list of B instruction strings -> list of
    `num_layers` (B, S, dim) hidden-state tensors, one per DiT block.
    """

    default_frozen = True

    def forward(self, texts):
        raise NotImplementedError(
            "SmolVLMEncoder is a stub"
        )


class SelectEncoder(Encoder):
    """Keeps the coordinates `dims` of the last axis (a list, or "a..b" inclusive): a goal
    that is part of the state (Push-T's block pose out of the full state), with nothing
    learned. Spec: `dims`."""

    frame_local = True

    def __init__(self, spec):
        super().__init__(spec)
        dims = spec["dims"]
        if isinstance(dims, str):
            lo, hi = (int(v) for v in dims.split(".."))
            dims = list(range(lo, hi + 1))
        self.register_buffer("dims", torch.tensor([int(d) for d in dims]), persistent=False)

    def forward(self, x):
        return x.float().index_select(-1, self.dims)


class DINOv3Encoder(Encoder):
    """A DINOv3 ViT (Simeoni et al. 2025) over (B, T, C, H, W) uint8 frames, through timm,
    whose re-hosted weights are not gated as Meta's Hugging Face repos are. Frozen by
    default. Each frame is encoded on its own (`frame_local`), so a frame's tokens can be
    computed once and served from a frame cache (utils/frame_cache.py) instead.

    A frame is resized to `img_size` [H, W] (each a multiple of the 16-px patch; null
    rounds the frame's own size to the nearest multiple), and its patch grid is average-
    pooled to `pool_grid` [gh, gw]: (B, T * gh * gw, dim) tokens, which the consuming
    stream's `grid` must match. `pool_grid: null` keeps the full patch grid, and
    `pooling: cls` gives the class token alone, (B, T, dim), for a `grid: [1, 1]` stream.

    Spec: `arch` (a timm DINOv3 name: vit_small_patch16_dinov3 21M / vit_small_plus_patch16_dinov3
    29M, distilled / vit_base_patch16_dinov3 86M / ..., default vit_small_plus), `tag` (timm
    pretrained tag, default lvd1689m), `img_size`, `pool_grid`, `pooling` (grid | cls).
    `dim` is the arch's width (384 for the small ones).

    Frame-cache keys: when a batch carries `frame/<field>` (B, R) int64 frame indices in
    place of the field's pixels (dataset `frame_keys:`), the model asks `lookup` for those
    frames' tokens instead of running the backbone (predictive_model._encode).
    """

    default_frozen = True
    frame_local = True

    def __init__(self, spec):
        super().__init__(spec)
        try:
            import timm
        except ImportError as err:
            raise ImportError("DINOv3Encoder needs timm>=1.0.20: uv pip install 'bachelor-thesis[dinov3]'") from err
        arch = spec.get("arch", "vit_small_plus_patch16_dinov3")
        tag = spec.get("tag", "lvd1689m")
        pretrained = spec.get("weights", "pretrained") == "pretrained"
        self.backbone = timm.create_model(f"{arch}.{tag}" if pretrained else arch, pretrained=pretrained,
                                          num_classes=0, dynamic_img_size=True)
        self.dim = self.backbone.embed_dim
        self.patch = self.backbone.patch_embed.patch_size[0]
        self.prefix = self.backbone.num_prefix_tokens
        size = spec.get("img_size")
        self.img_size = tuple(int(v) for v in size) if size else None
        grid = spec.get("pool_grid")
        self.pool_grid = tuple(int(g) for g in grid) if grid else None
        self.pooling = spec.get("pooling", "grid")
        assert self.pooling in ("grid", "cls"), f"unknown pooling '{self.pooling}'"
        cfg = self.backbone.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg.get("mean", _IMAGENET_MEAN)).view(3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg.get("std", _IMAGENET_STD)).view(3, 1, 1))
        self.frame_cache = None

    def frame_size(self, hw):
        """The size a frame of `hw` is encoded at: img_size, or hw rounded to whole patches."""
        if self.img_size:
            return self.img_size
        return tuple(max(self.patch, int(round(v / self.patch)) * self.patch) for v in hw)

    def forward(self, frames):
        if frames.ndim == 4:
            frames = frames.unsqueeze(1)
        B, T = frames.shape[:2]
        x = frames.flatten(0, 1).float()
        if frames.dtype == torch.uint8:
            x = x / 255.0
        size = self.frame_size(x.shape[-2:])
        if tuple(x.shape[-2:]) != size:
            x = F.interpolate(x, size=size, mode="bilinear", antialias=True, align_corners=False)
        x = (x - self.mean) / self.std
        out = self.backbone.forward_features(x)                  # (B*T, prefix + h*w, dim)
        if self.pooling == "cls":
            return out[:, 0].reshape(B, T, self.dim)
        h, w = size[0] // self.patch, size[1] // self.patch
        grid = out[:, self.prefix:].transpose(1, 2).reshape(-1, self.dim, h, w)
        if self.pool_grid:
            grid = F.adaptive_avg_pool2d(grid, self.pool_grid)
        return grid.flatten(2).transpose(1, 2).reshape(B, -1, self.dim)

    def lookup(self, field, index):
        """(B, R) int64 frame indices of `field` -> (B, R * tokens, dim): the cached tokens
        of those frames, as forward would make of them (to fp16 rounding)."""
        if self.frame_cache is None:
            raise ValueError(f"the batch carries frame keys for '{field}' but no frame cache is "
                             f"attached to its encoder (training attaches one; see utils/frame_cache.py)")
        z = self.frame_cache.lookup(field, index, self.mean.device)
        return z.reshape(index.shape[0], -1, z.shape[-1]).to(self.mean.dtype)


_ENCODER_TYPES = {
    "select": SelectEncoder,
    "vit": ViTEncoder,
    "vjepa2": VJEPA2Encoder,
    "levjepa": LeVJEPAEncoder,
    "resnet": ResNetEncoder,
    "dinov3": DINOv3Encoder,
    "attentive_pool": AttentivePoolEncoder,
    "pixel_unshuffle": PixelUnshuffleEncoder,
    "embodiment_linear": EmbodimentLinearEncoder,
    "norm": NormEncoder,
    "mlp": MLPEncoder,
    "reshape": ReshapeEncoder,
    "pixel_decoder": PixelDecoderEncoder,
    "smolvlm": SmolVLMEncoder,
}
