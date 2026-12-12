"""Image inputs for Qwen4-35B-A3B (qwen4_exp / qwen4_moe) when the text model comes from a GGUF.

The Unsloth GGUF loader builds the text-only `Qwen4ExpForCausalLM`. This module adds the frozen vision tower
(transformers' own `Qwen4ExpVisionModel`, an unmodified Qwen3-VL ViT + merger) and reproduces the reference
multimodal forward (`Qwen4ExpModel.forward`) around the text model: image features scattered into
`inputs_embeds` at `<|image_pad|>` positions, 3-row M-RoPE `position_ids` from `get_rope_index`, and
`ple_input_ids = input_ids`, so the n-gram (engram) embedding hashes the pad id at image positions exactly as the
reference and llama.cpp do.

Preprocessing follows llama.cpp's mtmd `qwen3vl` path, which the rollout server uses: smart-resize to multiples of
patch * merge (round half to even, min 8 / max 4096 tokens), Pillow bicubic, mean = std = 0.5.

Weights come from the llama.cpp mmproj GGUF (the file llama-server loads with `--mmproj`) or from the HF
safetensors (`model.visual.*`); tower hyperparameters are read from either source.

    vision = Qwen4Vision(Qwen4VisionConfig(weights=".../mmproj-F16.gguf", device="cuda:1"))
    ids, mask = vision.expand_image_pads(ids, images, mask)
    inputs = vision.prepare_inputs(model, torch.tensor([ids]), images)
    out = model(**inputs, use_cache=False)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image

ImageLike = Any


@dataclass
class Qwen4VisionConfig:
    weights: str
    device: str = "cuda"
    dtype: str = "float32"
    out_dtype: str | None = None
    cache: bool = True
    cache_max_items: int = 4096
    cache_device: str = "cpu"
    min_tokens: int = 8
    max_tokens: int = 4096
    image_token_id: int = 248056
    vision_start_token_id: int = 248053
    vision_end_token_id: int = 248054
    attn_implementation: str = "sdpa"
    max_patches_per_batch: int = 16384


def _dtype(name: str | torch.dtype | None) -> torch.dtype | None:
    if name is None or isinstance(name, torch.dtype):
        return name
    return {"float32": torch.float32, "fp32": torch.float32, "float16": torch.float16, "fp16": torch.float16,
            "bfloat16": torch.bfloat16, "bf16": torch.bfloat16}[str(name)]


def _to_pil(image: ImageLike) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, os.PathLike)):
        return Image.open(image).convert("RGB")
    if isinstance(image, torch.Tensor):
        t = image.detach().cpu()
        if t.ndim == 3 and t.shape[0] in (1, 3) and t.shape[-1] not in (1, 3):
            t = t.permute(1, 2, 0)
        if t.dtype.is_floating_point:
            t = (t.clamp(0, 1) * 255).round()
        image = t.to(torch.uint8).numpy()
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255).round().astype(np.uint8) if arr.dtype.kind == "f" else arr.astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, -1)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, -1)
    return Image.fromarray(np.ascontiguousarray(arr[..., :3]))


def _vision_hparams_from_gguf(reader) -> dict:
    def get(key, default=None):
        f = reader.fields.get(key)
        return default if f is None else f.contents()

    patch = int(get("clip.vision.patch_size"))
    return dict(
        depth=int(get("clip.vision.block_count")),
        hidden_size=int(get("clip.vision.embedding_length")),
        intermediate_size=int(get("clip.vision.feed_forward_length")),
        num_heads=int(get("clip.vision.attention.head_count")),
        patch_size=patch,
        spatial_merge_size=int(get("clip.vision.spatial_merge_size", 2)),
        temporal_patch_size=2,
        out_hidden_size=int(get("clip.vision.projection_dim")),
        num_position_embeddings=(int(get("clip.vision.image_size")) // patch) ** 2,
        hidden_act="gelu_pytorch_tanh",
    ), dict(mean=list(get("clip.vision.image_mean", [0.5] * 3)), std=list(get("clip.vision.image_std", [0.5] * 3)))


def _gguf_state_dict(reader, depth: int) -> dict[str, torch.Tensor]:
    raw = {t.name: torch.from_numpy(np.array(t.data)) for t in reader.tensors}
    sd = {
        "patch_embed.proj.weight": torch.stack([raw["v.patch_embd.weight"], raw["v.patch_embd.weight.1"]], dim=2),
        "patch_embed.proj.bias": raw["v.patch_embd.bias"],
        "pos_embed.weight": raw["v.position_embd.weight"],
        "merger.norm.weight": raw["v.post_ln.weight"],
        "merger.norm.bias": raw["v.post_ln.bias"],
        "merger.linear_fc1.weight": raw["mm.0.weight"],
        "merger.linear_fc1.bias": raw["mm.0.bias"],
        "merger.linear_fc2.weight": raw["mm.2.weight"],
        "merger.linear_fc2.bias": raw["mm.2.bias"],
    }
    names = {"ln1": "norm1", "ln2": "norm2", "attn_qkv": "attn.qkv", "attn_out": "attn.proj",
             "ffn_up": "mlp.linear_fc1", "ffn_down": "mlp.linear_fc2"}
    for i in range(depth):
        for src, dst in names.items():
            for kind in ("weight", "bias"):
                sd[f"blocks.{i}.{dst}.{kind}"] = raw[f"v.blk.{i}.{src}.{kind}"]
    return sd


def _resolve_dir(weights: str) -> Path:
    p = Path(weights)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(weights, allow_patterns=["*.json"]))


def _safetensors_source(weights: str) -> tuple[dict, dict, dict[str, torch.Tensor]]:
    from safetensors import safe_open

    root = _resolve_dir(weights)
    config = json.loads((root / "config.json").read_text())
    vision = {k: v for k, v in config["vision_config"].items() if k not in ("model_type", "deepstack_visual_indexes")}
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    keys = [k for k in index if k.startswith(("model.visual.", "visual."))]
    shards = sorted({index[k] for k in keys})
    if not all((root / s).exists() for s in shards):
        from huggingface_hub import hf_hub_download

        for s in shards:
            hf_hub_download(str(weights), s)
        root = _resolve_dir(weights)
    sd = {}
    for s in shards:
        with safe_open(str(root / s), framework="pt") as f:
            for k in f.keys():
                if k in keys:
                    sd[k.split("visual.", 1)[1]] = f.get_tensor(k)
    pre = {}
    pp = root / "preprocessor_config.json"
    if pp.exists():
        j = json.loads(pp.read_text())
        pre = dict(mean=j.get("image_mean", [0.5] * 3), std=j.get("image_std", [0.5] * 3))
    tokens = {k: config[k] for k in ("image_token_id", "vision_start_token_id", "vision_end_token_id") if k in config}
    return vision, {**pre, **tokens}, sd


class Qwen4Vision(torch.nn.Module):
    def __init__(self, cfg: Qwen4VisionConfig):
        super().__init__()
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel

        self.cfg = cfg
        if str(cfg.weights).endswith(".gguf"):
            import gguf

            reader = gguf.GGUFReader(cfg.weights)
            hp, pre = _vision_hparams_from_gguf(reader)
            sd = _gguf_state_dict(reader, hp["depth"])
            del reader
        else:
            hp, pre, sd = _safetensors_source(cfg.weights)
            for k in ("image_token_id", "vision_start_token_id", "vision_end_token_id"):
                if k in pre:
                    setattr(cfg, k, int(pre[k]))
        vcfg = Qwen4ExpVisionConfig(**hp)
        vcfg._attn_implementation = cfg.attn_implementation
        with torch.device("meta"):
            tower = Qwen4ExpVisionModel(vcfg)
        tower.load_state_dict(sd, strict=True, assign=True)
        self.dtype = _dtype(cfg.dtype)
        self.device = torch.device(cfg.device)
        rope = tower.rotary_pos_emb
        inv_freq, _ = rope.compute_axial_rope_parameters(vcfg)
        rope.inv_freq = inv_freq
        rope.original_inv_freq = inv_freq.clone()
        self.tower = tower.to(device=self.device, dtype=self.dtype).eval().requires_grad_(False)
        self.patch = vcfg.patch_size
        self.merge = vcfg.spatial_merge_size
        self.temporal = vcfg.temporal_patch_size
        self.out_hidden = vcfg.out_hidden_size
        self.mean = np.asarray(pre.get("mean", [0.5] * 3), np.float32)
        self.std = np.asarray(pre.get("std", [0.5] * 3), np.float32)
        self._cache: OrderedDict[bytes, torch.Tensor] = OrderedDict()

    def resized_size(self, height: int, width: int) -> tuple[int, int]:
        f = self.patch * self.merge
        lo, hi = self.cfg.min_tokens * f * f, self.cfg.max_tokens * f * f
        h_bar = max(f, int(round(height / f)) * f)
        w_bar = max(f, int(round(width / f)) * f)
        if h_bar * w_bar > hi:
            beta = math.sqrt(height * width / hi)
            h_bar = max(f, int(math.floor(height / beta / f)) * f)
            w_bar = max(f, int(math.floor(width / beta / f)) * f)
        elif h_bar * w_bar < lo:
            beta = math.sqrt(lo / (height * width))
            h_bar = int(math.ceil(height * beta / f)) * f
            w_bar = int(math.ceil(width * beta / f)) * f
        return h_bar, w_bar

    def num_image_tokens(self, height: int, width: int) -> int:
        h, w = self.resized_size(height, width)
        return (h // self.patch // self.merge) * (w // self.patch // self.merge)

    def _image_size(self, image: ImageLike) -> tuple[int, int]:
        if isinstance(image, Image.Image):
            return image.height, image.width
        if isinstance(image, torch.Tensor) and image.ndim == 3 and image.shape[0] in (1, 3) and image.shape[-1] not in (1, 3):
            return int(image.shape[1]), int(image.shape[2])
        if isinstance(image, (str, os.PathLike)):
            with Image.open(image) as im:
                return im.height, im.width
        a = np.asarray(image)
        return int(a.shape[0]), int(a.shape[1])

    def preprocess(self, image: ImageLike) -> tuple[torch.Tensor, torch.Tensor]:
        pil = _to_pil(image)
        h, w = self.resized_size(pil.height, pil.width)
        if (h, w) != (pil.height, pil.width):
            pil = pil.resize((w, h), Image.BICUBIC)
        x = (np.asarray(pil, np.float32) / 255.0 - self.mean) / self.std
        x = torch.from_numpy(x).permute(2, 0, 1)
        gh, gw, p, m, t = h // self.patch, w // self.patch, self.patch, self.merge, self.temporal
        x = x[None].expand(t, -1, -1, -1)
        x = x.reshape(t, 3, gh // m, m, p, gw // m, m, p).permute(2, 5, 3, 6, 1, 0, 4, 7)
        pixel_values = x.reshape(gh * gw, 3 * t * p * p)
        return pixel_values, torch.tensor([[1, gh, gw]])

    def _key(self, image: ImageLike) -> bytes:
        if isinstance(image, (str, os.PathLike)):
            return hashlib.blake2b(str(Path(image).resolve()).encode() + Path(image).read_bytes(), digest_size=16).digest()
        arr = np.ascontiguousarray(np.asarray(_to_pil(image)))
        return hashlib.blake2b(arr.tobytes() + str(arr.shape).encode(), digest_size=16).digest()

    @torch.no_grad()
    def _run_tower(self, items: list[tuple[torch.Tensor, torch.Tensor]]) -> list[torch.Tensor]:
        pv = torch.cat([p for p, _ in items]).to(self.device, self.dtype)
        grid = torch.cat([g for _, g in items]).to(self.device)
        out = self.tower(pv, grid_thw=grid).pooler_output
        sizes = (grid.prod(-1) // self.merge**2).tolist()
        return list(torch.split(out, sizes))

    @torch.no_grad()
    def encode(self, images: Sequence[ImageLike]) -> list[torch.Tensor]:
        results: list[torch.Tensor | None] = [None] * len(images)
        keys = [self._key(im) for im in images] if self.cfg.cache else [None] * len(images)
        todo = []
        for i, k in enumerate(keys):
            if k is not None and k in self._cache:
                self._cache.move_to_end(k)
                results[i] = self._cache[k]
            else:
                todo.append(i)
        batch, n = [], 0
        for j, i in enumerate(todo):
            item = self.preprocess(images[i])
            batch.append((i, item))
            n += item[0].shape[0]
            if n >= self.cfg.max_patches_per_batch or j == len(todo) - 1:
                for (idx, _), feat in zip(batch, self._run_tower([b for _, b in batch])):
                    results[idx] = feat
                    if keys[idx] is not None:
                        self._cache[keys[idx]] = feat.to(self.cfg.cache_device)
                        if len(self._cache) > self.cfg.cache_max_items:
                            self._cache.popitem(last=False)
                batch, n = [], 0
        return results

    def clear_cache(self) -> None:
        self._cache.clear()

    def expand_image_pads(self, input_ids: Sequence[int], images: Sequence[ImageLike], *aligned: Sequence) -> Any:
        pad = self.cfg.image_token_id
        counts = [self.num_image_tokens(*self._image_size(im)) for im in images]
        n_pads = sum(1 for t in input_ids if int(t) == pad)
        if n_pads == sum(counts) and n_pads != len(images):
            out = [list(input_ids), *[list(a) for a in aligned]]
            return out if aligned else out[0]
        if n_pads != len(images):
            raise ValueError(f"{n_pads} image pad tokens for {len(images)} images")
        it = iter(counts)
        out = [[] for _ in range(1 + len(aligned))]
        for pos, t in enumerate(input_ids):
            reps = next(it) if int(t) == pad else 1
            out[0].extend([int(t)] * reps)
            for o, a in zip(out[1:], aligned):
                o.extend([a[pos]] * reps)
        return out if aligned else out[0]

    def rope_index(self, input_ids: torch.Tensor, grids: Sequence[tuple[int, int]],
                   attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        pad = self.cfg.image_token_id
        B, L = input_ids.shape
        pos = torch.zeros(3, B, L, dtype=torch.long)
        grid_iter = iter(grids)
        ids_cpu = input_ids.cpu()
        mask_cpu = None if attention_mask is None else attention_mask.cpu().bool()
        for b in range(B):
            valid = torch.arange(L) if mask_cpu is None else mask_cpu[b].nonzero()[:, 0]
            seq = ids_cpu[b, valid].tolist()
            rows, cur, i = [], 0, 0
            while i < len(seq):
                if seq[i] == pad:
                    gh, gw = next(grid_iter)
                    n = gh * gw
                    if seq[i:i + n] != [pad] * n:
                        raise ValueError("image pad run does not match the image's token count")
                    hh, ww = torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing="ij")
                    rows.append(torch.stack([torch.full((n,), cur), hh.flatten() + cur, ww.flatten() + cur]))
                    cur += max(gh, gw)
                    i += n
                else:
                    j = i
                    while j < len(seq) and seq[j] != pad:
                        j += 1
                    rows.append(torch.arange(cur, cur + j - i).expand(3, -1))
                    cur += j - i
                    i = j
            pos[:, b, valid] = torch.cat(rows, 1) if rows else pos[:, b, valid]
        return pos.to(input_ids.device)

    def prepare_inputs(self, model: torch.nn.Module, input_ids: torch.Tensor, images: Sequence[ImageLike],
                       attention_mask: torch.Tensor | None = None, device: str | torch.device | None = None,
                       dtype: str | torch.dtype | None = None) -> dict[str, torch.Tensor]:
        if input_ids.ndim == 1:
            input_ids = input_ids[None]
        embed = model.get_input_embeddings()
        if device is None:
            device = next((p.device for p in model.parameters() if p.device.type == "cuda"), embed.weight.device)
        dtype = _dtype(dtype or self.cfg.out_dtype) or embed.weight.dtype
        device = torch.device(device)
        inputs_embeds = embed(input_ids.to(embed.weight.device)).to(device, dtype)
        grids = []
        if images:
            feats = self.encode(images)
            grids = [self._llm_grid(im) for im in images]
            mask = (input_ids == self.cfg.image_token_id).to(device)
            n = int(mask.sum())
            total = sum(f.shape[0] for f in feats)
            if n != total:
                raise ValueError(f"{n} image pad tokens but {total} image features; expand pads first")
            feats = torch.cat([f.to(device, dtype) for f in feats])
            inputs_embeds = inputs_embeds.masked_scatter(mask[..., None], feats)
        if torch.is_grad_enabled() and not inputs_embeds.requires_grad:
            inputs_embeds.requires_grad_(True)
        out = dict(
            inputs_embeds=inputs_embeds,
            position_ids=self.rope_index(input_ids, grids, attention_mask).to(device),
            ple_input_ids=input_ids.to(device),
        )
        if attention_mask is not None:
            out["attention_mask"] = attention_mask.to(device)
        return out

    def _llm_grid(self, image: ImageLike) -> tuple[int, int]:
        h, w = self.resized_size(*self._image_size(image))
        f = self.patch * self.merge
        return h // f, w // f
