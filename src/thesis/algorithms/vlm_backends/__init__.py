"""Backends for the VLM agent: each loads the base model, places it on the machine's
devices (`algorithm.placement`) and attaches the LoRA adapter, returning (model, processor).

    hf        transformers + PEFT, optionally bitsandbytes NF4; any model transformers loads
    unsloth   Unsloth's FastVisionModel on an HF checkpoint or a GGUF file, with its layer
              offload; all Unsloth-specific code lives in unsloth.py

A backend module may also define `forward_hidden(model, inputs)`, returning the final hidden
states [1, T, H] instead of logits; without one the agent gets them by making the output
head an identity for the forward pass; and `head_logprobs(model, hidden, targets)`, scoring
tokens through an output head that is not a plain linear layer (None falls back to it).

`algorithm.vision` adds a separate frozen vision tower for a text model loaded without one
(the Qwen4 GGUF): qwen4_vision.py turns images into input embeddings, M-RoPE positions and
engram ids. Its device is `placement.vision_device` (null: the text model's first GPU).

`placement.env` is set before anything touches CUDA, so it can also reorder the visible
devices (CUDA_VISIBLE_DEVICES) on a machine whose fastest card is not first.

`placement.plan` (offload_plan.py) derives the UNSLOTH_* knobs for long episodes from
`placement.plan_seq_length`, the longest episode the run may contain: checkpoints in GPU and
host memory, and the layers that no longer fit in RAM read from disk. Anything already in the
environment or in `placement.env` wins over the plan.
"""

import contextlib
import os
from pathlib import Path

import re

import torch

ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkvz", "in_proj_qkv", "in_proj_z",
             "in_proj_ba", "in_proj_a", "in_proj_b", "out_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]


def placement_plan(cfg):
    """The offload plan for `placement.plan_seq_length`, or {} without `placement.plan`."""
    placement = cfg.get("placement") or {}
    if placement.get("plan") is None:
        return {}
    from .offload_plan import plan
    tokens = int(placement.get("plan_seq_length") or cfg.get("max_seq_length", 32768))
    overrides = {str(k): v for k, v in dict(placement["plan"]).items()}
    if "stash_dir" not in overrides and placement.get("offload_dir"):
        overrides["stash_dir"] = str(Path(str(placement["offload_dir"])).expanduser() / "gc_stash")
    return plan(tokens, **overrides)


def build_backend(cfg):
    """{model, processor, forward_hidden, vision} for `algorithm`."""
    env = (cfg.get("placement") or {}).get("env") or {}
    if "CUDA_VISIBLE_DEVICES" in env and torch.cuda.is_initialized():
        raise RuntimeError("placement.env sets CUDA_VISIBLE_DEVICES, but CUDA was already initialized; "
                           "build the agent before anything touches the GPU")
    for key, value in env.items():
        os.environ[str(key)] = str(value)
    for key, value in placement_plan(cfg).get("env", {}).items():
        os.environ.setdefault(key, value)
    name = cfg.get("backend", "hf")
    if name == "hf":
        from . import hf as module
    elif name == "unsloth":
        from . import unsloth as module
    else:
        raise ValueError(f"unknown algorithm.backend '{name}' (hf | unsloth)")
    vision = build_vision(cfg)
    model, processor = module.load(cfg, resolve_dtype(cfg.get("precision", "auto")))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"vlm backend {name}: {trainable / 1e6:.1f}M trainable parameters")
    cap = (cfg.get("lora") or {}).get("max_trainable")
    if cap is not None and trainable > float(cap):
        raise ValueError(f"{trainable / 1e6:.1f}M trainable parameters, over lora.max_trainable "
                         f"({float(cap) / 1e6:.1f}M): the LoRA targets reached more than intended")
    return {"model": model, "processor": processor, "forward_hidden": getattr(module, "forward_hidden", None),
            "head_logprobs": getattr(module, "head_logprobs", None),
            "export_gguf": getattr(module, "export_gguf", None), "vision": vision}


@contextlib.contextmanager
def lora_off(model):
    """The reference model: every lora_B weight zeroed in place, then restored, so the pass
    runs the policy's exact code path (same modules, kernels, offload hooks and LoRA branch)
    and differs only by the zero delta. Neither peft's disable_adapter nor setting the LoRA
    scaling to 0 does that on Unsloth's GGUF model: both measured kl_ref ~0.015 against the
    policy at lora_B == 0, where the policy path agrees with itself to ~1e-7."""
    import torch

    saved = [(p, p.detach().clone()) for n, p in model.named_parameters() if "lora_B" in n]
    with torch.no_grad():
        for p, _ in saved:
            p.zero_()
    try:
        yield
    finally:
        with torch.no_grad():
            for p, v in saved:
                p.copy_(v)
        if not all(torch.equal(p, v) for p, v in saved):
            raise RuntimeError("lora_off: lora_B weights were not restored")


def build_vision(cfg):
    """The separate vision tower, built before the text model (its CPU staging is transient)."""
    vision = cfg.get("vision")
    if not vision or not vision.get("weights"):
        return None
    from .qwen4_vision import Qwen4Vision, Qwen4VisionConfig

    weights = str(vision["weights"])
    if vision.get("file"):
        from huggingface_hub import hf_hub_download

        weights = hf_hub_download(weights, str(vision["file"]))
    placement = cfg.get("placement") or {}
    device = placement.get("vision_device")
    if device is None:
        device = f"cuda:{int(placement.get('compute_device') or 0)}" if torch.cuda.is_available() else "cpu"
    return Qwen4Vision(Qwen4VisionConfig(weights=weights, device=str(device), dtype=str(vision.get("dtype", "float32")),
                                         cache=bool(vision.get("cache", True))))


def resolve_dtype(precision):
    """bf16 where every visible GPU has it natively (sm_80+), else fp16; fp32 on CPU."""
    if precision in (None, "auto"):
        if not torch.cuda.is_available():
            return torch.float32
        majors = [torch.cuda.get_device_capability(i)[0] for i in range(torch.cuda.device_count())]
        return torch.bfloat16 if min(majors) >= 8 else torch.float16
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32,
            "no": torch.float32}[str(precision)]


def lora_target_names(lora):
    """The module-name suffixes `lora.targets` (attention | attention+mlp | all) selects."""
    targets = lora.get("targets", "attention+mlp")
    names = {"attention": lora.get("attention_modules") or ATTENTION,
             "mlp": lora.get("mlp_modules") or MLP}
    if targets == "all":
        return None
    parts = targets.split("+")
    unknown = set(parts) - set(names)
    if unknown:
        raise ValueError(f"unknown lora.targets part(s) {sorted(unknown)} (attention | attention+mlp | all)")
    return [n for p in parts for n in names[p]]


def lora_target_regex(lora):
    """A PEFT `target_modules` regex: the selected linear layers of the language model,
    and of the vision tower only when `lora.vision` is on."""
    names = lora_target_names(lora)
    suffix = r"[^.]+" if names is None else "(" + "|".join(re.escape(n) for n in names) + ")"
    skip = "" if lora.get("vision", False) else r"(?!.*(visual|vision|image_encoder|mm_projector|merger))"
    return rf"^{skip}.*\.{suffix}$"


def placement_kwargs(placement):
    """from_pretrained kwargs for `algorithm.placement`: null puts everything on the GPU(s)."""
    if not placement or not placement.get("max_memory"):
        return {"device_map": "auto" if torch.cuda.device_count() > 1 else ({"": 0} if torch.cuda.is_available() else None)}
    max_memory = {(int(k) if str(k).isdigit() else str(k)): str(v) for k, v in placement["max_memory"].items()}
    kwargs = {"device_map": "auto", "max_memory": max_memory}
    if placement.get("offload_dir"):
        kwargs["offload_folder"] = str(placement["offload_dir"])
    return kwargs
