"""Unsloth: FastModel on an HF checkpoint or a GGUF file, with Unsloth's offloaded gradient
checkpointing and its layer offload ("block swap": layers that do not fit the GPU live in
host RAM, then on disk, and are prefetched by hooks around each decoder layer, so a plain
forward/backward loop gets it for free). All Unsloth-specific code lives here.

`algorithm.placement` maps onto Unsloth's controls:

    offload       offload_layers: auto | N layers kept off the GPU | 0
    plan_seq_length  the sequence length `auto` reserves training memory for (null: max_seq_length)
    host_limit    UNSLOTH_OFFLOAD_HOST_LIMIT: host RAM for offloaded layers, the rest on disk
    offload_dir   UNSLOTH_OFFLOAD_DISK_DIR: the disk tier
    compute_device  the GPU that trains (an index); with offload every layer must live on one
                  card, so when several are visible the model is pinned to this one (default 0)
                  and Unsloth's planner is shown only that card while it loads
    device_map    passed through instead, when set
    head_device   where the output head runs (auto offload leaves it on the CPU; a spare GPU
                  such as eryk-pc's 2060 scores tokens far faster)
    env           any other UNSLOTH_* variable, set before CUDA or Unsloth is touched

The agent takes the final hidden states from the decoder stack (forward_hidden) and scores
only the generated tokens through the packed GGUF head (head_logprobs), never materializing
a tokens x vocab tensor. A GGUF loads as a text-only model; `algorithm.vision` adds the frozen
vision tower from the mmproj GGUF (qwen4_vision.py) so episodes keep their images.
"""

import os
import tempfile
from pathlib import Path


def _set_env(cfg):
    placement = cfg.get("placement") or {}
    os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "1"
    if placement.get("host_limit"):
        os.environ["UNSLOTH_OFFLOAD_HOST_LIMIT"] = str(placement["host_limit"])
    if placement.get("offload_dir"):
        Path(str(placement["offload_dir"])).expanduser().mkdir(parents=True, exist_ok=True)
        os.environ["UNSLOTH_OFFLOAD_DISK_DIR"] = str(Path(str(placement["offload_dir"])).expanduser())
    llama_cpp = (cfg.get("gguf_export") or {}).get("llama_cpp")
    if llama_cpp:
        os.environ["UNSLOTH_LLAMA_CPP_PATH"] = str(Path(str(llama_cpp)).expanduser())
        os.environ["UNSLOTH_AUTO_INSTALL"] = "0"
    compile_dir = cfg.get("compile_dir") or Path(tempfile.gettempdir()) / f"unsloth_compiled_cache-{os.getuid()}"
    os.environ["UNSLOTH_COMPILE_LOCATION"] = str(compile_dir)


def load(cfg, dtype):
    _set_env(cfg)
    import torch
    from unsloth import FastModel  # noqa: I001 - must be imported before transformers/peft
    from transformers import AutoProcessor, AutoTokenizer

    placement = cfg.get("placement") or {}
    offload = placement.get("offload", "auto")
    if offload not in (None, "auto"):
        offload = int(offload)
    gc = "unsloth" if cfg.get("gradient_checkpointing", True) else False
    device_map = placement.get("device_map")
    count = torch.cuda.device_count
    if device_map is None and count() > 1:
        compute = int(placement.get("compute_device") or 0)
        torch.cuda.set_device(compute)
        device_map = {"": compute}
        torch.cuda.device_count = lambda: 1
    elif device_map is None and count() == 1:
        device_map = {"": 0}
    kwargs = {}
    if cfg.get("gguf_file"):
        kwargs.update(gguf_file=str(cfg.gguf_file), gguf_packed=bool(cfg.get("gguf_packed", True)))
    try:
        model, tokenizer = FastModel.from_pretrained(
            model_name=str(cfg.model), offload_layers=offload,
            max_seq_length=int(placement.get("plan_seq_length") or cfg.get("max_seq_length", 32768)),
            dtype=dtype, load_in_4bit=bool(cfg.get("quantization") == "nf4"), device_map=device_map,
            use_gradient_checkpointing=gc, trust_remote_code=bool(cfg.get("trust_remote_code", False)), **kwargs)
    finally:
        torch.cuda.device_count = count
    source = cfg.get("processor")
    if source:
        trust = bool(cfg.get("trust_remote_code", False))
        sub = cfg.get("processor_subfolder")
        if sub and not Path(str(source)).expanduser().is_dir():
            from huggingface_hub import snapshot_download

            source = Path(snapshot_download(str(source), allow_patterns=[f"{sub}/*"])) / str(sub)
        elif sub:
            source = Path(str(source)).expanduser() / str(sub)
        auto = AutoTokenizer if cfg.get("text_only", bool(cfg.get("gguf_file"))) else AutoProcessor
        tokenizer = auto.from_pretrained(str(source), trust_remote_code=trust)
    lora = cfg.lora
    if cfg.get("adapter_init"):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(cfg.adapter_init), is_trainable=True)
    else:
        from . import lora_target_names

        targets = lora_target_names(lora) or "all-linear"
        parts = str(lora.get("targets", "attention")).split("+")
        extra = {}
        if lora.get("experts"):
            extra["target_parameters"] = list(lora.get("expert_parameters") or [])
        model = FastModel.get_peft_model(
            model, r=int(lora.r), lora_alpha=int(lora.alpha), lora_dropout=float(lora.get("dropout", 0.0)),
            target_modules=targets, bias="none", use_gradient_checkpointing=gc,
            finetune_vision_layers=bool(lora.get("vision", False)), finetune_language_layers=True,
            finetune_attention_modules="attention" in parts or targets == "all-linear",
            finetune_mlp_modules="mlp" in parts or targets == "all-linear",
            random_state=int(cfg.get("seed", 3407)), **extra)
    if cfg.get("router_fp32"):
        gguf_path = None
        if cfg.get("gguf_file"):
            from huggingface_hub import hf_hub_download

            gguf_path = hf_hub_download(str(cfg.model), str(cfg.gguf_file))
        n, exact = fp32_routers(model, gguf_path, torch.device("cuda", torch.cuda.current_device()))
        print(f"vlm backend unsloth: {n} MoE routers score in fp32 ({exact} with the GGUF's own fp32 weights)")
    head_device = placement.get("head_device")
    if head_device:
        model.get_output_embeddings().to(str(head_device))
    return model, tokenizer


def _fp32_router_forward(self, hidden_states):
    import torch
    import torch.nn.functional as F

    h = hidden_states.reshape(-1, self.hidden_dim)
    weight = self._fp32_weight if self._fp32_weight is not None else self.weight
    with torch.autocast(h.device.type, enabled=False):
        logits = F.linear(h.float(), weight.to(h.device, torch.float32))
        probs = torch.softmax(logits, dim=-1)
        top, idx = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            top = top / top.sum(dim=-1, keepdim=True)
    return logits, top.to(hidden_states.dtype), idx


def _gguf_router_weights(path):
    """{layer: fp32 [experts, hidden]} from a GGUF's blk.N.ffn_gate_inp.weight (stored F32 by llama.cpp)."""
    import gguf
    import torch

    out = {}
    for t in gguf.GGUFReader(path).tensors:
        parts = t.name.split(".")
        if len(parts) == 4 and parts[0] == "blk" and parts[2] == "ffn_gate_inp" and t.tensor_type.name == "F32":
            out[int(parts[1])] = torch.from_numpy(t.data.copy()).float()
    return out


def fp32_routers(model, gguf_path=None, device=None):
    """Score every top-k MoE router (transformers' *TopKRouter) in fp32 with autocast off, as llama.cpp does with
    its F32 ffn_gate_inp, using the GGUF's own fp32 router weights when `gguf_path` is given (the loader keeps
    them in fp16). Under fp16/bf16 autocast the router logits are rounded first, leaving exact ties at the top-k
    boundary (NOTES_determinism.md). Patched per instance, so the checkpoint recompute runs it too; idempotent.
    Returns (routers patched, routers given exact fp32 weights)."""
    import re
    import types

    weights = _gguf_router_weights(gguf_path) if gguf_path else {}
    n = exact = 0
    for name, module in model.named_modules():
        if not (type(module).__name__.endswith("TopKRouter") and hasattr(module, "top_k")):
            continue
        n += 1
        if getattr(module, "_fp32_router", False):
            exact += module._fp32_weight is not None
            continue
        layer = re.search(r"layers\.(\d+)\.", name)
        w = weights.get(int(layer.group(1))) if layer else None
        if w is not None:
            w = w.reshape(module.num_experts, module.hidden_dim).to(device or "cuda")
            exact += 1
        module._fp32_weight = w
        module.forward = types.MethodType(_fp32_router_forward, module)
        module._fp32_router = True
    return n, exact


def head_logprobs(model, hidden, targets):
    """Log-probs of `targets` [n] from final hidden states [n, H] through the output head.
    A GGUF head is packed: reading `.weight` decodes all of it (1 GB) on every access, so
    this goes through Unsloth's vocab-chunked packed-head pass, which returns the target
    logit, the logsumexp and d(logp)/dh in one sweep. None for an ordinary head."""
    from unsloth_zoo.fused_losses.packed_head import packed_lm_head

    head = packed_lm_head(model.get_output_embeddings())
    if head is None:
        return None
    return _PackedHeadLogprob.apply(hidden, targets, head)


def _packed_head_function():
    import torch
    from unsloth_zoo.fused_losses.packed_head import _packed_head_pass, _vocab_chunk

    class PackedHeadLogprob(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden, targets, head):
            n, width = hidden.shape
            chunk = _vocab_chunk(n, int(head.out_features), width, hidden.dtype, hidden.device)
            lse, target, grad = _packed_head_pass(head, hidden, targets, hidden.dtype, chunk, 0.0, 0.0, 0.0,
                                                  ctx.needs_input_grad[0])
            ctx.hidden_dtype = hidden.dtype
            if ctx.needs_input_grad[0]:
                ctx.save_for_backward(grad)
            return target - lse

        @staticmethod
        def backward(ctx, g):
            (grad,) = ctx.saved_tensors
            return (-(g.float().unsqueeze(1) * grad)).to(ctx.hidden_dtype), None, None

    return PackedHeadLogprob


class _LazyFunction:
    def __init__(self, build):
        self.build, self.fn = build, None

    def apply(self, *args):
        if self.fn is None:
            self.fn = self.build()
        return self.fn.apply(*args)


_PackedHeadLogprob = _LazyFunction(_packed_head_function)


def export_gguf(model, tokenizer, directory, exp):
    """Unsloth's LoRA GGUF writer: needs no base safetensors, and fuses the LoRA pairs whose
    base tensors llama.cpp stores fused (attn_qkv_gate, ssm_beta_alpha) into one stacked-A,
    block-diagonal-B pair, rescaled so llama.cpp's alpha / rank stays alpha / r per half."""
    llama_cpp = exp.get("llama_cpp")
    if not llama_cpp:
        print("gguf export skipped: algorithm.gguf_export.llama_cpp is not set")
        return None
    out = Path(directory) / "gguf"
    model.save_pretrained_gguf(str(out), tokenizer, save_method="lora",
                               quantization_method=str(exp.get("outtype_unsloth", "q8_0")))
    files = sorted(out.glob("*.gguf"))
    if not files:
        raise FileNotFoundError(f"save_pretrained_gguf wrote no .gguf into {out}")
    target = Path(directory) / exp.get("filename", "adapter.gguf")
    files[0].replace(target)
    return target


def forward_hidden(model, inputs):
    """Final hidden states [1, T, H] from the decoder stack itself: Unsloth's fused causal-LM
    forward applies the output head over every position (a tokens x vocab tensor), so the
    head is left out here and scores only the generated tokens (head_logprobs)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model(**inputs).last_hidden_state
