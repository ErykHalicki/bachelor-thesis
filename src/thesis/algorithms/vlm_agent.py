"""The code-writing agent as a trainable policy: a vision-language model with a LoRA
adapter, scoring the tokens it generated in recorded episodes.

It knows nothing about critics, datasets or update rules by name. A sample is one episode
as OpenAI-format messages (datasets/agent_transcripts.py builds them); `encode` renders it
with the model's own chat template and tags every generated token with its assistant turn;
`token_logprobs` scores those tokens; `loss` hands them, with the advantages and the
preparation pass's log-probs carried in the batch, to the configured objective
(vlm_objectives.py).

Rendering is template-agnostic: a turn's generated tokens are what rendering the chat
through that turn adds to rendering it up to the turn's generation prompt, with the
trailing whitespace the template appends after the end-of-turn token left out. That needs
a template that renders each prefix of the chat as a prefix of the whole (true when it
keeps every turn's reasoning, which it must: the model was trained on what it generated).
Images are rendered as one placeholder token each and expanded to the vision tower's patch
count afterwards (the Qwen-VL convention: grid_thw.prod() // merge_size**2 tokens). A text
model with a separate vision tower (backend `vision`, the Qwen4 GGUF) gets its images as
input embeddings from that tower instead, computed once per image and cached.

Placement, precision and LoRA come from the backend (vlm_backends/).
"""

import contextlib
import inspect
import json
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .base import BaseAlgorithm
from .vlm_backends import build_backend, lora_off, resolve_dtype
from .vlm_objectives import get_objective, objective_loss


def _ids(out):
    if hasattr(out, "keys") and "input_ids" in out:
        out = out["input_ids"]
    if hasattr(out, "tolist"):
        out = out.tolist()
    if out and isinstance(out[0], list):
        out = out[0]
    return [int(t) for t in out]


def _trim_trailing(span, tokenizer):
    end = len(span)
    while end > 0 and tokenizer.decode([span[end - 1]]).strip() == "":
        end -= 1
    return span[:end]


def _common_prefix(a, b):
    """Length of the common prefix of two token lists. A generation prompt can end in a
    token that merges with the turn's first one ("\n" + "\n"), so the turn starts where
    the two renders part."""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def _images_of(messages):
    out = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            out += [c["image"] for c in content if isinstance(c, dict) and c.get("type") == "image"]
    return out


class VLMAgent(BaseAlgorithm):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.objective_cfg = cfg.objective
        backend = build_backend(cfg)
        model, processor = backend["model"], backend["processor"]
        self.model = model
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self._forward_hidden = backend["forward_hidden"]
        self._backend_head_logprobs = backend.get("head_logprobs")
        self._backend_export_gguf = backend.get("export_gguf")
        self.vision = backend["vision"]
        stray = [(n, p) for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
        if stray:
            print(f"VLMAgent: freezing {len(stray)} non-LoRA tensors the backend left trainable "
                  f"({sum(p.numel() for _, p in stray) / 1e6:.0f}M params, e.g. {[n for n, _ in stray[:3]]})")
            for _, p in stray:
                p.requires_grad_(False)
        self.dtype = resolve_dtype(cfg.get("precision", "auto"))
        template = cfg.get("template") or {}
        self.reasoning_key = template.get("reasoning_key", "reasoning_content")
        self.tool_arguments = template.get("tool_arguments", "dict")
        self.template_kwargs = dict(template.get("kwargs") or {})
        self.chat_template = None
        if template.get("chat_template"):
            path = Path(str(template["chat_template"])).expanduser()
            if not path.is_absolute():
                path = Path(__file__).resolve().parents[3] / path
            self.chat_template = path.read_text()
        self.logprob_chunk = int(cfg.get("logprob_chunk", 1024))
        image_token = template.get("image_token") or getattr(processor, "image_token", None) or "<|image_pad|>"
        self.image_token_id = self.tokenizer.convert_tokens_to_ids(image_token)
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        self._takes_mm_types = "mm_token_type_ids" in inspect.signature(base.forward).parameters

    def optim_params(self, lr=None):
        return [p for p in self.model.parameters() if p.requires_grad]

    def summary(self):
        trainable = sum(p.numel() for p in self.optim_params())
        return {"params/trainable": trainable, "params/total": sum(p.numel() for p in self.parameters())}

    # rendering

    def _chat(self, messages):
        """Messages as the template expects them: reasoning under `reasoning_key`, tool
        call arguments as dicts or strings, no None fields."""
        out = []
        for m in messages:
            m = {k: v for k, v in m.items() if v is not None}
            if m.get("role") == "assistant":
                m.setdefault("content", "")
                if "reasoning" in m:
                    m[self.reasoning_key] = m.pop("reasoning")
                if m.get("tool_calls"):
                    calls = []
                    for c in m["tool_calls"]:
                        fn = dict(c.get("function", c))
                        args = fn.get("arguments")
                        if self.tool_arguments == "dict" and isinstance(args, str):
                            fn["arguments"] = json.loads(args) if args.strip() else {}
                        elif self.tool_arguments == "string" and not isinstance(args, str):
                            fn["arguments"] = json.dumps(args)
                        calls.append({"type": "function", "function": fn})
                    m["tool_calls"] = calls
            out.append(m)
        return out

    def _render(self, messages, tools, generation):
        kwargs = dict(self.template_kwargs)
        if self.chat_template is not None:
            kwargs["chat_template"] = self.chat_template
        elif getattr(self.tokenizer, "chat_template", None) is None and getattr(self.processor, "chat_template", None):
            kwargs["chat_template"] = self.processor.chat_template
        return _ids(self.tokenizer.apply_chat_template(
            messages, tools=tools or None, add_generation_prompt=generation, tokenize=True, **kwargs))

    def encode(self, sample, max_tokens=None):
        """Model inputs for one episode, with every generated token tagged by its turn.

        Returns {input_ids [T], turn [T] (-1 off the generated tokens), n_turns, length,
        pixel_values, image_grid_thw, turn_tokens [n_turns], fit_turns}. `fit_turns` is how
        many leading turns fit in `max_tokens` when cut at a turn boundary (all of them when
        it fits, 0 when not even the first does)."""
        msgs = self._chat(sample["messages"])
        tools = sample.get("tools")
        starts = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
        full = self._render(msgs, tools, False)
        spans, cuts = [], []
        for i in starts:
            pre = self._render(msgs[:i], tools, True)
            post = self._render(msgs[:i + 1], tools, False)
            c = _common_prefix(pre, post)
            span = _trim_trailing(post[c:], self.tokenizer)
            if len(pre) - c > 2 or full[:c + len(span)] != post[:c + len(span)]:
                raise ValueError(
                    f"the chat template does not render the episode's prefixes as prefixes of it "
                    f"(assistant message {i} of {sample.get('episode')}); it likely drops earlier "
                    f"reasoning. Set algorithm.template.kwargs (e.g. preserve_thinking: true) or "
                    f"another template")
            spans.append((c, c + len(span)))
            cuts.append(len(self._render(msgs[:i], tools, False)))

        images = _images_of(msgs)
        pads = [p for p, t in enumerate(full) if t == self.image_token_id]
        if len(pads) != len(images):
            raise ValueError(f"{len(images)} images but {len(pads)} image placeholders in the render "
                             f"(template.image_token={self.image_token_id})")
        vision = {}
        counts = []
        if images and getattr(self, "vision", None) is not None:
            counts = [self.vision.num_image_tokens(im.height, im.width) for im in images]
            vision = {"images": images}
        elif images:
            ip = self.processor.image_processor
            vision = dict(ip(images=images, return_tensors="pt"))
            merge = int(getattr(ip, "merge_size", 1) or 1)
            counts = [int(g.prod()) // merge ** 2 for g in vision["image_grid_thw"]]

        def expanded(pos):
            return pos + sum(c - 1 for p, c in zip(pads, counts) if p < pos)

        ids, turn = [], []
        span_of = {}
        for t, (a, b) in enumerate(spans):
            for p in range(a, b):
                span_of[p] = t
        count_at = dict(zip(pads, counts))
        for p, tok in enumerate(full):
            n = count_at.get(p, 1)
            ids += [tok] * n
            turn += [span_of.get(p, -1)] * n
        length = len(ids)
        fit = len(spans)
        if max_tokens is not None and length > int(max_tokens):
            fit = 0
            for k in range(len(spans) - 1, 0, -1):
                if expanded(cuts[k]) <= int(max_tokens):
                    fit = k
                    break
        turn_t = torch.tensor(turn, dtype=torch.long)
        out = {"input_ids": torch.tensor(ids, dtype=torch.long), "turn": turn_t, "n_turns": len(spans),
               "length": length, "fit_turns": fit,
               "turn_tokens": torch.bincount(turn_t[turn_t >= 0], minlength=len(spans))}
        out.update({k: v for k, v in vision.items() if k in ("pixel_values", "image_grid_thw", "images")})
        return out

    # scoring

    def _device(self):
        w = self.model.get_input_embeddings().weight
        if w.device.type in ("meta", "cpu") and torch.cuda.is_available():
            return torch.device("cuda", 0)
        return w.device

    def _model_inputs(self, batch):
        if getattr(self, "vision", None) is not None:
            inputs = self.vision.prepare_inputs(self.model, batch["input_ids"][None], batch.get("images") or [])
            inputs["use_cache"] = False
            return inputs
        dev = self._device()
        ids = batch["input_ids"].to(dev)[None]
        inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "use_cache": False}
        if "pixel_values" in batch:
            inputs["pixel_values"] = batch["pixel_values"].to(dev, self.dtype)
            inputs["image_grid_thw"] = batch["image_grid_thw"].to(dev)
            if self._takes_mm_types:
                inputs["mm_token_type_ids"] = (ids == self.image_token_id).long()
        return inputs

    def _hidden(self, inputs):
        if self._forward_hidden is not None:
            return self._forward_hidden(self.model, inputs)
        head = self.model.get_output_embeddings()
        head.forward = lambda x: x
        try:
            return self.model(**inputs).logits
        finally:
            del head.forward

    def _head_logprobs(self, h, targets, with_entropy):
        head = self.model.get_output_embeddings()
        logits = type(head).forward(head, h).float()
        logp_all = F.log_softmax(logits, dim=-1)
        logp = logp_all.gather(-1, targets[:, None])[:, 0]
        if not with_entropy:
            return logp, torch.zeros_like(logp)
        return logp, -(logp_all.exp() * logp_all).sum(-1)

    def token_logprobs(self, batch, adapter=True, entropy=False):
        """Log-probs of every generated token of one encoded episode, laid out [turns,
        tokens] with a mask. adapter=False scores with the starting model (the reference)."""
        inputs = self._model_inputs(batch)
        off = contextlib.nullcontext() if adapter else lora_off(self.model)
        dev = next(v.device for v in inputs.values() if torch.is_tensor(v))
        amp = torch.autocast(dev.type, dtype=self.dtype, enabled=self.dtype != torch.float32)
        with off, amp:
            hidden = self._hidden(inputs)
        turn = batch["turn"].to(hidden.device)
        pos = torch.nonzero(turn >= 0)[:, 0]
        pos = pos[pos > 0]
        head = self.model.get_output_embeddings()
        hdev = next((t.device for t in [*head.parameters(), *head.buffers()] if t.device.type != "meta"), hidden.device)
        h = hidden[0, pos - 1].to(hdev)
        targets = batch["input_ids"].to(hdev)[pos.to(hdev)]
        custom = getattr(self, "_backend_head_logprobs", None)
        if custom is not None and len(pos):
            if entropy:
                raise ValueError("this backend's output head gives log-probs only: set entropy_coef 0 and log_entropy false")
            logp = custom(self.model, h, targets)
            if logp is not None:
                logp = logp.float()
                return self.pack(logp, torch.zeros_like(logp), turn[pos].cpu(), batch["n_turns"])
        logps, ents = [], []
        for a in range(0, len(pos), self.logprob_chunk):
            hc, tc = h[a:a + self.logprob_chunk], targets[a:a + self.logprob_chunk]
            with torch.autocast(hdev.type, dtype=self.dtype, enabled=self.dtype != torch.float32):
                if torch.is_grad_enabled():
                    lp, en = checkpoint(self._head_logprobs, hc, tc, entropy, use_reentrant=False)
                else:
                    lp, en = self._head_logprobs(hc, tc, entropy)
            logps.append(lp)
            ents.append(en)
        logp = torch.cat(logps) if logps else h.new_zeros(0, dtype=torch.float32)
        ent = torch.cat(ents) if ents else logp
        return self.pack(logp, ent, turn[pos].cpu(), batch["n_turns"])

    @staticmethod
    def pack(logp, ent, tok_turn, n_turns):
        """Flat per-token values with their turn ids to [turns, tokens] plus a mask."""
        counts = torch.bincount(tok_turn, minlength=n_turns)
        width = int(counts.max()) if len(counts) else 0
        slot = torch.zeros_like(tok_turn)
        seen = torch.zeros(n_turns, dtype=torch.long)
        for i, t in enumerate(tok_turn.tolist()):
            slot[i] = seen[t]
            seen[t] += 1
        dev = logp.device
        out = logp.new_zeros(n_turns, width)
        ent_out = logp.new_zeros(n_turns, width)
        mask = torch.zeros(n_turns, width, dtype=torch.bool, device=dev)
        idx = (tok_turn.to(dev), slot.to(dev))
        out = out.index_put(idx, logp)
        ent_out = ent_out.index_put(idx, ent.to(logp.dtype))
        mask[idx] = True
        return {"logp": out, "entropy": ent_out, "mask": mask}

    def loss(self, batch):
        """The objective on one encoded episode. The batch carries `adv` [n_turns] and,
        when the objective needs them, `logp_old` / `logp_ref` [turns, tokens] from the
        preparation pass."""
        cfg = self.objective_cfg
        want_entropy = float(cfg.get("entropy_coef") or 0.0) > 0 or bool(cfg.get("log_entropy", False))
        out = self.token_logprobs(batch, adapter=True, entropy=want_entropy)
        dev = out["logp"].device
        adv = batch["adv"].to(dev, torch.float32)[:, None].expand_as(out["logp"])
        old = batch.get("logp_old")
        ref = batch.get("logp_ref")
        loss, metrics = objective_loss(out["logp"], None if old is None else old.to(dev),
                                       None if ref is None else ref.to(dev), adv, out["mask"], cfg,
                                       entropy=out["entropy"] if want_entropy else None)
        return {"loss": loss, **metrics}

    def needs_old(self):
        return get_objective(self.objective_cfg).needs_old

    # saving

    def save_adapter(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(directory))
        return directory

    def export_gguf_adapter(self, directory):
        """A GGUF LoRA for `llama-server --lora`. The backend's own writer when it has one
        (Unsloth: no base weights needed), else llama.cpp's convert_lora_to_gguf.py on the saved
        PEFT adapter in `directory`, with `gguf_export.base` (config files only) as the base."""
        exp = self.cfg.get("gguf_export") or {}
        if self._backend_export_gguf is not None:
            return self._backend_export_gguf(self.model, self.tokenizer, directory, exp)
        llama_cpp = exp.get("llama_cpp")
        if not llama_cpp:
            print("gguf export skipped: algorithm.gguf_export.llama_cpp is not set")
            return None
        converter = Path(str(llama_cpp)).expanduser() / "convert_lora_to_gguf.py"
        base = exp.get("base") or self.cfg.get("base_config") or self.cfg.model
        if not Path(str(base)).expanduser().is_dir():
            from huggingface_hub import snapshot_download

            base = snapshot_download(str(base), allow_patterns=["*.json", "*.py", "*.model", "*.txt", "*.jinja"])
        out = Path(directory) / exp.get("filename", "adapter.gguf")
        cmd = [sys.executable, str(converter), "--base", str(Path(str(base)).expanduser()), "--outfile", str(out),
               "--outtype", str(exp.get("outtype", "f16")), str(directory)]
        print("gguf export:", " ".join(cmd))
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"convert_lora_to_gguf.py exited {result.returncode}:\n"
                               f"{result.stdout[-3000:]}\n{result.stderr[-3000:]}")
        return out
