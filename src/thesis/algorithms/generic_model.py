"""Generic ViT predictor: one transformer over configurable token streams.

The conditioning/predict spec fully describes the model's interface; stream names are arbitrary
keys. Each predicted stream declares how it is produced, and that is the only paradigm-specific
thing in the model:

    flow    the stream's tokens enter as noise x_t and leave as a velocity; target = x1 - x0.
            A flow-matching DiT.
    direct  the stream adds no tokens: it names an `input` token stream, reads a head off that
            stream's token slice, and regresses the encoded value at its own `index`; the two
            windows are equal length and paired positionally, so input position i predicts
            target i. Autoregressive next-latent regression (LeWorldModel).

Mixing both in one `predict:` block is allowed.

    conditioning:
      video:  { dim: 192, index: "-2..0", grid: [1, 1] }   # via: tokens (default)
      state:  { dim: 6, via: cross }                       # cross-attention source
      action: { dim: 2, via: cond, index: "-2..0" }        # per-frame AdaLN conditioning
    predict:
      video:  { type: direct, input: video, dim: 192, index: "-1..1" }
      action: { type: flow, dim: 2, index: "0..47", fps: 30, block_size: 2 }

Token streams (via: tokens) and flow streams are laid out on one shared time axis in declaration
order, conditioning before predicted. Token counts, RoPE positions and the block-causal mask all
derive from each stream's index/fps/grid/block_size.

Attention is unmasked by default (`model.causal: false`, `model.clean_attends_noisy: true`), so
`block_size` only means something once `causal: true` is set. A `direct` stream requires it: its
input window overlaps its own target window, so unmasked the token at index i reads the clean
encoded observation at i + 1, the very value it is trained to predict.

AdaLN conditioning is a concatenation of fixed slots (timestep first when any stream is flow,
then one per `via: cond` stream), zeroed where a slot does not apply -- in particular the
timestep slot on the tokens of any direct stream's `input`, so `t` never reaches the direct
path. With no cond and no direct streams the cond stays (B, model_dim).

A predicted stream's projections into and out of the trunk are `token_in`/`token_out`:
DreamZero's MLP pair by default -- action, state and vision-latent tokens alike, whether flow
or direct -- which concatenates the timestep onto the tokens at the input. adaLN
(InputLayer/FinalLayer) is still available by declaring it explicitly. Clean/conditioning
streams (`via: tokens`) enter through the same MLP lift, minus the timestep concatenation:
they are never denoised, so `t` has nothing to tell them. See docs/.agents/config-spec.md.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.spec import action_entry, is_sampled, parse_index, tokens_per_step
from .block import MoTBlock, TransformerBlock
from .encoders import PixelDecoderEncoder
from .layers import (
    FinalLayer, InputLayer, LinearHead, MLPFinalLayer, MLPInputLayer, TimestepEmbedder,
    TokenNorm, make_mlp, run_fp32,
)
from .losses import AEReconLoss, target_frames
from .masking import (assert_no_attention_path, block_causal_flex_mask,
                      block_causal_mask, block_intervals, build_stream_visibility)
from .nets import (FlowSolver, MLPTrunk, NetGroup, ema_update, frozen_call, head_dim,
                   is_query, make_target, policy_action)
from .predictive_model import PredictiveModel
from .rope import RopeND, axes_from_positions, make_pos_ids

__all__ = ["GenericModel", "TransformerTrunk"]


def to_uint8(images):
    """Decoded pixels -> displayable uint8, clamping what a linear head overshot."""
    return (images.detach().float().clamp(0.0, 1.0) * 255).round().to(torch.uint8)


def _resolve_attn_backend(backend):
    """"auto" -> flex on Ampere+ GPUs, sdpa otherwise."""
    if backend != "auto":
        return backend
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return "flex"
    return "sdpa"


def _stream_geometry(spec):
    """index/fps/grid/block_size of one token stream. A sampled row (`@goal`) sits at step
    0: its own input layer, not its position, tells it apart from the current step."""
    indices = torch.tensor([0 if is_sampled(i) else i for i in parse_index(spec["index"])],
                           dtype=torch.long)
    fps = float(spec.get("fps", 1.0))
    grid = tuple(spec.get("grid", (1, 1)))
    block_size = int(spec.get("block_size", 1))
    return indices, indices.to(torch.float64) / fps, grid, fps, block_size


def stream_views(spec):
    """Camera slots per step of a stream (`views:`, default 1). Each slot carries its own
    `grid`, so a step is views * grid area tokens, ordered view-major."""
    return int(spec.get("views", 1))


def stream_pos_ids(spec, times):
    """Position ids of a stream's tokens; a composite stream's parts each keep their own
    grid and views, laid side by side per step as the parts' tokens are. A part without
    camera slots (a proprio token beside a multi-view scene) sits at view -1, so the
    camera identity terms (`model.camera`) pass it by."""
    if "parts" not in spec:
        return make_pos_ids(times, tuple(spec.get("grid", (1, 1))), stream_views(spec))
    T = len(times)
    parts = [stream_pos_ids(p, times) for p in spec["parts"].values()]
    axes = sorted({a for p in parts for a in p})
    out = {}
    for a in axes:
        fill = -1.0 if a == "view" else 0.0
        cols = [p[a] if a in p else torch.full_like(next(iter(p.values())), fill) for p in parts]
        out[a] = torch.cat([c.view(T, -1) for c in cols], 1).flatten()
    return out


def _stream_times(spec):
    """The time (seconds) of each index step of a stream, ignoring its spatial grid (a
    sampled row at 0, as in `_stream_geometry`)."""
    indices = torch.tensor([0 if is_sampled(i) else i for i in parse_index(spec["index"])],
                           dtype=torch.long)
    return indices.to(torch.float64) / float(spec.get("fps", 1.0))


def is_direct(spec):
    return spec.get("type") == "direct"


SCALE_MODES = ("token", "pool", "step")


def scale_token_name(stream):
    return f"{stream}.scale"


class PooledScaleHead(nn.Module):
    """The HT paper's from-scratch transformer scale head (RegressionPolicy,
    `TransformerScaleHead`): one raw scalar per chunk from the mean of the stream's trunk
    outputs (before the final norm, through a d -> d/4 projection) concatenated with the
    mean of the conditioning tokens as they enter the trunk (their "memory"). Their third
    branch pools the network's action INPUT, which under HT is all zeros, so it is a
    constant that the output bias absorbs and is left out. Output layer zero-init, so the
    initial scale is exactly the loss's calibrated bias."""

    def __init__(self, model_dim):
        super().__init__()
        self.proj = nn.Linear(model_dim, model_dim // 4)
        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)
        self.out = nn.Linear(model_dim // 4 + model_dim, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, stream_out, memory):
        return self.out(torch.cat([self.proj(stream_out.mean(1)), memory], dim=-1))


def _zero_linear(model_dim):
    head = nn.Linear(model_dim, 1)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return head


def _clean_in(name, spec, model_dim):
    """A conditioning token stream's projection into the trunk: `token_in: {type: mlp}`
    (the default, the SwiGLU lift every clean stream used to get, inner width `mlp_dim`,
    default model_dim), `linear`, or `identity`
    (the stream's encoder already emits trunk-width tokens, e.g. a per-embodiment
    projection).

    `norm_in` / `norm_out` (`layer` or `rms`, default none) normalize each token, without
    parameters, before / after the projection. The trunk's blocks are pre-norm, so nothing
    downstream bounds the scale of the tokens a lift emits; the scale of the lift and of
    the encoders feeding it is then a free direction that grows during training, and a
    SwiGLU lift grows with the square of its input. `norm_in` bounds the lift's input,
    `norm_out` the residual stream it starts."""
    block = dict(spec.get("token_in") or {})
    kind = block.pop("type", "mlp")
    mlp_dim = block.pop("mlp_dim", None)
    norm_in, norm_out = block.pop("norm_in", None), block.pop("norm_out", None)
    if block:
        raise ValueError(f"'{name}' token_in declares unknown keys {sorted(block)}")
    if mlp_dim is not None and kind != "mlp":
        raise ValueError(f"'{name}' token_in is {kind}, which has no mlp_dim to set")
    dim = int(spec["dim"])
    if kind == "mlp":
        lift = make_mlp(dim, int(mlp_dim or model_dim), model_dim)
    elif kind == "linear":
        lift = nn.Linear(dim, model_dim)
    elif kind == "identity":
        if dim != model_dim:
            raise ValueError(
                f"'{name}' token_in is identity, so its dim {dim} must equal model_dim "
                f"{model_dim}"
            )
        lift = nn.Identity()
    else:
        raise ValueError(f"'{name}' token_in declares unknown type '{kind}'; "
                         f"use mlp, linear or identity")
    if not (norm_in or norm_out):
        return lift
    return nn.Sequential(*([TokenNorm(norm_in)] if norm_in else []), lift,
                         *([TokenNorm(norm_out)] if norm_out else []))


def _token_io(name, spec, key, default_mlp_dim):
    """`(kind, mlp_dim)` for a predicted stream's `token_in`/`token_out` block.

    `mlp` is DreamZero's action encoder/decoder, an MLP whose inner width `mlp_dim`
    names, with the timestep concatenated at the input; it is the default for every
    predicted stream (flow or direct) so noise/action/state/vision tokens all leave the
    trunk the same way. `adaln` (InputLayer/FinalLayer, the modulated projections) is
    still available by declaring it explicitly. Declaring nothing keeps `mlp` at
    `default_mlp_dim` (the trunk's `model_dim`).
    """
    block = spec.get(key)
    if block is None:
        return "mlp", default_mlp_dim
    block = dict(block)
    kind, mlp_dim = block.pop("type", "mlp"), block.pop("mlp_dim", None)
    if kind == "linear":
        norm = block.pop("norm", None)
        if block or mlp_dim is not None:
            raise ValueError(f"'{name}' {key} is linear, which takes only `norm`")
        if key != "token_out":
            raise ValueError(f"'{name}' token_in cannot be linear on a predicted stream")
        return kind, norm
    if block:
        raise ValueError(f"'{name}' {key} declares unknown keys {sorted(block)}")
    if kind == "adaln":
        if mlp_dim is not None:
            raise ValueError(f"'{name}' {key} is adaln, which has no mlp_dim to set")
        return kind, None
    if kind == "mlp":
        if mlp_dim is None:
            raise ValueError(f"'{name}' {key} is mlp and must declare its `mlp_dim`")
        return kind, int(mlp_dim)
    raise ValueError(f"'{name}' {key} declares unknown type '{kind}'; use 'mlp' or 'adaln'")


def sample_flow_time(bsize, device, alpha=1.5, beta=1.0, scale=0.999, offset=0.001):
    """Training timesteps for the flow streams: pi0/pi0.5/SmolVLA's Beta schedule, mirrored
    onto this repo's time axis. Returns (bsize,) float32 in (1 - scale - offset, 1 - offset).

    They draw `Beta(alpha, beta) * scale + offset`, which at (1.5, 1.0) has density ~sqrt(t)
    and so puts most mass at t=1 -- their noise end, where the velocity field is hardest and
    worth the extra samples. Here t=0 is noise and t=1 is data (see `_forward_train`), so the
    draw is flipped to skew the same way. `1 - Beta(alpha, beta)` rather than the identical
    `Beta(beta, alpha)` keeps the parameters reading as theirs do.

    Beta goes through _sample_dirichlet, which MPS does not implement, so the draw is taken
    on CPU and moved -- meaning it consumes the CPU RNG stream, as lerobot's pi0 does.
    """
    dist = torch.distributions.Beta(torch.tensor(alpha), torch.tensor(beta))
    t = dist.sample((bsize,)) * scale + offset
    return (1.0 - t).to(device=device, dtype=torch.float32)


def build_expert_ids(order, clean, noisy, experts):
    """(expert names, (N_streams,) long) from `model.experts`: a mapping expert name ->
    list of token streams (names, or the `all` / `context` / `noisy` groups `attends:`
    accepts). Every token stream must land in exactly one expert -- a stream left out or
    named twice is an error, not a default -- and a single expert is refused: that is the
    shared trunk, spelled by omitting the key."""
    idx = {n: i for i, n in enumerate(order)}
    groups = {"all": list(order), "context": list(clean), "noisy": list(noisy)}
    names = [str(n) for n in experts]
    if len(names) < 2:
        raise ValueError(
            f"model.experts declares {names}: one expert is the shared trunk -- drop the "
            "key for that, or name at least two experts"
        )
    owner = {}
    for name in names:
        listed = experts[name]
        if not listed:
            raise ValueError(f"model.experts['{name}'] lists no streams")
        for entry in listed:
            for stream in groups.get(str(entry), [str(entry)]):
                if stream not in idx:
                    raise ValueError(
                        f"model.experts['{name}'] names '{stream}', which is not a token "
                        f"stream (token streams: {order}; groups: all, context, noisy)"
                    )
                if stream in owner and owner[stream] != name:
                    raise ValueError(
                        f"model.experts assigns '{stream}' to both '{owner[stream]}' and "
                        f"'{name}'; a token is processed by exactly one expert"
                    )
                owner[stream] = name
    missing = [n for n in order if n not in owner]
    if missing:
        raise ValueError(
            f"model.experts leaves token streams {missing} unassigned; every stream must "
            f"name its expert (experts: {names})"
        )
    ids = torch.tensor([names.index(owner[n]) for n in order], dtype=torch.long)
    return names, ids


class TransformerTrunk(FlowSolver, nn.Module):
    def __init__(
        self,
        conditioning,
        predict,
        model_dim=512,
        depth=8,
        num_heads=8,
        mlp_ratio=4.0,
        mlp_dim=None,
        dropout=0.0,
        attn_backend="auto",
        dim_head=None,
        causal=False,
        clean_attends_noisy=True,
        attention=None,
        rope=None,
        experts=None,
        independent_flow_time=False,
        norm="rmsnorm",
        qk_norm=None,
        final_norm=None,
        attention_window=None,
        embodiment=None,
        camera=None,
        init=None,
        residual_fp32=False,
    ):
        """The streams decide the block (block.py TransformerBlock): a flow stream (or a
        `query: zeros` readout of one) or a `via: cond` stream makes every block
        adaLN-modulated by the timestep and the cond streams, `via: cross` streams give it a
        cross-attention branch, and a trunk with neither is a plain pre-norm ViT. A few more
        keys shape it:

          norm, qk_norm     the block's norms and its QK-norm (rmsnorm | layernorm, default
                            rmsnorm)
          final_norm        rmsnorm | layernorm | null: one affine norm over the residual
                            stream before the heads. Unset, a plain trunk gets rmsnorm (a
                            pre-norm stream is never normed otherwise) and a modulated one
                            none
          attention_window  seconds; a query attends only the keys whose causal block ends
                            within that span of its own (needs causal: true)
          embodiment        {field, num, streams}: a zero-init learned vector per
                            embodiment id (batch field `field`, (B,) long) added to every
                            token of `streams`
          camera            {field, num, streams, input_embedding, attention_bias,
                            instance}: the semantic camera id of each view slot (batch
                            field, (B, views) long). input_embedding adds a zero-init vector
                            per id to the stream's tokens; attention_bias gives every
                            block a zero-init per-id (head_dim) bias on queries and
                            keys after RoPE. instance: {field, num} adds a second zero-init
                            table indexed by a per-slot id unique to each physical camera
                            (the mixture's `camera_uid`), so two cameras sharing a semantic
                            view (four `default` cameras on one rig) stay distinguishable
          init              scaled_trunc_normal: trunc-normal(0.02) on every Linear, zero
                            biases, and each block's attention output and second MLP layer
                            scaled by 1/sqrt(2 * layer), a plain trunk's default | modules:
                            each module's own, a modulated trunk's default (its zero gates
                            already make every block the identity). Either way a layer
                            zero-initialized on purpose stays zero
          residual_fp32     under fp16 autocast, carry the residual stream in fp32 (Megatron's
                            fp32 residual connection): the blocks' matmuls stay fp16, but the
                            sum they write into cannot overflow. A pre-norm stream's scale is
                            bounded by nothing but weight decay, and its last blocks peaked
                            above 2e4 in fp16 on a trained value model
        """
        super().__init__()
        self.depth = depth
        self.attn_backend = _resolve_attn_backend(attn_backend)
        self.gradient_checkpointing = False
        self.residual_fp32 = bool(residual_fp32)

        clean_streams, cross_sources, cond_sources = [], [], []
        for name, spec in conditioning.items():
            via = spec.get("via", "tokens")
            assert via in ("tokens", "cross", "cond", None), f"unknown via '{via}' for '{name}'"
            assert not spec.get("token_out"), (
                f"conditioning stream '{name}' declares token_out, which configures a "
                "PREDICTED stream's head; a conditioning stream is never read by a head"
            )
            assert not (spec.get("token_in") and via != "tokens"), (
                f"conditioning stream '{name}' declares token_in, but only a via: tokens "
                "stream enters the trunk through one"
            )
            if via is None:
                # `via: null`: encoded for loss terms and seeds, never a trunk input
                continue
            {"cross": cross_sources, "cond": cond_sources}.get(via, clean_streams).append(
                (name, spec)
            )
        assert predict, "predict is empty"
        noisy_streams = [(n, s) for n, s in predict.items()
                         if not is_direct(s) and not is_query(s)]
        # `type: mse`: the stream contributes LEARNED QUERY tokens (one shared embedding
        # per stream, positions told apart by rope) and its head regresses the encoded
        # target directly -- no noise, no integration
        query_streams = [(n, s) for n, s in predict.items() if is_query(s)]
        direct_streams = [(n, s) for n, s in predict.items() if is_direct(s)]
        # `query: zeros` (the HT paper's readout): the stream enters through a flow
        # stream's token_in fed all-zero actions at t = 0 -- the noise endpoint -- instead
        # of learned query tokens, so a flow checkpoint loads into it unchanged
        for name, spec in query_streams:
            assert spec.get("query", "learned") in ("learned", "zeros"), (
                f"'{name}' query is '{spec.get('query')}'; use learned or zeros")
        self.zero_queries = [n for n, s in query_streams if s.get("query") == "zeros"]
        assert not (self.zero_queries and noisy_streams), (
            f"`query: zeros` streams {self.zero_queries} read the timestep at t = 0, which "
            f"a flow stream sharing the trunk would overwrite with its own t"
        )
        # `scale:` (HT regression): one raw residual scale per chunk (`token`, `pool`) or
        # per step (`step`) of an mse stream, read by an `ht` loss term
        self.scale_modes = {}
        for name, spec in predict.items():
            mode = spec.get("scale")
            if mode is None:
                continue
            assert spec.get("type") == "mse", f"'{name}' declares scale, which only an mse stream takes"
            assert mode in SCALE_MODES, f"'{name}' scale is '{mode}'; use {SCALE_MODES}"
            self.scale_modes[name] = mode
        token_scales = [n for n, m in self.scale_modes.items() if m == "token"]
        self.scale_parent = {scale_token_name(n): n for n in token_scales}

        self.stream_order, self.stream_slices, self.stream_dims = [], {}, {}
        pos_parts, starts, ends = [], [], []
        offset = 0
        for name, spec in clean_streams + noisy_streams + query_streams:
            indices, times, grid, fps, block_size = _stream_geometry(spec)
            spatial = tokens_per_step(spec)
            n = len(indices) * spatial
            self.stream_order.append(name)
            self.stream_slices[name] = slice(offset, offset + n)
            self.stream_dims[name] = int(spec["dim"])
            offset += n
            pos_parts.append(stream_pos_ids(spec, times.float()))
            s, e = block_intervals(indices.repeat_interleave(spatial), fps, block_size)
            starts.append(s)
            ends.append(e)
        # a `scale: token` readout sits where its stream's last token does -- same
        # position, same causal block -- so it sees everything that token sees
        for scale_name, parent in self.scale_parent.items():
            i = self.stream_order.index(parent)
            self.stream_order.append(scale_name)
            self.stream_slices[scale_name] = slice(offset, offset + 1)
            offset += 1
            pos_parts.append({a: v[-1:] for a, v in pos_parts[i].items()})
            starts.append(starts[i].max().view(1))
            ends.append(ends[i].max().view(1))
        self.num_tokens = offset

        # `seq` needs every stream's token count, so it can only be assigned here, and it
        # follows declaration order: reordering `conditioning:` moves every token position
        # a stream without a view (or grid) axis sits at 0 on it, an identity rotation
        axes = list(dict.fromkeys(a for p in pos_parts for a in p))
        pos = {axis: torch.cat([p.get(axis, torch.zeros_like(p["time"])) for p in pos_parts])
               for axis in axes}
        pos["seq"] = torch.arange(self.num_tokens, dtype=torch.float32)
        self.rope = RopeND(dim_head or model_dim // num_heads, axes_from_positions(pos, rope))
        # `seq` alone also places a grid: every token, every patch included, gets its own
        # position, and the grid's flattening order is fixed, so the patch layout is learnable
        dropped = [a for a in ("height", "width", "view")
                   if a in pos and pos[a].any() and a not in self.rope.axes]
        assert not dropped or "seq" in self.rope.axes, (
            f"a stream declares a grid, but model.rope leaves {dropped} out of "
            f"{list(self.rope.axes)} and has no `seq` axis: its patch coordinates would be "
            f"dropped silently"
        )
        # every axis registered, not just rope-active ones: `_cond_map` reads `pos_time`
        # whether or not time rotates
        for axis, ids in pos.items():
            self.register_buffer(f"pos_{axis}", ids, persistent=False)
        self.pos_axes = tuple(a for a in pos if a in self.rope.axes)
        # tokens on a direct path: their timestep slot is zeroed so `t` cannot leak in
        t_free = torch.zeros(self.num_tokens, dtype=torch.bool)
        assert causal or not direct_streams, (
            f"direct streams {[n for n, _ in direct_streams]} need `model.causal: true`. "
            "A direct head reads its input stream's own tokens and targets the window one "
            "step later, so unmasked the token at index i attends the clean encoded "
            "observation at i + 1 -- the value it is being trained to predict"
        )
        for name in [n for n, _ in query_streams if n not in self.zero_queries] + list(
                self.scale_parent):
            t_free[self.stream_slices[name]] = True
        for name, spec in direct_streams:
            assert spec.get("token_in") is None, (
                f"direct stream '{name}' declares token_in, but it adds no tokens of its "
                f"own -- it reads '{spec['input']}'s. Only token_out applies here"
            )
            src = spec["input"]
            assert src in self.stream_slices, (
                f"direct stream '{name}' names input '{src}', which is not a token stream"
            )
            n_input = self.stream_slices[src].stop - self.stream_slices[src].start
            n_target = len(parse_index(spec["index"])) * tokens_per_step(spec)
            assert n_input == n_target, (
                f"direct stream '{name}': input '{src}' has {n_input} tokens but its target "
                f"window has {n_target}; the windows are paired positionally so they must match"
            )
            t_free[self.stream_slices[src]] = True
        self.register_buffer("t_free", t_free, persistent=False)

        # per-stream visibility: each token stream may declare `attends:` (stream names
        # or the groups all/context/noisy; a stream always attends itself), replacing
        # full visibility for its queries. `clean_attends_noisy: false` is
        # compiled into the same table: conditioning tokens are pure K/V -- no head
        # reads them -- so they never attend noise-seeded flow tokens even when their
        # time blocks overlap; a direct head's input stream is exempt, exactly as the
        # old role rule had it.
        clean_names = [n for n, _ in clean_streams]
        noisy_names = [n for n, _ in noisy_streams] + [n for n, _ in query_streams]
        for name, spec in cross_sources + cond_sources:
            assert spec.get("attends") is None, (
                f"'{name}' declares attends, but a via: {spec.get('via')} stream is not "
                "a token stream -- visibility only applies to self-attention tokens"
            )
        for name, spec in direct_streams:
            assert spec.get("attends") is None, (
                f"direct stream '{name}' declares attends, but it has no tokens of its "
                f"own -- put the attends on its input stream '{spec.get('input')}'"
            )
        attends = {n: (list(spec["attends"]) if spec.get("attends") is not None else None)
                   for n, spec in clean_streams + noisy_streams + query_streams}
        direct_inputs = {spec["input"] for _, spec in direct_streams}
        blocked = () if clean_attends_noisy else tuple(
            n for n in clean_names if n not in direct_inputs)
        vis = build_stream_visibility(self.stream_order, clean_names, noisy_names,
                                      attends, blocked)
        # a scale readout token is a pure reader: it attends what its stream attends,
        # plus the stream itself, and no token attends it -- so the mean prediction is
        # identical with or without it, and inference leaves it out
        for scale_name, parent in self.scale_parent.items():
            j, p = self.stream_order.index(scale_name), self.stream_order.index(parent)
            vis[:, j] = False
            vis[j] = vis[p]
            vis[j, p] = True
            vis[j, j] = True
        assert_no_attention_path(self.stream_order, vis,
                                 (attention or {}).get("no_path"))
        self._vis = vis
        self._clean_names = list(clean_names)
        # A direct head's input must never be reached by its own next row. A token attends
        # everything in its causal block, so a stream whose block outlasts the input's step
        # holds a token that reads the next row and is read by this one: the target arrives
        # in two layers, whatever the one-layer mask says
        block_len = {n: g[4] / g[3] for n, s in clean_streams + noisy_streams + query_streams
                     for g in [_stream_geometry(s)]}
        for name, spec in direct_streams:
            src = spec["input"]
            seen, frontier = {src}, [src]
            while frontier:
                row = vis[self.stream_order.index(frontier.pop())].tolist()
                new = [n for n, visible in zip(self.stream_order, row)
                       if visible and n not in seen]
                seen.update(new)
                frontier.extend(new)
            step = 1.0 / _stream_geometry(conditioning[src])[3]
            long = sorted(n for n in seen if block_len.get(n, 0.0) > step * (1 + 1e-9))
            assert not long, (
                f"direct stream '{name}' predicts '{src}' one step ({step:g} s) ahead, but "
                f"{long} sit in causal blocks longer than that step (block_size / fps). A "
                f"token in such a block reads the next '{src}' row and '{src}' reads it "
                f"back, so the target reaches its own input in two layers. Shorten those "
                f"blocks, or keep the streams out of '{src}'s `attends:`"
            )
        self._subset_cache = {}
        stream_ids = torch.empty(self.num_tokens, dtype=torch.long)
        for i, name in enumerate(self.stream_order):
            stream_ids[self.stream_slices[name]] = i
        self.register_buffer("all_stream_ids", stream_ids, persistent=False)
        # per-stream experts (`model.experts`): the trunk owns the stream -> expert table
        # and hands every layout's routes to the blocks; absent = one shared DiT trunk
        self.expert_names = []
        self._route_cache = {}
        if experts is not None:
            # a scale readout token runs through its stream's expert
            base = [n for n in self.stream_order if n not in self.scale_parent]
            self.expert_names, base_experts = build_expert_ids(
                base, clean_names, noisy_names, experts)
            owner = dict(zip(base, base_experts.tolist()))
            stream_experts = torch.tensor(
                [owner[self.scale_parent.get(n, n)] for n in self.stream_order])
            self.register_buffer("all_expert_ids", stream_experts[stream_ids], persistent=False)
        start, end = torch.cat(starts), torch.cat(ends)
        # plain attributes, NOT buffers: the boundaries are float64, which .to(mps)
        # cannot convert. They are only read on CPU to build subset masks.
        self._time_start = start.clone()
        self._time_end = end.clone()
        self._time_causal = bool(causal)
        assert attention_window is None or causal, (
            "attention_window bounds how far back a query looks on the causal time axis, "
            "so it needs `model.causal: true`"
        )
        self.attention_window = (None if attention_window is None
                                 else float(attention_window))
        if not causal:
            # every token's block spans all time, so `kv_start < q_end` holds everywhere
            # and `block_size` stops meaning anything. A `direct` stream needs causal:
            # true -- its input window overlaps its own target window, so without the
            # time rule the token at index i attends the clean encoded observation at
            # i + 1, which is exactly what it is being trained to predict
            start = torch.full_like(start, float("-inf"))
            end = torch.full_like(end, float("inf"))
        # with no rule left there is nothing to express, so skip the mask entirely
        # rather than build an all-True (N, N) tensor and hand it to SDPA
        self._unmasked = not causal and bool(vis.all())
        if not self._unmasked:
            full_vis = None if vis.all() else vis
            # the float64 block boundaries are buffers only on the flex path: MPS cannot
            # hold float64
            if self.attn_backend == "sdpa":
                self.register_buffer(
                    "dense_mask",
                    block_causal_mask(start, end, stream_ids=stream_ids, vis=full_vis,
                                      window=self.attention_window),
                    persistent=False,
                )
            else:
                self.register_buffer("block_start", start, persistent=False)
                self.register_buffer("block_end", end, persistent=False)
                self.register_buffer("stream_ids", stream_ids, persistent=False)
                if full_vis is None:
                    self.vis_table = None
                else:
                    self.register_buffer("vis_table", full_vis, persistent=False)
        self._flex_mask = None

        # AdaLN cond slots: [timestep?] + one per `via: cond` stream
        self.has_flow = bool(noisy_streams)
        # a `query: zeros` stream is a flow network read at t = 0: it needs the timestep
        # embedder and slot a flow trunk has, always fed zeros
        self.has_time = self.has_flow or bool(self.zero_queries)
        # the blocks are adaLN-modulated only when something conditions them: the timestep
        # (a flow stream, or a `query: zeros` readout of one) or a `via: cond` stream.
        # Otherwise they are plain pre-norm blocks
        self.modulated = self.has_time or bool(cond_sources)
        assert self.modulated or not self.expert_names, (
            "model.experts builds MoT blocks, which are adaLN-modulated: they need a "
            "timestep (a flow stream) or a `via: cond` stream to modulate them"
        )
        self.cond_order = [name for name, _ in cond_sources]
        # independent flow time (UWM): every flow stream carries its own t and its own
        # embedder. A stream's token_in reads its own embedding; the shared AdaLN slot reads
        # their sum -- the first layer of an MLP over their concatenation, as UWM's dual
        # timestep encoder is. One embedder per stream is what lets the trunk tell "action
        # clean, video noisy" (forward dynamics) from the reverse (inverse dynamics).
        assert self.has_flow or not independent_flow_time, (
            "independent_flow_time gives every flow stream its own timestep, and no stream "
            "here is flow"
        )
        self.independent_flow_time = bool(independent_flow_time)
        self.t_embedder = (TimestepEmbedder(model_dim)
                           if self.has_time and not self.independent_flow_time else None)
        self.t_embedders = nn.ModuleDict(
            {name: TimestepEmbedder(model_dim) for name, _ in noisy_streams}
            if self.independent_flow_time else {}
        )
        self.cond_proj = nn.ModuleDict({
            name: nn.Linear(int(spec["dim"]), model_dim) for name, spec in cond_sources
        })
        self.per_token_cond = bool(cond_sources) or bool(direct_streams)
        assert not (self.independent_flow_time and self.per_token_cond), (
            "independent_flow_time does not combine with `via: cond` or direct streams yet: "
            "their per-token AdaLN slots assume one shared timestep"
        )
        cond_dim = model_dim * (int(self.has_time) + len(cond_sources))

        # matched on time, so one per-frame action conditions every token of its frame
        for name, spec in cond_sources:
            self.register_buffer(
                f"cond_map_{name}", self._cond_map(_stream_times(spec)), persistent=False
            )

        # clean/conditioning streams enter through the same MLP lift, minus the
        # timestep: they are never denoised, so `t` has nothing to tell them
        self.clean_proj = nn.ModuleDict({
            name: _clean_in(name, spec, model_dim) for name, spec in clean_streams
        })
        self.noisy_proj = nn.ModuleDict()
        # the streams whose token_in reads the bare timestep slot instead of the full cond
        self.time_concat = set()
        for name, spec in noisy_streams + [(n, s) for n, s in query_streams
                                           if n in self.zero_queries]:
            # not `mlp_dim`: that is the trunk blocks' own MLP width, read further down
            kind, in_mlp_dim = _token_io(name, spec, "token_in", model_dim)
            if kind == "mlp":
                self.noisy_proj[name] = MLPInputLayer(int(spec["dim"]), model_dim, in_mlp_dim)
                self.time_concat.add(name)
            else:
                assert self.modulated, (
                    f"'{name}' token_in is adaln, which reads the AdaLN cond; a trunk with "
                    "no timestep or `via: cond` stream builds none"
                )
                self.noisy_proj[name] = InputLayer(
                    int(spec["dim"]), model_dim, cond_dim=cond_dim
                )
        self.query_embed = nn.ParameterDict()
        for name, _ in query_streams:
            if name in self.zero_queries:
                continue
            sl = self.stream_slices[name]
            emb = torch.empty(1, sl.stop - sl.start, model_dim)
            nn.init.trunc_normal_(emb, std=0.02)
            self.query_embed[name] = nn.Parameter(emb)
        self.scale_embed = nn.ParameterDict()
        self.scale_heads = nn.ModuleDict()
        for name, mode in self.scale_modes.items():
            if mode == "token":
                emb = torch.empty(1, 1, model_dim)
                nn.init.trunc_normal_(emb, std=0.02)
                self.scale_embed[name] = nn.Parameter(emb)
            self.scale_heads[name] = (PooledScaleHead(model_dim) if mode == "pool"
                                      else _zero_linear(model_dim))

        self.heads = nn.ModuleDict()
        for name, spec in noisy_streams + query_streams + direct_streams:
            kind, arg = _token_io(name, spec, "token_out", model_dim)
            if kind == "mlp":
                self.heads[name] = MLPFinalLayer(model_dim, head_dim(spec), arg)
            elif kind == "linear":
                self.heads[name] = LinearHead(model_dim, head_dim(spec), norm=arg)
            else:
                assert self.modulated, (
                    f"'{name}' token_out is adaln, which reads the AdaLN cond; a trunk with "
                    "no timestep or `via: cond` stream builds none"
                )
                self.heads[name] = FinalLayer(model_dim, head_dim(spec), cond_dim=cond_dim)
        # applied to the head output inside forward, so training, rollout and CEM all
        # see the decoded prediction
        self.decoders = nn.ModuleDict()
        self.predict_names = [name for name, _ in
                              noisy_streams + query_streams + direct_streams]
        self.flow_names = [name for name, _ in noisy_streams]
        self.query_names = [name for name, _ in query_streams]
        self.query_dims = {name: int(spec["dim"]) for name, spec in query_streams}
        self.direct_input = {name: spec["input"] for name, spec in direct_streams}

        self.source_order = [name for name, _ in cross_sources]
        source_dims = [int(spec["dim"]) for _, spec in cross_sources]
        block_kwargs = dict(source_dims=source_dims or None, mlp_ratio=mlp_ratio,
                            mlp_dim=mlp_dim, dropout=dropout, dim_head=dim_head,
                            cond_dim=cond_dim if self.modulated else None,
                            norm=norm, qk_norm=qk_norm or "rmsnorm")
        self._build_ids(embodiment, camera, model_dim)
        view_bias = (int(self.camera["num"])
                     if self.camera and self.camera.get("attention_bias") else None)
        if self.expert_names:
            assert not view_bias, "camera.attention_bias is not built into MoT blocks"
            self.blocks = nn.ModuleList([
                MoTBlock(model_dim, num_heads, len(self.expert_names), **block_kwargs)
                for _ in range(depth)
            ])
        else:
            self.blocks = nn.ModuleList([
                TransformerBlock(model_dim, num_heads, view_bias=view_bias, **block_kwargs)
                for _ in range(depth)
            ])
        if final_norm is None and not self.modulated:
            final_norm = "rmsnorm"
        self.final_norm = None
        if final_norm == "rmsnorm":
            self.final_norm = nn.RMSNorm(model_dim, eps=1e-6)
        elif final_norm == "layernorm":
            self.final_norm = nn.LayerNorm(model_dim, eps=1e-6)
        elif final_norm is not None:
            raise ValueError(f"unknown final_norm '{final_norm}'")
        if init is None:
            init = "modules" if self.modulated else "scaled_trunc_normal"
        if init == "scaled_trunc_normal":
            self._scaled_trunc_normal_init()
        elif init != "modules":
            raise ValueError(f"unknown init '{init}'; use scaled_trunc_normal or modules")

    def _build_ids(self, embodiment, camera, model_dim):
        """Per-sample identity conditioning (`model.embodiment`, `model.camera`): which
        tokens each one reaches, and the zero-init tables it adds. Read from batch fields
        the algorithm forwards as `meta` (see `meta_fields`)."""
        self.embodiment = dict(embodiment) if embodiment else None
        self.camera = dict(camera) if camera else None
        self.meta_fields = []

        def stream_mask(streams, what):
            unknown = [n for n in streams if n not in self.stream_slices]
            assert not unknown, f"{what} names {unknown}, which are not token streams"
            mask = torch.zeros(self.num_tokens, dtype=torch.bool)
            for n in streams:
                mask[self.stream_slices[n]] = True
            return mask

        if self.embodiment:
            streams = list(self.embodiment.get("streams") or self.stream_order)
            self.register_buffer("embodiment_tokens",
                                 stream_mask(streams, "model.embodiment.streams"),
                                 persistent=False)
            self.embodiment_embed = nn.Embedding(int(self.embodiment["num"]), model_dim)
            nn.init.zeros_(self.embodiment_embed.weight)
            self.meta_fields.append(str(self.embodiment["field"]))
        if self.camera:
            streams = list(self.camera.get("streams") or [])
            assert streams, "model.camera needs `streams`: the token streams with view slots"
            mask = stream_mask(streams, "model.camera.streams")
            view = getattr(self, "pos_view", None)
            slot = torch.full((self.num_tokens,), -1, dtype=torch.long)
            slot[mask] = (view[mask].long() if view is not None
                          else torch.zeros(int(mask.sum()), dtype=torch.long))
            self.register_buffer("camera_slot", slot, persistent=False)
            self.camera_embed = None
            if self.camera.get("input_embedding", True):
                self.camera_embed = nn.Embedding(int(self.camera["num"]), model_dim)
                nn.init.zeros_(self.camera_embed.weight)
            self.meta_fields.append(str(self.camera["field"]))
            self.camera_instance = dict(self.camera.get("instance") or {}) or None
            if self.camera_instance:
                self.camera_instance_embed = nn.Embedding(int(self.camera_instance["num"]),
                                                          model_dim)
                nn.init.zeros_(self.camera_instance_embed.weight)
                self.meta_fields.append(str(self.camera_instance["field"]))

    def _scaled_trunc_normal_init(self):
        """RoboJEPA / V-JEPA predictor init: trunc-normal(0.02) Linear weights, zero biases,
        and the residual-branch outputs of block i scaled by 1/sqrt(2i). Whatever a module
        zero-initialized on purpose stays zero: the identity tables, a head's output
        projection (so a prediction starts at exactly zero), adaLN gates."""
        assert not self.expert_names, (
            "init: scaled_trunc_normal scales each block's own output layers, and a MoT "
            "block keeps one set per expert; leave `init` unset under model.experts"
        )
        for group in (self.blocks, self.clean_proj, self.noisy_proj, self.heads):
            for mod in group.modules():
                if isinstance(mod, nn.Linear) and bool(mod.weight.any()):
                    nn.init.trunc_normal_(mod.weight, std=0.02)
                    if mod.bias is not None:
                        nn.init.zeros_(mod.bias)
        for i, blk in enumerate(self.blocks, start=1):
            blk.sa.out_proj.weight.data.div_(math.sqrt(2.0 * i))
            blk.mlp[-1].weight.data.div_(math.sqrt(2.0 * i))

    def _identity_terms(self, x, meta, idx):
        """Add the embodiment/camera input embeddings to `x` (active layout `idx`, None =
        full) and return the per-token camera id the blocks' view bias reads, or None."""
        if not self.embodiment and not self.camera:
            return x, None
        meta = meta or {}
        missing = [f for f in self.meta_fields if f not in meta]
        assert not missing, f"trunk needs batch fields {missing} (model.embodiment/camera)"
        if self.embodiment:
            mask = self.embodiment_tokens if idx is None else self.embodiment_tokens[idx]
            emb = self.embodiment_embed(meta[self.embodiment["field"]].long().view(-1))
            x = x + emb[:, None].to(x.dtype) * mask.view(1, -1, 1).to(x.dtype)
        view_ids = None
        if self.camera:
            slot = self.camera_slot if idx is None else self.camera_slot[idx]
            ids = meta[self.camera["field"]].long()
            sem = torch.where(slot >= 0, ids[:, slot.clamp(min=0)], torch.full_like(ids[:, :1], -1))
            if self.camera_embed is not None:
                x = x + (self.camera_embed(sem.clamp(min=0))
                         * (sem >= 0).unsqueeze(-1)).to(x.dtype)
            if self.camera_instance:
                inst = meta[self.camera_instance["field"]].long()
                inst = torch.where(slot >= 0, inst[:, slot.clamp(min=0)],
                                   torch.full_like(inst[:, :1], -1))
                x = x + (self.camera_instance_embed(inst.clamp(min=0))
                         * (inst >= 0).unsqueeze(-1)).to(x.dtype)
            if self.camera.get("attention_bias"):
                view_ids = sem
        return x, view_ids

    def _padded_mask(self, attn_mask, valid, out_slices, idx, batch, device):
        """Fold per-sample token validity into the attention mask: a padded token (an
        empty camera slot, say) is nobody's key. Returns a dense (B, 1, N, N) mask; each
        token still attends itself, so a padded query's row is never empty (its output
        is read by no loss)."""
        n = sum(sl.stop - sl.start for sl in out_slices.values()) if idx is not None \
            else self.num_tokens
        key = torch.ones(batch, n, dtype=torch.bool, device=device)
        for name, v in valid.items():
            if name in out_slices:
                key[:, out_slices[name]] = v.to(device=device, dtype=torch.bool)
        if attn_mask is None:
            base = torch.ones(n, n, dtype=torch.bool, device=device)
        elif torch.is_tensor(attn_mask):
            base = attn_mask
        else:
            base = self._dense_layout_mask(idx).to(device)
        eye = torch.eye(n, dtype=torch.bool, device=device)
        return ((base[None] & key[:, None, :]) | eye[None]).unsqueeze(1)

    def _dense_layout_mask(self, idx):
        """The time/visibility mask of a layout as a dense bool tensor (the flex path's
        BlockMask cannot absorb per-sample padding)."""
        sel = slice(None) if idx is None else idx.cpu()
        start, end = self._time_start[sel], self._time_end[sel]
        if not self._time_causal:
            start = torch.full_like(start, float("-inf"))
            end = torch.full_like(end, float("inf"))
        vis = None if bool(self._vis.all()) else self._vis
        return block_causal_mask(start, end, stream_ids=self.all_stream_ids[sel].cpu(),
                                 vis=vis, window=self.attention_window)

    def _cond_map(self, cond_times):
        """Row of a cond stream feeding each token, by matching the token's time; -1 = none."""
        idx = torch.full((self.num_tokens,), -1, dtype=torch.long)
        for row, time in enumerate(cond_times):
            idx[torch.isclose(self.pos_time.double(), time.double())] = row
        return idx

    def clear_cache(self):
        for block in self.blocks:
            block.clear_cache()

    def required_streams(self, streams):
        """The `via: tokens` conditioning streams a subset integration over `streams`
        needs: the attends-closure of the requested predict streams, restricted to the
        clean token streams. Everything outside it can be omitted from `tokens` -- the
        separability guard proves the retained outputs are unchanged."""
        idx = {n: i for i, n in enumerate(self.stream_order)}
        want = [n for n in streams if n in idx] + [
            self.direct_input[n] for n in streams if n in self.direct_input]
        seen = set(want)
        frontier = list(want)
        while frontier:
            q = frontier.pop()
            for k in self.stream_order:
                if k not in seen and self._vis[idx[q], idx[k]]:
                    seen.add(k)
                    frontier.append(k)
        return [n for n in self.stream_order if n in seen and n in self._clean_names]

    def _assert_separable(self, active, missing):
        idx = {n: i for i, n in enumerate(self.stream_order)}
        bad = [(q, k) for q in active for k in missing if self._vis[idx[q], idx[k]]]
        if bad:
            raise ValueError(
                f"cannot integrate {active} without {sorted({k for _, k in bad})}: "
                f"attends edges {bad} make the retained outputs depend on the omitted "
                f"tokens. Include them, or cut the edges in the arm's `attends:` lists."
            )

    def _subset_layout(self, active):
        """(token index, per-stream slices in the subset layout, attention mask) for an
        active-stream subset, cached per subset."""
        device = self.all_stream_ids.device
        key = (tuple(active), device)
        hit = self._subset_cache.get(key)
        if hit is not None:
            return hit
        self._assert_separable(active, [n for n in self.stream_order if n not in active])
        pieces, slices, off = [], {}, 0
        for name in active:
            sl = self.stream_slices[name]
            n = sl.stop - sl.start
            pieces.append(torch.arange(sl.start, sl.stop))
            slices[name] = slice(off, off + n)
            off += n
        idx_cpu = torch.cat(pieces)
        idx = idx_cpu.to(device)
        # mask assembly on CPU (float64 boundaries), result moved as bool
        start, end = self._time_start[idx_cpu], self._time_end[idx_cpu]
        if not self._time_causal:
            start = torch.full_like(start, float("-inf"))
            end = torch.full_like(end, float("inf"))
        vis = None if bool(self._vis.all()) else self._vis
        ids = self.all_stream_ids[idx].cpu()
        mask = None
        if self._time_causal or vis is not None:
            if self.attn_backend == "sdpa":
                mask = block_causal_mask(start, end, stream_ids=ids, vis=vis,
                                         window=self.attention_window).to(device)
            else:
                mask = block_causal_flex_mask(start.to(device), end.to(device),
                                              stream_ids=ids.to(device),
                                              vis=None if vis is None else vis.to(device),
                                              window=self.attention_window)
        self._subset_cache[key] = (idx, slices, mask)
        return idx, slices, mask

    def _routes(self, idx=None):
        """One (n_e,) LongTensor of token positions per expert for the full layout (idx
        None) or a subset layout (`idx` = full-layout token index of each subset token),
        or () for the shared trunk. Cached per layout and device."""
        if not self.expert_names:
            return ()
        device = self.all_expert_ids.device
        key = (None if idx is None else tuple(idx.tolist()), device)
        hit = self._route_cache.get(key)
        if hit is None:
            ids = self.all_expert_ids if idx is None else self.all_expert_ids[idx]
            hit = tuple((ids == e).nonzero().squeeze(-1) for e in range(len(self.expert_names)))
            self._route_cache[key] = hit
        return hit

    def _mask(self):
        if self._unmasked:
            return None
        if self.attn_backend == "sdpa":
            return self.dense_mask
        if self._flex_mask is None or self._flex_mask.kv_num_blocks.device != self.block_start.device:
            self._flex_mask = block_causal_flex_mask(
                self.block_start, self.block_end,
                stream_ids=self.stream_ids, vis=self.vis_table,
                window=self.attention_window,
            )
        return self._flex_mask

    def _build_cond(self, t, cond, batch, device, dtype):
        """The fixed cond slots concatenated -> (B, cond_dim) or (B, num_tokens, cond_dim),
        and the timestep slot on its own, which an MLPInputLayer concatenates instead of
        reading the whole cond (None when no stream is flow)."""
        slots, temb = [], None
        if self.independent_flow_time:
            # one t for every stream
            if not isinstance(t, dict):
                t = t if t is not None else torch.zeros(batch, device=device, dtype=dtype)
                t = {name: t for name in self.flow_names}
            temb = {name: self.t_embedders[name](t[name]) for name in t}
            slots.append(sum(temb.values()))
        elif self.has_time:
            if t is None:
                t = torch.zeros(batch, device=device, dtype=dtype)
            temb = self.t_embedder(t)
            if self.per_token_cond:
                temb = temb.unsqueeze(1).expand(-1, self.num_tokens, -1)
                temb = temb * (~self.t_free).view(1, -1, 1)
            slots.append(temb)
        for name in self.cond_order:
            v = self.cond_proj[name](cond[name])
            m = getattr(self, f"cond_map_{name}")
            gathered = v[:, m.clamp(min=0)]
            slots.append(gathered * (m >= 0).view(1, -1, 1))
        return torch.cat(slots, dim=-1), temb

    @staticmethod
    def _slice_cond(cond, sl):
        return cond[:, sl] if cond.dim() == 3 else cond

    def _layer_source(self, value, layer):
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            assert len(value) == self.depth, "per-layer source must provide one tensor per block"
            return value[layer]
        return value

    def query_tokens(self, ref, names=None, scale=False):
        """The trunk inputs of the mse streams `names` (default all): a learned query
        stream's embedding (its value is unused, presence marks it active), a `query:
        zeros` stream's all-zero action chunk; plus, with `scale`, the readout token of
        every `scale: token` stream among them. `ref` gives batch, device and dtype."""
        names = self.query_names if names is None else names
        out = {}
        for n in names:
            if n in self.zero_queries:
                sl = self.stream_slices[n]
                out[n] = ref.new_zeros(ref.shape[0], sl.stop - sl.start, self.query_dims[n])
            else:
                out[n] = self.query_embed[n]
            if scale and self.scale_modes.get(n) == "token":
                out[scale_token_name(n)] = self.scale_embed[n]
        return out

    def forward(self, tokens, t=None, sources=None, source_masks=None, cond=None,
                use_kv_cache=False, meta=None, valid=None, return_scale=False):
        """
        tokens:       dict with one (B, N_name, dim_name) tensor per token stream; clean streams
                      carry encoded observations, flow streams x_t
        t:            (B,) flow-matching timestep in [0, 1]; unused when no stream is flow.
                      Under `independent_flow_time`, a dict flow stream -> (B,) instead
        sources:      dict name -> (B, S, dim) tensor or list of `depth` tensors
        source_masks: dict name -> (B, S) bool, True = ignore
        cond:         dict name -> (B, rows, dim) per-frame AdaLN conditioning
        meta:         dict batch field -> tensor, the identity fields `model.embodiment` /
                      `model.camera` read (`meta_fields`)
        valid:        dict token stream -> (B, N_name) bool, False = padding: the token is
                      masked out as a key for every query
        return_scale: also return dict mse stream -> raw residual scale ((B, 1) for
                      `scale: token`/`pool`, (B, N) per token for `step`), for every
                      `scale:` stream whose inputs (and readout token) are present
        Returns dict name -> velocity (flow streams) / next-value prediction (direct streams).
        """
        sources, source_masks, cond = sources or {}, source_masks or {}, cond or {}
        ref = next(iter(tokens.values()))
        batch = ref.shape[0]
        c, temb = (self._build_cond(t, cond, batch, ref.device, ref.dtype)
                   if self.modulated else (None, None))

        active = [n for n in self.stream_order if n in tokens]
        subset = len(active) < len(self.stream_order)
        # cond/temb stay full-size: per-stream slots index the full layout either way
        parts = []
        for name in active:
            sl = self.stream_slices[name]
            if name in self.query_embed:
                parts.append(self.query_embed[name].expand(batch, -1, -1))
                continue
            if name in self.scale_parent:
                parts.append(self.scale_embed[self.scale_parent[name]].expand(batch, -1, -1))
                continue
            assert tokens[name].shape[1] == sl.stop - sl.start, (
                f"stream '{name}' got {tokens[name].shape[1]} tokens, layout expects "
                f"{sl.stop - sl.start}: the batch window is missing rows (a clean stream "
                f"reading future rows at inference? integrate with streams= to omit it)"
            )
            if name in self.clean_proj:
                # in fp32: the lift reads the stream's raw tokens, whose scale nothing bounds
                parts.append(run_fp32(self.clean_proj[name], tokens[name]))
            else:
                if name in self.time_concat:
                    slot = temb[name] if isinstance(temb, dict) else temb
                else:
                    slot = c
                parts.append(self.noisy_proj[name](
                    tokens[name], self._slice_cond(slot, self.stream_slices[name])
                ))
        x = torch.cat(parts, dim=1)
        memory = None
        if return_scale and "pool" in self.scale_modes.values():
            memory = self._pool_memory(x, active, valid)

        if subset:
            idx, out_slices, attn_mask = self._subset_layout(active)
            freqs = self.rope({a: getattr(self, f"pos_{a}")[idx] for a in self.pos_axes})
            routes = self._routes(idx)
        else:
            idx = None
            out_slices = self.stream_slices
            freqs = self.rope({a: getattr(self, f"pos_{a}") for a in self.pos_axes})
            attn_mask = self._mask()
            routes = self._routes()
        x, view_ids = self._identity_terms(x, meta, idx)
        if self.residual_fp32 and torch.is_autocast_enabled(x.device.type):
            # each block's branches still compute under autocast; `x + branch` promotes
            x = x.float()
        if valid:
            attn_mask = self._padded_mask(attn_mask, valid, out_slices, idx,
                                          x.shape[0], x.device)
        masks = [source_masks.get(name) for name in self.source_order] or None
        # the trailing positional: MoTBlock's routes, TransformerBlock's per-token camera ids
        extra = routes if self.expert_names else view_ids

        for i, block in enumerate(self.blocks):
            layer_sources = [self._layer_source(sources.get(name), i) for name in self.source_order]
            if not any(s is not None for s in layer_sources):
                layer_sources = None

            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(
                    block, x, c, layer_sources, masks,
                    freqs, attn_mask, use_kv_cache, extra, use_reentrant=False,
                )
            else:
                x = block(x, c, layer_sources, masks, freqs, attn_mask, use_kv_cache, extra)

        scales = {}
        if return_scale:
            for name, mode in self.scale_modes.items():
                if mode == "pool" and name in out_slices:
                    # the paper's head reads the decoder output before its final norm
                    scales[name] = self.scale_heads[name](x[:, out_slices[name]], memory)
        if self.final_norm is not None:
            x = self.final_norm(x)
        if return_scale:
            for name, mode in self.scale_modes.items():
                if mode == "token" and scale_token_name(name) in out_slices:
                    scales[name] = self.scale_heads[name](
                        x[:, out_slices[scale_token_name(name)]]).squeeze(1)
                elif mode == "step" and name in out_slices:
                    scales[name] = self.scale_heads[name](x[:, out_slices[name]]).squeeze(-1)
        out = {}
        for name in self.predict_names:
            src = self.direct_input.get(name, name)
            if src not in out_slices:
                continue
            sl = out_slices[src]
            full_sl = self.stream_slices[src]
            out[name] = self.heads[name](x[:, sl],
                                         None if c is None else self._slice_cond(c, full_sl))
            # a flow stream's forward output is a VELOCITY; its decoder applies to the
            # integrated endpoint in ode_solve, never here
            if name in self.decoders and name not in self.flow_names:
                out[name] = self.decoders[name](out[name])
        return (out, scales) if return_scale else out

    def _pool_memory(self, x, active, valid):
        """Mean over the conditioning tokens as they enter the trunk, padded tokens left
        out: the `pool` scale head's view of the observation. Zeros when the trunk has
        no conditioning token stream."""
        valid = valid or {}
        total, count, off = 0.0, 0.0, 0
        for name in active:
            sl = self.stream_slices[name]
            n = sl.stop - sl.start
            if name in self._clean_names:
                w = valid.get(name)
                w = (x.new_ones(x.shape[0], n) if w is None
                     else w.to(device=x.device, dtype=x.dtype))
                total = total + (x[:, off:off + n] * w.unsqueeze(-1)).sum(1)
                count = count + w.sum(1, keepdim=True)
            off += n
        if not torch.is_tensor(total):
            return x.new_zeros(x.shape[0], x.shape[-1])
        return total / count.clamp_min(1)


def _plain(cfg):
    try:
        from omegaconf import OmegaConf
        if OmegaConf.is_config(cfg):
            return OmegaConf.to_container(cfg, resolve=True)
    except ImportError:
        pass
    return dict(cfg or {})


class GenericModel(PredictiveModel):
    """One or more trunks plus the encoders that feed them: every method in the repo, told
    apart by config alone.

    `model:` builds one trunk (`type: transformer`, the default, or `mlp`). `nets:` instead
    splits the predicted streams over named trunks that share no parameters, each reading
    only the conditioning streams it lists:

        nets:
          critic: {streams: [q], inputs: [state, goal, chunk]}
          actor:  {streams: [action], inputs: [state, goal], model: {depth: 2}}
        targets: {critic: 0.005}          # EMA copies, moved by after_step()

    A net's `model:` overrides the top-level `model:` keys (all of them when it names a
    different `type`). `evaluate(streams, latent, inputs=, params=)` runs the nets owning
    `streams` on any latents -- the live weights, their EMA `target` copies, or `frozen`
    (detached weights, so a gradient reaches only the inputs) -- which is what the RL loss
    terms (rl_losses.py) build their targets and actor objectives from. `act(obs)` picks an
    action with the `actor:` block (planning/actors.py): the policy's output, a reranked
    sample, MPC through a world-model stream, or tree search.

    An mse stream with `residual: <conditioning stream>` predicts that stream's change: its
    head regresses the change divided by a running per-dim std of it (`delta_std`), and
    inference adds the rescaled change back -- gcsearch's world model.

    loss(batch) builds a per-call context (encoder latents, predictions, targets) via the base
    and sums the configured `losses:` terms. The pred/target rule is generic: a flow stream is
    seeded with noise -- or, when it declares a `source:` block, with its A2A seed (a history
    window or a context latent, see PredictiveModel.build_flow_seeds) -- and targets x1 - x0,
    a direct stream reads its input stream's tokens and targets its own encoded window.
    predict(obs) / rollout_latent(...) integrate the flow streams from the same start, or run
    a single deterministic forward when nothing is flow. No path here is stop-gradded: a
    jointly trained encoder is shaped by the flow loss through both x0 and x1, and collapse
    is held off by the terms that ground the latent (`ae_recon`, `sigreg`), not by cutting
    gradients.

    An `integration` loss term additionally runs that same solve WITH gradients during
    training (`_forward_integrate`), so the sampler's endpoint -- not just the velocity at a
    random t -- is supervised, at the cost of `num_steps` extra trunk passes per step.

    `trainable: [names]` (encoders and nets) freezes everything else, held in eval mode. A
    pixel probe is a finished run's config with a `pixel_decoder` added, `trainable:
    [decoder]`, and `ae_recon` terms on the streams to decode: the trunk is not run in
    training (no term reads it), and `reconstruct` / `prediction_errors` set the decoded
    latent beside the decoded prediction (experiments/eval/reconstruction.py).
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self.num_flow_steps = int(cfg.get("num_flow_steps", 1))
        self.cfg_scale = float(cfg.get("cfg_scale", 1.0))
        self.cfg_drop = tuple(cfg.get("cfg_drop", ()) or ())
        # `flow_time: {independent: true, ...}` -- UWM's training scheme, see _forward_train
        self.flow_time = dict(cfg.get("flow_time") or {})
        self.time_groups = self._build_time_groups(self.flow_time.get("groups"))
        clamp = cfg.get("inference_clamp")
        self.inference_clamp = {str(n): float(t) for n, t in dict(clamp).items()} if clamp else None
        inf = cfg.get("inference_streams")
        self.inference_streams = [str(n) for n in inf] if inf else None
        if self.inference_streams:
            unknown = [n for n in self.inference_streams if n not in self.predict_spec]
            assert not unknown, (
                f"inference_streams {unknown} are not predict streams "
                f"({sorted(self.predict_spec)})"
            )
        self.residual = {}
        for name, spec in self.predict_spec.items():
            src = spec.get("residual")
            if src is None:
                continue
            if spec.get("type") != "mse":
                raise ValueError(f"'{name}' declares residual, which only an mse stream takes")
            if src not in self.conditioning:
                raise ValueError(f"'{name}' is residual on '{src}', not a conditioning stream")
            self.residual[name] = src
            # one std per (token of a step, dim): a composite state's parts differ in scale
            self.register_buffer(self._dstd(name),
                                 torch.ones(tokens_per_step(self.conditioning[src]), int(spec["dim"])))
            self.register_buffer(self._dstd(name) + "_fit", torch.zeros((), dtype=torch.bool))
        self.target_rates = {str(k): float(v) for k, v in _plain(cfg.get("targets")).items()}
        unknown = [n for n in self.target_rates if n not in self.trunks()]
        if unknown:
            raise ValueError(f"targets name {unknown}, not nets ({sorted(self.trunks())})")
        self.target_nets = nn.ModuleDict({n: make_target(self.trunks()[n]) for n in self.target_rates})
        self.actor_cfg = self._config_actor = _plain(cfg.get("actor")) or None
        self._actor = None
        self.last_value = None
        self._check_decoders()
        self._frozen = []
        if cfg.get("trainable") is not None:
            self._freeze_except([str(n) for n in cfg.trainable])

    def _check_decoders(self):
        """A pixel decoder and its stream state the latent width and tokens per step in two
        places; a drift fails here, not as a shape error thousands of steps in."""
        specs = {**self.conditioning, **self.predict_spec}
        for term in self._decode_terms():
            dec, spec = term.decoder, specs[term.stream]
            if not isinstance(dec, PixelDecoderEncoder):
                continue
            if "dim" in spec and dec.in_dim != int(spec["dim"]):
                raise ValueError(f"ae_recon decodes '{term.stream}' ({spec['dim']}-dim) with a "
                                 f"decoder whose in_dim is {dec.in_dim}")
            if dec.tokens_per_step != tokens_per_step(spec):
                raise ValueError(f"ae_recon decodes '{term.stream}' ({tokens_per_step(spec)} "
                                 f"tokens per step) with a decoder whose tokens_per_step is "
                                 f"{dec.tokens_per_step}")

    def _freeze_except(self, names):
        modules = {**dict(self.encoders), **self.trunks()}
        unknown = [n for n in names if n not in modules]
        if unknown:
            raise ValueError(f"trainable names {unknown}, not encoders or nets ({sorted(modules)})")
        self.requires_grad_(False)
        for name, module in modules.items():
            if name in names:
                module.requires_grad_(True)
                continue
            if name in self.encoders:
                module.frozen = True
            self._frozen.append(module)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        for module in getattr(self, "_frozen", ()):
            module.eval()
        return self

    @staticmethod
    def _dstd(name):
        return "delta_std_" + name.replace(".", "_")

    def trunks(self):
        """{net name: trunk}; a model with no `nets:` has the one net `main`."""
        return dict(self.predictor.nets) if isinstance(self.predictor, NetGroup) else {"main": self.predictor}

    def after_step(self):
        for name, rate in self.target_rates.items():
            ema_update(self.target_nets[name], self.trunks()[name], rate)

    def _build_trunk(self, model, conditioning, predict, independent):
        model = dict(model)
        kind = model.pop("type", "transformer")
        # a config switching trunk type keeps the other type's keys (a merge cannot drop
        # them), so each trunk reads only its own
        if kind == "mlp":
            if independent:
                raise ValueError("an mlp trunk has no independent flow time")
            keep = ("width", "depth", "dropout")
            trunk = MLPTrunk(conditioning, predict, **{k: v for k, v in model.items() if k in keep})
        elif kind == "transformer":
            model.pop("width", None)
            trunk = TransformerTrunk(conditioning, predict, independent_flow_time=independent,
                                     **model)
        else:
            raise ValueError(f"unknown model type '{kind}'; use transformer or mlp")
        for name, spec in predict.items():
            dec = spec.get("decoder")
            if dec:
                assert dec in self.encoders, f"'{name}' names unknown decoder '{dec}'"
                trunk.decoders[name] = self.encoders[dec]
        return trunk

    def _build_predictor(self, cfg):
        independent = bool((cfg.get("flow_time") or {}).get("independent", False))
        base = _plain(cfg.get("model"))
        nets = _plain(cfg.get("nets"))
        every = [n for n, s in self.conditioning.items() if s.get("via", "tokens") is not None]
        self.token_inputs = set()
        if not self.predict_spec:
            self.net_of, self.net_inputs, self.net_cond = {}, {}, {}
            return NetGroup({})
        if not nets:
            self.net_of = {s: "main" for s in self.predict_spec}
            self.net_inputs = {"main": every}
            self.net_cond = {"main": self.conditioning}
            return self._build_trunk(base, self.conditioning, self.predict_spec, independent)
        self.net_of, self.net_inputs, self.net_cond, built = {}, {}, {}, {}
        for name, net in nets.items():
            streams = [str(s) for s in net.get("streams") or []]
            if not streams:
                raise ValueError(f"nets.{name} lists no streams")
            for s in streams:
                if s not in self.predict_spec:
                    raise ValueError(f"nets.{name} names '{s}', not a predict stream")
                if s in self.net_of:
                    raise ValueError(f"'{s}' is in nets {self.net_of[s]} and {name}")
                self.net_of[s] = name
            inputs = [str(i) for i in net.get("inputs") or every]
            bad = [i for i in inputs if i not in self.conditioning]
            if bad:
                raise ValueError(f"nets.{name} inputs {bad} are not conditioning streams")
            own = dict(net.get("model") or {})
            model = own if own.get("type", base.get("type", "transformer")) != base.get(
                "type", "transformer") else {**base, **own}
            # a `via: null` stream a net lists is a token input of that net alone: the
            # action chunk a critic or world model reads and a policy must not
            cond = {}
            for i in inputs:
                spec = self.conditioning[i]
                if spec.get("via", "tokens") is None:
                    spec = {**spec, "via": "tokens"}
                    self.token_inputs.add(i)
                cond[i] = spec
            self.net_inputs[name] = inputs
            self.net_cond[name] = cond
            built[name] = self._build_trunk(model, cond, {s: self.predict_spec[s] for s in streams},
                                            independent)
        loose = [s for s in self.predict_spec if s not in self.net_of]
        if loose:
            raise ValueError(f"predict streams {loose} belong to no net")
        return NetGroup(built)

    def required_inputs(self, streams):
        """The conditioning streams a pass over the predict `streams` reads."""
        out = []
        for name, trunk in self.trunks().items():
            own = [s for s in streams if self.net_of.get(s) == name]
            if not own:
                continue
            if isinstance(trunk, TransformerTrunk):
                need = trunk.required_streams(own) + trunk.source_order + trunk.cond_order
            else:
                need = self.net_inputs[name]
            out += [n for n in need if n not in out]
        for s in streams:
            src = self.residual.get(s)
            if src is not None and src not in out:
                out.append(src)
        return out

    def encode(self, obs, streams):
        """Encode the conditioning `streams` of a batch -> {stream: latent}."""
        clean, sources, cond, hidden = self._condition(obs, token_streams=set(streams),
                                                       only=set(streams))
        return {**clean, **sources, **cond, **hidden}

    def encode_input(self, name, raw):
        """Raw rows (B, rows, dim) of conditioning stream `name` (an action chunk a policy
        proposed, say) -> the latent its encoder makes of them, as `_condition` would."""
        enc = self.conditioning[name].get("encoder")
        return self.run_encoder(enc, raw) if enc else raw

    def policy_action(self, stream, raw, deterministic=False):
        """A policy stream's head output -> (action, log_prob or None); see nets.policy_action."""
        return policy_action(self.predict_spec[stream], raw, deterministic=deterministic)

    def linked(self, stream, raw):
        """A value stream's raw head output -> its value: `link: sigmoid` squashes a logit
        into (0, 1) (gcsearch's gamma ** decisions), `identity` (the default) leaves it. A
        one-number head comes back as (B,)."""
        if raw.shape[1:].numel() == 1:
            raw = raw.reshape(-1)
        link = self.predict_spec[stream].get("link", "identity")
        if link == "sigmoid":
            return torch.sigmoid(raw)
        if link != "identity":
            raise ValueError(f"'{stream}' link is '{link}'; use identity or sigmoid")
        return raw

    def evaluate_batch(self, streams, batch, params="live"):
        """`evaluate` on a batch: the conditioning the predict `streams` read is encoded from
        it, and the identity fields and token validity the trunk reads are taken from it too
        (camera ids, empty or masked camera slots). -> {stream: output}."""
        streams = [streams] if isinstance(streams, str) else list(streams)
        latent = self.encode(batch, self.required_inputs(streams))
        meta, valid = self._trunk_inputs(batch)
        return self.evaluate(streams, latent, params=params, meta=meta, valid=valid)

    def evaluate(self, streams, latent, inputs=None, params="live", scale=False, meta=None,
                 valid=None):
        """Run the nets owning the predict `streams` on encoded conditioning `latent`.

        `inputs` overrides conditioning streams: {stream: other latent's name, or a tensor}
        (`{state: next_state}` evaluates at the next state). `params`: live | target (the
        EMA copy, see `targets:`) | frozen (live weights, detached). Flow streams are sampled
        by integration. Residual streams come back as states; `scale` adds `<stream>.scale`
        raw HT scales. -> {stream: output}.

        `meta` is the identity fields the trunk reads (`model.embodiment` / `model.camera`)
        and `valid` {stream: (B, N) bool} the token validity of the latents (an empty
        camera slot is nobody's key). An override by name carries the named stream's
        validity with it; one by tensor has none."""
        streams = [streams] if isinstance(streams, str) else list(streams)
        latent = dict(latent)
        valid = dict(valid or {})
        for k, v in (inputs or {}).items():
            latent[k] = latent[v] if isinstance(v, str) else v
            if isinstance(v, str) and v in valid:
                valid[k] = valid[v]
            else:
                valid.pop(k, None)
        nets, out, by_net = self.trunks(), {}, {}
        for s in streams:
            by_net.setdefault(self.net_of[s], []).append(s)
        for name, want in by_net.items():
            if params == "target":
                if name not in self.target_nets:
                    raise ValueError(f"no target copy of net '{name}': list it under `targets:`")
                net = self.target_nets[name]
            elif params in ("live", "frozen"):
                net = nets[name]
            else:
                raise ValueError(f"unknown params '{params}'; use live, target or frozen")
            need = (net.required_streams(want) + net.source_order + net.cond_order
                    if isinstance(net, TransformerTrunk) else self.net_inputs[name])
            missing = [i for i in need if i not in latent]
            if missing:
                raise ValueError(f"evaluating {want} needs conditioning streams {missing}")
            routed = {"tokens": {}, "cross": {}, "cond": {}}
            for i in need:
                routed[self.net_cond[name][i].get("via", "tokens")][i] = latent[i]
            tokens, sources, cond = routed["tokens"], routed["cross"], routed["cond"]
            if any(s in net.flow_names for s in want):
                res = net.integrate(tokens, sources, cond=cond, num_steps=self.num_flow_steps,
                                    streams=want, use_kv_cache=False)
            else:
                ref = next(iter({**tokens, **sources, **cond}.values()))
                q = net.query_tokens(ref, [s for s in want if s in net.query_names], scale=scale)
                call = (lambda *a, **k: frozen_call(net, *a, **k)) if params == "frozen" else net
                mask = {i: valid[i] for i in tokens if i in valid} or None
                res = call({**tokens, **q}, None, sources, cond=cond, return_scale=scale,
                           meta=meta, valid=mask)
                if scale:
                    res, sc = res
                    res.update({f"{k}.scale": v for k, v in sc.items() if k in want})
            out.update({k: v for k, v in res.items() if k in want or k.endswith(".scale")})
        return self._post(out, latent)

    def _post(self, out, latent):
        """Residual streams' standardized changes -> predicted states."""
        for name, src in self.residual.items():
            if name in out and src in latent:
                out[name] = latent[src] + self._delta_std(name, out[name]) * out[name]
        return out

    def _delta_std(self, name, like):
        """The (k, D) delta std of `name` tiled over the steps of a (B, steps * k, D) tensor."""
        std = getattr(self, self._dstd(name)).to(like.dtype)
        return std.repeat(like.shape[1] // std.shape[0], 1)

    @torch.no_grad()
    def _fit_delta(self, name, delta):
        k = getattr(self, self._dstd(name)).shape[0]
        delta = delta.detach().float()
        std = delta.reshape(delta.shape[0], -1, k, delta.shape[-1]).flatten(0, 1).std(0)
        std = torch.maximum(std, 0.1 * std.median()).clamp_min(1e-4)
        buf, fit = getattr(self, self._dstd(name)), getattr(self, self._dstd(name) + "_fit")
        if bool(fit):
            buf.lerp_(std, 0.01)
        else:
            buf.copy_(std)
            fit.fill_(True)

    def act(self, obs, explore=False):
        """A normalized action chunk (B, T, A) for each row of `obs`, whose goal fields carry
        the goal as their sampled rows (see `goal_fields`), by the `actor:` block."""
        if self._actor is None:
            from ..planning.actors import build_actor
            self._actor = build_actor(self.actor_cfg or {"type": "policy"}, self)
        self.eval()
        return self._actor(obs, explore=explore)

    def set_actor(self, cfg):
        """Replace the `actor:` block (an eval overriding how the model is driven); None
        restores the config's own."""
        self.actor_cfg = (_plain(cfg) or None) if cfg is not None else self._config_actor
        self._actor = None

    def _forward_train(self, clean, sources, cond, targets, seeds=None, meta=None, valid=None):
        seeds = seeds or {}
        flow = {n: targets[n] for n in self.predictor.flow_names}
        t, x_t, target = None, {}, {}
        clean_rows = {}
        if flow and self.predictor.independent_flow_time:
            t = self._sample_independent_time(flow)
            x0 = {n: (seeds[n] if seeds.get(n) is not None else torch.randn_like(v))
                  for n, v in flow.items()}
            x_t = {n: (1 - t[n].view(-1, 1, 1)) * x0[n] + t[n].view(-1, 1, 1) * flow[n]
                   for n in flow}
            target.update({n: flow[n] - x0[n] for n in flow})
            clean_rows = {n: t[n] >= 1.0 for n in flow}
        elif flow:
            ref = next(iter(flow.values()))
            t = sample_flow_time(ref.shape[0], ref.device)
            tb = t.view(-1, 1, 1)
            x0 = {n: (seeds[n] if seeds.get(n) is not None else torch.randn_like(v))
                  for n, v in flow.items()}
            x_t = {n: (1 - tb) * x0[n] + tb * flow[n] for n in flow}
            target.update({n: flow[n] - x0[n] for n in flow})
        target.update({n: targets[n] for n in self.predictor.direct_input})
        target.update({n: targets[n] for n in self.predictor.query_names if n in targets})
        inputs = {**clean, **sources, **cond}
        for n, src in self.residual.items():
            delta = targets[n] - inputs[src]
            if self.training:
                self._fit_delta(n, delta)
            target[n] = delta / self._delta_std(n, delta)

        ref = next(iter({**clean, **x_t, **targets}.values()))
        queries = self.predictor.query_tokens(ref, scale=True)
        scale = {}
        if self.predictor.scale_modes:
            pred, scale = self.predictor({**clean, **x_t, **queries}, t, sources, cond=cond,
                                         meta=meta, valid=valid, return_scale=True)
        else:
            pred = self.predictor({**clean, **x_t, **queries}, t, sources, cond=cond,
                                  meta=meta, valid=valid)
        for n, rows in clean_rows.items():
            # a stream handed in clean is conditioning on that row, not a prediction: its
            # velocity target needs the x0 the clean input no longer carries, so the row
            # scores zero rather than noise
            target[n] = torch.where(rows.view(-1, 1, 1), pred[n].detach(), target[n])
        return pred, target, scale

    def _forward_rollout(self, stream, steps, prefix, clean, sources, cond, targets, pred,
                         meta, valid, target_valid):
        """RoboJEPA's autoregressive rollout of the direct stream `stream`.

        Input position p of the stream's `input` predicts target position p (the next
        step), so for a prefix tau the history is the true latents 0..tau, the
        teacher-forced prediction of tau + 1 written into input position tau + 1, and then
        `steps - 1` further trunk passes, each reading position tau + h and writing its
        prediction into tau + h + 1. Every pass runs the full window: the causal mask keeps
        the not-yet-overwritten future inputs out of every output that is read. Inputs fed
        back are detached (RoboJEPA's rollout_stop_gradient); actions and proprioception are
        the recorded ones throughout.

        `random` draws one tau in [0, P - steps] with P the batch's fewest valid target
        steps (none when P < steps); `all` uses every tau up to the longest clip's limit,
        each sample scored only where its targets are valid.
        """
        src = self.predictor.direct_input[stream]
        per = self._tokens_per_step[src]
        z, tf, tgt = clean[src], pred[stream], targets[stream]
        B, N, D = z.shape
        T = N // per
        assert steps <= T, f"rollout of {steps} steps does not fit a {T}-step window"
        tv = (target_valid if target_valid is not None
              else torch.ones(B, N, dtype=torch.bool, device=z.device))
        tv_steps = tv.view(B, T, per).any(-1)
        valid_steps = tv_steps.long().sum(1)
        if prefix == "random":
            limit = int(valid_steps.min())
            taus = ([int(torch.randint(limit - steps + 1, ()).item())]
                    if limit >= steps else [])
        else:
            taus = list(range(int(valid_steps.max()) - steps + 1))

        def at(x, p):
            return x.view(B, T, per, *x.shape[2:])[:, p]

        rollouts = []
        for tau in taus:
            hist = z.detach().view(B, T, per, D).clone()
            hist[:, tau + 1] = at(tf, tau).detach().to(hist.dtype)
            # the copy baseline: the last true latent, held for every step
            last = at(z, tau).detach()
            out_steps = [(at(tf, tau).detach(), at(tgt, tau), at(tv, tau), last)]
            for h in range(1, steps):
                p = tau + h
                out = self.predictor({**clean, src: hist.flatten(1, 2)}, None, sources,
                                     cond=cond, meta=meta, valid=valid)[stream]
                step_pred = at(out, p)
                out_steps.append((step_pred, at(tgt, p), at(tv, p), last))
                if p + 1 < T:
                    hist = hist.clone()
                    hist[:, p + 1] = step_pred.detach().to(hist.dtype)
            rollouts.append(out_steps)
        return rollouts

    def _build_time_groups(self, groups):
        """`flow_time.groups` -> a list of stream-name lists, one per independent time draw.

        Streams in one group share every draw, endpoint pins included; every other flow
        stream is its own group. UWM noises all observation modalities with ONE time, so
        two cameras' futures belong together: drawn apart, policy mode -- every future at
        noise -- is the product of their pin probabilities, a sliver of training.
        """
        flow = list(self.predictor.flow_names)
        listed = [[str(n) for n in group] for group in (groups or [])]
        seen = {}
        for group in listed:
            for name in group:
                if name not in flow:
                    raise ValueError(
                        f"flow_time.groups names '{name}', not a flow stream ({flow})"
                    )
                if name in seen:
                    raise ValueError(f"flow_time.groups lists '{name}' twice")
                seen[name] = group
            if len(group) < 2:
                raise ValueError(f"flow_time.groups entry {group} groups nothing")
            for key in ("noise_prob", "clean_prob"):
                value = self.flow_time.get(key)
                if hasattr(value, "get") and len({value.get(n, 0.0) for n in group}) > 1:
                    raise ValueError(
                        f"flow_time.{key} gives the members of group {group} different "
                        f"probabilities, but a group shares one draw"
                    )
        return listed + [[n] for n in flow if n not in seen]

    def _sample_independent_time(self, flow):
        """One t per time group per row (UWM; see `_build_time_groups`). Each draw follows
        the usual schedule, and then with `noise_prob` is pinned to t=0 and with
        `clean_prob` to t=1 -- the two endpoints every inference mode sets a stream to (a
        future marginalized at noise, or actions / future handed in clean), which a
        continuous draw would almost never visit. Both may be a float for every stream or a
        {stream: p} map.
        """
        cfg = self.flow_time
        ref = next(iter(flow.values()))
        B, device = ref.shape[0], ref.device

        def prob(key, name):
            value = cfg.get(key, 0.0)
            return float(value.get(name, 0.0) if hasattr(value, "get") else value)

        out = {}
        for group in self.time_groups:
            members = [n for n in group if n in flow]
            if not members:
                continue
            t = sample_flow_time(B, device)
            u = torch.rand(B, device=device)
            p_noise, p_clean = prob("noise_prob", members[0]), prob("clean_prob", members[0])
            t = torch.where(u < p_noise, torch.zeros_like(t), t)
            t = torch.where((u >= p_noise) & (u < p_noise + p_clean), torch.ones_like(t), t)
            out.update({name: t for name in members})
        return out

    def _forward_integrate(self, clean, sources, cond, seeds, num_steps):
        # deliberately unguided: the term supervises the unguided endpoint, and a guided
        # solve would double its already num_steps-fold cost
        out = self.predictor.integrate(
            clean, sources, cond=cond, num_steps=num_steps, x0=seeds or {},
            apply_decoders=False, use_kv_cache=False,
        )
        return {name: out[name] for name in self.predictor.flow_names}

    def predict(self, obs, streams=None, clamp=None):
        """Integrate the flow streams. `streams` (default: cfg `inference_streams`,
        else all) restricts integration to those predict streams; only the clean token
        streams they attend are encoded, so the batch needs no rows for the rest --
        e.g. a policy-only pass on a selfwam arm needs no future action chunk.

        `clamp` (default: cfg `inference_clamp`) picks a UWM sampling mode by pinning
        flow streams at noise (0) or clean (1); see `_clamp`."""
        self.eval()
        streams = list(streams) if streams is not None else self.inference_streams
        with torch.no_grad():
            token_subset = None
            if streams is not None:
                token_subset = set(self.required_inputs(streams))
            clean, sources, cond, hidden = self._condition(obs, token_streams=token_subset)
            encoded = {**clean, **sources, **cond, **hidden}
            clean = {**clean, **{k: v for k, v in hidden.items() if k in self.token_inputs}}
            if streams is None:
                seeds = self.build_flow_seeds(obs, encoded, training=False)
            else:
                seeds = {n: self._build_seed(n, src, obs, encoded, training=False)
                         for n, src in self._flow_sources.items() if n in streams} or None
            return self.predictor.rollout(
                clean, sources, cond=cond, num_steps=self.num_flow_steps,
                cfg_scale=self.cfg_scale, cfg_drop=self.cfg_drop, x0=seeds,
                streams=streams, clamp=self._clamp(obs, clamp),
            )

    def _clamp(self, obs, clamp=None):
        """`{stream: t}` (the call's, else cfg `inference_clamp`) -> the trunk's
        `{stream: (t, value)}`. A stream pinned at t=0 is held at fresh noise; one pinned
        clean (t=1) is encoded from its own window in `obs`, which must then carry it."""
        clamp = clamp if clamp is not None else self.inference_clamp
        if not clamp:
            return None
        for group in self.time_groups:
            pinned = {float(clamp[n]) for n in group if n in clamp}
            if pinned and (len(pinned) > 1 or not all(n in clamp for n in group)):
                raise ValueError(
                    f"clamp {dict(clamp)} pins time group {group} only in part; its members "
                    f"share one time in training, so pin all of them, at one t, or none"
                )
        out = {}
        for name, t in clamp.items():
            value = None
            if float(t) >= 1.0:
                value = self._encode(name, self.predict_spec[name], obs)
            out[name] = (float(t), value)
        return out

    def _act_stream(self):
        """The conditioning stream carrying the action: its name, the batch field it reads,
        and whether it enters as AdaLN cond."""
        entry = action_entry(self.conditioning)
        if entry is None:
            raise ValueError(
                "rolling this model forward drives it with actions, but no conditioning "
                "stream carries them. Mark one with `role: action`."
            )
        name, field = entry
        return name, field, self.conditioning[name].get("via", "tokens") == "cond"

    @torch.no_grad()
    def rollout_final_state(self, obs, action_candidates, stream=None):
        """Roll the world model (predict-state config) forward over an action sequence.

        obs:               dict field -> (N, obs_len, dim) conditioning windows, one row
                           per candidate (CEM flattens its (bs, num_samples) grid to N).
        action_candidates: (N, horizon, action_dim) proposed action sequences.
        stream:            which predicted stream to roll and return. Defaults to the
                           model's only predicted stream.

        Rolls forward `chunk_action` steps at a time, feeding each predicted window back
        in as conditioning, until `horizon` action steps are consumed. Returns the final
        prediction (N, dim), in the same (normalized/latent) space as training.
        """
        self.eval()
        if stream is None:
            assert len(self.predict_spec) == 1, (
                f"model predicts {sorted(self.predict_spec)}; pass stream= to pick one"
            )
            stream = next(iter(self.predict_spec))
        act_name, act_field, _ = self._act_stream()
        chunk_action = len(parse_index(self.conditioning[act_name]["index"]))
        state_field = self.predict_spec[stream].get("from", stream)
        obs = {k: v.clone() for k, v in obs.items()}

        horizon = action_candidates.shape[1]
        last_state = None
        for start in range(0, horizon, chunk_action):
            step = {**obs}
            step[act_field] = action_candidates[:, start:start + chunk_action]
            clean, sources, cond, _ = self._condition(step)
            pred = self.predictor.rollout(
                clean, sources, cond=cond, num_steps=self.num_flow_steps,
            )[stream]
            last_state = pred[:, -1]
            # pred may be shorter than the context window, e.g. a single-step wm
            window = torch.cat([obs[state_field], pred], dim=1)
            obs[state_field] = window[:, -obs[state_field].shape[1]:]

        return last_state

    @torch.no_grad()
    def rollout_latent(self, obs, action_candidates, stream, past_actions=None):
        """Autoregressive rollout for an encoded (latent) world model: encode the pixel context
        once, then feed each predicted latent back in as context (never re-encoding), sliding
        one frame's worth of tokens per step.

        obs:               dict; the encoded conditioning field is (N, ctx_frames, C, H, W),
                           one row per candidate (CEM flattens its (bs, num_samples) grid).
        action_candidates: (N, horizon, action_dim), already in the model's normalized units.

        Returns the final predicted latent (N, tokens_per_frame, dim) -- the same space the
        predicted stream and an encoded goal live in.
        """
        self.eval()
        spec = self.predict_spec[stream]
        enc = spec["encoder"]
        # a direct stream names its feedback stream; a flow stream shares its encoder
        # with exactly one conditioning stream
        ctx_name = spec.get("input") or next(
            n for n, s in self.conditioning.items() if s.get("encoder") == enc
        )
        act_name, _, act_is_cond = self._act_stream()
        ctx_field = self.conditioning[ctx_name].get("from", ctx_name)
        grid = self.conditioning[ctx_name].get("grid", (1, 1))
        per_frame = int(grid[0]) * int(grid[1])
        ctx_frames = len(parse_index(self.conditioning[ctx_name]["index"]))
        ctx_tokens = ctx_frames * per_frame
        act_window = len(parse_index(self.conditioning[act_name]["index"]))

        latent = self.run_encoder(enc, obs[ctx_field])
        cand = action_candidates
        horizon = cand.shape[1]

        if is_direct(spec):
            # action j drives frame j -> j+1, so each forward consumes ONE new action and
            # predicts ONE frame. Pre-context slots take `past_actions` if given, else zero.
            if past_actions is not None and past_actions.shape[1] > 0:
                pad = past_actions[:, -(act_window - 1):].to(cand.dtype)
                if pad.shape[1] < act_window - 1:
                    zeros = cand.new_zeros(cand.shape[0], act_window - 1 - pad.shape[1], cand.shape[-1])
                    pad = torch.cat([zeros, pad], dim=1)
            else:
                pad = cand.new_zeros(cand.shape[0], act_window - 1, cand.shape[-1])
            acts = torch.cat([pad, cand], dim=1)
            step, windows = 1, [acts[:, t:t + act_window] for t in range(horizon)]
        else:
            step = act_window
            windows = [cand[:, s:s + act_window] for s in range(0, horizon, act_window)]

        # must match what _condition does at training time, window by window
        act_enc = self.conditioning[act_name].get("encoder")
        if act_enc:
            windows = [self.encoders[act_enc](w) for w in windows]

        last = None
        for act in windows:
            tokens, cond = {ctx_name: latent}, {}
            if act_is_cond:
                cond[act_name] = act
            else:
                tokens[act_name] = act
            out = self.predictor.rollout(tokens, cond=cond, num_steps=self.num_flow_steps)[stream]
            last = out[:, -per_frame:] if step == 1 else out
            latent = torch.cat([latent, last], dim=1)[:, -ctx_tokens:]
        return last[:, -per_frame:]

    def _decode_terms(self):
        return [t for t in self.loss_terms if isinstance(t, AEReconLoss)]

    @torch.no_grad()
    def reconstruct(self, batch):
        """{stream: {frame, decoded latent[, decoded prediction]}}, uint8 (B, steps, 3, H, W),
        one entry per `ae_recon` term. The frame against the decoded latent is what the
        encoder dropped; the decoded latent against the decoded prediction (a full rollout,
        as `predict` runs it) is what the trunk got wrong."""
        was_training = self.training
        try:
            rolled = self.predict(batch) if self._trunk_streams() else {}
            out = {}
            for term in self._decode_terms():
                latent, frames = self._encoded_and_frames(term, batch)
                decoded = term.decoder(latent)
                out[term.stream] = {"frame": to_uint8(target_frames(frames, decoded.shape)),
                                    "decoded latent": to_uint8(decoded)}
                if term.stream in rolled:
                    out[term.stream]["decoded prediction"] = to_uint8(term.decoder(rolled[term.stream]))
        finally:
            self.train(was_training)
        return out

    @torch.no_grad()
    def prediction_errors(self, batch):
        """{stream: per-pixel MSE of the decoded prediction against the frames}, in the
        `ae_recon` terms' [0, 1] units."""
        if not self._trunk_streams():
            return {}
        was_training = self.training
        try:
            rolled = self.predict(batch)
            out = {}
            for term in self._decode_terms():
                if term.stream not in rolled:
                    continue
                pred = term.decoder(rolled[term.stream]).float()
                _, frames = self._encoded_and_frames(term, batch, encode=False)
                out[term.stream] = F.mse_loss(pred, target_frames(frames, pred.shape))
        finally:
            self.train(was_training)
        return out

    def _trunk_streams(self):
        return [t.stream for t in self._decode_terms() if t.stream in self.predict_spec]

    def _encoded_and_frames(self, term, batch, encode=True):
        spec = {**self.conditioning, **self.predict_spec}[term.stream]
        raw = self._raw(term.stream, spec, batch)
        frames = raw.float() / 255 if raw.dtype == torch.uint8 else raw.float()
        return (self._encode(term.stream, spec, batch) if encode else None), frames

    def summary(self):
        frozen = [n for n, m in {**dict(self.encoders), **self.trunks()}.items() if m in self._frozen]
        return {
            **super().summary(),
            **({"frozen": ", ".join(frozen)} if self._frozen else {}),
            "num_tokens": self.predictor.num_tokens,
            "num_flow_steps": self.num_flow_steps,
            "experts": list(self.predictor.expert_names) or None,
        }
