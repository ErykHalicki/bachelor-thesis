"""Trunks and groups of them: what a GenericModel's `model:`/`nets:` config builds.

A trunk maps a set of conditioning streams to a set of predicted streams. Two kinds:

    transformer  TransformerTrunk (generic_model.py): one token sequence, attention masks
    mlp          MLPTrunk: every input flattened and concatenated, one MLP, a linear head per
                 predicted stream. For low-dimensional states, where a transformer over a
                 handful of tokens buys nothing.

`nets:` splits the predicted streams over named trunks that share no parameters, each
reading only the conditioning streams it lists (`inputs:`). That is how one config holds an
actor and a critic, twin critics, or a world model beside a value: NetGroup runs each net on
its own inputs and presents the same interface as a single trunk. A net listed under
`targets:` also keeps an EMA copy, the target network a TD loss bootstraps from.

Predicted stream types a trunk serves as learned queries (no noise, no data input):
`mse` (regress a data target), `value` (a scalar or vector head with no data target, scored
by an RL loss) and `gaussian` (a mean and log-std per coordinate, the head twice `dim` wide).
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

from ..utils.spec import parse_index, tokens_per_step
from .layers import TimestepEmbedder

QUERY_TYPES = ("mse", "value", "gaussian")
LOG_STD = (-5.0, 2.0)


def is_query(spec):
    return spec.get("type") in QUERY_TYPES


def head_dim(spec):
    """Width of a predicted stream's head output per token."""
    return 2 * int(spec["dim"]) if spec.get("type") == "gaussian" else int(spec["dim"])


def stream_tokens(spec):
    return len(parse_index(spec["index"])) * tokens_per_step(spec)


def gaussian_parts(raw):
    """A gaussian head's (B, N, 2D) output -> (mean, log_std), log_std clamped."""
    mean, log_std = raw.chunk(2, dim=-1)
    return mean, log_std.clamp(*LOG_STD)


def gaussian_sample(raw, squash=False, deterministic=False):
    """(action, log_prob per sample) from a gaussian head's output: the reparameterized draw
    (the mean when `deterministic`), tanh-squashed with the Jacobian correction when
    `squash`. log_prob sums over every token and coordinate."""
    mean, log_std = gaussian_parts(raw)
    std = log_std.exp()
    x = mean if deterministic else mean + std * torch.randn_like(mean)
    logp = (-0.5 * ((x - mean) / std).square() - log_std - 0.9189385332046727).flatten(1).sum(1)
    if squash:
        logp = logp - (2 * (0.6931471805599453 - x - F.softplus(-2 * x))).flatten(1).sum(1)
        x = torch.tanh(x)
    return x, logp


def policy_action(spec, raw, deterministic=False):
    """A policy stream's output -> (action, log_prob or None) in the action field's units.

    mse: the output itself. gaussian, by `squash`: tanh (SAC: a reparameterized draw squashed
    by tanh, Jacobian-corrected log_prob), bounded (DreamerV3: Normal(tanh(mean), std) with
    std in [min_std, max_std], the draw clipped to [-1, 1]) or none. Squashed actions are
    scaled by `bound` (default 1)."""
    if spec.get("type") != "gaussian":
        return raw, None
    bound = float(spec.get("bound", 1.0))
    squash = spec.get("squash", "tanh")
    if squash == "bounded":
        dist = bounded_normal(spec, raw)
        u = dist.mean if deterministic else dist.sample()
        return bound * u.clamp(-1, 1), dist.log_prob(u).flatten(1).sum(1)
    x, logp = gaussian_sample(raw, squash=squash == "tanh", deterministic=deterministic)
    return (bound * x if squash == "tanh" else x), logp


def bounded_normal(spec, raw):
    """DreamerV3's actor distribution from a gaussian head's (B, N, 2D) output."""
    mean, pre = raw.chunk(2, dim=-1)
    lo, hi = float(spec.get("min_std", 0.1)), float(spec.get("max_std", 1.0))
    std = (hi - lo) * torch.sigmoid(pre + 2.0) + lo
    return torch.distributions.Normal(torch.tanh(mean), std)


class FlowSolver:
    """Inference over a trunk's `forward`: Euler integration of its flow streams, or one
    deterministic pass when it has none. Shared by every trunk kind; a trunk provides
    `forward`, `query_tokens`, `clear_cache` and the stream tables (`flow_names`,
    `query_names`, `predict_names`, `stream_slices`, `stream_dims`, `decoders`,
    `independent_flow_time`)."""

    @torch.no_grad()
    def rollout(self, tokens, sources=None, source_masks=None, cond=None, num_steps=10,
                cfg_scale=1.0, cfg_drop=(), x0=None, streams=None, clamp=None, meta=None,
                valid=None):
        """One inference pass: Euler-integrate the flow streams from noise (or the A2A
        seeds in `x0`), or -- when nothing is flow -- a single deterministic forward.
        Returns dict name -> prediction. `streams` restricts integration to those
        predict streams; `tokens` then carries only the clean streams they attend
        (`required_streams`), and the separability guard refuses subsets whose outputs
        would differ from the full pass.
        """
        assert tokens, "rollout needs at least one clean stream"
        if not self.flow_names:
            ref = next(iter(tokens.values()))
            tokens = {**tokens, **self.query_tokens(
                ref, [n for n in self.query_names if streams is None or n in streams])}
            return self(tokens, None, sources, source_masks, cond=cond, meta=meta, valid=valid)
        assert not (meta or valid), "identity/padding fields reach direct trunks only so far"
        return self.ode_solve(tokens, sources, source_masks, cond=cond, num_steps=num_steps,
                              cfg_scale=cfg_scale, cfg_drop=cfg_drop, x0=x0, streams=streams,
                              clamp=clamp)

    @torch.no_grad()
    def ode_solve(self, tokens, sources=None, source_masks=None, cond=None, num_steps=10,
                  cfg_scale=1.0, cfg_drop=(), x0=None, streams=None, clamp=None):
        """Euler integration under no_grad: the inference path. See `integrate`."""
        return self.integrate(tokens, sources, source_masks, cond=cond, num_steps=num_steps,
                              cfg_scale=cfg_scale, cfg_drop=cfg_drop, x0=x0, streams=streams,
                              clamp=clamp)

    def integrate(self, tokens, sources=None, source_masks=None, cond=None, num_steps=10,
                  cfg_scale=1.0, cfg_drop=(), x0=None, apply_decoders=True,
                  use_kv_cache=True, streams=None, clamp=None):
        """Euler integration from noise; returns dict name -> prediction per predicted stream.

        tokens holds the clean streams only; noise for flow streams is drawn internally
        unless `x0` carries a stream's A2A seed, which then IS the integration start.
        cfg_scale > 1.0 amplifies the velocity against a second pass with the sources named in
        cfg_drop removed; the conditional pass caches cross-attention K/V across steps, the drop
        pass runs uncached. Direct streams (if any) are read off the final step. A flow
        stream's `decoder:` (if any) maps its integrated endpoint back to raw space here.

        This is the differentiable form -- `ode_solve` is the same thing under no_grad.
        An `integration` loss calls it WITH grad to supervise the endpoint the sampler
        actually produces, at N times the cost of one forward: the backward then runs the
        full Euler chain, so peak activation memory grows with `num_steps`.
        `apply_decoders=False` leaves the endpoint in flow space (the loss decodes it
        itself when it wants raw space), and `use_kv_cache=False` recomputes the
        cross-attention K/V every step rather than reusing step 0's under autograd.

        `clamp` (independent flow time only) pins flow streams instead of integrating them:
        a dict name -> (t, value). The stream enters every step at time t holding `value`;
        when value is None, its x0 -- the A2A seed in `x0` if it has one, else fresh noise --
        and it is left out of the result. That is how one
        UWM-style model is sampled in each of its modes: a future pinned at noise (t=0)
        marginalizes it (policy), actions pinned clean (t=1) condition the future on them
        (forward dynamics), a future pinned clean recovers the actions (inverse dynamics).
        """
        assert tokens, "integrate needs at least one clean stream"
        ref = next(iter(tokens.values()))
        B, device, dtype = ref.shape[0], ref.device, ref.dtype
        sources, x0 = sources or {}, x0 or {}

        clamp = dict(clamp or {})
        assert not clamp or self.independent_flow_time, (
            "clamping a flow stream needs `independent_flow_time`: with one shared t the "
            "trunk cannot hold one stream clean while another is denoised"
        )
        pinned = {}
        for name, (t_fixed, value) in clamp.items():
            assert name in self.flow_names, f"clamp names '{name}', not a flow stream"
            n = self.stream_slices[name].stop - self.stream_slices[name].start
            if value is None:
                # t=0 is the flow's x0: the stream's A2A seed when it has one (training
                # noises toward the seed, not toward a Gaussian), fresh noise otherwise
                value = x0.get(name)
            pinned[name] = (
                torch.full((B,), float(t_fixed), device=device, dtype=dtype),
                value.to(device=device, dtype=dtype) if value is not None
                else torch.randn(B, n, self.stream_dims[name], device=device, dtype=dtype),
            )
        flow_active = [n for n in self.flow_names if n not in pinned]
        query_active = self.query_names
        if streams is not None:
            unknown = [n for n in streams if n not in self.predict_names]
            assert not unknown, f"streams={unknown} are not predict streams ({self.predict_names})"
            flow_active = [n for n in self.flow_names if n in streams and n not in pinned]
            query_active = [n for n in self.query_names if n in streams]
        # value unused (forward reads the embedding); presence marks the stream active
        tokens = {**tokens, **self.query_tokens(ref, query_active)}
        x = {}
        for name in flow_active:
            n = self.stream_slices[name].stop - self.stream_slices[name].start
            seed = x0.get(name)
            if seed is not None:
                assert seed.shape[1:] == (n, self.stream_dims[name]), (
                    f"x0 seed for '{name}' is {tuple(seed.shape[1:])}, stream flows "
                    f"({n}, {self.stream_dims[name]})"
                )
                x[name] = seed.to(device=device, dtype=dtype)
            else:
                x[name] = torch.randn(B, n, self.stream_dims[name], device=device, dtype=dtype)

        use_cfg = cfg_scale != 1.0 and any(sources.get(name) is not None for name in cfg_drop)
        uncond_sources = {k: v for k, v in sources.items() if k not in cfg_drop}
        self.clear_cache()

        dt = 1.0 / num_steps
        out = {}
        held = {name: value for name, (_, value) in pinned.items()}
        for step in range(num_steps):
            t = torch.full((B,), step * dt, device=device, dtype=dtype)
            if self.independent_flow_time:
                t = {**{name: t for name in x}, **{name: tp for name, (tp, _) in pinned.items()}}
            out = self({**tokens, **x, **held}, t, sources, source_masks, cond=cond,
                       use_kv_cache=use_kv_cache)
            v = out
            if use_cfg:
                u = self({**tokens, **x, **held}, t, uncond_sources, source_masks, cond=cond,
                         use_kv_cache=False)
                v = {name: u[name] + cfg_scale * (v[name] - u[name]) for name in v}
            x = {name: x[name] + v[name] * dt for name in x}

        final = {**{n: out[n] for n in out if n not in x and n not in pinned
                    and (streams is None or n in streams)}, **x}
        if apply_decoders:
            for name in x:
                if name in self.decoders:
                    final[name] = self.decoders[name](final[name])
        return final


class MLPTrunk(FlowSolver, nn.Module):
    """Every input stream flattened and concatenated (flow streams' x_t and the timestep
    embedding included), one MLP, and the output split back into each predicted stream's
    (B, N, head_dim) tokens. `via` does not matter here: a token, cross or cond stream is
    just more input. Predicted types: flow, mse, value, gaussian (no `direct`: that reads a
    token stream's own slots, which an MLP does not have).

    Hidden layers are Linear -> LayerNorm -> GELU (`depth` of them, `width` wide), then a
    linear output. An mse stream's `scale:` (token or pool: one raw scale per chunk; step:
    one per index step) adds that many outputs, read by an `ht` term.
    """

    def __init__(self, conditioning, predict, width=512, depth=4, dropout=0.0):
        super().__init__()
        self.inputs = [(n, s) for n, s in conditioning.items() if s.get("via", "tokens") is not None]
        self.flow_names = [n for n, s in predict.items() if s.get("type", "flow") == "flow"]
        self.query_names = [n for n, s in predict.items() if is_query(s)]
        bad = [n for n, s in predict.items() if n not in self.flow_names + self.query_names]
        if bad:
            raise ValueError(f"an mlp trunk cannot predict {bad}: direct streams need a transformer")
        self.predict_names = self.flow_names + self.query_names
        self.direct_input, self.zero_queries, self.scale_parent = {}, [], {}
        self.independent_flow_time = False
        self.expert_names, self.meta_fields = [], []
        self.gradient_checkpointing = False
        self.decoders = nn.ModuleDict()
        self.stream_order = [n for n, _ in self.inputs] + self.predict_names
        self._clean_names = [n for n, s in self.inputs if s.get("via", "tokens") == "tokens"]
        self.source_order = [n for n, s in self.inputs if s.get("via") == "cross"]
        self.cond_order = [n for n, s in self.inputs if s.get("via") == "cond"]
        self.stream_slices, self.stream_dims, self._in_sizes = {}, {}, {}
        for name, spec in self.inputs:
            self._in_sizes[name] = stream_tokens(spec) * int(spec["dim"])
        off = 0
        for name in self.predict_names:
            spec = predict[name]
            n = stream_tokens(spec)
            self.stream_slices[name] = slice(off, off + n)
            self.stream_dims[name] = int(spec["dim"])
            off += n
        self.num_tokens = off
        self.scale_modes = {n: s["scale"] for n, s in predict.items() if s.get("scale")}
        self._out = []
        for name in self.predict_names:
            spec = predict[name]
            self._out.append((name, stream_tokens(spec), head_dim(spec)))
        for name, mode in self.scale_modes.items():
            if mode not in ("token", "pool", "step"):
                raise ValueError(f"'{name}' scale is '{mode}'; use token, pool or step")
            steps = len(parse_index(predict[name]["index"]))
            self._out.append((f"{name}.scale", steps if mode == "step" else 1, 1))
        in_dim = sum(self._in_sizes.values()) + sum(
            stream_tokens(predict[n]) * int(predict[n]["dim"]) for n in self.flow_names)
        self.t_embedder = TimestepEmbedder(width) if self.flow_names else None
        layers, d = [], in_dim + (width if self.flow_names else 0)
        for _ in range(int(depth)):
            layers += [nn.Linear(d, width), nn.LayerNorm(width), nn.GELU()]
            if dropout:
                layers.append(nn.Dropout(float(dropout)))
            d = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, sum(n * k for _, n, k in self._out))
        self.query_marker = nn.Parameter(torch.zeros(1, 1, 1), requires_grad=False)

    def query_tokens(self, ref, names=None, scale=False):
        names = self.query_names if names is None else names
        return {n: self.query_marker for n in names}

    def required_streams(self, streams):
        return list(self._clean_names)

    def clear_cache(self):
        pass

    def forward(self, tokens, t=None, sources=None, source_masks=None, cond=None,
                use_kv_cache=False, meta=None, valid=None, return_scale=False):
        sources, cond = sources or {}, cond or {}
        have = {**cond, **sources, **tokens}
        missing = [n for n, _ in self.inputs if n not in have]
        if missing:
            raise ValueError(f"mlp trunk needs inputs {missing}; got {sorted(have)}")
        ref = have[self.inputs[0][0]] if self.inputs else next(
            v for k, v in tokens.items() if k in self.flow_names)
        B = ref.shape[0]
        parts = [have[n].reshape(B, -1).float() for n, _ in self.inputs]
        for n in self.flow_names:
            if n not in tokens:
                raise ValueError(f"mlp trunk integrates all its flow streams; '{n}' is absent")
            parts.append(tokens[n].reshape(B, -1).float())
        if self.t_embedder is not None:
            tt = t if t is not None else torch.zeros(B, device=ref.device)
            parts.append(self.t_embedder(tt))
        x = self.head(self.body(torch.cat(parts, -1)))
        out, scales, off = {}, {}, 0
        for name, n, k in self._out:
            y = x[:, off:off + n * k].view(B, n, k)
            off += n * k
            if name.endswith(".scale"):
                parent = name[:-6]
                scales[parent] = y[..., 0] if self.scale_modes[parent] == "step" else y[:, :, 0]
                continue
            if name in self.decoders and name not in self.flow_names:
                y = self.decoders[name](y)
            out[name] = y
        if return_scale:
            if any(m == "step" for m in self.scale_modes.values()):
                for parent, mode in self.scale_modes.items():
                    if mode == "step":
                        per = self.stream_slices[parent].stop - self.stream_slices[parent].start
                        steps = scales[parent].shape[1]
                        scales[parent] = scales[parent].repeat_interleave(per // steps, 1)
            return out, scales
        return out


class NetGroup(nn.Module):
    """Named trunks that share no parameters, presented as one trunk. Each net reads only
    its own `inputs` and owns a disjoint set of predicted streams; a call runs every net with
    at least one of its predicted streams requested, on its own slice of the inputs."""

    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleDict(nets)
        self.owner = {s: name for name, net in nets.items() for s in net.predict_names}

    def _each(self, attr):
        return [getattr(net, attr) for net in self.nets.values()]

    @property
    def flow_names(self):
        return [n for v in self._each("flow_names") for n in v]

    @property
    def query_names(self):
        return [n for v in self._each("query_names") for n in v]

    @property
    def predict_names(self):
        return [n for v in self._each("predict_names") for n in v]

    @property
    def zero_queries(self):
        return [n for v in self._each("zero_queries") for n in v]

    @property
    def direct_input(self):
        return {k: v for d in self._each("direct_input") for k, v in d.items()}

    @property
    def scale_modes(self):
        return {k: v for d in self._each("scale_modes") for k, v in d.items()}

    @property
    def independent_flow_time(self):
        return any(self._each("independent_flow_time"))

    @property
    def num_tokens(self):
        return sum(self._each("num_tokens"))

    @property
    def expert_names(self):
        return [n for v in self._each("expert_names") for n in v]

    @property
    def meta_fields(self):
        return list(dict.fromkeys(f for v in self._each("meta_fields") for f in v))

    @property
    def stream_dims(self):
        return {k: v for d in self._each("stream_dims") for k, v in d.items()}

    def clear_cache(self):
        for net in self.nets.values():
            net.clear_cache()

    def query_tokens(self, ref, names=None, scale=False):
        out = {}
        for net in self.nets.values():
            own = net.query_names if names is None else [n for n in names if n in net.query_names]
            out.update(net.query_tokens(ref, own, scale=scale))
        return out

    def required_streams(self, streams):
        out = []
        for name, net in self.nets.items():
            own = [s for s in streams if self.owner.get(s) == name]
            if own:
                out += [n for n in net.required_streams(own) if n not in out]
        return out

    def _active(self, net, tokens):
        return (any(n in tokens for n in net.flow_names + net.query_names)
                or any(src in tokens for src in net.direct_input.values()))

    @staticmethod
    def _sub(d, keys):
        return {k: v for k, v in (d or {}).items() if k in keys}

    def forward(self, tokens, t=None, sources=None, source_masks=None, cond=None,
                use_kv_cache=False, meta=None, valid=None, return_scale=False):
        out, scales = {}, {}
        for net in self.nets.values():
            if not self._active(net, tokens):
                continue
            tt = {k: v for k, v in t.items() if k in net.flow_names} if isinstance(t, dict) else t
            res = net(self._sub(tokens, net.stream_order + list(getattr(net, "scale_parent", {}))),
                      tt, self._sub(sources, net.source_order),
                      self._sub(source_masks, net.source_order), cond=self._sub(cond, net.cond_order),
                      use_kv_cache=use_kv_cache, meta=meta,
                      valid=self._sub(valid, net.stream_order) or None, return_scale=return_scale)
            if return_scale:
                res, sc = res
                scales.update(sc)
            out.update(res)
        return (out, scales) if return_scale else out

    def _per_net(self, method, tokens, sources, source_masks, cond, streams, x0, clamp, **kw):
        out = {}
        for name, net in self.nets.items():
            own = [s for s in net.predict_names if streams is None or s in streams]
            if not own:
                continue
            res = getattr(net, method)(
                self._sub(tokens, net.stream_order), self._sub(sources, net.source_order),
                self._sub(source_masks, net.source_order), cond=self._sub(cond, net.cond_order),
                x0=self._sub(x0, net.flow_names), clamp=self._sub(clamp, net.flow_names) or None,
                streams=None if streams is None else own, **kw)
            out.update(res)
        return out

    @torch.no_grad()
    def rollout(self, tokens, sources=None, source_masks=None, cond=None, num_steps=10,
                cfg_scale=1.0, cfg_drop=(), x0=None, streams=None, clamp=None, meta=None,
                valid=None):
        return self._per_net("rollout", tokens, sources, source_masks, cond, streams, x0, clamp,
                             num_steps=num_steps, cfg_scale=cfg_scale, cfg_drop=cfg_drop)

    def integrate(self, tokens, sources=None, source_masks=None, cond=None, num_steps=10,
                  cfg_scale=1.0, cfg_drop=(), x0=None, apply_decoders=True,
                  use_kv_cache=True, streams=None, clamp=None):
        return self._per_net("integrate", tokens, sources, source_masks, cond,
                             streams if streams is not None else self.flow_names, x0, clamp,
                             num_steps=num_steps, cfg_scale=cfg_scale, cfg_drop=cfg_drop,
                             apply_decoders=apply_decoders, use_kv_cache=use_kv_cache)


def frozen_call(module, *args, **kwargs):
    """`module(*args, **kwargs)` with its parameters detached: gradients reach the inputs
    (an actor's action through a critic) but never the module's own weights."""
    params = {k: v.detach() for k, v in module.named_parameters()}
    buffers = dict(module.named_buffers())
    return functional_call(module, {**params, **buffers}, args, kwargs, strict=False)


def make_target(module):
    """An EMA copy of `module` that no optimizer trains."""
    target = copy.deepcopy(module)
    target.requires_grad_(False)
    return target


@torch.no_grad()
def ema_update(target, source, rate):
    torch._foreach_lerp_([p for p in target.parameters()], [p for p in source.parameters()],
                         float(rate))
