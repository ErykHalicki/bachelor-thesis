"""Reinforcement-learning loss terms: the objectives that turn GenericModel streams into
values, critics, actors and world models. Every baseline and the thesis method is a list of
these in the algorithm config's `losses:` block.

Each term reads the loss context (`PredictiveModel._build_context`): `pred` (the live pass
over the batch), `target`, `latent` (every encoded conditioning stream, `via: null` ones
included: a next state, a waypoint), `sample` (each sampled row's offset from the anchor)
and `model`. Bootstraps and actor objectives call `model.evaluate` on other inputs, with the
EMA target weights (`params: target`) or the live weights detached (`params: frozen`).

An evaluation is written as a dict:

    {stream: q, params: target, inputs: {state: next_state}, reduce: min}

`inputs` replaces conditioning streams by other latents (by name). `reduce` folds a
multi-column head (twin critics, `dim: 2`): min | mean | none. A value stream's `link`
(sigmoid | identity) is applied.

Goals are relabelled in hindsight (datasets/samples.py). With `unit` rows per decision (the
action chunk), a sample whose goal offset lies in [0, unit] has reached it by the next
decision; another episode's goal (-1) is never reached; `decisions` = ceil(offset / unit).

    td        Q or V regression on a bootstrapped target (IQL's Q and V, HIQL's V, SAC's Q,
              gcsearch's Q). reward: additive (r = reached - 1, mask 1 - reached),
              discount (gamma * (1 if reached else next), a value of gamma ** decisions) or
              none (regress the next evaluation itself: IQL's V from target Q)
    trl       gcsearch's transitive value: V(s, g) toward V_bar(s, w) V_bar(w, g) through a
              waypoint w, each leg gamma ** gap when its gap is <= 1 decision
    awr       advantage-weighted regression around an inner policy term (mse | ht)
    ddpg      deterministic actor through a critic, plus behaviour cloning (CRL's actor)
    sac       reparameterized tanh-Gaussian actor and its entropy temperature
    infonce   contrastive critic phi(s, a) . psi(g) (CRL)
    reach     BCE of a goal-reached head at the next state (Dreamer's reward/continue)
    imagine   DreamerV3 actor-critic in the world model's imagination
    multistep a residual world model fed its own predictions for `steps` decisions
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .nets import bounded_normal, policy_action

RL_TERMS = ("td", "trl", "awr", "ddpg", "sac", "infonce", "reach", "imagine", "multistep")


def build_rl_term(term, default_streams, stream_dims, stream_frames, stream_times, modules,
                  tokens_per_step):
    term = dict(term)
    kind = term["type"]
    if kind == "awr":
        from .losses import build_loss_term
        inner = build_loss_term(dict(term["inner"]), default_streams, stream_dims, stream_frames,
                                stream_times, modules, tokens_per_step)
        return AWRLoss(term, inner)
    return {"td": TDLoss, "trl": TRLLoss, "ddpg": DDPGLoss, "sac": SACLoss,
            "infonce": InfoNCELoss, "reach": ReachLoss, "imagine": ImagineLoss,
            "multistep": MultiStepLoss}[kind](term)


def reached(ctx, goal, unit):
    off = ctx["sample"][goal]
    return ((off >= 0) & (off <= unit)).float()


def decisions(offset, unit):
    return torch.div(offset + unit - 1, unit, rounding_mode="floor").clamp(min=0)


def _columns(raw):
    """A value head's (B, N, k) output -> (B, k)."""
    return raw.reshape(raw.shape[0], -1)


def _reduce(v, how):
    if how == "min":
        return v.min(-1).values
    if how == "mean":
        return v.mean(-1)
    if how == "none":
        return v
    raise ValueError(f"unknown reduce '{how}'; use min, mean or none")


def _link(model, stream, v):
    link = model.predict_spec[stream].get("link", "identity")
    return torch.sigmoid(v) if link == "sigmoid" else v


def evaluate(ctx, spec, latent=None, inputs=None, raw=False):
    """One evaluation dict -> (B,) values (or (B, k) with `reduce: none`); `raw` returns the
    stream's untouched head output instead. `inputs` adds tensor overrides to the spec's."""
    model = ctx["model"]
    spec = dict(spec)
    stream = spec["stream"]
    merged = {**dict(spec.get("inputs") or {}), **(inputs or {})}
    out = model.evaluate([stream], latent if latent is not None else ctx["latent"],
                         inputs=merged, params=spec.get("params", "live"),
                         meta=ctx.get("meta"), valid=ctx.get("cond_valid"))[stream]
    if raw:
        return out
    v = _link(model, stream, _columns(out).float())
    return _reduce(v, spec.get("reduce", "min"))


def propose(ctx, policy, latent=None, inputs=None, deterministic=False):
    """A policy stream's action at some inputs, and its log_prob (None for mse): `policy`
    is an evaluation dict naming the policy stream."""
    model = ctx["model"]
    raw = evaluate(ctx, policy, latent, inputs, raw=True)
    return policy_action(model.predict_spec[policy["stream"]], raw, deterministic=deterministic)


def expectile_weight(target, pred, tau):
    return torch.where(target > pred, tau, 1 - tau)


def _sac_term(model):
    found = [t for t in model.loss_terms if isinstance(t, SACLoss)]
    if not found:
        raise ValueError("a td term with `entropy: true` needs a sac term for its temperature")
    return found[0]


class _Term(nn.Module):
    def __init__(self, term, label):
        super().__init__()
        self.weight = float(term.get("weight", 1.0))
        self.label = term.get("label") or label
        self.step_logs = {}


class TDLoss(_Term):
    """`stream` (live) regressed on reward + gamma * mask * next, `next` an evaluation dict
    (optionally with `policy:` choosing the action input, `entropy: true` subtracting SAC's
    alpha * log_prob). `loss`: mse | bce (logits vs a [0, 1] target, for `link: sigmoid`);
    `expectile` tau != 0.5 weights the two sides (IQL)."""

    def __init__(self, term):
        super().__init__(term, f"td/{term['stream']}")
        self.stream = term["stream"]
        self.next = dict(term["next"])
        self.policy = dict(self.next.pop("policy")) if self.next.get("policy") else None
        self.goal = term.get("goal", "goal")
        self.unit = int(term.get("unit", 1))
        self.gamma = float(term.get("gamma", 0.99))
        self.reward = term.get("reward", "additive")
        assert self.reward in ("additive", "discount", "none"), self.reward
        self.expectile = float(term.get("expectile", 0.5))
        self.loss = term.get("loss", "mse")
        assert self.loss in ("mse", "bce"), self.loss
        self.entropy = bool(term.get("entropy", False))

    @torch.no_grad()
    def target(self, ctx):
        extra = {}
        logp = None
        if self.policy is not None:
            pol = {"inputs": self.next.get("inputs"), **self.policy}
            action, logp = propose(ctx, pol)
            into = self.policy.get("input", "chunk")
            extra[into] = ctx["model"].encode_input(into, action)
        nxt = evaluate(ctx, self.next, inputs=extra)
        if self.entropy and logp is not None:
            nxt = nxt - _sac_term(ctx["model"]).alpha() * logp
        if self.reward == "none":
            return nxt
        r = reached(ctx, self.goal, self.unit)
        if self.reward == "additive":
            return (r - 1) + self.gamma * (1 - r) * nxt
        return self.gamma * torch.where(r > 0, torch.ones_like(nxt), nxt)

    def forward(self, ctx):
        y = self.target(ctx).float()
        pred = _columns(ctx["pred"][self.stream]).float()
        y = y[:, None].expand_as(pred) if y.ndim == 1 else y
        if self.loss == "bce":
            err = F.binary_cross_entropy_with_logits(pred, y, reduction="none")
            now = torch.sigmoid(pred)
        else:
            err = (pred - y).square()
            now = pred
        w = expectile_weight(y, now.detach(), self.expectile) * 2 if self.expectile != 0.5 else 1.0
        with torch.no_grad():
            self.step_logs = {"target": y.mean(), "value": now.mean()}
        return (w * err).mean() * pred.shape[1]


class TRLLoss(_Term):
    """gcsearch's value: V(s, g) (logits, BCE) toward the product of two target-net legs
    through the waypoint sampled by `waypoint`, kappa-expectile, each sample weighted by
    (1 + log V_bar(s, g) / log gamma) ** -lam and the batch normalized by the weights.

    `via` names the conditioning latents of the waypoint: {state: <the waypoint's state
    stream>, goal: <the waypoint as a goal>}."""

    def __init__(self, term):
        super().__init__(term, f"trl/{term['stream']}")
        self.stream = term["stream"]
        self.goal = term.get("goal", "goal")
        self.waypoint = term.get("waypoint", "waypoint")
        self.state = term.get("state", "state")
        self.goal_input = term.get("goal_input", "goal")
        self.via = dict(term["via"])
        self.unit = int(term.get("unit", 1))
        self.gamma = float(term.get("gamma", 0.95))
        self.kappa = float(term.get("expectile", 0.7))
        self.lam = float(term.get("lam", 0.5))
        self.params = term.get("params", "target")

    def _leg(self, ctx, gap, inputs):
        v = evaluate(ctx, {"stream": self.stream, "params": self.params, "inputs": inputs})
        return torch.where(gap <= 1, self.gamma ** gap.float(), v)

    def forward(self, ctx):
        g_off, w_off = ctx["sample"][self.goal], ctx["sample"][self.waypoint]
        far = torch.full_like(g_off, 1 << 20)
        g_dec = torch.where(g_off < 0, far, decisions(g_off, self.unit))
        w_dec = decisions(w_off.clamp(min=0), self.unit)
        with torch.no_grad():
            first = self._leg(ctx, w_dec, {self.goal_input: self.via["goal"]})
            second = self._leg(ctx, torch.where(g_off < 0, far, g_dec - w_dec),
                               {self.state: self.via["state"]})
            target = first * second
            now_bar = evaluate(ctx, {"stream": self.stream, "params": self.params})
            w = (1 + torch.log(now_bar.clamp_min(1e-4)) / math.log(self.gamma)) ** -self.lam
        logit = _columns(ctx["pred"][self.stream]).float()[:, 0]
        bce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
        side = expectile_weight(target, torch.sigmoid(logit).detach(), self.kappa)
        with torch.no_grad():
            self.step_logs = {"target": target.mean(), "value": torch.sigmoid(logit).mean()}
        return (w * side * bce).sum() / w.sum()


class AWRLoss(_Term):
    """An inner policy term (mse `prediction` or `ht`) with each sample weighted by
    exp(temperature * A) clipped at `max_weight`, A = plus - minus (two evaluation dicts):
    Q - V for IQL, V(subgoal, g) - V(s, g) for HIQL's high policy."""

    def __init__(self, term, inner):
        super().__init__(term, f"awr/{getattr(inner, 'label', 'policy')}")
        self.inner = inner
        self.stream = term["stream"]
        self.plus, self.minus = dict(term["advantage"]["plus"]), dict(term["advantage"]["minus"])
        self.temperature = float(term.get("temperature", 3.0))
        self.max_weight = float(term.get("max_weight", 100.0))

    def forward(self, ctx):
        with torch.no_grad():
            adv = evaluate(ctx, self.plus) - evaluate(ctx, self.minus)
            w = torch.exp(self.temperature * adv).clamp(max=self.max_weight)
        ctx = {**ctx, "sample_weight": {**(ctx.get("sample_weight") or {}), self.stream: w}}
        loss = self.inner(ctx)
        self.step_logs = {"advantage": adv.mean(), "weight": w.mean(),
                          **getattr(self.inner, "step_logs", {})}
        return loss


class _CriticMixin:
    def _critic(self, ctx, action):
        model = ctx["model"]
        into = self.critic.get("input", "chunk")
        latent = model.encode_input(into, action)
        if self.critic.get("dot"):
            phi, psi = self.critic["dot"]
            a = evaluate(ctx, {"stream": phi, "params": "frozen", "reduce": "none"},
                         inputs={into: latent})
            b = _columns(ctx["pred"][psi]).detach().float()
            return (a * b).sum(-1)
        return evaluate(ctx, {**self.critic, "params": self.critic.get("params", "frozen")},
                        inputs={into: latent})


class DDPGLoss(_CriticMixin, _Term):
    """-Q(s, pi(s), g) / mean|Q| + bc * |pi(s) - a|^2, the critic frozen. `critic`:
    {stream, input, reduce} or {dot: [phi, psi], input} (CRL)."""

    def __init__(self, term):
        super().__init__(term, f"ddpg/{term['stream']}")
        self.stream = term["stream"]
        self.critic = dict(term["critic"])
        self.bc = float(term.get("bc", 1.0))

    def forward(self, ctx):
        action = ctx["pred"][self.stream]
        q = self._critic(ctx, action)
        bc = F.mse_loss(action.float(), ctx["target"][self.stream].float()) if self.bc else 0.0
        with torch.no_grad():
            self.step_logs = {"q": q.mean()}
        return -(q / q.abs().mean().detach().clamp_min(1e-6)).mean() + self.bc * bc


class SACLoss(_CriticMixin, _Term):
    """alpha * log pi(a|s) - Q(s, a, g), a ~ pi reparameterized, the critic frozen; plus the
    temperature's own loss toward `target_entropy` (default -dims / 2)."""

    def __init__(self, term):
        super().__init__(term, f"sac/{term['stream']}")
        self.stream = term["stream"]
        self.critic = dict(term["critic"])
        self.target_entropy = term.get("target_entropy")
        self.log_alpha = nn.Parameter(torch.tensor(math.log(float(term.get("init_alpha", 0.1)))))

    def alpha(self):
        return self.log_alpha.exp().detach()

    def forward(self, ctx):
        spec = ctx["model"].predict_spec[self.stream]
        action, logp = policy_action(spec, ctx["pred"][self.stream])
        q = self._critic(ctx, action)
        actor = (self.alpha() * logp - q).mean()
        target = (-0.5 * action[0].numel() if self.target_entropy is None
                  else float(self.target_entropy))
        temp = -(self.log_alpha * (logp.detach() + target)).mean()
        with torch.no_grad():
            self.step_logs = {"alpha": self.alpha(), "entropy": -logp.mean(), "q": q.mean()}
        return actor + temp


class InfoNCELoss(_Term):
    """Cross-entropy of phi_i . psi_j over the batch, the diagonal the positives (CRL)."""

    def __init__(self, term):
        super().__init__(term, "infonce")
        self.phi, self.psi = term["streams"]

    def forward(self, ctx):
        a = _columns(ctx["pred"][self.phi]).float()
        b = _columns(ctx["pred"][self.psi]).float()
        logits = a @ b.T
        labels = torch.arange(len(logits), device=logits.device)
        with torch.no_grad():
            self.step_logs = {"accuracy": (logits.argmax(1) == labels).float().mean()}
        return F.cross_entropy(logits, labels)


class ReachLoss(_Term):
    """BCE of `stream` (a logit head) at `inputs` (the next state) on reached-by-then."""

    def __init__(self, term):
        super().__init__(term, f"reach/{term['stream']}")
        self.stream = term["stream"]
        self.inputs = dict(term.get("inputs") or {})
        self.goal = term.get("goal", "goal")
        self.unit = int(term.get("unit", 1))

    def forward(self, ctx):
        logit = _columns(ctx["model"].evaluate([self.stream], ctx["latent"], inputs=self.inputs)
                         [self.stream]).float()[:, 0]
        r = reached(ctx, self.goal, self.unit)
        return F.binary_cross_entropy_with_logits(logit, r)


class MultiStepLoss(_Term):
    """A residual world model fed its own predictions: from the anchor state, `steps`
    decisions with the recorded action chunks, each predicted state scored against the
    recorded one in delta-std units. `states`/`actions` name per-decision conditioning
    streams (`via: null`), each `steps` (+1 for states) decisions of `unit` rows; samples
    whose episode ends earlier are scored only where `valid` (a (B, rows) bool field of the
    states stream) holds."""

    def __init__(self, term):
        super().__init__(term, f"multistep/{term['stream']}")
        self.stream = term["stream"]
        self.state = term.get("state", "state")
        self.action = term.get("action", "chunk")
        self.states, self.actions = term["states"], term["actions"]
        self.steps = int(term["steps"])

    def forward(self, ctx):
        model = ctx["model"]
        states, actions = ctx["latent"][self.states], ctx["latent"][self.actions]
        B = states.shape[0]
        S = states.view(B, self.steps + 1, -1, states.shape[-1])
        A = actions.view(B, self.steps, -1, actions.shape[-1])
        std = getattr(model, model._dstd(self.stream))
        valid = ((ctx.get("latent_valid") or {}).get(self.states))
        z, total, count = S[:, 0], S.new_zeros(()), S.new_zeros(())
        for h in range(self.steps):
            z = model.evaluate([self.stream], ctx["latent"],
                               inputs={self.state: z, self.action: A[:, h]})[self.stream]
            err = ((z - S[:, h + 1]) / std).square().flatten(1).mean(1)
            m = (torch.ones(B, device=err.device) if valid is None
                 else valid.view(B, self.steps + 1, -1)[:, h + 1].all(-1).float())
            total, count = total + (err * m).sum(), count + m.sum()
        return total / count.clamp_min(1)


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs())


class TwoHot:
    """DreamerV3's symlog two-hot critic over `bins` evenly spaced bins in [-20, 20]."""

    def __init__(self, bins):
        self.bins = bins

    def edges(self, ref):
        return torch.linspace(-20, 20, self.bins, device=ref.device)

    def mean(self, logits):
        return symexp((logits.softmax(-1) * self.edges(logits)).sum(-1))

    def loss(self, logits, target):
        edges = self.edges(logits)
        x = symlog(target).clamp(edges[0], edges[-1]).contiguous()
        hi = torch.searchsorted(edges, x).clamp(1, self.bins - 1)
        lo_v, hi_v = edges[hi - 1], edges[hi]
        w_hi = ((x - lo_v) / (hi_v - lo_v))[..., None]
        t = torch.zeros_like(logits).scatter_(-1, (hi - 1)[..., None], 1 - w_hi)
        t = t.scatter_add_(-1, hi[..., None], w_hi)
        return -(t * logits.log_softmax(-1)).sum(-1)


class ImagineLoss(_Term):
    """DreamerV3's actor-critic on `horizon`-decision rollouts of the world model `dynamics`
    (a residual mse stream over `state`, driven by `action_input`) from the batch's states,
    toward the batch's goals. The reach head's p (a `reach` stream) gives reward p - 1 and
    continuation 1 - p. Actor: REINFORCE on (R_lambda - v) / max(1, S), S the EMA of the
    returns' 5-95 percentile range, plus `entropy`. Critic: a two-hot value stream of `bins`
    columns, regressed on the lambda-returns and toward its slow (`target`) copy."""

    def __init__(self, term):
        super().__init__(term, "imagine")
        self.actor, self.critic = term["actor"], term["critic"]
        self.dynamics, self.reach = term["dynamics"], term["reach"]
        self.state = term.get("state", "state")
        self.action_input = term.get("action_input", "chunk")
        self.horizon = int(term.get("horizon", 15))
        self.gamma = float(term.get("gamma", 0.95))
        self.lam = float(term.get("lam", 0.95))
        self.entropy = float(term.get("entropy", 3e-4))
        self.decay = float(term.get("return_decay", 0.99))
        self.slow_reg = float(term.get("slow_reg", 1.0))
        self.twohot = TwoHot(int(term.get("bins", 255)))
        self.register_buffer("ret_lo", torch.zeros(()))
        self.register_buffer("ret_hi", torch.zeros(()))

    def _value(self, ctx, latent, params="live"):
        logits = ctx["model"].evaluate([self.critic], latent, params=params)[self.critic]
        return logits.reshape(logits.shape[0], -1)

    @torch.no_grad()
    def _imagine(self, ctx):
        model = ctx["model"]
        spec = model.predict_spec[self.actor]
        latent = {k: v.detach() for k, v in ctx["latent"].items()}
        z, states, samples, rewards, conts = latent[self.state], [], [], [], []
        for _ in range(self.horizon):
            states.append(z)
            raw = model.evaluate([self.actor], latent, inputs={self.state: z})[self.actor]
            dist = bounded_normal(spec, raw)
            u = dist.sample()
            action = float(spec.get("bound", 1.0)) * u.clamp(-1, 1)
            z = model.evaluate([self.dynamics], latent, inputs={
                self.state: z, self.action_input: model.encode_input(self.action_input, action),
            })[self.dynamics]
            p = torch.sigmoid(_columns(model.evaluate([self.reach], latent, inputs={self.state: z})
                                       [self.reach])[:, 0])
            samples.append(u)
            rewards.append(p - 1)
            conts.append(1 - p)
        states.append(z)
        values = [self.twohot.mean(self._value(ctx, {**latent, self.state: s})) for s in states]
        ret, returns = values[-1], []
        for t in reversed(range(self.horizon)):
            ret = rewards[t] + self.gamma * conts[t] * ((1 - self.lam) * values[t + 1] + self.lam * ret)
            returns.insert(0, ret)
        weight = torch.cumprod(torch.stack([torch.ones_like(conts[0])] + conts[:-1], 1), 1)
        return (latent, torch.stack(states[:-1], 1), torch.stack(samples, 1),
                torch.stack(returns, 1), torch.stack(values[:-1], 1), weight)

    def forward(self, ctx):
        model = ctx["model"]
        latent, S, U, R, base, weight = self._imagine(ctx)
        B, H = S.shape[:2]
        flat = {k: v.unsqueeze(1).expand(B, H, *v.shape[1:]).flatten(0, 1)
                for k, v in latent.items() if torch.is_tensor(v) and v.shape[0] == B}
        flat[self.state] = S.flatten(0, 1)
        with torch.no_grad():
            lo, hi = torch.quantile(R.flatten().float(), torch.tensor([0.05, 0.95], device=R.device))
            self.ret_lo.lerp_(lo, 1 - self.decay)
            self.ret_hi.lerp_(hi, 1 - self.decay)
            adv = ((R - base) / torch.clamp(self.ret_hi - self.ret_lo, min=1.0)).flatten()
        spec = model.predict_spec[self.actor]
        dist = bounded_normal(spec, model.evaluate([self.actor], flat)[self.actor])
        u = U.flatten(0, 1)
        logp = dist.log_prob(u).flatten(1).sum(1)
        ent = dist.entropy().flatten(1).sum(1)
        w = weight.flatten()
        actor = -(w * (adv * logp + self.entropy * ent)).mean()
        logits = self._value(ctx, flat)
        with torch.no_grad():
            slow = self.twohot.mean(self._value(ctx, flat, params="target"))
        critic = (w * (self.twohot.loss(logits, R.flatten()) + self.slow_reg * self.twohot.loss(logits, slow))).mean()
        with torch.no_grad():
            self.step_logs = {"actor": actor, "critic": critic,
                              "return_scale": self.ret_hi - self.ret_lo,
                              "imagined_reach": 1 - weight[:, -1].mean()}
        return actor + critic
