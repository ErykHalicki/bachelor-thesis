"""Actors: how a model with policy, critic, value and world-model streams picks an action.

An algorithm config's `actor:` block (overridable by an eval's `eval.actor`) builds one of
these over a model; `model.act(obs)` calls it. The model is driven only through
`encode(obs, streams)`, `evaluate(streams, latent, inputs=, params=)`, `encode_input`,
`policy_action`, `linked` and `required_inputs`, so any GenericModel config whose streams
fit the roles below can be driven by any actor.

Roles (stream names in the model; each actor reads the ones it needs):

    policy        a predicted action stream (mse, ht, gaussian or flow)
    q             a critic over (state, goal, action_input)
    value         a goal-conditioned value V(state, goal)
    model         a world-model stream predicting the next `state` from (state, action_input)
    state         the conditioning stream a world model advances
    action_input  the conditioning stream an action enters a critic or world model through
    goal          the goal's conditioning stream (a distance cost compares against it)

Types:

    policy        the policy's output (its mean; `explore` samples it)
    chain         HIQL: each step's output fed as a later step's input, e.g. a subgoal head
                  then a low policy reading it ({steps: [{stream, into}, {stream}]})
    rerank        `samples` policy proposals, the mean first, scored by Q (or V after the
                  world model); the best is executed
    mpc           CEM over `horizon` decisions rolled through the world model, scored by the
                  value at the end (`cost: value`) or the latent distance of the last step
                  to the goal (`cost: distance`); `latent_action: true` searches the action
                  input's own latent space (H-JEPA's macro-actions) of `action_shape`
    hierarchical  an mpc at a `high` level (latent macro-actions) picks a subgoal, an mpc at
                  the `low` level reaches it, its states mapped into the high level's space
                  by `project` (an encoder) before the distance
    mcts          progressive-widening tree search (mcts.py) over policy proposals, the world
                  model and the value

Every call leaves `model.last_value` (B,), the actor's estimate of the value of its choice
in [0, 1] when it has one (gcsearch's value-claimed success), else None.
"""

import math

import torch

from ..utils.spec import parse_index, raw_index, tokens_per_step
from .mcts import SearchConfig, search


def build_actor(cfg, model):
    cfg = dict(cfg)
    kind = cfg.pop("type", "policy")
    types = {"policy": PolicyActor, "chain": ChainActor, "rerank": RerankActor,
             "mpc": MPCActor, "hierarchical": HierarchicalActor, "mcts": MCTSActor}
    if kind not in types:
        raise ValueError(f"unknown actor '{kind}'; use {sorted(types)}")
    return types[kind](model, cfg)


class Actor:
    def __init__(self, model, cfg):
        self.model = model
        self.cfg = cfg
        self.policy = cfg.get("policy") or model.action_stream
        self.q = cfg.get("q")
        self.value = cfg.get("value")
        self.world = cfg.get("model")
        self.state = cfg.get("state", "state")
        self.action_input = cfg.get("action_input", "chunk")
        noise = dict(cfg.get("noise") or {})
        self.sigma = float(noise.get("sigma", 0.5))
        self.nu = noise.get("nu")

    def uses(self):
        return [s for s in (self.policy, self.q, self.value, self.world) if s]

    def provided(self):
        return {self.action_input}

    def reads(self):
        """Conditioning streams the actor reads itself, beyond its nets' inputs."""
        return []

    def encode(self, obs):
        need = [s for s in self.model.required_inputs(self.uses()) if s not in self.provided()]
        latent = self.model.encode(obs, need + [s for s in self.reads() if s not in need])
        for name in self.provided():
            past = self._executed(name, obs)
            if past is not None:
                latent[name] = past
        return latent

    def _executed(self, name, obs):
        """The already-executed steps of an action window the actor fills (a LeWM's last
        action blocks before the one being chosen), encoded from the obs's action rows; None
        when the window has no past step or the obs lacks the rows. `step` prepends it."""
        model = self.model
        spec = model.conditioning.get(name)
        if spec is None or self.cfg.get("latent_action") or "from" not in spec:
            return None
        rows = parse_index(raw_index(spec))
        if any(isinstance(r, str) for r in rows):
            return None
        per = len(rows) // len(parse_index(spec["index"]))
        past = [r for i in range(0, len(rows), per) if max(rows[i:i + per]) < 0
                for r in rows[i:i + per]]
        field = spec["from"]
        offsets = list(model.field_offsets.get(field, []))
        if not past or field not in obs or any(r not in offsets for r in past):
            return None
        return model.encode_input(name, obs[field][:, [offsets.index(r) for r in past]])

    def __call__(self, obs, explore=False):
        with torch.no_grad():
            latent = self.encode(obs)
            action, value = self.choose(latent, explore)
        self.model.last_value = value
        return action

    def choose(self, latent, explore):
        raise NotImplementedError

    def _one(self, stream, latent, inputs=None):
        return self.model.evaluate([stream], latent, inputs=inputs)[stream]

    def propose(self, latent, mean=True):
        """One policy action per row: the mean (or the head's own draw for flow), or a
        sample -- a gaussian head's, else Student-t noise of scale `noise.sigma` (degrees of
        freedom `noise.nu`, default 4 * dims) around the mean."""
        raw = self._one(self.policy, latent)
        spec = self.model.predict_spec[self.policy]
        action, _ = self.model.policy_action(self.policy, raw, deterministic=mean)
        if mean or spec.get("type") in ("gaussian", "flow", None):
            return action
        dims = action[0].numel()
        nu = float(self.nu or 4.0 * dims)
        chi2 = 2 * torch._standard_gamma(torch.full_like(action[:, :1, :1], nu / 2))
        return action + self.sigma * torch.randn_like(action) * torch.sqrt(nu / chi2)

    def step(self, latent, z, action):
        """(next `state`, latent) after one decision's action chunk through the world model.
        A window stream -- more tokens than one step, as a LeWM context -- slides by one
        step: the state by the newest predicted step, the action input by this action
        (zeros before the first). The returned latent carries the slid action window."""
        model = self.model
        a = action if self.cfg.get("latent_action") else model.encode_input(self.action_input, action)
        spec = model.conditioning[self.action_input]
        want = len(parse_index(spec["index"])) * tokens_per_step(spec)
        if a.shape[1] < want:
            prev = latent.get(self.action_input)
            if prev is None:
                prev = a.new_zeros(a.shape[0], want, a.shape[-1])
            a = torch.cat([prev, a], 1)[:, -want:]
        latent = {**latent, self.action_input: a}
        out = model.evaluate([self.world], latent, inputs={self.state: z})[self.world]
        if out.shape == z.shape and model.predict_spec[self.world].get("type") != "direct":
            return out, latent
        per = tokens_per_step(model.conditioning[self.state])
        return torch.cat([z, out[:, -per:]], 1)[:, -z.shape[1]:], latent

    def score(self, latent, action):
        """The value of executing `action`: Q, else V at the world model's next state, else
        None. In [0, 1] for sigmoid-linked heads."""
        model = self.model
        if self.q:
            raw = self._one(self.q, latent, {self.action_input: model.encode_input(self.action_input, action)})
            return _first(model.linked(self.q, raw))
        if self.value and self.world:
            z, _ = self.step(latent, latent[self.state], action)
            return _first(model.linked(self.value, self._one(self.value, latent, {self.state: z})))
        return None


def _first(v):
    return v.reshape(v.shape[0], -1).min(-1).values


def _repeat(latent, n):
    return {k: v.repeat_interleave(n, 0) for k, v in latent.items()}


class PolicyActor(Actor):
    def choose(self, latent, explore):
        action = self.propose(latent, mean=not explore)
        value = self.score(latent, action)
        return action, value


class ChainActor(Actor):
    def __init__(self, model, cfg):
        super().__init__(model, cfg)
        self.steps = [dict(s) for s in cfg["steps"]]
        self.policy = self.steps[-1]["stream"]

    def uses(self):
        return [s["stream"] for s in self.steps] + [s for s in (self.q, self.value, self.world) if s]

    def provided(self):
        return {s["into"] for s in self.steps if s.get("into")} | {self.action_input}

    def choose(self, latent, explore):
        latent = dict(latent)
        for s in self.steps[:-1]:
            latent[s["into"]] = self._one(s["stream"], latent)
        action = self.propose(latent, mean=not explore)
        return action, self.score(latent, action)


class RerankActor(Actor):
    def choose(self, latent, explore):
        n = int(self.cfg.get("samples", 24))
        B = next(iter(latent.values())).shape[0]
        rep = _repeat(latent, n)
        mean = self.propose(rep, mean=True)
        draw = self.propose(rep, mean=False)
        first = torch.zeros(B, n, dtype=torch.bool, device=mean.device)
        first[:, 0] = True
        cand = torch.where(first.view(-1, 1, 1), mean, draw)
        q = self.score(rep, cand).view(B, n)
        best = q.argmax(1)
        rows = torch.arange(B, device=q.device)
        action = cand.view(B, n, *cand.shape[1:])[rows, best]
        return action, q[rows, best]


class MPCActor(Actor):
    """CEM over action sequences in the world model, from the policy-free prior N(0, 1) in
    normalized units (shifted from the last plan when `warm_start`)."""

    def __init__(self, model, cfg):
        super().__init__(model, cfg)
        self.horizon = int(cfg.get("horizon", 3))
        self.samples = int(cfg.get("samples", 256))
        self.iterations = int(cfg.get("iterations", 5))
        self.topk = int(cfg.get("topk", 32))
        self.init_std = float(cfg.get("init_std", 1.0))
        self.cost = cfg.get("cost", "value")
        assert self.cost in ("value", "distance"), self.cost
        self.goal = cfg.get("goal", "goal")
        self.project = cfg.get("project")
        self.warm_start = bool(cfg.get("warm_start", True))
        self.shape = tuple(cfg.get("action_shape") or self._action_shape())
        self._prev = None

    def uses(self):
        return [s for s in (self.world, self.value) if s]

    def reads(self):
        return [self.goal] if self.cost == "distance" else []

    def _action_shape(self):
        spec = self.model.conditioning[self.action_input]
        rows = len(parse_index(raw_index(spec)))
        enc = spec.get("encoder")
        dim = (self.model.encoder_specs[enc].get("in_dim") if enc else None) or spec["dim"]
        chunk = int(self.cfg.get("chunk") or rows)
        return chunk, int(dim)

    def _cost(self, latent, z, goal_latent):
        if self.cost == "value":
            return -_first(self.model.linked(self.value, self._one(self.value, latent, {self.state: z})))
        if self.project:
            # one encoder stage on latents (H-JEPA's level-2 lift), not its chain from pixels
            z = self.model.encoders[self.project](z)
        per = tokens_per_step(self.model.conditioning[self.goal]) if self.goal in self.model.conditioning else goal_latent.shape[1]
        return (z[:, -per:] - goal_latent[:, -per:]).float().flatten(1).square().mean(1)

    def rollout(self, latent, actions):
        z = latent[self.state]
        for h in range(actions.shape[1]):
            z, latent = self.step(latent, z, actions[:, h])
        return z

    def plan(self, latent, goal_latent, horizon=None):
        horizon = horizon or self.horizon
        B = next(iter(latent.values())).shape[0]
        dev = next(iter(latent.values())).device
        mu = torch.zeros(B, horizon, *self.shape, device=dev)
        if self.warm_start and self._prev is not None and self._prev.shape == mu.shape:
            mu[:, :-1] = self._prev[:, 1:]
        std = torch.full_like(mu, self.init_std)
        rep = _repeat(latent, self.samples)
        goal_rep = goal_latent.repeat_interleave(self.samples, 0) if goal_latent is not None else None
        best, best_cost = mu.clone(), torch.full((B,), math.inf, device=dev)
        for _ in range(self.iterations):
            cand = mu[:, None] + std[:, None] * torch.randn(B, self.samples, *mu.shape[1:], device=dev)
            cand[:, 0] = mu
            z = self.rollout(rep, cand.flatten(0, 1))
            cost = self._cost(rep, z, goal_rep).view(B, self.samples)
            order = cost.argsort(1)[:, : self.topk]
            elite = cand.gather(1, order.view(B, -1, *[1] * (cand.ndim - 2)).expand(-1, -1, *cand.shape[2:]))
            mu, std = elite.mean(1), elite.std(1).clamp_min(1e-3)
            top = cost.gather(1, order[:, :1]).squeeze(1)
            better = top < best_cost
            best = torch.where(better.view(-1, *[1] * (mu.ndim - 1)), elite[:, 0], best)
            best_cost = torch.minimum(best_cost, top)
        self._prev = best
        return best, best_cost

    def choose(self, latent, explore):
        goal = latent.get(self.goal) if self.cost == "distance" else None
        plan, cost = self.plan(latent, goal)
        value = -cost if self.cost == "value" else None
        return plan[:, 0], value


class HierarchicalActor(Actor):
    def __init__(self, model, cfg):
        super().__init__(model, cfg)
        self.high = MPCActor(model, {"cost": "distance", **dict(cfg["high"])})
        self.low = MPCActor(model, {"cost": "distance", **dict(cfg["low"])})

    def uses(self):
        return self.high.uses() + self.low.uses()

    def reads(self):
        return self.high.reads() + self.low.reads()

    def provided(self):
        return {self.high.action_input, self.low.action_input}

    def choose(self, latent, explore):
        plan, _ = self.high.plan(latent, latent.get(self.high.goal))
        subgoal, _ = self.high.step(latent, latent[self.high.state], plan[:, 0])
        low, _ = self.low.plan(latent, subgoal)
        return low[:, 0], None


class MCTSActor(Actor):
    """gcsearch's search: flat states are the `state` latent flattened; every other input
    (the goal) is fixed per tree."""

    def __init__(self, model, cfg):
        super().__init__(model, cfg)
        known = SearchConfig.__dataclass_fields__
        self.search = SearchConfig(**{k: v for k, v in dict(cfg.get("search") or {}).items() if k in known})
        self.budget = int(cfg.get("budget", 25))

    def choose(self, latent, explore):
        actor = self

        class Learner:
            shape = latent[self.state].shape[1:]

            def __init__(self):
                self.action_dim = None

            def _lat(self, z):
                return {**latent, actor.state: z.view(z.shape[0], *self.shape)}

            def propose(self, z, mean_mask):
                lat = self._lat(z)
                mean = actor.propose(lat, mean=True)
                draw = actor.propose(lat, mean=False)
                a = torch.where(mean_mask.view(-1, *[1] * (mean.ndim - 1)), mean, draw)
                return a.flatten(1)

            def predict(self, z, a):
                lat = self._lat(z)
                nxt, _ = actor.step(lat, lat[actor.state], a.view(a.shape[0], *self.a_shape))
                return nxt.flatten(1)

            def value(self, z):
                lat = self._lat(z)
                return _first(actor.model.linked(actor.value, actor._one(actor.value, lat)))

        learner = Learner()
        probe = self.propose(latent, mean=True)
        learner.a_shape = probe.shape[1:]
        learner.action_dim = probe[0].numel()
        z = latent[self.state].flatten(1)
        budgets = torch.full((z.shape[0],), self.budget, dtype=torch.long, device=z.device)
        out = search(z, budgets, learner, self.search)
        return out.action.view(z.shape[0], *learner.a_shape), out.value
