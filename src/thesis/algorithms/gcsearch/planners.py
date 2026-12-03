"""Action selection: every planner maps features z (B, Z), goals g (B, G) and the decisions left
(B,) to a normalized action chunk, and leaves `last_value` (B,), its own estimate of the value
of what it chose, for success claims.

    search     progressive-widening MCTS in the world model (`search.py`); max_depth 1 is a
               best-of-N over one-step predictions scored by V
    q_rerank   `samples` policy proposals (the mean first) scored by Q(z, a, g), no world model
    policy     the policy's mean
"""

import torch

from .search import SearchConfig, search


class SearchPlanner:
    def __init__(self, learner, cfg, feature_success=None):
        self.learner, self.cfg, self.feature_success = learner, cfg, feature_success
        self.last_value = self.last_sims = self.last_depth = None

    def __call__(self, z, g, budgets):
        out = search(z, g, budgets, self.learner, self.cfg, self.feature_success)
        self.last_value, self.last_sims, self.last_depth = out.value, out.sims, out.depth
        return out.action


class QRerankPlanner:
    def __init__(self, learner, samples):
        assert learner.Q is not None, "q_rerank needs the Q-function: set nets.q true"
        self.learner, self.samples = learner, samples
        self.last_value = None

    @torch.no_grad()
    def __call__(self, z, g, budgets):
        B, n = len(z), self.samples
        zr, gr = z.repeat_interleave(n, 0), g.repeat_interleave(n, 0)
        mean_mask = torch.zeros(B, n, dtype=torch.bool, device=z.device)
        mean_mask[:, 0] = True
        a = self.learner.propose(zr, gr, mean_mask.reshape(-1))
        q = self.learner.q(zr, a, gr).reshape(B, n)
        best = q.argmax(1)
        self.last_value = q.gather(1, best[:, None]).squeeze(1) / self.learner.gamma
        return a.reshape(B, n, -1)[torch.arange(B, device=z.device), best]


class PolicyPlanner:
    def __init__(self, learner):
        self.learner = learner
        self.last_value = None

    @torch.no_grad()
    def __call__(self, z, g, budgets):
        a = self.learner.mean_action(z, g)
        self.last_value = self.learner.value(self.learner.predict(z, a), g)
        return a


def build_planner(name, cfg, learner, encoder):
    if name == "search":
        return SearchPlanner(learner, SearchConfig(**cfg.get("search", {})), getattr(encoder, "feature_success", None))
    if name == "q_rerank":
        return QRerankPlanner(learner, cfg.get("q_rerank", {}).get("samples", 24))
    if name == "policy":
        return PolicyPlanner(learner)
    raise ValueError(f"unknown planner '{name}'; known: search, q_rerank, policy")
