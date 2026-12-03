"""Progressive-widening MCTS with UCT over a batch of trees, as tensors on the GPU.

Every simulation descends all trees at once, expands one node per tree with a policy
proposal (the mean for a node's first child when `mean_first`), predicts its features with
the world model, scores it with the goal value and backs up gamma-discounted values along
the tree's path. A node counts as reaching the goal (value 1, terminal) when `terminal` says
so: the value passing `hit_value`, or with `terminal="oracle"` the env's success check on
the predicted features (state envs only). A node may have ceil(k * N ** alpha) children.

With `max_depth` None the depth is limited only by the simulation count; otherwise by
min(budget, max_depth), so max_depth 1 is a best-of-N over one-step predictions. With
`stop_value`, a tree stops as soon as it expands a node valued above it and executes the
root child on that node's path. The executed root child is otherwise the most visited.
"""

import math
from dataclasses import dataclass

import torch


def _select(N, W, terminal, depth, cap, children, nchild, cur, path, plen, moving, expand, ar,
            k: float, alpha: float, c: float, L: int):
    n_cur = N[ar, cur]
    stop = terminal[ar, cur] | (depth[ar, cur] >= cap)
    allow = torch.ceil(k * n_cur ** alpha).clamp(min=1)
    widen = moving & ~stop & (nchild[ar, cur] < allow)
    expand = expand | widen
    moving = moving & ~stop & ~widen
    ch = children[ar, cur]
    valid = ch >= 0
    chs = ch.clamp(min=0)
    n_ch = N[ar[:, None], chs]
    q = W[ar[:, None], chs] / n_ch.clamp(min=1)
    q_lo = torch.where(valid, q, torch.inf).amin(1, keepdim=True)
    q_hi = torch.where(valid, q, -torch.inf).amax(1, keepdim=True)
    spread = q_hi - q_lo
    qn = torch.where(spread > 0, (q - q_lo) / spread.clamp(min=1e-12), torch.zeros_like(q))
    score = qn + c * torch.sqrt(torch.log(n_cur + 1)[:, None] / (n_ch + 1))
    best = chs.gather(1, torch.where(valid, score, -torch.inf).argmax(1, keepdim=True)).squeeze(1)
    cur = torch.where(moving, best, cur)
    pos = plen.clamp(max=L - 1)[:, None]
    path = path.scatter(1, pos, torch.where(moving[:, None], cur[:, None], path.gather(1, pos)))
    plen = plen + moving.long()
    return cur, path, plen, moving, expand


_select_compiled = torch.compile(_select, dynamic=False, fullgraph=True)


@dataclass
class SearchConfig:
    sims: int = 24
    gamma: float = 0.95
    c: float = 0.7
    k: float = 1.0
    alpha: float = 0.5
    max_depth: int | None = None
    mean_first: bool = True
    stop_value: float | None = 0.95
    terminal: str = "value"
    hit_value: float = 0.95
    compile: bool = True


@dataclass
class SearchResult:
    action: torch.Tensor
    value: torch.Tensor
    sims: torch.Tensor
    depth: torch.Tensor


@torch.no_grad()
def search(z, g, budgets, learner, cfg, feature_success=None):
    """z (B, Z), g (B, G), budgets (B,) decisions left -> the executed root child's action and value."""
    assert cfg.terminal in ("value", "oracle"), cfg.terminal
    assert cfg.terminal == "value" or feature_success is not None, "oracle terminals need a state encoder"
    B, dev = z.shape[0], z.device
    sims = cfg.sims
    D = sims if cfg.max_depth is None else cfg.max_depth
    M, C, L = sims + 1, int(math.ceil(cfg.k * sims ** cfg.alpha)) + 1, D + 2
    select = _select_compiled if cfg.compile and dev.type == "cuda" else _select
    ar = torch.arange(B, device=dev)
    node_z = torch.zeros(B, M, z.shape[1], device=dev)
    node_z[:, 0] = z
    node_a = torch.zeros(B, M, learner.action_dim, device=dev)
    N, W, value = (torch.zeros(B, M, device=dev) for _ in range(3))
    terminal = torch.zeros(B, M, dtype=torch.bool, device=dev)
    depth = torch.zeros(B, M, dtype=torch.long, device=dev)
    children = torch.full((B, M, C), -1, dtype=torch.long, device=dev)
    nchild = torch.zeros(B, M, dtype=torch.long, device=dev)
    count = torch.ones(B, dtype=torch.long, device=dev)
    cap = torch.full_like(budgets, sims) if cfg.max_depth is None else budgets.clamp(max=cfg.max_depth)
    levels = torch.arange(L, device=dev)
    found = torch.zeros(B, dtype=torch.bool, device=dev)
    found_root = torch.zeros(B, dtype=torch.long, device=dev)
    sims_used = torch.zeros(B, dtype=torch.long, device=dev)

    for s in range(sims):
        if cfg.stop_value is not None and bool(found.all()):
            break
        active = ~found
        sims_used += active.long()
        cur = torch.zeros(B, dtype=torch.long, device=dev)
        path = torch.zeros(B, L, dtype=torch.long, device=dev)
        plen = torch.ones(B, dtype=torch.long, device=dev)
        moving = active.clone()
        expand = torch.zeros(B, dtype=torch.bool, device=dev)
        for _ in range(min(s, D) + 1):
            if not moving.any():
                break
            cur, path, plen, moving, expand = select(N, W, terminal, depth, cap, children, nchild, cur, path, plen,
                                                     moving, expand, ar, cfg.k, cfg.alpha, cfg.c, L)

        parent = cur
        a = learner.propose(node_z[ar, parent], g, (nchild[ar, parent] == 0) & cfg.mean_first)
        nxt = learner.predict(node_z[ar, parent], a)
        v = learner.value(nxt, g)
        hit = feature_success(nxt, g) if cfg.terminal == "oracle" else v >= cfg.hit_value
        new = count.clamp(max=M - 1)
        e = expand
        node_z[ar, new] = torch.where(e[:, None], nxt, node_z[ar, new])
        node_a[ar, new] = torch.where(e[:, None], a, node_a[ar, new])
        value[ar, new] = torch.where(e, torch.where(hit, torch.ones_like(v), v), value[ar, new])
        terminal[ar, new] = torch.where(e, hit, terminal[ar, new])
        depth[ar, new] = torch.where(e, depth[ar, parent] + 1, depth[ar, new])
        slot = nchild[ar, parent].clamp(max=C - 1)
        children[ar, parent, slot] = torch.where(e, new, children[ar, parent, slot])
        nchild[ar, parent] += e.long()
        count += e.long()
        pos = plen.clamp(max=L - 1)
        path[ar, pos] = torch.where(e, new, path[ar, pos])
        plen += e.long()
        if cfg.stop_value is not None:
            newly = e & (value[ar, new] > cfg.stop_value)
            found_root = torch.where(newly, path[:, 1], found_root)
            found = found | newly

        v_leaf = value[ar, path[ar, plen - 1]]
        on = (levels[None] < plen[:, None]) & active[:, None]
        factor = cfg.gamma ** (plen[:, None] - 1 - levels[None]).clamp(min=0).float()
        N.scatter_add_(1, path, on.float())
        W.scatter_add_(1, path, torch.where(on, v_leaf[:, None] * factor, torch.zeros_like(factor)))

    used = torch.arange(M, device=dev)[None] < count[:, None]
    tree_depth = torch.where(used, depth, 0).amax(1).float()
    rc = children[:, 0].clamp(min=0)
    n_rc = N[ar[:, None], rc]
    q_rc = W[ar[:, None], rc] / n_rc.clamp(min=1)
    score = torch.where(children[:, 0] >= 0, n_rc + 1e-3 * q_rc, -torch.inf)
    best = rc.gather(1, score.argmax(1, keepdim=True)).squeeze(1)
    best = torch.where(found, found_root, best)
    return SearchResult(node_a[ar, best], value[ar, best], sims_used, tree_depth)
