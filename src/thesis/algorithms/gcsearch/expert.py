"""A privileged Push-T expert: CEM model-predictive control in the true (GPU) physics.

The expert sees the exact state and plans with the simulator itself, so nothing it does
depends on a learned model; it plays the role OCBench's scripted policies play there. Each
decision it samples `samples` action sequences over `horizon` env steps (piecewise constant
over `knot` steps), rolls all of them out in the physics, refits a Gaussian to the `elites`
cheapest for `iters` rounds (warm-started from the previous decision's plan), and executes
the first `chunk` steps of the best sequence found.

The cost (`pose_cost`) is the T's mean keypoint error to the goal, plus a pull of the agent
onto the T's surface while the T is unplaced; as the T is placed it hands over to the
agent's own goal position, since a Push-T goal also fixes the agent. On uniformly random
tasks it succeeds on 32/32 within 40 decisions, in 9.3 decisions on average.
"""

import torch

from .envs.pusht import SYMMETRY, T_BOXES, Physics

KEYPOINTS = ((-60.0, 15.0), (60.0, 15.0), (0.0, 120.0), (0.0, 45.0))


def wrap(x):
    return torch.remainder(x + torch.pi, SYMMETRY) - torch.pi


def keypoints(rows):
    """World positions of points on the T (bar ends, stem tip, centre of mass): (..., 4, 2)."""
    c, s = torch.cos(rows[..., 4])[..., None], torch.sin(rows[..., 4])[..., None]
    local = torch.tensor(KEYPOINTS, device=rows.device)
    x = rows[..., 2:3] + c * local[:, 0] - s * local[:, 1]
    y = rows[..., 3:4] + s * local[:, 0] + c * local[:, 1]
    return torch.stack([x, y], -1)


def surface_distance(points, rows):
    """Distance from points (..., P, 2) to the T of rows (..., 7): 0 on or inside it."""
    c, s = torch.cos(rows[..., 4])[..., None], torch.sin(rows[..., 4])[..., None]
    dx, dy = points[..., 0] - rows[..., 2:3], points[..., 1] - rows[..., 3:4]
    local = torch.stack([c * dx + s * dy, -s * dx + c * dy], -1)
    boxes = torch.as_tensor(T_BOXES, dtype=points.dtype, device=points.device)
    lo, hi = boxes.min(1).values, boxes.max(1).values
    gap = torch.maximum(lo - local[..., None, :], local[..., None, :] - hi).clamp_min(0)
    return gap.norm(dim=-1).min(-1).values


def block_error(rows, goal):
    return (keypoints(rows) - keypoints(goal)).norm(dim=-1).mean(-1)


def pose_cost(frames, goal, contact=0.5, done_at=10.0, radius=15.0, far=750.0):
    """frames (N, H, 7), goal (N, 7) -> per-step cost (N, H).

    The T's mean keypoint error to the goal, plus, while the T is not yet placed (error above
    `done_at` px), a pull of the agent onto the T's surface. As the T is placed, the agent's
    distance to its own goal replaces that pull plus `far` (an upper bound on the distance),
    so placing the T better never costs more."""
    block = block_error(frames, goal[:, None])
    done = torch.sigmoid((done_at - block) / 2.0)
    touch = (surface_distance(frames[..., None, :2], frames)[..., 0] - radius).clamp_min(0)
    to_goal = (frames[..., :2] - goal[:, None, :2]).norm(dim=-1)
    return block + (1 - done) * (far + contact * touch) + done * to_goal


class CEMExpert:
    def __init__(self, batch, chunk=10, horizon=30, knot=5, samples=256, elites=24, iters=4, sigma=0.6,
                 cost=None, device="cuda", seed=0):
        assert horizon % knot == 0 and chunk % knot == 0 and horizon >= chunk
        self.B, self.chunk, self.H, self.knot = batch, chunk, horizon, knot
        self.K, self.E, self.iters, self.sigma = samples, elites, iters, sigma
        self.knots = horizon // knot
        self.cost_kw = dict(cost or {})
        self.device = torch.device(device)
        self.physics = Physics(horizon, batch * samples, device)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.mean = torch.zeros(batch, self.knots, 2, device=self.device)
        self.weights = torch.linspace(0.5, 1.0, horizon, device=self.device)
        self.weights[-1] = 3.0

    def reset(self, mask=None):
        if mask is None:
            self.mean.zero_()
        else:
            self.mean[mask] = 0

    @torch.no_grad()
    def __call__(self, rows, goals):
        """rows, goals (B, 7) -> raw actions for the next chunk (B, chunk, 2)."""
        B, K, E = self.B, self.K, self.E
        mean, std = self.mean.clone(), torch.full_like(self.mean, self.sigma)
        start = rows.repeat_interleave(K, 0)
        goal = goals.repeat_interleave(K, 0)
        best_cost = torch.full((B,), float("inf"), device=self.device)
        best = mean.clone()
        for _ in range(self.iters):
            noise = torch.randn(B, K, self.knots, 2, device=self.device, generator=self.gen)
            plans = (mean[:, None] + std[:, None] * noise).clamp(-1, 1)
            plans[:, 0] = mean.clamp(-1, 1)
            actions = plans.repeat_interleave(self.knot, 2).reshape(B * K, self.H, 2)
            frames = self.physics(start, actions)
            cost = (pose_cost(frames, goal, **self.cost_kw) * self.weights).sum(1).reshape(B, K)
            idx = cost.topk(E, 1, largest=False).indices
            elite = plans.gather(1, idx[:, :, None, None].expand(-1, -1, self.knots, 2))
            mean, std = elite.mean(1), elite.std(1).clamp_min(0.05)
            c0 = cost.gather(1, idx[:, :1]).squeeze(1)
            better = c0 < best_cost
            best = torch.where(better[:, None, None], elite[:, 0], best)
            best_cost = torch.where(better, c0, best_cost)
        k = self.chunk // self.knot
        self.mean = torch.cat([best[:, k:], best[:, -1:].expand(-1, k, -1)], 1)
        return best[:, :k].repeat_interleave(self.knot, 1)
