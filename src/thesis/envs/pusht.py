"""State Push-T on the GPU: batched PyTorch physics (`pusht_physics`), one 7-d row per world.

A row (the snapshot) is agent x, y, block x, y, block angle, agent vx, vy. The observation
`observation.state` is its 8-d feature vector (`state_features`: centred positions, the
angle as sin/cos, scaled velocities). With `image: true` every row also carries
`observation.image`, the (3, 224, 224) uint8 camera frame drawn as LeWM's Push-T dataset
draws it (pusht_render.py), so image models trained on that dataset act here. Every env step
is a row, so training windows can start at any of them.
"""

import numpy as np
import torch
import torch._inductor.config as inductor_config

from . import pusht_physics as pt
from .pusht_render import PushTRenderer

SYMMETRY = 2 * np.pi
POS_TOL, ANGLE_TOL = 20.0, np.pi / 9
POS_CENTER, POS_SCALE, VEL_SCALE = 256.0, 128.0, 100.0
T_BOXES = np.array([[[-60.0, 0.0], [60.0, 0.0], [60.0, 30.0], [-60.0, 30.0]],
                    [[-15.0, 30.0], [15.0, 30.0], [15.0, 120.0], [-15.0, 120.0]]])
AGENT_RADIUS, WALL_LO, WALL_HI = 15.0, 5.0, 506.0


def success(rows, goals):
    d = (goals[:, 4] - rows[:, 4]).abs() % SYMMETRY
    return ((goals[:, :4] - rows[:, :4]).norm(dim=1) < POS_TOL) & (torch.minimum(d, SYMMETRY - d) < ANGLE_TOL)


def state_features(rows):
    rows = rows.float()
    return torch.cat([(rows[..., :4] - POS_CENTER) / POS_SCALE, torch.sin(rows[..., 4:5]), torch.cos(rows[..., 4:5]),
                      rows[..., 5:7] / VEL_SCALE], -1)


def random_states(n, rng, margin=5.0):
    """Valid resting rows: agent and T uniform in the arena, T fully inside, no agent-T overlap."""
    out = np.zeros((0, 7))
    while len(out) < n:
        m = 2 * (n - len(out)) + 64
        agent = rng.uniform(WALL_LO + AGENT_RADIUS + margin, WALL_HI - AGENT_RADIUS - margin, (m, 2))
        block = rng.uniform(WALL_LO, WALL_HI, (m, 2))
        th = rng.uniform(-np.pi, np.pi, m)
        c, s = np.cos(th), np.sin(th)
        rot = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
        corners = block[:, None, None] + np.einsum("mij,bkj->mbki", rot, T_BOXES)
        inside = ((corners > WALL_LO + margin) & (corners < WALL_HI - margin)).all((1, 2, 3))
        local = np.einsum("mji,mj->mi", rot, agent - block)
        lo, hi = T_BOXES.min(1), T_BOXES.max(1)
        gap = np.maximum(np.maximum(lo[None] - local[:, None], local[:, None] - hi[None]), 0.0)
        clear = (np.linalg.norm(gap, axis=-1) > AGENT_RADIUS + margin).all(1)
        rows = np.concatenate([agent, block, np.remainder(th, SYMMETRY)[:, None], np.zeros((m, 2))], 1)
        out = np.concatenate([out, rows[inside & clear]])
    return out[:n]


class Physics:
    """One action chunk for up to `max_envs` worlds: compiled solver stages, replayed as one CUDA graph."""

    def __init__(self, chunk, max_envs, device, compile=True):
        self.chunk, self.max_envs, self.device = chunk, max_envs, torch.device(device)
        inductor_config.max_fusion_size = 100000
        wrap = (lambda f: torch.compile(f, dynamic=False, fullgraph=True)) if compile else (lambda f: f)
        self.prepare, self.iterate = wrap(pt.prepare), wrap(pt.iterate)
        self.graph = None

    def _run(self, rows, actions):
        state = pt.from_rows(rows)
        cache = torch.zeros(len(rows), pt.NUM_CONTACTS, device=rows.device)
        cache_on = torch.zeros(len(rows), pt.NUM_CONTACTS, dtype=torch.bool, device=rows.device)
        frames = []
        for t in range(self.chunk):
            target = (state["ax"] + 100 * actions[:, t, 0], state["ay"] + 100 * actions[:, t, 1])
            for _ in range(pt.SUBSTEPS):
                state, cache, cache_on = pt.substep(state, target, cache, cache_on, self.prepare, self.iterate)
            frames.append(pt.to_rows(state))
        return torch.stack(frames, 1)

    def _capture(self):
        m = self.max_envs
        self.inputs = (torch.full((m, 7), POS_CENTER, device=self.device),
                       torch.zeros(m, self.chunk, 2, device=self.device))
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self._run(*self.inputs)
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = self._run(*self.inputs)

    @torch.no_grad()
    def __call__(self, rows, actions):
        """rows (n, 7), raw actions (n, chunk, 2) -> rows after every env step (n, chunk, 7)."""
        n = len(rows)
        if self.device.type != "cuda":
            return self._run(rows.float(), actions.float())
        assert n <= self.max_envs, (n, self.max_envs)
        if self.graph is None:
            self._capture()
        r, a = self.inputs
        r[:n], a[:n] = rows, actions
        r[n:], a[n:] = r[:1], a[:1]
        self.graph.replay()
        return self.output[:n].clone()


class PushTEnv:
    observation = "state"
    action_dim = 2
    action_scale = 0.2
    action_clip = None
    state_dim = 8

    # the state row is the full simulator state (agent and block pose), not a sensor reading
    STATE_KEYS = frozenset({"observation.state", "privileged.state", "privileged.set_state",
                            "privileged.success"})
    IMAGE = "observation.image"

    @classmethod
    def keys(cls, image=False):
        return cls.STATE_KEYS | ({cls.IMAGE} if image else set())

    def __init__(self, num_envs, chunk=10, control_hz=10.0, device="cuda", compile=True, seed=0,
                 image=False, image_size=224):
        self.num_envs, self.chunk, self.control_hz = num_envs, chunk, float(control_hz)
        self.device = torch.device(device)
        self.provides = self.keys(image)
        self.renderer = PushTRenderer(image_size, self.device) if image else None
        self.physics = Physics(chunk, num_envs, device, compile and self.device.type == "cuda")
        self.rows = self.random_states(num_envs, np.random.default_rng(seed))

    def random_states(self, n, rng):
        return torch.as_tensor(random_states(n, rng), dtype=torch.float32, device=self.device)

    def set_states(self, snaps):
        self.rows = snaps.to(self.device, torch.float32).clone()

    def reset_worlds(self, mask, rng):
        self.rows[mask] = self.random_states(int(mask.sum()), rng)

    def snapshot(self):
        return self.rows.clone()

    def _frames(self, rows):
        out = {"observation.state": state_features(rows)}
        if self.renderer is not None:
            out[self.IMAGE] = self.renderer(rows).view(*rows.shape[:-1], 3, self.renderer.size,
                                                       self.renderer.size)
        return out

    def observe(self):
        return self._frames(self.rows)

    def observe_states(self, snaps):
        return self._frames(snaps.to(self.device, torch.float32))

    def step(self, actions):
        """Raw actions (B, chunk, 2) -> {"observation.state" (B, chunk, 8), "snap" (B, chunk, 7)}
        after every env step, healthy (B,)."""
        frames = self.physics(self.rows, actions)
        self.rows = frames[:, -1].clone()
        obs = {**self._frames(frames), "snap": frames}
        return obs, torch.ones(len(frames), dtype=torch.bool, device=self.device)

    def success(self, snaps, goal_snaps):
        return success(snaps, goal_snaps)
