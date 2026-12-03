"""Batched Push-T physics in PyTorch, a port of stable-envs' contact solver (jax_physics.py).

Agent: kinematic circle (radius 15) driven by a PD controller toward agent + 100 * action.
Block: the T (two boxes, mass 1, inverse inertia 1/3000, centre of gravity (0, 45)), whose
velocity Space.damping = 0 removes every substep, so it only moves by contact impulses.
Each env step is 10 substeps of 0.01 s with 10 sequential-impulse iterations and split
impulses for position correction, as Munk2D solves them.

Deviations from stable-envs: contacts are solved in a fixed order instead of broadphase
order, wall contacts treat each wall as an infinite line (the incident edge's two vertices),
and warm starting matches contacts by slot instead of by feature id.
"""

import numpy as np
import torch

DT = 0.01
SUBSTEPS, ITERATIONS = 10, 10
SLOP = float(np.float32(0.1))
BIAS = 1 - (float(np.float32(1) - np.float32(0.1)) ** 60) ** DT
RADIUS = 15.0
INV_MASS, INV_INERTIA = 1.0, 1.0 / 3000.0
COG = (0.0, 45.0)
BOXES = (((-60.0, 0.0), (60.0, 0.0), (60.0, 30.0), (-60.0, 30.0)),
         ((-15.0, 30.0), (15.0, 30.0), (15.0, 120.0), (-15.0, 120.0)))
WALL_RADIUS = 2.0
WALLS = ((1.0, 0.0, 5.0), (0.0, 1.0, 5.0), (-1.0, 0.0, -506.0), (0.0, -1.0, -506.0))
NUM_CONTACTS = 2 + 2 * 4 * 2


def _pick(values, index):
    out = values[0]
    for k in range(1, len(values)):
        out = torch.where(index == k, values[k], out)
    return out


def _argmax(values):
    best, idx = values[0], torch.zeros_like(values[0], dtype=torch.long)
    for k in range(1, len(values)):
        better = values[k] > best
        best, idx = torch.where(better, values[k], best), torch.where(better, k, idx)
    return idx


def _quad_world(bx, by, c, s, box):
    return [(bx + c * vx - s * vy, by + s * vx + c * vy) for vx, vy in box]


def _circle_quad(cx, cy, quad):
    """Munk2D circle-polygon contact: point, normal from the circle into the quad, depth."""
    edges = [(quad[(k + 1) % 4][0] - quad[k][0], quad[(k + 1) % 4][1] - quad[k][1]) for k in range(4)]
    normals = []
    for ex, ey in edges:
        length = torch.sqrt(ex * ex + ey * ey)
        normals.append((ey / length, -ex / length))
    seps = [(cx - quad[k][0]) * normals[k][0] + (cy - quad[k][1]) * normals[k][1] for k in range(4)]
    face = _argmax(seps)
    sx, sy = _pick([q[0] for q in quad], face), _pick([q[1] for q in quad], face)
    ex, ey = _pick([e[0] for e in edges], face), _pick([e[1] for e in edges], face)
    nx, ny = _pick([n[0] for n in normals], face), _pick([n[1] for n in normals], face)
    sep = _pick(seps, face)
    t = (((cx - sx) * ex + (cy - sy) * ey) / (ex * ex + ey * ey)).clamp(0, 1)
    px, py = sx + t * ex, sy + t * ey
    dx, dy = cx - px, cy - py
    dist = torch.sqrt(dx * dx + dy * dy).clamp_min(1e-12)
    inside = sep <= 0
    nx, ny = torch.where(inside, nx, dx / dist), torch.where(inside, ny, dy / dist)
    depth = RADIUS - torch.where(inside, sep, dist)
    return px, py, -nx, -ny, depth


def _wall_quad(quad, wall):
    """The incident edge of the quad against a wall line: two (point, depth) rows, normal into the arena."""
    nx, ny, offset = wall
    proj = [q[0] * nx + q[1] * ny for q in quad]
    i1 = _argmax([-p for p in proj])
    outward = []
    for k in range(4):
        ex, ey = quad[(k + 1) % 4][0] - quad[k][0], quad[(k + 1) % 4][1] - quad[k][1]
        length = torch.sqrt(ex * ex + ey * ey)
        outward.append((ey / length) * nx + (-ex / length) * ny)
    i0, i2 = (i1 + 3) % 4, (i1 + 1) % 4
    left = -_pick(outward, i0) > -_pick(outward, i1)
    first, second = torch.where(left, i0, i1), torch.where(left, i1, i2)
    rows = []
    for idx in (first, second):
        px, py = _pick([q[0] for q in quad], idx), _pick([q[1] for q in quad], idx)
        gap = px * nx + py * ny - offset - WALL_RADIUS
        rows.append((px, py, -gap))
    return rows, (nx, ny)


def contacts(ax, ay, bx, by, th):
    """All contact slots: agent vs each box, then each box vs each wall (two rows each)."""
    c, s = torch.cos(th), torch.sin(th)
    quads = [_quad_world(bx, by, c, s, box) for box in BOXES]
    out = []
    for quad in quads:
        px, py, nx, ny, depth = _circle_quad(ax, ay, quad)
        out.append((px, py, nx, ny, depth, True))
    for quad in quads:
        for wall in WALLS:
            rows, (nx, ny) = _wall_quad(quad, wall)
            for px, py, depth in rows:
                out.append((px, py, torch.full_like(px, nx), torch.full_like(px, ny), depth, False))
    return out


def prepare(state, target, cache, cache_on):
    """Control, integration, damping and contacts; returns the new pose and the warm-started solver inputs."""
    ax, ay, avx, avy = state["ax"], state["ay"], state["avx"], state["avy"]
    bx, by, th = state["bx"], state["by"], state["th"]
    tx, ty = target
    avx = avx + (100 * (tx - ax) - 20 * avx) * DT
    avy = avy + (100 * (ty - ay) - 20 * avy) * DT
    ax, ay = ax + avx * DT, ay + avy * DT
    c, s = torch.cos(th), torch.sin(th)
    cx = bx + c * COG[0] - s * COG[1] + (state["vx"] + state["pbx"]) * DT
    cy = by + s * COG[0] + c * COG[1] + (state["vy"] + state["pby"]) * DT
    th = th + (state["w"] + state["pbw"]) * DT
    c, s = torch.cos(th), torch.sin(th)
    bx, by = cx - (c * COG[0] - s * COG[1]), cy - (s * COG[0] + c * COG[1])
    rows = contacts(ax, ay, bx, by, th)
    zero = torch.zeros_like(ax)
    px = torch.stack([r[0] for r in rows], 1)
    py = torch.stack([r[1] for r in rows], 1)
    nx = torch.stack([r[2] for r in rows], 1)
    ny = torch.stack([r[3] for r in rows], 1)
    depth = torch.stack([r[4] for r in rows], 1)
    ux = torch.stack([avx if r[5] else zero for r in rows], 1)
    uy = torch.stack([avy if r[5] else zero for r in rows], 1)
    rx, ry = px - cx[:, None], py - cy[:, None]
    cb = rx * ny - ry * nx
    mass = (INV_MASS + cb * cb * INV_INERTIA).clamp_min(1e-12)
    active = depth >= 0
    target_bias = BIAS * (depth - SLOP).clamp_min(0) / DT
    impulses = torch.where(active & cache_on, cache, torch.zeros_like(cache))
    vx = (impulses * nx).sum(1) * INV_MASS
    vy = (impulses * ny).sum(1) * INV_MASS
    w = (impulses * cb).sum(1) * INV_INERTIA
    pose = dict(ax=ax, ay=ay, avx=avx, avy=avy, bx=bx, by=by, th=th)
    solver = (rx, ry, nx, ny, cb, mass, active, target_bias, ux, uy)
    return pose, solver, (vx, vy, w), impulses


def iterate(solver, velocity, push, impulses, corrections):
    """One sequential-impulse pass over every contact slot, with split-impulse position correction."""
    rx, ry, nx, ny, cb, mass, active, target_bias, ux, uy = solver
    vx, vy, w = velocity
    pvx, pvy, pw = push
    imp_cols, corr_cols = [], []
    for i in range(NUM_CONTACTS):
        speed = (vx - ry[:, i] * w - ux[:, i]) * nx[:, i] + (vy + rx[:, i] * w - uy[:, i]) * ny[:, i]
        old = impulses[i]
        new = torch.where(active[:, i], (old - speed / mass[:, i]).clamp_min(0), old)
        d = new - old
        vx, vy, w = vx + d * nx[:, i] * INV_MASS, vy + d * ny[:, i] * INV_MASS, w + d * cb[:, i] * INV_INERTIA
        imp_cols.append(new)
        speed = (pvx - ry[:, i] * pw) * nx[:, i] + (pvy + rx[:, i] * pw) * ny[:, i]
        old = corrections[i]
        new = torch.where(active[:, i], (old + (target_bias[:, i] - speed) / mass[:, i]).clamp_min(0), old)
        d = new - old
        pvx, pvy, pw = pvx + d * nx[:, i] * INV_MASS, pvy + d * ny[:, i] * INV_MASS, pw + d * cb[:, i] * INV_INERTIA
        corr_cols.append(new)
    return (vx, vy, w), (pvx, pvy, pw), tuple(imp_cols), tuple(corr_cols)


def substep(state, target, cache, cache_on, prepare_fn=None, iterate_fn=None):
    """One 0.01 s substep. state: dict of (B,) tensors; cache, cache_on: (B, NUM_CONTACTS)."""
    pose, solver, velocity, impulses = (prepare_fn or prepare)(state, target, cache, cache_on)
    push = tuple(torch.zeros_like(v) for v in velocity)
    impulses = impulses.unbind(1)
    corrections = tuple(torch.zeros_like(c) for c in impulses)
    for _ in range(ITERATIONS):
        velocity, push, impulses, corrections = (iterate_fn or iterate)(solver, velocity, push, impulses, corrections)
    active = solver[6]
    impulses = torch.stack(impulses, 1)
    cache = torch.where(active, impulses, torch.zeros_like(impulses))
    new_state = dict(pose, vx=velocity[0], vy=velocity[1], w=velocity[2], pbx=push[0], pby=push[1], pbw=push[2])
    return new_state, cache, active


def env_step(state, action, cache, cache_on):
    """One env step (10 substeps) toward agent + 100 * action; action (B, 2)."""
    target = (state["ax"] + 100 * action[:, 0], state["ay"] + 100 * action[:, 1])
    for _ in range(SUBSTEPS):
        state, cache, cache_on = substep(state, target, cache, cache_on)
    return state, cache, cache_on


def from_rows(rows):
    """(B, 7) rows: agent x, y, block x, y, angle, agent vx, vy -> solver state at rest."""
    z = torch.zeros_like(rows[:, 0])
    return dict(ax=rows[:, 0], ay=rows[:, 1], avx=rows[:, 5], avy=rows[:, 6], bx=rows[:, 2], by=rows[:, 3],
                th=rows[:, 4], vx=z, vy=z, w=z, pbx=z, pby=z, pbw=z)


def to_rows(state):
    return torch.stack([state["ax"], state["ay"], state["bx"], state["by"],
                        torch.remainder(state["th"], 2 * np.pi), state["avx"], state["avy"]], 1)
