"""Executing normalized action chunks in an env, and batched evaluation episodes on fixed tasks."""

import torch


def to_env(env, a):
    """Normalized chunks (B, chunk * A) -> raw env actions (B, chunk, A)."""
    raw = a.reshape(len(a), env.chunk, env.action_dim) * env.action_scale
    return raw if env.action_clip is None else raw.clamp(-env.action_clip, env.action_clip)


def to_steps(env, a):
    """Normalized chunks (B, chunk * A) -> the normalized actions of every env step (B, chunk, A),
    as the buffer stores them (clipped like the env clips them)."""
    return to_env(env, a) / env.action_scale


@torch.no_grad()
def evaluate(env, encoder, tasks, planner):
    """Every task in its own world: plan from the current features until the goal snapshot is
    reached or the budget runs out. Returns success rate and mean decisions used."""
    env.set_states(tasks.start)
    B = len(tasks.start)
    alive = torch.ones(B, dtype=torch.bool, device=tasks.start.device)
    success = torch.zeros_like(alive)
    steps = torch.zeros(B, dtype=torch.long, device=alive.device)
    for _ in range(int(tasks.budget.max())):
        if not alive.any():
            break
        z = encoder(env.observe())
        a = planner(z, tasks.goal, (tasks.budget - steps).clamp(min=1))
        a = torch.where(alive[:, None], a, torch.zeros_like(a))
        env.step(to_env(env, a))
        hit = env.success(env.snapshot(), tasks.goal_snap)
        success |= hit & alive
        steps += alive.long()
        alive &= ~hit & (steps < tasks.budget)
    return {"success": float(success.float().mean()), "decisions": float(steps.float().mean())}
