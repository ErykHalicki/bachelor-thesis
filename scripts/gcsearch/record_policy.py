"""Video of a trained agent on the held-out Push-T tasks, a grid of episodes with the goal pose drawn.

    python scripts/gcsearch/record_policy.py /mnt/hdd/gcsearch/compare/online_sac_utd250/sac_seed0/final.pt \
        --out outputs/videos/sac_utd250_seed0.mp4 [--suite random|demo] [--episodes 8] [--fps 20]
    python scripts/gcsearch/record_policy.py /mnt/hdd/gcsearch/compare/online_gcsearch/gcsearch_seed1/final.pt \
        --planner search --out outputs/videos/gcsearch_seed1.mp4

A baseline checkpoint acts with its policy; a gcsearch checkpoint with `--planner` (search,
q_rerank or policy), configured by the run's config.yaml.

The tasks are the evaluator's (`eval.tasks`, `eval.seed`, or the demo suite), the first `--episodes`
of them. Each episode runs until the simulator reports success or the budget runs out, then holds
its last frame; the border turns green on success and red on failure. The ring is the agent's goal
position, which success also requires.
"""

import argparse
from pathlib import Path

import imageio
import numpy as np
import stable_envs as snv
import torch
import yaml

from thesis.algorithms.gcsearch.baselines import METHODS
from thesis.algorithms.gcsearch.build import build, load_checkpoint
from thesis.algorithms.gcsearch.goals import demo_tasks, make_tasks
from thesis.algorithms.gcsearch.planners import build_planner
from thesis.algorithms.gcsearch.rollout import to_env
from thesis.experiments.gcsearch.pretrain import load_pretraining_buffer
from thesis.experiments.gcsearch.common import eval_env
from thesis.envs.binding import EnvBinding


@torch.no_grad()
def rollout(env, encoder, policy, tasks):
    env.set_states(tasks.start)
    B = len(tasks.start)
    frames, alive = [tasks.start.clone()], torch.ones(B, dtype=torch.bool, device=tasks.start.device)
    success, steps = torch.zeros_like(alive), torch.zeros(B, dtype=torch.long, device=alive.device)
    for _ in range(int(tasks.budget.max())):
        if not alive.any():
            break
        a = policy(encoder(env.observe()), tasks.goal, (tasks.budget - steps).clamp(min=1))
        before = env.snapshot()
        obs, _ = env.step(to_env(env, torch.where(alive[:, None], a, torch.zeros_like(a))))
        rows = torch.where(alive[:, None, None], obs["snap"], before[:, None])
        frames += list(rows.unbind(1))
        hit = env.success(env.snapshot(), tasks.goal_snap)
        success |= hit & alive
        steps += alive.long()
        alive &= ~hit & (steps < tasks.budget)
    return torch.stack(frames, 1).cpu(), success.cpu()


def render(rows, goals, size):
    binding = EnvBinding.load("pusht")
    B, T = rows.shape[:2]
    env = snv.make(binding.env, num_envs=B, device="cpu", size=size, **binding.kwargs)
    env.reset(options=[{"state": r[0].numpy(), "goal_state": g.numpy(),
                        "variation_values": {"goal.position": g[2:4].double().numpy(),
                                             "goal.angle": np.float64(g[4])}}
                       for r, g in zip(rows, goals)])
    state = env.get_state()
    for name in binding.zero:
        snv.get_field(state, name).zero_()
    out = []
    for t in range(T):
        for name, (lo, hi) in binding.leaves.items():
            leaf = snv.get_field(state, name)
            leaf.copy_(rows[:, t, lo:hi].reshape(leaf.shape).to(leaf.dtype))
        out.append(env.render(state, size=size).cpu().numpy())
    env.close()
    frames = np.stack(out, 1)
    yy, xx = np.mgrid[:size, :size]
    for i, g in enumerate(goals.numpy()):
        d = np.hypot(xx - g[0] * size / 512, yy - g[1] * size / 512)
        frames[i, :, (d > 15 * size / 512 - 1.5) & (d < 15 * size / 512 + 1.5)] = (65, 105, 225)
    return frames


def grid(frames, success, cols, pad=4):
    B, T, H, W, _ = frames.shape
    rows = -(-B // cols)
    canvas = np.full((T, rows * (H + 2 * pad), cols * (W + 2 * pad), 3), 255, np.uint8)
    for i in range(B):
        r, c = divmod(i, cols)
        y, x = r * (H + 2 * pad), c * (W + 2 * pad)
        color = (107, 133, 90) if success[i] else (220, 152, 172)
        canvas[:, y:y + H + 2 * pad, x:x + W + 2 * pad] = color
        canvas[:, y + pad:y + pad + H, x + pad:x + pad + W] = frames[i]
    return canvas


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--out", required=True)
    p.add_argument("--suite", default="random", choices=["random", "demo"])
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--planner", default="search")
    a = p.parse_args()
    cfg = yaml.safe_load((Path(a.ckpt).parent / "config.yaml").read_text())
    dev, ev = "cuda", cfg.get("eval", {})
    env = eval_env(cfg, dev)
    encoder, learner = build(cfg, env, dev, seed=ev.get("seed", 42))
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    if "learner" in ck:
        load_checkpoint(a.ckpt, learner)
        policy, name = build_planner(a.planner, cfg, learner, encoder), f"gcsearch [{a.planner}]"
    else:
        b = cfg["baseline"]
        agent = METHODS[b["method"]](encoder.dim, encoder.goal_dims, learner.action_dim, b).to(dev)
        agent.norm.fit(load_pretraining_buffer(cfg, env, encoder, 0), torch.Generator(device=dev).manual_seed(0))
        agent.setup()
        agent.load_state_dict(ck["state"])
        policy, name = (lambda z, g, budgets: agent.act(z, g)), b["method"]
    if a.suite == "random":
        tasks = make_tasks(env, encoder, ev.get("tasks", 200), ev.get("budget", 25), ev.get("seed", 42))
    else:
        tasks = demo_tasks(cfg, env, encoder)
    rows, success = rollout(env, encoder, policy, tasks)
    print(f"{name} {a.suite}: {int(success.sum())}/{len(success)} tasks reached "
          f"({100 * success.float().mean():.1f}%); recording the first {a.episodes}: "
          f"{int(success[:a.episodes].sum())}/{a.episodes} reached")
    n = a.episodes
    frames = render(rows[:n], tasks.goal_snap[:n].cpu(), a.size)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(a.out, grid(frames, success[:n].numpy(), a.cols), fps=a.fps, macro_block_size=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
