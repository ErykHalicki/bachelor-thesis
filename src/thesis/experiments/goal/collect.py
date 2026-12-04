"""Collect goal-reaching demonstrations in a goal env into a LeRobot dataset.

    python main.py run=collect_pusht_expert

Waves of `collect.batch` worlds each start at a random state and aim at a random goal; the
actor acts until the simulator's success check passes or `collect.budget` decisions run
out. The actor is `collect.actor`:

    {type: pusht_cem, ...}   the privileged Push-T expert (envs/pusht_expert.py), planning in
                             the true physics; its other keys are CEMExpert's
    {type: model}            the run's model (`load=`), driven as the goal-reaching eval does

Every env step is a row: the frame and the env action applied at it (the episode's last
frame carries a zero action), with every dataset key the env emits. Only successful
episodes are kept unless `keep_failures`, until `collect.episodes` of them; each episode is
saved as it is kept, so an interrupted run keeps what it collected and `resume: true`
continues the dataset at `collect.root`.
"""

import time
from pathlib import Path

import numpy as np
import torch

from thesis.envs import make_env
from thesis.utils.checkpoint import load_checkpoint
from thesis.utils.wandb import log_metrics

from .common import ACTION, EpisodeRecorder, GoalDriver, reached


def features(obs, action_dim):
    out = {}
    for key, value in obs.items():
        if key == "snap":
            continue
        if value.dtype == torch.uint8:
            c, h, w = value.shape[1:]
            out[key] = {"dtype": "image", "shape": [h, w, c], "names": ["height", "width", "channels"]}
        else:
            out[key] = {"dtype": "float32", "shape": [int(value.shape[-1])], "names": None}
    out[ACTION] = {"dtype": "float32", "shape": [int(action_dim)], "names": None}
    return out


def open_writer(c, fps, feats):
    from lerobot.datasets import LeRobotDataset

    root = Path(c.root)
    repo_id = c.get("repo_id") or f"local/{root.name}"
    if (root / "meta").is_dir():
        if not c.get("resume"):
            raise ValueError(f"{root} already holds a dataset; pass collect.resume=true to extend it")
        return LeRobotDataset.resume(repo_id, root=root)
    return LeRobotDataset.create(repo_id, fps=int(round(fps)), features=feats, root=root,
                                 use_videos=False)


def write_episode(writer, episode, task):
    L = len(episode[ACTION])
    for t in range(L):
        frame = {}
        for key, value in episode.items():
            row = value[t]
            if row.dtype == torch.uint8:
                row = row.permute(1, 2, 0)
            frame[key] = row.numpy()
        writer.add_frame({**frame, "task": task})
    writer.save_episode()


class _Expert:
    def __init__(self, env, cfg, seed):
        if cfg["type"] != "pusht_cem":
            raise ValueError(f"unknown collect actor '{cfg['type']}'; use pusht_cem or model")
        from thesis.envs.pusht_expert import CEMExpert

        kwargs = {k: v for k, v in cfg.items() if k != "type"}
        self.env, self.expert = env, CEMExpert(env.num_envs, chunk=env.chunk, seed=seed,
                                                  device=env.device, **kwargs)

    def reset(self, obs, goal_obs, goal_snaps):
        self.goal = goal_snaps
        self.expert.reset()

    def act(self):
        return self.expert(self.env.snapshot(), self.goal)

    def push(self, frames, actions):
        pass


class _ModelActor:
    def __init__(self, model, env):
        self.driver = GoalDriver(model, env)

    def reset(self, obs, goal_obs, goal_snaps):
        self.driver.reset(obs, goal_obs)

    def act(self):
        return self.driver.act()[0]

    def push(self, frames, actions):
        self.driver.push(frames, actions)


def run(exp):
    c = exp.cfg.collect
    seed = int(exp.root_cfg.get("seed") or 0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = make_env(exp.cfg.env, int(c.get("batch", 128)), device, seed)
    actor_cfg = dict(c.actor)
    if actor_cfg["type"] == "model":
        model = exp._build_algo()
        if exp.ckpt_path is None:
            raise ValueError("collect.actor.type=model needs load=<checkpoint>")
        load_checkpoint(model, None, exp.ckpt_path)
        actor = _ModelActor(model.to(device).eval(), env)
    else:
        actor = _Expert(env, actor_cfg, seed)
    rng = np.random.default_rng(seed)
    obs = env.observe()
    writer = open_writer(c, env.control_hz, features(obs, env.action_dim))
    fields = [k for k in obs if k != "snap"]
    task = c.get("task", "reach the goal")
    kept = writer.num_episodes
    tried = succeeded = 0
    t0 = time.time()
    B = env.num_envs
    while kept < int(c.episodes):
        start, goal = env.random_states(B, rng), env.random_states(B, rng)
        env.set_states(start)
        obs = env.observe()
        actor.reset(obs, env.observe_states(goal), goal)
        recs = [EpisodeRecorder(fields, env.action_dim) for _ in range(B)]
        for i, rec in enumerate(recs):
            rec.start(obs, i)
        alive = torch.ones(B, dtype=torch.bool, device=device)
        hit = torch.zeros_like(alive)
        steps = torch.zeros(B, dtype=torch.long, device=device)
        for _ in range(int(c.budget)):
            if not alive.any():
                break
            a = actor.act()
            a = torch.where(alive[:, None, None], a, torch.zeros_like(a))
            frames, healthy = env.step(a)
            actor.push(frames, a)
            for i in torch.nonzero(alive).flatten().tolist():
                recs[i].step(frames, a, i)
            now = reached(env, frames, goal) & alive
            hit |= now
            steps += alive.long()
            alive &= ~now & healthy.to(device)
        tried += B
        succeeded += int(hit.sum())
        for i in range(B):
            if kept >= int(c.episodes):
                break
            if hit[i] or c.get("keep_failures", False):
                write_episode(writer, recs[i].episode(), task)
                kept += 1
        log_metrics({"collect/episodes": kept, "collect/wave_success": hit.float().mean().item(),
                     "collect/success_rate": succeeded / tried,
                     "collect/decisions_to_success": (steps[hit].float().mean().item()
                                                      if hit.any() else float("nan")),
                     "collect/minutes": round((time.time() - t0) / 60, 2)}, step=kept)
    writer.finalize()
