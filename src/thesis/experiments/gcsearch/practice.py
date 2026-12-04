"""Serial practice: one world, one episode at a time, no resets, as a real robot practises.

    python main.py run=gcsearch_pusht experiment.tasks=[practice] [gcsearch.key.sub=value ...]

The networks start from `practice.init` (a pretraining checkpoint); the replay buffer starts
empty, or with the pretraining episodes when `practice.demos` is true. Each episode starts
where the previous one ended and aims at a goal from the goal proposer. The planner acts
until it claims success or the budget runs out: with `practice.success: value` (the default)
the claim is the planner's own value estimate passing `success_threshold`, as a robot would
have to decide; the simulator's check is only logged, to measure how often a claim is right.
A world that goes unhealthy (an OCBench cube off the table) is reset and counted as an
intervention.

After every episode the value, policy and world model (and Q) each take
`steps_between_episodes` gradient steps on the replay buffer; the policy then takes
`distill_steps` more on a FIFO of the most recent planner decisions (features, goal, chosen
action), so search's improvement over the policy is distilled directly. Learning rates warm
up from zero over `lr_warmup` steps. Progress is measured in robot hours (env steps at the
env's control rate); held-out evaluations run every `practice.eval_every` decisions in a
separate batched env and are not practice data. Checkpoints: `last.pt` and `best.pt` at every
evaluation, `ckpt_<decisions>.pt` plus the replay buffer (`buffer.pt`) every
`practice.ckpt_every` decisions, and `final.pt`.
"""

import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import yaml

from thesis.algorithms.gcsearch.build import Evaluator, build, load_checkpoint, make_buffer, save_checkpoint
from thesis.algorithms.gcsearch.goals import build_goals
from thesis.algorithms.gcsearch.planners import build_planner
from thesis.algorithms.gcsearch.rollout import to_env, to_steps

from .pretrain import load_pretraining_buffer
from .common import Logger, device, eval_env, practice_env, seed_everything


class DecisionBuffer:
    """FIFO ring on the device of (features, commanded goal, action the planner chose)."""

    def __init__(self, capacity, z_dim, g_dim, a_dim, device, seed=0):
        self.Z = torch.zeros(capacity, z_dim, device=device)
        self.G = torch.zeros(capacity, g_dim, device=device)
        self.A = torch.zeros(capacity, a_dim, device=device)
        self.capacity, self.size, self.head = capacity, 0, 0
        self.gen = torch.Generator(device=device).manual_seed(seed + 1)

    def add(self, z, g, a):
        idx = (self.head + torch.arange(len(z), device=z.device)) % self.capacity
        self.Z[idx], self.G[idx], self.A[idx] = z, g, a
        self.head = (self.head + len(z)) % self.capacity
        self.size = min(self.size + len(z), self.capacity)

    def sample(self, n):
        i = torch.randint(self.size, (n,), device=self.Z.device, generator=self.gen)
        return self.Z[i], self.G[i], self.A[i]


class Practice:
    def __init__(self, cfg, dev):
        self.cfg, self.p = cfg, cfg["practice"]
        seed = cfg.get("seed", 0)
        self.rng = np.random.default_rng(seed)
        self.env = practice_env(cfg, dev, seed)
        self.encoder, self.learner = build(cfg, self.env, dev, seed)
        if self.p.get("init"):
            load_checkpoint(self.p["init"], self.learner)
        self.buf = make_buffer(self.env, self.encoder, self.p.get("buffer_cap", 0))
        if self.p.get("demos"):
            load_pretraining_buffer(cfg, self.env, self.encoder, seed, self.buf)
        self.planner = build_planner(cfg.get("planner", "search"), cfg, self.learner, self.encoder)
        self.goals = build_goals(self.p.get("goals", {}), self.env, self.encoder, self.buf, self.learner)
        self.distill = DecisionBuffer(self.p.get("distill_buffer", 5000), self.encoder.dim,
                                      len(self.encoder.goal_dims), self.learner.action_dim, dev, seed)
        self.evaluator = Evaluator(cfg, eval_env(cfg, dev), self.encoder, self.learner)
        self.decisions = self.episodes = self.grad_steps = self.interventions = 0

    def hours(self, decisions):
        return decisions * self.env.chunk / self.env.control_hz / 3600

    @torch.no_grad()
    def episode(self):
        """One practice episode from wherever the world is now. Returns its stats."""
        p, env, enc = self.p, self.env, self.encoder
        obs = env.observe()
        z = enc(obs)
        g, goal_snap = self.goals(z, self.rng)
        rows, snaps, acts, chosen = [z], [env.snapshot()], [], []
        budget = p.get("budget", 25)
        claimed = real = ever = unhealthy = False
        values = []
        for t in range(budget):
            a = self.planner(z, g, torch.tensor([budget - t], device=z.device))
            chosen.append((z, a))
            seq, healthy = env.step(to_env(env, a))
            acts.append(to_steps(env, a)[0])
            z_seq = enc(seq)[0]
            rows.append(z_seq)
            snaps.append(seq["snap"][0])
            z = z_seq[-1:]
            values.append(float(self.planner.last_value[0]))
            if goal_snap is not None:
                real = bool(env.success(env.snapshot(), goal_snap)[0])
                ever |= real
            if not bool(healthy[0]):
                unhealthy = True
                break
            claimed = values[-1] > p.get("success_threshold", 0.95) if p.get("success", "value") == "value" else real
            if claimed:
                break
        z_rows, s_rows = torch.cat(rows), torch.cat(snaps)
        self.buf.add(z_rows, torch.cat(acts), s_rows)
        zs = torch.cat([c[0] for c in chosen])
        self.distill.add(zs, g.expand(len(zs), -1), torch.cat([c[1] for c in chosen]))
        if unhealthy:
            env.reset_worlds(torch.ones(1, dtype=torch.bool, device=z.device), self.rng)
            self.interventions += 1
        if p.get("reset_every") and (self.episodes + 1) % p["reset_every"] == 0:
            env.reset_worlds(torch.ones(1, dtype=torch.bool, device=z.device), self.rng)
        return dict(decisions=len(chosen), claimed=claimed, real=real, ever=ever, unhealthy=unhealthy,
                    known=goal_snap is not None)

    def train(self):
        p = self.p
        losses = {}
        for _ in range(p.get("steps_between_episodes", 10)):
            warm = p.get("lr_warmup", 1000)
            lr = self.cfg["nets"].get("lr", 3e-4)
            self.learner.set_lr(lr * min(1.0, (self.grad_steps + 1) / warm) if warm else lr)
            losses = self.learner.train(self.buf, 1, p.get("batch", 256))
            self.grad_steps += 1
        for _ in range(p.get("distill_steps", 1)):
            losses["loss_distill"] = self.learner.distill_step(*self.distill.sample(p.get("distill_batch", 256)))
        return losses

    def loop(self, logger, out):
        p = self.p
        log = {"config": self.cfg, "episodes": [], "evals": []}
        recent = deque(maxlen=p.get("window", 50))
        best = -1.0

        def do_eval():
            nonlocal best
            res = self.evaluator()
            res.update(decisions=self.decisions, episodes=self.episodes, robot_hours=round(self.hours(self.decisions), 3),
                       interventions=self.interventions)
            log["evals"].append(res)
            logger.log(self.decisions, res)
            save_checkpoint(out / "last.pt", self.learner, self.cfg, eval=res)
            score = res.get(f"eval/{self.cfg.get('planner', 'search')}/success", 0.0)
            if score > best:
                best = score
                save_checkpoint(out / "best.pt", self.learner, self.cfg, eval=res)
            (out / "log.json").write_text(json.dumps(log))

        do_eval()
        next_eval, every = p.get("eval_every", 2500), p.get("eval_every", 2500)
        ckpt_every = p.get("ckpt_every", 0)
        next_ckpt = ckpt_every
        t_start = time.time()
        while self.decisions < p["decisions"]:
            t0 = time.time()
            ep = self.episode()
            t1 = time.time()
            losses = self.train()
            self.decisions += ep["decisions"]
            self.episodes += 1
            recent.append(ep)
            log["episodes"].append([self.decisions, int(ep["real"]), ep["decisions"], int(ep["claimed"]),
                                    int(ep["ever"]), int(ep["unhealthy"])])
            if self.episodes % p.get("log_every", 10) == 0:
                known = [r for r in recent if r["known"]]
                claims = [r for r in known if r["claimed"]]
                logger.log(self.decisions, {
                    **{f"train/{k}": float(v) for k, v in losses.items()},
                    "practice/episodes": self.episodes,
                    "practice/robot_hours": self.hours(self.decisions),
                    "practice/claimed": np.mean([r["claimed"] for r in recent]),
                    "practice/true_success": np.mean([r["real"] for r in known]) if known else float("nan"),
                    "practice/claim_precision": np.mean([r["real"] for r in claims]) if claims else float("nan"),
                    "practice/reached_unclaimed": np.mean([r["ever"] and not r["claimed"] for r in known])
                    if known else float("nan"),
                    "practice/interventions": self.interventions,
                    "practice/act_s": round(t1 - t0, 3), "practice/train_s": round(time.time() - t1, 3),
                    "wall_min": round((time.time() - t_start) / 60, 1)})
            if self.decisions >= next_eval:
                do_eval()
                next_eval += every
            if ckpt_every and self.decisions >= next_ckpt:
                save_checkpoint(out / f"ckpt_{self.decisions:07d}.pt", self.learner, self.cfg,
                                decisions=self.decisions, episodes=self.episodes)
                self.buf.save(out / "buffer.pt")
                next_ckpt += ckpt_every
        if log["evals"][-1]["decisions"] != self.decisions:
            do_eval()
        save_checkpoint(out / "final.pt", self.learner, self.cfg)


def run(cfg):
    seed_everything(cfg.get("seed", 0))
    out = Path(cfg["practice"]["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    practice = Practice(cfg, device())
    logger = Logger()
    practice.loop(logger, out)
    logger.finish()

