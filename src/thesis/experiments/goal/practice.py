"""Practice: a model improving itself in a goal env, one episode per world at a time.

    python main.py run=practice_pusht                       # from scratch, or
    python main.py run=practice_pusht experiment.practice.init=<checkpoint.pt>

Each episode starts where the world's previous one ended (no resets, as a robot practises)
and aims at a goal from the proposer: a uniformly random state (`goals: uniform`). The
model's `actor:` acts until it claims success or `budget` decisions run out. With
`success: value` (the default) the claim is the actor's own value estimate
(`model.last_value`) passing `success_threshold`, as a robot would have to decide; the
simulator's check is only logged, to measure how often a claim is right. `success: env`
stops on the simulator's check instead. A world that goes unhealthy (an OCBench cube off
the table) is reset and counted as an intervention.

Every episode is appended to an on-device replay buffer (datasets/replay.py), optionally
seeded with recorded demonstrations (`demos:` a LeRobot dataset), and after every round of
episodes the model takes `steps_between_episodes` gradient steps on it with its own
`losses:` -- whatever the algorithm config says the method is. Progress is counted in
decisions and robot hours; the goal-reaching eval (`eval:`, eval/goal_reaching.py) runs
every `eval_every` decisions in a separate batched env.
"""

import time
from collections import deque

import numpy as np
import torch
from omegaconf import OmegaConf

from thesis.datasets.replay import ReplaySource, load_lerobot_episodes
from thesis.envs import make_env
from thesis.utils.checkpoint import load_checkpoint, run_ckpt_dir, save_checkpoint
from thesis.utils.optim import build_optimizer
from thesis.utils.spec import check_requirements
from thesis.utils.wandb import log_metrics

from .common import ACTION, EpisodeRecorder, GoalDriver, default_stats, reached


def model_requires(model, success):
    """Env keys a model acting by `GoalDriver` reads, plus what practice itself needs."""
    fields = (set(model.field_offsets) | set(model.goal_fields)) - {ACTION}
    keys = fields | {"privileged.set_state"}
    if success == "env":
        keys.add("privileged.success")
    return keys


class Practice:
    def __init__(self, exp):
        self.root, cfg = exp.root_cfg, exp.cfg
        self.p = cfg.practice
        self.seed = int(self.root.get("seed") or 0)
        self.rng = np.random.default_rng(self.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = exp._build_algo()
        init = self.p.get("init") or exp.ckpt_path
        if init:
            load_checkpoint(model, None, init)
        self.model = model.to(self.device)
        self.env = make_env(cfg.env, int(self.p.get("num_envs", 1)), self.device, self.seed)
        self.success = self.p.get("success", "value")
        check_requirements(model_requires(model, self.success), self.env.provides,
                           actor="practice", env=f"env '{cfg.env.name}'")
        if getattr(model, "norm_stats", None) is None:
            model.norm_stats, model.norm_method = default_stats(self.env, seed=self.seed), "mean_std"
        spec = OmegaConf.to_container(self.root.algorithm, resolve=True)
        self.replay = ReplaySource(spec, self.device, model.norm_stats, model.norm_method,
                                   capacity=self.p.get("buffer_cap"), seed=self.seed)
        self.obs_fields = [f for f in self.replay.fields if f != ACTION]
        demos = self.p.get("demos")
        if demos:
            for ep in load_lerobot_episodes(demos.repo_id, self.replay.fields, root=demos.get("root"),
                                            episodes=demos.get("episodes")):
                self.replay.add_episode(ep)
        self.lr = float(cfg.optimizer.lr)
        self.opt = build_optimizer(model.optim_params(lr=self.lr), cfg.optimizer)
        self.base_lrs = [g["lr"] for g in self.opt.param_groups]
        self.driver = GoalDriver(model, self.env)
        self.eval_cfg = self.root.get("eval")
        self.ckpt_dir = run_ckpt_dir(fallback=exp.output_dir)
        self.decisions = self.episodes = self.grad_steps = self.interventions = 0

    def hours(self, decisions):
        return decisions * self.env.chunk / self.env.control_hz / 3600

    def _goals(self, n):
        kind = self.p.get("goals", "uniform")
        if kind != "uniform":
            raise ValueError(f"unknown goal proposer '{kind}'; use uniform")
        return self.env.random_states(n, self.rng)

    @torch.no_grad()
    def episode(self):
        """One episode in every world, from wherever each world is now. Returns its stats."""
        env, B = self.env, self.env.num_envs
        obs = env.observe()
        goal_snaps = self._goals(B)
        self.driver.reset(obs, env.observe_states(goal_snaps))
        recs = [EpisodeRecorder(self.obs_fields, env.action_dim) for _ in range(B)]
        for i, rec in enumerate(recs):
            rec.start(obs, i)
        dev = env.device
        alive = torch.ones(B, dtype=torch.bool, device=dev)
        claimed, real, ever, unhealthy = (torch.zeros(B, dtype=torch.bool, device=dev) for _ in range(4))
        decisions = torch.zeros(B, dtype=torch.long, device=dev)
        thr = float(self.p.get("success_threshold", 0.95))
        explore = bool(self.p.get("explore", True))
        self.model.eval()
        for _ in range(int(self.p.get("budget", 25))):
            actions, value = self.driver.act(explore=explore)
            frames, healthy = env.step(actions)
            self.driver.push(frames, actions)
            for i in torch.nonzero(alive).flatten().tolist():
                recs[i].step(frames, actions, i)
            decisions += alive.long()
            now = reached(env, frames, goal_snaps)
            real = torch.where(alive, env.success(env.snapshot(), goal_snaps), real)
            ever |= now & alive
            if self.success == "value":
                if value is None:
                    raise ValueError("success: value needs an actor that reports a value; "
                                     "use success: env or a value-reporting actor")
                claim = value.to(dev) > thr
            else:
                claim = now
            bad = ~healthy.to(dev)
            claimed |= claim & alive
            unhealthy |= bad & alive
            alive &= ~(claim | bad)
            if not alive.any():
                break
        for rec in recs:
            if len(rec):
                self.replay.add_episode(rec.episode())
        if unhealthy.any():
            env.reset_worlds(unhealthy, self.rng)
            self.interventions += int(unhealthy.sum())
        n = int(decisions.sum())
        self.decisions += n
        self.episodes += B
        return [dict(decisions=int(decisions[i]), claimed=bool(claimed[i]), real=bool(real[i]),
                     ever=bool(ever[i]), unhealthy=bool(unhealthy[i])) for i in range(B)]

    def train(self):
        steps = int(self.p.get("steps_between_episodes", 10))
        batch = int(self.p.get("batch", 256))
        warm = int(self.p.get("lr_warmup", 1000))
        clip = self.p.get("grad_clip", 1.0)
        logs = {}
        self.model.train()
        for _ in range(steps):
            factor = min(1.0, (self.grad_steps + 1) / warm) if warm else 1.0
            for group, base in zip(self.opt.param_groups, self.base_lrs):
                group["lr"] = base * factor
            out = self.model.loss(self.replay.sample_batch(batch))
            self.opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(clip))
            self.opt.step()
            self.model.after_step()
            self.grad_steps += 1
            logs = {k: float(v.detach()) for k, v in out.items() if k == "loss" or k.startswith("loss/")}
        return logs

    def evaluate(self):
        if not self.eval_cfg:
            return {}
        from ..eval import build_eval

        return build_eval(self.eval_cfg).run(self.model).metrics

    def save(self, best=False):
        save_checkpoint(self.model, self.opt, self.ckpt_dir, self.decisions, best=best,
                        config=self.root)

    def loop(self):
        p = self.p
        recent = deque(maxlen=int(p.get("window", 50)))
        best = -float("inf")
        metric = p.get("best_metric", "success")
        eval_every = int(p.get("eval_every", 2500))
        next_eval = 0
        t_start = time.time()
        while self.decisions < int(p.decisions):
            if self.decisions >= next_eval:
                res = self.evaluate()
                if res:
                    log_metrics({**{f"eval/{k}": v for k, v in res.items()},
                                 "practice/robot_hours": self.hours(self.decisions)},
                                step=self.decisions)
                    if res.get(metric, -float("inf")) > best:
                        best = res[metric]
                        self.save(best=True)
                self.save()
                next_eval += eval_every
            t0 = time.time()
            eps = self.episode()
            t1 = time.time()
            losses = self.train() if len(self.replay) else {}
            recent.extend(eps)
            claims = [r for r in recent if r["claimed"]]
            log_metrics({
                **{f"train/{k}": v for k, v in losses.items()},
                "practice/episodes": self.episodes,
                "practice/decisions": self.decisions,
                "practice/robot_hours": self.hours(self.decisions),
                "practice/claimed": float(np.mean([r["claimed"] for r in recent])),
                "practice/true_success": float(np.mean([r["real"] for r in recent])),
                "practice/claim_precision": (float(np.mean([r["real"] for r in claims]))
                                             if claims else float("nan")),
                "practice/reached_unclaimed": float(np.mean([r["ever"] and not r["claimed"]
                                                             for r in recent])),
                "practice/interventions": self.interventions,
                "practice/replay_frames": len(self.replay),
                "practice/act_s": round(t1 - t0, 3),
                "practice/train_s": round(time.time() - t1, 3),
                "practice/wall_min": round((time.time() - t_start) / 60, 1),
            }, step=self.decisions)
        res = self.evaluate()
        if res:
            log_metrics({f"eval/{k}": v for k, v in res.items()}, step=self.decisions)
            if res.get(metric, -float("inf")) > best:
                self.save(best=True)
        self.save()
        if p.get("save_buffer"):
            torch.save(self.replay.state_dict(), self.ckpt_dir / "replay.pt")


def run(exp):
    Practice(exp).loop()
