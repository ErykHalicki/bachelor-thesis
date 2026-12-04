"""Goal reaching in a batched goal env (envs/goal_env.py): a fixed suite of tasks.

    eval:
      backend: goal_reaching
      env: {name: pusht, chunk: 10}     # + image: true for camera models
      tasks: 200          # one world per task
      budget: 25          # decisions per task
      seed: 42            # the task draw
      tasks_from: null    # or a dataset's own states, see below
      actors:             # optional: score several ways of driving the model
        policy: {type: policy}
        mcts: {type: mcts, sims: 24}
      holdout: false      # also report the held-out losses (eval=holdout's keys)

Every world starts at a start state and is given a goal state, which the model sees as the
env renders it (`observe_states`: a state vector, or a camera frame); it acts (GoalDriver,
experiments/goal/common.py) for `budget` decisions. A task counts as reached when the
simulator's success check passes at any env step. By default starts and goals are both
uniformly random states. `tasks_from: {repo_id, root, column: state, goal_offset: 25}` draws
them as LeWM's Push-T protocol does instead: a dataset row with more than `goal_offset`
steps left in its episode is a start, the row `goal_offset` steps later its goal, and
`np.random.default_rng(seed).choice` picks `tasks` of them (seed 42, 50 tasks, offset 25 and
a 50-step budget are LeWM's).

Reported per actor (`<actor>/success` etc., bare names with one actor): success rate,
decisions to success among the successes, the fraction of worlds that went unhealthy, and
how often the actor's value estimate claimed success on a world that was not there.
"""

import numpy as np
import torch

from thesis.envs import make_env
from thesis.utils.spec import check_requirements

from ..goal.common import GoalDriver, reached
from ..goal.practice import model_requires
from .base import EvalResult

_TASKS = {}


def _plain(cfg):
    from omegaconf import OmegaConf

    return OmegaConf.to_container(cfg, resolve=True) if OmegaConf.is_config(cfg) else dict(cfg)


def dataset_tasks(spec, n, seed):
    """(starts, goals) as (n, D) arrays: LeWM's draw of `n` rows of a LeRobot dataset and the
    rows `goal_offset` steps later."""
    from lerobot.datasets import LeRobotDataset

    key = (str(spec["repo_id"]), str(spec.get("root")), str(spec.get("column", "state")),
           int(spec.get("goal_offset", 25)), int(n), int(seed))
    if key not in _TASKS:
        col, K = key[2], key[3]
        ds = LeRobotDataset(spec["repo_id"], root=spec.get("root"))
        table = ds.hf_dataset.with_format("numpy", columns=[col, "episode_index", "frame_index"])[:]
        state = np.stack(table[col]).astype(np.float32)
        episode = np.asarray(table["episode_index"]).reshape(-1)
        step = np.asarray(table["frame_index"]).reshape(-1)
        lengths = np.asarray(ds.meta.episodes["length"])
        candidates = np.flatnonzero(step <= lengths[episode] - K - 1)
        picks = np.random.default_rng(seed).choice(len(candidates) - 1, size=n, replace=False)
        rows = np.sort(candidates[picks])
        _TASKS[key] = state[rows], state[rows + K]
    return _TASKS[key]


class GoalReachingEval:
    def __init__(self, cfg):
        self.cfg = cfg
        self.n = int(cfg.get("tasks", 200))
        self.budget = int(cfg.get("budget", 25))
        self.seed = int(cfg.get("seed", 42))
        self.threshold = float(cfg.get("success_threshold", 0.95))
        self._env = None

    def env(self, device):
        if self._env is None or self._env.device != torch.device(device):
            self._env = make_env(_plain(self.cfg.env), self.n, device, seed=self.seed)
        return self._env

    def tasks(self, env):
        spec = self.cfg.get("tasks_from")
        if spec:
            starts, goals = dataset_tasks(_plain(spec), self.n, self.seed)
            as_t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=env.device)
            return as_t(starts), as_t(goals)
        rng = np.random.default_rng(self.seed)
        return env.random_states(self.n, rng), env.random_states(self.n, rng)

    @torch.no_grad()
    def run(self, model):
        device = next(model.parameters()).device
        env = self.env(device)
        check_requirements(model_requires(model, "env"), env.provides, actor="the model",
                           env=f"env '{self.cfg.env.name}'")
        starts, goals = self.tasks(env)
        actors = _plain(self.cfg.get("actors") or {}) or {None: None}
        original = getattr(model, "actor_cfg", None)
        was_training = model.training
        metrics = {}
        try:
            for name, actor in actors.items():
                if actor is not None:
                    model.set_actor(actor)
                res = self.suite(model, env, starts, goals)
                prefix = f"{name}/" if len(actors) > 1 else ""
                metrics.update({prefix + k: v for k, v in res.items()})
        finally:
            if hasattr(model, "set_actor"):
                model.set_actor(original)
            model.train(was_training)
        if self.cfg.get("holdout"):
            from .offline import OfflineEval

            metrics.update(OfflineEval(self.cfg).run(model).metrics)
        return EvalResult(metrics)

    def suite(self, model, env, starts, goals):
        model.eval()
        env.set_states(starts)
        driver = GoalDriver(model, env)
        driver.reset(env.observe(), env.observe_states(goals))
        dev = env.device
        hit = torch.zeros(len(starts), dtype=torch.bool, device=dev)
        bad = torch.zeros_like(hit)
        false_claim = torch.zeros_like(hit)
        to_success = torch.full((len(starts),), float(self.budget), device=dev)
        for t in range(self.budget):
            actions, value = driver.act()
            frames, healthy = env.step(actions)
            driver.push(frames, actions)
            now = reached(env, frames, goals)
            to_success = torch.where(now & ~hit, torch.full_like(to_success, t + 1), to_success)
            hit |= now
            bad |= ~healthy.to(dev)
            if value is not None:
                false_claim |= (value.to(dev) > self.threshold) & ~now & ~hit
            if bool(hit.all()):
                break
        return {
            "success": hit.float().mean().item(),
            "decisions_to_success": (to_success[hit].mean().item() if hit.any()
                                     else float("nan")),
            "unhealthy": bad.float().mean().item(),
            "false_claims": false_claim.float().mean().item(),
        }
