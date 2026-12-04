"""gcsearch as a main.py experiment: goal-conditioned search with serial practice, and the
baselines it is compared with, in whichever goal-reaching env `gcsearch.env` names.

    python main.py run=gcsearch_pusht                     # pretrain, then practice
    python main.py run=gcsearch_pusht_expert              # collect expert demos, pretrain, practice
    python main.py run=gcsearch_offline gcsearch.baseline.method=gciql seed=1
    python main.py run=gcsearch_online gcsearch.online.method=sac seed=1

The `gcsearch:` section is one of configs/gcsearch/ and is handed to each task as a plain
dict; the run's `seed` seeds it. Each task builds its env through thesis.envs.make_env and
is refused, before anything is built, if the env lacks what the task reads
(algorithms.gcsearch.build.requirements): a real arm offers no simulator snapshots.
"""

from omegaconf import OmegaConf

from thesis.algorithms.gcsearch.build import requirements
from thesis.utils.spec import check_requirements

from ..base import BaseExperiment


class GCSearchExperiment(BaseExperiment):
    def _gcsearch_cfg(self, task):
        cfg = OmegaConf.to_container(self.root_cfg.gcsearch, resolve=True)
        if self.root_cfg.get("seed") is not None:
            cfg["seed"] = int(self.root_cfg.seed)
        self._check(cfg, task)
        return cfg

    def _check(self, cfg, task):
        from thesis.envs.goal_env import env_provides

        check_requirements(requirements(cfg, task), env_provides(cfg["env"]), actor=f"gcsearch {task}",
                           env=f"env '{cfg['env']['name']}'")

    def collect_expert(self):
        from .collect_expert import run

        run(self._gcsearch_cfg("collect_expert"))

    def pretrain(self):
        from .pretrain import run

        run(self._gcsearch_cfg("pretrain"))

    def practice(self):
        from .practice import run

        run(self._gcsearch_cfg("practice"))

    def offline_baseline(self):
        from .offline import run

        run(self._gcsearch_cfg("offline_baseline"))

    def online_baseline(self):
        from .online import run

        run(self._gcsearch_cfg("online_baseline"))
