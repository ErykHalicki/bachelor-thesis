from .base import BaseExperiment
from .eval.base import EvalMixin
from .training.base import TrainingMixin


class Experiment(TrainingMixin, EvalMixin, BaseExperiment):
    """The one experiment: `experiment.tasks` names the stages it runs, each a method.

      training    the Accelerate loop (training/base.py), with eval every `eval_every`
      validation  the configured eval backend (eval/)
      collect     demonstrations in a goal env, as a LeRobot dataset (goal/collect.py)
      practice    a model acting toward proposed goals, training online (goal/practice.py)
      agent_server  the code-writing agent's robot harness, served until Ctrl-C (agent/server.py)
      agent_finetune  the agent's LoRA policy update on recorded episodes (agent/finetune.py)

    Everything else (dataset, algorithm, eval world, `init_from`) comes from config; an
    `experiment/` yaml is a recipe of knobs, not a class."""

    def collect(self):
        from .goal.collect import run

        run(self)

    def practice(self):
        from .goal.practice import run

        run(self)

    def agent_server(self):
        from .agent.server import run

        run(self)

    def agent_finetune(self):
        from .agent.finetune import run

        run(self)


def build_experiment(cfg, output_dir=None, ckpt_path=None):
    return Experiment(cfg, output_dir, ckpt_path)
