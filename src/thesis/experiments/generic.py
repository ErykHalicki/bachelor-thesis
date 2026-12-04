from .base import BaseExperiment
from .eval.base import EvalMixin
from .training.base import TrainingMixin


class GenericExperiment(TrainingMixin, EvalMixin, BaseExperiment):
    """Default train-then-evaluate experiment for the shared `base` schedule: everything
    task-specific (dataset, algorithm, eval world) comes from the other config groups,
    so one class serves every config that needs no bespoke behavior.

    That includes the real-robot runs. An embodiment with no sim env validates offline --
    held-out loss on the episodes `dataset.validation_split` kept back -- and its task
    success is measured post-hoc on the robot machine, which is an eval config rather than
    an experiment class (`eval=b601_zed_and_wrist`).
    """


class GoalExperiment(GenericExperiment):
    """Goal reaching in a batched simulator (`experiment.env`, envs/goal_env.py), on top of
    the generic train/eval tasks:

      collect   demonstrations from an expert or a model, written as a LeRobot dataset
                (experiments/goal/collect.py)
      practice  the model acting toward proposed goals, training online on what it does
                (experiments/goal/practice.py)

    Offline training is the ordinary `training` task on the collected dataset; the
    `validation` task with `eval: goal_reaching` scores the model in the simulator."""

    def collect(self):
        from .goal.collect import run

        run(self)

    def practice(self):
        from .goal.practice import run

        run(self)
