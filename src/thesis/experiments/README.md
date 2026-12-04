# experiments

The runners. `base.py` is `BaseExperiment` (builds algo/dataset, `init_from`, dispatches
string `tasks` via `exec_task`); `__init__.py` is the one `Experiment`, which mixes every
task: `training/` supplies `TrainingMixin`, `eval/` supplies `EvalMixin`, `goal/` the
`collect` and `practice` tasks. An `experiment/` yaml is a recipe of knobs, not a class.
