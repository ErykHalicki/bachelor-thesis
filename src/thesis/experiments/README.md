# experiments

The runners. `base.py` is `BaseExperiment` (builds algo/dataset, `init_from`, dispatches
string `tasks` via `exec_task`); `__init__.py` is the one `Experiment`, which mixes every
task: `training/` supplies `TrainingMixin`, `eval/` supplies `EvalMixin`, `goal/` the
`collect` and `practice` tasks. An `experiment/` yaml is a recipe of knobs, not a class.

`agent/` is the agent harness server (`run=agent_genesis`, task `agent_server`): it holds a robot, runs clients' `execute_code` calls in a sandboxed namespace with an `arm` API, and records each episode with its transcript in the `language_events` column. `agent/api.py` is the contract every client codes against.
