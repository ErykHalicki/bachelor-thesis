"""Every environment a model acts in, and every actor that is not a model.

Environments, by the interface they present:
  make_env(cfg, num_envs, device, seed)      batched goal-reaching envs gcsearch and its
                                             baselines train in (interface: goal_env.py):
                                             `pusht.PushTEnv`, `ocbench_env.OCBenchEnv`
  ocbench_env.make_ocbench(name, num_envs)   the raw batched OCBench env the rollout evals drive
  pusht_swm.make_pusht(resolution)           stable-worldmodel's Push-T, LeWM's goal protocol
  robots.make_robot(raw)                     a LeRobot `Robot` from its config dict: the real
                                             B601 follower, or `B601Genesis` (sim extra)

Each declares what it provides: dataset-keyed observations, plus `privileged.*` state and
capabilities only a simulator has (robots.provides). Actors that are not models, which
the rollout session checks against that before anything moves (utils.spec.check_requirements):
  scripted.make_scripted(name, ...)          experts that may read privileged sim state
  teleop.TeleopActor(spec, action_names)     a person, through a lerobot teleoperator
"""

from thesis.envs.goal_env import make_env


def __getattr__(name):
    # lerobot's make_robot_from_config finds an unknown robot class by looking it up
    # on its config's parent package; import lazily so `thesis.envs` doesn't pull in genesis
    if name == "B601Genesis":
        from thesis.envs.b601_genesis import B601Genesis

        return B601Genesis
    raise AttributeError(name)
