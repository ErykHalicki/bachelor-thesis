# Package layers

`src/thesis` is split into layers:

```
scripts | debug      entry points: operator CLIs, the policy server, plots | hardware checks
experiments          the Hydra runs main.py builds: training, evaluation, rollouts and recording, gcsearch
algorithms | envs    models, losses, policies, gcsearch and its baselines | environments, scripted experts, teleoperators
planning             CEM, MPC, gradient and hierarchical planners
datasets             recorded data: LeRobot, OCBench, Push-T states
utils                checkpoints, normalization, cameras, streaming, sessions
```

A package may import only from the packages below it, never from one above it or on its own row. `scripts` and `debug` can import anything below them, and `utils` imports nothing else from the project. Packages on the same row don't import each other (`scripts`/`debug`, `algorithms`/`envs`). If code needs something from a higher layer, it belongs in a different package: move it down, or pass the value in as an argument. `main.py`, the top-level `scripts/` folder and `tests/` sit outside the layers and can import anything.

`algorithms` and `envs` share a row on purpose, so the environment a model trains or runs in can be swapped. An algorithm never imports an environment; it is handed one. An entry point or an experiment builds the environment from the config and passes it in:
- for goal-reaching envs, through `thesis.envs.make_env`;
- for the B601 (real or Genesis), through a LeRobot robot config.

So the same training code runs in any environment. To add one (the real arm, Genesis, MuJoCo), write a module in `envs` that implements the interface in `src/thesis/envs/goal_env.py`, then add one branch to `make_env`.

# What an environment provides

Every environment declares the keys it provides, and every policy, scripted expert, teleoperator or training task declares the keys it requires. `thesis.utils.spec.check_requirements` compares them before anything is built or moves, and names what is missing.

- Observations use the dataset keys: `observation.state`, `observation.images.<cam>`, `observation.depth.<cam>`.
- Anything only a simulator can supply is `privileged.<name>`, such as `privileged.cube_pose`, `privileged.state` (snapshots), `privileged.set_state`, `privileged.reset_scene` and `privileged.task_success`. A real robot provides none of them.

So a scripted expert that reads the cube pose from Genesis is refused on the real arm, and a policy that needs depth is refused by a rig without a depth camera. Privileged values reach the actor only; they are never recorded, so a simulated dataset has exactly the real rig's keys.

Where it is declared:
- LeRobot robots: `thesis.envs.robots.provides`, from sensor features plus a sim robot's `privileged_features` and `privileged_capabilities`. Rollouts and recording check it in `experiments/eval/lerobot.py`.
- Goal envs: `provides` on the env and `thesis.envs.goal_env.env_provides(cfg)`. The `gcsearch` experiment checks it against `algorithms.gcsearch.build.requirements`.

A new environment declares what it provides, and a new actor or task declares what it requires.

CI checks the layer rule with lint-imports.
