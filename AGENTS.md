# Package layers

`src/thesis` is split into layers:

```
scripts | debug      scripts, job files and one-off tools | hardware checks
experiments          the Hydra runs main.py builds: training, evaluation, rollouts and recording, goal practice and collection
algorithms | envs    models, losses, policies | environments, scripted experts, teleoperators
planning             actors over a model: policy, CEM/MPC, hierarchical, MCTS
datasets             recorded data: LeRobot, OCBench, Push-T states
utils                checkpoints, normalization, cameras, streaming, sessions
```

A package may import only from the packages below it, never from one above it or on its own row. `scripts` and `debug` can import anything below them, and `utils` imports nothing else from the project. Packages on the same row don't import each other (`scripts`/`debug`, `algorithms`/`envs`). If code needs something from a higher layer, it belongs in a different package: move it down, or pass the value in as an argument. `main.py` and `tests/` sit outside the layers and can import anything.

Where a new script goes:
- `src/thesis/scripts/`: every script, job file and one-off tool: operator tools for the rig, the policy server, dataset maintenance, external-data conversions (`data/`, `oxe/`), asset fetching (`sim/`) and Slurm job files (`slurm/local` for eryk-pc, `slurm/sockeye`). There is no top-level `scripts/` folder.
- `src/thesis/debug/`: hardware checks and bring-up tools, such as camera streams and the standalone tiered teleop driver.

`src/thesis/scripts/README.md` lists every script; update it when you add or remove one.

`algorithms` and `envs` share a row on purpose, so the environment a model trains or runs in can be swapped. An algorithm never imports an environment; it is handed one. An entry point or an experiment builds the environment from the config and passes it in:
- for goal-reaching envs, through `thesis.envs.make_env`;
- for the B601 (real or Genesis), through a LeRobot robot config.

So the same training code runs in any environment. To add one (the real arm, Genesis, MuJoCo), write a module in `envs` that implements the interface in `src/thesis/envs/goal_env.py`, then add one branch to `make_env`.

# What an environment provides

Every environment declares the keys it provides, and every policy, scripted expert, teleoperator or training task declares the keys it requires. `thesis.utils.spec.check_requirements` compares them before anything is built or moves, and names what is missing.

- Observations use the dataset keys: `observation.state`, `observation.images.<cam>`, `observation.depth.<cam>`.
- Anything only a simulator can supply is `privileged.<name>`, such as `privileged.cube_pose`, `privileged.state` (snapshots), `privileged.set_state`, `privileged.reset_scene`, `privileged.task_success`, `privileged.reseed` (redraw the scene from a seed) and `privileged.pause` (time stands still between actions). A real robot provides none of them.
- A control mode a robot offers is `control.<name>`, such as `control.compliant` (the arm goes limp to be posed by hand; the B601 follower's `set_compliant`).

So a scripted expert that reads the cube pose from Genesis is refused on the real arm, and a policy that needs depth is refused by a rig without a depth camera. Privileged values reach the actor only; they are never recorded, so a simulated dataset has exactly the real rig's keys.

Where it is declared:
- LeRobot robots: `thesis.envs.robots.provides`, from sensor features plus a sim robot's `privileged_features` and `privileged_capabilities`. Rollouts and recording check it in `experiments/eval/lerobot.py`.
- Goal envs: `provides` on the env and `thesis.envs.goal_env.env_provides(cfg)`. Practice, collection and the `goal_reaching` eval check a model's fields against it (`experiments/goal/practice.py` `model_requires`).

A new environment declares what it provides, and a new actor or task declares what it requires.

CI checks the layer rule with lint-imports.

# Episode outcomes in recordings

A recorded LeRobotDataset keeps its outcomes in LeRobot's own per-frame columns, never in a JSON or JSONL sidecar beside it (no `meta/*.jsonl`, no extra files):

- `next.done` and `next.success`: False on every frame but an episode's last, which is done and carries the verdict. The rollout session (`experiments/eval/lerobot.py`) and the agent harness (`experiments/agent/controller.py`) both write them, and `thesis.datasets.agent_transcripts.episode_outcomes` reads them back and checks them.
- `next.reward`: a per-frame reward, such as a simulator's own success check after each action.

The column definitions live in `thesis.datasets.recording` (`OUTCOME_FEATURES`, `REWARD_FEATURE`). If a label has no native column, ask before inventing a place for it.

# Reference docs

`docs/.agents/` holds agent-facing references for specific parts of the system: the config and modality spec, the rollout (`backend: lerobot`) eval keys, running on a V100, the B601 operator scripts, B601 hardware lessons (motor, leader and recording failure modes and their fixes, and the ZED lens and pose calibration), and working plans. Read the relevant one when you need detail on that part; you don't need to read them all up front.

# Server Wire Details

Try to never transfer raw image data over networks. it's almost always better to encode to 90 or 95 quality jpeg and decode. 
