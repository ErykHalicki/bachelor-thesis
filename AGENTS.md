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

# A new experiment is a config

A new experiment type is a new config over the classes that already exist, or a new capability added to one of them (`GenericModel`, `TransformerTrunk`, an encoder, a loss term). It is not a new subfolder inside `src/thesis/algorithms/`. Add a class or a subpackage there only when a config or an extension of an existing class is truly impossible or impractical, and say why when you do.

# Only scripts name a config

A config is chosen by whoever launches a run. The launchers are `scripts/` and `debug/`, job files included: they may name the config they launch. Nothing below them does, so a config can be renamed, retuned or deleted without touching library code or a test, and neither keeps a config alive.

- **Library code** (`src/thesis` outside `scripts/` and `debug/`, and `main.py`) never names a file under `configs/`: no `run=<name>` or `eval/<name>` in a string, and no default that is a config's name (`scene_config="cube_zed"`). A function that needs a config takes it, or its file, as an argument with no default. Only a few library files open `configs/` at all, each for a file it was told about; they are listed with their reasons as `DOORWAYS` in the check.
- **Tests** never depend on a file under `configs/`. A test builds the config it needs inline, and when the config system itself is under test it writes a config tree of its own in `tmp_path`. What a shipped config does is covered by tests of the code it configures, on configs the test owns. The one test that reads `configs/` is `tests/test_configs.py`, which composes whatever runs and methods it finds there and names none.

Docstrings and comments are free, so a usage example can name a config. `tests/test_nothing_names_a_config.py` enforces the rest on every string literal.

# Tests cover capabilities, not methods

A test file and a test are named for the general capability they check: the trunk's causal mask, the mixture's camera stack, one encoder pass shared between streams. They are never named for a method that happens to use that capability: tests of a causal trunk and of the mixture backend do not live in a file named after the world model that first used them.

- A method gets tests of its own only where a specific function or class implements that method, such as a loss term (`TRLLoss`). Those tests cover that function.
- A method that is only a config has no tests about it. What the config exercises is covered by tests of the code it configures, on configs the test builds inline.

# General-purpose code has no method names

Code that serves any method is named for what it does or builds, never for the paper or model that first used it. This covers a function, class, helper, fixture, variable, file and config key.

- A method's name appears only on code that implements that one method, such as a loss term or an encoder type, and in comments or docstrings that cite it.
- Test helpers follow the same rule. A helper that builds a config is named for the config: one that predicts the next latent directly, one that draws a flow time per stream, one where future frames attend to a clean copy of the action chunk. It is not named for the world model those settings came from.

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
