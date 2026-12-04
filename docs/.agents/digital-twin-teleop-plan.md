# Digital twin teleoperation: plan

Goal: teleoperate a simulated B601 with the real leader arm across the network. Then add a twin mode, where one leader stream drives both the real follower and the sim, and the two are logged and compared step by step. The sim must be swappable: Genesis now, MuJoCo or Newton later.

## Ground rules

- Another agent is refactoring the Mac working tree on branch `generic-model`. Work in a separate git worktree. Don't edit `envs/b601_genesis.py` or `experiments/eval/lerobot.py` until that refactor is merged.
- Follow the layer rule in `AGENTS.md`:
  - network transport goes in `utils`
  - lerobot wrappers (`Robot`/`Teleoperator` subclasses) go in `envs`
  - server entry points go in `scripts`
- Hardware lives on zima (`ssh zima`). Its code is a separate rsync copy at `~/thesis` with its own `.venv`. Sync it with rsync excluding `.git`, `assets/hdri`, `assets/polyhaven`, `external/vjepa2`, `external/ocbench` and `outputs`. The follower is on `/dev/ttyACM0` and the leader on `/dev/ttyUSB0`.
- The follower homes as soon as it connects, so never connect it unless the user is present.
- The sim runs on the Mac or eryk-pc. On eryk-pc everything goes through Slurm, using an interactive `srun` with `--gres` and `--mem`.

## Design

1. **Transport (`utils/remote.py`).** A small RPC layer over TCP, using ZMQ or a plain socket with msgpack. It wraps any object that exposes `connect`, `get_observation`/`get_action`, `send_action` and `disconnect`.
   - The server keeps only the latest value and timestamps it.
   - The client has a staleness watchdog: if the last value is older than N ms, it holds the last action and warns.
2. **`RemoteTeleoperator` (lerobot type `remote`, with `host` and `port`).**
   - On zima, `scripts/teleop_server.py` wraps any lerobot teleoperator, here `rebot_102_leader`, and serves `get_action()`.
   - Because the existing `TeleopActor` (`envs/teleop.py`) takes any teleoperator, sim teleop then needs no new session code:

     ```
     python main.py run=b601_teleop eval=b601_genesis \
       eval.actor='{type: teleop, teleop: {type: remote, host: zima, port: ...}}'
     ```
3. **`RemoteRobot` and `scripts/robot_server.py`.** The same pattern for a whole `Robot`, so the real follower can be driven from another machine, or a sim on another machine from zima.
4. **`TwinRobot` (in `envs`).** A lerobot `Robot` that wraps a primary (real) robot and a shadow (sim) robot. Either one may be remote.
   - `send_action` goes to both.
   - Observations come from the primary.
   - The shadow's values come back under `twin.*` keys. They are never recorded, and they are not counted in `provides`, so the spec check (`thesis.utils.spec`) still treats the rig as real hardware.
   - Choose the shadow pacing explicitly:
     - lockstep: wait for the sim each step
     - async: queue actions and let the sim drain them in order. In this mode, log how far the sim falls behind.
5. **Generic sim.** A sim is just a lerobot `Robot` subclass in `envs` that sets the same `privileged_*` declarations as `B601Genesis`, plus one branch in `make_robot`. Nothing in the remote or twin code may name Genesis.

## Milestones

- **M0:** loopback tests in `tests/` using a fake teleoperator and a fake robot, with no hardware. Cover the round trip, the staleness hold and disconnect handling.
- **M1:** leader on zima drives Genesis on the Mac or eryk-pc. Measure end-to-end latency and its jitter at the session fps, and view the run on the existing `utils/stream` page.
- **M2:** twin mode with real follower and sim together, with the user present. Add a `ChartPanel` that overlays real and sim positions for each joint.
- **M3:** a comparison report for each episode:
  - RMSE per joint
  - lag, estimated by cross-correlation
  - gripper and torque differences
  - a hook to fit the sim's gains and damping to the real arm (system identification)

## Done when

M0 tests pass in CI, including lint-imports. M1 shows an end-to-end latency figure. M2 has run once with the user and produces a comparison log.

## Open choice

Where the twin session runs:

- on zima, with the real arm local and the sim remote
- on the sim machine, with the sim local and the real arm remote

Because both robots can be remote, the design supports either. Zima is the safer default because the real arm stays on the local loop.
