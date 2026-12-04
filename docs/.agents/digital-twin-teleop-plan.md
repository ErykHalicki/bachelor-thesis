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

## Status (2026-12-04)

Built: M0 (`tests/test_remote.py`), the M1 plumbing and the M2 twin. Not built yet: the `ChartPanel` overlay and the M3 report. The twin logs JSON lines, which the report can read.

All remote execution shares one link, `utils/wire.py`, which speaks lerobot's transport envelopes with JPEG camera frames. One config-free server per box (`scripts/serve.py`) hosts sessions of three kinds. A client's OPEN names the kind and carries the config of what to build:
- `policy` (`experiments/eval/serving.py`): remote inference. Client: `RemoteDriver`, through `eval.server`.
- `robot` (`envs/remote.py` `RobotSession`): any lerobot robot. Client: robot type `remote`.
- `teleop` (`envs/remote.py` `TeleopSession`): any lerobot teleoperator, polled on a thread so each sample is fresh. Client: teleoperator type `remote`, with the staleness hold and the latency summary.

The server allows one session per kind at a time, and a dropped client closes its session (a real arm homes and disconnects). The twin is lerobot robot type `twin`. A `twin:` key on any robot config wraps that robot as the primary.

Measured 2026-12-04 on the first version of the link (JSON frames, same request/reply shape), with the leader on zima read from the Mac over Tailscale: end-to-end latency had a mean of 7.4 ms, p95 11.4 ms and jitter (std) 2.8 ms. Re-measure on the envelope link.

Before zima can run the server, its `~/thesis` needs the lerobot submodule bump, because its lerobot has no `lerobot.transport.protocol`.

Run it:

```bash
# zima: the server (it builds the leader when a client opens a teleop session)
python src/thesis/scripts/serve.py

# M1, sim box: teleop Genesis with the remote leader; the latency summary prints on exit
python main.py run=b601_teleop eval=b601_genesis \
  eval.actor='{type: teleop, teleop: {type: remote, server: 100.66.100.89:8080,
               teleop: {type: rebot_102_leader, port: auto, id: b601_leader}}}'

# M2, sim box: the server (it builds Genesis when the twin opens a robot session)
python src/thesis/scripts/serve.py
# M2, zima, with the user present: the real follower is primary and the sim is the shadow
python main.py run=b601_teleop \
  +eval.robot.twin='{shadow: {type: remote, server: <sim box>:8080, robot: {type: b601_genesis},
                     state_only: true}, pacing: lockstep, log_path: outputs/twin/run.jsonl}'
```
