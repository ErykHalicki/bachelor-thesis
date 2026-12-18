# b601 and serve scripts

Operating reference for the entry points in `src/thesis/scripts/`. Each script also takes `--help`.

## b601/gravity_compensation.sh

Holds the B601-DM follower against its own weight so it can be pushed around by
hand — for kinesthetic demos, or just to reposition the arm without fighting it.
The arm runs in MIT mode with `kp` dropped to zero and a feedforward torque
equal to its gravity load, `tau = g(q)`, recomputed each tick from the measured
joint angles.

**The follower already does this on every session, teleoperation included** —
see `gravity_compensation` in `RebotB601FollowerConfig`, which adds `tau = g(q)`
to every MIT command from the angles the follower process already reads each
tick (~200 µs of a 10 ms tick). Without it a joint has to sit `g(q)/kp` below
its target to make its own holding torque, which is 8° at this arm's elbow and
13–19 cm at the end effector — a standing tracking error under teleoperation,
and a pose-dependent gap between a recorded action and the state it produced.

This script only takes the *position gains* away on top of that, through the follower's own
compliant mode, `RebotB601Follower.set_compliant` — the same call the agent harness's
**Pose by hand** makes (`control.compliant`). It sets kp to `compliant_kp` (0; `hold=true` gives
it `hold_kp`) and kd to `compliant_kd` (`kd`, or `hold_kd`) on every MIT joint, and restores the
gains before when it is turned off. A FORCE_POS gripper (the default) keeps its gains and follows
the hand through its goal, which the script keeps at the measured position while floating. The
wrapper resolves ports (shared `common.sh`) and hands off to a
Hydra app, and homing / Ctrl-C handling / disconnect are the shared helpers in
`b601/common.py` rather than a second implementation.

`g(q)` lives in the lerobot fork at `robots/rebot_b601_follower/gravity_model.py`:
link masses and joint origins from the manufacturer's URDF, and the
potential-energy gradient in plain numpy. It agrees with pinocchio's
`computeGeneralizedGravity` to 1e-14 N·m, without the eigenpy/boost install on
the arm's Pi.

Check the model before letting the arm carry itself. `dry_run=true` reads the
live pose and prints the torques next to what the motors report, without ever
moving the arm:

```
./src/thesis/scripts/b601/gravity_compensation.sh dry_run=true
```

Joint angles are raw motor angles, so this assumes the motor zeros were set at
the URDF zero pose (where `lerobot-calibrate` homes). If the printed torques
don't match the direction the arm actually wants to fall, the zeros are wrong —
fix those (`--recalibrate`) before going further.

```
./src/thesis/scripts/b601/gravity_compensation.sh
./src/thesis/scripts/b601/gravity_compensation.sh hold=true
./src/thesis/scripts/b601/gravity_compensation.sh gain=0.95 '++scale={elbow_flex: 1.2}'
```

Controls, via the same keyboard backend as the rollout session:

| Key | Effect |
|---|---|
| Up / Right / `l` | Lock: hold the angles the arm is at right now |
| Down / Left / `f` | Unlock: float again |
| Esc / `q` | Stop and ramp home |

- **Locking and unlocking are instant.** Nothing is faded, because the follower
  carries the weight at every gain setting: removing the spring leaves a
  balanced arm, and restoring it engages against a goal already at the current
  pose. A joint only lurches when the two hand over unevenly, and here they
  never do.
- "Locked" means position control *plus* gravity feedforward, not position
  control alone — which is why a locked joint holds its angle *at* its angle
  instead of drooping `g(q)/kp` below it.
- Homing gets the same assist, at both ends of the session, so the arm no longer
  hangs behind the ramp on its way home.
- Default is free-floating (`kp=0`); `hold=true` floats on `hold_kp`/`hold_kd`
  instead. The goal tracks the measured pose while floating, so that spring pulls
  only toward where the arm already is: it does not draw the arm back to where it
  was released, and in practice `hold` mostly adds damping.
- The trim knobs (`gain`, `scale`, `payload_kg`, `payload_com`, `max_torque`)
  are the follower's own `gravity_*` config fields — set them there to affect
  every session, or pass them here to override for one run. Left unset they
  defer to the follower, so the arm behaves the same as it does while
  recording.
- The model is a rigid-body ideal and knows nothing about joint friction or
  cable drag, so a rig may need trimming; it ships untrimmed. The live readout
  prints applied torque against measured, which is what tells you which joint
  needs it — a joint reading consistently heavier than it was told to pull wants
  its `gravity_scale` raised.
- Safety: torque is clamped to `min(motor rating, gravity_max_torque)`, so it
  only ever binds on the three 27 N·m joints — the wrists stay capped at their
  own 7 N·m regardless. It defaults to 20 because `shoulder_lift` needs up to
  15.5 N·m somewhere in its travel (23 carrying 1 kg); set lower than that and
  the shoulder sags at full reach rather than being protected.
- The session stops if any joint exceeds `max_vel_deg_s`. Requires MIT mode —
  pass `--update-mode` if a motor was left in another mode by an earlier run.

## b601/temperatures.sh

Prints the MOSFET and rotor temperature of every motor, and the follower's own
estimate of how long each has before it trips `temp_max_c` (65 °C, where the
thermal protection homes the arm and disconnects it).

```bash
./src/thesis/scripts/b601/temperatures.sh                          # one reading
./src/thesis/scripts/b601/temperatures.sh watch=true interval=5    # until Ctrl-C
./src/thesis/scripts/b601/temperatures.sh watch=true duration=600  # for 10 minutes
```

- Same source as the protection itself: every Damiao feedback frame carries both
  temperatures, `ThermalMonitor` in the follower process reads them here exactly
  as it does under teleop or a rollout, and the `overheat` row is that monitor's
  estimate rather than a second one. Its 57 °C / 61 °C warnings print on this
  terminal too.
- The arm is never commanded. Torque is dropped right after connecting, so the
  arm is as limp during the check as it was before it — rest it somewhere it can
  sit unpowered first.
- `overheat` is a fit over the last `temp_history_s` of 1 °C-quantised readings.
  On a motor that is actually heating it is worth acting on; on an idle arm it
  flickers between `-` and a spurious minute or two.
- The estimates need `temp_debug` on the follower, which this script sets. Under
  `gravity_compensation.sh` they cost `debug_temp=true`, and are off otherwise.

## Teleoperating and recording (`main.py`)

There is no recording script. Teleoperation is one more actor in the rollout session
(`experiments/eval/lerobot.py`) a policy is deployed in: `eval.actor.type` is `model`,
`scripted` or `teleop`, and everything else -- the rig, homing between episodes, the
keyboard, recovering a dropped arm, the dataset writer, the live stream -- is shared.

```
python main.py run=b601_teleop                                       # drive the arm, record nothing
python main.py run=b601_record eval.repo_id=<hf_username>/<dataset>  # record
python main.py run=b601_record eval.repo_id=... eval.record_dataset=false   # rehearse
```

A dataset recorded over many sessions gets its own run config, a copy of
`configs/run/b601_record.yaml` with its `repo_id`, task and rig, so nothing about it can
drift between sessions. The rig is an embodiment config (`override /embodiment@eval.robot:
b601_zed_only`); its camera keys become the dataset's observation keys, so a different rig
is a different dataset.

### What a session does

- **Ports** resolve themselves: the follower's from its USB id, the leader's (a CH340
  with no distinguishing id) from `$THESIS_B601_LEADER_PORT`, then the cache
  `scripts/b601/.env` that `common.sh` writes, then the only `/dev/ttyUSB*`.
- **Episodes** are untimed (`max_episode_steps: null`) and end on a key: right/`n` finish,
  left/`r` discard and redo, esc/`q` stop.
- **Between episodes** the operator resets the scene with the arm itself, nothing
  recorded, and presses `n`. The follower then ramps to its zero pose while the episode
  encodes, and the next one waits until the leader has been brought home too, or the first
  command would snap the follower across the workspace to meet it.
- **Control rate.** The leader is followed at `control_fps` (60) and frames are recorded at
  `fps` (30), every second tick. Only a teleoperator may run faster than it records; a
  policy acts once per recorded frame.
- **Tasks.** `task_picker: true` asks before each episode: a number picks an earlier task,
  ENTER keeps the current one, anything else is a new one. `record_task` plus
  `repeat_task: true` fixes it without asking.
- **`episodes` is the dataset's target**, not this session's: a dataset with 30 episodes
  and `episodes: 50` records 20 more, and one already at 50 says there is nothing to do.
- **Resuming.** An existing dataset at the root (`$HF_LEROBOT_HOME/<repo_id>` unless
  `record_root` says otherwise) is appended to. A folder whose metadata won't load is moved
  aside, never deleted, after asking.
- **Settings.** The arm settings the episodes were recorded under go into
  `meta/info.json` as `robot_config` (`LeRobotDatasetMetadata.robot_config`): control mode,
  gains, gravity compensation, smoothing, joint limits, which decide what state an action
  produces. Resuming under different values asks first, since a dataset mixing control
  regimes teaches a policy that one action has two outcomes. Ports, log paths and camera
  wiring are not compared.
- **The Hub.** At the end the local dataset is compared with the Hub copy. A push that only
  adds episodes takes a plain yes; one that could destroy episodes existing only on the Hub
  takes typing `overwrite`. `push_to_hub: never` keeps it local.

### Actors and what an environment provides

An environment provides a set of keys (`observation.state`, `observation.images.<cam>`,
`observation.depth.<cam>`) and, in simulation only, `privileged.*` state and capabilities
(`privileged.cube_pose`, `privileged.reset_scene`, `privileged.task_success`). An actor
requires a set; the session refuses to start when one is missing, before anything moves.
So `run=b601_genesis_varied`, whose scripted expert reads the cube pose from the simulator,
runs unattended in Genesis and is refused on the real arm; a policy trained on depth is
refused by a rig without a depth camera. Privileged values reach the actor only and are
never recorded, so a sim dataset has exactly the real rig's keys.

### Cameras

The `cameras` block of an embodiment config is the yaml form of lerobot's
`--robot.cameras='{...}'`. Each key is the observation key it becomes, `type` is any
registered lerobot camera backend (`opencv`, `zed`, `intelrealsense`, ...) and the rest
are that backend's own fields. `serial_number` (zed) and `index_or_path` (opencv) may be
`auto`: the ZED is found through its SDK and its video nodes are kept out of the webcam
search. Pin them once more than one camera of a kind is attached.

A camera added or dropped for one session (`'~eval.robot.cameras.wrist_cam'`) changes the
dataset's keys, so do that for a rehearsal only.

### Without the session

`scripts/b601/set_control_mode.py --port <follower> --mode mit` forces and stores the
motors' control modes if an earlier run left them in another one.

## serve.sh

Remote inference for on-robot rollouts: a GPU box that answers action-chunk
requests while the arm's own machine does nothing but drive hardware. Use it
when the robot's computer can't run the policy at the control rate — the Pi on
the B601 can't — or when you want to test a checkpoint without copying it off
the training box.

The server holds no configuration of its own. It starts up knowing nothing about
the policy, the embodiment, or the task; the client's handshake names the wandb
run to serve and describes the observation columns its robot produces, and the
server downloads that run's checkpoint and rebuilds the model from the config the
run stored at train time. The same server therefore serves any embodiment, and
switching to a different checkpoint is a client-side flag, not a restart.

The same server also serves robots and teleoperators (session kinds `robot` and
`teleop`, `envs/remote.py`): a client config `{type: remote, server: <host>:8080,
robot: {...}}` (or `teleop: {...}`) has it build that device, so a Genesis sim on
eryk-pc or the leader on zima is driven from another machine with no server-side
config. One session per kind at a time. See `docs/.agents/digital-twin-teleop-plan.md`.

On the GPU box, one command from a fresh checkout — the wrapper creates `.venv`
if it's missing, installs the `serve` extra if the imports aren't there yet
(wandb and a JPEG codec; no lerobot, no hardware dependencies), and starts the
server:

```
./src/thesis/scripts/serve.sh                     # 0.0.0.0:8080
./src/thesis/scripts/serve.sh --port 9000 --device cuda:1
./src/thesis/scripts/serve.sh --reinstall         # after deps drift
```

Flags other than `--reinstall` pass straight through to `serve.py`, which is
also runnable directly (`python src/thesis/scripts/serve.py --help`) if the
environment is already set up. The wrapper warns up front when wandb looks
unauthenticated, since otherwise the first client handshake is where the
checkpoint download fails.

On the robot, the ordinary post-hoc eval command plus `eval.server`:

```
python main.py run=b601_irl load=<run_id> eval.server=<gpu-box>:8080
```

(`run/b601_irl` is the real-arm rollout of whatever run `load=` names: the rig, the `irl/*`
prefix and eval-only tasks come from it, and the model plus the data contract come from that
run's stored config. Any training command that selects a b601 eval (e.g. `eval=b601_zed_and_wrist`) also
works, with `experiment.tasks=[validation]` spelled out.)

Everything else about the rollout is unchanged — same episode controls, same
human success tagging, same homing between episodes, same wandb write-back — and
the results attach to the source run exactly as a local eval's do. The only
difference is where `predict` happens.

- **The robot box builds and loads nothing.** With `eval.server` set, `main.py`
  skips the checkpoint download and the eval task passes no model at all, so
  that machine needs neither a GPU nor the run's algorithm config. It follows
  that `load=` must name a wandb run rather than a local `.pt` the server cannot
  fetch; point the server at a specific run with `eval.run=<entity>/<project>/<run_id>`
  if you want something other than what `load=` names.
- **Replans block by default.** With `eval.inference.mode: sync` the arm holds
  its last commanded pose for the round trip, so a chunk boundary is a visible
  pause of one RTT; `execute_len` decides how often, and `profile_log=<path>`
  records the cost per tick. `eval.inference.mode=async` instead requests the
  next chunk while the current one plays and drops the actions that went by
  during the request (see `docs/.agents/lerobot-eval-knobs.md`, "Replanning").
  Either way one request is in flight at a time.
- **Only the conditioned frames cross the wire.** The server dictates which
  columns to buffer and at which offsets, so a sparse window like `-11, -5, 0`
  over a 12-frame history sends 3 frames per replan, not 12. Camera frames are
  JPEG-encoded (`eval.jpeg_quality`, default 95).
- **Preprocessing is server-side**, all of it: resizing, `slices:`, `columns:`,
  and normalization from the checkpoint's own stats. Local and remote rollouts
  feed the model identical tensors — the same `ChunkDriver`
  (`experiments/eval/chunking.py`) runs in both, which is what makes that
  guarantee testable rather than aspirational.
- Models are cached per (run, `model_overrides`) for the life of the process, so
  reconnecting — or restarting the client mid-session — costs a handshake, not
  another download. One session per kind at a time: a second client is refused as BUSY
  instead of waiting, and a client's bad config costs it an error reply while
  the loaded model stays put. `serve.sh --status <host>:<port>` asks a running
  server what it is serving, even mid-session.
- **The messages are LeRobot's, the model is ours.** The wire (`utils/wire.py`)
  speaks `lerobot.transport.protocol`: typed, versioned envelopes (OPEN ->
  ACCEPTED, OBSERVATION -> ACTION, CONTROL -> ACK, DESCRIBE -> DESCRIPTOR,
  ERROR with a code) around a bounded MessagePack body, camera frames as JPEG
  RGB records. The policy session lives in `experiments/eval/serving.py`; the
  server and client session classes in `utils/wire.py` are generic. Decoding never executes code, unlike the pickle framing it
  replaced. The server never wraps a model in a LeRobot policy class or
  processor pipeline, so any GenericModel config serves. Each episode is a new
  envelope generation, so a reply that outlives its episode is never applied.
  The transport is TCP; `Link.query` has the shape of LeRobot's Zenoh
  transport if that is ever needed.
