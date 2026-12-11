![The B601 arm on a table, rendered in Genesis with Nyx](docs/b601_room.png)

# Common commands

Run from the repo root with `.venv` active. The real arm hangs off zima-brain (`ssh zima`, code in `~/thesis`): the follower is on `/dev/ttyACM0` and the leader on `/dev/ttyUSB0`, and both ports resolve themselves (`port: auto`). The follower homes as soon as it connects. `[n]` ends an episode and re-homes, `[q]` quits.

## Real arm (on zima)

```bash
python main.py run=b601_teleop                                     # drive the follower with the leader, record nothing
python main.py run=b601_record eval.repo_id=<user>/<dataset>       # record demos (resumes; pushes to the Hub)
python main.py run=b601_record eval.repo_id=<user>/<dataset> eval.record_dataset=false   # rehearse, write nothing
python main.py run=b601_irl load=<run_id>                          # roll out a trained run on the real arm
python main.py run=b601_irl load=<run_id> eval.server=<gpu-box>:8080   # same, inference on a remote GPU box

./src/thesis/scripts/b601/gravity_compensation.sh                  # float the follower to push it by hand
./src/thesis/scripts/b601/temperatures.sh                          # motor temperatures
python -m thesis.scripts.b601.set_control_mode --port /dev/ttyACM0 --mode mit   # "control mode verify failed"
```

## Remote server and digital twin

One server per box serves policies, robots and teleoperators. The client's config says what to build, so the server takes no config.

```bash
python src/thesis/scripts/serve.py                                 # on any box; 0.0.0.0:8080
python src/thesis/scripts/serve.py --status <host>:8080            # what a running server is serving

# Genesis on this machine, driven by the real leader on zima (zima runs serve.py)
python main.py run=b601_teleop eval=b601_genesis_remote_teleop                # leader server defaults to zima
python main.py run=b601_teleop eval=b601_genesis_remote_teleop eval.actor.teleop.server=<host>:8080
python main.py run=b601_teleop eval=b601_genesis_teleop                       # leader plugged into this machine

# Twin: serve.py on the Mac (the Genesis shadow), then on zima the real follower + leader,
# logged side by side to outputs/twin/run.jsonl
python main.py run=b601_teleop eval=b601_twin                                  # shadow defaults to the Mac
python main.py run=b601_teleop eval=b601_twin eval.robot.twin.shadow.server=<sim box>:8080
```

## Simulation and training (eryk-pc, through Slurm)

```bash
python main.py run=b601_genesis_demos                              # scripted pick-and-place demos, unattended
sbatch src/thesis/scripts/slurm/local/train.sbatch run=b601_genesis_train   # train on the V100
python main.py run=b601_genesis_rollout load=outputs/checkpoints/<run>/best.pt eval.record_root=<dir>   # score in sim
squeue; tail -f outputs/slurm/thesis-train-<job id>.out            # follow a job
```

## Syncing zima

zima's `~/thesis` is an rsync copy with no git. From the Mac:

```bash
rsync -a --delete --exclude={.git,.venv,outputs,__pycache__,'*.egg-info',assets/hdri,assets/polyhaven,external/vjepa2,external/ocbench} \
  src external/lerobot configs tests docs pyproject.toml uv.toml main.py zima:thesis/ --relative
ssh zima 'cd ~/thesis && ~/.local/bin/uv pip install --python .venv/bin/python -e ".[b601]"'
```

More: `src/thesis/scripts/README.md` lists every script, and `docs/.agents/` holds the operating references (`b601-scripts.md`, `b601-hardware-lessons.md`, `digital-twin-teleop-plan.md`).
