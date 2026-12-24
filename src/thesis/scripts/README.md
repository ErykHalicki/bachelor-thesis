# src/thesis/scripts/

Every script in the repo that isn't part of `main.py`'s Hydra flow, except hardware checks and bring-up tools (those are in `src/thesis/debug/`). Python scripts here obey the layer rule (`AGENTS.md`). Each one takes `--help`; each job file's header shows how to submit it.

```
b601/              operator tools for the real arm
  gravity_compensation.sh      float the follower on its own gravity model, to push it by hand
  temperatures.sh              read the follower's motor temperatures
  set_control_mode.py          force and store the follower motors' Damiao control mode (MIT)
serve.py / serve.sh            the remote server: policies (action chunks for on-robot rollouts), robots
                               (Genesis, the follower), teleoperators (the leader), stereo matchers
                               (the agent harness's arm.depth()) and SAM3 segmenters (its arm.segment()
                               and arm.locate()), built per client session
agent/             run_evaluation_gui.sh: the agent evaluation GUI (servers, dataset, model, directive, goal
                   images, episodes one at a time with their verdicts, the live view); prints its link.
                   calibrate_camera.py: click the end effector at 6+ poses, solvePnP; the harness keeps the
                   pose in its configs/calibration/cameras.yaml (git-ignored, included by run=agent_real
                   as agent.camera_poses) and uses it at once; the GUI has the same as a card
agent_repl.py                  drive the agent harness server by typing Python (a person's client)
agent_mcp.py                   the agent harness as MCP tools, for Claude Code (needs the `agent` extra);
                               --execute-only is the GUI's Claude Code player; --player-model names the Claude
                               model, recorded as each episode's player
weight_tags.py                 content hashes of the GGUF, mmproj and LoRA a llama-server serves, as its --tags; the
                               agent jobs pass them and every recorded episode names its weights by them
agent_video.py                 recorded agent episodes as videos: the cameras beside the model's streamed reasoning, code,
                               results and the images it was shown (the same episode live: the evaluation GUI)
agent_judge.py                 run the agent's judge (experiments/agent/judge.py) on recorded episodes: a verdict and
                               feedback per call for each, one JSON line per episode, outside the datasets
agent_outcomes.py              success rates of recorded agent episodes, read and checked from next.success
fetch_stereo_weights.py        Fast-FoundationStereo checkpoints into weights/ (the agent harness's arm.depth())
data/              LeRobot dataset maintenance and one-time conversions of external data into LeRobot v3
  reencode_dataset.py          re-encode a dataset's videos to short-GOP h264, optionally resized
  pad_dropped_frames.py        pad videos shorter than their episode (old encoder drops) with copies of the last frame
  collect_ocbench_visual.py    OCBench scripted demos (MJWarp; a V100 needs docs/.agents/v100.md)
  convert_ocbench_to_lerobot.py  OCBench visual shards -> LeRobot v3 (NVENC HEVC)
  convert_pusht_to_lerobot.py  LeWM / H-JEPA Push-T HDF5 -> LeRobot v3 (inline PNG frames)
oxe/               Open-X RLDS -> LeRobot v3.0: dryrun.py (sizes, bandwidth), audit.py (feature
                   specs), convert_rlds.py (one dataset), convert_rlds_all.py (a list, in parallel)
sim/               fetch_polyhaven.py: CC0 HDRIs and models for the Genesis room scene
agent_train/       the Unsloth GGUF LoRA environment (`agent-train` extra): setup_env.sh builds the venv in one
                   command (cu126 torch on pre-Ampere GPUs, pinned by constraints.txt, post-install fixes, then
                   every patch); patches/ holds the idempotent library patches (01 meta-device model builds,
                   02 Triton on sm_70, 03 offload layers stored on a second GPU, 04 pin every offloaded layer,
                   05 torch/cuBLAS Gated DeltaNet on sm_70, 06 gradient-checkpoint stash on disk plus
                   query-chunked QSA attention and a V100 / RAM / NVMe tiered stash); plan_offload.py prints the eryk-pc env (pinned vs disk-tier layers,
                   stash tiers, GDN and QSA paths) for the longest episode of a run
slurm/local/       eryk-pc jobs: train.sbatch, agent_finetune.sbatch (the agent's LoRA update in the
                   .venv-agent-train environment), agent_eval.sbatch (the base Qwen4-35B through
                   llama-server driving the Genesis pick-and-place benchmark, experiments/agent/runner.py),
                   agent_servers.sbatch (a real-arm session's model server and stereo matcher),
                   Open-X download and re-encode, Push-T conversion;
                   watch_job.sh logs a job's GPU, memory and log lines
slurm/sockeye/     UBC ARC Sockeye jobs: train.sbatch, train_pair.sbatch (two runs on one V100)
```

Submit Slurm jobs and run scripts from the repo root (the job files use `$PWD/.venv`).

```bash
source .venv/bin/activate

# float the B601 follower on its own gravity model, so it can be pushed by hand
./src/thesis/scripts/b601/gravity_compensation.sh

# answer action-chunk requests from a GPU box, for on-robot rollouts
./src/thesis/scripts/serve.sh
```

Teleoperating and recording are not scripts: they are the same rollout session a policy is
deployed in, with the leader arm as the actor (`thesis.envs.teleop`):

```bash
python main.py run=b601_teleop                                   # drive the arm, record nothing
python main.py run=b601_record eval.repo_id=<user>/<dataset>     # record, resume, push to the Hub
python main.py run=b601_genesis_varied_batch                     # scripted episodes in Genesis, unattended
```

The b601 scripts need the `b601` extra (`uv pip install -e ".[b601]"`). They detect the
arms' USB ports on first run and cache them in `src/thesis/scripts/b601/.env` — delete it
to force re-detection after a cable swap.

The agent harness (docs/agent-rl-plan.md) is a server any client drives with Python:

```bash
python main.py run=agent_real                                   # the harness server, on the real arm
python main.py run=agent_genesis                                # the harness server, on Genesis
./src/thesis/scripts/agent/run_evaluation_gui.sh                # the evaluation GUI: open the link it prints
python -m thesis.scripts.agent_repl --server localhost:8765      # type code at it
claude mcp add robot-harness -- $PWD/.venv/bin/python -m thesis.scripts.agent_mcp --server localhost:8765 \
    --player-model claude-opus-5-5
python -m thesis.experiments.agent.runner --harness localhost:8765 --repo-id local/<name> \
    --endpoint http://127.0.0.1:8093/v1 --directive "..." --episodes 3   # batches from the command line
                                                                 # (--seeds 1000 1001 instead on Genesis)
OUT=<dir> sbatch src/thesis/scripts/slurm/local/agent_eval.sbatch   # the Qwen4 benchmark on eryk-pc
sbatch src/thesis/scripts/slurm/local/agent_servers.sbatch           # eryk-pc's side of a real-arm session
```

Full operating reference, including the recording workflow:
**[docs/.agents/b601-scripts.md](../../../docs/.agents/b601-scripts.md)**.
